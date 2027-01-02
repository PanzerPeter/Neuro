use inkwell::types::*;
use inkwell::values::*;
use neuro_hir::{
    HirExpr, HirExprKind, HirFunction, HirImpl, HirMethod, HirSelfParam, HirStmt, HirType,
};
use std::collections::HashMap;

use crate::errors::{CodegenError, CodegenResult};
use crate::types::Type;

use super::context::{CodegenContext, DropTarget};
use super::drops::is_pure_place;

/// The implicit method receiver's binding name. `self` is a keyword, so nothing else
/// in a body can be bound under it.
const SELF_BINDING: &str = "self";

/// The symbol a program function, method or closure is emitted under: its name behind a
/// prefix holding a `.`, which no Neuro name and no C function can. A program's `exp` or
/// `free` therefore cannot shadow the C functions the backend and LLVM's library calls
/// reach. The root `main` keeps its name, since the C runtime enters the program there.
pub(crate) fn program_symbol(name: &str) -> String {
    if name == "main" {
        name.to_string()
    } else {
        format!("neuro.fn.{name}")
    }
}

/// Whether `method`, in an impl for `impl_ty`, takes a `&self` receiver of `self_ty` by
/// address. A newtype qualifies too, although `Type::from_hir` erased it to its inner type.
fn self_shared_by_pointer(method: &HirMethod, self_ty: Option<&Type>, impl_ty: &HirType) -> bool {
    matches!(method.self_param, Some(HirSelfParam::Ref))
        && (matches!(self_ty, Some(Type::Struct(_) | Type::Enum(_)))
            || matches!(impl_ty, HirType::Newtype { .. }))
}

impl<'ctx> CodegenContext<'ctx> {
    /// Lower a free/associated function call. Returns `None` when the callee
    /// returns unit `()`. Such a call is valid only in statement position, where
    /// the result is discarded (see `codegen_call_dispatch`).
    pub(crate) fn codegen_call(
        &mut self,
        func_name: &str,
        args: &[HirExpr],
    ) -> CodegenResult<Option<BasicValueEnum<'ctx>>> {
        let function = *self
            .functions
            .get(func_name)
            .ok_or_else(|| CodegenError::UndefinedFunction(func_name.to_string()))?;

        let mut arg_values = Vec::new();
        let mut passed = Vec::new();
        // A tensor body is MLIR's code, expanded here or not. It reads a function value it
        // is handed without taking ownership of it, so the caller keeps its own.
        let external = self.expanded_calls.contains_key(func_name)
            || self.residency_calls.contains_key(func_name);
        let mark = self.in_flight_mark();
        for (index, arg) in args.iter().enumerate() {
            let val = self.codegen_expr(arg)?;
            if external && self.holds_function(&Type::from_hir(&arg.ty)) {
                if self.is_fresh_value(arg) {
                    self.hold_in_flight(val, &Type::from_hir(&arg.ty));
                }
                passed.push(val);
                arg_values.push(BasicMetadataValueEnum::from(val));
                continue;
            }
            // A by-value argument moves an owned place into the callee, which now owns
            // it; clearing the flag prevents a double drop here. A borrow (`&x`) is not
            // an identifier place, so it is left untouched.
            self.mark_moved_for_drop(arg)?;
            self.hold_in_flight(val, &Type::from_hir(&arg.ty));
            passed.push(val);
            // A call by path passes `&self` as a borrow. A callee that takes its receiver
            // by value (a newtype erased to a scalar, a `Vec` or a tensor) reads through
            // it, and owns nothing.
            let val = match (index, val, function.get_nth_param(0)) {
                (0, BasicValueEnum::PointerValue(ptr), Some(param))
                    if self.value_self.contains(func_name)
                        && matches!(arg.ty, HirType::Reference { .. }) =>
                {
                    self.builder
                        .build_load(param.get_type(), ptr, "deref.self")?
                }
                _ => val,
            };
            arg_values.push(BasicMetadataValueEnum::from(val));
        }
        self.settle_in_flight(mark);

        if let Some((callee, symbol)) = self.expanded_calls.get(func_name).cloned() {
            let result =
                self.emit_external_call(&callee, &symbol, crate::BodyMemory::Host, &passed)?;
            for (arg, value) in args.iter().zip(&passed) {
                self.release_fresh_function(arg, *value)?;
            }
            return Ok(result);
        }
        // A call handed a function value keeps the plain call, which chooses its body per
        // call, and releases a fresh function value after it.
        if let Some((callee, symbol)) = self.residency_calls.get(func_name).cloned()
            && !args
                .iter()
                .any(|arg| self.holds_function(&Type::from_hir(&arg.ty)))
        {
            return self.codegen_residency_call(function, &callee, &symbol, &passed, &arg_values);
        }
        let call_result = self
            .builder
            .build_call(function, &arg_values, "calltmp")
            .map_err(|e| CodegenError::LlvmError(format!("failed to build call: {}", e)))?;
        if external {
            for (arg, value) in args.iter().zip(&passed) {
                self.release_fresh_function(arg, *value)?;
            }
        }

        Ok(call_result.try_as_basic_value().basic())
    }

    /// A call to `function`, a `FollowsOperands` operation with a device and a host body,
    /// as a branch on where its operands live: the device branch calls `function`, and
    /// the host branch expands `symbol`'s body in place, so its result is allocated where
    /// the caller allocates, the arena of a `pool` body included.
    fn codegen_residency_call(
        &mut self,
        function: FunctionValue<'ctx>,
        callee: &neuro_hir::HirFunction,
        symbol: &str,
        passed: &[BasicValueEnum<'ctx>],
        arg_values: &[BasicMetadataValueEnum<'ctx>],
    ) -> CodegenResult<Option<BasicValueEnum<'ctx>>> {
        let current = self.current_function.ok_or_else(|| {
            CodegenError::InternalError("a call outside any function".to_string())
        })?;
        let on_device = self.any_operand_on_device(callee, passed)?;
        let device_block = self.context.append_basic_block(current, "resident.device");
        let host_block = self.context.append_basic_block(current, "resident.host");
        let join = self.context.append_basic_block(current, "resident.join");
        self.builder
            .build_conditional_branch(on_device, device_block, host_block)?;

        self.builder.position_at_end(device_block);
        let device = self
            .builder
            .build_call(function, arg_values, "calltmp")?
            .try_as_basic_value()
            .basic();
        let device_end = self.builder.get_insert_block().unwrap_or(device_block);
        self.builder.build_unconditional_branch(join)?;

        self.builder.position_at_end(host_block);
        let host = self.emit_external_call(callee, symbol, crate::BodyMemory::Host, passed)?;
        let host_end = self.builder.get_insert_block().unwrap_or(host_block);
        self.builder.build_unconditional_branch(join)?;

        self.builder.position_at_end(join);
        match (device, host) {
            (Some(device), Some(host)) => {
                let phi = self
                    .builder
                    .build_phi(device.get_type(), "resident.result")?;
                phi.add_incoming(&[(&device, device_end), (&host, host_end)]);
                Ok(Some(phi.as_basic_value()))
            }
            _ => Ok(None),
        }
    }

    /// Lower a method call, prepending the receiver to the argument list. Returns
    /// `None` when the method returns unit `()`.
    ///
    /// A consuming `self` method takes the value, and owns what it was handed. A `&mut
    /// self` method takes the receiver's storage address (detected by its first LLVM
    /// parameter being a pointer), so field writes in the body propagate back to the
    /// caller. A `&self` method on a struct, enum or newtype takes an address too, so a reference
    /// into `self` points at the caller's value and not at a dead frame.
    pub(crate) fn codegen_method_call(
        &mut self,
        mangled_name: &str,
        receiver: &HirExpr,
        args: &[HirExpr],
    ) -> CodegenResult<Option<BasicValueEnum<'ctx>>> {
        let function = *self
            .functions
            .get(mangled_name)
            .ok_or_else(|| CodegenError::UndefinedFunction(mangled_name.to_string()))?;

        let self_by_pointer = !self.value_self.contains(mangled_name)
            && function
                .get_type()
                .get_param_types()
                .first()
                .is_some_and(|t| t.is_pointer_type());

        let struct_name = mangled_name.split("__").next().unwrap_or(mangled_name);
        let self_arg: BasicValueEnum<'ctx> = if self.shared_pointer_self.contains(mangled_name) {
            self.shared_self_address(receiver, struct_name)?.into()
        } else if self_by_pointer {
            // `&mut self`: pass the receiver place's address (auto-loading through a
            // `&mut Struct` receiver), so the callee writes through to it.
            // A newtype has no LLVM type of its own to name, so its storage is reached as
            // any other place's is.
            let self_ptr = if matches!(receiver.ty.referent(), HirType::Newtype { .. }) {
                self.holder_place_ptr(receiver)?.ok_or_else(|| {
                    CodegenError::UnsupportedType(format!(
                        "a method receiver must be a place, not {:?}",
                        receiver.kind
                    ))
                })?
            } else {
                self.get_struct_ptr_and_type(receiver, struct_name)?.0
            };
            self_ptr.into()
        } else {
            // `&self` / `self`: pass the value, dereferencing a borrow of it. The callee's
            // own first parameter is the value's type, which also covers a newtype, whose
            // name is not an LLVM type of its own.
            let borrowed = matches!(receiver.ty, HirType::Reference { .. });
            match self.codegen_expr(receiver)? {
                BasicValueEnum::PointerValue(ptr) if borrowed => {
                    let self_ty = function
                        .get_type()
                        .get_param_types()
                        .first()
                        .copied()
                        .ok_or_else(|| {
                            CodegenError::InternalError(format!(
                                "method '{}' has no self parameter",
                                mangled_name
                            ))
                        })?;
                    let self_ty = BasicTypeEnum::try_from(self_ty).map_err(|_| {
                        CodegenError::InternalError(format!(
                            "method '{}' takes a self parameter that is not a value",
                            mangled_name
                        ))
                    })?;
                    self.builder.build_load(self_ty, ptr, "deref.self")?
                }
                other => other,
            }
        };

        // A consuming receiver was moved into the callee, which destroys it at its own
        // exit; leaving the caller's drop flag set would release the same value twice.
        let mark = self.in_flight_mark();
        let consumed = self.consuming_self_methods.contains(mangled_name);
        if consumed {
            self.mark_moved_for_drop(receiver)?;
        }
        if consumed || (!self_by_pointer && self.is_fresh_value(receiver)) {
            self.hold_in_flight(self_arg, &Type::from_hir(&receiver.ty));
        }
        let mut arg_values: Vec<BasicMetadataValueEnum> =
            vec![BasicMetadataValueEnum::from(self_arg)];

        for arg in args {
            let val = self.codegen_expr(arg)?;
            // A by-value argument moves an owned place into the callee; the receiver's
            // own ownership was settled above.
            self.mark_moved_for_drop(arg)?;
            self.hold_in_flight(val, &Type::from_hir(&arg.ty));
            arg_values.push(BasicMetadataValueEnum::from(val));
        }
        self.settle_in_flight(mark);

        let call_result = self
            .builder
            .build_call(function, &arg_values, "calltmp")
            .map_err(|e| CodegenError::LlvmError(format!("failed to build method call: {}", e)))?;

        // A by-value `&self` receiver built for the call is owned by nothing once the call
        // returns. A consuming receiver belongs to the callee, and a receiver passed by
        // address was addressed in place, or held to the statement's end when it was built.
        if !self_by_pointer && !consumed {
            self.drop_unbound_temporary(receiver, self_arg)?;
            // A tensor newtype built for the call hands over a buffer nothing else owns,
            // as a borrowed fresh tensor does, so the statement releases it: a reference
            // the method returns into it may be read until then.
            if let (Type::Tensor { .. }, BasicValueEnum::PointerValue(handle)) =
                (Type::from_hir(&receiver.ty), self_arg)
                && self.builds_its_own_buffer(receiver)
                && self.pool_depth == 0
            {
                let cell = self.entry_alloca(handle.get_type(), "self.cell")?;
                self.builder.build_store(cell, handle)?;
                self.hold_to_statement_end(cell, DropTarget::TensorBuffer)?;
            }
        }

        Ok(call_result.try_as_basic_value().basic())
    }

    /// The address a `&self` receiver is passed at. A place is lent where it stands, a
    /// borrow is its own address, and a value built for the call gets a stack slot that
    /// lives to the end of the statement, as a reference into it may.
    fn shared_self_address(
        &mut self,
        receiver: &HirExpr,
        type_name: &str,
    ) -> CodegenResult<PointerValue<'ctx>> {
        let borrowed = matches!(receiver.ty, HirType::Reference { .. });
        if matches!(receiver.kind, HirExprKind::Variable(_)) && !self.is_newtype_value(receiver) {
            return Ok(self.get_struct_ptr_and_type(receiver, type_name)?.0);
        }
        if is_pure_place(receiver)
            && !borrowed
            && let Some(ptr) = self.held_place_ptr(receiver)?
        {
            return Ok(ptr);
        }
        // A tensor newtype's value is itself a pointer (its handle), not its place.
        let tensor_value = !borrowed && matches!(Type::from_hir(&receiver.ty), Type::Tensor { .. });
        match self.codegen_expr(receiver)? {
            BasicValueEnum::PointerValue(ptr) if !tensor_value => Ok(ptr),
            value => {
                let slot = self.stash_unbound_temporary(receiver, value, "self.tmp")?;
                // A tensor newtype built for the call owns a buffer nothing else does, so
                // the statement releases it: a reference the method returns into it may
                // be read until then.
                if tensor_value && self.builds_its_own_buffer(receiver) && self.pool_depth == 0 {
                    self.hold_to_statement_end(slot, DropTarget::TensorBuffer)?;
                }
                Ok(slot)
            }
        }
    }

    /// Whether `receiver` is a newtype, which has no nominal LLVM type to look up.
    fn is_newtype_value(&self, receiver: &HirExpr) -> bool {
        matches!(receiver.ty.referent(), HirType::Newtype { .. })
    }

    /// Declare the LLVM signatures of every supported method in an `impl` block.
    pub(crate) fn declare_impl(
        &mut self,
        impl_def: &HirImpl,
        func_types: &HashMap<String, Type>,
    ) -> CodegenResult<()> {
        let struct_name = impl_def.type_name.clone();
        for method in &impl_def.methods {
            self.declare_method(method, &struct_name, &impl_def.self_type, func_types)?;
        }
        Ok(())
    }

    /// Generate LLVM function bodies for all supported methods in an `impl` block.
    /// Signatures must already be declared (see [`Self::declare_impl`]).
    pub(crate) fn codegen_impl(
        &mut self,
        impl_def: &HirImpl,
        func_types: &HashMap<String, Type>,
    ) -> CodegenResult<()> {
        let struct_name = &impl_def.type_name;
        for method in &impl_def.methods {
            // An owned `self` reaches codegen only on a `Copy` receiver (operator-trait
            // methods); it is emitted like `&self`: the struct is passed by value.
            self.codegen_method(method, struct_name, func_types)?;
        }
        Ok(())
    }

    /// Generate an LLVM function for a single method.
    ///
    /// The method is lowered to a free function under its mangled name
    /// (`StructName__methodName`). The receiver is the first parameter, named `self`: it
    /// is passed by address for `&mut self` and for `&self` on a struct or enum, and by
    /// value otherwise.
    pub(crate) fn declare_method(
        &mut self,
        method: &HirMethod,
        struct_name: &str,
        impl_ty: &HirType,
        func_types: &HashMap<String, Type>,
    ) -> CodegenResult<()> {
        let mangled = format!("{}__{}", struct_name, method.name);

        let func_type_info = func_types
            .get(&mangled)
            .ok_or_else(|| CodegenError::UndefinedFunction(mangled.clone()))?;

        let (param_types, return_type) = match func_type_info {
            Type::Function { params, ret } => (params, &**ret),
            _ => {
                return Err(CodegenError::InternalError(
                    "method type information is not a function type".to_string(),
                ));
            }
        };

        // A borrowed receiver is passed by pointer, so the body's field writes reach the
        // caller's value and a reference into it outlives the call; every other parameter
        // is by value.
        let shared_by_pointer = self_shared_by_pointer(method, param_types.first(), impl_ty);
        if shared_by_pointer {
            let _ = self.shared_pointer_self.insert(mangled.clone());
        }
        let self_by_pointer =
            shared_by_pointer || matches!(method.self_param, Some(HirSelfParam::RefMut));
        if method.self_param.is_some() && !self_by_pointer {
            let _ = self.value_self.insert(mangled.clone());
        }

        let mut llvm_param_types = Vec::new();
        for (i, param_ty) in param_types.iter().enumerate() {
            let llvm_ty: BasicTypeEnum = if i == 0 && self_by_pointer {
                self.context
                    .ptr_type(inkwell::AddressSpace::default())
                    .into()
            } else if let Type::Struct(name) = param_ty {
                self.get_struct_llvm_type(name)?.into()
            } else {
                self.type_mapper.map_type(param_ty)?
            };
            llvm_param_types.push(BasicMetadataTypeEnum::from(llvm_ty));
        }

        let llvm_ret_type = if matches!(return_type, Type::Void) {
            self.context.void_type().fn_type(&llvm_param_types, false)
        } else if let Type::Struct(name) = return_type {
            self.get_struct_llvm_type(name)?
                .fn_type(&llvm_param_types, false)
        } else {
            let ret_basic_type = self.type_mapper.map_type(return_type)?;
            ret_basic_type.fn_type(&llvm_param_types, false)
        };

        let function = self
            .module
            .add_function(&program_symbol(&mangled), llvm_ret_type, None);
        self.functions.insert(mangled.clone(), function);
        Ok(())
    }

    /// Generate code for a method body. Its signature must already be declared
    /// (see [`Self::declare_method`]).
    pub(crate) fn codegen_method(
        &mut self,
        method: &HirMethod,
        struct_name: &str,
        func_types: &HashMap<String, Type>,
    ) -> CodegenResult<()> {
        let mangled = format!("{}__{}", struct_name, method.name);

        let func_type_info = func_types
            .get(&mangled)
            .ok_or_else(|| CodegenError::UndefinedFunction(mangled.clone()))?;

        let (param_types, return_type) = match func_type_info {
            Type::Function { params, ret } => (params, &**ret),
            _ => {
                return Err(CodegenError::InternalError(
                    "method type information is not a function type".to_string(),
                ));
            }
        };

        let self_by_pointer = matches!(method.self_param, Some(HirSelfParam::RefMut))
            || self.shared_pointer_self.contains(&mangled);

        let function = *self
            .functions
            .get(&mangled)
            .ok_or_else(|| CodegenError::UndefinedFunction(mangled.clone()))?;

        let entry = self.context.append_basic_block(function, "entry");
        self.builder.position_at_end(entry);
        self.current_function = Some(function);
        self.borrowed_self = self_by_pointer;
        self.variables.clear();
        self.variable_types.clear();
        // The local type environment is per-body; clear any entries left by a prior item.
        self.type_env.clear();

        // Bind parameters: param[0] is `self` for instance methods.
        let non_self_start = if method.self_param.is_some() { 1 } else { 0 };

        // The receiver's type is the signature's first parameter: a struct or an enum.
        let self_ty = param_types
            .first()
            .cloned()
            .unwrap_or_else(|| Type::Struct(struct_name.to_string()));
        if method.self_param.is_some() {
            // Record `self`'s Neuro type so a `self.field = …` write in a `&mut self`
            // body resolves its struct here, not from the (per-function, possibly
            // stale) type-pass `type_env` left over from another item.
            self.type_env.insert("self".to_string(), self_ty.clone());

            let self_val = function
                .get_nth_param(0)
                .ok_or_else(|| CodegenError::InternalError("missing self parameter".to_string()))?;
            if self_by_pointer {
                // A borrowed receiver: the parameter is already a pointer to the caller's
                // struct. Bind `self` directly to it (no copy) so reads and field
                // writes go through to the caller. The recorded type is the struct
                // (not the pointer), matching how an owned struct binding reads.
                let struct_ty = self.type_mapper.map_type(&self_ty)?;
                self.variables
                    .insert("self".to_string(), self_val.into_pointer_value());
                self.variable_types.insert("self".to_string(), struct_ty);
            } else {
                // A by-value receiver: allocate and store a private copy of the value.
                let self_type = self_val.get_type();
                let alloca = self.builder.build_alloca(self_type, "self")?;
                self.builder.build_store(alloca, self_val)?;
                self.variables.insert("self".to_string(), alloca);
                self.variable_types.insert("self".to_string(), self_type);
            }
        }

        for (i, param) in method.params.iter().enumerate() {
            let param_val = function
                .get_nth_param((non_self_start + i) as u32)
                .ok_or_else(|| CodegenError::InternalError(format!("missing parameter {}", i)))?;
            let param_type = param_val.get_type();
            let alloca = self.builder.build_alloca(param_type, &param.name)?;
            self.builder.build_store(alloca, param_val)?;
            self.variables.insert(param.name.clone(), alloca);
            self.variable_types.insert(param.name.clone(), param_type);
            if let Some(sem_ty) = param_types.get(non_self_start + i) {
                self.type_env.insert(param.name.clone(), sem_ty.clone());
            }
        }

        // Open the method-body drop scope. A by-value `Drop`-typed parameter is moved
        // into the method and owned by it, so it is registered for destruction at method
        // exit, and so is a consuming `self`, which the caller handed over. A borrowed
        // receiver is not: its value stays the caller's.
        self.push_drop_scope();
        if matches!(method.self_param, Some(HirSelfParam::Owned))
            && let Some(alloca) = self.variables.get(SELF_BINDING).copied()
        {
            self.register_owned_binding(SELF_BINDING, alloca, &self_ty)?;
        }
        for (i, param) in method.params.iter().enumerate() {
            if let (Some(param_ty), Some(alloca)) = (
                param_types.get(non_self_start + i).cloned(),
                self.variables.get(&param.name).copied(),
            ) {
                self.register_owned_binding(&param.name, alloca, &param_ty)?;
            }
        }
        self.codegen_body(&method.body, return_type)
    }

    /// Declare a function's LLVM signature (no body) and record it so call sites can
    /// resolve it. Run in a pre-pass over every item before any body is generated, so
    /// that a call resolves regardless of definition order, which is required because a
    /// monomorphized generic instance may be called by, or call, items that
    /// appear before it in the program.
    pub(crate) fn declare_function(
        &mut self,
        func_def: &HirFunction,
        func_types: &HashMap<String, Type>,
    ) -> CodegenResult<()> {
        let func_type_info = func_types
            .get(&func_def.name)
            .ok_or_else(|| CodegenError::UndefinedFunction(func_def.name.clone()))?;

        let (param_types, return_type) = match func_type_info {
            Type::Function { params, ret } => (params, &**ret),
            _ => {
                return Err(CodegenError::InternalError(
                    "function type information is not a function type".to_string(),
                ));
            }
        };

        let mut llvm_param_types = Vec::new();
        for param_ty in param_types {
            let llvm_ty = self.type_mapper.map_type(param_ty)?;
            llvm_param_types.push(BasicMetadataTypeEnum::from(llvm_ty));
        }

        let llvm_ret_type = if matches!(return_type, Type::Void) {
            self.context.void_type().fn_type(&llvm_param_types, false)
        } else {
            let ret_basic_type = self.type_mapper.map_type(return_type)?;
            ret_basic_type.fn_type(&llvm_param_types, false)
        };

        let function =
            self.module
                .add_function(&program_symbol(&func_def.name), llvm_ret_type, None);
        self.functions.insert(func_def.name.clone(), function);
        if func_def
            .params
            .last()
            .is_some_and(|param| param.name == neuro_hir::CALLER_LOCATION_PARAM)
        {
            self.tracks_caller.insert(func_def.name.clone());
        }
        Ok(())
    }

    /// Generate code for a function definition. Its signature must already be declared
    /// (see [`Self::declare_function`]).
    pub(crate) fn codegen_function(
        &mut self,
        func_def: &HirFunction,
        func_types: &HashMap<String, Type>,
    ) -> CodegenResult<()> {
        let func_type_info = func_types
            .get(&func_def.name)
            .ok_or_else(|| CodegenError::UndefinedFunction(func_def.name.clone()))?;

        let (param_types, return_type) = match func_type_info {
            Type::Function { params, ret } => (params, &**ret),
            _ => {
                return Err(CodegenError::InternalError(
                    "function type information is not a function type".to_string(),
                ));
            }
        };

        let function = *self
            .functions
            .get(&func_def.name)
            .ok_or_else(|| CodegenError::UndefinedFunction(func_def.name.clone()))?;

        let entry = self.context.append_basic_block(function, "entry");
        self.builder.position_at_end(entry);

        // Set current function for return statements
        self.current_function = Some(function);
        self.borrowed_self = false;

        self.variables.clear();
        self.variable_types.clear();
        // The local type environment is per-body; clear any entries left by a prior item.
        self.type_env.clear();

        // Allocate and store parameters
        for (i, param) in func_def.params.iter().enumerate() {
            let param_val = function
                .get_nth_param(i as u32)
                .ok_or_else(|| CodegenError::InternalError(format!("missing parameter {}", i)))?;

            let param_type = param_val.get_type();

            let alloca = self
                .builder
                .build_alloca(param_type, &param.name)
                .map_err(|e| {
                    CodegenError::LlvmError(format!("failed to allocate parameter: {}", e))
                })?;

            self.builder.build_store(alloca, param_val).map_err(|e| {
                CodegenError::LlvmError(format!("failed to store parameter: {}", e))
            })?;

            self.variables.insert(param.name.clone(), alloca);
            self.variable_types.insert(param.name.clone(), param_type);
            if let Some(sem_ty) = param_types.get(i) {
                self.type_env.insert(param.name.clone(), sem_ty.clone());
            }
        }

        // Open the function-body drop scope. A by-value parameter that owns heap
        // storage was moved into this function, which now owns it, so it is destroyed
        // at function exit, the same rule the method path applies. Locals are
        // registered as their declarations are lowered.
        self.push_drop_scope();
        for (i, param) in func_def.params.iter().enumerate() {
            if let (Some(param_ty), Some(alloca)) = (
                param_types.get(i).cloned(),
                self.variables.get(&param.name).copied(),
            ) {
                self.register_owned_binding(&param.name, alloca, &param_ty)?;
            }
        }
        self.codegen_body(&func_def.body, return_type)
    }

    /// Lower a function or method body, treating a value-producing tail statement
    /// as the implicit return value.
    ///
    /// A trailing `if/else` acting as the implicit return already arrives as a
    /// `HirStmt::Expr` holding an if-expression: hir-lowering owns that promotion, so
    /// the rule lives in exactly one place.
    /// The caller is responsible for opening the function-body drop scope (and
    /// registering by-value `Drop` parameters into it) before calling this; the
    /// function scope is popped here on the way out. Drops for owned `Drop` bindings
    /// run before every normal return path.
    pub(crate) fn codegen_body(
        &mut self,
        body: &[HirStmt],
        return_type: &Type,
    ) -> CodegenResult<()> {
        // A tail expression whose own type is `void` yields no value, whatever the
        // function returns: a trailing `if` whose every arm ends in `return` is lowered
        // that way. Reading it as the implicit return produces the placeholder that
        // stands in for a void position, and returning that places an `i32` in a
        // function whose return type is anything else. The statement path below is what
        // such a body wants: its blocks all terminate, and the dead merge block after
        // them is closed with `unreachable`.
        let tail_is_value = !matches!(return_type, Type::Void)
            && matches!(body.last(), Some(HirStmt::Expr(e)) if !matches!(e.ty, HirType::Void));

        if tail_is_value {
            for stmt in &body[..body.len() - 1] {
                self.codegen_stmt(stmt)?;
            }
            // A preceding statement may have diverged (e.g. an unconditional `panic`),
            // terminating the block before the tail expression. Skip the tail and the
            // return in that case: there is no live block to emit into.
            if !self.current_block_terminated() {
                let tail = body.last();
                let ret_val = match tail {
                    Some(HirStmt::Expr(expr)) => self.codegen_expr(expr)?,
                    _ => {
                        return Err(CodegenError::InternalError(
                            "tail statement is not value-producing".to_string(),
                        ));
                    }
                };
                // The tail expression itself may diverge (`func f() -> i32 { panic("x") }`),
                // in which case the block is already terminated and `ret_val` is a discarded
                // placeholder, so do not append a `ret` after the `unreachable`.
                if !self.current_block_terminated() {
                    // A tail `HirStmt::Expr(<place>)` is an implicit return that moves the
                    // place out, so it must not be dropped here.
                    if let Some(HirStmt::Expr(expr)) = tail {
                        self.mark_moved_for_drop(expr)?;
                    }
                    self.emit_drops_through(0)?;
                    self.builder.build_return(Some(&ret_val))?;
                }
            }
        } else {
            for stmt in body {
                self.codegen_stmt(stmt)?;
            }

            // Ensure every basic block has a terminator (LLVM verifier requirement).
            // If the current block has no terminator it is either dead code (a merge
            // block whose predecessors all returned/broke) or a genuine missing return.
            // In both cases we emit `unreachable`; dead blocks are eliminated by LLVM
            // later, while genuine missing returns produce undefined behaviour. The
            // correct long-term fix is return-path analysis in semantic analysis.
            if let Some(current_bb) = self.builder.get_insert_block()
                && current_bb.get_terminator().is_none()
            {
                if matches!(return_type, Type::Void) {
                    self.emit_drops_through(0)?;
                    self.builder.build_return(None).map_err(|e| {
                        CodegenError::LlvmError(format!("failed to build void return: {}", e))
                    })?;
                } else {
                    self.builder.build_unreachable().map_err(|e| {
                        CodegenError::LlvmError(format!(
                            "failed to build unreachable terminator: {}",
                            e
                        ))
                    })?;
                }
            }
        }

        self.pop_drop_scope();
        Ok(())
    }
}
