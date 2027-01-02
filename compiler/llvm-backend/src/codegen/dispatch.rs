// Dynamic dispatch: vtable emission, trait-object construction, and virtual calls.
//
// Static dispatch (`impl Trait`) needs nothing here: it is monomorphized away before the
// HIR reaches this backend. Dynamic dispatch is the one place the compiler emits a runtime
// method table: a `&dyn Trait` is a `{ data ptr, vtable ptr }` fat pointer, and a call
// through it loads a fixed slot from the vtable and jumps.

use inkwell::AddressSpace;
use inkwell::types::{BasicType, BasicTypeEnum};
use inkwell::values::*;
use neuro_hir::{HirExpr, HirExprKind, HirImpl, HirItem, HirMethod, HirSelfParam, HirType};
use std::collections::HashMap;

use crate::codegen::context::CodegenContext;
use crate::errors::{CodegenError, CodegenResult};
use crate::types::Type;

/// Separator between the components of a vtable thunk's symbol name. Distinct from the
/// `__` method mangle so a thunk can never collide with a user method.
const THUNK_MARKER: &str = "__vt__";
/// The suffix hir-lowering puts on a method it supplies for a `&dyn Trait` vtable.
const SUPPLIED_SUFFIX: &str = "$dyn";

impl<'ctx> CodegenContext<'ctx> {
    /// Emit a vtable for every `impl Trait for Type` whose trait is a declared trait.
    ///
    /// Runs after all methods are declared (their signatures must exist) and before any
    /// body is generated, so a `&dyn Trait` construction anywhere in the module finds its
    /// table already emitted regardless of item order.
    pub(crate) fn emit_vtables(&mut self, items: &[HirItem]) -> CodegenResult<()> {
        let impls: Vec<&HirImpl> = items
            .iter()
            .filter_map(|item| match item {
                HirItem::Impl(impl_def) => Some(impl_def),
                _ => None,
            })
            .collect();
        let mut methods: HashMap<&str, Vec<&HirMethod>> = HashMap::new();
        for impl_def in &impls {
            methods
                .entry(&impl_def.type_name)
                .or_default()
                .extend(&impl_def.methods);
        }
        for impl_def in impls {
            let Some(trait_name) = impl_def.trait_name.clone() else {
                continue;
            };
            // Compiler-known lang-item traits (`Drop`, the operator traits) are not
            // user-declared and are never used as trait objects, so they get no vtable.
            if !self.trait_methods.contains_key(&trait_name) {
                continue;
            }
            let type_methods = methods.get(impl_def.type_name.as_str());
            let type_methods = type_methods.map_or(&[][..], Vec::as_slice);
            self.emit_vtable_for(&trait_name, &impl_def.type_name, type_methods)?;
        }
        Ok(())
    }

    /// Emit one concrete type's method table for one trait: a thunk per slot, in the
    /// trait's slot order, collected into a private global array of pointers. A slot can
    /// belong to a supertrait, so `type_methods` is every method the type has. After the
    /// slots come the type's tables for each supertrait, in `trait_supertraits` order,
    /// which an upcast loads: one load at any depth, where a table holding only its
    /// direct supertraits' would take one per level.
    ///
    /// A type with no method for a slot gets no table: the supertrait is derived, whose
    /// methods exist only when a coercion to the trait object asked lowering to supply
    /// them. Without that coercion nothing reads the table; with it, a slot is never empty.
    fn emit_vtable_for(
        &mut self,
        trait_name: &str,
        type_name: &str,
        type_methods: &[&HirMethod],
    ) -> CodegenResult<()> {
        let type_name = type_name.to_string();
        let key = (trait_name.to_string(), type_name.clone());
        if self.vtables.contains_key(&key) {
            return Ok(());
        }
        let method_order = self
            .trait_methods
            .get(trait_name)
            .cloned()
            .unwrap_or_default();

        let mut slots: Vec<BasicValueEnum<'ctx>> = Vec::with_capacity(method_order.len());
        for method_name in &method_order {
            // A derived or builtin implementor's impl is supplied by lowering, its
            // methods suffixed so the type keeps no method of the trait's name.
            let supplied = format!("{}{}", method_name, SUPPLIED_SUFFIX);
            let Some(method) = type_methods
                .iter()
                .find(|m| &m.name == method_name || m.name == supplied)
            else {
                return Ok(());
            };
            // An associated function has no receiver to dispatch on, so its trait is not
            // object-safe and no trait object can reach the table.
            if method.self_param.is_none() {
                return Ok(());
            }
            let thunk = self.emit_vtable_thunk(trait_name, &type_name, &method.name, method)?;
            slots.push(thunk.as_global_value().as_pointer_value().into());
        }
        let ptr_ty = self.context.ptr_type(AddressSpace::default());
        let supertraits = self
            .trait_supertraits
            .get(trait_name)
            .cloned()
            .unwrap_or_default();
        for sup in &supertraits {
            // A lang-item supertrait (`Drop`, an operator trait) has no table and no
            // trait object, so no upcast reads its entry.
            let table = if self.trait_methods.contains_key(sup) {
                self.emit_vtable_for(sup, &type_name, type_methods)?;
                self.vtables
                    .get(&(sup.clone(), type_name.clone()))
                    .map(|global| global.as_pointer_value())
            } else {
                None
            };
            slots.push(table.unwrap_or_else(|| ptr_ty.const_null()).into());
        }

        let array_ty = ptr_ty.array_type(slots.len() as u32);
        let entries: Vec<PointerValue<'ctx>> =
            slots.into_iter().map(|v| v.into_pointer_value()).collect();
        let global = self.module.add_global(
            array_ty,
            None,
            &format!("neuro_vtable__{}__{}", trait_name, type_name),
        );
        global.set_initializer(&ptr_ty.const_array(&entries));
        global.set_constant(true);
        global.set_linkage(inkwell::module::Linkage::Private);
        self.vtables.insert(key, global);
        Ok(())
    }

    /// Emit the thunk that adapts one concrete method to the uniform vtable calling
    /// convention `(ptr self, args...) -> ret`.
    ///
    /// The adaptation is needed because a receiver passed by value arrives as the struct
    /// itself, while a trait object only ever holds a pointer to it. The thunk loads the
    /// receiver in that case and forwards; a pointer-passed receiver is forwarded unchanged.
    fn emit_vtable_thunk(
        &mut self,
        trait_name: &str,
        type_name: &str,
        method_name: &str,
        method: &neuro_hir::HirMethod,
    ) -> CodegenResult<FunctionValue<'ctx>> {
        let thunk_name = format!(
            "{}{}{}{}{}",
            type_name, THUNK_MARKER, trait_name, THUNK_MARKER, method_name
        );
        if let Some(existing) = self.module.get_function(&thunk_name) {
            return Ok(existing);
        }

        let target_name = format!("{}__{}", type_name, method_name);
        let target = *self
            .functions
            .get(&target_name)
            .ok_or_else(|| CodegenError::UndefinedFunction(target_name.clone()))?;

        let ptr_ty = self.context.ptr_type(AddressSpace::default());
        let mut param_types: Vec<inkwell::types::BasicMetadataTypeEnum<'ctx>> = vec![ptr_ty.into()];
        for param in &method.params {
            let ty = Type::from_hir(&param.ty);
            param_types.push(self.type_mapper.map_type(&ty)?.into());
        }

        let ret_ty = Type::from_hir(&method.return_type);
        let fn_type = if matches!(ret_ty, Type::Void) {
            self.context.void_type().fn_type(&param_types, false)
        } else {
            self.type_mapper
                .map_type(&ret_ty)?
                .fn_type(&param_types, false)
        };
        let thunk = self.module.add_function(&thunk_name, fn_type, None);
        thunk.set_linkage(inkwell::module::Linkage::Private);

        // The thunk is emitted with its own builder position; save and restore the
        // caller's insertion point so vtable emission can run mid-module.
        let saved_block = self.builder.get_insert_block();
        let entry = self.context.append_basic_block(thunk, "entry");
        self.builder.position_at_end(entry);

        let self_ptr = thunk
            .get_nth_param(0)
            .ok_or_else(|| CodegenError::InternalError("thunk lost its self parameter".into()))?
            .into_pointer_value();

        // A `&mut self` receiver, and a `&self` one on a struct, enum or newtype, is already
        // pointer-passed; every other receiver is by value.
        let self_arg: BasicMetadataValueEnum<'ctx> =
            if matches!(method.self_param, Some(HirSelfParam::RefMut))
                || self.shared_pointer_self.contains(&target_name)
            {
                self_ptr.into()
            } else {
                // The target's own receiver type, which a newtype has although its name
                // is no LLVM type.
                let self_ty = target
                    .get_type()
                    .get_param_types()
                    .first()
                    .copied()
                    .and_then(|t| BasicTypeEnum::try_from(t).ok())
                    .ok_or_else(|| {
                        CodegenError::InternalError(format!(
                            "method '{}' takes no value receiver",
                            target_name
                        ))
                    })?;
                self.builder
                    .build_load(self_ty, self_ptr, "dyn.self")?
                    .into()
            };

        let mut call_args: Vec<BasicMetadataValueEnum<'ctx>> = vec![self_arg];
        for i in 0..method.params.len() {
            let arg = thunk.get_nth_param((i + 1) as u32).ok_or_else(|| {
                CodegenError::InternalError("thunk lost a forwarded parameter".into())
            })?;
            call_args.push(arg.into());
        }

        let call = self.builder.build_call(target, &call_args, "dyn.fwd")?;
        match call.try_as_basic_value().basic() {
            Some(value) => {
                self.builder.build_return(Some(&value))?;
            }
            None => {
                self.builder.build_return(None)?;
            }
        }

        if let Some(block) = saved_block {
            self.builder.position_at_end(block);
        }
        Ok(thunk)
    }

    /// The address of the `string` place `operand`.
    fn string_place_address(&mut self, operand: &HirExpr) -> CodegenResult<PointerValue<'ctx>> {
        if let HirExprKind::Variable(name) = &operand.kind {
            return self
                .variables
                .get(name)
                .copied()
                .ok_or_else(|| CodegenError::UndefinedVariable(name.clone()));
        }
        self.held_place_ptr(operand)?.ok_or_else(|| {
            CodegenError::InternalError("a `&string` trait object has no place".to_string())
        })
    }

    /// Lower the unsizing coercion `&T` → `&dyn Trait`: pair the concrete
    /// reference with the `(trait, T)` vtable to form the `{ data, vtable }` fat pointer.
    /// From a `&dyn Sub`, the upcast keeps the data pointer and swaps in the supertrait's
    /// table, which the subtrait's table stores.
    pub(crate) fn codegen_dyn_coerce(
        &mut self,
        value: &HirExpr,
        target_ty: &Type,
    ) -> CodegenResult<BasicValueEnum<'ctx>> {
        let Type::Reference { inner, .. } = target_ty else {
            return Err(CodegenError::InternalError(
                "trait-object coercion target is not a reference".into(),
            ));
        };
        let Type::DynObject(trait_name) = inner.as_ref() else {
            return Err(CodegenError::InternalError(
                "trait-object coercion target is not a trait object".into(),
            ));
        };
        if let HirType::DynObject(sub, _) = value.ty.referent() {
            return self.codegen_dyn_upcast(value, sub, trait_name);
        }

        // A newtype's name keys its vtable, and `Type::from_hir` would erase it to the
        // inner type, so the HIR type is read first.
        // A builtin implementor's supplied impl is keyed by the type as written.
        let concrete = Type::from_hir(&value.ty);
        let type_name = match (value.ty.referent(), concrete.referent()) {
            (neuro_hir::HirType::Newtype { name, .. }, _) => name.clone(),
            (_, Type::Struct(name) | Type::Enum(name)) => name.clone(),
            (other, _) => other.to_string(),
        };

        let vtable = *self
            .vtables
            .get(&(trait_name.clone(), type_name.clone()))
            .ok_or_else(|| {
                CodegenError::InternalError(format!(
                    "no vtable emitted for `impl {} for {}`",
                    trait_name, type_name
                ))
            })?;

        // A `&string` is the fat pointer itself, so lowering admitted only a borrow of a
        // place, whose address is the data pointer the thunk reads the `string` through.
        let data_ptr = match &value.kind {
            HirExprKind::Reference { operand, .. } if matches!(operand.ty, HirType::String) => {
                self.string_place_address(operand)?.into()
            }
            _ => self.codegen_expr(value)?,
        };
        let BasicValueEnum::PointerValue(data_ptr) = data_ptr else {
            return Err(CodegenError::InternalError(
                "trait-object data operand did not lower to a pointer".into(),
            ));
        };

        let fat_ty = self.type_mapper.dyn_ref_type();
        let with_data = self
            .builder
            .build_insert_value(fat_ty.get_undef(), data_ptr, 0, "dyn.data")?
            .into_struct_value();
        let fat = self
            .builder
            .build_insert_value(with_data, vtable.as_pointer_value(), 1, "dyn.obj")?
            .into_struct_value();
        Ok(fat.into())
    }

    /// `&dyn sub` → `&dyn sup`: load `sup`'s table from the entry `sub`'s table keeps for
    /// it past the method slots.
    fn codegen_dyn_upcast(
        &mut self,
        value: &HirExpr,
        sub: &str,
        sup: &str,
    ) -> CodegenResult<BasicValueEnum<'ctx>> {
        let slots = self.trait_methods.get(sub).map_or(0, Vec::len);
        let entry = self
            .trait_supertraits
            .get(sub)
            .and_then(|sups| sups.iter().position(|s| s == sup))
            .ok_or_else(|| {
                CodegenError::InternalError(format!("trait '{sub}' has no supertrait '{sup}'"))
            })?;
        let BasicValueEnum::StructValue(fat) = self.codegen_expr(value)? else {
            return Err(CodegenError::InternalError(
                "trait-object upcast operand did not lower to a fat pointer".into(),
            ));
        };
        let vtable_ptr = self
            .builder
            .build_extract_value(fat, 1, "dyn.up.vt")?
            .into_pointer_value();
        let ptr_ty = self.context.ptr_type(AddressSpace::default());
        // SAFETY: `emit_vtable_for` lays out every table of `sub` as its method slots then
        // one entry per trait in `trait_supertraits[sub]`, so `slots + entry` is in bounds.
        let entry_ptr = unsafe {
            self.builder.build_in_bounds_gep(
                ptr_ty,
                vtable_ptr,
                &[self
                    .context
                    .i32_type()
                    .const_int((slots + entry) as u64, false)],
                "dyn.up.slot",
            )?
        };
        let sup_table = self.builder.build_load(ptr_ty, entry_ptr, "dyn.up.table")?;
        let fat = self
            .builder
            .build_insert_value(fat, sup_table, 1, "dyn.up")?
            .into_struct_value();
        Ok(fat.into())
    }

    /// Lower a method call through a trait object: load the method pointer from
    /// the receiver's vtable slot and call it indirectly, passing the data pointer as
    /// `self`. The slot index is the method's position in the trait's declaration order,
    /// identical across every implementor.
    pub(crate) fn codegen_dyn_method_call(
        &mut self,
        trait_name: &str,
        method: &str,
        receiver: &HirExpr,
        args: &[HirExpr],
        result_ty: &Type,
    ) -> CodegenResult<Option<BasicValueEnum<'ctx>>> {
        let slot = self
            .trait_methods
            .get(trait_name)
            .and_then(|ms| ms.iter().position(|m| m == method))
            .ok_or_else(|| {
                CodegenError::InternalError(format!(
                    "trait '{}' has no method '{}' in its vtable layout",
                    trait_name, method
                ))
            })?;

        let fat = self.codegen_expr(receiver)?;
        let BasicValueEnum::StructValue(fat) = fat else {
            return Err(CodegenError::InternalError(
                "trait-object receiver did not lower to a fat pointer".into(),
            ));
        };
        let data_ptr = self
            .builder
            .build_extract_value(fat, 0, "dyn.recv.data")?
            .into_pointer_value();
        let vtable_ptr = self
            .builder
            .build_extract_value(fat, 1, "dyn.recv.vt")?
            .into_pointer_value();

        let ptr_ty = self.context.ptr_type(AddressSpace::default());
        // SAFETY: the vtable is a private constant array emitted by `emit_vtable_for`
        // with one slot per trait method, and `slot` came from that same method list, so
        // the index is always within the allocation.
        let slot_ptr = unsafe {
            self.builder.build_in_bounds_gep(
                ptr_ty,
                vtable_ptr,
                &[self.context.i32_type().const_int(slot as u64, false)],
                "dyn.slot",
            )?
        };
        let fn_ptr = self
            .builder
            .build_load(ptr_ty, slot_ptr, "dyn.fn")?
            .into_pointer_value();

        // The arguments' ownership is a direct call's: a by-value argument moves into
        // the callee, which keeps or destroys it.
        let mut call_args: Vec<BasicMetadataValueEnum<'ctx>> = vec![data_ptr.into()];
        let mut param_types: Vec<inkwell::types::BasicMetadataTypeEnum<'ctx>> = vec![ptr_ty.into()];
        let mark = self.in_flight_mark();
        for arg in args {
            let value = self.codegen_expr(arg)?;
            self.mark_moved_for_drop(arg)?;
            self.hold_in_flight(value, &Type::from_hir(&arg.ty));
            param_types.push(value.get_type().into());
            call_args.push(value.into());
        }
        self.settle_in_flight(mark);

        let fn_type = if matches!(result_ty, Type::Void) {
            self.context.void_type().fn_type(&param_types, false)
        } else {
            self.type_mapper
                .map_type(result_ty)?
                .fn_type(&param_types, false)
        };

        let call = self
            .builder
            .build_indirect_call(fn_type, fn_ptr, &call_args, "dyn.call")?;
        Ok(call.try_as_basic_value().basic())
    }
}
