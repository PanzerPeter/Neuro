// Codegen for expressions: top-level dispatch and shared helpers.
// Category implementations live in the sibling submodules below; each adds
// methods to the same `impl CodegenContext` block (Rust allows split impls).

mod arrays;
mod binary;
mod char_at;
mod char_slice;
mod control_flow;
mod elementwise_math;
mod enums;
mod format_float;
mod format_helpers;
mod format_layout;
mod fp8;
pub(crate) mod interp;
mod literals;
pub(crate) mod matches;
mod methods;
mod slices;
mod string_parse;
mod struct_eq;
mod tensor_bytes;
mod tensor_grad;
mod tensor_index;
mod tensor_rng;
mod tensors;
mod tuples;
mod unary;

use inkwell::types::BasicTypeEnum;
use inkwell::values::*;
use neuro_hir::{HirExpr, HirExprKind, HirType};

use crate::codegen::context::{BuiltinMethod, CodegenContext, DropTarget, resolve_builtin_method};
use crate::codegen::drops::is_pure_place;
use crate::errors::{CodegenError, CodegenResult};
use crate::types::Type;

/// The method `Hashable` declares, which the compiler answers itself for a type that
/// implements the trait with no method of its own.
const HASH_METHOD: &str = "hash";

/// The prelude's draw intrinsic, `__philox(key, stream, position)`, emitted inline.
const PHILOX_INTRINSIC: &str = "__philox";

/// Row-major element strides for `shape`: the distance between neighbouring elements
/// along each axis, in elements (the product of every extent below it), which is also
/// how DLPack counts them.
pub(super) fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for axis in (0..shape.len().saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * shape[axis + 1];
    }
    strides
}

/// What reaching a tensor operation means here: `hir-lowering` outlines every one into a
/// function whose body `mlir-backend` computes, so one left inline is a compiler bug.
pub(crate) fn computed_in_mlir(what: &str) -> CodegenError {
    CodegenError::InternalError(format!(
        "{what} reached the LLVM backend: every tensor operation is computed in MLIR"
    ))
}

impl<'ctx> CodegenContext<'ctx> {
    /// Generate code for an expression. The HIR carries the resolved type on every
    /// node (`expr.ty`), so the backend reads it directly instead of consulting a
    /// span-keyed side table.
    ///
    /// An expression that never produces its value (`panic("x")` as an argument) still
    /// answers with one of the type its reader expects, in a block nothing reaches.
    pub(crate) fn codegen_expr(&mut self, expr: &HirExpr) -> CodegenResult<BasicValueEnum<'ctx>> {
        let value = self.codegen_expr_kind(expr)?;
        if !self.current_block_terminated() {
            return Ok(value);
        }
        self.open_dead_block()?;
        // A position that takes any integer type, an index or a range bound, gives none.
        if matches!(expr.ty, neuro_hir::HirType::Void) {
            return Ok(value);
        }
        let ty = self.get_any_llvm_type(&Type::from_hir(&expr.ty))?;
        Ok(ty.const_zero())
    }

    fn codegen_expr_kind(&mut self, expr: &HirExpr) -> CodegenResult<BasicValueEnum<'ctx>> {
        match &expr.kind {
            HirExprKind::TensorExtent { tensor, axis } => self.codegen_tensor_extent(tensor, *axis),
            HirExprKind::Cast { value } => {
                if matches!(expr.ty, neuro_hir::HirType::Tensor { .. }) {
                    return Err(computed_in_mlir("a tensor `.cast`"));
                }
                let target_ty = Type::from_hir(&expr.ty);
                self.codegen_cast(value, &target_ty)
            }
            HirExprKind::Literal(lit) => self.codegen_literal(lit, &Type::from_hir(&expr.ty)),
            HirExprKind::InterpString { parts } => self.codegen_interp_string(parts),
            HirExprKind::Variable(name) => self.codegen_identifier(name),
            HirExprKind::Binary { op, left, right } => {
                // A tensor operator allocates a fresh buffer and loops, so it is the one
                // binary node whose lowering is decided by the RESULT type: either operand
                // may be the scalar being broadcast across it.
                if matches!(expr.ty, neuro_hir::HirType::Tensor { .. }) {
                    return Err(computed_in_mlir("a tensor operator"));
                }
                // `codegen_binary` dispatches on the left-operand type (instruction
                // width / signedness), which is the operand's own type rather than the
                // expression's result type (e.g. `Bool` for a comparison).
                let left_ty = Type::from_hir(&left.ty);
                self.codegen_binary(left, *op, right, &left_ty, expr.span.start)
            }
            HirExprKind::Unary { op, operand } => {
                let operand_ty = Type::from_hir(&operand.ty);
                self.codegen_unary(*op, operand, &operand_ty, expr.span.start)
            }
            HirExprKind::Call { callee, args } => {
                // In value position a unit-returning call is an error: there is no
                // value to bind. Statement position discards the result instead
                // (see `codegen_call_dispatch` callers in `codegen_stmt`).
                self.codegen_call_dispatch(callee, args, &expr.span)?
                    .ok_or_else(|| {
                        CodegenError::InternalError(
                            "function call returned void when value expected".to_string(),
                        )
                    })
            }

            HirExprKind::Path { .. } => {
                // A path expression used outside of a call position has no value
                // representation at runtime; semantic analysis should have caught this.
                Err(CodegenError::InternalError(
                    "path expression used outside of call position".to_string(),
                ))
            }

            // A `@kernel` body is lowered by the GPU path, never here.
            HirExprKind::GridPosition { .. } => Err(CodegenError::InternalError(
                "a grid position outside a `@kernel` body".to_string(),
            )),
            HirExprKind::KernelPartition { .. } => Err(CodegenError::InternalError(
                "a `partition` outside a `@kernel` body".to_string(),
            )),

            HirExprKind::StructLiteral { name, fields, base } => {
                self.codegen_struct_literal(name, fields, base.as_deref())
            }

            HirExprKind::FieldAccess { object, field } => {
                // A `&Struct` receiver auto-derefs to read a field of the referent.
                let struct_name = match object.ty.referent() {
                    neuro_hir::HirType::Struct(n) => n.clone(),
                    other => {
                        return Err(CodegenError::InternalError(format!(
                            "field access on non-struct type: {}",
                            other
                        )));
                    }
                };
                self.codegen_field_access(object, field, &struct_name)
            }

            HirExprKind::If {
                condition,
                then_block,
                else_if_blocks,
                else_block,
            } => {
                let result_ty = Type::from_hir(&expr.ty);
                self.codegen_if_expr(
                    condition,
                    then_block,
                    else_if_blocks,
                    else_block,
                    &result_ty,
                )
            }

            HirExprKind::Block { stmts } => {
                self.codegen_block_expr(stmts, !matches!(expr.ty, HirType::Void))
            }

            // A `loop` in value position lowers like the statement form, but
            // its `break v` result is loaded and returned. A unit loop (no value
            // `break`) yields the placeholder used elsewhere for void positions.
            HirExprKind::Loop { label, body } => {
                let result_ty = Type::from_hir(&expr.ty);
                let value = self.codegen_loop(label.as_deref(), body, &result_ty)?;
                Ok(value.unwrap_or_else(|| self.context.i32_type().const_int(0, false).into()))
            }

            // `unsafe` is inert: lower its body identically to a bare block.
            HirExprKind::Unsafe { stmts } => {
                self.codegen_block_expr(stmts, !matches!(expr.ty, HirType::Void))
            }

            // A `pool` yields unit; its value is the arena region around the body.
            HirExprKind::Pool { stmts, routed, .. } => self.codegen_pool_expr(stmts, routed),

            // Borrow `&place` / `&mut place`: the value of the borrow is
            // the storage pointer of the place. Every local/parameter is an alloca, so
            // its address is exactly the pointer already held in `variables`. Mutability
            // is a compile-time-only distinction for every referent but `string`, whose
            // immutable borrow is the fat pointer by value (see `TypeMapper::map_type`).
            HirExprKind::Reference { operand, .. } => {
                self.codegen_reference(operand, &Type::from_hir(&expr.ty))
            }
            // Unsizing coercion `&T` → `&dyn Trait`: build the fat pointer that
            // pairs the concrete reference with that type's vtable for the trait.
            HirExprKind::DynCoerce { value } => {
                let target_ty = Type::from_hir(&expr.ty);
                self.codegen_dyn_coerce(value, &target_ty)
            }
            // Unsizing coercion `&[T; N]` / `&Vec<T>` → `&[T]`: pair the container's
            // buffer address with its element count.
            HirExprKind::SliceCoerce { value } => self.codegen_slice_coerce(value),

            // Dereference `*operand`: load the referent through the reference.
            // The result type `T` is exactly this expression's type.
            HirExprKind::Deref { operand } => {
                let referent_ty = Type::from_hir(&expr.ty);
                self.codegen_deref(operand, &referent_ty)
            }

            // A range `a..b` is not a value: it is consumed directly by
            // `string.slice`'s lowering. Semantic analysis rejects any other position,
            // so reaching the general expression path here is an internal inconsistency.
            HirExprKind::Range { .. } => Err(CodegenError::InternalError(
                "range expression reached codegen outside a slice argument".into(),
            )),

            // Array literal `[e0, ...]` and indexing `object[index]`.
            HirExprKind::ArrayLiteral { elements } => {
                let array_ty = Type::from_hir(&expr.ty);
                self.codegen_array_literal(elements, &array_ty)
            }
            // Tensor construction: a coerced literal, a fill, the identity
            // matrix, or a normally distributed fill.
            HirExprKind::TensorLiteral { elements } => {
                let tensor_ty = Type::from_hir(&expr.ty);
                self.codegen_tensor_literal(elements, &tensor_ty)
            }
            HirExprKind::TensorFill { value, dims } => {
                let tensor_ty = Type::from_hir(&expr.ty);
                self.codegen_tensor_fill(value, dims, &tensor_ty, expr.span.start)
            }
            HirExprKind::TensorSquare { kind, dims } => {
                let tensor_ty = Type::from_hir(&expr.ty);
                self.codegen_tensor_square(*kind, dims, &tensor_ty, expr.span.start)
            }
            HirExprKind::TensorRandom {
                rng,
                distribution,
                first,
                second,
                dims,
            } => {
                let tensor_ty = Type::from_hir(&expr.ty);
                self.codegen_tensor_random(
                    rng,
                    *distribution,
                    first,
                    second,
                    dims,
                    &tensor_ty,
                    expr.span.start,
                )
            }
            // An element read `t[i, j]`; a slice is computed in MLIR.
            HirExprKind::TensorIndex { object, axes } => {
                if matches!(expr.ty, neuro_hir::HirType::Tensor { .. }) {
                    return Err(computed_in_mlir("a tensor slice"));
                }
                let result_ty = Type::from_hir(&expr.ty);
                self.codegen_tensor_element(object, axes, &result_ty, expr.span.start)
            }
            HirExprKind::TensorReduce { .. } => Err(computed_in_mlir("a tensor reduction")),
            HirExprKind::TensorSelect { .. } => Err(computed_in_mlir("`.select`")),
            HirExprKind::TensorEinsum { .. } => Err(computed_in_mlir("`einsum`")),
            HirExprKind::TensorApply { .. } => Err(computed_in_mlir("a tensor traversal")),
            HirExprKind::TensorSort { .. } => Err(computed_in_mlir("a tensor sort")),
            HirExprKind::TensorJoin { .. } => Err(computed_in_mlir("a tensor join")),
            HirExprKind::TensorGather { .. } => Err(computed_in_mlir("a `.gather`")),
            // `.exp()`, `.sin()`, `.pow(p)`, `.clamp(lo, hi)` and the rest on a scalar.
            HirExprKind::Math { op, operand, args } => {
                if matches!(expr.ty, neuro_hir::HirType::Tensor { .. }) {
                    return Err(computed_in_mlir("elementwise math on a tensor"));
                }
                self.codegen_math(*op, operand, args)
            }
            // `.reshape(...)` / `.flatten(...)`, which keep the element order; a permuting
            // `.t()` / `.permute(...)` is computed in MLIR.
            HirExprKind::TensorShapeCast {
                receiver,
                permutation,
                dims,
            } => {
                if permutation.is_some() {
                    return Err(computed_in_mlir("a permuting shape cast"));
                }
                let result_ty = Type::from_hir(&expr.ty);
                self.codegen_tensor_redescribe(receiver, &result_ty, dims)
            }
            HirExprKind::TensorDetach { receiver } => self.codegen_tensor_detach(receiver),

            HirExprKind::Index { object, index } => {
                let obj_ty = Type::from_hir(&object.ty);
                if matches!(obj_ty.referent(), Type::Collection { .. }) {
                    return self.codegen_vec_index(object, &obj_ty, index, expr.span.start);
                }
                if matches!(obj_ty.referent(), Type::Slice(_)) {
                    return self.codegen_slice_index(object, index, &obj_ty, expr.span.start);
                }
                self.codegen_index(object, index, &obj_ty, &expr.span)
            }

            // `Vec::new()` / `HashMap::new()` / `BTreeMap::new()`.
            HirExprKind::CollectionNew { capacity } => {
                self.codegen_collection_new(capacity.as_deref(), &Type::from_hir(&expr.ty))
            }

            // Tuple literal `(e0, ...)` and element access `object.N`.
            HirExprKind::TupleLiteral { elements } => {
                let tuple_ty = Type::from_hir(&expr.ty);
                self.codegen_tuple_literal(elements, &tuple_ty)
            }
            HirExprKind::TupleIndex { object, index } => self.codegen_tuple_index(object, *index),

            // Newtype construction and inner access are transparent: a newtype
            // is representationally identical to its inner type, so both lower to the
            // inner value unchanged.
            HirExprKind::NewtypeConstruct { value, .. } => self.codegen_expr(value),
            HirExprKind::NewtypeAccess { object } => {
                let value = self.codegen_expr(object)?;
                // Through a borrow (`m.0` on `m: &Meters`) the operand is the newtype's
                // address, so the inner value is loaded from it. An inner type that is
                // a tensor handle is the value already.
                let inner_ty = self.get_any_llvm_type(&Type::from_hir(&expr.ty))?;
                let handle = inner_ty.is_pointer_type()
                    && !matches!(expr.ty, neuro_hir::HirType::Reference { .. });
                match value {
                    BasicValueEnum::PointerValue(ptr)
                        if matches!(object.ty, neuro_hir::HirType::Reference { .. }) && !handle =>
                    {
                        Ok(self.builder.build_load(inner_ty, ptr, "newtype.inner")?)
                    }
                    other => Ok(other),
                }
            }

            // Array rest remainder `..rest` from a destructuring desugar.
            HirExprKind::ArrayRest { array, start } => {
                let rest_ty = Type::from_hir(&expr.ty);
                self.codegen_array_rest(array, *start, &rest_ty)
            }

            // Enum construction `E::V` / `E::V(..)` / `E::V { .. }`.
            HirExprKind::EnumConstruct {
                enum_name,
                tag,
                payload,
                ..
            } => self.codegen_enum_construct(enum_name, *tag, payload),

            // Pattern matching `match scrutinee { ... }`.
            HirExprKind::Match { scrutinee, arms } => {
                let result_ty = Type::from_hir(&expr.ty);
                self.codegen_match(scrutinee, arms, &result_ty)
            }

            // A closure value: build its `{ fn_ptr, env_ptr }` fat pointer.
            HirExprKind::Closure { name, captures } => {
                self.codegen_closure_value(name, captures, expr.span)
            }
        }
    }

    /// Resolve and lower a call expression (free function, method, associated
    /// function, builtin intrinsic, or panic builtin), returning `None` when the
    /// callee returns unit `()`. Shared by value position (`codegen_expr`) and
    /// statement position (`codegen_stmt`), which discards a `None` result.
    pub(crate) fn codegen_call_dispatch(
        &mut self,
        callee: &HirExpr,
        args: &[HirExpr],
        span: &shared_types::Span,
    ) -> CodegenResult<Option<BasicValueEnum<'ctx>>> {
        match &callee.kind {
            HirExprKind::Variable(name) => {
                // A local binding of function type (a closure or a function-typed
                // parameter) is called indirectly through its fat pointer. It shadows a
                // same-named top-level function, matching the frontend's precedence.
                if self.variables.contains_key(name) {
                    return self.codegen_indirect_call(callee, args);
                }
                // Panic-family builtins lower to a diagnostic + `abort`. A user
                // function of the same name shadows the builtin, matching the semantic
                // resolver, so only intercept when none is registered.
                if CodegenContext::is_panic_builtin(name) && !self.functions.contains_key(name) {
                    return Ok(Some(self.codegen_panic_builtin(name, args, *span)?));
                }
                // The standard-output builtins return unit, so they yield no value: a
                // statement discards the `None`, and value position reports it as the
                // void-where-a-value-was-expected error every unit call gets.
                if CodegenContext::is_io_builtin(name) && !self.functions.contains_key(name) {
                    self.codegen_io_builtin(name, args)?;
                    return Ok(None);
                }
                if CodegenContext::is_tensor_bytes_intrinsic(name)
                    && !self.functions.contains_key(name)
                {
                    let neuro_hir::HirType::Function { ret, .. } = &callee.ty else {
                        return Err(CodegenError::InternalError(format!(
                            "`{name}` reached codegen without a function type"
                        )));
                    };
                    let result = Type::from_hir(ret);
                    return Ok(Some(
                        self.codegen_tensor_bytes_intrinsic(name, args, &result)?,
                    ));
                }
                if super::collections::BYTE_COPIES.contains(&name.as_str())
                    && !self.functions.contains_key(name)
                {
                    return self.codegen_byte_copy(name, args);
                }
                if name == PHILOX_INTRINSIC && !self.functions.contains_key(name) {
                    return Ok(Some(self.codegen_philox(args)?));
                }
                if CodegenContext::is_os_intrinsic(name) && !self.functions.contains_key(name) {
                    let neuro_hir::HirType::Function { ret, .. } = &callee.ty else {
                        return Err(CodegenError::InternalError(format!(
                            "`{name}` reached codegen without a function type"
                        )));
                    };
                    let result = Type::from_hir(ret);
                    return Ok(Some(self.codegen_os_intrinsic(name, args, &result)?));
                }
                if self.tracks_caller.contains(name) {
                    let mut located = args.to_vec();
                    located.push(self.caller_location(*span));
                    return self.codegen_call(name, &located);
                }
                self.codegen_call(name, args)
            }

            // Method call: `instance.method(args)`, passing self as the first arg.
            HirExprKind::FieldAccess { object, field } => {
                // A newtype's own `impl` method. `Type::from_hir` erases a newtype to its
                // inner type, which may be a struct with methods of its own, so the name
                // that keys the newtype's methods is read off the HIR first.
                if let neuro_hir::HirType::Newtype { name, .. } = object.ty.referent() {
                    let mangled = format!("{}__{}", name, field);
                    if self.functions.contains_key(&mangled) {
                        return self.codegen_method_call(&mangled, object, args);
                    }
                }
                let recv_ty = Type::from_hir(&object.ty);
                // A trait-object receiver dispatches dynamically through its vtable.
                // The concrete implementation is unknown until runtime.
                if let Type::DynObject(trait_name) = recv_ty.referent() {
                    let trait_name = trait_name.clone();
                    let result_ty = Type::from_hir(&callee.ty);
                    return self.codegen_dyn_method_call(
                        &trait_name,
                        field,
                        object,
                        args,
                        &result_ty,
                    );
                }
                if field == HASH_METHOD && self.hashes_without_method(recv_ty.referent()) {
                    return Ok(Some(self.codegen_supplied_hash(&recv_ty, object)?));
                }
                if let Type::Struct(struct_name) = recv_ty.referent() {
                    let mangled = format!("{}__{}", struct_name, field);
                    // `struct.clone()` is a builtin deep copy when no user method
                    // named `clone` exists; semantic analysis has verified the struct
                    // derives Clone. Every other field call is a user struct method.
                    if field == "clone" && !self.functions.contains_key(&mangled) {
                        let result_ty = Type::from_hir(&callee.ty);
                        return Ok(Some(self.codegen_builtin_method(
                            BuiltinMethod::StructClone,
                            &recv_ty,
                            &result_ty,
                            object,
                            args,
                        )?));
                    }
                    return self.codegen_method_call(&mangled, object, args);
                }
                // An enum's own `impl` method; every other method on an enum is the
                // compiler-known `Option` / `Result` surface resolved below.
                if let Type::Enum(enum_name) = recv_ty.referent() {
                    let mangled = format!("{}__{}", enum_name, field);
                    if self.functions.contains_key(&mangled) {
                        return self.codegen_method_call(&mangled, object, args);
                    }
                }

                // Non-struct receiver: a compiler-known intrinsic on a builtin type.
                // Resolved ahead of the collection surface below because `.slice(range)`
                // borrows a `Vec`'s buffer, so it hands back a `&[T]` view rather than
                // performing an operation on the collection header.
                if tensor_grad::is_derivative_home(&recv_ty, field) {
                    return self.codegen_derivative_home(object, args).map(Some);
                }
                // `checked_*` builds an `Option<T>` instance, so the call's result type,
                // which only the frontend can name, travels on the callee.
                if let Some(kind) = resolve_builtin_method(&recv_ty, field) {
                    let result_ty = Type::from_hir(&callee.ty);
                    return Ok(Some(self.codegen_builtin_method(
                        kind, &recv_ty, &result_ty, object, args,
                    )?));
                }

                // A standard collection's methods are compiler-known too, and their
                // result type likewise comes from the call (an `Option<T>`, a `Vec<K>`).
                if matches!(recv_ty.referent(), Type::Collection { .. }) {
                    let result_ty = Type::from_hir(&callee.ty);
                    return self
                        .codegen_collection_method(field, &recv_ty, &result_ty, object, args);
                }

                Err(CodegenError::InternalError(format!(
                    "unresolved builtin method '{}' on {:?} reached codegen",
                    field, recv_ty
                )))
            }

            // Associated function call: `TypeName::func(args)`.
            HirExprKind::Path { type_name, member } => {
                let mangled = format!("{}__{}", type_name, member);
                self.codegen_call(&mangled, args)
            }

            // Any other callee of function type is a value, a closure literal called in
            // place for one, and goes through its fat pointer like a closure binding.
            _ if matches!(callee.ty, neuro_hir::HirType::Function { .. }) => {
                self.codegen_indirect_call(callee, args)
            }

            _ => Err(CodegenError::UnsupportedType(
                "unsupported call expression".to_string(),
            )),
        }
    }

    /// Whether `.hash()` on `ty` is the compiler's own hash: a builtin key type, or a
    /// struct that derives `Hashable` and so has no `hash` method to call.
    fn hashes_without_method(&self, ty: &Type) -> bool {
        ty.is_int_like()
            || matches!(ty, Type::Bool | Type::String)
            || self.derived_key(ty, HASH_METHOD).is_some()
    }

    /// Lower a dereference `*operand` to a load of the referent. The operand
    /// evaluates to a pointer (a reference); `referent_ty` (this deref's result type)
    /// selects the load type.
    fn codegen_deref(
        &mut self,
        operand: &HirExpr,
        referent_ty: &Type,
    ) -> CodegenResult<BasicValueEnum<'ctx>> {
        let ptr_val = self.codegen_expr(operand)?;
        // A `&string` is already the referent's value, so there is nothing to load
        // through. `*s` on one is the identity. Keyed on the lowered value rather than
        // the operand's type so an auto-deref that reached here by another route agrees.
        if matches!(referent_ty, Type::String) && !ptr_val.is_pointer_value() {
            return Ok(ptr_val);
        }
        let ptr = ptr_val.into_pointer_value();
        let llvm_ty = self.get_any_llvm_type(referent_ty)?;
        self.builder.build_load(llvm_ty, ptr, "deref").map_err(|e| {
            CodegenError::LlvmError(format!("failed to load through reference: {}", e))
        })
    }

    /// Lower a borrow `&place` / `&mut place` to the storage pointer of the place.
    /// Semantic analysis guarantees the operand is a live binding (identifier).
    ///
    /// `&string` is the exception: it is the fat pointer by value, so the borrow reads
    /// the place rather than taking its address. `borrow_ty` is the borrow's own type,
    /// which is what settles that. The operand's type cannot, since `&s` and `&mut s`
    /// name the same place.
    pub(crate) fn codegen_reference(
        &mut self,
        operand: &HirExpr,
        borrow_ty: &Type,
    ) -> CodegenResult<BasicValueEnum<'ctx>> {
        if matches!(
            borrow_ty,
            Type::Reference {
                inner,
                mutable: false,
            } if matches!(**inner, Type::String)
        ) {
            let value = self.codegen_expr(operand)?;
            // A `string` built for the borrow has no owner but its statement.
            if self.is_fresh_string(operand) {
                let slot = self.entry_alloca(value.get_type(), "borrow.str")?;
                self.builder.build_store(slot, value)?;
                self.hold_to_statement_end(slot, DropTarget::HeapString)?;
            }
            // A borrow owns nothing, whoever owns the bytes.
            return Ok(self.string_view(value.into_struct_value())?.into());
        }
        match &operand.kind {
            HirExprKind::Variable(name) => {
                let ptr = self
                    .variables
                    .get(name)
                    .ok_or_else(|| CodegenError::UndefinedVariable(name.clone()))?;
                Ok((*ptr).into())
            }
            // A `&Tensor` is the address of a cell holding the handle. A tensor place (a
            // field, an element, a newtype's `.0`) is its own cell, so a borrow returned
            // out of a `&self` method still points at the caller's value. Any other tensor
            // gets a fresh cell holding the same handle: whoever borrows it reads and
            // writes the buffer, never the cell.
            _ if matches!(Type::from_hir(&operand.ty), Type::Tensor { .. }) => {
                if is_pure_place(operand)
                    && let Some(ptr) = self.held_place_ptr(operand)?
                {
                    return Ok(ptr.into());
                }
                let handle = self.codegen_expr(operand)?;
                let cell = self.entry_alloca(handle.get_type(), "borrow.cell")?;
                self.builder.build_store(cell, handle)?;
                if self.builds_its_own_buffer(operand) && self.pool_depth == 0 {
                    self.hold_to_statement_end(cell, DropTarget::TensorBuffer)?;
                }
                Ok(cell.into())
            }
            // A field or an element: the address of its storage inside the holder. Anything
            // else is a temporary passed to a call, which the checker allows only where the
            // borrow ends with the statement, so a stack slot holding the value outlives
            // it, and the statement releases what it owns.
            _ => match self.held_place_ptr(operand)? {
                Some(ptr) => Ok(ptr.into()),
                // A scalar element of a borrowed slice is no projecting place, but its
                // borrow is still its slot: a copy here would dangle once returned.
                None if let HirExprKind::Index { object, index } = &operand.kind
                    && let Some(ptr) = self.slice_element_borrow(object, index)? =>
                {
                    Ok(ptr.into())
                }
                None => {
                    let value = self.codegen_expr(operand)?;
                    Ok(self
                        .stash_unbound_temporary(operand, value, "borrow.temp")?
                        .into())
                }
            },
        }
    }

    /// Map a semantic type to an LLVM type, including struct types.
    pub(crate) fn get_any_llvm_type(&self, ty: &Type) -> CodegenResult<BasicTypeEnum<'ctx>> {
        match ty {
            Type::Struct(name) => Ok(self.get_struct_llvm_type(name)?.into()),
            other => self.type_mapper.map_type(other),
        }
    }

    /// Move to a block nothing branches to, for the code a reader emits after a value
    /// that never arrives. An `unreachable` marks it, so it counts as terminated until
    /// something is emitted; [`Self::close_dead_blocks`] makes each block well formed.
    fn open_dead_block(&mut self) -> CodegenResult<()> {
        let current = self.builder.get_insert_block();
        let terminator = current.and_then(|block| block.get_terminator());
        if terminator.is_some_and(|last| self.dead_block_marks.contains(&last)) {
            return Ok(());
        }
        let parent_fn = current
            .and_then(|block| block.get_parent())
            .ok_or_else(|| CodegenError::InternalError("value outside a function".to_string()))?;
        let dead_bb = self.context.append_basic_block(parent_fn, "dead");
        self.builder.position_at_end(dead_bb);
        self.dead_block_marks
            .push(self.builder.build_unreachable()?);
        Ok(())
    }

    /// Drop the mark of every dead block that code followed into, and terminate the ones
    /// that code left open.
    pub(crate) fn close_dead_blocks(&mut self) -> CodegenResult<()> {
        for mark in std::mem::take(&mut self.dead_block_marks) {
            let Some(block) = mark.get_parent() else {
                continue;
            };
            if block.get_last_instruction() == Some(mark) {
                continue;
            }
            mark.erase_from_basic_block();
            if block.get_terminator().is_none() {
                self.builder.position_at_end(block);
                self.builder.build_unreachable()?;
            }
        }
        Ok(())
    }

    pub(crate) fn current_block_terminated(&self) -> bool {
        self.builder
            .get_insert_block()
            .and_then(|b| b.get_terminator())
            .is_some()
    }
}
