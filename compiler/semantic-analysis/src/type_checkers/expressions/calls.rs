// Calls: free functions, methods, associated functions, and generic instantiation.
//
// Reached from the `check_expr` dispatch in this module's `mod.rs`. Every file
// here adds methods to the same `impl TypeChecker` block.

use super::builtins::{CAST_METHOD, PARSE_METHOD, TO_CHECKED_METHOD};
use super::lending::Lend;
use super::{COLLECTION_CTOR, TypeChecker, VEC_WITH_CAPACITY};
use crate::errors::TypeError;
use crate::type_checkers::GenericFnSig;
use crate::type_checkers::closures::closure_context;
use crate::type_checkers::container_iterators::views_builtin_receiver;
use crate::type_checkers::declarations::traits::{
    collect_self_assoc, declares_generics, signature_types,
};
use crate::type_checkers::grad_calls::GRAD_BUILTIN;
use crate::type_checkers::operator_traits::comparison_method;
use crate::type_checkers::range_values::missing_method;
use crate::type_checkers::resolution::{SELF_ASSOC_PREFIX, SELF_TYPE_NAME};
use crate::type_checkers::statements::{function_value_position, temporary_borrow_position};
use crate::type_checkers::tensor_shape::AS_SHAPE_METHOD;
use crate::type_checkers::tensors::TENSOR_TYPE_NAME;
use crate::types::{CollectionKind, FunctionMode, Type};
use ast_types::{Expr, GenericArg, SelfParam};
use shared_types::{Identifier, Span};
use std::collections::HashMap;

mod argument_borrows;

mod generic_calls;

/// `S.rank()`: how many axes the shape a shape parameter stands for has.
pub(crate) const SHAPE_RANK_METHOD: &str = "rank";
/// `S.count()`: how many elements a tensor of that shape holds.
pub(crate) const SHAPE_COUNT_METHOD: &str = "count";

/// A trait method reached through a bound: its visible parameter types and return type, or,
/// when it declares parameters of its own, the signature a call infers them against and
/// whether its receiver is taken `&mut`.
pub(super) enum BoundMethod {
    Plain(Vec<Type>, Type),
    Generic(GenericFnSig, bool),
}

impl TypeChecker {
    /// Type-check a plain identifier call (free function or previously registered
    /// method with a mangled name). Extracted so the `Call` arm can delegate here.
    pub(crate) fn check_plain_call(
        &mut self,
        func_name: &str,
        type_args: &[ast_types::GenericArg],
        args: &[ast_types::Expr],
        span: shared_types::Span,
    ) -> Option<Type> {
        // A local binding of function type (a closure or a function-typed
        // parameter) is callable directly: `f(args)`. It shadows a same-named
        // top-level function, generic ones included, matching hir-lowering's
        // order; only a newtype constructor outranks it there, so here too.
        if self.lookup_newtype_inner(func_name).is_none()
            && let Some(Type::Function { params, ret, mode }) =
                self.symbols.lookup(func_name).map(|info| info.ty.clone())
        {
            if !type_args.is_empty() {
                self.record_error(TypeError::TurbofishCountMismatch {
                    name: func_name.to_string(),
                    expected: 0,
                    found: type_args.len(),
                    span,
                });
            }
            self.check_call_args(args, &params, span);
            let callee = ast_types::Expr::Identifier(Identifier {
                name: func_name.to_string(),
                span,
            });
            let sinks = self.function_sinks_of(&callee);
            self.hold_stored_function_args(&sinks, args, &params, None, span);
            let lend = self.call_bound_function(func_name, mode, span);
            self.end_lends(lend.into_iter().collect());
            return Some(*ret);
        }
        // A binding borrowing a function value is called through one dereference,
        // `f(x)` as `(*f)(x)`, under the referent's lend rules.
        if self.lookup_newtype_inner(func_name).is_none()
            && let Some(Type::Reference { inner, .. }) =
                self.symbols.lookup(func_name).map(|info| &info.ty)
            && matches!(**inner, Type::Function { .. })
        {
            let deref = deref_of_binding(func_name, span);
            return self.check_callee_and_arguments(&deref, type_args, args, &span, None);
        }

        // A call to a generic function: unify its parameters against the call
        // arguments (and any explicit turbofish), then yield the substituted return type.
        if self.generic_funcs.contains_key(func_name) {
            return Some(self.check_generic_call(func_name, type_args, args, span));
        }
        // A turbofish on a non-generic callee has nothing to bind.
        if !type_args.is_empty() {
            self.record_error(TypeError::TurbofishCountMismatch {
                name: func_name.to_string(),
                expected: 0,
                found: type_args.len(),
                span,
            });
        }

        if let Some(inner) = self.lookup_newtype_inner(func_name).cloned() {
            return Some(self.check_newtype_construction(func_name, &inner, args, span));
        }

        // A user-defined function of the same name shadows the builtin: only consult the
        // panic-family and standard-output resolvers when no such function is registered.
        if !self.functions.contains_key(func_name) {
            if func_name == GRAD_BUILTIN {
                return Some(self.check_grad_call(args, span));
            }
            if let Some(ret) = self.resolve_panic_builtin(func_name, args, span) {
                return Some(ret);
            }
            if let Some(ret) = self.resolve_io_builtin(func_name, args, span) {
                return Some(ret);
            }
            if let Some(ret) = self.resolve_einsum_builtin(func_name, args, span) {
                return Some(ret);
            }
            if let Some(ret) = self.resolve_os_intrinsic(func_name, args, span) {
                return Some(ret);
            }
        }

        let func_ty = if let Some(ty) = self.functions.get(func_name) {
            ty.clone()
        } else {
            self.record_error(TypeError::UndefinedFunction {
                name: func_name.to_string(),
                span,
            });
            return Some(Type::Unknown);
        };

        let (param_types, return_type) = match func_ty {
            Type::Function { params, ret, .. } => (params, *ret),
            _ => {
                self.record_error(TypeError::NotCallable { ty: func_ty, span });
                return Some(Type::Unknown);
            }
        };

        let return_type = self.call_result(func_name, return_type, span);
        let args = self.borrow_kernel_inputs(func_name, args);
        let found = self.check_call_args(&args, &param_types, span);
        Some(self.dynamic_call_result(&param_types, &found, &return_type, span))
    }

    /// Resolve a method call on a bounded type parameter to a trait method signature.
    ///
    /// Searches every trait the parameter's bounds reach, supertraits included; the first
    /// trait declaring a method of this name wins. Returns `None` when no bound trait declares it.
    ///
    /// A signature naming `Self` or an associated type is re-resolved from the trait's
    /// declaration, with `Self` standing for the parameter and each associated type for
    /// the bound's `Trait<Assoc = T>` constraint, exactly as an impl's own bindings
    /// resolve it. A bare bound constrains no associated type, so such a call is
    /// reported instead.
    pub(super) fn resolve_generic_trait_method(
        &mut self,
        param: &str,
        method: &str,
        span: Span,
    ) -> Option<BoundMethod> {
        let found = self.trait_method_through_bound(param, method, span)?;
        let opaque = self
            .param_bounds(param, span)
            .into_iter()
            .find_map(|bound| {
                let sig = self.traits.get(&bound.trait_name)?.methods.get(method)?;
                Some((bound, sig.opaque.clone()?))
            });
        let Some((bound, opaque)) = opaque else {
            return Some(found);
        };
        // The hidden type each impl chose is not known through a bound: the call sees a
        // placeholder meeting only the traits the declaration names.
        let name = format!("impl {} from {param}::{method}", opaque.trait_name.name);
        let saved = std::mem::replace(&mut self.self_assoc, bound.assoc.into_iter().collect());
        let saved_self = self.self_type.replace(Type::Generic(param.to_string()));
        let bounds = self.resolve_bounds(std::slice::from_ref(&opaque));
        self.self_assoc = saved;
        self.self_type = saved_self;
        self.opaque_bounds.insert(name.clone(), bounds);
        Some(match found {
            BoundMethod::Plain(params, _) => BoundMethod::Plain(params, Type::Generic(name)),
            BoundMethod::Generic(mut sig, exclusive) => {
                sig.ret = Type::Generic(name);
                BoundMethod::Generic(sig, exclusive)
            }
        })
    }

    /// [`Self::resolve_generic_trait_method`] with an `impl Trait` return left `void`.
    fn trait_method_through_bound(
        &mut self,
        param: &str,
        method: &str,
        span: Span,
    ) -> Option<BoundMethod> {
        for bound in self.param_bounds(param, span) {
            let Some(sig) = self
                .traits
                .get(&bound.trait_name)
                .and_then(|info| info.methods.get(method))
                .cloned()
            else {
                continue;
            };
            let generic = declares_generics(&sig.decl);
            if !sig.resolved_per_use && !generic {
                return Some(BoundMethod::Plain(sig.params.clone(), sig.ret));
            }
            let mut named = Vec::new();
            for ty in signature_types(&sig.decl) {
                collect_self_assoc(ty, &mut named);
            }
            if let Some(open) = named
                .iter()
                .find(|a| !bound.assoc.iter().any(|(n, _)| n == &a.name))
            {
                self.record_error(TypeError::UnconstrainedAssociatedType {
                    trait_name: bound.trait_name.clone(),
                    method: method.to_string(),
                    assoc: open.name.clone(),
                    span,
                });
                return Some(BoundMethod::Plain(sig.params.clone(), sig.ret.clone()));
            }
            if generic {
                let assoc_types = self.visible_assoc(&bound.trait_name);
                let mut open = self.open_trait_signature(&sig.decl, &assoc_types);
                open.fixed = bound
                    .assoc
                    .iter()
                    .map(|(name, ty)| (format!("{SELF_ASSOC_PREFIX}{name}"), ty.clone()))
                    .collect();
                open.fixed
                    .insert(SELF_TYPE_NAME.to_string(), Type::Generic(param.to_string()));
                let exclusive = sig.self_param == Some(SelfParam::RefMut);
                return Some(BoundMethod::Generic(open, exclusive));
            }
            let saved = std::mem::replace(
                &mut self.self_assoc,
                bound.assoc.iter().cloned().collect::<HashMap<_, _>>(),
            );
            let saved_self = self.self_type.replace(Type::Generic(param.to_string()));
            let params: Vec<Type> = sig
                .decl
                .params
                .iter()
                .map(|p| self.resolve_type(&p.ty).unwrap_or(Type::Unknown))
                .collect();
            let ret = sig
                .decl
                .return_type
                .as_ref()
                .map(|t| self.resolve_type(t).unwrap_or(Type::Unknown))
                .unwrap_or(Type::Void);
            self.self_assoc = saved;
            self.self_type = saved_self;
            return Some(BoundMethod::Plain(params, ret));
        }
        None
    }

    /// Call a function value a binding holds. A `once` call may consume what the closure
    /// captured, so it uses the binding up, and a call after that is a use of a moved
    /// value. Any other call borrows the binding until it returns, which the caller ends.
    fn call_bound_function(&mut self, name: &str, mode: FunctionMode, span: Span) -> Option<Lend> {
        let callee = ast_types::Expr::Identifier(Identifier {
            name: name.to_string(),
            span,
        });
        if let Some(moved_at) = self
            .symbols
            .lookup(name)
            .and_then(|info| info.moves.conflict_with_whole())
        {
            self.record_error(TypeError::UseOfMovedValue {
                name: name.to_string(),
                span,
                moved_at,
            });
        }
        if mode != FunctionMode::Once {
            return self.lend_function_value(&callee, mode == FunctionMode::Mut);
        }
        self.record_move(&callee);
        None
    }

    /// Validate a call's arguments against the callee's visible parameter types: arity,
    /// per-argument compatibility, and by-value move recording. Shared by the trait
    /// method-dispatch path.
    pub(crate) fn check_call_args(
        &mut self,
        args: &[ast_types::Expr],
        visible_params: &[Type],
        span: Span,
    ) -> Vec<Type> {
        self.check_receiver_call_args(None, args, visible_params, span)
    }

    /// [`check_call_args`](TypeChecker::check_call_args) for a method, whose receiver
    /// is reborrowed for the call alongside the arguments; `receiver` pairs it with
    /// whether the method takes it `&mut`.
    ///
    /// Answers the type each argument was found at (`Unknown` where it failed), which the
    /// caller reads a result's dynamic names from ([`Self::dynamic_call_result`]).
    pub(super) fn check_receiver_call_args(
        &mut self,
        receiver: Option<(&ast_types::Expr, bool)>,
        args: &[ast_types::Expr],
        visible_params: &[Type],
        span: Span,
    ) -> Vec<Type> {
        let args = &*self.borrow_self_args(args, visible_params);
        if args.len() != visible_params.len() {
            self.record_error(TypeError::ArgumentCountMismatch {
                expected: visible_params.len(),
                found: args.len(),
                span,
            });
        }
        let mut lent = Vec::new();
        let mut found_types = Vec::with_capacity(args.len());
        for (arg, expected_ty) in args.iter().zip(visible_params.iter()) {
            // A function-typed parameter only calls what it is given, and the callee
            // returns before the caller's scope ends, so a scope-bound closure may go in.
            if matches!(expected_ty, Type::Function { .. }) {
                self.function_value_slot = function_value_position(arg);
            }
            self.temporary_borrow_slot = temporary_borrow_position(arg);
            // The parameter's dynamic names are the callee's, so the argument is typed against
            // them anonymized: a constructor argument must not bind a caller-visible name.
            let accepted = self.anonymize_dynamic(expected_ty, arg.span());
            let checked = self.check_expr(arg, Some(&accepted));
            self.function_value_slot = None;
            self.temporary_borrow_slot = None;
            let mut found = Type::Unknown;
            if let Some(arg_ty) = checked {
                let arg_ty = shared_reborrow(arg_ty, expected_ty);
                // A dynamic axis of the parameter takes any extent at the call: the name it
                // writes is bound from the argument, and checked at run time when it is bound.
                if !self.assignable(&arg_ty, &accepted) {
                    self.record_type_mismatch(expected_ty, arg_ty.clone(), arg.span());
                }
                found = arg_ty;
            }
            found_types.push(found);
            self.pass_argument(arg, expected_ty, &mut lent);
        }
        let lends = self.lend_arguments(lent);
        self.end_lends(lends);
        self.check_reborrow_exclusivity(receiver, args, visible_params);
        self.hold_argument_stores(receiver, args, visible_params, span);
        self.hold_forwarded_arguments(args, visible_params, span);
        found_types
    }

    pub(super) fn check_call_expr(
        &mut self,
        func: &Expr,
        type_args: &[GenericArg],
        args: &[Expr],
        span: &Span,
        expected: Option<&Type>,
    ) -> Option<Type> {
        // What the callee's lifetimes say it keeps, for the argument checks below; a call
        // nested in an argument pushes and pops its own.
        let flow = self.callee_flow(func).cloned();
        self.call_flows.push((*span, flow));
        let ty = self.check_callee_and_arguments(func, type_args, args, span, expected);
        self.call_flows.pop();
        ty
    }

    fn check_callee_and_arguments(
        &mut self,
        func: &Expr,
        type_args: &[GenericArg],
        args: &[Expr],
        span: &Span,
        expected: Option<&Type>,
    ) -> Option<Type> {
        match func {
            Expr::Identifier(ident) => self.check_plain_call(&ident.name, type_args, args, *span),

            Expr::FieldAccess {
                object,
                field,
                span: fa_span,
            } => {
                // The handle is not a value, so it is never checked as one here.
                if let Some(ty) = self.check_kernel_partition(object, field, args, *span) {
                    return Some(ty);
                }
                if let Some(ty) = self.check_shape_param_method(object, field, args, *span) {
                    return Some(ty);
                }
                // The receiver is read through every borrow: `r.abs()` on a `&f64` is
                // `abs` on the `f64`, and `rr.get()` on a `&&P` dispatches on `&P`.
                let raw_ty = self.check_expr(object, None).unwrap_or(Type::Unknown);
                // `for x in v.rev()` over an array or `Vec` held by value: the head walks the
                // receiver itself from the end, so the head is typed as the receiver.
                if self.rev_head == Some(*span) && super::super::iteration::walks_reversed(&raw_ty)
                {
                    self.rev_head = None;
                    return Some(raw_ty);
                }
                let owned_text = matches!(raw_ty, Type::String);
                let obj_ty = raw_ty.auto_deref();
                if matches!(obj_ty, Type::Unknown) {
                    return Some(Type::Unknown);
                }
                // A result borrowing an owned temporary, or read from a value that does,
                // lives no longer than its statement. The builtin container views answer
                // for their own temporaries: `.iter()` refuses one. A view of an owned
                // `string` temporary is one like any other, since the string is released
                // when its statement ends; a literal is never released, so a view of one
                // is not.
                let temporary = Self::place_root_name(object).is_none();
                if self.temporary_views.contains(&object.span())
                    || (temporary
                        && !views_builtin_receiver(&obj_ty, &field.name)
                        && self.result_borrows_owned_receiver(&obj_ty, &field.name))
                    || (temporary
                        && owned_text
                        && STRING_VIEW_METHODS.contains(&field.name.as_str())
                        && !is_string_literal(object))
                {
                    let _ = self.temporary_views.insert(*span);
                }
                // A turbofish names a generic method's own parameters, so on any other
                // method it names nothing, exactly as on a non-generic free function.
                // `.to_checked::<T>()` and `.parse::<T>()` are the builtins that read their
                // turbofish, as their target type. An FP8 receiver's `.to_checked` is
                // refused on its own, so its turbofish is not reported twice.
                let receiver = obj_ty.referent();
                let reads_turbofish = (field.name == TO_CHECKED_METHOD
                    && (receiver.is_float() || receiver.is_half_float() || receiver.is_fp8()))
                    || (field.name == PARSE_METHOD && matches!(receiver, Type::String))
                    || (field.name == AS_SHAPE_METHOD && matches!(receiver, Type::Tensor { .. }))
                    || (field.name == CAST_METHOD && matches!(receiver, Type::Tensor { .. }));
                if !type_args.is_empty()
                    && !reads_turbofish
                    && !matches!(receiver, Type::Generic(_))
                    && self.generic_method_key(&obj_ty, &field.name).is_none()
                {
                    self.record_error(TypeError::TurbofishCountMismatch {
                        name: field.name.clone(),
                        expected: 0,
                        found: type_args.len(),
                        span: *span,
                    });
                }
                // Auto-deref through an immutable borrow: `r.method()` where
                // `r: &Struct` dispatches on `Struct`. The borrow is never moved.
                let struct_name = match obj_ty.referent() {
                    Type::Struct(n) => n.clone(),
                    // An enum's own `impl` is consulted first; a method it does not declare
                    // falls through to the compiler-known surface below, which is where
                    // `Option` / `Result` keep `.unwrap()` and the rest.
                    Type::Enum(n) | Type::Newtype(n)
                        if self
                            .impl_methods
                            .get(n)
                            .is_some_and(|m| m.contains_key(&field.name)) =>
                    {
                        n.clone()
                    }
                    // Trait-method dispatch on a bounded type parameter inside a
                    // generic body: `T: Drawable` lets `obj.draw()` resolve
                    // to the trait's declared signature. Monomorphization later
                    // rebinds it to the concrete type's impl method.
                    Type::Generic(param) => {
                        if self
                            .trait_method_sig(func)
                            .is_some_and(|sig| sig.self_param == Some(SelfParam::Owned))
                        {
                            self.record_move(object);
                        }
                        match self.resolve_generic_trait_method(param, &field.name, *span) {
                            Some(BoundMethod::Plain(visible_params, ret)) => {
                                if !type_args.is_empty() {
                                    self.record_error(TypeError::TurbofishCountMismatch {
                                        name: field.name.clone(),
                                        expected: 0,
                                        found: type_args.len(),
                                        span: *span,
                                    });
                                }
                                self.check_call_args(args, &visible_params, *span);
                                return Some(ret);
                            }
                            Some(BoundMethod::Generic(sig, exclusive)) => {
                                return Some(self.check_generic_call_with(
                                    &field.name,
                                    &sig,
                                    type_args,
                                    args,
                                    Some((object, exclusive)),
                                    *span,
                                ));
                            }
                            None => {}
                        }
                        // Every bound written on the parameter named an unknown trait,
                        // which is reported where it is written: what the parameter
                        // offers is unknown, so its calls are checked no further.
                        if self.generic_bounds.get(param).is_some_and(Vec::is_empty) {
                            for arg in args {
                                let _ = self.check_expr(arg, None);
                            }
                            return Some(Type::Unknown);
                        }
                        // `PartialEq` and `Comparable` are operator lang-items, not declared
                        // traits, so their methods are typed here.
                        let this = Type::Generic(param.clone());
                        if let Some((trait_name, _)) = comparison_method(&field.name)
                            && self.satisfies_bound(&this, trait_name)
                        {
                            let rhs = Type::Reference {
                                inner: Box::new(this),
                                mutable: false,
                            };
                            self.check_call_args(args, &[rhs], *span);
                            return Some(Type::Bool);
                        }
                        if let Some(ty) =
                            self.check_iterator_adapter(object, &obj_ty, &field.name, args, *span)
                        {
                            return Some(ty);
                        }
                        if let Some(ty) =
                            self.check_range_intrinsic(param, &field.name, args, *span)
                        {
                            return Some(ty);
                        }
                        // `x.exp()` on a `T: Float`, `x.wrapping_add(y)` on a `T: Integer`.
                        if let Some(ty) = self.resolve_builtin_method(
                            &obj_ty,
                            object,
                            &field.name,
                            type_args,
                            args,
                            *span,
                        ) {
                            return Some(ty);
                        }
                        self.record_error(missing_method(param.clone(), &field.name, *fa_span));
                        return Some(Type::Unknown);
                    }
                    // Dynamic dispatch through a trait object: the call
                    // resolves against the trait's declared signature, and the
                    // concrete implementation is selected at runtime via the
                    // vtable. A `&mut self` method needs a `&mut dyn Trait`.
                    Type::DynObject(trait_name, assoc) => {
                        let (trait_name, assoc) = (trait_name.clone(), assoc.clone());
                        let Some(sig) = self.dyn_member(&trait_name, &assoc, &field.name) else {
                            self.record_error(TypeError::MethodNotFound {
                                struct_name: format!("dyn {}", trait_name),
                                method_name: field.name.clone(),
                                span: *fa_span,
                            });
                            return Some(Type::Unknown);
                        };
                        if matches!(sig.self_param, Some(ast_types::SelfParam::RefMut))
                            && !matches!(obj_ty, Type::Reference { mutable: true, .. })
                        {
                            self.record_error(TypeError::CannotBorrowMutably {
                                name: format!("dyn {}", trait_name),
                                span: *fa_span,
                            });
                        }
                        let exclusive_receiver =
                            matches!(sig.self_param, Some(ast_types::SelfParam::RefMut));
                        self.check_receiver_call_args(
                            Some((object, exclusive_receiver)),
                            args,
                            &sig.params,
                            *span,
                        );
                        return Some(sig.ret.clone());
                    }
                    _ => {
                        // Builtin (non-struct) receivers dispatch a fixed,
                        // compiler-known set of intrinsic methods. A scalar receiver
                        // arrives read through its borrows; a `&string`, `&Vec` or
                        // `&Tensor` keeps its one `&`, which some intrinsics refuse.
                        if let Some(ret) =
                            self.check_container_iterator(object, &obj_ty, &field.name, args, *span)
                        {
                            return Some(ret);
                        }
                        if let Some(ret) = self.resolve_collection_method(
                            &obj_ty,
                            object,
                            &field.name,
                            args,
                            *span,
                        ) {
                            return Some(ret);
                        }
                        if let Some(ret) = self.resolve_builtin_method(
                            &obj_ty,
                            object,
                            &field.name,
                            type_args,
                            args,
                            *span,
                        ) {
                            return Some(ret);
                        }
                        if let Some(ret) =
                            self.check_supplied_trait_method(&obj_ty, &field.name, args, *span)
                        {
                            // `PoolAware::bulk_release` takes `&mut self`, a tensor's too.
                            if field.name == crate::type_checkers::pools::BULK_RELEASE_METHOD {
                                self.check_mut_self_receiver(object, &raw_ty, *span);
                            }
                            return Some(ret);
                        }
                        self.record_error(missing_method(
                            obj_ty.to_string(),
                            &field.name,
                            *fa_span,
                        ));
                        return Some(Type::Unknown);
                    }
                };

                if let Some(ty) = self.check_safetensors_method(
                    &struct_name,
                    object,
                    &obj_ty,
                    &field.name,
                    args,
                    expected,
                    *span,
                ) {
                    return Some(ty);
                }

                let mangled = match self
                    .impl_methods
                    .get(&struct_name)
                    .and_then(|m| m.get(&field.name))
                {
                    Some(k) => k.clone(),
                    None => {
                        // A derived trait has no method in `impl_methods`: `.clone()`,
                        // `.hash()` and `.fmt_debug(out)` on a struct carrying the derive
                        // are generated instead. A hand-written impl was found above.
                        if let Some(ret) =
                            self.check_supplied_trait_method(&obj_ty, &field.name, args, *span)
                        {
                            return Some(ret);
                        }
                        if let Some(ty) =
                            self.check_iterator_adapter(object, &obj_ty, &field.name, args, *span)
                        {
                            return Some(ty);
                        }
                        self.record_error(missing_method(struct_name, &field.name, *fa_span));
                        return Some(Type::Unknown);
                    }
                };

                self.check_impl_bounds(&struct_name, &field.name, *span);
                self.check_range_value_stride(&struct_name, &field.name, args);

                // Calling a `&mut self` method takes an exclusive borrow of the
                // receiver for the call: the receiver must be a mutable
                // place and must not already be borrowed.
                if self.mut_self_methods.contains(&mangled) {
                    self.check_mut_self_receiver(object, &obj_ty, *fa_span);
                }

                // Calling a consuming (`self`) method hands the receiver to the callee,
                // which destroys it: the caller loses the value. A borrowed receiver has
                // nothing to hand over (the value belongs to whoever it was borrowed
                // from) so reaching one is an error rather than a move.
                if self.consuming_self_methods.contains(&mangled) {
                    self.record_consumed_receiver(object, &obj_ty, *fa_span);
                }

                // One trait implemented once per argument list (`add`, `add#2`): the
                // argument picks the impl, as an operator's right operand does. Every impl
                // of one trait takes `self` the same way, so the receiver checks above hold.
                if let [arg] = args
                    && let Some(methods) = self.trait_arg_overloads(&struct_name, &field.name)
                {
                    let first = methods.first().and_then(|m| m.rhs.clone());
                    let (arg_ty, method) = self.select_operator_method(false, arg, methods);
                    return Some(match (method, first) {
                        (Some(method), _) => {
                            self.call_result(&method.mangled, method.result, *span)
                        }
                        (None, Some(expected)) if !matches!(arg_ty, Type::Unknown) => {
                            self.record_type_mismatch(&expected, arg_ty, arg.span());
                            Type::Unknown
                        }
                        _ => Type::Unknown,
                    });
                }

                // The mangled function's first parameter is `self` (the struct).
                // Callers provide only the non-self arguments, so we skip param[0]
                // when checking arity and types.
                let func_ty = self.functions.get(&mangled).cloned();
                let (param_types, return_type) = match func_ty {
                    Some(Type::Function { params, ret, .. }) => (params, *ret),
                    _ => return Some(Type::Unknown),
                };

                let return_type = self.call_result(&mangled, return_type, *span);
                let visible_params = if param_types.is_empty() {
                    &param_types[..]
                } else {
                    &param_types[1..]
                };

                let exclusive_receiver = self.mut_self_methods.contains(&mangled);
                if let Some(own) = self.generic_methods.get(&mangled) {
                    let sig = own.signature(visible_params.to_vec(), return_type);
                    return Some(self.check_generic_call_with(
                        &field.name,
                        &sig,
                        type_args,
                        args,
                        Some((object, exclusive_receiver)),
                        *span,
                    ));
                }
                let found = self.check_receiver_call_args(
                    Some((object, exclusive_receiver)),
                    args,
                    visible_params,
                    *span,
                );
                Some(self.dynamic_call_result(visible_params, &found, &return_type, *span))
            }

            // Associated function call: `TypeName::func(args)`, or a
            // tuple-variant enum construction `Enum::Variant(args)`.
            Expr::Path {
                type_name,
                member,
                span: path_span,
            } => {
                // `Tensor::<f32, [3, 3]>::zeros()` and the five other construction helpers,
                // unless the program declares its own `Tensor`.
                if type_name.name == TENSOR_TYPE_NAME && self.tensor_name_is_free() {
                    let written = self.written_type_sites.contains(span);
                    return Some(self.check_tensor_construction(
                        member, type_args, args, expected, written, *path_span,
                    ));
                }
                // `Vec::new()` and friends: a compiler-known constructor, unless
                // the program declares its own type of that name.
                if let Some(kind) = CollectionKind::from_name(&type_name.name)
                    && (member.name == COLLECTION_CTOR
                        || (member.name == VEC_WITH_CAPACITY && kind == CollectionKind::Vec))
                    && !self.struct_defs.contains_key(&type_name.name)
                    && !self.enum_defs.contains_key(&type_name.name)
                {
                    let with_capacity = member.name == VEC_WITH_CAPACITY;
                    return Some(self.check_collection_new(
                        kind,
                        with_capacity,
                        type_args,
                        args,
                        expected,
                        *path_span,
                    ));
                }
                // A member name is never both a variant and an associated function (the
                // impl registration rejects the pair), so a registered function wins here.
                let mangled = format!("{}__{}", type_name.name, member.name);
                let is_enum = self.enum_defs.contains_key(&type_name.name);
                if is_enum && !self.functions.contains_key(&mangled) {
                    return Some(self.check_enum_tuple_call(
                        &type_name.name,
                        &member.name,
                        args,
                        *path_span,
                        expected,
                    ));
                }
                // `T::zero()`: an associated function reached through a bound on `T`.
                if self.generic_scope.contains(&type_name.name) {
                    return Some(self.check_bound_assoc_call(
                        &type_name.name,
                        &member.name,
                        type_args,
                        args,
                        *path_span,
                    ));
                }
                if !is_enum
                    && !self.struct_defs.contains_key(&type_name.name)
                    && !self.newtype_defs.contains_key(&type_name.name)
                {
                    self.record_error(TypeError::UnknownPathType {
                        type_name: type_name.name.clone(),
                        member: member.name.clone(),
                        span: *path_span,
                    });
                    return Some(Type::Unknown);
                }

                let func_ty = if let Some(ty) = self.functions.get(&mangled) {
                    ty.clone()
                } else {
                    self.record_error(TypeError::UnknownAssociatedFunction {
                        type_name: type_name.name.clone(),
                        member: member.name.clone(),
                        span: *path_span,
                    });
                    return Some(Type::Unknown);
                };

                let (param_types, return_type) = match func_ty {
                    Type::Function { params, ret, .. } => (params, *ret),
                    _ => return Some(Type::Unknown),
                };

                // `Cell::new(42)`: an associated function of a generic type is generic
                // over the type's parameters, which the call infers like a generic
                // function's, since lowering builds it on one instance of the type.
                // Its own parameters, if it declares any, follow the type's in the one
                // turbofish the call can write.
                let callee = format!("{}::{}", type_name.name, member.name);
                let return_type = self.call_result(&mangled, return_type, *span);
                if let Some(sig) = self.assoc_generic_signature(
                    &type_name.name,
                    &mangled,
                    param_types.clone(),
                    return_type.clone(),
                ) {
                    return Some(
                        self.check_generic_call_with(&callee, &sig, type_args, args, None, *span),
                    );
                }

                let found = self.check_call_args(args, &param_types, *span);
                Some(self.dynamic_call_result(&param_types, &found, &return_type, *span))
            }

            _ if unannotated_closure(func) => Some(self.check_closure_call(func, args, *span)),

            _ => {
                self.function_value_slot = function_value_position(func);
                let expr_ty = self.check_expr(func, None).unwrap_or(Type::Unknown);
                self.function_value_slot = None;
                // Any expression of function type is callable, a closure literal called in
                // place included: the value is the same one a binding would hold.
                if let Type::Function { params, ret, mode } = expr_ty {
                    let found = self.check_call_args(args, &params, *span);
                    let sinks = self.function_sinks_of(func);
                    self.hold_stored_function_args(&sinks, args, &params, None, *span);
                    // A `once` call uses the value up, which a place behind a borrow
                    // cannot give.
                    let lend = match mode {
                        FunctionMode::Once => {
                            self.record_move(func);
                            None
                        }
                        _ => self.lend_function_value(func, mode == FunctionMode::Mut),
                    };
                    self.end_lends(lend.into_iter().collect());
                    return Some(self.dynamic_call_result(&params, &found, &ret, *span));
                }
                self.record_error(TypeError::NotCallable {
                    ty: expr_ty,
                    span: *span,
                });
                Some(Type::Unknown)
            }
        }
    }

    /// A closure literal called where it is written, `(|x| x + 1)(4)`: its arguments are
    /// its context, so a parameter without an annotation takes its argument's type. The
    /// arguments are checked first for that reason; lowering takes the same order.
    fn check_closure_call(&mut self, callee: &Expr, args: &[Expr], span: Span) -> Type {
        let mut literal = callee;
        while let Expr::Paren(inner, _) = literal {
            literal = inner;
        }
        let Expr::Closure { params, .. } = literal else {
            return Type::Unknown;
        };
        if args.len() != params.len() {
            self.record_error(TypeError::ArgumentCountMismatch {
                expected: params.len(),
                found: args.len(),
                span,
            });
        }
        let mut arg_types = Vec::with_capacity(args.len());
        let mut lent = Vec::new();
        for (index, arg) in args.iter().enumerate() {
            let written = params
                .get(index)
                .and_then(|p| p.ty.as_ref())
                .and_then(|ty| self.resolve_type(ty));
            if matches!(written, Some(Type::Function { .. })) {
                self.function_value_slot = function_value_position(arg);
            }
            let found = self
                .check_expr(arg, written.as_ref())
                .unwrap_or(Type::Unknown);
            self.function_value_slot = None;
            if let Some(written) = &written {
                let found = shared_reborrow(found.clone(), written);
                if !matches!(found, Type::Unknown) && !self.assignable(&found, written) {
                    self.record_type_mismatch(written, found, arg.span());
                }
            }
            self.pass_argument(arg, written.as_ref().unwrap_or(&found), &mut lent);
            arg_types.push(found);
        }
        let lends = self.lend_arguments(lent);
        self.function_value_slot = function_value_position(callee);
        let context = closure_context(callee, arg_types, Type::Unknown);
        let ty = self.check_expr(callee, Some(&context));
        self.function_value_slot = None;
        if let Some(Type::Function { params, .. }) = &ty {
            let sinks = self.function_sinks_of(callee);
            self.hold_stored_function_args(&sinks, args, params, None, span);
        }
        // The literal runs while its arguments are lent, so its captures meet the lends.
        self.end_lends(lends);
        match ty {
            Some(Type::Function { ret, .. }) => *ret,
            _ => Type::Unknown,
        }
    }

    pub(super) fn check_path_expr(
        &mut self,
        type_name: &Identifier,
        member: &Identifier,
        span: &Span,
        expected: Option<&Type>,
    ) -> Option<Type> {
        // A standalone path is either a unit-variant enum value `E::V`
        // or an associated-function reference `Type::func`.
        if self.enum_defs.contains_key(&type_name.name) {
            return Some(self.check_enum_unit_path(&type_name.name, &member.name, *span, expected));
        }
        // Standalone path expression (not used as a call target).
        // Validate the struct and member exist; the type is a function type.
        if !self.struct_defs.contains_key(&type_name.name)
            && !self.newtype_defs.contains_key(&type_name.name)
        {
            self.record_error(TypeError::UnknownPathType {
                type_name: type_name.name.clone(),
                member: member.name.clone(),
                span: *span,
            });
            return Some(Type::Unknown);
        }
        let mangled = format!("{}__{}", type_name.name, member.name);
        if let Some(ty) = self.functions.get(&mangled) {
            Some(ty.clone())
        } else {
            self.record_error(TypeError::UnknownAssociatedFunction {
                type_name: type_name.name.clone(),
                member: member.name.clone(),
                span: *span,
            });
            Some(Type::Unknown)
        }
    }
}

/// A `&mut T` argument at a `&T` parameter, typed as the shared reborrow the call takes
/// of it. Anything else is returned unchanged.
fn shared_reborrow(found: Type, expected: &Type) -> Type {
    match (found, expected) {
        (
            Type::Reference {
                inner,
                mutable: true,
            },
            Type::Reference { mutable: false, .. },
        ) => Type::Reference {
            inner,
            mutable: false,
        },
        (found, _) => found,
    }
}

/// Whether `callee` is a closure literal, through any parentheses, with a parameter
/// that carries no annotation.
fn unannotated_closure(callee: &Expr) -> bool {
    let mut callee = callee;
    while let Expr::Paren(inner, _) = callee {
        callee = inner;
    }
    matches!(callee, Expr::Closure { params, .. } if params.iter().any(|p| p.ty.is_none()))
}

/// Whether `arg` is a closure literal, through any parentheses.
fn closure_literal_arg(arg: &Expr) -> bool {
    let mut arg = arg;
    while let Expr::Paren(inner, _) = arg {
        arg = inner;
    }
    matches!(arg, Expr::Closure { .. })
}

/// The `string` methods whose result is a view into the receiver's bytes.
const STRING_VIEW_METHODS: [&str; 6] = [
    "slice",
    "char_slice",
    "chars",
    "char_indices",
    "lines",
    "split",
];

/// Whether `expr` is a string literal, parenthesized or not: `.rodata` text that no
/// statement end releases.
fn is_string_literal(expr: &ast_types::Expr) -> bool {
    match expr {
        ast_types::Expr::Paren(inner, _) => is_string_literal(inner),
        ast_types::Expr::Literal(shared_types::Literal::String(_), _) => true,
        _ => false,
    }
}

/// `*name`, the callee a call of a binding that borrows a function value stands for.
fn deref_of_binding(name: &str, span: Span) -> Expr {
    Expr::Deref {
        operand: Box::new(Expr::Identifier(Identifier {
            name: name.to_string(),
            span,
        })),
        span,
    }
}
