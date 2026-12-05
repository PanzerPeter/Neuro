// Calls: free functions, methods, associated functions, and generic instantiation.
//
// Reached from the `check_expr` dispatch in this module's `mod.rs`. Every file
// here adds methods to the same `impl TypeChecker` block.

use super::builtins::{CAST_METHOD, PARSE_METHOD, TO_CHECKED_METHOD};
use super::lending::Lend;
use super::{COLLECTION_CTOR, TypeChecker, VEC_WITH_CAPACITY, declarations, eval_const_predicate};
use crate::errors::TypeError;
use crate::symbol_table::param_origin;
use crate::type_checkers::closures::closure_context;
use crate::type_checkers::container_iterators::views_builtin_receiver;
use crate::type_checkers::declarations::traits::{
    collect_self_assoc, declares_generics, signature_types,
};
use crate::type_checkers::derivable::{COMPARABLE_TRAIT, PARTIAL_EQ_TRAIT};
use crate::type_checkers::dynamic_names::{DynamicBindings, bind_dynamic_names};
use crate::type_checkers::operator_traits::comparison_method;
use crate::type_checkers::range_values::missing_method;
use crate::type_checkers::resolution::{SELF_ASSOC_PREFIX, SELF_TYPE_NAME};
use crate::type_checkers::statements::{
    borrow_target_of, function_value_position, temporary_borrow_position,
};
use crate::type_checkers::tensor_shape::AS_SHAPE_METHOD;
use crate::type_checkers::tensors::TENSOR_TYPE_NAME;
use crate::type_checkers::{BoundInfo, GenericFnSig};
use crate::types::{CollectionKind, FunctionMode, Type};
use ast_types::{Expr, GenericArg, SelfParam};
use shared_types::{Identifier, Span};
use std::borrow::Cow;
use std::collections::HashMap;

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

        // Newtype construction `Name(value)`: a call whose callee names a
        // newtype builds a value of that newtype from a single inner-typed argument.
        if let Some(inner) = self.lookup_newtype_inner(func_name).cloned() {
            return Some(self.check_newtype_construction(func_name, &inner, args, span));
        }

        // A user-defined function of the same name shadows the builtin: only consult the
        // panic-family and standard-output resolvers when no such function is registered.
        if !self.functions.contains_key(func_name) {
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

    /// An argument holding a closure that may store a function value it is called with
    /// ([`Self::function_sinks_of`]) can be called by the callee with any function value the
    /// call hands it, so each such store target holds what the other arguments carry.
    fn hold_forwarded_arguments(&mut self, args: &[Expr], params: &[Type], span: Span) {
        for (at, arg) in args.iter().enumerate() {
            let sinks = self.function_sinks_of(arg);
            self.hold_stored_function_args(&sinks, args, params, Some(at), span);
        }
    }

    /// The bindings a call through `callee`, a function value, may store a function-valued
    /// argument in: what it holds by `&mut` that some closure body stores a function-valued
    /// parameter in, and the binding holding `callee` itself when the closure keeps the
    /// argument in a capture it took by value. Read off the borrows, so a copy of the
    /// closure, or a container or struct holding it, answers the same.
    pub(crate) fn function_sinks_of(&self, callee: &Expr) -> Vec<String> {
        let (held, own) = match callee {
            Expr::Paren(inner, _) => return self.function_sinks_of(inner),
            // A literal holding the value itself dies with the statement.
            Expr::Closure { span, .. } => {
                let held = self
                    .borrowing_closures
                    .get(span)
                    .into_iter()
                    .flatten()
                    .filter(|(_, exclusive)| *exclusive)
                    .filter_map(|(place, _)| {
                        let depth = self.symbols.defining_depth(place)?;
                        Some((place.clone(), depth))
                    })
                    .collect();
                (held, None)
            }
            other => {
                let Some(root) = Self::place_root_name(other) else {
                    return Vec::new();
                };
                let own = self.symbols.is_self_sink(&root).then(|| root.clone());
                (self.symbols.exclusive_borrows(&root), own)
            }
        };
        held.into_iter()
            .filter(|sink| self.function_sinks.contains(sink))
            .map(|(place, _)| place)
            .chain(own)
            .collect()
    }

    /// Make each of `sinks` hold what every function-valued argument but the one at `skip`
    /// borrows, refusing a borrow of a place that dies before the sink does.
    pub(crate) fn hold_stored_function_args(
        &mut self,
        sinks: &[String],
        args: &[Expr],
        params: &[Type],
        skip: Option<usize>,
        span: Span,
    ) {
        for sink in sinks {
            let before = self.symbols.borrow_count(sink);
            for (index, (arg, param)) in args.iter().zip(params).enumerate() {
                if Some(index) != skip && self.holds_function_value(param) {
                    self.hold_carried_borrows(sink, arg, param);
                }
            }
            self.refuse_outliving_borrows(sink, before, span);
        }
    }

    /// `args` with each bare `self` a reference parameter takes written as the reborrow it
    /// is: in a method that borrows its receiver, `self` is `self: &Self`. Lowering writes
    /// the same borrow.
    fn borrow_self_args<'a>(
        &mut self,
        args: &'a [ast_types::Expr],
        params: &[Type],
    ) -> Cow<'a, [ast_types::Expr]> {
        let mut args = Cow::Borrowed(args);
        if self.self_is_owned {
            return args;
        }
        for (i, param) in params.iter().enumerate().take(args.len()) {
            if let Type::Reference { mutable, .. } = param
                && matches!(&args[i], Expr::Identifier(ident) if ident.name == "self")
            {
                let arg = &mut args.to_mut()[i];
                self.self_reborrows.insert(arg.span(), *mutable);
                *arg = Expr::Reference {
                    span: arg.span(),
                    operand: Box::new(arg.clone()),
                    mutable: *mutable,
                };
            }
        }
        args
    }

    /// The result of a call to a callee whose parameters may name dynamic extents: each
    /// name takes the extent its first argument gives it, and a name no argument gives
    /// becomes an anonymous `?` (see `dynamic_names`).
    pub(crate) fn dynamic_call_result(
        &mut self,
        params: &[Type],
        found: &[Type],
        ret: &Type,
        span: Span,
    ) -> Type {
        let mut bound = DynamicBindings::new();
        for (param, arg) in params.iter().zip(found) {
            bind_dynamic_names(param, arg, &mut bound);
        }
        self.substitute_dynamic(ret, &bound, span)
    }

    /// Refuse every borrow of a temporary among `args`: the call may store it into a
    /// `&mut` argument, which outlives the statement the temporary dies with.
    fn refuse_stored_temporary_borrows(&mut self, args: &[ast_types::Expr]) {
        for span in args.iter().filter_map(temporary_borrow_position) {
            if let Some(at) = self.call_temporary_borrows.iter().position(|s| *s == span) {
                self.call_temporary_borrows.remove(at);
                self.record_error(TypeError::TemporaryBorrowEscapes { span });
            }
        }
    }

    /// Refuse the borrows of temporaries a call's arguments took from index `before` on
    /// when its result of type `result` may hold one: binding the result would keep the
    /// borrow past the statement its temporary dies with.
    pub(crate) fn refuse_escaping_temporary_borrows(
        &mut self,
        before: usize,
        result: Option<&Type>,
    ) {
        let lent = self.call_temporary_borrows.split_off(before);
        let keeps = result.is_some_and(|ty| self.may_hold_borrow(ty));
        if !keeps {
            return;
        }
        for span in lent {
            self.record_error(TypeError::TemporaryBorrowEscapes { span });
        }
    }

    /// A callee may store any borrow it is handed into a `&mut` argument whose referent
    /// can hold one (`func set(h: &mut H, s: &string) { h.r = s }`), and unless its
    /// lifetimes say which, the binding behind each such argument holds every borrow the
    /// call's other inputs carry: a borrowed argument, what an argument value holds, and a
    /// borrow of the receiver with whatever it holds. A signature naming every lifetime of
    /// the referent narrows that to the inputs whose types name one of them. A referent that
    /// holds function values and no reference takes only what is function-valued: no closure
    /// over a reference parameter leaves its call, so `opt.step(&batch)` keeps nothing of
    /// `batch`. A referent that is the caller's storage (reached through a parameter or
    /// `self`) takes nothing of this function's frame, as a direct store into it does not.
    fn hold_argument_stores(
        &mut self,
        receiver: Option<(&ast_types::Expr, bool)>,
        args: &[ast_types::Expr],
        params: &[Type],
        span: Span,
    ) {
        // Each holder with the argument it came in as (`None` is the receiver), and
        // whether it can hold a reference.
        let mut holders: Vec<(Option<usize>, bool, Vec<String>)> = Vec::new();
        for (index, (arg, param)) in args.iter().zip(params).enumerate() {
            if let Type::Reference {
                inner,
                mutable: true,
            } = param
                && self.may_hold_borrow(inner)
            {
                let references = self.type_holds_reference(inner);
                holders.push((Some(index), references, self.store_target_bindings(arg)));
            }
        }
        let receiver_root = receiver.and_then(|(expr, _)| Self::place_root_name(expr));
        let receiver_ty = receiver.and_then(|(expr, _)| self.projection_type(expr));
        if let Some((expr, true)) = receiver
            && let Some(ty) = &receiver_ty
            && self.may_hold_borrow(ty.referent())
        {
            let references = self.type_holds_reference(ty.referent());
            holders.push((None, references, self.store_target_bindings(expr)));
        }
        if holders.iter().any(|(_, references, _)| *references) {
            self.refuse_stored_temporary_borrows(args);
        }
        // Only this call's own summary: arguments checked outside a call expression (an
        // operator's, inside a closure argument) must not read an enclosing call's.
        let flow = self
            .call_flows
            .last()
            .filter(|(call, _)| *call == span)
            .and_then(|(_, flow)| flow.clone());
        let takes = |target: Option<usize>, source: Option<usize>| {
            flow.as_ref()
                .is_none_or(|flow| flow.store_takes_argument(target, source))
        };
        for (own, references, targets) in holders {
            let receiver_carries = references
                || receiver_ty
                    .as_ref()
                    .is_some_and(|ty| self.holds_function_value(ty.referent()));
            let sources: Vec<usize> = args
                .iter()
                .zip(params)
                .enumerate()
                .filter(|(index, (_, param))| {
                    Some(*index) != own
                        && (references || self.holds_function_value(param))
                        && takes(own, Some(*index))
                })
                .map(|(index, _)| index)
                .collect();
            let takes_receiver = own.is_some() && receiver_carries && takes(own, None);
            for holder in targets {
                // The caller's storage: what is stored there is judged as a store through
                // the parameter it came in as.
                let caller_param = param_origin(&holder).map(str::to_string).or_else(|| {
                    self.current_fn_outliving
                        .contains(&holder)
                        .then(|| holder.clone())
                });
                if let Some(param) = caller_param {
                    for index in &sources {
                        self.check_stored_through_reference(&args[*index], Some(&param));
                    }
                    if takes_receiver && let Some((expr, _)) = receiver {
                        self.check_stored_through_reference(expr, Some(&param));
                    }
                    continue;
                }
                let before = self.symbols.borrow_count(&holder);
                for index in &sources {
                    self.hold_carried_borrows(&holder, &args[*index], &params[*index]);
                }
                if takes_receiver
                    && let Some(root) = &receiver_root
                    && *root != holder
                {
                    self.symbols.attach_borrow(&holder, root, false);
                    self.symbols.inherit_borrows(&holder, root);
                }
                self.refuse_outliving_borrows(&holder, before, span);
            }
        }
    }

    /// The bindings a store through `arg`, handed to a `&mut` parameter, writes into:
    /// the place `&mut place` names, or what a `&mut` binding passed on borrows. A
    /// parameter or `self` reached that way is the caller's storage, so it is not one.
    fn store_target_bindings(&self, arg: &ast_types::Expr) -> Vec<String> {
        if let Some((place, _)) = borrow_target_of(arg) {
            return vec![place];
        }
        // `&mut *r` writes where `r` points, as `r` itself does.
        let place = match arg {
            ast_types::Expr::Reference { operand, .. } => operand.as_ref(),
            other => other,
        };
        let Some(root) = Self::place_root_name(place) else {
            return Vec::new();
        };
        match self.symbols.lookup(&root).map(|info| &info.ty) {
            Some(Type::Reference { .. }) => self.symbols.borrowed_places(&root),
            Some(_) => vec![root],
            None => Vec::new(),
        }
    }

    /// The `&mut` binding `arg` names bare. A call reborrows such a binding rather than
    /// moving it, so it is not a borrow expression the transient counts see.
    fn reborrowed_binding(&self, arg: &ast_types::Expr) -> Option<String> {
        let mut place = arg;
        while let ast_types::Expr::Paren(inner, _) = place {
            place = inner;
        }
        let ast_types::Expr::Identifier(ident) = place else {
            return None;
        };
        match self.symbols.lookup(&ident.name).map(|info| &info.ty) {
            Some(Type::Reference { mutable: true, .. }) => Some(ident.name.clone()),
            _ => None,
        }
    }

    /// Reject one `&mut` binding reborrowed twice by a single call where either
    /// reborrow is exclusive. Both live until the call returns, so the callee would hold
    /// two paths to one place and write through one while reading through the other:
    /// the one-`&mut`-at-a-time rule, which `g(&mut x, &mut x)` already meets at the
    /// borrow site. Separate calls do not overlap, so this is per call, not per statement.
    ///
    /// An exclusive reborrow is also refused while a binding holds a shared borrow of
    /// what the reference points at (`val r = &v.items[0]` or `val r = v.first()`, then
    /// `touch(v)`): the callee could free what that borrow reads. A `&mut self` receiver
    /// is checked the same way by `check_mut_self_receiver`.
    fn check_reborrow_exclusivity(
        &mut self,
        receiver: Option<(&ast_types::Expr, bool)>,
        args: &[ast_types::Expr],
        params: &[Type],
    ) {
        let mut seen: Vec<(String, bool)> = receiver
            .and_then(|(expr, exclusive)| {
                self.reborrowed_binding(expr).map(|name| (name, exclusive))
            })
            .into_iter()
            .collect();
        for (arg, param) in args.iter().zip(params) {
            let Some(name) = self.reborrowed_binding(arg) else {
                continue;
            };
            let exclusive = matches!(param, Type::Reference { mutable: true, .. });
            if exclusive {
                self.refuse_frozen_reborrow(&name, "", arg.span());
            }
            if seen
                .iter()
                .any(|(prior, prior_exclusive)| *prior == name && (*prior_exclusive || exclusive))
            {
                self.record_error(TypeError::CannotMutablyBorrowWhileBorrowed {
                    name: name.clone(),
                    span: arg.span(),
                });
            }
            seen.push((name, exclusive));
        }
    }

    /// Refuse an exclusive reborrow of the sub-place `path` of the `&mut` binding `name`
    /// while a live binding holds a shared borrow through it. A held exclusive one is
    /// refused where `name` is read.
    pub(crate) fn refuse_frozen_reborrow(&mut self, name: &str, path: &str, span: Span) {
        if self
            .symbols
            .persistent_borrow_counts_at(name, path)
            .is_some_and(|(shared, _)| shared > 0)
        {
            self.record_error(TypeError::CannotMutablyBorrowWhileBorrowed {
                name: name.to_string(),
                span,
            });
        }
    }

    /// The generic signature of `type_name`'s associated function `mangled`, declared over
    /// `params` and `ret`. `Cell::new(42)` on a generic type is generic over the type's
    /// parameters, which a call infers like a generic function's, since lowering builds it
    /// on one instance of the type; the function's own parameters, if it declares any,
    /// follow the type's in the one turbofish a call or an instance can write. `None` for a
    /// function that is generic over nothing.
    pub(crate) fn assoc_generic_signature(
        &self,
        type_name: &str,
        mangled: &str,
        params: Vec<Type>,
        ret: Type,
    ) -> Option<GenericFnSig> {
        let method_generics = self.generic_methods.get(mangled).cloned();
        let Some((_, type_params)) = self.instance_parts(type_name) else {
            return method_generics.map(|own| own.signature(params, ret));
        };
        let mut sig = GenericFnSig {
            param_names: type_params.iter().map(|g| g.to_string()).collect(),
            const_types: HashMap::new(),
            params,
            ret,
            where_predicates: Vec::new(),
            bounds: HashMap::new(),
            fixed: HashMap::new(),
        };
        if let Some(own) = method_generics {
            sig.param_names.extend(own.param_names);
            sig.const_types = own.const_types;
            sig.where_predicates = own.where_predicates;
            sig.bounds = own.bounds;
        }
        // The impl's own bounds name the type's parameters, which are inferred alongside
        // the function's.
        if let Some(impl_bounds) = self.impl_bounds.get(mangled) {
            for (param, bounds) in impl_bounds {
                sig.bounds
                    .entry(param.clone())
                    .or_default()
                    .extend(bounds.iter().cloned());
            }
        }
        Some(sig)
    }

    /// Type `T::member(args)`, an associated function one of `T`'s bounds declares. Each
    /// instance calls its type argument's own function, so the bound's signature is all a
    /// body checked once can rely on. A method with a receiver is not reached this way.
    fn check_bound_assoc_call(
        &mut self,
        param: &str,
        member: &str,
        type_args: &[ast_types::GenericArg],
        args: &[ast_types::Expr],
        span: Span,
    ) -> Type {
        let receiverless = self.param_bounds(param, span).iter().any(|bound| {
            self.traits
                .get(&bound.trait_name)
                .and_then(|info| info.methods.get(member))
                .is_some_and(|sig| sig.self_param.is_none())
        });
        match receiverless
            .then(|| self.resolve_generic_trait_method(param, member, span))
            .flatten()
        {
            Some(BoundMethod::Plain(params, ret)) => {
                if !type_args.is_empty() {
                    self.record_error(TypeError::TurbofishCountMismatch {
                        name: member.to_string(),
                        expected: 0,
                        found: type_args.len(),
                        span,
                    });
                }
                self.check_call_args(args, &params, span);
                ret
            }
            Some(BoundMethod::Generic(sig, _)) => {
                self.check_generic_call_with(member, &sig, type_args, args, None, span)
            }
            None => {
                self.record_error(TypeError::UnknownAssociatedFunction {
                    type_name: param.to_string(),
                    member: member.to_string(),
                    span,
                });
                Type::Unknown
            }
        }
    }

    /// Verify each bounded type parameter's concrete argument implements every required
    /// trait. A concrete struct or enum satisfies `T: Tr` when an `impl Tr for Type`
    /// exists; a type parameter passed through from an enclosing generic satisfies it
    /// when that parameter carries the same bound. Any other type (e.g. a primitive) has
    /// no user-trait impl and therefore fails the bound.
    pub(super) fn check_trait_bounds(
        &mut self,
        bounds: &HashMap<String, Vec<BoundInfo>>,
        subst: &HashMap<String, Type>,
        span: Span,
    ) {
        for (param, param_bounds) in bounds {
            let Some(concrete) = subst.get(param) else {
                continue;
            };
            for bound in param_bounds {
                // A bound naming an unknown trait is reported once at the impl/decl site;
                // skip it here so the same typo is not echoed at every call.
                if !self.is_checkable_bound(&bound.trait_name) {
                    continue;
                }
                if !self.satisfies_bound(concrete, &bound.trait_name) {
                    self.record_error(TypeError::TraitBoundNotSatisfied {
                        param: param.clone(),
                        ty: concrete.clone(),
                        trait_name: bound.trait_name.clone(),
                        span,
                    });
                    continue;
                }
                // `T: Source<Item = U>` constrains by another parameter of the same list,
                // so the binding is compared at what this call made of `U`.
                let mut bound = bound.clone();
                for (_, ty) in &mut bound.assoc {
                    *ty = self.substitute_generic(ty, subst, span);
                }
                self.check_assoc_bindings(&bound, concrete, span);
            }
        }
    }

    /// Whether a bound naming `trait_name` is checked against a call's type arguments: a
    /// declared trait is, and so are `PartialEq` and `Comparable`, which the compiler knows
    /// by name instead.
    pub(crate) fn is_checkable_bound(&self, trait_name: &str) -> bool {
        trait_name == PARTIAL_EQ_TRAIT
            || trait_name == COMPARABLE_TRAIT
            || self.traits.contains_key(trait_name)
    }

    /// Bind each type parameter a bound's `<Assoc = V>` names to what the bounded parameter's
    /// type argument binds `Assoc` to, until nothing more binds: `V` may itself be bounded by
    /// another parameter's binding.
    fn infer_from_bound_bindings(
        &mut self,
        bounds: &HashMap<String, Vec<BoundInfo>>,
        subst: &mut HashMap<String, Type>,
        span: Span,
    ) {
        loop {
            let before = subst.len();
            for (param, param_bounds) in bounds {
                let Some(concrete) = subst.get(param).cloned() else {
                    continue;
                };
                for bound in param_bounds {
                    for (assoc, written) in &bound.assoc {
                        if let Some(found) =
                            self.bound_assoc_type(&bound.trait_name, &concrete, assoc, span)
                        {
                            // A mismatch is reported by the bound check that follows.
                            let _ = self.unify_generic(written, &found, subst);
                        }
                    }
                }
            }
            if subst.len() == before {
                return;
            }
        }
    }

    /// What `concrete`'s implementation of `trait_name` binds `assoc` to. A type parameter
    /// passed through from an enclosing generic has no impl to read, so its own bound answers.
    fn bound_assoc_type(
        &mut self,
        trait_name: &str,
        concrete: &Type,
        assoc: &str,
        span: Span,
    ) -> Option<Type> {
        match concrete {
            Type::Struct(name) | Type::Enum(name) | Type::Newtype(name) => self
                .impl_assoc
                .get(&(trait_name.to_string(), name.clone()))
                .and_then(|b| b.get(assoc))
                .cloned(),
            Type::Generic(name) => self
                .param_bounds(name, span)
                .iter()
                .find(|o| o.trait_name == trait_name)
                .and_then(|outer| {
                    outer
                        .assoc
                        .iter()
                        .find(|(n, _)| n == assoc)
                        .map(|(_, ty)| ty.clone())
                }),
            _ => None,
        }
    }

    /// Verify a `Trait<Assoc = T>` bound against what the concrete type argument's impl
    /// bound that associated type to. A type parameter passed through from an enclosing
    /// generic has no impl to read, so its own bound is what must answer.
    pub(crate) fn check_assoc_bindings(&mut self, bound: &BoundInfo, concrete: &Type, span: Span) {
        for (assoc, expected) in &bound.assoc {
            let found = self.bound_assoc_type(&bound.trait_name, concrete, assoc, span);
            if found
                .as_ref()
                .is_some_and(|f| f.is_compatible_with(expected))
            {
                continue;
            }
            self.record_error(TypeError::AssociatedTypeBoundMismatch {
                trait_name: bound.trait_name.clone(),
                assoc: assoc.clone(),
                expected: expected.clone(),
                found: found.unwrap_or(Type::Unknown),
                ty: concrete.clone(),
                span,
            });
        }
    }

    /// Type-check a call to a generic function: infer each type parameter from
    /// the corresponding argument, validate arity and per-argument compatibility, and
    /// return the substituted return type.
    pub(super) fn check_generic_call(
        &mut self,
        func_name: &str,
        type_args: &[ast_types::GenericArg],
        args: &[ast_types::Expr],
        span: shared_types::Span,
    ) -> Type {
        let sig = match self.generic_funcs.get(func_name) {
            Some(s) => s.clone(),
            None => return Type::Unknown,
        };
        self.check_generic_call_with(func_name, &sig, type_args, args, None, span)
    }

    /// [`Self::check_generic_call`] against an explicit signature: an associated function
    /// of a generic type is generic over the type's parameters without being a template
    /// of its own, and a generic method over its own. `receiver` is a method's, paired
    /// with whether it is taken `&mut`, as [`Self::check_receiver_call_args`] takes it.
    fn check_generic_call_with(
        &mut self,
        func_name: &str,
        sig: &GenericFnSig,
        type_args: &[ast_types::GenericArg],
        args: &[ast_types::Expr],
        receiver: Option<(&ast_types::Expr, bool)>,
        span: shared_types::Span,
    ) -> Type {
        let args = &*self.borrow_kernel_inputs(func_name, args);
        let args = &*self.borrow_self_args(args, &sig.params);

        if args.len() != sig.params.len() {
            self.record_error(TypeError::ArgumentCountMismatch {
                expected: sig.params.len(),
                found: args.len(),
                span,
            });
        }

        // Seed the substitution with explicit turbofish arguments, then infer the
        // rest from the call arguments. A const parameter binds to `Type::ConstValue`.
        let mut subst = sig.fixed.clone();
        self.seed_turbofish(
            func_name,
            &sig.param_names,
            &sig.const_types,
            type_args,
            &mut subst,
            span,
        );

        // A closure literal handed to a function-typed parameter waits for the other
        // arguments, which may bind the type parameters its own parameters are written
        // in (`apply(|x| x * x, 5)`). Lowering takes the arguments in the same order.
        let deferred = |arg: &ast_types::Expr, param: &Type| {
            matches!(param, Type::Function { .. }) && closure_literal_arg(arg)
        };
        let order = args
            .iter()
            .zip(sig.params.iter())
            .filter(|(arg, param)| !deferred(arg, param))
            .chain(
                args.iter()
                    .zip(sig.params.iter())
                    .filter(|(arg, param)| deferred(arg, param)),
            );
        let mut lent = Vec::new();
        let mut recheck = Vec::new();
        let mut dynamic_bound = DynamicBindings::new();
        for (arg, param) in order {
            // A scalar or `&string` parameter, written as one or through a type parameter
            // the turbofish or an earlier argument has bound, types its argument as a
            // non-generic call's does, so a literal there takes it. A function-typed one
            // hands a closure literal the signature inferred so far. Lowering applies the
            // same rule.
            let expected = match param {
                Type::Generic(name) => subst.get(name).cloned(),
                Type::Reference {
                    inner,
                    mutable: false,
                } => match &**inner {
                    Type::Generic(name) => subst.get(name).map(|bound| Type::Reference {
                        inner: Box::new(bound.clone()),
                        mutable: false,
                    }),
                    _ => Some(param.clone()),
                },
                Type::Function { .. } => {
                    let open: Vec<String> = sig
                        .param_names
                        .iter()
                        .filter(|name| !subst.contains_key(*name))
                        .cloned()
                        .collect();
                    Some(self.partially_substituted(param, &subst, &open, arg.span()))
                }
                other => Some(other.clone()),
            }
            .filter(|ty| {
                ty.is_scalar() || ty.is_string_view() || matches!(ty, Type::Function { .. })
            });
            if matches!(param, Type::Function { .. }) {
                self.function_value_slot = function_value_position(arg);
            }
            // A parameter whose every type parameter the turbofish or an earlier argument has
            // bound is a concrete type, so its argument coerces to it as a non-generic call's
            // does: `twice::<&dyn Named>(&thing)`, `first::<&[i32]>(&array)`.
            let open: Vec<String> = sig
                .param_names
                .iter()
                .filter(|name| !subst.contains_key(*name))
                .cloned()
                .collect();
            let bound_param = (!self.names_any(param, &open))
                .then(|| self.substitute_generic(param, &subst, arg.span()));
            self.temporary_borrow_slot = temporary_borrow_position(arg);
            let checked = self.check_expr(arg, expected.as_ref());
            self.function_value_slot = None;
            self.temporary_borrow_slot = None;
            let arg_ty = shared_reborrow(checked.unwrap_or(Type::Unknown), param);
            bind_dynamic_names(param, &arg_ty, &mut dynamic_bound);
            let unified = matches!(arg_ty, Type::Unknown)
                || self.unify_generic(param, &arg_ty, &mut subst)
                || bound_param
                    .as_ref()
                    .is_some_and(|bound| self.assignable(&arg_ty, bound));
            if unified && declarations::writes_extent_expr(param) {
                recheck.push((param, arg_ty.clone(), arg.span()));
            }
            if !unified {
                // A shape parameter this argument contradicts is reported by name: the
                // expected type below was itself inferred from an earlier argument, so
                // printing it alone leaves the reader to work out which extent moved.
                match declarations::conflicting_shape_param(param, &arg_ty, &subst) {
                    Some((name, expected, found)) => {
                        self.record_error(TypeError::TensorShapeParamConflict {
                            name,
                            expected,
                            found,
                            span: arg.span(),
                        })
                    }
                    None => {
                        let expected = self.substitute_generic(param, &subst, arg.span());
                        self.record_type_mismatch(&expected, arg_ty, arg.span())
                    }
                }
            }
            // A by-value argument moves a non-Copy binding into the callee.
            self.pass_argument(arg, param, &mut lent);
        }
        // An extent expression accepts until the names it reads are bound, which a later
        // argument may do, so it is compared once every argument has bound what it can.
        for (param, arg_ty, arg_span) in recheck {
            if !matches!(arg_ty, Type::Unknown) && !self.unify_generic(param, &arg_ty, &mut subst) {
                let expected = self.substitute_generic(param, &subst, arg_span);
                self.record_type_mismatch(&expected, arg_ty, arg_span);
            }
        }
        let lends = self.lend_arguments(lent);
        self.end_lends(lends);
        self.check_reborrow_exclusivity(receiver, args, &sig.params);
        // What a `&mut Slot<T>` argument can hold depends on `T`, so only the instance says.
        let instance_params: Vec<Type> = sig
            .params
            .iter()
            .map(|param| self.substitute_generic(param, &subst, span))
            .collect();
        self.hold_argument_stores(receiver, args, &instance_params, span);

        // A parameter named only in another's bound (`V` in `T: Src<Item = V>`) is what the
        // type argument's impl binds that associated type to.
        self.infer_from_bound_bindings(&sig.bounds, &mut subst, span);

        // Every parameter must be bound, by inference or turbofish. A type argument is
        // unconstrained: the body was move-checked against an abstract `T` that is
        // conservatively non-`Copy`, so it stays valid whichever type arrives here.
        for pname in &sig.param_names {
            if !subst.contains_key(pname) {
                self.record_error(TypeError::GenericParamNotInferable {
                    name: pname.clone(),
                    span,
                });
            }
        }

        // Trait bounds (`T: Drawable`) are satisfied when the inferred concrete type
        // argument has a matching `impl Trait for T`.
        self.check_trait_bounds(&sig.bounds, &subst, span);

        // Value predicates (`where N > 0`) are checked against the concrete const values.
        self.check_where_predicates(&sig.where_predicates, &subst);

        let ret = self.substitute_generic(&sig.ret, &subst, span);
        self.substitute_dynamic(&ret, &dynamic_bound, span)
    }

    /// `ty` with every type parameter `subst` binds replaced, and every position that
    /// names one of `open`, the callee's parameters nothing has bound yet, left as
    /// `Unknown`, which a closure's context reads as "not fixed".
    fn partially_substituted(
        &mut self,
        ty: &Type,
        subst: &HashMap<String, Type>,
        open: &[String],
        span: Span,
    ) -> Type {
        match ty {
            Type::Function { params, ret, mode } => Type::Function {
                params: params
                    .iter()
                    .map(|p| self.partially_substituted(p, subst, open, span))
                    .collect(),
                ret: Box::new(self.partially_substituted(ret, subst, open, span)),
                mode: *mode,
            },
            other if self.names_any(other, open) => Type::Unknown,
            other => self.substitute_generic(other, subst, span),
        }
    }

    /// Whether `ty` names any of the type parameters `names`.
    fn names_any(&self, ty: &Type, names: &[String]) -> bool {
        match ty {
            Type::Generic(name) => names.contains(name),
            Type::Reference { inner, .. } => self.names_any(inner, names),
            Type::Array { element, .. } | Type::Tensor { element, .. } => {
                self.names_any(element, names)
            }
            Type::Tuple(elements) | Type::Collection { args: elements, .. } => {
                elements.iter().any(|e| self.names_any(e, names))
            }
            Type::Function { params, ret, .. } => {
                params.iter().any(|p| self.names_any(p, names)) || self.names_any(ret, names)
            }
            Type::Struct(name) | Type::Enum(name) => self
                .instance_parts(name)
                .is_some_and(|(_, args)| args.iter().any(|a| self.names_any(a, names))),
            _ => false,
        }
    }

    /// Check a method call on an instance of a generic type against the bounds the
    /// method's `impl` puts on the type's parameters: `c.get()` on a `Cell<i32>` needs
    /// `i32: Show` when the impl is `impl<T: Show> Cell<T>`.
    fn check_impl_bounds(&mut self, receiver: &str, method: &str, span: Span) {
        let Some((base, args)) = self.instance_parts(receiver) else {
            return;
        };
        let Some(bounds) = self.impl_bounds.get(&format!("{base}__{method}")).cloned() else {
            return;
        };
        let generics = match self.generic_enums.get(&base) {
            Some(def) => &def.generics,
            None => match self.generic_structs.get(&base) {
                Some(def) => &def.generics,
                None => return,
            },
        };
        let subst: HashMap<String, Type> = generics
            .iter()
            .map(|g| g.name.name.clone())
            .zip(args)
            .collect();
        self.check_trait_bounds(&bounds, &subst, span);
    }

    /// The key of `method` on `receiver` when that method is generic.
    fn generic_method_key(&self, receiver: &Type, method: &str) -> Option<&String> {
        let (Type::Struct(name) | Type::Enum(name) | Type::Newtype(name)) = receiver.referent()
        else {
            return None;
        };
        let key = self.impl_methods.get(name)?.get(method)?;
        self.generic_methods.contains_key(key).then_some(key)
    }

    /// `S.rank()` and `S.count()` on a shape parameter `S` in scope, the axis count and the
    /// element count of the shape it stands for, both `u64`. `None` when the receiver is
    /// no shape parameter, a local of that name included.
    fn check_shape_param_method(
        &mut self,
        object: &Expr,
        field: &shared_types::Identifier,
        args: &[Expr],
        span: Span,
    ) -> Option<Type> {
        let Expr::Identifier(ident) = object else {
            return None;
        };
        if self.symbols.lookup(&ident.name).is_some()
            || !matches!(self.const_scope.get(&ident.name), Some(Type::Shape(_)))
        {
            return None;
        }
        if field.name != SHAPE_RANK_METHOD && field.name != SHAPE_COUNT_METHOD {
            self.record_error(TypeError::ShapeParamAsValue {
                name: ident.name.clone(),
                span: field.span,
            });
            return Some(Type::Unknown);
        }
        self.check_call_args(args, &[], span);
        Some(Type::U64)
    }

    /// Bind explicit turbofish generic arguments into `subst`, positionally against
    /// the callee's declared parameters. A const parameter takes a const argument (bound
    /// to [`Type::ConstValue`]); a type parameter takes a type argument. Kind or count
    /// mismatches are reported.
    pub(super) fn seed_turbofish(
        &mut self,
        callee: &str,
        param_names: &[String],
        const_types: &std::collections::HashMap<String, Type>,
        type_args: &[ast_types::GenericArg],
        subst: &mut std::collections::HashMap<String, Type>,
        span: shared_types::Span,
    ) {
        if type_args.is_empty() {
            return;
        }
        if type_args.len() != param_names.len() {
            self.record_error(TypeError::TurbofishCountMismatch {
                name: callee.to_string(),
                expected: param_names.len(),
                found: type_args.len(),
                span,
            });
            return;
        }
        for (pname, arg) in param_names.iter().zip(type_args.iter()) {
            let declared = const_types.get(pname);
            let is_shape = matches!(declared, Some(Type::Shape(_)));
            let is_const = declared.is_some() && !is_shape;
            // A bare name is parsed as a type, but naming a size parameter in scope it
            // passes the caller's own parameter on.
            let passed_on = match arg {
                ast_types::GenericArg::Type(ast_types::Type::Named(ident)) => self
                    .const_scope
                    .get(&ident.name)
                    .map(|own| (ident, own.clone())),
                _ => None,
            };
            match (arg, passed_on) {
                (_, Some((ident, own))) if declared.is_some() => {
                    let kind_agrees = if is_shape {
                        matches!(own, Type::Shape(_))
                    } else {
                        Some(&own) == declared
                    };
                    if !kind_agrees {
                        self.record_error(TypeError::TurbofishKindMismatch {
                            param: pname.clone(),
                            expected: if is_shape { "shape" } else { "const" }.to_string(),
                            span,
                        });
                        continue;
                    }
                    subst.insert(pname.clone(), Type::Generic(ident.name.clone()));
                }
                (ast_types::GenericArg::Const { value, .. }, _) if is_const => {
                    subst.insert(pname.clone(), Type::ConstValue(*value as u64));
                }
                (ast_types::GenericArg::Shape { dims, .. }, _) if is_shape => {
                    if let Some(axes) = self.resolve_tensor_shape(dims) {
                        subst.insert(pname.clone(), Type::Shape(axes));
                    }
                }
                (ast_types::GenericArg::Type(ty), _) if declared.is_none() => {
                    if let Some(resolved) = self.resolve_type(ty) {
                        subst.insert(pname.clone(), resolved);
                    }
                }
                _ => {
                    let expected = if is_shape {
                        "shape"
                    } else if is_const {
                        "const"
                    } else {
                        "type"
                    };
                    self.record_error(TypeError::TurbofishKindMismatch {
                        param: pname.clone(),
                        expected: expected.to_string(),
                        span,
                    });
                }
            }
        }
    }

    /// Evaluate every value predicate from a `where` clause against the concrete
    /// const values in `subst`. A predicate that resolves to `false` is an error, and so is
    /// one whose arithmetic has no value (a zero divisor, an overflow); one that cannot be
    /// fully evaluated (still symbolic) is skipped; it is re-checked at the concrete
    /// instantiation.
    pub(crate) fn check_where_predicates(
        &mut self,
        predicates: &[ast_types::Expr],
        subst: &std::collections::HashMap<String, Type>,
    ) {
        for pred in predicates {
            match eval_const_predicate(pred, subst) {
                Ok(Some(false)) => {
                    self.record_error(TypeError::ConstPredicateViolated { span: pred.span() });
                }
                Err((reason, span)) => {
                    self.record_error(TypeError::ConstHasNoValue { reason, span });
                }
                Ok(_) => {}
            }
        }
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

            // Method call: `instance.method(args)`
            // The object type determines which struct's methods to search.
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
                    Type::DynObject(trait_name) => {
                        let trait_name = trait_name.clone();
                        let Some(sig) = self.trait_member(&trait_name, &field.name).cloned() else {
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

                // The mangled function's first parameter is `self` (the struct).
                // Callers provide only the non-self arguments, so we skip param[0]
                // when checking arity and types.
                let func_ty = self.functions.get(&mangled).cloned();
                let (param_types, return_type) = match func_ty {
                    Some(Type::Function { params, ret, .. }) => (params, *ret),
                    _ => return Some(Type::Unknown),
                };

                // param_types[0] is the implicit `self`; user-visible params start at [1]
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
