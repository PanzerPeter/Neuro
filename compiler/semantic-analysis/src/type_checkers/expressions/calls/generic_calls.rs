// Generic calls: turbofish seeding, inference through bounds, associated functions of
// generic types, and where-predicates.

use super::{
    BoundMethod, SHAPE_COUNT_METHOD, SHAPE_RANK_METHOD, closure_literal_arg, shared_reborrow,
};
use crate::errors::TypeError;
use crate::type_checkers::derivable::{COMPARABLE_TRAIT, PARTIAL_EQ_TRAIT};
use crate::type_checkers::dynamic_names::{DynamicBindings, bind_dynamic_names};
use crate::type_checkers::expressions::{TypeChecker, declarations, eval_const_predicate};
use crate::type_checkers::operator_traits::{OUTPUT_ASSOC, is_operator_trait};
use crate::type_checkers::statements::{function_value_position, temporary_borrow_position};
use crate::type_checkers::{BoundInfo, GenericFnSig};
use crate::types::Type;
use ast_types::Expr;
use shared_types::Span;
use std::collections::HashMap;

impl TypeChecker {
    /// The generic signature of `type_name`'s associated function `mangled`, declared over
    /// `params` and `ret`. `Cell::new(42)` on a generic type is generic over the type's
    /// parameters, which a call infers like a generic function's, since lowering builds it
    /// on one instance of the type; the function's own parameters, if it declares any,
    /// follow the type's in the one turbofish a call or an instance can write. `None` for a
    /// function that is generic over nothing.
    pub(crate) fn assoc_generic_signature(
        &mut self,
        type_name: &str,
        mangled: &str,
        params: Vec<Type>,
        ret: Type,
    ) -> Option<GenericFnSig> {
        let method_generics = self.generic_methods.get(mangled).cloned();
        let Some((_, type_params)) = self.instance_parts(type_name) else {
            return method_generics.map(|own| own.signature(params, ret));
        };
        let declared = match self.generic_enums.get(type_name) {
            Some(def) => def.generics.clone(),
            None => self
                .generic_structs
                .get(type_name)
                .map(|def| def.generics.clone())
                .unwrap_or_default(),
        };
        // The type's extent and const parameters take a value in the turbofish.
        let saved = self.enter_method_generics(&declared, &[]);
        let type_consts = self.method_generics(&declared, &[]).const_types;
        self.exit_method_generics(saved);
        let mut sig = GenericFnSig {
            param_names: type_params.iter().map(|g| g.to_string()).collect(),
            const_types: type_consts,
            params,
            ret,
            where_predicates: Vec::new(),
            bounds: HashMap::new(),
            fixed: HashMap::new(),
        };
        if let Some(own) = method_generics {
            sig.param_names.extend(own.param_names);
            sig.const_types.extend(own.const_types);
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
    pub(super) fn check_bound_assoc_call(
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
    pub(crate) fn check_trait_bounds(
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
    /// declared trait is, and so is every operator trait, which the compiler knows by name
    /// instead.
    pub(crate) fn is_checkable_bound(&self, trait_name: &str) -> bool {
        trait_name == PARTIAL_EQ_TRAIT
            || trait_name == COMPARABLE_TRAIT
            || is_operator_trait(trait_name)
            || self.traits.contains_key(trait_name)
    }

    /// Bind each type parameter a bound's `<Assoc = V>` names to what the bounded parameter's
    /// type argument binds `Assoc` to, until nothing more binds: `V` may itself be bounded by
    /// another parameter's binding.
    pub(super) fn infer_from_bound_bindings(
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
    pub(super) fn bound_assoc_type(
        &mut self,
        trait_name: &str,
        concrete: &Type,
        assoc: &str,
        span: Span,
    ) -> Option<Type> {
        if assoc == OUTPUT_ASSOC
            && is_operator_trait(trait_name)
            && !matches!(concrete, Type::Generic(_))
        {
            return self.operator_output(trait_name, concrete);
        }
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
    pub(crate) fn check_generic_call(
        &mut self,
        func_name: &str,
        type_args: &[ast_types::GenericArg],
        args: &[ast_types::Expr],
        span: shared_types::Span,
    ) -> Type {
        let mut sig = match self.generic_funcs.get(func_name) {
            Some(s) => s.clone(),
            None => return Type::Unknown,
        };
        sig.ret = self.call_result(func_name, sig.ret, span);
        self.check_generic_call_with(func_name, &sig, type_args, args, None, span)
    }

    /// [`Self::check_generic_call`] against an explicit signature: an associated function
    /// of a generic type is generic over the type's parameters without being a template
    /// of its own, and a generic method over its own. `receiver` is a method's, paired
    /// with whether it is taken `&mut`, as [`Self::check_receiver_call_args`] takes it.
    pub(super) fn check_generic_call_with(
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

        // A const parameter binds to `Type::ConstValue`, and an explicit turbofish seeds it.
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
            if expected.is_none() && self.refuse_untyped_exit(arg) {
                continue;
            }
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

        self.check_where_predicates(&sig.where_predicates, &subst);

        let ret = self.substitute_generic(&sig.ret, &subst, span);
        self.substitute_dynamic(&ret, &dynamic_bound, span)
    }

    /// `ty` with every type parameter `subst` binds replaced, and every position that
    /// names one of `open`, the callee's parameters nothing has bound yet, left as
    /// `Unknown`, which a closure's context reads as "not fixed".
    pub(super) fn partially_substituted(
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
    pub(super) fn names_any(&self, ty: &Type, names: &[String]) -> bool {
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
    pub(super) fn check_impl_bounds(&mut self, receiver: &str, method: &str, span: Span) {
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
    pub(super) fn generic_method_key(&self, receiver: &Type, method: &str) -> Option<&String> {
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
    pub(super) fn check_shape_param_method(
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
    pub(crate) fn seed_turbofish(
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
}
