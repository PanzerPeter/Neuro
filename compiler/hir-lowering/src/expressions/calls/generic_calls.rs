//! Generic calls: instantiating generic functions, associated functions of generic types,
//! and generic methods, with their inferred type arguments.

use super::{SCALAR_TYPE_NAMES, borrow_self_arg, coerce_to_params};
use crate::{Lowerer, LoweringError};
use ast_types::Expr;
use neuro_hir::{HirExpr, HirExprKind, HirType};

impl Lowerer {
    /// Lower a call to a generic function to a call to its monomorphized instance.
    /// The concrete type arguments are inferred by unifying the template's
    /// parameter annotations against the lowered arguments' resolved types; the
    /// instance is queued for emission and the call refers to its mangled name.
    pub(crate) fn lower_generic_call(
        &mut self,
        name: &str,
        type_args: &[ast_types::GenericArg],
        args: &[Expr],
        span: shared_types::Span,
    ) -> Result<HirExpr, LoweringError> {
        let template = self.generic_templates[name].clone();
        let gnames: std::collections::HashSet<String> = template
            .generics
            .iter()
            .filter(|g| {
                matches!(
                    g.kind,
                    ast_types::GenericParamKind::Type | ast_types::GenericParamKind::Shape
                )
            })
            .map(|g| g.name.name.clone())
            .collect();
        let cnames: std::collections::HashSet<String> = template
            .generics
            .iter()
            .filter(|g| {
                matches!(
                    g.kind,
                    ast_types::GenericParamKind::Const(_) | ast_types::GenericParamKind::Extent
                )
            })
            .map(|g| g.name.name.clone())
            .collect();

        let mut subst: std::collections::HashMap<String, HirType> =
            std::collections::HashMap::new();
        let mut const_subst: std::collections::HashMap<String, u64> =
            std::collections::HashMap::new();
        // Seed explicit turbofish arguments before inference, positionally.
        self.seed_turbofish(&template.generics, type_args, &mut subst, &mut const_subst)?;

        let params: Vec<&ast_types::Type> = template.params.iter().map(|p| &p.ty).collect();
        let lowered_args = self.lower_generic_args(
            &params,
            args,
            &gnames,
            &cnames,
            &mut subst,
            &mut const_subst,
        )?;
        self.infer_from_bounds(&template.generics, &mut subst, &mut const_subst);

        // The signature is resolved here, at the request, so an extent in it with no value
        // at these arguments is reported against this call's chain.
        let request = crate::Chain {
            depth: self.mono_chain.depth,
            origin: self.mono_chain.origin.or(Some(span)),
        };
        let (param_tys, ret) = self
            .instance_signature(&template, subst.clone(), const_subst.clone())
            .map_err(|error| {
                error.in_instance(request, || crate::describe_instance(name, &const_subst))
            })?;
        let lowered_args = coerce_to_params(lowered_args, &param_tys);

        let mangled = crate::mangle_instance(name, &template.generics, &subst, &const_subst);
        if crate::autodiff::is_grad(&template.attributes) {
            let written = ast_types::FunctionDef {
                return_type: Some(crate::autodiff::gradient_result(&template)),
                body: Vec::new(),
                ..(*template).clone()
            };
            let (_, result) =
                self.instance_signature(&written, subst.clone(), const_subst.clone())?;
            let grad =
                crate::autodiff::GradParams::of(&template.params, &template.attributes, result)?;
            self.grad_params.insert(mangled.clone(), grad);
        }
        if !self.mono_seen.contains(&mangled) {
            let chain = self.next_link(name, Some(span))?;
            self.mono_seen.insert(mangled.clone());
            self.mono_pending.push(crate::MonoInstance {
                chain,
                mangled: mangled.clone(),
                fn_name: name.to_string(),
                subst,
                const_subst,
            });
        }

        // A template's written return type names the extents its arguments bind.
        let ret = crate::extents::instantiate_result(
            crate::extents::ExtentSignature::of(&template.params, template.return_type.as_ref())
                .as_ref(),
            &lowered_args,
            ret,
        );
        let callee = HirExpr::new(
            HirExprKind::Variable(mangled),
            HirType::Function {
                params: param_tys,
                ret: Box::new(ret.clone()),
            },
            span,
        );
        Ok(HirExpr::new(
            HirExprKind::Call {
                callee: Box::new(callee),
                args: lowered_args,
            },
            ret,
            span,
        ))
    }

    /// The parameter and return types of the generic function `name` at the instance its
    /// turbofish `type_args` names in full.
    pub(crate) fn generic_instance_signature(
        &mut self,
        name: &str,
        type_args: &[ast_types::GenericArg],
    ) -> Result<(Vec<HirType>, HirType), LoweringError> {
        let template = self.generic_templates.get(name).cloned().ok_or_else(|| {
            LoweringError::UnresolvedCall {
                target: name.to_string(),
            }
        })?;
        let mut subst = std::collections::HashMap::new();
        let mut const_subst = std::collections::HashMap::new();
        self.seed_turbofish(&template.generics, type_args, &mut subst, &mut const_subst)?;
        self.instance_signature(&template, subst, const_subst)
    }

    /// `template`'s concrete parameter and return types under the given bindings.
    pub(super) fn instance_signature(
        &mut self,
        template: &ast_types::FunctionDef,
        subst: std::collections::HashMap<String, HirType>,
        const_subst: std::collections::HashMap<String, u64>,
    ) -> Result<(Vec<HirType>, HirType), LoweringError> {
        let saved_ty = std::mem::replace(&mut self.type_subst, subst);
        let saved_c = std::mem::replace(&mut self.const_subst, const_subst);
        let resolved = template
            .params
            .iter()
            .map(|param| self.resolve_type(&param.ty))
            .collect::<Result<Vec<_>, _>>()
            .and_then(|params| {
                let ret = self.template_return_type(template, &params)?;
                Ok((params, ret))
            });
        self.type_subst = saved_ty;
        self.const_subst = saved_c;
        resolved
    }

    /// Lower a generic call's arguments, unifying each with its parameter as it goes. An
    /// argument whose parameter is a scalar type, written as one or a parameter already
    /// bound by the turbofish or an earlier argument, is lowered against that type, so a
    /// literal there takes it, as in a non-generic call. A closure literal handed to a
    /// function-typed parameter waits for the others, then takes what they bound of its
    /// signature. The checker types the arguments by the same rules and in the same order;
    /// the result keeps the arguments' own order.
    pub(crate) fn lower_generic_args(
        &mut self,
        params: &[&ast_types::Type],
        args: &[Expr],
        gnames: &std::collections::HashSet<String>,
        cnames: &std::collections::HashSet<String>,
        subst: &mut std::collections::HashMap<String, HirType>,
        const_subst: &mut std::collections::HashMap<String, u64>,
    ) -> Result<Vec<HirExpr>, LoweringError> {
        let deferred = |i: usize| {
            matches!(params.get(i), Some(ast_types::Type::Function { .. }))
                && matches!(crate::closures::peel_parens(&args[i]), Expr::Closure { .. })
        };
        let order: Vec<usize> = (0..args.len())
            .filter(|i| !deferred(*i))
            .chain((0..args.len()).filter(|i| deferred(*i)))
            .collect();
        let mut lowered: Vec<Option<HirExpr>> = (0..args.len()).map(|_| None).collect();
        for i in order {
            let Some(param) = params.get(i) else {
                lowered[i] = Some(self.lower_expr(&args[i], None)?);
                continue;
            };
            let mutable = match param {
                ast_types::Type::Reference { mutable, .. } => Some(*mutable),
                _ => None,
            };
            let arg = &*borrow_self_arg(&args[i], mutable);
            let larg = match param {
                ast_types::Type::Function { .. } => {
                    let hint = self.generic_closure_hint(param, gnames, cnames, subst, const_subst);
                    self.lower_function_arg(arg, &hint?)?
                }
                _ => {
                    let expected = match param {
                        ast_types::Type::Named(ident) => match subst.get(&ident.name) {
                            Some(bound) => Some(bound.clone()),
                            None if gnames.contains(&ident.name)
                                || cnames.contains(&ident.name) =>
                            {
                                None
                            }
                            None if SCALAR_TYPE_NAMES.contains(&ident.name.as_str()) => {
                                Some(self.resolve_type(param)?)
                            }
                            None => None,
                        },
                        ast_types::Type::Reference {
                            inner,
                            mutable: false,
                            ..
                        } => match inner.as_ref() {
                            ast_types::Type::Named(ident) => match subst.get(&ident.name) {
                                Some(bound) => Some(bound.clone()),
                                None if gnames.contains(&ident.name)
                                    || cnames.contains(&ident.name) =>
                                {
                                    None
                                }
                                // Only a hint: an unresolved name leaves the argument to be
                                // typed on its own.
                                None => self.resolve_type(inner).ok(),
                            }
                            .filter(|ty| matches!(ty, HirType::String))
                            .map(|ty| HirType::Reference {
                                inner: Box::new(ty),
                                mutable: false,
                            }),
                            _ => None,
                        },
                        _ => None,
                    }
                    .filter(|ty| {
                        crate::expressions::coercion::is_scalar(ty)
                            || crate::expressions::coercion::is_string_view(ty)
                            || matches!(ty, HirType::Function { .. })
                    });
                    self.lower_expr(arg, expected.as_ref())?
                }
            };
            self.unify_ast_hir(param, &larg.ty, gnames, cnames, subst, const_subst);
            lowered[i] = Some(larg);
        }
        lowered
            .into_iter()
            .map(|arg| {
                arg.ok_or_else(|| LoweringError::Malformed {
                    detail: "a generic call argument was never lowered".to_string(),
                })
            })
            .collect()
    }

    /// What the function-typed parameter `param` of a generic call fixes of a closure
    /// literal's type so far: each position resolved under the bindings inferred until
    /// now, and `None` where it still names a parameter nothing has bound.
    pub(super) fn generic_closure_hint(
        &mut self,
        param: &ast_types::Type,
        gnames: &std::collections::HashSet<String>,
        cnames: &std::collections::HashSet<String>,
        subst: &std::collections::HashMap<String, HirType>,
        const_subst: &std::collections::HashMap<String, u64>,
    ) -> Result<crate::closures::ClosureHint, LoweringError> {
        let ast_types::Type::Function { params, ret, .. } = param else {
            return Ok(crate::closures::ClosureHint::default());
        };
        let saved_ty = std::mem::replace(&mut self.type_subst, subst.clone());
        let saved_c = std::mem::replace(&mut self.const_subst, const_subst.clone());
        let mut fixed = |ty: &ast_types::Type| match crate::items::mentions_any(
            ty,
            gnames,
            cnames,
            subst,
            const_subst,
        ) {
            true => Ok(None),
            false => self.resolve_type(ty).map(Some),
        };
        let hint = params
            .iter()
            .map(&mut fixed)
            .collect::<Result<Vec<_>, _>>()
            .and_then(|params| {
                Ok(crate::closures::ClosureHint {
                    params,
                    ret: fixed(ret)?,
                })
            });
        self.type_subst = saved_ty;
        self.const_subst = saved_c;
        hint
    }

    /// The associated function or method `member` a generic `impl` of the template `base`
    /// declares.
    pub(super) fn generic_assoc_fn(
        &self,
        base: &str,
        member: &str,
    ) -> Option<&ast_types::MethodDef> {
        self.generic_impls
            .get(base)?
            .iter()
            .flat_map(|imp| &imp.methods)
            .find(|m| m.name.name == member)
    }

    /// Lower `Cell::new(42)` or `Cell::get(c)` on a generic type: the arguments (and any
    /// turbofish) infer the instance, mirroring the checker, and the call goes to that
    /// instance's function. A method's receiver is its first argument, taken as `base`
    /// applied to its own parameters, behind the borrow its `self` form takes, as the
    /// checker types a method called by path.
    pub(super) fn lower_generic_assoc_call(
        &mut self,
        base: &str,
        member: &str,
        type_args: &[ast_types::GenericArg],
        args: &[Expr],
        span: shared_types::Span,
    ) -> Result<HirExpr, LoweringError> {
        let generics = self.template_generics(base);
        let (params, own_generics): (Vec<ast_types::Type>, Vec<ast_types::GenericParam>) = self
            .generic_assoc_fn(base, member)
            .map(|m| {
                let receiver = m.self_param.as_ref().map(|mode| {
                    let owned = ast_types::Type::Generic {
                        name: shared_types::Identifier::new(base.to_string(), span),
                        args: generics
                            .iter()
                            .map(|g| {
                                ast_types::GenericArg::Type(ast_types::Type::Named(g.name.clone()))
                            })
                            .collect(),
                        lifetimes: Vec::new(),
                        span,
                    };
                    match mode {
                        ast_types::SelfParam::Owned => owned,
                        _ => ast_types::Type::Reference {
                            inner: Box::new(owned),
                            mutable: matches!(mode, ast_types::SelfParam::RefMut),
                            lifetime: None,
                            span,
                        },
                    }
                });
                let params = receiver
                    .into_iter()
                    .chain(m.params.iter().map(|p| p.ty.clone()))
                    .collect();
                (params, m.generics.clone())
            })
            .unwrap_or_default();
        // The function's own parameters follow the type's, in the names and in the
        // turbofish, so an argument they fix is typed by them as the checker types it.
        let all_generics: Vec<_> = generics.iter().chain(&own_generics).cloned().collect();
        let (gnames, cnames) = crate::items::generic_name_sets(&all_generics);
        let mut subst = std::collections::HashMap::new();
        let mut const_subst = std::collections::HashMap::new();
        self.seed_turbofish(&all_generics, type_args, &mut subst, &mut const_subst)?;
        let params: Vec<&ast_types::Type> = params.iter().collect();
        let lowered_args = self.lower_generic_args(
            &params,
            args,
            &gnames,
            &cnames,
            &mut subst,
            &mut const_subst,
        )?;

        let instance = self.type_instance(base, member, &generics, &subst, &const_subst)?;
        if self
            .generic_methods
            .contains_key(&format!("{}__{}", instance, member))
        {
            let own_args = type_args.get(generics.len()..).unwrap_or_default();
            return self.generic_assoc_instance_call(
                &instance,
                member,
                own_args,
                lowered_args,
                span,
            );
        }

        let (params, ret) = self.assoc_signature(&instance, member)?;
        // `Cell::new::<&dyn Named>(&thing)`: the instance's parameter may want an unsizing.
        let lowered_args = coerce_to_params(lowered_args, &params);
        let callee = HirExpr::new(
            HirExprKind::Path {
                type_name: instance,
                member: member.to_string(),
            },
            HirType::Function {
                params,
                ret: Box::new(ret.clone()),
            },
            span,
        );
        Ok(HirExpr::new(
            HirExprKind::Call {
                callee: Box::new(callee),
                args: lowered_args,
            },
            ret,
            span,
        ))
    }

    /// The instance of the generic type `base` that `subst` and `const_subst` bind each of
    /// its `generics` in, for a call to its associated function `member`.
    pub(super) fn type_instance(
        &mut self,
        base: &str,
        member: &str,
        generics: &[ast_types::GenericParam],
        subst: &std::collections::HashMap<String, HirType>,
        const_subst: &std::collections::HashMap<String, u64>,
    ) -> Result<String, LoweringError> {
        let mut instance_args = Vec::with_capacity(generics.len());
        for gp in generics {
            let arg = match gp.kind {
                ast_types::GenericParamKind::Type | ast_types::GenericParamKind::Shape => {
                    subst.get(&gp.name.name).cloned().map(crate::MonoArg::Type)
                }
                ast_types::GenericParamKind::Const(_) | ast_types::GenericParamKind::Extent => {
                    const_subst
                        .get(&gp.name.name)
                        .copied()
                        .map(crate::MonoArg::Const)
                }
            };
            instance_args.push(arg.ok_or_else(|| LoweringError::UnresolvedType {
                name: format!("{}::{} parameter '{}'", base, member, gp.name.name),
            })?);
        }
        let instance = if self.is_generic_enum(base) {
            self.instantiate_generic_enum(base, &instance_args)?
        } else {
            self.instantiate_generic_struct(base, &instance_args)?
        };
        // A path names the instance without building a value of it, so its deferred
        // methods are ensured here rather than at a construction.
        let named = if self.is_generic_enum(base) {
            HirType::Enum(instance.clone())
        } else {
            HirType::Struct(instance.clone())
        };
        self.ensure_deferred_method(&named, member)?;
        Ok(instance)
    }

    /// The parameter types of `type_name`'s associated function `member` at the instance
    /// its turbofish `type_args` names in full: a generic type's parameters, then the
    /// function's own, in the order a call's turbofish lists them.
    pub(crate) fn assoc_instance_params(
        &mut self,
        type_name: &str,
        member: &str,
        type_args: &[ast_types::GenericArg],
        span: shared_types::Span,
    ) -> Result<Vec<HirType>, LoweringError> {
        let generics = self.template_generics(type_name);
        let (instance, own_args) = if generics.is_empty() {
            (type_name.to_string(), type_args)
        } else {
            let mut subst = std::collections::HashMap::new();
            let mut const_subst = std::collections::HashMap::new();
            self.seed_turbofish(&generics, type_args, &mut subst, &mut const_subst)?;
            let instance =
                self.type_instance(type_name, member, &generics, &subst, &const_subst)?;
            (
                instance,
                type_args.get(generics.len()..).unwrap_or_default(),
            )
        };
        let key = format!("{instance}__{member}");
        if self.generic_methods.contains_key(&key) {
            let name = self
                .instantiate_generic_method(&key, own_args, &[], span)?
                .0;
            return Ok(self.assoc_signature(&instance, &name)?.0);
        }
        Ok(self.assoc_signature(&instance, member)?.0)
    }

    /// A call to the generic associated function or method `member` of `type_name`, a
    /// concrete type or an instance, at the instance its own parameters select. A method's
    /// receiver leads `lowered_args`; only the arguments after it bind the method's own
    /// parameters.
    pub(super) fn generic_assoc_instance_call(
        &mut self,
        type_name: &str,
        member: &str,
        type_args: &[ast_types::GenericArg],
        lowered_args: Vec<HirExpr>,
        span: shared_types::Span,
    ) -> Result<HirExpr, LoweringError> {
        let key = format!("{}__{}", type_name, member);
        let own = lowered_args
            .get(usize::from(self.generic_method_takes_self(&key))..)
            .unwrap_or_default();
        let (name, _, ret) = self.instantiate_generic_method(&key, type_args, own, span)?;
        // A call by path passes the receiver, so it coerces against the whole signature.
        let (params, _) = self.assoc_signature(type_name, &name)?;
        let lowered_args = coerce_to_params(lowered_args, &params);
        let callee = HirExpr::new(
            HirExprKind::Path {
                type_name: type_name.to_string(),
                member: name,
            },
            HirType::Function {
                params,
                ret: Box::new(ret.clone()),
            },
            span,
        );
        Ok(HirExpr::new(
            HirExprKind::Call {
                callee: Box::new(callee),
                args: lowered_args,
            },
            ret,
            span,
        ))
    }

    /// The visible parameter and return types of `method` called through a `dyn` of
    /// `trait_name`: the trait's declaration, its supertraits' included, since no
    /// implementor is known until the vtable picks one at run time. A position naming an
    /// associated type takes what the object's `Trait<Assoc = T>` form, `assoc`, binds.
    pub(crate) fn dyn_method_signature(
        &mut self,
        trait_name: &str,
        assoc: &[(String, HirType)],
        method: &str,
    ) -> Result<(Vec<HirType>, HirType), LoweringError> {
        let sig = self
            .trait_closure(trait_name)
            .iter()
            .filter_map(|name| self.traits.get(name))
            .flatten()
            .find(|m| m.name == method)
            .cloned()
            .ok_or_else(|| LoweringError::UnresolvedCall {
                target: format!("dyn {trait_name}.{method}"),
            })?;
        if assoc.is_empty() {
            return Ok((sig.params, sig.ret));
        }
        let mut subst = self.type_subst.clone();
        for (name, ty) in assoc {
            subst.insert(format!("Self::{name}"), ty.clone());
        }
        let saved = std::mem::replace(&mut self.type_subst, subst);
        let resolved = self.resolve_signature(&sig.decl.0, sig.decl.1.as_ref());
        self.type_subst = saved;
        resolved
    }

    /// Resolve a signature's parameter and return types, `void` for a missing return.
    fn resolve_signature(
        &mut self,
        params: &[ast_types::Type],
        ret: Option<&ast_types::Type>,
    ) -> Result<(Vec<HirType>, HirType), LoweringError> {
        let params = params
            .iter()
            .map(|ty| self.resolve_type(ty))
            .collect::<Result<_, _>>()?;
        let ret = match ret {
            Some(ty) => self.resolve_type(ty)?,
            None => HirType::Void,
        };
        Ok((params, ret))
    }

    /// Whether the generic method template `key` takes a `self` receiver.
    pub(super) fn generic_method_takes_self(&self, key: &str) -> bool {
        self.generic_methods
            .get(key)
            .is_some_and(|t| t.def.self_param.is_some())
    }

    /// The mutability of the borrow the generic method template `key` takes its receiver
    /// by, `None` when it takes none.
    pub(super) fn generic_method_borrows_self(&self, key: &str) -> Option<bool> {
        match self.generic_methods.get(key)?.def.self_param.as_ref()? {
            ast_types::SelfParam::Owned => None,
            ast_types::SelfParam::Ref => Some(false),
            ast_types::SelfParam::RefMut => Some(true),
        }
    }

    /// The key of `method` on `receiver` when that method is generic.
    pub(crate) fn generic_method_key(&self, receiver: &HirType, method: &str) -> Option<String> {
        let (HirType::Struct(name) | HirType::Enum(name) | HirType::Newtype { name, .. }) =
            receiver
        else {
            return None;
        };
        let key = format!("{}__{}", name, method);
        self.generic_methods.contains_key(&key).then_some(key)
    }
}
