//! Monomorphization: a generic struct or enum instantiated per type-argument list, its
//! impl methods registered for the instance, and the instance items emitted.

mod impls;

use neuro_hir::{HirField, HirFunction, HirImpl, HirItem, HirParam, HirStruct, HirType};

use crate::autodiff::METHOD_SEPARATOR;
use crate::{Lowerer, LoweringError, MonoInstance};

/// Split a monomorphized instance's positional arguments into a type substitution and a
/// const substitution, keyed by the template's generic parameter names in order.
pub(super) fn split_mono_args(
    generics: &[ast_types::GenericParam],
    args: &[crate::MonoArg],
) -> (
    std::collections::HashMap<String, HirType>,
    std::collections::HashMap<String, u64>,
) {
    let mut type_subst = std::collections::HashMap::new();
    let mut const_subst = std::collections::HashMap::new();
    for (gp, arg) in generics.iter().zip(args) {
        match arg {
            crate::MonoArg::Type(t) => {
                type_subst.insert(gp.name.name.clone(), t.clone());
            }
            crate::MonoArg::Const(v) => {
                const_subst.insert(gp.name.name.clone(), *v);
            }
        }
    }
    (type_subst, const_subst)
}

impl Lowerer {
    /// Materialize a monomorphized generic-struct instance: register its
    /// concrete fields and impl-method signatures, queue its HIR items for emission,
    /// and return the mangled instance name. Idempotent per instance.
    pub(crate) fn instantiate_generic_struct(
        &mut self,
        base: &str,
        args: &[crate::MonoArg],
    ) -> Result<String, LoweringError> {
        let template = match self.generic_structs.get(base) {
            Some(t) => t.clone(),
            None => {
                return Err(LoweringError::UnresolvedType {
                    name: base.to_string(),
                });
            }
        };
        let mangled = crate::mangle_struct_instance(base, args);
        if !self.struct_instances.contains_key(&mangled) {
            let chain = self.next_link(base, None)?;
            self.struct_instances
                .insert(mangled.clone(), (base.to_string(), args.to_vec()));
            let (subst, const_subst) = split_mono_args(&template.generics, args);

            let saved_ty = std::mem::replace(&mut self.type_subst, subst.clone());
            let saved_c = std::mem::replace(&mut self.const_subst, const_subst.clone());
            let mut fields = Vec::with_capacity(template.fields.len());
            for field in &template.fields {
                fields.push((field.name.name.clone(), self.resolve_type(&field.ty)?));
            }
            self.type_subst = saved_ty;
            self.const_subst = saved_c;
            self.structs.insert(mangled.clone(), fields);

            if self.clone_structs.contains(base) {
                self.clone_structs.insert(mangled.clone());
            }
            for set in [
                &mut self.partial_eq_structs,
                &mut self.debug_structs,
                &mut self.hashable_structs,
            ] {
                if set.contains(base) {
                    set.insert(mangled.clone());
                }
            }

            let impls = self.born_impls(base, &mangled, chain);
            self.register_instance_methods(base, &mangled, &subst, &const_subst, &impls)?;
            self.mono_struct_pending.push(crate::MonoStruct {
                chain,
                base: base.to_string(),
                mangled: mangled.clone(),
                subst,
                const_subst,
                impls,
            });
        }
        Ok(mangled)
    }

    /// Emit the HIR items for one monomorphized struct instance: an ordinary
    /// `HirItem::Struct` plus one `HirItem::Impl` per generic impl, with method bodies
    /// lowered under the impl's concrete type-parameter substitution.
    pub(super) fn emit_mono_struct(&mut self, ms: &crate::MonoStruct) -> Result<(), LoweringError> {
        let template = match self.generic_structs.get(&ms.base) {
            Some(t) => t.clone(),
            None => {
                return Err(LoweringError::UnresolvedType {
                    name: ms.base.clone(),
                });
            }
        };

        let saved_ty = std::mem::replace(&mut self.type_subst, ms.subst.clone());
        let saved_c = std::mem::replace(&mut self.const_subst, ms.const_subst.clone());
        let mut hir_fields = Vec::with_capacity(template.fields.len());
        for field in &template.fields {
            hir_fields.push(HirField {
                name: field.name.name.clone(),
                ty: self.resolve_type(&field.ty)?,
                span: field.span,
            });
        }
        self.type_subst = saved_ty;
        self.const_subst = saved_c;
        self.mono_items.push(HirItem::Struct(HirStruct {
            name: ms.mangled.clone(),
            written_name: super::written_name(&ms.base),
            fields: hir_fields,
            span: template.span,
        }));

        self.emit_instance_impls(
            &ms.base,
            &ms.mangled,
            &template.generics,
            &ms.subst,
            &ms.const_subst,
            &ms.impls,
        )
    }

    /// Materialize a monomorphized generic-enum instance: register its concrete
    /// variants, queue its HIR item for emission, and return the mangled instance name.
    /// Idempotent per instance.
    pub(crate) fn instantiate_generic_enum(
        &mut self,
        base: &str,
        args: &[crate::MonoArg],
    ) -> Result<String, LoweringError> {
        let template = match self.generic_enums.get(base) {
            Some(t) => t.clone(),
            None => {
                return Err(LoweringError::UnresolvedType {
                    name: base.to_string(),
                });
            }
        };
        let mangled = crate::mangle_struct_instance(base, args);
        if !self.enums.contains_key(&mangled) {
            let chain = self.next_link(base, None)?;
            let (subst, const_subst) = split_mono_args(&template.generics, args);
            let saved_ty = std::mem::replace(&mut self.type_subst, subst.clone());
            let saved_c = std::mem::replace(&mut self.const_subst, const_subst.clone());
            let variants = self.resolve_variants(&template);
            self.type_subst = saved_ty;
            self.const_subst = saved_c;
            self.enums.insert(mangled.clone(), variants?);
            self.enum_instance_base
                .insert(mangled.clone(), base.to_string());
            self.enum_instance_args
                .insert(mangled.clone(), args.to_vec());
            let impls = self.born_impls(base, &mangled, chain);
            self.register_instance_methods(base, &mangled, &subst, &const_subst, &impls)?;
            self.mono_enum_pending.push(crate::MonoEnum {
                chain,
                base: base.to_string(),
                mangled: mangled.clone(),
                subst,
                const_subst,
                impls,
            });
        }
        Ok(mangled)
    }

    /// The concrete instance a construction or pattern written with a generic enum's
    /// base name refers to, taken from the surrounding expected type.
    pub(crate) fn enum_instance_from_expected(
        &self,
        base: &str,
        expected: Option<&HirType>,
    ) -> Option<String> {
        let Some(HirType::Enum(name)) = expected else {
            return None;
        };
        (self.enum_instance_base.get(name).map(|s| s.as_str()) == Some(base)).then(|| name.clone())
    }

    /// Emit the HIR item for one monomorphized enum instance: an ordinary
    /// `HirItem::Enum` whose payload types are fully concrete.
    pub(super) fn emit_mono_enum(&mut self, me: &crate::MonoEnum) -> Result<(), LoweringError> {
        let template = match self.generic_enums.get(&me.base) {
            Some(t) => t.clone(),
            None => {
                return Err(LoweringError::UnresolvedType {
                    name: me.base.clone(),
                });
            }
        };
        let saved_ty = std::mem::replace(&mut self.type_subst, me.subst.clone());
        let saved_c = std::mem::replace(&mut self.const_subst, me.const_subst.clone());
        let lowered = self.lower_enum(&template);
        self.type_subst = saved_ty;
        self.const_subst = saved_c;
        let mut lowered = lowered?;
        lowered.name = me.mangled.clone();
        self.mono_items.push(HirItem::Enum(lowered));
        self.emit_instance_impls(
            &me.base,
            &me.mangled,
            &template.generics,
            &me.subst,
            &me.const_subst,
            &me.impls,
        )
    }

    /// Bind explicit turbofish arguments to `generics`, positionally.
    pub(crate) fn seed_turbofish(
        &mut self,
        generics: &[ast_types::GenericParam],
        type_args: &[ast_types::GenericArg],
        subst: &mut std::collections::HashMap<String, HirType>,
        const_subst: &mut std::collections::HashMap<String, u64>,
    ) -> Result<(), LoweringError> {
        for (gp, arg) in generics.iter().zip(type_args) {
            match arg {
                ast_types::GenericArg::Const { value, .. } => {
                    const_subst.insert(gp.name.name.clone(), *value as u64);
                }
                // The caller's own size parameter passed on: a bare name parses as a type.
                ast_types::GenericArg::Type(ast_types::Type::Named(id))
                    if self.const_subst.contains_key(&id.name) =>
                {
                    const_subst.insert(gp.name.name.clone(), self.const_subst[&id.name]);
                }
                ast_types::GenericArg::Type(ty) => {
                    subst.insert(gp.name.name.clone(), self.resolve_type(ty)?);
                }
                ast_types::GenericArg::Shape { dims, .. } => {
                    subst.insert(gp.name.name.clone(), self.resolve_shape_carrier(dims)?);
                }
            }
        }
        Ok(())
    }

    /// Lower the arguments of a call to the generic method `key` against what its
    /// instance already fixes (the impl's parameters) and what the turbofish names.
    pub(crate) fn lower_generic_method_args(
        &mut self,
        key: &str,
        type_args: &[ast_types::GenericArg],
        args: &[ast_types::Expr],
    ) -> Result<Vec<neuro_hir::HirExpr>, LoweringError> {
        let template = self.generic_methods.get(key).cloned().ok_or_else(|| {
            LoweringError::UnresolvedCall {
                target: key.to_string(),
            }
        })?;
        let def = &template.def;
        let (gnames, cnames) = generic_name_sets(&def.generics);
        let mut subst = template.subst.clone();
        let mut const_subst = template.const_subst.clone();
        self.seed_turbofish(&def.generics, type_args, &mut subst, &mut const_subst)?;
        let params: Vec<&ast_types::Type> = def.params.iter().map(|p| &p.ty).collect();
        self.lower_generic_args(
            &params,
            args,
            &gnames,
            &cnames,
            &mut subst,
            &mut const_subst,
        )
    }

    /// Instantiate the generic method `key` for one call, mirroring the checker: its own
    /// parameters come from the turbofish, then from unifying its parameter annotations
    /// against the lowered arguments. Queues the instance once and returns its method
    /// name within the type, with its visible (non-`self`) parameter types and return type.
    pub(crate) fn instantiate_generic_method(
        &mut self,
        key: &str,
        type_args: &[ast_types::GenericArg],
        lowered_args: &[neuro_hir::HirExpr],
        span: shared_types::Span,
    ) -> Result<(String, Vec<HirType>, HirType), LoweringError> {
        let template = self.generic_methods.get(key).cloned().ok_or_else(|| {
            LoweringError::UnresolvedCall {
                target: key.to_string(),
            }
        })?;
        let def = &template.def;
        let (gnames, cnames) = generic_name_sets(&def.generics);
        let mut subst = template.subst.clone();
        let mut const_subst = template.const_subst.clone();
        self.seed_turbofish(&def.generics, type_args, &mut subst, &mut const_subst)?;
        for (param, larg) in def.params.iter().zip(lowered_args) {
            self.unify_ast_hir(
                &param.ty,
                &larg.ty,
                &gnames,
                &cnames,
                &mut subst,
                &mut const_subst,
            );
        }
        self.infer_from_bounds(&def.generics, &mut subst, &mut const_subst);
        let unbound = def
            .generics
            .iter()
            .find(|g| !subst.contains_key(&g.name.name) && !const_subst.contains_key(&g.name.name));
        if let Some(gp) = unbound {
            return Err(LoweringError::UnresolvedType {
                name: format!("{} parameter '{}'", key, gp.name.name),
            });
        }

        // The instance marker holds a character no name can, so the instance never
        // collides with a method the type declares.
        let name = crate::mangle_instance(&def.name.name, &def.generics, &subst, &const_subst);
        let saved_ty = std::mem::replace(&mut self.type_subst, subst.clone());
        let saved_c = std::mem::replace(&mut self.const_subst, const_subst.clone());
        let signature = self.method_signature(&template.self_type, def);
        let instance_key = format!("{}__{}", template.type_name, name);
        let grad = self.register_grad_method(&instance_key, def, template.grad_result.as_ref());
        self.type_subst = saved_ty;
        self.const_subst = saved_c;
        let (params, ret) = signature?;
        grad?;

        self.functions
            .insert(instance_key.clone(), (params.clone(), ret.clone()));
        if self.mono_seen.insert(instance_key) {
            let chain = self.next_link(key, Some(span))?;
            self.mono_method_pending.push(crate::MonoMethod {
                chain,
                key: key.to_string(),
                name: name.clone(),
                subst,
                const_subst,
            });
        }
        let visible = match def.self_param {
            Some(_) => params.get(1..).unwrap_or_default().to_vec(),
            None => params,
        };
        Ok((name, visible, ret))
    }

    /// Emit one generic-method instance as a one-method `HirItem::Impl` of its type, so a
    /// backend lowers it, receiver and symbol included, exactly like a written method.
    pub(super) fn emit_mono_method(&mut self, mm: &crate::MonoMethod) -> Result<(), LoweringError> {
        let template = self.generic_methods.get(&mm.key).cloned().ok_or_else(|| {
            LoweringError::UnresolvedCall {
                target: mm.key.clone(),
            }
        })?;
        let mut const_types = template.const_types.clone();
        const_types.extend(self.const_param_types(&template.def.generics)?);
        let bodies = [&template.def];
        let owner = self.impl_declaring(&template.type_name, &template.def.name.name);
        let mut params: Vec<_> = template.def.generics.iter().collect();
        params.extend(owner.iter().flat_map(|imp| &imp.generics));
        self.param_receivers = self.declared_receivers(&params, &mm.subst, |pass, subst| {
            let self_type = match &owner {
                Some(imp) => pass.opaque_self_type(imp, &template.type_name, &subst)?,
                None => template.self_type.clone(),
            };
            pass.lower_instance_methods(&self_type, &bodies, subst, &mm.const_subst, &const_types)
                .map(drop)
        })?;
        let lowered = self.lower_instance_methods(
            &template.self_type,
            &bodies,
            mm.subst.clone(),
            &mm.const_subst,
            &const_types,
        );
        self.param_receivers.clear();
        let mut method = lowered?
            .pop()
            .ok_or_else(|| LoweringError::UnresolvedCall {
                target: mm.key.clone(),
            })?;
        method.name = mm.name.clone();
        let key = format!("{}{METHOD_SEPARATOR}{}", template.type_name, mm.name);
        self.marks.add(&key, &template.def.attributes);
        self.mono_items.push(HirItem::Impl(HirImpl {
            type_name: template.type_name.clone(),
            self_type: template.self_type.clone(),
            trait_name: None,
            methods: vec![method],
            span: template.def.span,
        }));
        Ok(())
    }

    /// Lower one monomorphized instance of a generic template: substitute its type
    /// parameters (via [`Lowerer::type_subst`]) and emit a concrete function named by
    /// the instance's mangled name.
    pub(super) fn lower_mono_instance(
        &mut self,
        instance: &MonoInstance,
    ) -> Result<HirFunction, LoweringError> {
        let template = match self.generic_templates.get(&instance.fn_name) {
            Some(t) => t.clone(),
            None => {
                return Err(LoweringError::UnresolvedCall {
                    target: instance.fn_name.clone(),
                });
            }
        };

        let generics: Vec<_> = template.generics.iter().collect();
        self.param_receivers =
            self.declared_receivers(&generics, &instance.subst, |pass, subst| {
                pass.lower_template(&template, instance, subst).map(drop)
            })?;
        let lowered = self.lower_template(&template, instance, instance.subst.clone());
        self.param_receivers.clear();
        lowered
    }

    /// Lower `template`'s signature and body under `subst`, named for `instance`.
    fn lower_template(
        &mut self,
        template: &ast_types::FunctionDef,
        instance: &MonoInstance,
        subst: std::collections::HashMap<String, HirType>,
    ) -> Result<HirFunction, LoweringError> {
        let const_types = self.const_param_types(&template.generics)?;
        let saved_ty = std::mem::replace(&mut self.type_subst, subst);
        let saved_c = std::mem::replace(&mut self.const_subst, instance.const_subst.clone());
        let saved_ct = std::mem::replace(&mut self.const_types, const_types);

        let mut params = Vec::with_capacity(template.params.len());
        for param in &template.params {
            params.push(HirParam {
                name: param.name.name.clone(),
                ty: self.resolve_type(&param.ty)?,
                span: param.span,
            });
        }
        let param_types: Vec<HirType> = params.iter().map(|param| param.ty.clone()).collect();
        let return_type = self.template_return_type(template, &param_types)?;

        let target = super::target_of(&template.attributes);
        self.push_scope();
        for param in &params {
            self.define(param.name.clone(), param.ty.clone());
        }
        let mut body = self.bind_parameter_extents(&template.params, template.span)?;
        body.extend(self.lower_function_body(
            &template.body,
            &return_type,
            template.return_type.as_ref(),
            target,
        )?);
        self.pop_scope();
        let result_extents = super::gpu_result_extents(
            target,
            &params,
            &return_type,
            &body,
            &template.name.name,
            template.span,
        )?;
        params.extend(super::caller_location_param(
            &template.attributes,
            template.span,
        ));

        self.type_subst = saved_ty;
        self.const_subst = saved_c;
        self.const_types = saved_ct;

        Ok(HirFunction {
            result_extents,
            name: instance.mangled.clone(),
            params,
            return_type,
            body,
            target,
            span: template.span,
        })
    }
}

/// The names of `generics` split by kind: type parameters, then const parameters.
pub(crate) fn generic_name_sets(
    generics: &[ast_types::GenericParam],
) -> (
    std::collections::HashSet<String>,
    std::collections::HashSet<String>,
) {
    let (types, consts): (Vec<_>, Vec<_>) = generics.iter().partition(|g| {
        matches!(
            g.kind,
            ast_types::GenericParamKind::Type | ast_types::GenericParamKind::Shape
        )
    });
    (
        types.iter().map(|g| g.name.name.clone()).collect(),
        consts.iter().map(|g| g.name.name.clone()).collect(),
    )
}

/// Whether `ty` names a type or const parameter of `gnames` / `cnames` that `subst` /
/// `const_subst` has not bound yet, so a context written in it fixes nothing there.
pub(crate) fn mentions_any(
    ty: &ast_types::Type,
    gnames: &std::collections::HashSet<String>,
    cnames: &std::collections::HashSet<String>,
    subst: &std::collections::HashMap<String, neuro_hir::HirType>,
    const_subst: &std::collections::HashMap<String, u64>,
) -> bool {
    let open_type = |name: &str| gnames.contains(name) && !subst.contains_key(name);
    let open_const = |name: &str| cnames.contains(name) && !const_subst.contains_key(name);
    let inner = |ty: &ast_types::Type| mentions_any(ty, gnames, cnames, subst, const_subst);
    match ty {
        ast_types::Type::Named(ident) => open_type(&ident.name) || open_const(&ident.name),
        ast_types::Type::Reference { inner: of, .. }
        | ast_types::Type::Slice { element: of, .. } => inner(of),
        ast_types::Type::Array { element, size, .. } => {
            matches!(size, ast_types::ArraySize::Const(id) if open_const(&id.name))
                || inner(element)
        }
        ast_types::Type::Tuple { elements, .. } => elements.iter().any(inner),
        ast_types::Type::Generic { args, .. } => args.iter().any(|arg| match arg {
            ast_types::GenericArg::Type(ty) => inner(ty),
            ast_types::GenericArg::Const { .. } => false,
            ast_types::GenericArg::Shape { dims, .. } => dims
                .iter()
                .any(|dim| dim_is_open(dim, &open_type, &open_const)),
        }),
        ast_types::Type::Function { params, ret, .. } => params.iter().any(inner) || inner(ret),
        ast_types::Type::Tensor {
            element_type,
            shape,
            ..
        } => {
            shape
                .iter()
                .any(|dim| dim_is_open(dim, &open_type, &open_const))
                || inner(element_type)
        }
        ast_types::Type::ImplTrait { .. } | ast_types::Type::DynTrait { .. } => false,
    }
}

/// Whether a shape entry reads a parameter nothing has bound yet: an extent parameter,
/// one inside an extent expression, or a splice.
fn dim_is_open(
    dim: &ast_types::TensorDim,
    open_type: &dyn Fn(&str) -> bool,
    open_const: &dyn Fn(&str) -> bool,
) -> bool {
    match &dim.extent {
        ast_types::TensorExtent::Param(id) => open_const(&id.name),
        ast_types::TensorExtent::Splice(id) => open_type(&id.name),
        ast_types::TensorExtent::Expr(expr) => reads_open(expr, open_type, open_const),
        ast_types::TensorExtent::Literal(_)
        | ast_types::TensorExtent::Dynamic(_)
        | ast_types::TensorExtent::NamedDynamic(_) => false,
    }
}

fn reads_open(
    expr: &ast_types::Expr,
    open_type: &dyn Fn(&str) -> bool,
    open_const: &dyn Fn(&str) -> bool,
) -> bool {
    match expr {
        ast_types::Expr::Identifier(id) => open_const(&id.name),
        ast_types::Expr::Paren(inner, _) => reads_open(inner, open_type, open_const),
        ast_types::Expr::Binary { left, right, .. } => {
            reads_open(left, open_type, open_const) || reads_open(right, open_type, open_const)
        }
        ast_types::Expr::Call { func, .. } => matches!(&**func,
            ast_types::Expr::FieldAccess { object, .. }
                if matches!(&**object, ast_types::Expr::Identifier(id) if open_type(&id.name))),
        _ => false,
    }
}
