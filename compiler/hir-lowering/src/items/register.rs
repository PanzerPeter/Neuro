//! The registration pre-pass: every struct, enum, trait, impl, function and constant
//! recorded before any body is lowered, so bodies resolve names regardless of order.

use crate::operator_traits::OperatorForm;
use ast_types::{
    ConstDef, EnumDef, FunctionDef, ImplDef, Item, MethodDef, SelfParam, StructDef, VariantPayload,
};
use neuro_hir::HirType;

use crate::{EnumVariantData, Lowerer, LoweringError};
use std::rc::Rc;

/// The `@derive(...)` attribute name and the trait arguments lowering cares about.
const DERIVE_ATTRIBUTE: &str = "derive";
pub(crate) const COPY_TRAIT: &str = "Copy";
pub(crate) const CLONE_TRAIT: &str = "Clone";
pub(crate) const PARTIAL_EQ_TRAIT: &str = "PartialEq";
pub(crate) const COMPARABLE_TRAIT: &str = "Comparable";
/// The numeric families. The compiler implements them for the scalars, so no `impl` names them.
pub(crate) const NUMERIC_TRAIT: &str = "Numeric";
pub(crate) const INTEGER_TRAIT: &str = "Integer";
pub(crate) const FLOAT_TRAIT: &str = "Float";
pub(crate) const DEBUG_TRAIT: &str = "Debug";
pub(crate) const HASHABLE_TRAIT: &str = "Hashable";

impl Lowerer {
    /// Build the global symbol tables (structs, methods, functions, constants) in a
    /// pre-pass so bodies see every item regardless of source order, mirroring the
    /// checker's registration passes.
    pub(crate) fn register_items(&mut self, items: &[Item]) -> Result<(), LoweringError> {
        // Newtype names first so they resolve as struct fields, enum payloads, or
        // other newtypes' inners regardless of source order.
        for item in items {
            if let Item::Newtype(def) = item {
                self.newtypes
                    .insert(def.name.name.clone(), def.inner.clone());
            }
        }
        // Enum NAMES before struct fields resolve, and enum PAYLOADS after: a payload
        // may name a struct and a struct field may name the enum, so neither table can
        // be complete before the other's names exist.
        for item in items {
            if let Item::Enum(def) = item {
                if def.generics.is_empty() {
                    self.enums.insert(def.name.name.clone(), Vec::new());
                } else {
                    self.generic_enums
                        .insert(def.name.name.clone(), Rc::new(def.clone()));
                }
            }
        }
        // Every struct name, and every generic template, before any field resolves, so a
        // field may name a struct declared after it.
        for item in items {
            if let Item::Struct(def) = item {
                if def.generics.is_empty() {
                    self.structs.insert(def.name.name.clone(), Vec::new());
                } else {
                    self.register_generic_struct(def);
                }
            }
        }
        for item in items {
            if let Item::Struct(def) = item
                && def.generics.is_empty()
            {
                self.register_struct(def)?;
            }
        }
        self.grad_takes_functions = crate::autodiff::grad_takes_functions(items);
        for item in items {
            if let Item::Enum(def) = item
                && def.generics.is_empty()
            {
                self.register_enum(def)?;
            }
        }
        // Traits before impls: an `impl Trait for T` and a `&dyn Trait` annotation both
        // resolve against the trait's declaration-ordered method list.
        for item in items {
            if let Item::Trait(def) = item {
                self.register_trait(def)?;
            }
        }
        for item in items {
            if let Item::Impl(def) = item {
                self.register_copy_impl(def);
                if def.generics.is_empty() && def.type_args.is_empty() {
                    self.register_impl(def)?;
                } else {
                    self.generic_impls
                        .entry(def.type_name.name.clone())
                        .or_default()
                        .push(Rc::new(def.clone()));
                }
            }
        }
        self.register_existing_instance_methods()?;
        for item in items {
            match item {
                Item::Function(func) => self.register_function(func)?,
                Item::Const(def) => self.register_const(def)?,
                _ => {}
            }
        }
        self.resolve_impl_returns(items)
    }

    pub(super) fn register_struct(&mut self, def: &StructDef) -> Result<(), LoweringError> {
        let mut fields = Vec::with_capacity(def.fields.len());
        let mut extents = Vec::new();
        for field in &def.fields {
            fields.push((field.name.name.clone(), self.resolve_type(&field.ty)?));
            for (axis, name) in crate::extents::tensor_names(&field.ty) {
                extents.push(crate::extents::FieldExtent {
                    field: field.name.name.clone(),
                    axis,
                    name,
                });
            }
        }
        if !extents.is_empty() {
            self.struct_extents.insert(def.name.name.clone(), extents);
        }
        self.structs.insert(def.name.name.clone(), fields);
        self.record_derives(def);
        Ok(())
    }

    /// Record the traits a struct (or a generic template, under its base name) derives.
    fn record_derives(&mut self, def: &StructDef) {
        let name = &def.name.name;
        let derived = def
            .attributes
            .iter()
            .filter(|attr| attr.name.name == DERIVE_ATTRIBUTE)
            .flat_map(|attr| &attr.args);
        for arg in derived {
            let set = match arg.name.as_str() {
                COPY_TRAIT => &mut self.copy_structs,
                CLONE_TRAIT => &mut self.clone_structs,
                PARTIAL_EQ_TRAIT => &mut self.partial_eq_structs,
                DEBUG_TRAIT => &mut self.debug_structs,
                HASHABLE_TRAIT => &mut self.hashable_structs,
                _ => continue,
            };
            set.insert(name.clone());
            // `Copy` implies `Clone`: a Copy type is trivially cloneable.
            if arg.name == COPY_TRAIT {
                self.clone_structs.insert(name.clone());
            }
        }
    }

    /// Register a generic struct template. Only the template is recorded; each
    /// distinct set of type arguments is monomorphized on demand. Clone/Copy intent is
    /// recorded under the base name so instances can inherit `.clone()` support.
    pub(super) fn register_generic_struct(&mut self, def: &StructDef) {
        self.record_derives(def);
        self.generic_structs
            .insert(def.name.name.clone(), Rc::new(def.clone()));
    }

    /// Resolve an enum's variants and payload types into the lowering table. Mirrors the
    /// checker's registration; payload validation (Copy, scalar) is the checker's job and
    /// is not repeated here.
    pub(super) fn register_enum(&mut self, def: &EnumDef) -> Result<(), LoweringError> {
        let variants = self.resolve_variants(def)?;
        self.enums.insert(def.name.name.clone(), variants);
        Ok(())
    }

    /// Resolve every variant's payload types under the active substitution, so a
    /// generic template resolves to concrete payloads inside an instantiation.
    pub(super) fn resolve_variants(
        &mut self,
        def: &EnumDef,
    ) -> Result<Vec<EnumVariantData>, LoweringError> {
        let mut variants = Vec::with_capacity(def.variants.len());
        for variant in &def.variants {
            let fields = match &variant.payload {
                VariantPayload::Unit => Vec::new(),
                VariantPayload::Tuple(tys) => {
                    let mut fields = Vec::with_capacity(tys.len());
                    for ty in tys {
                        fields.push((None, self.resolve_type(ty)?));
                    }
                    fields
                }
                VariantPayload::Struct(field_defs) => {
                    let mut fields = Vec::with_capacity(field_defs.len());
                    for field in field_defs {
                        fields.push((Some(field.name.name.clone()), self.resolve_type(&field.ty)?));
                    }
                    fields
                }
            };
            variants.push(EnumVariantData {
                name: variant.name.name.clone(),
                fields,
            });
        }
        Ok(variants)
    }

    /// Record a trait's methods in declaration order. That order is the vtable
    /// slot order every implementor shares, and the signatures let a call through a
    /// `&dyn Trait` receiver be typed without naming a concrete implementor.
    pub(super) fn register_trait(
        &mut self,
        def: &ast_types::TraitDef,
    ) -> Result<(), LoweringError> {
        let mut methods = Vec::with_capacity(def.methods.len());
        for method in &def.methods {
            // This list serves dynamic dispatch, which the checker refuses on a trait
            // declaring a generic method or one returning `impl Trait`, and such a
            // signature resolves only per instance or per impl.
            if !method.generics.is_empty()
                || matches!(method.return_type, Some(ast_types::Type::ImplTrait { .. }))
            {
                continue;
            }
            let mut params = Vec::with_capacity(method.params.len());
            for param in &method.params {
                params.push(self.resolve_trait_sig_type(&param.ty)?);
            }
            let ret = match &method.return_type {
                Some(t) => self.resolve_trait_sig_type(t)?,
                None => HirType::Void,
            };
            methods.push(crate::TraitMethodInfo {
                name: method.name.name.clone(),
                params,
                ret,
                decl: (
                    method.params.iter().map(|p| p.ty.clone()).collect(),
                    method.return_type.clone(),
                ),
            });
        }
        self.traits.insert(def.name.name.clone(), methods);
        self.supertraits.insert(
            def.name.name.clone(),
            def.supertraits
                .iter()
                .map(|bound| bound.trait_name.name.clone())
                .collect(),
        );
        Ok(())
    }

    /// `trait_name` and every trait it reaches through supertraits, nearest first.
    pub(crate) fn trait_closure(&self, trait_name: &str) -> Vec<String> {
        let mut closure = vec![trait_name.to_string()];
        let mut next = 0;
        while next < closure.len() {
            for sup in self.supertraits.get(&closure[next]).into_iter().flatten() {
                if !closure.contains(sup) {
                    closure.push(sup.clone());
                }
            }
            next += 1;
        }
        closure
    }

    /// A `dyn trait_name`'s vtable slots: its own methods, then each supertrait's. A
    /// `&dyn` holds one table, so the table must carry everything a call through it
    /// can reach. A name two traits declare takes one slot, since a type implementing
    /// both has one method of that name.
    pub(super) fn vtable_slots(&self, trait_name: &str) -> Vec<String> {
        let mut slots: Vec<String> = Vec::new();
        for name in self.trait_closure(trait_name) {
            for method in self.traits.get(&name).into_iter().flatten() {
                if !slots.contains(&method.name) {
                    slots.push(method.name.clone());
                }
            }
        }
        slots
    }

    /// Record a hand-written `impl Copy`, as the checker does: a plain struct is `Copy`,
    /// and a generic one records which of its parameters the impl bounds by `Copy`.
    fn register_copy_impl(&mut self, def: &ImplDef) {
        if def.trait_name.as_ref().is_none_or(|t| t.name != COPY_TRAIT) {
            return;
        }
        let name = def.type_name.name.clone();
        if def.type_args.is_empty() {
            self.copy_structs.insert(name);
            return;
        }
        let bounds = def
            .type_args
            .iter()
            .map(|arg| {
                let ast_types::Type::Named(id) = arg else {
                    return false;
                };
                def.generics
                    .iter()
                    .any(|g| g.name.name == id.name && !g.bounds.is_empty())
            })
            .collect();
        self.generic_copy_bounds.insert(name, bounds);
    }

    pub(super) fn register_impl(&mut self, def: &ImplDef) -> Result<(), LoweringError> {
        let struct_name = def.type_name.name.clone();
        if let Some(trait_name) = &def.trait_name {
            self.trait_impls
                .insert((trait_name.name.clone(), struct_name.clone()));
        }
        let saved_ty = self.enter_impl_assoc(def)?;
        self.record_trait_assoc(def, &struct_name);
        let outcome = self.register_impl_methods(def, &struct_name);
        self.type_subst = saved_ty;
        outcome
    }

    pub(super) fn register_impl_methods(
        &mut self,
        def: &ImplDef,
        struct_name: &str,
    ) -> Result<(), LoweringError> {
        for method in &def.methods {
            if method.self_param == Some(SelfParam::RefMut) {
                self.mut_self_method_names.insert(method.name.name.clone());
            }
            // An owned `self` on a `Copy` receiver is valid for operator-trait methods. The
            // checker already rejected it on any non-`Copy` type, so every owned-`self`
            // method reaching lowering is sound and is registered normally.
            let mangled = format!("{}__{}", struct_name, method.name.name);
            let self_ty = self.impl_target_type(struct_name)?;
            // A template has no signature until a call fixes its own parameters.
            if !method.generics.is_empty() {
                let template = crate::GenericMethod {
                    type_name: struct_name.to_string(),
                    self_type: self_ty,
                    def: method.clone(),
                    grad_result: self
                        .written_grad_results
                        .method(def, &method.name.name)
                        .cloned(),
                    subst: self.type_subst.clone(),
                    const_subst: self.const_subst.clone(),
                    const_types: self.const_types.clone(),
                };
                self.generic_methods.insert(mangled, Rc::new(template));
                continue;
            }
            // Its body decides an `impl Trait` return, once every signature is known.
            if super::impl_returns::method_returns_impl_trait(def, method) {
                continue;
            }
            let (params, ret) = self.method_signature(&self_ty, method)?;
            self.functions.insert(mangled.clone(), (params, ret));
            if let Some(sig) =
                crate::extents::ExtentSignature::of(&method.params, method.return_type.as_ref())
            {
                self.extent_sigs.insert(mangled.clone(), sig);
            }
            let result = self.written_grad_results.method(def, &method.name.name);
            self.register_grad_method(&mangled, method, result.cloned().as_ref())?;
            self.impl_methods
                .entry(struct_name.to_string())
                .or_default()
                .insert(method.name.name.clone(), mangled);
        }
        self.register_operator_impl(def, struct_name)?;
        Ok(())
    }

    /// Record what the derivative of the `@grad` method `method`, lowered as `key`, takes and
    /// returns; `result` is what `grad` of a call to it is written to return, resolved under
    /// the substitution in force. `None` for any other method.
    pub(super) fn register_grad_method(
        &mut self,
        key: &str,
        method: &MethodDef,
        result: Option<&ast_types::Type>,
    ) -> Result<(), LoweringError> {
        let Some(result) = result else {
            return Ok(());
        };
        let result = self.resolve_type(result)?;
        let grad = crate::autodiff::GradParams::of(&method.params, &method.attributes, result)?;
        self.grad_params.insert(key.to_string(), grad);
        Ok(())
    }

    /// Install an `impl` block's associated-type bindings, returning the substitution to
    /// restore afterwards.
    ///
    /// A binding is a name standing for a concrete type over one block, which is what
    /// the type-parameter substitution already is, so `Self::Item` joins it under its
    /// written spelling and every annotation resolves through the one path. The types a
    /// subtrait impl inherits from its supertraits' impls join it the same way.
    pub(super) fn enter_impl_assoc(
        &mut self,
        def: &ImplDef,
    ) -> Result<std::collections::HashMap<String, HirType>, LoweringError> {
        if def.assoc_types.is_empty() && def.inherited_assoc.is_empty() {
            return Ok(self.type_subst.clone());
        }
        let mut subst = self.type_subst.clone();
        for (name, ty) in def.assoc_types.iter().chain(&def.inherited_assoc) {
            let key = format!("Self::{}", name.name);
            if subst.contains_key(&key) {
                continue;
            }
            let resolved = self.resolve_type(ty)?;
            subst.insert(key, resolved);
        }
        Ok(std::mem::replace(&mut self.type_subst, subst))
    }

    /// Record what the trait impl `def` binds each associated type to on `type_name`, read
    /// from the `Self::` entries [`Self::enter_impl_assoc`] put in the substitution.
    pub(super) fn record_trait_assoc(&mut self, def: &ImplDef, type_name: &str) {
        let Some(trait_name) = &def.trait_name else {
            return;
        };
        let bound = def
            .assoc_types
            .iter()
            .chain(&def.inherited_assoc)
            .filter_map(|(name, _)| {
                let ty = self.type_subst.get(&format!("Self::{}", name.name))?;
                Some((name.name.clone(), ty.clone()))
            })
            .collect();
        self.trait_assoc
            .insert((trait_name.name.clone(), type_name.to_string()), bound);
    }

    /// Bind each type parameter a bound's `<Assoc = V>` names (`V` in `T: Src<Item = V>`) to
    /// what the bounded parameter's type argument binds `Assoc` to, until nothing more binds.
    pub(crate) fn infer_from_bounds(
        &self,
        generics: &[ast_types::GenericParam],
        subst: &mut std::collections::HashMap<String, HirType>,
        const_subst: &mut std::collections::HashMap<String, u64>,
    ) {
        let (gnames, cnames) = crate::items::generic_name_sets(generics);
        loop {
            let before = subst.len() + const_subst.len();
            for generic in generics {
                let name = match subst.get(&generic.name.name) {
                    Some(HirType::Struct(name) | HirType::Enum(name)) => name.clone(),
                    Some(HirType::Newtype { name, .. }) => name.clone(),
                    // A scalar's operator traits bind `Output` to the scalar itself.
                    Some(scalar) if crate::expressions::coercion::is_scalar(scalar) => {
                        let scalar = scalar.clone();
                        for bound in &generic.bounds {
                            let value_trait =
                                crate::operator_traits::operator_trait_spec(&bound.trait_name.name)
                                    .is_some_and(|spec| spec.form == OperatorForm::Value);
                            for (assoc, written) in &bound.assoc_bindings {
                                if value_trait && assoc.name == "Output" {
                                    self.unify_ast_hir(
                                        written,
                                        &scalar,
                                        &gnames,
                                        &cnames,
                                        subst,
                                        const_subst,
                                    );
                                }
                            }
                        }
                        continue;
                    }
                    _ => continue,
                };
                for bound in &generic.bounds {
                    let key = (bound.trait_name.name.clone(), name.clone());
                    let Some(bound_types) = self.trait_assoc.get(&key) else {
                        continue;
                    };
                    for (assoc, written) in &bound.assoc_bindings {
                        if let Some(found) = bound_types.get(&assoc.name) {
                            self.unify_ast_hir(
                                written,
                                found,
                                &gnames,
                                &cnames,
                                subst,
                                const_subst,
                            );
                        }
                    }
                }
            }
            if subst.len() + const_subst.len() == before {
                return;
            }
        }
    }

    /// Record the operator dispatch for an operator-trait impl, mirroring the
    /// checker so this slice resolves operators on user types independently.
    pub(super) fn register_operator_impl(
        &mut self,
        def: &ImplDef,
        struct_name: &str,
    ) -> Result<(), LoweringError> {
        let Some(trait_name) = def.trait_name.as_ref().map(|t| &t.name) else {
            return Ok(());
        };
        let Some(spec) = crate::operator_traits::operator_trait_spec(trait_name) else {
            return Ok(());
        };
        for method in &def.methods {
            let base = crate::operator_traits::operator_method_base(&method.name.name);
            let ret = match &method.return_type {
                Some(t) => self.resolve_type(t)?,
                None => HirType::Void,
            };
            let result = match spec.form {
                OperatorForm::Value => ret,
                OperatorForm::Compare => HirType::Bool,
                OperatorForm::InPlace => HirType::Void,
            };
            if let Some((_, op)) = spec.binary.iter().find(|(m, _)| *m == base) {
                let rhs_param = match method.params.first() {
                    Some(p) => self.resolve_type(&p.ty)?,
                    None => HirType::Void,
                };
                let table = match spec.form {
                    OperatorForm::InPlace => &mut self.operator_assign_impls,
                    OperatorForm::Value | OperatorForm::Compare => &mut self.operator_binary_impls,
                };
                let entries = table.entry((struct_name.to_string(), *op)).or_default();
                if !entries.iter().any(|d| d.method == method.name.name) {
                    entries.push(crate::OpDispatch {
                        method: method.name.name.clone(),
                        rhs_param,
                        result,
                    });
                }
            } else if let Some((_, op)) = spec.unary.iter().find(|(m, _)| *m == base) {
                self.operator_unary_impls.insert(
                    (struct_name.to_string(), *op),
                    (method.name.name.clone(), result),
                );
            }
        }
        Ok(())
    }

    /// The full signature of a method: the implicit `self` (the impl's target type)
    /// leads the parameter list for an instance method, then the declared parameters.
    pub(super) fn method_signature(
        &mut self,
        self_ty: &HirType,
        method: &MethodDef,
    ) -> Result<(Vec<HirType>, HirType), LoweringError> {
        let mut params = Vec::new();
        if let Some(mode) = &method.self_param {
            params.push(receiver_param(mode, self_ty));
        }
        for param in &method.params {
            params.push(self.resolve_type(&param.ty)?);
        }
        let receiver = usize::from(method.self_param.is_some());
        let ret = self.method_result_type("", self_ty, method, &params[receiver..])?;
        Ok((params, ret))
    }

    pub(super) fn register_function(&mut self, func: &FunctionDef) -> Result<(), LoweringError> {
        // A generic function is a template, not a callable signature: record it
        // for monomorphization and skip the concrete-signature registration below.
        if !func.generics.is_empty() {
            self.generic_templates
                .insert(func.name.name.clone(), Rc::new(func.clone()));
            return Ok(());
        }

        // Its body decides an `impl Trait` return, once every signature is known.
        if super::impl_returns::returns_impl_trait(func) {
            return Ok(());
        }
        let mut params = Vec::with_capacity(func.params.len());
        for param in &func.params {
            params.push(self.resolve_type(&param.ty)?);
        }
        let ret = self.declared_return_type(func)?;
        self.functions.insert(func.name.name.clone(), (params, ret));
        if let Some(sig) =
            crate::extents::ExtentSignature::of(&func.params, func.return_type.as_ref())
        {
            self.extent_sigs.insert(func.name.name.clone(), sig);
        }
        if let Some(result) = self.written_grad_results.function(&func.name.name).cloned() {
            let result = self.resolve_type(&result)?;
            let grad = crate::autodiff::GradParams::of(&func.params, &func.attributes, result)?;
            self.grad_params.insert(func.name.name.clone(), grad);
        }
        Ok(())
    }

    /// The resolved return type of a non-generic function. A return-position
    /// `impl Trait` reads the type `resolve_impl_returns` found for its body.
    pub(crate) fn declared_return_type(
        &mut self,
        func: &FunctionDef,
    ) -> Result<HirType, LoweringError> {
        match &func.return_type {
            Some(ast_types::Type::ImplTrait { trait_name, .. }) => self
                .functions
                .get(&func.name.name)
                .map(|(_, ret)| ret.clone())
                .ok_or_else(|| LoweringError::UnresolvedType {
                    name: format!("impl {}", trait_name.name),
                }),
            Some(t) => self.resolve_type(t),
            None => Ok(HirType::Void),
        }
    }

    pub(super) fn register_const(&mut self, def: &ConstDef) -> Result<(), LoweringError> {
        let ty = self.resolve_type(&def.ty)?;
        self.constants.insert(def.name.name.clone(), ty);
        self.constant_values
            .insert(def.name.name.clone(), def.value.clone());
        Ok(())
    }

    /// The receiver type of an `impl` on `name`: an enum when the name is a declared
    /// enum, a generic enum template or an instance of one, a struct otherwise.
    pub(crate) fn impl_target_type(&mut self, name: &str) -> Result<HirType, LoweringError> {
        if self.enums.contains_key(name) || self.generic_enums.contains_key(name) {
            return Ok(HirType::Enum(name.to_string()));
        }
        if let Some(inner) = self.newtypes.get(name).cloned() {
            return Ok(HirType::Newtype {
                name: name.to_string(),
                inner: Box::new(self.resolve_type(&inner)?),
            });
        }
        Ok(HirType::Struct(name.to_string()))
    }

    /// The generic parameters of the struct or enum template named `base`.
    pub(crate) fn template_generics(&self, base: &str) -> Vec<ast_types::GenericParam> {
        if let Some(s) = self.generic_structs.get(base) {
            return s.generics.clone();
        }
        self.generic_enums
            .get(base)
            .map(|e| e.generics.clone())
            .unwrap_or_default()
    }

    /// Resolve each value parameter's integer type (an extent's is `u64`), so a value
    /// reference to one in a monomorphized body lowers to a correctly-typed literal.
    pub(super) fn const_param_types(
        &mut self,
        generics: &[ast_types::GenericParam],
    ) -> Result<std::collections::HashMap<String, HirType>, LoweringError> {
        let mut out = std::collections::HashMap::new();
        for gp in generics {
            match &gp.kind {
                ast_types::GenericParamKind::Const(ty) => {
                    out.insert(gp.name.name.clone(), self.resolve_type(ty)?);
                }
                ast_types::GenericParamKind::Extent => {
                    out.insert(gp.name.name.clone(), HirType::U64);
                }
                ast_types::GenericParamKind::Type | ast_types::GenericParamKind::Shape => {}
            }
        }
        Ok(out)
    }
}

/// The type of a receiver parameter, mirroring the checker: `&self` is `self: &Self` and
/// `&mut self` is `self: &mut Self`. A method call skips this parameter; a call by path
/// passes it.
pub(super) fn receiver_param(mode: &SelfParam, self_ty: &HirType) -> HirType {
    match mode {
        SelfParam::Owned => self_ty.clone(),
        SelfParam::Ref | SelfParam::RefMut => HirType::Reference {
            inner: Box::new(self_ty.clone()),
            mutable: matches!(mode, SelfParam::RefMut),
        },
    }
}
