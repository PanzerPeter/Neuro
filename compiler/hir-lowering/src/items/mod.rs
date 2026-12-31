//! Top-level item lowering: each item's HIR, with registration in [`register`] and
//! generic instances in [`mono`].

use std::borrow::Cow;

use ast_types::{
    Attribute, ConstDef, EnumDef, Expr, FunctionDef, GenericArg, ImplDef, Item, MethodDef,
    SelfParam, StructDef, VariantPayload,
};
use neuro_hir::{
    HirConst, HirEnum, HirEnumField, HirEnumVariant, HirExprKind, HirExtent, HirField, HirFunction,
    HirImpl, HirItem, HirMethod, HirParam, HirProgram, HirSelfParam, HirStmt, HirStruct, HirTarget,
    HirType,
};
use shared_types::Literal;

use crate::{Lowerer, LoweringError};

mod declared_receivers;
mod impl_returns;
mod mono;
pub(crate) use impl_returns::HeldReturn;
pub(crate) use mono::{generic_name_sets, mentions_any};
mod register;

/// The attribute pinning a function's body to a GPU. Its form (on a free function, at
/// most a literal `fallback:`) is the checker's rule; here it only has to be recognised.
const GPU_ATTRIBUTE: &str = "gpu";

const FALLBACK_LABEL: &str = "fallback";

/// The attribute making a function a hand-written kernel. Its form (a `threads:` array of
/// one to three positive integer literals) is the checker's rule.
const KERNEL_ATTRIBUTE: &str = "kernel";

const THREADS_LABEL: &str = "threads";

/// The handle a kernel writes a tensor through: a `&mut` tensor the call lends it.
const KERNEL_OUT_TYPE: &str = "KernelOut";

fn is_kernel(func: &FunctionDef) -> bool {
    func.attributes
        .iter()
        .any(|attr| attr.name.name == KERNEL_ATTRIBUTE)
}

/// A kernel parameter as the reference a launch passes: a bare `Tensor` input is `&Tensor`
/// and `KernelOut<Tensor>` is `&mut Tensor`. `None` for a scalar, passed as written.
fn kernel_param_reference(ty: &ast_types::Type) -> Option<ast_types::Type> {
    let (inner, mutable, span) = match ty {
        ast_types::Type::Tensor { span, .. } => (ty, false, *span),
        ast_types::Type::Generic {
            name, args, span, ..
        } if name.name == KERNEL_OUT_TYPE => {
            let [GenericArg::Type(inner)] = args.as_slice() else {
                return None;
            };
            (inner, true, *span)
        }
        _ => return None,
    };
    Some(ast_types::Type::Reference {
        inner: Box::new(inner.clone()),
        mutable,
        lifetime: None,
        span,
    })
}

/// The attribute that makes a function's panics report its caller's location.
const TRACK_CALLER_ATTRIBUTE: &str = "track_caller";

/// The hidden parameter a `@track_caller` function takes its caller's location in.
pub(crate) fn caller_location_param(
    attributes: &[Attribute],
    span: shared_types::Span,
) -> Option<HirParam> {
    attributes
        .iter()
        .any(|attr| attr.name.name == TRACK_CALLER_ATTRIBUTE)
        .then(|| HirParam {
            name: neuro_hir::CALLER_LOCATION_PARAM.to_string(),
            ty: HirType::String,
            span,
        })
}

/// The run-time extents a `@gpu` function's dynamic result is sized from, read off its tail
/// expression over its parameters as an outlined operation's are over its operands. A host
/// function sizes its result where it builds it, and a `@kernel` returns nothing, so only a
/// `@gpu` body with a dynamic result needs them. One whose tail does not show where an axis
/// comes from is refused here, at the function, rather than left for the backend.
pub(crate) fn gpu_result_extents(
    target: HirTarget,
    params: &[HirParam],
    return_type: &HirType,
    body: &[HirStmt],
    name: &str,
    span: shared_types::Span,
) -> Result<Vec<HirExtent>, LoweringError> {
    if !matches!(target, HirTarget::Gpu | HirTarget::GpuOrHost) {
        return Ok(Vec::new());
    }
    let parts = match return_type {
        HirType::Tuple(parts) => parts.iter().collect(),
        other => vec![other],
    };
    let open = parts
        .iter()
        .filter_map(|part| match part.referent() {
            HirType::Tensor { shape, .. } => Some(shape.iter().filter(|e| e.is_none()).count()),
            _ => None,
        })
        .sum::<usize>();
    if open == 0 {
        return Ok(Vec::new());
    }
    let tail = match body.last() {
        Some(
            HirStmt::Expr(tail)
            | HirStmt::Return {
                value: Some(tail), ..
            },
        ) => Some(tail),
        _ => None,
    };
    // `val t = ...; t` sizes the result from what `t` was bound to.
    let tail = tail.map(|tail| match &tail.kind {
        HirExprKind::Variable(local) => body
            .iter()
            .rev()
            .find_map(|stmt| match stmt {
                HirStmt::VarDecl {
                    name,
                    init: Some(init),
                    ..
                } if name == local => Some(init),
                _ => None,
            })
            .unwrap_or(tail),
        _ => tail,
    });
    let position = |name: &str| params.iter().position(|param| param.name == name);
    let extents = tail.map_or_else(Vec::new, |tail| {
        crate::tensor_ops::result_extents(tail, &position)
    });
    if extents.len() != open {
        return Err(LoweringError::UnsizedGpuResult {
            function: name.to_string(),
            span,
        });
    }
    Ok(extents)
}

fn target_of(attributes: &[Attribute]) -> HirTarget {
    if let Some(kernel) = attributes
        .iter()
        .find(|attr| attr.name.name == KERNEL_ATTRIBUTE)
    {
        return HirTarget::Kernel {
            threads: block_shape(kernel),
        };
    }
    let Some(gpu) = attributes
        .iter()
        .find(|attr| attr.name.name == GPU_ATTRIBUTE)
    else {
        return HirTarget::Host;
    };
    let falls_back = gpu.named.iter().any(|arg| {
        arg.label.name == FALLBACK_LABEL
            && matches!(arg.value, Expr::Literal(Literal::Boolean(true), _))
    });
    match falls_back {
        true => HirTarget::GpuOrHost,
        false => HirTarget::Gpu,
    }
}

/// `threads:` as a block shape, 1 along every axis it does not name.
fn block_shape(kernel: &Attribute) -> [u32; 3] {
    let mut threads = [1; 3];
    let elements = kernel
        .named
        .iter()
        .filter(|arg| arg.label.name == THREADS_LABEL)
        .find_map(|arg| match &arg.value {
            Expr::ArrayLiteral { elements, .. } => Some(elements),
            _ => None,
        });
    for (slot, element) in threads.iter_mut().zip(elements.into_iter().flatten()) {
        if let Expr::Literal(Literal::Integer(n, _), _) = element {
            *slot = u32::try_from(*n).unwrap_or(1);
        }
    }
    threads
}

impl Lowerer {
    /// `items` with each `@kernel` function's tensor parameters written as the references
    /// its callers lend, so a kernel lowers like any function taking `&` and `&mut`
    /// tensors. Records which parameters are bare inputs, the ones a call borrows.
    pub(crate) fn kernel_signatures<'a>(&mut self, items: &'a [Item]) -> Cow<'a, [Item]> {
        if !items
            .iter()
            .any(|item| matches!(item, Item::Function(func) if is_kernel(func)))
        {
            return Cow::Borrowed(items);
        }
        let mut items = items.to_vec();
        for item in &mut items {
            let Item::Function(func) = item else {
                continue;
            };
            if !is_kernel(func) {
                continue;
            }
            let params = func.params.iter().map(|param| param.ty.clone()).collect();
            for param in &mut func.params {
                if let Some(reference) = kernel_param_reference(&param.ty) {
                    param.ty = reference;
                }
            }
            self.kernel_params.insert(func.name.name.clone(), params);
        }
        Cow::Owned(items)
    }

    /// The arguments of a call to `callee`, each tensor a kernel borrows written as the
    /// borrow it is; unchanged when `callee` is not a kernel.
    pub(crate) fn borrow_kernel_inputs<'a>(
        &self,
        callee: &str,
        args: &'a [Expr],
    ) -> Cow<'a, [Expr]> {
        let Some(params) = self.kernel_params.get(callee) else {
            return Cow::Borrowed(args);
        };
        let mut borrowed = args.to_vec();
        for (arg, _) in borrowed
            .iter_mut()
            .zip(params)
            .filter(|(_, param)| is_kernel_input(param))
        {
            let span = arg.span();
            *arg = Expr::Reference {
                operand: Box::new(arg.clone()),
                mutable: false,
                span,
            };
        }
        Cow::Owned(borrowed)
    }

    /// `k(a + b, &mut r)` as the block that binds `a + b` first, exactly as the checker
    /// rewrites it (`kernel_call_binding_temporaries` there): every argument that is not a
    /// place bound in order to a `$kernel_arg<i>` of its parameter's written type, then the
    /// call. `None` when no `Tensor` input is a temporary, or `func` is no kernel.
    pub(crate) fn kernel_call_binding_temporaries(
        &self,
        func: &ast_types::Expr,
        args: &[ast_types::Expr],
        span: shared_types::Span,
    ) -> Option<ast_types::Expr> {
        use ast_types::{Expr, Stmt};
        let Expr::Identifier(callee) = func else {
            return None;
        };
        let params = self.kernel_params.get(&callee.name)?;
        let temporary_input = args
            .iter()
            .zip(params)
            .any(|(arg, param)| is_kernel_input(param) && !is_kernel_place(arg));
        if !temporary_input {
            return None;
        }
        let mut stmts = Vec::new();
        let mut bound_args = Vec::with_capacity(args.len());
        for (index, (arg, param)) in args.iter().zip(params).enumerate() {
            if is_kernel_place(arg) {
                bound_args.push(arg.clone());
                continue;
            }
            let name = shared_types::Identifier {
                name: format!("{KERNEL_ARG_PREFIX}{index}"),
                span: arg.span(),
            };
            stmts.push(Stmt::VarDecl {
                name: name.clone(),
                ty: Some(param.clone()),
                init: Some(arg.clone()),
                mutable: false,
                span: arg.span(),
            });
            bound_args.push(Expr::Identifier(name));
        }
        stmts.push(Stmt::Expr(Expr::Call {
            func: Box::new(func.clone()),
            type_args: Vec::new(),
            args: bound_args,
            arg_labels: Default::default(),
            span,
        }));
        Some(Expr::Block { stmts, span })
    }

    /// Lower a function body, marking it as a kernel's when `target` says so: only there
    /// do `thread_id` and `block_id` name the thread's grid position.
    fn lower_function_body(
        &mut self,
        body: &[ast_types::Stmt],
        return_type: &HirType,
        written: Option<&ast_types::Type>,
        target: HirTarget,
    ) -> Result<Vec<HirStmt>, LoweringError> {
        self.in_kernel = matches!(target, HirTarget::Kernel { .. });
        let saved = std::mem::replace(&mut self.written_return, written.cloned());
        let lowered = self.lower_body(body, return_type);
        self.written_return = saved;
        self.in_kernel = false;
        lowered
    }

    /// Lower every top-level item to its HIR form.
    pub(crate) fn lower_program(&mut self, items: &[Item]) -> Result<HirProgram, LoweringError> {
        let mut hir_items = Vec::with_capacity(items.len());
        // The `@grad` functions, concrete and instantiated, whose derivatives are derived
        // once everything they might call has been lowered.
        let mut grads = Vec::new();
        // The `@grad` methods, as (type, method): each gains a derivative method of its own.
        let mut grad_methods = Vec::new();
        for item in items {
            match item {
                // A generic template is not lowered directly; only its concrete
                // instantiations, discovered at call sites, reach the HIR.
                Item::Function(func) if !func.generics.is_empty() => {}
                Item::Function(func) => {
                    let lowered = self.lower_function(func)?;
                    if crate::autodiff::is_grad(&func.attributes) {
                        grads.push(lowered.name.clone());
                    }
                    self.marks.add(&lowered.name, &func.attributes);
                    hir_items.push(HirItem::Function(lowered));
                }
                // Generic struct / impl templates are likewise never lowered directly;
                // each concrete instance is emitted from the monomorphization worklist.
                Item::Struct(def) if !def.generics.is_empty() => {}
                Item::Enum(def) if !def.generics.is_empty() => {}
                Item::Impl(def) if !def.generics.is_empty() || !def.type_args.is_empty() => {}
                Item::Struct(def) => hir_items.push(HirItem::Struct(self.lower_struct(def)?)),
                Item::Enum(def) => hir_items.push(HirItem::Enum(self.lower_enum(def)?)),
                Item::Impl(def) => {
                    let lowered = self.lower_impl(def)?;
                    for method in &def.methods {
                        if crate::autodiff::is_grad(&method.attributes) {
                            let owner = &lowered.type_name;
                            hir_items.extend(self.gradient_struct_item(owner, method));
                            grad_methods.push((owner.clone(), method.name.name.clone()));
                        }
                    }
                    hir_items.push(HirItem::Impl(lowered));
                }
                Item::Const(def) => hir_items.push(HirItem::Const(self.lower_const(def)?)),
                // A newtype is transparent at runtime and produces no HIR item; it
                // survives only as the `HirType::Newtype` its annotations resolve to.
                // An import, an inline `module` block, and the `@no_prelude` marker are
                // all consumed by module resolution well before lowering.
                Item::Newtype(_) | Item::Import(_) | Item::Module(_) | Item::NoPrelude(_) => {}
                // A trait emits no code of its own: each `impl Trait for Type`
                // lowers via the ordinary impl path above, with any omitted default
                // method already injected by the parser. The item carries only the
                // method list backends need to lay out vtables for dynamic dispatch.
                Item::Trait(def) => hir_items.push(HirItem::Trait(neuro_hir::HirTrait {
                    name: def.name.name.clone(),
                    methods: self.vtable_slots(&def.name.name),
                    supertraits: self.trait_closure(&def.name.name).split_off(1),
                    span: def.span,
                })),
            }
        }

        // Drain the monomorphization worklists: lowering the ordinary items above (and
        // each instance below) enqueues every generic function and struct instantiation
        // it references, so this runs until the transitive closure is emitted.
        // Struct instances are drained first because emitting their method bodies can in
        // turn enqueue generic-function instances. A shape check that fails at one instance
        // leaves that instance out and the drain goes on, so every failing instance is
        // reported in one run, as the checker reports every error it finds.
        let mut instance_errors = Vec::new();
        loop {
            if let Some(me) = self.mono_enum_pending.pop() {
                self.mono_chain = me.chain;
                self.emit_mono_enum(&me)?;
                continue;
            }
            if let Some(ms) = self.mono_struct_pending.pop() {
                self.mono_chain = ms.chain;
                let outcome = self.emit_mono_struct(&ms).map_err(|error| {
                    error.in_instance(ms.chain, || {
                        crate::describe_instance(&ms.base, &ms.const_subst)
                    })
                });
                defer_instance_error(outcome, &mut instance_errors)?;
                continue;
            }
            if let Some(ms) = self.mono_deferred_pending.pop() {
                self.mono_chain = ms.chain;
                let generics = self.template_generics(&ms.base);
                let outcome = self
                    .emit_instance_impls(
                        &ms.base,
                        &ms.mangled,
                        &generics,
                        &ms.subst,
                        &ms.const_subst,
                        &ms.impls,
                    )
                    .map_err(|error| {
                        error.in_instance(ms.chain, || {
                            crate::describe_instance(&ms.base, &ms.const_subst)
                        })
                    });
                defer_instance_error(outcome, &mut instance_errors)?;
                continue;
            }
            if let Some(mm) = self.mono_method_pending.pop() {
                self.mono_chain = mm.chain;
                let outcome = self.emit_mono_method(&mm).map_err(|error| {
                    error.in_instance(mm.chain, || {
                        crate::describe_instance(&mm.key.replace("__", "::"), &mm.const_subst)
                    })
                });
                defer_instance_error(outcome, &mut instance_errors)?;
                continue;
            }
            if let Some(instance) = self.mono_pending.pop() {
                self.mono_chain = instance.chain;
                let outcome = self.lower_mono_instance(&instance).map_err(|error| {
                    error.in_instance(instance.chain, || {
                        crate::describe_instance(&instance.fn_name, &instance.const_subst)
                    })
                });
                let Some(hir_fn) = defer_instance_error(outcome, &mut instance_errors)? else {
                    continue;
                };
                // A `@grad` template's derivative is derived per instance, where the
                // shapes the reverse pass builds its gradients from are concrete.
                let attributes = self
                    .generic_templates
                    .get(&instance.fn_name)
                    .map(|template| template.attributes.as_slice())
                    .unwrap_or_default();
                if crate::autodiff::is_grad(attributes) {
                    grads.push(hir_fn.name.clone());
                }
                self.marks.add(&hir_fn.name, attributes);
                self.mono_items.push(HirItem::Function(hir_fn));
                continue;
            }
            break;
        }
        if !instance_errors.is_empty() {
            return Err(LoweringError::from_instance_errors(instance_errors));
        }
        hir_items.append(&mut self.mono_items);
        // Lifted closures are appended last; their bodies are self-contained and the
        // backend pre-declares every function signature before emitting any body, so
        // position among the items does not matter.
        hir_items.append(&mut self.closure_items);
        // `@grad` lowers to the function plus its derivative `__f__rev`, derived from the
        // lowered bodies.
        let mut calls = crate::autodiff::Calls::default();
        let derived = crate::autodiff::derive_reverses(
            &hir_items,
            &grads,
            &self.grad_specializations,
            &self.grad_params,
            &self.marks,
            &mut calls,
        )?;
        hir_items.extend(derived);
        crate::autodiff::derive_method_reverses(
            &mut hir_items,
            &grad_methods,
            &self.grad_specializations,
            &self.grad_params,
            &self.structs,
            &self.marks,
            &mut calls,
        )?;
        // After the derivatives, which are host code of their own and read the operations
        // as written.
        let target = match self.transfers {
            true => HirTarget::FollowsOperands,
            false => HirTarget::HostOperation,
        };
        crate::tensor_ops::outline(&mut hir_items, target);

        Ok(HirProgram { items: hir_items })
    }

    fn lower_struct(&mut self, def: &StructDef) -> Result<HirStruct, LoweringError> {
        let mut fields = Vec::with_capacity(def.fields.len());
        for field in &def.fields {
            fields.push(HirField {
                name: field.name.name.clone(),
                ty: self.resolve_type(&field.ty)?,
                span: field.span,
            });
        }
        Ok(HirStruct {
            name: def.name.name.clone(),
            written_name: written_name(&def.name.name),
            fields,
            span: def.span,
        })
    }

    fn lower_enum(&mut self, def: &EnumDef) -> Result<HirEnum, LoweringError> {
        let mut variants = Vec::with_capacity(def.variants.len());
        for variant in &def.variants {
            let fields = match &variant.payload {
                VariantPayload::Unit => Vec::new(),
                VariantPayload::Tuple(tys) => {
                    let mut fields = Vec::with_capacity(tys.len());
                    for ty in tys {
                        fields.push(HirEnumField {
                            name: None,
                            ty: self.resolve_type(ty)?,
                        });
                    }
                    fields
                }
                VariantPayload::Struct(field_defs) => {
                    let mut fields = Vec::with_capacity(field_defs.len());
                    for field in field_defs {
                        fields.push(HirEnumField {
                            name: Some(field.name.name.clone()),
                            ty: self.resolve_type(&field.ty)?,
                        });
                    }
                    fields
                }
            };
            variants.push(HirEnumVariant {
                name: variant.name.name.clone(),
                fields,
                span: variant.span,
            });
        }
        Ok(HirEnum {
            name: def.name.name.clone(),
            variants,
            span: def.span,
        })
    }

    fn lower_const(&mut self, def: &ConstDef) -> Result<HirConst, LoweringError> {
        let ty = self.resolve_type(&def.ty)?;
        let value = self.lower_expr(&def.value, Some(&ty))?;
        Ok(HirConst {
            name: def.name.name.clone(),
            ty,
            value,
            span: def.span,
        })
    }

    fn lower_function(&mut self, func: &FunctionDef) -> Result<HirFunction, LoweringError> {
        let mut params = Vec::with_capacity(func.params.len());
        for param in &func.params {
            params.push(HirParam {
                name: param.name.name.clone(),
                ty: self.resolve_type(&param.ty)?,
                span: param.span,
            });
        }
        let return_type = self.declared_return_type(func)?;

        let target = target_of(&func.attributes);
        self.push_scope();
        for param in &params {
            self.define(param.name.clone(), param.ty.clone());
        }
        let mut body = self.bind_parameter_extents(&func.params, func.span)?;
        body.extend(self.lower_function_body(
            &func.body,
            &return_type,
            func.return_type.as_ref(),
            target,
        )?);
        self.pop_scope();
        let result_extents = gpu_result_extents(
            target,
            &params,
            &return_type,
            &body,
            &func.name.name,
            func.span,
        )?;
        params.extend(caller_location_param(&func.attributes, func.span));

        Ok(HirFunction {
            result_extents,
            name: func.name.name.clone(),
            params,
            return_type,
            body,
            target,
            span: func.span,
        })
    }

    fn lower_impl(&mut self, def: &ImplDef) -> Result<HirImpl, LoweringError> {
        let struct_name = def.type_name.name.clone();
        let self_type = self.impl_target_type(&struct_name)?;
        let saved_ty = self.enter_impl_assoc(def)?;
        let mut methods = Vec::new();
        // A generic method's instances are emitted per call, from its own worklist.
        for method in def.methods.iter().filter(|m| m.generics.is_empty()) {
            // Owned `self` on a `Copy` receiver is a valid operator-trait method;
            // the checker rejected it on any non-`Copy` type, so it is lowered like any
            // other method (an owned `Copy` receiver is ABI-identical to `&self`).
            let lowered = self.lower_method(&self_type, method);
            match lowered {
                Ok(m) => methods.push(m),
                Err(e) => {
                    self.type_subst = saved_ty;
                    return Err(e);
                }
            }
        }
        self.type_subst = saved_ty;
        Ok(HirImpl {
            type_name: struct_name,
            self_type,
            trait_name: def.trait_name.as_ref().map(|t| t.name.clone()),
            methods,
            span: def.span,
        })
    }

    fn lower_method(
        &mut self,
        self_ty: &HirType,
        method: &MethodDef,
    ) -> Result<HirMethod, LoweringError> {
        let mut params = Vec::with_capacity(method.params.len());
        for param in &method.params {
            params.push(HirParam {
                name: param.name.name.clone(),
                ty: self.resolve_type(&param.ty)?,
                span: param.span,
            });
        }
        // `resolve_impl_returns` registered a non-generic method's `impl Trait` return; a
        // generic method's instance probes its body.
        let owner = match self_ty {
            HirType::Struct(owner)
            | HirType::Enum(owner)
            | HirType::Newtype { name: owner, .. } => owner.clone(),
            _ => String::new(),
        };
        let key = format!("{owner}__{}", method.name.name);
        self.marks.add(&key, &method.attributes);
        let param_types: Vec<HirType> = params.iter().map(|p| p.ty.clone()).collect();
        let return_type = self.method_result_type(&key, self_ty, method, &param_types)?;
        let self_param = method.self_param.as_ref().map(lower_self_param);

        self.push_scope();
        if self_param.is_some() {
            self.define("self".to_string(), self_ty.clone());
        }
        for param in &params {
            self.define(param.name.clone(), param.ty.clone());
        }
        let mut body = self.bind_parameter_extents(&method.params, method.span)?;
        let saved = std::mem::replace(&mut self.written_return, method.return_type.clone());
        let lowered = self.lower_body(&method.body, &return_type);
        self.written_return = saved;
        body.extend(lowered?);
        self.pop_scope();

        Ok(HirMethod {
            name: method.name.name.clone(),
            self_param,
            params,
            return_type,
            body,
            span: method.span,
        })
    }

    /// Lower a function/method body. The trailing expression of a non-`void` body is
    /// an implicit return, so it is typed against the declared return type, exactly
    /// the contextual hint the checker applies; every other statement lowers
    /// with no expected type.
    pub(crate) fn lower_body(
        &mut self,
        body: &[ast_types::Stmt],
        return_type: &HirType,
    ) -> Result<Vec<HirStmt>, LoweringError> {
        // The declared return type is the contextual type for `return` operands and the
        // fallback instance for a generic-enum construction in a position no expected
        // type reaches (a tail `if` branch), so it is tracked for the whole body.
        let saved_return = std::mem::replace(&mut self.current_return, return_type.clone());
        // A body calling `grad` is never differentiated itself, so the copies it makes of
        // closure captures are in no derivative's way.
        let copies = self.grad_takes_functions
            && crate::closures::reads_free(body, crate::autodiff::GRAD_BUILTIN);
        let saved_copies = std::mem::replace(&mut self.copies_captures, copies);
        let lowered = self.lower_body_stmts(body, return_type);
        self.copies_captures = saved_copies;
        self.current_return = saved_return;
        lowered
    }

    fn lower_body_stmts(
        &mut self,
        body: &[ast_types::Stmt],
        return_type: &HirType,
    ) -> Result<Vec<HirStmt>, LoweringError> {
        let mut out = Vec::with_capacity(body.len());
        let last = body.len().saturating_sub(1);
        for (i, stmt) in body.iter().enumerate() {
            let is_tail = i == last;
            if is_tail && !matches!(return_type, HirType::Void) {
                match stmt {
                    ast_types::Stmt::Expr(expr) => {
                        if let Some(written) = self.written_return.clone() {
                            self.written_types.insert(expr.span(), written);
                        }
                        self.in_extent_statement(&mut out, |lo, out| {
                            out.push(HirStmt::Expr(lo.lower_expr(expr, Some(return_type))?));
                            Ok(())
                        })?;
                        continue;
                    }
                    // A statement-position `if` parses to `Stmt::If`, so a trailing
                    // `if/else` acting as the implicit return must be lowered as an
                    // expression; otherwise its branches lower as statement blocks and
                    // whatever they evaluate to is discarded.
                    ast_types::Stmt::If {
                        condition,
                        then_block,
                        else_if_blocks,
                        else_block,
                        span,
                    } if else_block.is_some() => {
                        self.in_extent_statement(&mut out, |lo, out| {
                            let tail = lo.lower_if_expr(
                                condition,
                                then_block,
                                else_if_blocks,
                                else_block,
                                Some(return_type),
                                *span,
                            )?;
                            out.push(HirStmt::Expr(tail));
                            Ok(())
                        })?;
                        continue;
                    }
                    _ => {}
                }
            }
            self.lower_stmt_into(stmt, &mut out)?;
        }
        Ok(out)
    }
}

/// The name a struct was declared with: its canonical name less the module path
/// resolution put in front of it, so `{p:?}` reads `Point` wherever `Point` is declared.
pub(crate) fn written_name(canonical: &str) -> String {
    canonical
        .rsplit("::")
        .next()
        .unwrap_or(canonical)
        .to_string()
}

/// Lower the surface `self` receiver kind to its HIR counterpart.
fn lower_self_param(sp: &SelfParam) -> HirSelfParam {
    match sp {
        SelfParam::Ref => HirSelfParam::Ref,
        SelfParam::RefMut => HirSelfParam::RefMut,
        SelfParam::Owned => HirSelfParam::Owned,
    }
}

/// The names a kernel call's temporary arguments are bound to; `$` keeps them apart from
/// every name a program can write.
const KERNEL_ARG_PREFIX: &str = "$kernel_arg";

/// Whether a kernel parameter written as `ty` is a `Tensor` input, which a call borrows.
fn is_kernel_input(ty: &ast_types::Type) -> bool {
    matches!(ty, ast_types::Type::Tensor { .. })
}

/// Whether a kernel argument stays in place rather than being bound first, by the
/// checker's rule: a name, a field or element of one, or a borrow.
fn is_kernel_place(arg: &ast_types::Expr) -> bool {
    use ast_types::Expr;
    match arg {
        Expr::Identifier(_) | Expr::Reference { .. } | Expr::Index { .. } => true,
        Expr::FieldAccess { object, .. } | Expr::TupleIndex { object, .. } => {
            is_kernel_place(object)
        }
        Expr::Paren(inner, _) => is_kernel_place(inner),
        _ => false,
    }
}

/// Hold back a shape check that failed at one instance, so the drain can go on to the
/// rest. Any other error ends lowering; one that follows a held shape error is likely its
/// consequence (the instance it left out), so the held ones are what is reported.
fn defer_instance_error<T>(
    outcome: Result<T, LoweringError>,
    deferred: &mut Vec<LoweringError>,
) -> Result<Option<T>, LoweringError> {
    match outcome {
        Ok(value) => Ok(Some(value)),
        Err(error @ LoweringError::InstanceCheck { .. }) => {
            deferred.push(error);
            Ok(None)
        }
        Err(_) if !deferred.is_empty() => Err(LoweringError::from_instance_errors(std::mem::take(
            deferred,
        ))),
        Err(error) => Err(error),
    }
}
