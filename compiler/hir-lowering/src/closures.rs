//! Closure lowering: lift each closure literal to a top-level
//! [`HirItem::Closure`] and produce a [`HirExprKind::Closure`] value that names it.
//!
//! Captures are the free variables of the body that resolve to an enclosing *local*
//! binding (module constants and functions are referenced directly, so they are not
//! captured). Each is settled the way the checker settles it: a `Copy` value
//! the body only reads is copied, a `move` closure copies or moves every capture, a
//! capture the checker recorded by value is moved in, and any other capture is
//! borrowed. A borrowed capture's environment field holds
//! `&mut name`, and every use of `name` in the body reads or writes through it, so the
//! backend sees a closure over a reference and nothing new.
use std::collections::HashSet;

use ast_types::{
    COMPOSE_PARAM, ClosureCapture, ClosureParam, Expr, GenericArg, InterpPart, Place, Stmt,
    TensorExtent, TensorIndexArg, Type,
};
use neuro_hir::{
    HirCapture, HirClosure, HirExpr, HirExprKind, HirItem, HirParam, HirStmt, HirType,
};
use shared_types::{Identifier, Span};

use crate::{Lowerer, LoweringError};

/// Prefix of the parameters of the closure a function named as a value lowers to; the
/// `__` keeps them apart from every name a program can declare.
const FUNCTION_VALUE_PARAM: &str = "__fn_value_arg";

impl Lowerer {
    /// Lower a closure literal to its fat-pointer value, lifting the body to a
    /// top-level closure item collected in [`Lowerer::closure_items`].
    ///
    /// `hint` is what the literal's context fixes of its type, read the way the checker
    /// reads it: an annotation wins, a parameter without one takes the context's type,
    /// and a missing return type is the context's or else the body's.
    pub(crate) fn lower_closure(
        &mut self,
        params: &[ClosureParam],
        ret: Option<&ast_types::Type>,
        body: &Expr,
        capture: &ClosureCapture,
        hint: &ClosureHint,
        span: Span,
    ) -> Result<HirExpr, LoweringError> {
        let mut hir_params = Vec::with_capacity(params.len());
        for (index, p) in params.iter().enumerate() {
            let ty = match (&p.ty, hint.params.get(index).cloned().flatten()) {
                (Some(t), _) => self.resolve_type(t)?,
                (None, Some(fixed)) => fixed,
                (None, None) if p.name.name == COMPOSE_PARAM => self.compose_param(body)?,
                // The checker refuses a parameter nothing types, so a missing one here is
                // a frontend inconsistency rather than a user error.
                (None, None) => {
                    return Err(LoweringError::UnresolvedType {
                        name: format!("closure parameter '{}'", p.name.name),
                    });
                }
            };
            hir_params.push(HirParam {
                name: p.name.name.clone(),
                ty,
                span: p.span,
            });
        }

        let settled = self.collect_captures(params, body, capture);
        let ret_hint = match ret {
            Some(t) => Some(self.resolve_type(t)?),
            None => hint.ret.clone(),
        };

        // Lower the body with the captures in a scope of their own and the parameters in
        // one inside it, where the body's top-level bindings land too: a body binding
        // that shadows a capture then hides it rather than overwriting it. A block body
        // with a return type is lowered like a function body; without one, and for a
        // single expression, the body's own type is the return type.
        self.push_scope();
        let capture_scope = self.scopes.len() - 1;
        for (capture, visible) in &settled {
            self.define(capture.name.clone(), visible.clone());
            if visible != &capture.ty {
                self.borrowed_captures
                    .insert((capture_scope, capture.name.clone()));
            }
        }
        self.push_scope();
        for p in &hir_params {
            self.define(p.name.clone(), p.ty.clone());
        }
        let lowered = self.lower_closure_body(body, ret_hint);
        self.pop_scope();
        self.pop_scope();
        self.borrowed_captures
            .retain(|(scope, _)| *scope != capture_scope);
        let (body_stmts, return_type) = lowered?;
        let captures: Vec<HirCapture> = settled.into_iter().map(|(capture, _)| capture).collect();

        let name = format!("__closure_{}", self.closure_counter);
        self.closure_counter += 1;

        self.closure_items.push(HirItem::Closure(HirClosure {
            name: name.clone(),
            captures: captures.clone(),
            params: hir_params.clone(),
            return_type: return_type.clone(),
            body: body_stmts,
            span,
        }));

        let fn_ty = HirType::Function {
            params: hir_params.iter().map(|p| p.ty.clone()).collect(),
            ret: Box::new(return_type),
        };
        Ok(HirExpr::new(
            HirExprKind::Closure { name, captures },
            fn_ty,
            span,
        ))
    }

    /// Lower a closure body whose captures and parameters are already bound, handing back
    /// its statements and return type.
    fn lower_closure_body(
        &mut self,
        body: &Expr,
        ret_hint: Option<HirType>,
    ) -> Result<(Vec<HirStmt>, HirType), LoweringError> {
        // The enclosing function's written return type does not govern a closure body.
        let saved = self.written_return.take();
        let lowered = self.lower_closure_stmts(body, ret_hint);
        self.written_return = saved;
        lowered
    }

    fn lower_closure_stmts(
        &mut self,
        body: &Expr,
        ret_hint: Option<HirType>,
    ) -> Result<(Vec<HirStmt>, HirType), LoweringError> {
        Ok(match body {
            Expr::Block { stmts, .. } => match ret_hint {
                Some(return_type) => {
                    let lowered = self.lower_body(stmts, &return_type)?;
                    (lowered, return_type)
                }
                None => self.lower_inferred_body(stmts)?,
            },
            single => {
                let body_hir = self.lower_expr(single, ret_hint.as_ref())?;
                let return_type = ret_hint.unwrap_or_else(|| body_hir.ty.clone());
                (vec![HirStmt::Expr(body_hir)], return_type)
            }
        })
    }

    /// Lower a block body that nothing gives a return type, and hand back its statements
    /// with the type of what it ends with: its last expression, or a trailing `if` with an
    /// `else`. A body ending in any other statement returns nothing. The checker infers
    /// the same, and refuses a `return` in such a body.
    pub(crate) fn lower_inferred_body(
        &mut self,
        stmts: &[Stmt],
    ) -> Result<(Vec<HirStmt>, HirType), LoweringError> {
        let saved_return = std::mem::replace(&mut self.current_return, HirType::Void);
        let lowered = self.lower_inferred_stmts(stmts);
        self.current_return = saved_return;
        lowered
    }

    fn lower_inferred_stmts(
        &mut self,
        stmts: &[Stmt],
    ) -> Result<(Vec<HirStmt>, HirType), LoweringError> {
        let mut out = Vec::with_capacity(stmts.len());
        let Some((last, init)) = stmts.split_last() else {
            return Ok((out, HirType::Void));
        };
        for stmt in init {
            self.lower_stmt_into(stmt, &mut out)?;
        }
        let tail = match last {
            Stmt::Expr(expr) => self.lower_expr(expr, None)?,
            Stmt::If {
                condition,
                then_block,
                else_if_blocks,
                else_block: else_block @ Some(_),
                span,
            } => self.lower_if_expr(
                condition,
                then_block,
                else_if_blocks,
                else_block,
                None,
                *span,
            )?,
            other => {
                self.lower_stmt_into(other, &mut out)?;
                return Ok((out, HirType::Void));
            }
        };
        let return_type = tail.ty.clone();
        out.push(HirStmt::Expr(tail));
        Ok((out, return_type))
    }

    /// Lower `arg`, which a function-typed position takes: a closure literal with what
    /// `hint` fixes of its type, anything else as it is.
    pub(crate) fn lower_function_arg(
        &mut self,
        arg: &Expr,
        hint: &ClosureHint,
    ) -> Result<HirExpr, LoweringError> {
        match peel_parens(arg) {
            Expr::Closure {
                params,
                ret,
                body,
                capture,
                span,
            } => self.lower_closure(params, ret.as_ref(), body, capture, hint, *span),
            // A generic enum's tuple variant takes the parameters the call has fixed.
            Expr::Path {
                type_name, member, ..
            } if self.is_generic_tuple_variant(&type_name.name, &member.name) => {
                let params = hint.params.iter().cloned().collect::<Option<Vec<_>>>();
                let params = params.ok_or_else(|| LoweringError::UnresolvedType {
                    name: format!("{}::{}", type_name.name, member.name),
                })?;
                self.lower_function_value(arg, &[], params)
            }
            _ => self.lower_expr(arg, None),
        }
    }

    /// The value of the binding `name` of type `ty`: the binding itself, or, for a
    /// closure body's borrowed capture, a read through the reference standing for it.
    pub(crate) fn binding_value(&self, name: &str, ty: HirType, span: Span) -> HirExpr {
        let variable = |ty| HirExpr::new(HirExprKind::Variable(name.to_string()), ty, span);
        match self.capture_reference(name) {
            Some(reference) => HirExpr::new(
                HirExprKind::Deref {
                    operand: Box::new(variable(reference)),
                },
                ty,
                span,
            ),
            None => variable(ty),
        }
    }

    /// `&name` / `&mut name` of a borrowed capture is the reference the environment
    /// already holds. `None` for anything else, which lowers as an ordinary borrow.
    ///
    /// The shared borrow of a `string` is the exception that still reads through it: its
    /// representation is the fat pointer by value, not the address the capture holds.
    pub(crate) fn borrow_of_capture(
        &self,
        operand: &Expr,
        mutable: bool,
        span: Span,
    ) -> Option<HirExpr> {
        let Expr::Identifier(ident) = peel_parens(operand) else {
            return None;
        };
        let HirType::Reference { inner, .. } = self.capture_reference(&ident.name)? else {
            return None;
        };
        let ty = HirType::Reference {
            inner: inner.clone(),
            mutable,
        };
        if !mutable && *inner == HirType::String {
            let read = self.binding_value(&ident.name, *inner, span);
            return Some(HirExpr::new(
                HirExprKind::Reference {
                    operand: Box::new(read),
                    mutable,
                },
                ty,
                span,
            ));
        }
        Some(HirExpr::new(
            HirExprKind::Variable(ident.name.clone()),
            ty,
            span,
        ))
    }

    /// The reference a closure body reads `name` through, when the binding `name`
    /// resolves to is one of the body's borrowed captures.
    fn capture_reference(&self, name: &str) -> Option<HirType> {
        let (scope, ty) = self
            .scopes
            .iter()
            .enumerate()
            .rev()
            .find_map(|(index, scope)| scope.get(name).map(|ty| (index, ty)))?;
        self.borrowed_captures
            .contains(&(scope, name.to_string()))
            .then(|| HirType::Reference {
                inner: Box::new(ty.clone()),
                mutable: true,
            })
    }

    /// Whether a value of `ty` is `Copy`, mirroring the checker: duplicated rather than
    /// moved, and so copied into a closure that only reads it.
    pub(crate) fn is_copy(&self, ty: &HirType) -> bool {
        match ty {
            HirType::String
            | HirType::Void
            | HirType::Function { .. }
            | HirType::Collection { .. }
            | HirType::Tensor { .. }
            | HirType::DynObject(..)
            | HirType::Slice(_) => false,
            HirType::Struct(name) => self.struct_is_copy(name),
            // A destructor runs once per value, so an enum with one moves.
            HirType::Enum(name)
                if self
                    .trait_impls
                    .contains(&("Drop".to_string(), name.clone())) =>
            {
                false
            }
            HirType::Enum(name) => self.enums.get(name).is_some_and(|variants| {
                variants
                    .iter()
                    .flat_map(|variant| &variant.fields)
                    .all(|(_, field)| self.is_copy(field))
            }),
            HirType::Newtype { inner, .. } => self.is_copy(inner),
            HirType::Array { element, .. } => self.is_copy(element),
            HirType::Tuple(elements) => elements.iter().all(|e| self.is_copy(e)),
            _ => true,
        }
    }

    /// Whether struct `name` is `Copy`. An instance of a generic struct is when its
    /// template's `Copy` impl, derived or written, has its bounds met and every field is
    /// `Copy`, the rule the checker applies.
    fn struct_is_copy(&self, name: &str) -> bool {
        let Some((base, args)) = self.struct_instances.get(name) else {
            return self.copy_structs.contains(name);
        };
        let bounds_met = self.copy_structs.contains(base)
            || self.generic_copy_bounds.get(base).is_some_and(|bounds| {
                bounds.iter().zip(args).all(|(bounded, arg)| match arg {
                    crate::MonoArg::Type(ty) => !bounded || self.is_copy(ty),
                    crate::MonoArg::Const(_) => true,
                })
            });
        bounds_met
            && self
                .structs
                .get(name)
                .is_some_and(|fields| fields.iter().all(|(_, ty)| self.is_copy(ty)))
    }

    /// Lower a function named as a value, `callee` with its turbofish `type_args`, to the
    /// capture-free closure that forwards its `params` to it: `val f = square`,
    /// `val s = Point::scale`, `val c = convert::<u8>`.
    pub(crate) fn lower_function_value(
        &mut self,
        callee: &Expr,
        type_args: &[GenericArg],
        param_types: Vec<HirType>,
    ) -> Result<HirExpr, LoweringError> {
        let span = callee.span();
        let params: Vec<(String, HirType)> = param_types
            .into_iter()
            .enumerate()
            .map(|(i, ty)| (format!("{FUNCTION_VALUE_PARAM}{i}"), ty))
            .collect();
        let body = Expr::Call {
            func: Box::new(callee.clone()),
            type_args: type_args.to_vec(),
            args: params
                .iter()
                .map(|(name, _)| {
                    Expr::Identifier(Identifier {
                        name: name.clone(),
                        span,
                    })
                })
                .collect(),
            arg_labels: Default::default(),
            span,
        };
        self.lift_capture_free(params, &body, span)
    }

    /// The parameter type of the composition whose body is `body`, read as the checker
    /// reads it: the first parameter of the stage the composition's argument goes to.
    fn compose_param(&mut self, body: &Expr) -> Result<HirType, LoweringError> {
        let unresolved = || LoweringError::UnresolvedType {
            name: "the parameter of a composition".to_string(),
        };
        let (stage, type_args) = first_stage(body).ok_or_else(unresolved)?;
        let params = match stage {
            Expr::Closure { params, .. } => {
                let written = params
                    .first()
                    .and_then(|p| p.ty.as_ref())
                    .ok_or_else(unresolved)?;
                return self.resolve_type(written);
            }
            Expr::Identifier(ident) if !type_args.is_empty() => {
                self.generic_instance_signature(&ident.name, type_args)?.0
            }
            Expr::Identifier(ident) => match self.lookup_local(&ident.name) {
                Some(HirType::Function { params, .. }) => params,
                Some(_) => return Err(unresolved()),
                None => {
                    let (params, _) = self.functions.get(&ident.name).ok_or_else(unresolved)?;
                    params.clone()
                }
            },
            Expr::Path {
                type_name,
                member,
                span,
            } if !type_args.is_empty() => {
                self.assoc_instance_params(&type_name.name, &member.name, type_args, *span)?
            }
            Expr::Path {
                type_name, member, ..
            } => self.assoc_signature(&type_name.name, &member.name)?.0,
            Expr::FieldAccess { object, field, .. } => {
                let receiver =
                    crate::expressions::coercion::auto_deref(self.lower_expr(object, None)?);
                self.ensure_deferred_method(&receiver.ty, &field.name)?;
                // An instantiated generic method's parameters leave `self` out already.
                if let Some(key) = self.generic_method_key(receiver.ty.referent(), &field.name) {
                    let params = self
                        .instantiate_generic_method(&key, type_args, &[], field.span)?
                        .1;
                    return params.into_iter().next().ok_or_else(unresolved);
                }
                if let Some(param) = self.builtin_method_param(&receiver.ty, &field.name)? {
                    return Ok(param);
                }
                let owner = match receiver.ty.referent() {
                    HirType::Struct(name) | HirType::Enum(name) | HirType::Newtype { name, .. } => {
                        name
                    }
                    HirType::DynObject(trait_name, assoc) => {
                        let (trait_name, assoc) = (trait_name.clone(), assoc.clone());
                        let (params, _) =
                            self.dyn_method_signature(&trait_name, &assoc, &field.name)?;
                        return params.into_iter().next().ok_or_else(unresolved);
                    }
                    _ => return Err(unresolved()),
                };
                let key = self
                    .impl_methods
                    .get(owner)
                    .and_then(|methods| methods.get(&field.name))
                    .ok_or_else(unresolved)?;
                let (params, _) = self.functions.get(key).ok_or_else(unresolved)?;
                params.iter().skip(1).cloned().collect()
            }
            _ => return Err(unresolved()),
        };
        params.into_iter().next().ok_or_else(unresolved)
    }

    /// The parameter of a method the compiler supplies rather than an `impl` declares, read
    /// as the checker reads it: a collection method, an integer's wrapping, saturating or
    /// checked arithmetic, a float's `.pow`, a comparison method and `fmt_debug`. `None`
    /// for any other method and for one the receiver's own `impl` declares.
    fn builtin_method_param(
        &mut self,
        receiver: &HirType,
        method: &str,
    ) -> Result<Option<HirType>, LoweringError> {
        let referent = receiver.referent();
        if self.declares_method(referent, method) {
            return Ok(None);
        }
        if matches!(referent, HirType::Collection { .. }) {
            let (params, _) = self.collection_method_signature(receiver, method)?;
            return Ok(<[HirType; 1]>::try_from(params).ok().map(|[param]| param));
        }
        let int_arithmetic = matches!(
            method,
            "wrapping_add"
                | "wrapping_sub"
                | "wrapping_mul"
                | "saturating_add"
                | "saturating_sub"
                | "saturating_mul"
                | "shr"
                | "checked_add"
                | "checked_sub"
                | "checked_mul"
        );
        let param = match (referent, method) {
            _ if int_arithmetic && crate::is_integer(receiver) => receiver.clone(),
            (_, "pow") if crate::is_float(receiver) => receiver.clone(),
            (HirType::Tensor { element, .. }, "pow") => (**element).clone(),
            (_, "fmt_debug") => HirType::Reference {
                inner: Box::new(HirType::Collection {
                    kind: neuro_hir::HirCollectionKind::StringBuilder,
                    args: Vec::new(),
                }),
                mutable: true,
            },
            _ if crate::operator_traits::comparison_op(method).is_some() => HirType::Reference {
                inner: Box::new(referent.clone()),
                mutable: false,
            },
            _ => return Ok(None),
        };
        Ok(Some(param))
    }

    /// Lift `body`, over `params`, into a closure item that captures nothing, and hand
    /// back the value referencing it.
    fn lift_capture_free(
        &mut self,
        params: Vec<(String, HirType)>,
        body: &Expr,
        span: Span,
    ) -> Result<HirExpr, LoweringError> {
        self.push_scope();
        for (name, ty) in &params {
            self.define(name.clone(), ty.clone());
        }
        let body = self.lower_expr(body, None);
        self.pop_scope();
        let body = body?;

        let return_type = body.ty.clone();
        let name = format!("__closure_{}", self.closure_counter);
        self.closure_counter += 1;
        let param_types: Vec<HirType> = params.iter().map(|(_, ty)| ty.clone()).collect();
        self.closure_items.push(HirItem::Closure(HirClosure {
            name: name.clone(),
            captures: Vec::new(),
            params: params
                .into_iter()
                .map(|(name, ty)| HirParam { name, ty, span })
                .collect(),
            return_type: return_type.clone(),
            body: vec![HirStmt::Expr(body)],
            span,
        }));

        Ok(HirExpr::new(
            HirExprKind::Closure {
                name,
                captures: Vec::new(),
            },
            HirType::Function {
                params: param_types,
                ret: Box::new(return_type),
            },
            span,
        ))
    }

    /// Compute the ordered, de-duplicated capture list: free variables of the body
    /// (names no scope of the closure binds at the point they are read) that resolve
    /// to an enclosing local binding. Each comes with the type the body sees it at,
    /// which differs from the capture's own exactly when the body reads it through a
    /// reference.
    ///
    /// A capture the enclosing closure itself borrowed is already a reference, so this
    /// closure copies that reference rather than borrowing it again.
    fn collect_captures(
        &self,
        params: &[ClosureParam],
        body: &Expr,
        by_value: &ClosureCapture,
    ) -> Vec<(HirCapture, HirType)> {
        let mut walk = FreeVars::default();
        walk.scoped(|fv| {
            for p in params {
                fv.bind(&p.name.name);
            }
            collect_expr(body, fv);
        });
        let mut captures = Vec::new();
        let mut seen = HashSet::new();
        for name in &walk.reads {
            if !seen.insert(name) {
                continue;
            }
            let Some(ty) = self.lookup_local(name) else {
                // A dynamic extent name the body reads is its hidden local, captured by copy
                // like any scalar the body does not write.
                if self.extent_in_scope(name) {
                    let local = crate::extents::local_name(name);
                    let capture = HirCapture {
                        name: local,
                        ty: HirType::U64,
                        borrowed: false,
                    };
                    captures.push((capture, HirType::U64));
                }
                continue;
            };
            let name = name.clone();
            if let Some(reference) = self.capture_reference(&name) {
                let capture = HirCapture {
                    name,
                    ty: reference,
                    borrowed: false,
                };
                captures.push((capture, ty));
                continue;
            }
            let writes = walk.writes(&name, &self.mut_self_method_names);
            if by_value.by_value(&name) || (self.is_copy(&ty) && !writes) {
                let capture = HirCapture {
                    name,
                    ty: ty.clone(),
                    borrowed: false,
                };
                captures.push((capture, ty));
                continue;
            }
            let capture = HirCapture {
                name,
                ty: HirType::Reference {
                    inner: Box::new(ty.clone()),
                    mutable: true,
                },
                borrowed: true,
            };
            captures.push((capture, ty));
        }
        captures
    }
}

/// What a closure literal's context fixes of its type, position by position: `None` for
/// a parameter or result the context leaves open.
#[derive(Clone, Default)]
pub(crate) struct ClosureHint {
    pub(crate) params: Vec<Option<HirType>>,
    pub(crate) ret: Option<HirType>,
}

impl ClosureHint {
    /// The hint a context's expected type gives: all of it, when it is a function type.
    pub(crate) fn of(expected: Option<&HirType>) -> Self {
        match expected {
            Some(HirType::Function { params, ret }) => Self {
                params: params.iter().cloned().map(Some).collect(),
                ret: Some((**ret).clone()),
            },
            _ => Self::default(),
        }
    }
}

/// Whether `callee` is a closure literal whose parameter `index` carries no annotation.
pub(crate) fn closure_param_unannotated(callee: &Expr, index: usize) -> bool {
    matches!(peel_parens(callee), Expr::Closure { params, .. }
        if params.get(index).is_some_and(|p| p.ty.is_none()))
}

/// The stage a composition's parameter is first passed to, with its turbofish: the
/// innermost call of the chain the parser built, the one whose argument is the parameter.
fn first_stage(body: &Expr) -> Option<(&Expr, &[GenericArg])> {
    let Expr::Call {
        func,
        type_args,
        args,
        ..
    } = body
    else {
        return None;
    };
    match args.as_slice() {
        [Expr::Identifier(param)] if param.name == COMPOSE_PARAM => Some((func, type_args)),
        [inner] => first_stage(inner),
        _ => None,
    }
}

pub(crate) fn peel_parens(expr: &Expr) -> &Expr {
    match expr {
        Expr::Paren(inner, _) => peel_parens(inner),
        other => other,
    }
}

/// A closure body's free-variable footprint: the identifiers it reads that no scope
/// of the body binds at the point of the read, in first-seen order. The scopes follow
/// the lowering's own, so a name the body binds hides an enclosing one only where the
/// lowered body would resolve it to the inner binding: a read before the binding, in
/// a sibling arm, or outside an inner closure binding it as a parameter is a capture.
#[derive(Default)]
struct FreeVars {
    /// Names bound inside the body, one set per open scope, innermost last.
    scopes: Vec<HashSet<String>>,
    reads: Vec<String>,
    /// Free names the body writes: an assignment's root, the operand of `&mut`.
    writes: Vec<String>,
    /// Free names a method is called on, with the method's name.
    receivers: Vec<(String, String)>,
}

impl FreeVars {
    fn is_free(&self, name: &str) -> bool {
        !self.scopes.iter().any(|scope| scope.contains(name))
    }

    fn read(&mut self, name: &str) {
        if self.is_free(name) {
            self.reads.push(name.to_string());
        }
    }

    fn write(&mut self, name: &str) {
        if self.is_free(name) {
            self.writes.push(name.to_string());
        }
    }

    fn receive(&mut self, name: &str, method: &str) {
        if self.is_free(name) {
            self.receivers.push((name.to_string(), method.to_string()));
        }
    }

    /// Whether the body writes the capture `name`, the checker's test: an assignment
    /// rooted at it, a `&mut` of it, or a call of a `&mut self` method on it. The method
    /// is matched by name alone, which can only borrow a capture the checker copies, never
    /// the reverse.
    fn writes(&self, name: &str, mut_self_methods: &HashSet<String>) -> bool {
        self.writes.iter().any(|written| written == name)
            || self
                .receivers
                .iter()
                .any(|(root, method)| root == name && mut_self_methods.contains(method))
    }

    fn bind(&mut self, name: &str) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name.to_string());
        }
    }

    /// Run `walk` inside a fresh scope, whose bindings end with it.
    fn scoped(&mut self, walk: impl FnOnce(&mut Self)) {
        self.scopes.push(HashSet::new());
        walk(self);
        self.scopes.pop();
    }
}

fn collect_stmt(stmt: &Stmt, fv: &mut FreeVars) {
    match stmt {
        Stmt::VarDecl { name, ty, init, .. } => {
            if let Some(ty) = ty {
                collect_type(ty, fv);
            }
            if let Some(init) = init {
                collect_expr(init, fv);
            }
            fv.bind(&name.name);
        }
        Stmt::Assign { place, value, .. } => {
            if let Some(root) = place.root() {
                fv.write(&root.name);
            }
            collect_place(place, fv);
            collect_expr(value, fv);
        }
        Stmt::Return { value, .. } => {
            if let Some(value) = value {
                collect_expr(value, fv);
            }
        }
        Stmt::If {
            condition,
            then_block,
            else_if_blocks,
            else_block,
            ..
        } => {
            collect_expr(condition, fv);
            collect_block(then_block, fv);
            for (cond, block) in else_if_blocks {
                collect_expr(cond, fv);
                collect_block(block, fv);
            }
            if let Some(block) = else_block {
                collect_block(block, fv);
            }
        }
        Stmt::While {
            condition, body, ..
        } => {
            collect_expr(condition, fv);
            collect_block(body, fv);
        }
        Stmt::ForRange {
            index,
            iterator,
            start,
            end,
            step,
            adapters,
            body,
            ..
        } => {
            collect_expr(start, fv);
            collect_expr(end, fv);
            if let Some(step) = step {
                collect_expr(step, fv);
            }
            for adapter in adapters {
                collect_expr(&adapter.callee, fv);
            }
            collect_loop_body(index.as_ref(), iterator, body, fv);
        }
        Stmt::ForEach {
            index,
            iterator,
            iterable,
            adapters,
            body,
            ..
        } => {
            collect_expr(iterable, fv);
            for adapter in adapters {
                collect_expr(&adapter.callee, fv);
            }
            collect_loop_body(index.as_ref(), iterator, body, fv);
        }
        Stmt::Break { value, .. } => {
            if let Some(value) = value {
                collect_expr(value, fv);
            }
        }
        Stmt::Continue { .. } => {}
        Stmt::ValElse {
            pattern,
            value,
            else_binding,
            else_block,
            ..
        } => {
            collect_expr(value, fv);
            fv.scoped(|fv| {
                if let Some(binding) = else_binding {
                    fv.bind(&binding.name);
                }
                collect_block(else_block, fv);
            });
            // The pattern's bindings belong to the enclosing scope, after the `else`.
            for name in pattern.binding_names() {
                fv.bind(&name);
            }
        }
        Stmt::Const { name, value, .. } => {
            collect_expr(value, fv);
            fv.bind(&name.name);
        }
        Stmt::Expr(expr) => collect_expr(expr, fv),
    }
}

/// A block's statements, in a scope of their own.
/// Whether `body` reads `name` where nothing in it binds that name.
pub(crate) fn reads_free(body: &[Stmt], name: &str) -> bool {
    let mut walk = FreeVars::default();
    collect_block(body, &mut walk);
    walk.reads.iter().any(|read| read == name)
}

fn collect_block(stmts: &[Stmt], fv: &mut FreeVars) {
    fv.scoped(|fv| {
        for stmt in stmts {
            collect_stmt(stmt, fv);
        }
    });
}

/// A `for` body, with the loop's position and element bindings in scope.
fn collect_loop_body(
    index: Option<&Identifier>,
    iterator: &Identifier,
    body: &[Stmt],
    fv: &mut FreeVars,
) {
    fv.scoped(|fv| {
        if let Some(index) = index {
            fv.bind(&index.name);
        }
        fv.bind(&iterator.name);
        collect_block(body, fv);
    });
}

/// The binding a method receiver is a place of, as the checker roots one: through
/// parentheses, fields, elements and dereferences.
fn place_root(expr: &Expr) -> Option<&Identifier> {
    match expr {
        Expr::Identifier(ident) => Some(ident),
        Expr::Paren(inner, _) => place_root(inner),
        Expr::FieldAccess { object, .. }
        | Expr::Index { object, .. }
        | Expr::TupleIndex { object, .. } => place_root(object),
        Expr::Deref { operand, .. } => place_root(operand),
        _ => None,
    }
}

/// Every name an assignment target reads: its root and any index on the way to it.
fn collect_place(place: &Place, fv: &mut FreeVars) {
    match place {
        Place::Var(ident) => fv.read(&ident.name),
        Place::Field { object, .. } | Place::TupleIndex { object, .. } => collect_expr(object, fv),
        Place::Index { object, index, .. } => {
            collect_expr(object, fv);
            collect_expr(index, fv);
        }
        Place::TensorIndex {
            object, indices, ..
        } => {
            collect_expr(object, fv);
            collect_tensor_indices(indices, fv);
        }
        Place::Deref { pointer, .. } => collect_expr(pointer, fv),
    }
}

fn collect_tensor_indices(indices: &[TensorIndexArg], fv: &mut FreeVars) {
    for index in indices {
        match index {
            TensorIndexArg::Position(expr) => collect_expr(expr, fv),
            TensorIndexArg::Range {
                start, end, step, ..
            } => {
                collect_expr(start, fv);
                collect_expr(end, fv);
                if let Some(step) = step {
                    collect_expr(step, fv);
                }
            }
            TensorIndexArg::FullAxis(_) => {}
        }
    }
}

/// A dynamic extent name a type spells (`Tensor::<f32, [?B]>::zeros()`) reads the name's
/// value as surely as `B` written in an expression does.
fn collect_type(ty: &Type, fv: &mut FreeVars) {
    match ty {
        Type::Tensor {
            element_type,
            shape,
            ..
        } => {
            collect_type(element_type, fv);
            for dim in shape {
                if let TensorExtent::NamedDynamic(id) = &dim.extent {
                    fv.read(&id.name);
                }
            }
        }
        Type::Reference { inner, .. } => collect_type(inner, fv),
        Type::Generic { args, .. } => collect_generic_args(args, fv),
        _ => {}
    }
}

fn collect_generic_args(args: &[GenericArg], fv: &mut FreeVars) {
    for arg in args {
        match arg {
            GenericArg::Type(ty) => collect_type(ty, fv),
            GenericArg::Shape { dims, .. } => {
                for dim in dims {
                    if let TensorExtent::NamedDynamic(id) = &dim.extent {
                        fv.read(&id.name);
                    }
                }
            }
            GenericArg::Const { .. } => {}
        }
    }
}

fn collect_expr(expr: &Expr, fv: &mut FreeVars) {
    match expr {
        Expr::Literal(_, _) | Expr::Path { .. } => {}
        Expr::Instance {
            callee, type_args, ..
        } => {
            collect_expr(callee, fv);
            collect_generic_args(type_args, fv);
        }
        Expr::Identifier(ident) => fv.read(&ident.name),
        Expr::Binary { left, right, .. } => {
            collect_expr(left, fv);
            collect_expr(right, fv);
        }
        Expr::Call {
            func,
            type_args,
            args,
            ..
        } => {
            if let Expr::FieldAccess { object, field, .. } = func.as_ref()
                && let Some(root) = place_root(object)
            {
                fv.receive(&root.name, &field.name);
            }
            collect_expr(func, fv);
            collect_generic_args(type_args, fv);
            for arg in args {
                collect_expr(arg, fv);
            }
        }
        Expr::Unary { operand, .. } => collect_expr(operand, fv),
        Expr::Try { operand, .. } => collect_expr(operand, fv),
        Expr::InterpString { parts, .. } => {
            for part in parts {
                if let InterpPart::Formatted { expr, .. } = part {
                    collect_expr(expr, fv);
                }
            }
        }
        Expr::Paren(inner, _) => collect_expr(inner, fv),
        Expr::StructLiteral { fields, base, .. } => {
            for field in fields {
                collect_expr(&field.value, fv);
            }
            if let Some(base) = base {
                collect_expr(base, fv);
            }
        }
        Expr::FieldAccess { object, .. } => collect_expr(object, fv),
        Expr::EnumStructLiteral { fields, .. } => {
            for field in fields {
                collect_expr(&field.value, fv);
            }
        }
        Expr::Cast {
            expr, target_type, ..
        } => {
            collect_expr(expr, fv);
            collect_type(target_type, fv);
        }
        Expr::If {
            condition,
            then_block,
            else_if_blocks,
            else_block,
            ..
        } => {
            collect_expr(condition, fv);
            collect_block(then_block, fv);
            for (cond, block) in else_if_blocks {
                collect_expr(cond, fv);
                collect_block(block, fv);
            }
            if let Some(block) = else_block {
                collect_block(block, fv);
            }
        }
        Expr::Block { stmts, .. }
        | Expr::Unsafe { stmts, .. }
        | Expr::Pool { stmts, .. }
        | Expr::Loop { body: stmts, .. } => collect_block(stmts, fv),
        Expr::Reference {
            operand, mutable, ..
        } => {
            if *mutable && let Expr::Identifier(ident) = peel_parens(operand) {
                fv.write(&ident.name);
            }
            collect_expr(operand, fv)
        }
        Expr::Deref { operand, .. } => collect_expr(operand, fv),
        Expr::Range { start, end, .. } => {
            collect_expr(start, fv);
            collect_expr(end, fv);
        }
        Expr::ArrayLiteral { elements, .. } | Expr::TupleLiteral { elements, .. } => {
            for el in elements {
                collect_expr(el, fv);
            }
        }
        Expr::Index { object, index, .. } => {
            collect_expr(object, fv);
            collect_expr(index, fv);
        }
        Expr::TensorIndex {
            object, indices, ..
        } => {
            collect_expr(object, fv);
            collect_tensor_indices(indices, fv);
        }
        Expr::TupleIndex { object, .. } => collect_expr(object, fv),
        Expr::ArrayRest { array, .. } => collect_expr(array, fv),
        Expr::Match {
            scrutinee, arms, ..
        } => {
            collect_expr(scrutinee, fv);
            for arm in arms {
                fv.scoped(|fv| {
                    for pattern in &arm.patterns {
                        for name in pattern.binding_names() {
                            fv.bind(&name);
                        }
                    }
                    if let Some(guard) = &arm.guard {
                        collect_expr(guard, fv);
                    }
                    collect_expr(&arm.body, fv);
                });
            }
        }
        Expr::Closure { params, body, .. } => fv.scoped(|fv| {
            for p in params {
                fv.bind(&p.name.name);
            }
            collect_expr(body, fv);
        }),
    }
}
