//! Calls: free functions, methods, associated functions, operator traits, builtins.
//!
//! Reached from the `lower_expr_uncoerced` dispatch in this module's `mod.rs`.
//! Every file here adds methods to the same `impl Lowerer` block.

use ast_types::Expr;
use neuro_hir::{HirExpr, HirExprKind, HirStmt, HirType};
use std::borrow::Cow;

use super::{IO_BUILTINS, PANIC_BUILTINS};
use crate::{Lowerer, LoweringError};

mod generic_calls;
mod method_calls;
mod operator_calls;

use method_calls::{SHAPE_COUNT_METHOD, SHAPE_RANK_METHOD};

/// The prelude types `string.parse::<T>()` answers with.
const RESULT_ENUM: &str = "Result";
const PARSE_ERROR_ENUM: &str = "ParseError";

/// The scalar types a parameter may name. An argument to one is typed by it in a
/// generic call too, so a literal there takes it.
const SCALAR_TYPE_NAMES: [&str; 16] = [
    "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "f8e4m3", "f8e5m2", "f16", "bf16", "f32",
    "f64", "bool", "char",
];

impl Lowerer {
    /// `S.rank()` or `S.count()` on a shape parameter of the instance being lowered: the
    /// bound shape's axis or element count, a constant of the instance.
    fn shape_param_method(&self, object: &Expr, method: &str) -> Option<i128> {
        let Expr::Identifier(ident) = object else {
            return None;
        };
        if self.lookup(&ident.name).is_some() {
            return None;
        }
        let (shape, _) = crate::types::carried_shape(self.type_subst.get(&ident.name)?)?;
        match method {
            SHAPE_RANK_METHOD => Some(shape.len() as i128),
            SHAPE_COUNT_METHOD => Some(shape.iter().map(|e| e.unwrap_or(0) as i128).product()),
            _ => None,
        }
    }

    /// Lower a call, dispatching on the callee shape: free/builtin function,
    /// instance method, or associated function.
    pub(crate) fn lower_call(
        &mut self,
        func: &Expr,
        type_args: &[ast_types::GenericArg],
        args: &[Expr],
        expected: Option<&HirType>,
        span: shared_types::Span,
    ) -> Result<HirExpr, LoweringError> {
        match func {
            // Newtype construction `Name(value)` takes precedence over a
            // same-named free function in call position, matching the checker.
            Expr::Identifier(ident) if self.newtypes.contains_key(&ident.name) => {
                self.lower_newtype_construct(&ident.name, args, span)
            }
            Expr::Identifier(ident) => {
                self.lower_ident_call(&ident.name, type_args, args, expected, span)
            }
            Expr::FieldAccess { object, field, .. } => {
                if let Some(value) = self.shape_param_method(object, &field.name) {
                    return Ok(HirExpr::new(
                        HirExprKind::Literal(shared_types::Literal::Integer(value, None)),
                        HirType::U64,
                        span,
                    ));
                }
                self.lower_method_call(object, &field.name, type_args, args, expected, span)
            }
            // `T::zero()` in a generic instance, through `T`'s bound.
            Expr::Path {
                type_name, member, ..
            } if self.type_subst.contains_key(&type_name.name) => self.lower_bound_assoc_call(
                &type_name.name,
                member,
                type_args,
                args,
                expected,
                span,
            ),
            // `Tensor::<f32, [3, 3]>::zeros()` and the five other construction helpers, unless
            // the program declares its own `Tensor`.
            Expr::Path {
                type_name, member, ..
            } if type_name.name == crate::tensors::TENSOR_TYPE_NAME
                && crate::tensors::is_tensor_constructor(&member.name)
                && !self.structs.contains_key(&type_name.name)
                && !self.enums.contains_key(&type_name.name) =>
            {
                self.lower_tensor_construction(&member.name, type_args, args, expected, span)
            }
            // `Tensor::concat(...)` / `Tensor::stack(...)`, under the same proviso.
            Expr::Path {
                type_name, member, ..
            } if type_name.name == crate::tensors::TENSOR_TYPE_NAME
                && crate::tensor_join::is_join_function(&member.name)
                && !self.structs.contains_key(&type_name.name)
                && !self.enums.contains_key(&type_name.name) =>
            {
                self.lower_tensor_join(&member.name, args, span)
            }
            // `Vec::new()` and friends build an empty standard collection, unless the
            // program declares its own type of that name; `Vec::with_capacity(n)` also
            // reserves room for `n` elements.
            Expr::Path {
                type_name, member, ..
            } if crate::collections::is_collection_ctor(&type_name.name, &member.name)
                && !self.structs.contains_key(&type_name.name)
                && !self.enums.contains_key(&type_name.name) =>
            {
                let kind =
                    crate::collections::collection_kind(&type_name.name).ok_or_else(|| {
                        LoweringError::UnresolvedType {
                            name: type_name.name.clone(),
                        }
                    })?;
                let capacity = match args.first() {
                    Some(arg) => Some(Box::new(self.lower_expr(arg, Some(&HirType::U64))?)),
                    None => None,
                };
                // `Vec::new::<T>()` names the collection's type in its turbofish.
                let named = match type_args {
                    [] => None,
                    _ => Some(self.resolve_type(&ast_types::Type::Generic {
                        name: type_name.clone(),
                        args: type_args.to_vec(),
                        lifetimes: Vec::new(),
                        span,
                    })?),
                };
                self.lower_collection_new(kind, capacity, named.as_ref().or(expected), span)
            }
            Expr::Path {
                type_name, member, ..
            } if self
                .generic_assoc_fn(&type_name.name, &member.name)
                .is_some() =>
            {
                self.lower_generic_assoc_call(&type_name.name, &member.name, type_args, args, span)
            }
            // Ahead of the variant arm below: a generic associated function is a template,
            // so no `Enum__member` signature is registered for it.
            Expr::Path {
                type_name, member, ..
            } if self
                .generic_methods
                .contains_key(&format!("{}__{}", type_name.name, member.name)) =>
            {
                let key = format!("{}__{}", type_name.name, member.name);
                // `V::pair(v, 5)`: the receiver is typed on its own, ahead of the arguments
                // the method's parameters type.
                let lowered_args = match args.split_first() {
                    Some((receiver, rest)) if self.generic_method_takes_self(&key) => {
                        let mutable = self.generic_method_borrows_self(&key);
                        let receiver =
                            self.lower_expr(&borrow_self_arg(receiver, mutable), None)?;
                        let rest = self.lower_generic_method_args(&key, type_args, rest)?;
                        std::iter::once(receiver).chain(rest).collect()
                    }
                    _ => self.lower_generic_method_args(&key, type_args, args)?,
                };
                self.generic_assoc_instance_call(
                    &type_name.name,
                    &member.name,
                    type_args,
                    lowered_args,
                    span,
                )
            }
            // `Enum::Variant(args)` is a tuple-variant construction when the
            // type names an enum; otherwise an associated-function call.
            // A registered `Enum__member` is an associated function; the checker made sure
            // no variant shares its name.
            Expr::Path {
                type_name, member, ..
            } if (self.enums.contains_key(&type_name.name)
                || self.is_generic_enum(&type_name.name))
                && !self
                    .functions
                    .contains_key(&format!("{}__{}", type_name.name, member.name)) =>
            {
                self.lower_enum_tuple_call(&type_name.name, &member.name, args, expected, span)
            }
            Expr::Path {
                type_name, member, ..
            } => self.lower_assoc_call(&type_name.name, &member.name, args, span),
            other => self.lower_value_call(other, args, span),
        }
    }

    /// Lower a call whose callee is any other expression of function type, a closure
    /// literal called in place for one. The checker refused every other callee.
    fn lower_value_call(
        &mut self,
        func: &Expr,
        args: &[Expr],
        span: shared_types::Span,
    ) -> Result<HirExpr, LoweringError> {
        if let Expr::Closure {
            params,
            ret,
            body,
            capture,
            span: literal,
        } = crate::closures::peel_parens(func)
            && params.iter().any(|p| p.ty.is_none())
        {
            // The arguments are the literal's context, as the checker reads them: each
            // is lowered first, and an unannotated parameter takes its argument's type.
            let mut hint = crate::closures::ClosureHint::default();
            let mut lowered = Vec::with_capacity(args.len());
            for (index, arg) in args.iter().enumerate() {
                let written = match params.get(index).and_then(|p| p.ty.as_ref()) {
                    Some(ty) => Some(self.resolve_type(ty)?),
                    None => None,
                };
                let arg = self.lower_expr(arg, written.as_ref())?;
                hint.params.push(Some(arg.ty.clone()));
                lowered.push(arg);
            }
            let callee =
                self.lower_closure(params, ret.as_ref(), body, capture, &hint, *literal)?;
            let HirType::Function { ret, .. } = callee.ty.clone() else {
                return Err(LoweringError::Malformed {
                    detail: "a closure literal lowered to a non-function".to_string(),
                });
            };
            return Ok(HirExpr::new(
                HirExprKind::Call {
                    callee: Box::new(callee),
                    args: lowered,
                },
                *ret,
                span,
            ));
        }
        let callee = self.lower_expr(func, None)?;
        let HirType::Function { params, ret } = callee.ty.clone() else {
            return Err(LoweringError::Malformed {
                detail: format!("call of non-callable type {:?}", callee.ty),
            });
        };
        // `(k.f)(x)` reads a function-valued field. A call whose callee is a field access
        // is a method call in the HIR, so the field's value is bound to a local first and
        // called through it, as `val g = k.f` then `g(x)` is.
        let mut stmts = Vec::new();
        let callee = if matches!(callee.kind, HirExprKind::FieldAccess { .. }) {
            self.bind_operand(callee, &mut stmts)
        } else {
            callee
        };
        let args = self.lower_args(args, &params)?;
        let call = HirExpr::new(
            HirExprKind::Call {
                callee: Box::new(callee),
                args,
            },
            (*ret).clone(),
            span,
        );
        if stmts.is_empty() {
            return Ok(call);
        }
        stmts.push(HirStmt::Expr(call));
        Ok(HirExpr::new(HirExprKind::Block { stmts }, *ret, span))
    }

    /// Lower a newtype construction `Name(value)` to a transparent
    /// [`HirExprKind::NewtypeConstruct`] wrapper. The checker guarantees exactly one
    /// argument that matches the inner type.
    pub(super) fn lower_newtype_construct(
        &mut self,
        name: &str,
        args: &[Expr],
        span: shared_types::Span,
    ) -> Result<HirExpr, LoweringError> {
        let inner_ast = self.newtypes[name].clone();
        let inner_ty = self.resolve_type(&inner_ast)?;
        let [arg] = args else {
            return Err(LoweringError::Malformed {
                detail: format!(
                    "newtype '{}' construction expects one argument, found {}",
                    name,
                    args.len()
                ),
            });
        };
        let value = self.lower_expr(arg, Some(&inner_ty))?;
        let nt_ty = HirType::Newtype {
            name: name.to_string(),
            inner: Box::new(inner_ty),
        };
        Ok(HirExpr::new(
            HirExprKind::NewtypeConstruct {
                name: name.to_string(),
                value: Box::new(value),
            },
            nt_ty,
            span,
        ))
    }

    /// Lower a plain identifier call: a registered free function, or one of the
    /// divergent panic-family builtins (which take their context's type).
    pub(super) fn lower_ident_call(
        &mut self,
        name: &str,
        type_args: &[ast_types::GenericArg],
        args: &[Expr],
        expected: Option<&HirType>,
        span: shared_types::Span,
    ) -> Result<HirExpr, LoweringError> {
        // A local binding of function type (a closure or a function-typed
        // parameter) is called indirectly through its fat pointer. It shadows a
        // same-named top-level function, matching the frontend's precedence.
        if let Some(HirType::Function { params, ret }) = self.lookup_local(name) {
            let args = self.lower_args(args, &params)?;
            let callee = self.binding_value(
                name,
                HirType::Function {
                    params,
                    ret: ret.clone(),
                },
                span,
            );
            return Ok(HirExpr::new(
                HirExprKind::Call {
                    callee: Box::new(callee),
                    args,
                },
                *ret,
                span,
            ));
        }
        // A binding borrowing a function value is called as `(*name)(args)`.
        if let Some(HirType::Reference { inner, .. }) = self.lookup_local(name)
            && matches!(*inner, HirType::Function { .. })
        {
            let callee = Expr::Deref {
                operand: Box::new(Expr::Identifier(shared_types::Identifier {
                    name: name.to_string(),
                    span,
                })),
                span,
            };
            return self.lower_value_call(&callee, args, span);
        }

        // A call to a generic function: infer its type arguments, queue the
        // matching monomorphized instance, and emit a call to that instance's name.
        if self.generic_templates.contains_key(name) {
            let args = self.borrow_kernel_inputs(name, args);
            return self.lower_generic_call(name, type_args, &args, span);
        }

        if let Some((params, ret)) = self.functions.get(name).cloned() {
            let args = self.borrow_kernel_inputs(name, args);
            let args = self.lower_args(&args, &params)?;
            let ret = crate::extents::instantiate_result(self.extent_sigs.get(name), &args, ret);
            let callee = HirExpr::new(
                HirExprKind::Variable(name.to_string()),
                HirType::Function {
                    params,
                    ret: Box::new(ret.clone()),
                },
                span,
            );
            return Ok(HirExpr::new(
                HirExprKind::Call {
                    callee: Box::new(callee),
                    args,
                },
                ret,
                span,
            ));
        }

        if name == crate::autodiff::GRAD_BUILTIN {
            return self.lower_grad(args, span);
        }

        if PANIC_BUILTINS.contains(&name) {
            let param = match name {
                "panic" => vec![HirType::String],
                "assert" => vec![HirType::Bool],
                _ => vec![],
            };
            let args = self.lower_args(args, &param)?;
            // Divergent: adopt the expected context type, or unit in statement position.
            let ret = expected.cloned().unwrap_or(HirType::Void);
            let callee = HirExpr::new(
                HirExprKind::Variable(name.to_string()),
                HirType::Function {
                    params: param,
                    ret: Box::new(HirType::Void),
                },
                span,
            );
            return Ok(HirExpr::new(
                HirExprKind::Call {
                    callee: Box::new(callee),
                    args,
                },
                ret,
                span,
            ));
        }

        if IO_BUILTINS.contains(&name) {
            let params = vec![HirType::String];
            let args = self.lower_args(args, &params)?;
            let callee = HirExpr::new(
                HirExprKind::Variable(name.to_string()),
                HirType::Function {
                    params,
                    ret: Box::new(HirType::Void),
                },
                span,
            );
            return Ok(HirExpr::new(
                HirExprKind::Call {
                    callee: Box::new(callee),
                    args,
                },
                HirType::Void,
                span,
            ));
        }

        if name == crate::tensor_einsum::EINSUM_FUNC {
            return self.lower_tensor_einsum(args, span);
        }

        if let Some((params, ret)) = crate::os_intrinsics::os_intrinsic_signature(name) {
            let args = self.lower_args(args, &params)?;
            let callee = HirExpr::new(
                HirExprKind::Variable(name.to_string()),
                HirType::Function {
                    params,
                    ret: Box::new(ret.clone()),
                },
                span,
            );
            return Ok(HirExpr::new(
                HirExprKind::Call {
                    callee: Box::new(callee),
                    args,
                },
                ret,
                span,
            ));
        }

        Err(LoweringError::UnresolvedCall {
            target: name.to_string(),
        })
    }

    /// Lower an associated-function call `TypeName::func(args)`.
    pub(super) fn lower_assoc_call(
        &mut self,
        type_name: &str,
        member: &str,
        args: &[Expr],
        span: shared_types::Span,
    ) -> Result<HirExpr, LoweringError> {
        let (params, ret) = self.assoc_signature(type_name, member)?;
        let args = self.lower_args(args, &params)?;
        let callee = HirExpr::new(
            HirExprKind::Path {
                type_name: type_name.to_string(),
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
                args,
            },
            ret,
            span,
        ))
    }

    /// Lower each argument against its corresponding parameter type (the contextual
    /// hint a callee imposes on its arguments). Extra arguments lower with no hint.
    pub(crate) fn lower_args(
        &mut self,
        args: &[Expr],
        params: &[HirType],
    ) -> Result<Vec<HirExpr>, LoweringError> {
        let mut out = Vec::with_capacity(args.len());
        for (i, arg) in args.iter().enumerate() {
            let mutable = match params.get(i) {
                Some(HirType::Reference { mutable, .. }) => Some(*mutable),
                _ => None,
            };
            let lowered = self.lower_expr(&borrow_self_arg(arg, mutable), params.get(i))?;
            // A reference meets its referent's bounds by forwarding: where `T` is `&S`, a
            // `&T` argument reaches `S`'s method as the `&S` it holds. The checker refuses
            // `&&S` for `&S` anywhere else, so only that instance gets here.
            let lowered = match (&lowered.ty, params.get(i)) {
                (HirType::Reference { inner, .. }, Some(param @ HirType::Reference { .. }))
                    if **inner == *param =>
                {
                    crate::derivable::read_through(lowered)
                }
                _ => lowered,
            };
            out.push(lowered);
        }
        Ok(out)
    }
}

/// The bare `self` of a borrowing method that a reference parameter takes, borrowed
/// `mutable` as the parameter is, which is how the checker reads it; any other argument
/// unchanged. Only the borrow the parser adds to a bare `self` spans no more than its operand.
fn borrow_self_arg(arg: &Expr, mutable: Option<bool>) -> Cow<'_, Expr> {
    match (arg, mutable) {
        (Expr::Paren(inner, _), Some(_)) => borrow_self_arg(inner, mutable),
        (Expr::Reference { operand, span, .. }, Some(mutable)) if *span == operand.span() => {
            Cow::Owned(Expr::Reference {
                operand: operand.clone(),
                mutable,
                span: *span,
            })
        }
        _ => Cow::Borrowed(arg),
    }
}

/// A generic call's arguments, lowered before the instance's parameter types were known,
/// with the unsizing coercion each concrete parameter calls for applied: `&[i32; 2]` to
/// a `&[T]` instantiated as `&[i32]`, or `&Sq` to a `&dyn Area`.
fn coerce_to_params(args: Vec<HirExpr>, params: &[HirType]) -> Vec<HirExpr> {
    args.into_iter()
        .enumerate()
        .map(|(i, arg)| super::coercion::apply_unsizing_coercion(arg, params.get(i)))
        .collect()
}

/// The element type of a contiguous container a `.slice(range)` may borrow from,
/// `[T; N]`, `Vec<T>`, or an existing `[T]`. `None` for every other receiver.
fn sliceable_element(ty: &HirType) -> Option<HirType> {
    match ty {
        HirType::Array { element, .. } | HirType::Slice(element) => Some((**element).clone()),
        HirType::Collection {
            kind: neuro_hir::HirCollectionKind::Vec,
            args,
        } => args.first().cloned(),
        _ => None,
    }
}

/// Whether `expr` reads storage rooted at a binding or behind a borrow, rather than a
/// temporary the expression itself produces.
fn names_storage(expr: &HirExpr) -> bool {
    match &expr.kind {
        HirExprKind::Variable(_) | HirExprKind::Deref { .. } => true,
        HirExprKind::FieldAccess { object, .. }
        | HirExprKind::TupleIndex { object, .. }
        | HirExprKind::Index { object, .. } => names_storage(object),
        _ => false,
    }
}
