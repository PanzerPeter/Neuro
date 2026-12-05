//! Calls: free functions, methods, associated functions, operator traits, builtins.
//!
//! Reached from the `lower_expr_uncoerced` dispatch in this module's `mod.rs`.
//! Every file here adds methods to the same `impl Lowerer` block.

use ast_types::{BinaryOp, Expr};
use neuro_hir::{AxisNames, HirExpr, HirExprKind, HirFieldInit, HirStmt, HirTensorAxis, HirType};
use shared_types::Literal;
use std::borrow::Cow;

use super::grid::PARTITION_METHOD;
use super::{
    CHAR_AT_METHOD, CHARS_METHOD, CHARS_OFFSET_FIELD, CHARS_STRUCT, CLONE_METHOD, DEVICE_TYPE_NAME,
    IO_BUILTINS, PANIC_BUILTINS, SLICE_METHOD, TENSOR_TO_METHOD,
};
use crate::{Lowerer, LoweringError, is_float, is_integer};

/// `string.lines()` and `string.split(sep)`, the prelude iterators they build, and the
/// fields the lowering fills in beside the borrowed `source`.
const LINES_METHOD: &str = "lines";
const SPLIT_METHOD: &str = "split";
const LINES_STRUCT: &str = "Lines";
const SPLIT_STRUCT: &str = "Split";
const TEXT_SOURCE_FIELD: &str = "source";
const TEXT_START_FIELD: &str = "start";
const SPLIT_SEPARATOR_FIELD: &str = "separator";
const SPLIT_DONE_FIELD: &str = "done";

/// The immutable borrow `&string`.
fn string_view() -> HirType {
    HirType::Reference {
        inner: Box::new(HirType::String),
        mutable: false,
    }
}

/// A `u64` zero, where a text iterator's cursor starts.
fn zero_offset(span: shared_types::Span) -> HirExpr {
    HirExpr::new(
        HirExprKind::Literal(Literal::Integer(0, None)),
        HirType::U64,
        span,
    )
}

fn text_field(name: &str, value: HirExpr) -> HirFieldInit {
    let span = value.span;
    HirFieldInit {
        name: name.to_string(),
        value: Box::new(value),
        span,
    }
}

/// The prelude iterator `name` over `receiver`'s text, its `source` field a borrow of the
/// receiver followed by `rest`.
///
/// The borrow is what keeps the iterator from consuming the string. An immutable borrow
/// of a `string` IS the fat pointer by value, so it holds a temporary receiver
/// (`(a + b).chars()`) exactly as safely as it holds a named one.
fn text_iterator(
    name: &str,
    receiver: HirExpr,
    rest: Vec<HirFieldInit>,
    span: shared_types::Span,
) -> HirExpr {
    let source = match receiver.ty {
        HirType::Reference { .. } => receiver,
        _ => HirExpr::new(
            HirExprKind::Reference {
                operand: Box::new(receiver),
                mutable: false,
            },
            string_view(),
            span,
        ),
    };
    let mut fields = vec![text_field(TEXT_SOURCE_FIELD, source)];
    fields.extend(rest);
    HirExpr::new(
        HirExprKind::StructLiteral {
            name: name.to_string(),
            fields,
            base: None,
        },
        HirType::Struct(name.to_string()),
        span,
    )
}

/// The prelude types `string.parse::<T>()` answers with.
const RESULT_ENUM: &str = "Result";
const PARSE_ERROR_ENUM: &str = "ParseError";

/// The gradient slot's two surface accessors. `.backward()` is a statement the block
/// lowering pairs with its `@grad` call, never an expression.
/// The scalar types a parameter may name. An argument to one is typed by it in a
/// generic call too, so a literal there takes it.
const SCALAR_TYPE_NAMES: [&str; 16] = [
    "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "f8e4m3", "f8e5m2", "f16", "bf16", "f32",
    "f64", "bool", "char",
];
const GRAD_METHOD: &str = "grad";
const HESSIAN_METHOD: &str = "hessian";
const ZERO_GRAD_METHOD: &str = "zero_grad";
const DETACH_METHOD: &str = "detach";

/// `tensor.cast::<U>()`, the element conversion.
const CAST_METHOD: &str = "cast";
const ITEM_METHOD: &str = "item";
const AS_SHAPE_METHOD: &str = "as_shape";
const FLAT_METHOD: &str = "flat";
const SHAPE_RANK_METHOD: &str = "rank";
const SHAPE_COUNT_METHOD: &str = "count";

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
                self.lower_collection_new(kind, capacity, expected, span)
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

    /// Lower a call to a generic function to a call to its monomorphized instance
    /// The concrete type arguments are inferred by unifying the template's
    /// parameter annotations against the lowered arguments' resolved types; the
    /// instance is queued for emission and the call refers to its mangled name.
    pub(super) fn lower_generic_call(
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
            let grad = crate::autodiff::GradParams::of(
                crate::param_names(&template),
                &template.attributes,
            )?;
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

        // A template's written return type names the extents its arguments bind (R6).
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
    fn instance_signature(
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
                                // Only a hint: a name this scope cannot resolve leaves the
                                // argument to be typed on its own, as before.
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
                        super::coercion::is_scalar(ty)
                            || super::coercion::is_string_view(ty)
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
    fn generic_closure_hint(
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
    fn generic_assoc_fn(&self, base: &str, member: &str) -> Option<&ast_types::MethodDef> {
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
    fn lower_generic_assoc_call(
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
        // The function's own parameters follow the type's in the turbofish.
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
    fn type_instance(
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
        // A path names the instance with no value of its type, so only this reaches it.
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
    fn generic_assoc_instance_call(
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
    /// implementor is known until the vtable picks one at run time.
    pub(crate) fn dyn_method_signature(
        &self,
        trait_name: &str,
        method: &str,
    ) -> Result<(Vec<HirType>, HirType), LoweringError> {
        self.trait_closure(trait_name)
            .iter()
            .filter_map(|name| self.traits.get(name))
            .flatten()
            .find(|m| m.name == method)
            .map(|sig| (sig.params.clone(), sig.ret.clone()))
            .ok_or_else(|| LoweringError::UnresolvedCall {
                target: format!("dyn {trait_name}.{method}"),
            })
    }

    /// Whether the generic method template `key` takes a `self` receiver.
    fn generic_method_takes_self(&self, key: &str) -> bool {
        self.generic_methods
            .get(key)
            .is_some_and(|t| t.def.self_param.is_some())
    }

    /// The mutability of the borrow the generic method template `key` takes its receiver
    /// by, `None` when it takes none.
    fn generic_method_borrows_self(&self, key: &str) -> Option<bool> {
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

    /// Build the method call an overloaded binary operator desugars to:
    /// `a OP b` → `a.op(b)`. When the method's right parameter is a reference
    /// (`rhs: &Rhs`, the comparison traits) and the operand is not, it is borrowed.
    pub(super) fn build_operator_call(
        &mut self,
        object: HirExpr,
        rhs: HirExpr,
        dispatch: crate::OpDispatch,
        span: shared_types::Span,
    ) -> Result<HirExpr, LoweringError> {
        // A comparison method takes `rhs: &Rhs`, and a borrow needs storage to point at,
        // so `p == P { x: 1 }` binds each operand first. Both are bound, left then right,
        // so the operands still evaluate in source order.
        let borrows_rhs = matches!(dispatch.rhs_param, HirType::Reference { .. })
            && !matches!(rhs.ty, HirType::Reference { .. });
        if borrows_rhs && !matches!(rhs.kind, HirExprKind::Variable(_)) {
            let mut stmts = Vec::with_capacity(3);
            let object = self.bind_read_operand(object, &mut stmts);
            let rhs = self.bind_read_operand(rhs, &mut stmts);
            let result = dispatch.result.clone();
            let call = self.build_operator_call(object, rhs, dispatch, span)?;
            stmts.push(HirStmt::Expr(call));
            return Ok(HirExpr::new(HirExprKind::Block { stmts }, result, span));
        }
        let arg = if let (true, HirType::Reference { mutable, .. }) =
            (borrows_rhs, &dispatch.rhs_param)
        {
            let mutable = *mutable;
            let ty = HirType::Reference {
                inner: Box::new(rhs.ty.clone()),
                mutable,
            };
            HirExpr::new(
                HirExprKind::Reference {
                    operand: Box::new(rhs),
                    mutable,
                },
                ty,
                span,
            )
        } else {
            rhs
        };
        let callee = HirExpr::new(
            HirExprKind::FieldAccess {
                object: Box::new(object),
                field: dispatch.method,
            },
            dispatch.result.clone(),
            span,
        );
        Ok(HirExpr::new(
            HirExprKind::Call {
                callee: Box::new(callee),
                args: vec![arg],
            },
            dispatch.result,
            span,
        ))
    }

    /// Lower `target OP= rhs` through a `*Assign` impl: `target.op_assign(rhs)`. The value
    /// is bound first, since it is evaluated before the place is addressed.
    pub(crate) fn build_operator_assign(
        &mut self,
        target: HirExpr,
        rhs: HirExpr,
        method: String,
        span: shared_types::Span,
    ) -> HirStmt {
        let mut stmts = Vec::with_capacity(2);
        let rhs = self.bind_operand(rhs, &mut stmts);
        let callee = HirExpr::new(
            HirExprKind::FieldAccess {
                object: Box::new(target),
                field: method,
            },
            HirType::Void,
            span,
        );
        let call = HirExprKind::Call {
            callee: Box::new(callee),
            args: vec![rhs],
        };
        stmts.push(HirStmt::Expr(HirExpr::new(call, HirType::Void, span)));
        HirStmt::Expr(HirExpr::new(
            HirExprKind::Block { stmts },
            HirType::Void,
            span,
        ))
    }

    /// [`Self::bind_operand`] for an operand the operator only reads. A place stays with
    /// its owner, so the local holds a borrow of it: holding the value would make the local
    /// a second owner of whatever the place owns.
    fn bind_read_operand(&mut self, operand: HirExpr, stmts: &mut Vec<HirStmt>) -> HirExpr {
        if matches!(operand.kind, HirExprKind::Variable(_)) || !names_storage(&operand) {
            return self.bind_operand(operand, stmts);
        }
        let (inner, span) = (operand.ty.clone(), operand.span);
        let ty = HirType::Reference {
            inner: Box::new(inner),
            mutable: false,
        };
        let kind = HirExprKind::Reference {
            operand: Box::new(operand),
            mutable: false,
        };
        self.bind_operand(HirExpr::new(kind, ty, span), stmts)
    }

    /// Bind `operand` to a fresh local unless it already names one, and yield the read.
    fn bind_operand(&mut self, operand: HirExpr, stmts: &mut Vec<HirStmt>) -> HirExpr {
        if matches!(operand.kind, HirExprKind::Variable(_)) {
            return operand;
        }
        let name = format!("__operand_{}", self.operand_counter);
        self.operand_counter += 1;
        let (ty, span) = (operand.ty.clone(), operand.span);
        stmts.push(HirStmt::VarDecl {
            name: name.clone(),
            ty: ty.clone(),
            init: Some(operand),
            mutable: false,
            span,
        });
        HirExpr::new(HirExprKind::Variable(name), ty, span)
    }

    /// Build the method call an overloaded unary operator desugars to:
    /// `-a` → `a.neg()`, `~a` → `a.not()`.
    pub(super) fn build_unary_operator_call(
        &mut self,
        operand: HirExpr,
        method: String,
        result: HirType,
        span: shared_types::Span,
    ) -> HirExpr {
        let callee = HirExpr::new(
            HirExprKind::FieldAccess {
                object: Box::new(operand),
                field: method,
            },
            result.clone(),
            span,
        );
        HirExpr::new(
            HirExprKind::Call {
                callee: Box::new(callee),
                args: Vec::new(),
            },
            result,
            span,
        )
    }

    /// Lower `instance.method(args)`: a struct method (or the `.clone()` builtin on a
    /// `Clone` struct), or a compiler-known intrinsic on a builtin receiver.
    pub(super) fn lower_method_call(
        &mut self,
        object: &Expr,
        method: &str,
        type_args: &[ast_types::GenericArg],
        args: &[Expr],
        expected: Option<&HirType>,
        span: shared_types::Span,
    ) -> Result<HirExpr, LoweringError> {
        let object = self.lower_expr(object, None)?;
        // Inside an instance's own bodies this call is the only thing that reaches them.
        self.ensure_deferred_method(&object.ty, method)?;
        if crate::safetensors::is_safetensors_method(&object.ty, method) {
            let object = super::coercion::auto_deref(object);
            return self.lower_safetensors_method(object, method, args, expected, span);
        }
        if method == CLONE_METHOD
            && let Some(copy) = self.clone_of_declared_param(&object, span)
        {
            return Ok(copy);
        }
        // Mirrors the checker: the receiver is read through every borrow.
        let object = super::coercion::auto_deref(object);
        let recv = object.ty.clone();

        // `.chars()` is the one intrinsic that produces a value the HIR can already
        // build: the prelude declares the iterator, so the call becomes its literal and
        // no backend learns that `.chars()` exists.
        if method == CHARS_METHOD && matches!(recv.referent(), HirType::String) {
            return self.lower_chars_iterator(object, span);
        }
        if (method == LINES_METHOD || method == SPLIT_METHOD)
            && matches!(recv.referent(), HirType::String)
        {
            return self.lower_text_pieces(object, method, args, span);
        }
        if let Some(iterator) = self.lower_container_iterator(&object, method, span)? {
            return Ok(iterator);
        }

        // The shape-manipulation intrinsics consume an owned tensor and read a borrowed one.
        // Their arguments are never lowered as values: `.permute([height])` names an axis,
        // not a variable.
        if crate::tensor_shape::is_shape_method(method)
            && matches!(recv.referent(), HirType::Tensor { .. })
        {
            let object = crate::tensor_shape::owned_unless_lent(object, method);
            return self.lower_tensor_shape_cast(object, method, args, span);
        }
        // `.as_shape::<[...]>()` narrows an owned tensor to a written shape.
        if method == AS_SHAPE_METHOD
            && let HirType::Tensor { .. } = recv
            && let [ast_types::GenericArg::Shape { dims, .. }] = type_args
        {
            return self.lower_as_shape(object, dims, span);
        }

        // `.detach()` consumes an owned tensor and copies a borrowed one, which it then
        // hands on as it would an owned one.
        if method == DETACH_METHOD && matches!(recv.referent(), HirType::Tensor { .. }) {
            let receiver = crate::tensor_shape::owned_unless_lent(object, method);
            let ty = receiver.ty.clone();
            let kind = HirExprKind::TensorDetach {
                receiver: Box::new(receiver),
            };
            return Ok(HirExpr::new(kind, ty, span));
        }

        // `.cast::<U>()` converts each element as `as` does. Its receiver is taken as an
        // operator takes an operand: an owned tensor is consumed and a borrowed one read.
        if method == CAST_METHOD
            && let HirType::Tensor { shape, names, .. } = recv.referent()
            && let [ast_types::GenericArg::Type(target)] = type_args
        {
            let ty = HirType::Tensor {
                element: Box::new(self.resolve_type(target)?),
                shape: shape.clone(),
                names: names.clone(),
            };
            let kind = HirExprKind::Cast {
                value: Box::new(object),
            };
            return Ok(HirExpr::new(kind, ty, span));
        }

        // `.item()` is the index `t[]` with no axes, which the surface cannot spell: one
        // element at offset zero, read through a borrow as any index is.
        if method == ITEM_METHOD
            && let HirType::Tensor { element, shape, .. } = recv.referent()
            && shape.is_empty()
        {
            let element = (**element).clone();
            let kind = HirExprKind::TensorIndex {
                object: Box::new(object),
                axes: Vec::new(),
            };
            return Ok(HirExpr::new(kind, element, span));
        }

        if method == FLAT_METHOD
            && let HirType::Tensor { element, shape, .. } = recv.referent()
        {
            let element = (**element).clone();
            let shape = shape.clone();
            return self.lower_tensor_flat(object, element, &shape, args, span);
        }

        if method == PARTITION_METHOD
            && self.in_kernel
            && matches!(recv, HirType::Reference { mutable: true, .. })
        {
            return self.lower_kernel_partition(object, args, span);
        }

        // A reduction reads its receiver rather than consuming it, so a borrowed one is
        // lowered here too. Its `axis:` argument is never lowered as a value:
        // `.sum(axis: width)` names an axis, not a variable.
        if crate::tensor_reduce::is_reduce_method(method)
            && matches!(recv.referent(), HirType::Tensor { .. })
        {
            return self.lower_tensor_reduce(object, method, args, span);
        }

        // The mask methods: the reductions and `.is_nan()` read the receiver, `.select` takes
        // its operands as an operator does.
        if crate::tensor_masks::is_mask_method(&recv, method) {
            return self.lower_mask_method(object, method, args, span);
        }

        // Elementwise math reads a tensor receiver too, and takes a float scalar by value,
        // as the checker does.
        if let Some(op) = crate::elementwise_math::math_op(method)
            && (matches!(recv.referent(), HirType::Tensor { .. }) || is_float(&recv))
        {
            return self.lower_elementwise_math(object, op, args, span);
        }

        // A functional traversal reads its receiver too. Every argument IS a value here,
        // so they are lowered by the shared path rather than read as syntax.
        if crate::tensor_apply::is_apply_method(method)
            && matches!(recv.referent(), HirType::Tensor { .. })
        {
            return self.lower_tensor_apply(object, method, args, span);
        }

        // A gather reads its receiver; its indices are a value and its axis a constant.
        if method == crate::tensor_gather::GATHER_METHOD
            && matches!(recv.referent(), HirType::Tensor { .. })
        {
            return self.lower_gather(object, args, span);
        }

        // `.split_at` takes its receiver as a shape cast does, and its arguments are constants.
        if method == crate::tensor_join::SPLIT_AT_METHOD
            && matches!(recv.referent(), HirType::Tensor { .. })
        {
            return self.lower_split_at(object, args, span);
        }

        // A selection reads its receiver too, and its arguments are never lowered as
        // values: `.topk(k: 5, axis: classes)` names a width and an axis, not variables.
        if crate::tensor_sort::is_sort_method(method)
            && matches!(recv.referent(), HirType::Tensor { .. })
        {
            return self.lower_tensor_sort(object, method, args, span);
        }

        if let Some(key) = self.generic_method_key(recv.referent(), method) {
            let lowered_args = self.lower_generic_method_args(&key, type_args, args)?;
            let (name, params, ret) =
                self.instantiate_generic_method(&key, type_args, &lowered_args, span)?;
            let lowered_args = coerce_to_params(lowered_args, &params);
            let callee = HirExpr::new(
                HirExprKind::FieldAccess {
                    object: Box::new(object),
                    field: name,
                },
                ret.clone(),
                span,
            );
            return Ok(HirExpr::new(
                HirExprKind::Call {
                    callee: Box::new(callee),
                    args: lowered_args,
                },
                ret,
                span,
            ));
        }

        if let Some(lowered) = self.lower_supplied_trait_method(&object, method, args, span)? {
            return Ok(lowered);
        }
        if let Some(lowered) = self.lower_range_intrinsic(&object, method, args, span)? {
            return Ok(lowered);
        }

        let impl_receiver = match recv.referent() {
            HirType::Struct(name) => Some(name.clone()),
            // An enum's own method; anything else on an enum is the compiler-known
            // `Option` / `Result` surface, lowered as a builtin below.
            HirType::Enum(name) | HirType::Newtype { name, .. }
                if self
                    .impl_methods
                    .get(name)
                    .is_some_and(|m| m.contains_key(method)) =>
            {
                Some(name.clone())
            }
            _ => None,
        };
        // An iterator with no method of the name is given the prelude adapter, as the
        // checker types it.
        if let Some(name) = &impl_receiver
            && crate::iterator_adapters::is_iterator_adapter(method)
            && !self
                .impl_methods
                .get(name)
                .is_some_and(|m| m.contains_key(method))
            && self
                .trait_impls
                .contains(&(crate::iteration::ITERATOR_TRAIT.to_string(), name.clone()))
        {
            return self.lower_iterator_adapter(object, method, args, span);
        }
        let (lowered_args, result_ty) = if let Some(struct_name) = impl_receiver {
            if let Some(mangled) = self
                .impl_methods
                .get(&struct_name)
                .and_then(|m| m.get(method))
                .cloned()
            {
                let (params, ret) = self.functions.get(&mangled).cloned().ok_or_else(|| {
                    LoweringError::UnresolvedCall {
                        target: mangled.clone(),
                    }
                })?;
                // params[0] is the implicit `self`; callers pass only the rest.
                let visible = if params.is_empty() {
                    &params[..]
                } else {
                    &params[1..]
                };
                let args = self.lower_args(args, visible)?;
                let ret =
                    crate::extents::instantiate_result(self.extent_sigs.get(&mangled), &args, ret);
                (args, ret)
            } else if method == CLONE_METHOD && self.clone_structs.contains(&struct_name) {
                (self.lower_args(args, &[])?, HirType::Struct(struct_name))
            } else {
                return Err(LoweringError::UnresolvedCall {
                    target: format!("{}.{}", struct_name, method),
                });
            }
        } else if let HirType::DynObject(trait_name) = recv.referent() {
            // Dynamic dispatch: the call is typed from the trait's declaration,
            // no implementor is named here, since the concrete method is selected at
            // runtime through the vtable. The backend keys off the receiver's type.
            let (params, ret) = self.dyn_method_signature(trait_name, method)?;
            (self.lower_args(args, &params)?, ret)
        } else if method == SLICE_METHOD && sliceable_element(recv.referent()).is_some() {
            // `.slice(range)` borrows the receiver's buffer, so it is a slice intrinsic
            // on every contiguous container, a `Vec` included, whose own method surface
            // acts on the header rather than handing out a view into it.
            self.lower_sequence_slice(&recv, args)?
        } else if matches!(recv.referent(), HirType::Collection { .. }) {
            self.lower_collection_method(&recv, method, args)?
        } else {
            self.lower_builtin_method(&recv, method, type_args, args)?
        };

        // The method-name callee is a synthetic node (the language has no first-class
        // method value); it carries the call's result type as a convenience for
        // backends that key dispatch off the field name and receiver type.
        let callee = HirExpr::new(
            HirExprKind::FieldAccess {
                object: Box::new(object),
                field: method.to_string(),
            },
            result_ty.clone(),
            span,
        );
        Ok(HirExpr::new(
            HirExprKind::Call {
                callee: Box::new(callee),
                args: lowered_args,
            },
            result_ty,
            span,
        ))
    }

    /// `t.flat(i)` as the index `t[i / s0, (i / s1) % e1, ...]` over the row-major strides,
    /// which every backend already lowers and bounds-checks: the first axis is in range
    /// exactly when `i` is below the element count. A tensor with an empty axis has no
    /// element to wrap onto, so that axis takes the unwrapped quotient and fails its check.
    fn lower_tensor_flat(
        &mut self,
        object: HirExpr,
        element: HirType,
        shape: &[Option<usize>],
        args: &[Expr],
        span: shared_types::Span,
    ) -> Result<HirExpr, LoweringError> {
        let position = self
            .lower_args(args, &[HirType::U64])?
            .into_iter()
            .next()
            .ok_or_else(|| LoweringError::Malformed {
                detail: "`.flat` expects a position".to_string(),
            })?;
        let u64_expr = |kind| HirExpr::new(kind, HirType::U64, span);
        let literal =
            |value: usize| u64_expr(HirExprKind::Literal(Literal::Integer(value as i128, None)));
        let binary = |op, left: HirExpr, right: HirExpr| {
            u64_expr(HirExprKind::Binary {
                op,
                left: Box::new(left),
                right: Box::new(right),
            })
        };

        let mut stmts = Vec::new();
        // A dynamic extent is read from the receiver at run time. A temporary receiver is bound
        // first, so the reads and the index see one tensor.
        let object = if shape.iter().any(Option::is_none) && !crate::tensor_index::is_place(&object)
        {
            let owner = self.fresh_extent_temp();
            let ty = object.ty.clone();
            stmts.push(HirStmt::VarDecl {
                name: owner.clone(),
                ty: ty.clone(),
                init: Some(object),
                mutable: false,
                span,
            });
            HirExpr::new(HirExprKind::Variable(owner), ty, span)
        } else {
            object
        };
        let source = crate::extents::borrow(object.clone());
        let extent_of = |axis: usize| match shape[axis] {
            Some(value) => literal(value),
            None => crate::extents::extent_read(source.clone(), axis, span),
        };

        let read = if shape.len() > 1 {
            let name = format!("__flat_{}", self.flat_counter);
            self.flat_counter += 1;
            stmts.push(HirStmt::VarDecl {
                name: name.clone(),
                ty: HirType::U64,
                init: Some(position),
                mutable: false,
                span,
            });
            u64_expr(HirExprKind::Variable(name))
        } else {
            position
        };
        let mut axes = Vec::with_capacity(shape.len());
        for axis in 0..shape.len() {
            let behind = &shape[axis + 1..];
            let mut index = read.clone();
            if behind.iter().any(Option::is_none) {
                let stride = (axis + 1..shape.len())
                    .map(extent_of)
                    .reduce(|left, right| binary(BinaryOp::Multiply, left, right))
                    .unwrap_or_else(|| literal(1));
                index = binary(BinaryOp::Divide, index, stride);
            } else {
                let stride: usize = behind.iter().flatten().map(|&e| e.max(1)).product();
                if stride > 1 {
                    index = binary(BinaryOp::Divide, index, literal(stride));
                }
            }
            // The first axis is the whole tensor's bound, so it needs no modulo; a static
            // zero extent has no element to read, so it needs none either.
            if axis > 0 && shape[axis] != Some(0) {
                index = binary(BinaryOp::Modulo, index, extent_of(axis));
            }
            axes.push(HirTensorAxis::Position(index));
        }
        let index = HirExpr::new(
            HirExprKind::TensorIndex {
                object: Box::new(object),
                axes,
            },
            element.clone(),
            span,
        );
        if stmts.is_empty() {
            return Ok(index);
        }
        stmts.push(HirStmt::Expr(index));
        Ok(HirExpr::new(HirExprKind::Block { stmts }, element, span))
    }

    /// Build the `Chars` iterator `text.chars()` yields: a borrow of the receiver's UTF-8
    /// bytes paired with a byte cursor at zero.
    pub(crate) fn lower_chars_iterator(
        &mut self,
        receiver: HirExpr,
        span: shared_types::Span,
    ) -> Result<HirExpr, LoweringError> {
        let offset = text_field(CHARS_OFFSET_FIELD, zero_offset(span));
        Ok(text_iterator(CHARS_STRUCT, receiver, vec![offset], span))
    }

    /// Build the iterator `text.lines()` or `text.split(sep)` yields: a borrow of the
    /// receiver, the separator for `.split`, and a cursor at the first piece.
    fn lower_text_pieces(
        &mut self,
        receiver: HirExpr,
        method: &str,
        args: &[Expr],
        span: shared_types::Span,
    ) -> Result<HirExpr, LoweringError> {
        let start = text_field(TEXT_START_FIELD, zero_offset(span));
        if method == LINES_METHOD {
            return Ok(text_iterator(LINES_STRUCT, receiver, vec![start], span));
        }
        let [separator] = args else {
            return Err(LoweringError::Malformed {
                detail: "`.split` takes one separator argument".to_string(),
            });
        };
        let separator = self.lower_expr(separator, Some(&string_view()))?;
        let done = HirExpr::new(
            HirExprKind::Literal(Literal::Boolean(false)),
            HirType::Bool,
            span,
        );
        let fields = vec![
            text_field(SPLIT_SEPARATOR_FIELD, separator),
            start,
            text_field(SPLIT_DONE_FIELD, done),
        ];
        Ok(text_iterator(SPLIT_STRUCT, receiver, fields, span))
    }

    /// Lower `seq.slice(range)` on an array, `Vec`, or slice: the single range argument
    /// and the `&[T]` view it yields.
    fn lower_sequence_slice(
        &mut self,
        recv: &HirType,
        args: &[Expr],
    ) -> Result<(Vec<HirExpr>, HirType), LoweringError> {
        let element =
            sliceable_element(recv.referent()).ok_or_else(|| LoweringError::Malformed {
                detail: format!("`{}` cannot be sliced", recv),
            })?;
        let arg = args.first().ok_or_else(|| LoweringError::Malformed {
            detail: "`.slice` expects a range argument".to_string(),
        })?;
        let range = self.lower_slice_range(arg)?;
        let slice_ty = HirType::Reference {
            inner: Box::new(HirType::Slice(Box::new(element))),
            mutable: false,
        };
        Ok((vec![range], slice_ty))
    }

    /// Resolve a compiler-known intrinsic on a builtin (non-struct) receiver,
    /// returning the lowered arguments and the result type.
    pub(super) fn lower_builtin_method(
        &mut self,
        recv: &HirType,
        method: &str,
        type_args: &[ast_types::GenericArg],
        args: &[Expr],
    ) -> Result<(Vec<HirExpr>, HirType), LoweringError> {
        // String intrinsics auto-deref through `&string`, so match on the referent.
        match (recv.referent(), method) {
            (HirType::String, "len") => Ok((self.lower_args(args, &[])?, HirType::U64)),
            (HirType::String, "clone") => Ok((self.lower_args(args, &[])?, HirType::String)),
            // `.slice` indexes bytes and `.char_slice` codepoints, but both take one
            // range and yield the same borrowed `&string`; the index unit is a backend
            // concern, so the lowering is shared.
            (HirType::String, method @ ("slice" | "char_slice")) => {
                let arg = args.first().ok_or_else(|| LoweringError::Malformed {
                    detail: format!("string.{} expects a range argument", method),
                })?;
                let range = self.lower_slice_range(arg)?;
                let slice_ty = HirType::Reference {
                    inner: Box::new(HirType::String),
                    mutable: false,
                };
                Ok((vec![range], slice_ty))
            }
            // `string.parse::<T>()`: nullary, `Result<T, ParseError>` over the turbofish's
            // type, which the checker has already required to be parsable.
            (HirType::String, "parse") => {
                let [ast_types::GenericArg::Type(target)] = type_args else {
                    return Err(LoweringError::Malformed {
                        detail: "`.parse` expects one type argument".to_string(),
                    });
                };
                let target = self.resolve_type(target)?;
                let error = HirType::Enum(PARSE_ERROR_ENUM.to_string());
                let result = self.instantiate_generic_enum(
                    RESULT_ENUM,
                    &[crate::MonoArg::Type(target), crate::MonoArg::Type(error)],
                )?;
                Ok((self.lower_args(args, &[])?, HirType::Enum(result)))
            }
            // The prelude-private decode step behind `Chars::next`. The semantic pass has
            // already refused it to every module but the prelude's own.
            (HirType::String, CHAR_AT_METHOD) => {
                let args = self.lower_args(args, &[HirType::U64])?;
                Ok((args, HirType::Char))
            }
            (HirType::Array { .. } | HirType::Slice(_), "len") => {
                Ok((self.lower_args(args, &[])?, HirType::U64))
            }
            // `float.is_nan()`: nullary, `bool`. A value receiver only, matching the
            // integer intrinsics below.
            (_, "is_nan") if is_float(recv) => Ok((self.lower_args(args, &[])?, HirType::Bool)),
            // The checker has already refused an unsigned receiver.
            (_, "abs") if is_integer(recv) => Ok((self.lower_args(args, &[])?, recv.clone())),
            (
                _,
                "wrapping_add" | "wrapping_sub" | "wrapping_mul" | "saturating_add"
                | "saturating_sub" | "saturating_mul" | "shr",
            ) if is_integer(recv) => {
                let args = self.lower_args(args, std::slice::from_ref(recv))?;
                Ok((args, recv.clone()))
            }
            // `float.to_checked::<T>()`: nullary, `Option<T>` over the turbofish's integer
            // type, which the checker has already required.
            (_, "to_checked") if is_float(recv) => {
                let [ast_types::GenericArg::Type(target)] = type_args else {
                    return Err(LoweringError::Malformed {
                        detail: "`.to_checked` expects one type argument".to_string(),
                    });
                };
                let target = self.resolve_type(target)?;
                let result = self.option_of(target)?;
                Ok((self.lower_args(args, &[])?, result))
            }
            (_, "checked_add" | "checked_sub" | "checked_mul") if is_integer(recv) => {
                let args = self.lower_args(args, std::slice::from_ref(recv))?;
                let result = self.option_of(recv.clone())?;
                Ok((args, result))
            }
            // `tensor.clone()`: nullary, and the same tensor type as the receiver.
            // Auto-derefs `&Tensor<T, S>`, so the result is the referent, not the borrow.
            (tensor @ HirType::Tensor { .. }, CLONE_METHOD) => {
                let cloned = tensor.clone();
                Ok((self.lower_args(args, &[])?, cloned))
            }
            // `tensor.grad()`: a shared borrow of the receiver's gradient, typed like the
            // receiver's tensor, owned or borrowed.
            (tensor @ HirType::Tensor { .. }, GRAD_METHOD) => {
                let view = HirType::Reference {
                    inner: Box::new(tensor.clone()),
                    mutable: false,
                };
                Ok((self.lower_args(args, &[])?, view))
            }
            // `tensor.hessian()`: a shared borrow of the receiver's second derivative,
            // shaped like the receiver twice over.
            (HirType::Tensor { element, shape, .. }, HESSIAN_METHOD) => {
                let hessian = HirType::Tensor {
                    element: element.clone(),
                    shape: shape.iter().chain(shape).copied().collect(),
                    names: AxisNames::default(),
                };
                let view = HirType::Reference {
                    inner: Box::new(hessian),
                    mutable: false,
                };
                Ok((self.lower_args(args, &[])?, view))
            }
            (HirType::Tensor { .. }, ZERO_GRAD_METHOD) => {
                Ok((self.lower_args(args, &[])?, HirType::Void))
            }
            // `tensor.to(device)`: one `Device` argument, and the receiver's own type
            // back. A borrow cannot be consumed, so this matches `recv` rather than the
            // referent, exactly as the type checker does.
            (HirType::Tensor { .. }, TENSOR_TO_METHOD)
                if !matches!(recv, HirType::Reference { .. }) =>
            {
                let device = HirType::Enum(DEVICE_TYPE_NAME.to_string());
                self.transfers = true;
                Ok((self.lower_args(args, &[device])?, recv.clone()))
            }
            _ => Err(LoweringError::UnresolvedCall {
                target: format!("{}.{}", recv, method),
            }),
        }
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
            out.push(self.lower_expr(&borrow_self_arg(arg, mutable), params.get(i))?);
        }
        Ok(out)
    }
}

/// A bare `self` that a reference parameter takes, `mutable` as the parameter is, written
/// as the reborrow the checker reads it as; any other argument unchanged. The checker
/// refuses one in a method that consumes its receiver, so `self` here is a borrow.
fn borrow_self_arg(arg: &Expr, mutable: Option<bool>) -> Cow<'_, Expr> {
    match (arg, mutable) {
        (Expr::Identifier(ident), Some(mutable)) if ident.name == "self" => {
            Cow::Owned(Expr::Reference {
                operand: Box::new(arg.clone()),
                mutable,
                span: arg.span(),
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

#[cfg(test)]
mod tests {
    use super::{text_field, text_iterator, zero_offset};
    use neuro_hir::{HirExpr, HirExprKind, HirType};
    use shared_types::{Literal, Span};

    /// An owned receiver is borrowed into `source`, which comes first, and the other
    /// fields follow in the order given.
    #[test]
    fn a_text_iterator_borrows_an_owned_receiver_first() {
        let span = Span::new(0, 3);
        let text = HirExpr::new(
            HirExprKind::Literal(Literal::String("a,b".to_string())),
            HirType::String,
            span,
        );
        let built = text_iterator(
            "Lines",
            text,
            vec![text_field("start", zero_offset(span))],
            span,
        );
        assert_eq!(built.ty, HirType::Struct("Lines".to_string()));
        let HirExprKind::StructLiteral { name, fields, .. } = &built.kind else {
            panic!("expected a struct literal, got {built:?}");
        };
        assert_eq!(name, "Lines");
        let names: Vec<&str> = fields.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, ["source", "start"]);
        assert!(matches!(
            fields[0].value.kind,
            HirExprKind::Reference { mutable: false, .. }
        ));
    }
}
