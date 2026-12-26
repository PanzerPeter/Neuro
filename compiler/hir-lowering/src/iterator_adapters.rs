//! `.map(f)`, `.filter(p)`, `.enumerate()` and `.step(n)` called on an `Iterator` value.
//!
//! Each call becomes a literal of the prelude adapter it names, holding the receiver and
//! the function, so no backend learns the adapters exist:
//!
//! ```text
//! it.map(f)       =>  Map<I, A, B> { inner: it, f: f }
//! it.filter(p)    =>  Filter<I, A> { inner: it, keep: p }
//! it.enumerate()  =>  Enumerate<I, A> { inner: it, position: 0 }
//! it.step(n)      =>  { val i = it; val s = n; if !(s != 0) { panic(..) }
//!                       StepBy<I, A> { inner: i, stride: s, started: false } }
//! ```
//!
//! `A` is what the receiver's `next` yields, and `B` what `f` returns. The checker has
//! already refused every call this cannot build.

use ast_types::{BinaryOp, Expr};
use neuro_hir::{HirExpr, HirExprKind, HirFieldInit, HirStmt, HirType};
use shared_types::{Literal, Span};

use crate::closures::ClosureHint;
use crate::extents::{guard, panic_text};
use crate::{Lowerer, LoweringError, MonoArg};

const MAP_METHOD: &str = "map";
const FILTER_METHOD: &str = "filter";
const ENUMERATE_METHOD: &str = "enumerate";
const STEP_METHOD: &str = "step";
const MAP_STRUCT: &str = "Map";
const FILTER_STRUCT: &str = "Filter";
const ENUMERATE_STRUCT: &str = "Enumerate";
const STEP_BY_STRUCT: &str = "StepBy";
/// The field every adapter keeps the iterator it wraps in.
const INNER_FIELD: &str = "inner";
const MAP_FUNCTION_FIELD: &str = "f";
const FILTER_PREDICATE_FIELD: &str = "keep";
const ENUMERATE_POSITION_FIELD: &str = "position";
const STEP_STRIDE_FIELD: &str = "stride";
const STEP_STARTED_FIELD: &str = "started";
/// The message a run-time stride below one panics with, the range form's.
pub(crate) const STEP_NOT_POSITIVE: &str = "range step must be positive";

/// Whether `method` names one of the adapters an `Iterator` value is given.
pub(crate) fn is_iterator_adapter(method: &str) -> bool {
    matches!(
        method,
        MAP_METHOD | FILTER_METHOD | ENUMERATE_METHOD | STEP_METHOD
    )
}

impl Lowerer {
    /// Lower `receiver.method(args)` to the adapter literal wrapping `receiver`.
    pub(crate) fn lower_iterator_adapter(
        &mut self,
        receiver: HirExpr,
        method: &str,
        args: &[Expr],
        span: Span,
    ) -> Result<HirExpr, LoweringError> {
        let item = self.protocol_item_type(&receiver.ty)?;
        if method == STEP_METHOD {
            return self.lower_step_by(receiver, item, args, span);
        }
        let iterator = MonoArg::Type(receiver.ty.clone());
        let (base, type_args, field) = match method {
            ENUMERATE_METHOD => {
                let zero = HirExpr::new(
                    HirExprKind::Literal(Literal::Integer(0, None)),
                    HirType::U64,
                    span,
                );
                let args = vec![iterator, MonoArg::Type(item)];
                (ENUMERATE_STRUCT, args, (ENUMERATE_POSITION_FIELD, zero))
            }
            FILTER_METHOD => {
                let borrowed = HirType::Reference {
                    inner: Box::new(item.clone()),
                    mutable: false,
                };
                let keep = self.adapter_function(args, borrowed, Some(HirType::Bool))?;
                let args = vec![iterator, MonoArg::Type(item)];
                (FILTER_STRUCT, args, (FILTER_PREDICATE_FIELD, keep))
            }
            _ => {
                let f = self.adapter_function(args, item.clone(), None)?;
                let HirType::Function { ret, .. } = &f.ty else {
                    return Err(LoweringError::Malformed {
                        detail: "`.map()` on an iterator is not given a function".to_string(),
                    });
                };
                let args = vec![
                    iterator,
                    MonoArg::Type(item),
                    MonoArg::Type((**ret).clone()),
                ];
                (MAP_STRUCT, args, (MAP_FUNCTION_FIELD, f))
            }
        };
        let name = self.instantiate_generic_struct(base, &type_args)?;
        let fields = [(INNER_FIELD, receiver), field]
            .into_iter()
            .map(|(field, value)| HirFieldInit {
                name: field.to_string(),
                value: Box::new(value),
                span,
            })
            .collect();
        Ok(HirExpr::new(
            HirExprKind::StructLiteral {
                name: name.clone(),
                fields,
                base: None,
            },
            HirType::Struct(name),
            span,
        ))
    }

    /// `it.step(n)`: the receiver and the stride held in source order, the stride checked
    /// where the call is, then the `StepBy` literal over both.
    fn lower_step_by(
        &mut self,
        receiver: HirExpr,
        item: HirType,
        args: &[Expr],
        span: Span,
    ) -> Result<HirExpr, LoweringError> {
        let [stride] = args else {
            return Err(LoweringError::Malformed {
                detail: "`.step()` on an iterator takes one stride".to_string(),
            });
        };
        let iterator = MonoArg::Type(receiver.ty.clone());
        let (hold_inner, inner) = self.hold_loop_source(receiver);
        let stride = self.lower_expr(stride, Some(&HirType::U64))?;
        let (hold_stride, stride) = self.hold_loop_source(stride);
        let zero = HirExpr::new(
            HirExprKind::Literal(Literal::Integer(0, None)),
            HirType::U64,
            span,
        );
        let positive = HirExpr::new(
            HirExprKind::Binary {
                op: BinaryOp::NotEqual,
                left: Box::new(stride.clone()),
                right: Box::new(zero),
            },
            HirType::Bool,
            span,
        );
        let check = guard(positive, panic_text(STEP_NOT_POSITIVE, span), span);
        let name =
            self.instantiate_generic_struct(STEP_BY_STRUCT, &[iterator, MonoArg::Type(item)])?;
        let started = HirExpr::new(
            HirExprKind::Literal(Literal::Boolean(false)),
            HirType::Bool,
            span,
        );
        let fields = [
            (INNER_FIELD, inner),
            (STEP_STRIDE_FIELD, stride),
            (STEP_STARTED_FIELD, started),
        ]
        .into_iter()
        .map(|(field, value)| HirFieldInit {
            name: field.to_string(),
            value: Box::new(value),
            span,
        })
        .collect();
        let literal = HirExpr::new(
            HirExprKind::StructLiteral {
                name: name.clone(),
                fields,
                base: None,
            },
            HirType::Struct(name.clone()),
            span,
        );
        Ok(HirExpr::new(
            HirExprKind::Block {
                stmts: vec![hold_inner, hold_stride, check, HirStmt::Expr(literal)],
            },
            HirType::Struct(name),
            span,
        ))
    }

    /// The one function argument of `.map` / `.filter`, typed by the element it is handed.
    fn adapter_function(
        &mut self,
        args: &[Expr],
        param: HirType,
        ret: Option<HirType>,
    ) -> Result<HirExpr, LoweringError> {
        let [arg] = args else {
            return Err(LoweringError::Malformed {
                detail: "an iterator adapter takes one function".to_string(),
            });
        };
        let hint = ClosureHint {
            params: vec![Some(param)],
            ret,
        };
        self.lower_function_arg(arg, &hint)
    }
}
