//! Counted loops on the tape: a `for` over a range, over the elements of a sequence, and a
//! traversal written out as the loop it is.

use ast_types::BinaryOp;
use neuro_hir::{
    AxisNames, HirCollectionKind, HirExpr, HirExprKind, HirPlace, HirStmt, HirTensorApply,
    HirTensorAxis, HirType, MapView,
};
use shared_types::{Literal, Span};

use crate::LoweringError;
use crate::autodiff::emit;
use crate::autodiff::tape::borrows::{is_mutable_borrow, lent};
use crate::autodiff::tape::calls::{KEY_AT, SLOT_COUNT, SLOT_LIVE, VALUE_AT, builtin_call};
use crate::autodiff::tape::positions::{integer_leaf, integer_min};
use crate::autodiff::tape::{ForRange, Leaf, Linearizer, Op};
use crate::extents::{guard, panic_text};
use crate::iterator_adapters::STEP_NOT_POSITIVE;

use super::{Looped, bind};

impl<'f> Linearizer<'f> {
    /// `for x in items { body }` over an array, a slice, a `Vec`, a map or a tensor's first
    /// axis, as the counted loop reading element `i` that it is. The sequence and its length
    /// are read once, before the first iteration, as the primal reads them.
    pub(super) fn for_each(&mut self, stmt: &HirStmt) -> Result<(), LoweringError> {
        match stmt {
            HirStmt::ForEach { iterable, span, .. } if is_mutable_borrow(&iterable.ty) => {
                let borrow = self.held(iterable)?;
                self.through(&borrow, *span, &|this, place| {
                    this.for_each_in(stmt, Some(place)).map(|()| None)
                })
                .map(drop)
            }
            _ => self.for_each_in(stmt, None),
        }
    }

    /// [`Self::for_each`] over the sequence at `walked`, whose elements the body may write.
    fn for_each_in(
        &mut self,
        stmt: &HirStmt,
        walked: Option<&HirExpr>,
    ) -> Result<(), LoweringError> {
        let HirStmt::ForEach {
            label,
            index,
            iterator,
            iterable,
            view,
            reversed,
            body,
            span,
        } = stmt
        else {
            return Err(self.malformed("a loop over a sequence that is not one"));
        };
        let span = *span;
        let items = self.leaf(walked.unwrap_or(iterable))?;
        let elements = match items.value_ty() {
            HirType::Array { .. } => true,
            HirType::Tensor { shape, .. } => shape.len() == 1,
            HirType::Collection { kind, .. } => *kind == HirCollectionKind::Vec,
            _ => false,
        };
        if walked.is_some() && !elements {
            return Err(self.refuse(
                "a `for` loop over the `&mut` of a map or of a tensor's rows",
                span,
            ));
        }
        let (name, position) = (self.hidden(), self.hidden());
        let variable = |name: &str, ty: &HirType| {
            HirExpr::new(HirExprKind::Variable(name.to_string()), ty.clone(), span)
        };
        let held = variable(&name, items.ty());
        let at = variable(&position, &HirType::U64);
        let mut index = index.as_deref();
        let (mut looped, count) = match items.value_ty() {
            HirType::Tensor { .. } => {
                let Some((mut row, count)) = tensor_row(&held, &at) else {
                    return Err(self.refuse("a `for` loop over a tensor of dynamic shape", span));
                };
                if let Some(place) = walked {
                    row = walked_element(row, place);
                }
                (vec![bind(iterator, row)], extent(count, span))
            }
            HirType::Collection {
                kind: kind @ (HirCollectionKind::HashMap | HirCollectionKind::BTreeMap),
                args,
            } => {
                let [key, value] = args.as_slice() else {
                    return Err(self.malformed("a map without a key and a value type"));
                };
                let lent = |method: &str, ty: &HirType| {
                    let ty = HirType::Reference {
                        inner: Box::new(ty.clone()),
                        mutable: false,
                    };
                    builtin_call(held.clone(), method, vec![at.clone()], &ty, span)
                };
                let entry = match view {
                    Some(MapView::Keys) => lent(KEY_AT, key),
                    Some(MapView::Values) => lent(VALUE_AT, value),
                    None => {
                        let mut elements = vec![lent(KEY_AT, key), lent(VALUE_AT, value)];
                        if !matches!(iterable.ty, HirType::Reference { .. }) {
                            for (element, ty) in elements.iter_mut().zip([key, value]) {
                                let operand = Box::new(element.clone());
                                *element =
                                    HirExpr::new(HirExprKind::Deref { operand }, ty.clone(), span);
                            }
                        }
                        let ty = elements.iter().map(|element| element.ty.clone()).collect();
                        let kind = HirExprKind::TupleLiteral { elements };
                        HirExpr::new(kind, HirType::Tuple(ty), span)
                    }
                };
                let mut looped = Vec::new();
                // A hashed map's entries lie anywhere among its slots.
                if *kind == HirCollectionKind::HashMap {
                    let live = vec![at.clone()];
                    looped.push(HirStmt::If {
                        condition: builtin_call(
                            held.clone(),
                            SLOT_LIVE,
                            live,
                            &HirType::Bool,
                            span,
                        ),
                        then_block: Vec::new(),
                        else_if_blocks: Vec::new(),
                        else_block: Some(vec![HirStmt::Continue { label: None, span }]),
                        span,
                    });
                }
                // The position counts entries, not slots.
                if let Some(index) = index.take() {
                    let entries = self.hidden();
                    self.declare(&entries, integer_leaf(0, &HirType::U64, span));
                    let seen = variable(&entries, &HirType::U64);
                    looped.push(bind(index, seen.clone()));
                    let one = HirExprKind::Literal(Literal::Integer(1, None));
                    let next = HirExprKind::Binary {
                        op: BinaryOp::Add,
                        left: Box::new(seen),
                        right: Box::new(HirExpr::new(one, HirType::U64, span)),
                    };
                    looped.push(HirStmt::Assign {
                        place: HirPlace::Var {
                            name: entries,
                            ty: HirType::U64,
                        },
                        value: HirExpr::new(next, HirType::U64, span),
                        span,
                    });
                }
                looped.push(bind(iterator, entry));
                let count = builtin_call(held.clone(), SLOT_COUNT, Vec::new(), &HirType::U64, span);
                (looped, count)
            }
            ty => {
                let element = match ty {
                    HirType::Array { element, .. } | HirType::Slice(element) => Some(&**element),
                    HirType::Collection {
                        kind: HirCollectionKind::Vec,
                        args,
                    } => args.first(),
                    _ => None,
                };
                let Some(element) = element else {
                    return Err(self.malformed("a loop over a value that holds no elements"));
                };
                let kind = HirExprKind::Index {
                    object: Box::new(held.clone()),
                    index: Box::new(at),
                };
                let mut read = HirExpr::new(kind, element.clone(), span);
                if let Some(place) = walked {
                    read = walked_element(read, place);
                }
                let count = builtin_call(held.clone(), "len", Vec::new(), &HirType::U64, span);
                (vec![bind(iterator, read)], count)
            }
        };
        looped.extend_from_slice(body);
        self.declare(&name, items);
        self.for_range(
            ForRange {
                label: label.as_deref(),
                index,
                iterator: &position,
                start: &extent(0, span),
                end: &count,
                inclusive: false,
                reversed: *reversed,
                step: None,
            },
            &looped,
            span,
        )
    }

    /// A traversal the reverse pass cannot give one call per element, as the loop over the
    /// elements it is, in the row-major order the backend walks: `acc = f(acc, x[i])` for a
    /// `.reduce`, `out[i] = f(x[i])` for a `.map`, `out[i] = f(x[i], y[i])` for a `.zip`.
    pub(in crate::autodiff::tape) fn walk(
        &mut self,
        kind: HirTensorApply,
        callee: Leaf,
        object: Leaf,
        operand: Option<Leaf>,
        expr: &HirExpr,
    ) -> Result<Leaf, LoweringError> {
        let span = expr.span;
        let variable = |name: &str, ty: &HirType| {
            HirExpr::new(HirExprKind::Variable(name.to_string()), ty.clone(), span)
        };
        let position = self.hidden();
        let at = HirTensorAxis::Flat(variable(&position, &HirType::U64));
        let count = emit::element_count(&object, span);
        let function = variable(&self.hidden(), callee.ty());
        let mut args = Vec::with_capacity(2);
        let (result, elements) = match (kind, operand) {
            (HirTensorApply::Reduce, Some(init)) => {
                let result = variable(&self.hidden(), &expr.ty);
                self.declare_hidden(&result, init);
                args.push(result.clone());
                (result, vec![object])
            }
            (HirTensorApply::Reduce, None) => {
                return Err(self.malformed("a `.reduce` with no seed"));
            }
            (_, operand) => {
                let zero = emit::zero(emit::element_type(&expr.ty), span)?;
                let zero = emit::filled(&expr.ty, &object, zero, span);
                let filled = self.push(&expr.ty, span, Op::Constant(zero));
                let result = variable(&self.hidden(), &expr.ty);
                self.declare_hidden(&result, filled);
                (result, std::iter::once(object).chain(operand).collect())
            }
        };
        for tensor in elements {
            let HirType::Tensor { element, .. } = tensor.value_ty().clone() else {
                return Err(self.malformed("a traversal over a non-tensor"));
            };
            let held = variable(&self.hidden(), tensor.ty());
            self.declare_hidden(&held, tensor);
            let read = HirExprKind::TensorIndex {
                object: Box::new(held),
                axes: vec![at.clone()],
            };
            args.push(HirExpr::new(read, *element, span));
        }
        let HirType::Function { ret, .. } = callee.ty().clone() else {
            return Err(self.malformed("a traversal of a value that is no function"));
        };
        self.declare_hidden(&function, callee);
        let call = HirExprKind::Call {
            callee: Box::new(function),
            args,
        };
        let HirExprKind::Variable(name) = &result.kind else {
            return Err(self.malformed("a traversal's result has no name"));
        };
        let place = match kind {
            HirTensorApply::Reduce => HirPlace::Var {
                name: name.clone(),
                ty: expr.ty.clone(),
            },
            _ => HirPlace::TensorIndex {
                object: Box::new(result.clone()),
                axes: vec![at],
                ty: (*ret).clone(),
            },
        };
        let step = HirStmt::Assign {
            place,
            value: HirExpr::new(call, *ret, span),
            span,
        };
        self.for_range(
            ForRange {
                label: None,
                index: None,
                iterator: &position,
                start: &extent(0, span),
                end: &count,
                inclusive: false,
                reversed: false,
                step: None,
            },
            &[step],
            span,
        )?;
        self.leaf(&result)
    }

    fn declare_hidden(&mut self, binding: &HirExpr, leaf: Leaf) {
        if let HirExprKind::Variable(name) = &binding.kind {
            self.declare(name, leaf);
        }
    }

    /// `for iterator in start..end { body }` as the counted `while` it is. The bounds are
    /// read once, as the primal reads them. The counter never steps past `end`, so an
    /// inclusive range that ends at its type's maximum stops on a flag instead, and a
    /// reversed one counts up and mirrors the counter onto the binding, as the backend does.
    /// A `.step(n)` head also stops on the flag, because a stride can carry the counter
    /// past the type's maximum on either kind of range.
    pub(in crate::autodiff::tape) fn for_range(
        &mut self,
        head: ForRange<'_>,
        body: &[HirStmt],
        span: Span,
    ) -> Result<(), LoweringError> {
        let ty = &head.start.ty;
        let var = |name: &str, ty: &HirType| {
            HirExpr::new(HirExprKind::Variable(name.to_string()), ty.clone(), span)
        };
        let literal = |value: Literal, ty: &HirType| {
            HirExpr::new(HirExprKind::Literal(value), ty.clone(), span)
        };
        let one = |ty: &HirType| literal(Literal::Integer(1, None), ty);
        let binary = |op: BinaryOp, left: HirExpr, right: HirExpr, ty: &HirType| {
            HirExpr::new(
                HirExprKind::Binary {
                    op,
                    left: Box::new(left),
                    right: Box::new(right),
                },
                ty.clone(),
                span,
            )
        };
        let declare = |name: &str, init: HirExpr, mutable: bool| HirStmt::VarDecl {
            name: name.to_string(),
            ty: init.ty.clone(),
            init: Some(init),
            mutable,
            span,
        };
        let assign = |name: &str, value: HirExpr| HirStmt::Assign {
            place: HirPlace::Var {
                name: name.to_string(),
                ty: value.ty.clone(),
            },
            value,
            span,
        };

        let (low, high, counter) = (self.hidden(), self.hidden(), self.hidden());
        self.stmt(&declare(&low, head.start.clone(), false))?;
        self.stmt(&declare(&high, head.end.clone(), false))?;
        let mut stride = None;
        if let Some(step) = head.step {
            let name = self.hidden();
            self.stmt(&declare(&name, step.clone(), false))?;
            if !matches!(step.kind, HirExprKind::Literal(_)) {
                let zero = literal(Literal::Integer(0, None), ty);
                let positive = binary(BinaryOp::Greater, var(&name, ty), zero, &HirType::Bool);
                self.stmt(&guard(
                    positive,
                    panic_text(STEP_NOT_POSITIVE, step.span),
                    step.span,
                ))?;
            }
            stride = Some(var(&name, ty));
        }
        self.stmt(&declare(&counter, var(&low, ty), true))?;
        let current = if head.reversed {
            let walked = binary(BinaryOp::Subtract, var(&counter, ty), var(&low, ty), ty);
            let top = if head.inclusive {
                var(&high, ty)
            } else {
                binary(BinaryOp::Subtract, var(&high, ty), one(ty), ty)
            };
            binary(BinaryOp::Subtract, top, walked, ty)
        } else {
            var(&counter, ty)
        };
        let mut looped = vec![declare(head.iterator, current, false)];
        let mut position = None;
        if let Some(index) = head.index {
            let name = self.hidden();
            self.stmt(&declare(
                &name,
                literal(Literal::Integer(0, None), &HirType::U64),
                true,
            ))?;
            looped.push(declare(index, var(&name, &HirType::U64), false));
            position = Some(name);
        }
        looped.extend_from_slice(body);
        // Run after the body on every iteration, one a `continue` cut short included.
        let mut advances = Vec::new();
        if let Some(name) = &position {
            let next = binary(
                BinaryOp::Add,
                var(name, &HirType::U64),
                one(&HirType::U64),
                &HirType::U64,
            );
            advances.push(assign(name, next));
        }
        let step = assign(
            &counter,
            binary(BinaryOp::Add, var(&counter, ty), one(ty), ty),
        );
        let within = match head.inclusive {
            true => BinaryOp::LessEqual,
            false => BinaryOp::Less,
        };
        let when =
            |condition: HirExpr, then_block: Vec<HirStmt>, else_block: Vec<HirStmt>| HirStmt::If {
                condition,
                then_block,
                else_if_blocks: Vec::new(),
                else_block: Some(else_block),
                span,
            };
        let condition = if head.inclusive || stride.is_some() {
            let more = self.hidden();
            let nonempty = binary(within, var(&low, ty), var(&high, ty), &HirType::Bool);
            self.stmt(&declare(&more, nonempty, true))?;
            let stop = || assign(&more, literal(Literal::Boolean(false), &HirType::Bool));
            let advance = match stride {
                None => when(
                    binary(
                        BinaryOp::Less,
                        var(&counter, ty),
                        var(&high, ty),
                        &HirType::Bool,
                    ),
                    vec![step],
                    vec![stop()],
                ),
                // `counter + n` overflows where the range ends near the type's top, so the
                // test is `counter <= high - n`. That subtraction underflows when `high`
                // lies within `n` of the type's minimum, and there no second value exists
                // anyway, so it is formed only once `high` is known to clear that floor.
                Some(n) => {
                    let least = integer_min(ty)
                        .map(|min| literal(Literal::Integer(min, None), ty))
                        .ok_or_else(|| self.malformed("a stepped range over a non-integer"))?;
                    let floor = binary(BinaryOp::Add, least, n.clone(), ty);
                    let last_start = binary(BinaryOp::Subtract, var(&high, ty), n.clone(), ty);
                    let stride_fits = when(
                        binary(within, var(&counter, ty), last_start, &HirType::Bool),
                        vec![assign(
                            &counter,
                            binary(BinaryOp::Add, var(&counter, ty), n, ty),
                        )],
                        vec![stop()],
                    );
                    when(
                        binary(
                            BinaryOp::GreaterEqual,
                            var(&high, ty),
                            floor,
                            &HirType::Bool,
                        ),
                        vec![stride_fits],
                        vec![stop()],
                    )
                }
            };
            advances.push(advance);
            var(&more, &HirType::Bool)
        } else {
            advances.push(step);
            binary(
                BinaryOp::Less,
                var(&counter, ty),
                var(&high, ty),
                &HirType::Bool,
            )
        };
        self.looped(&Looped {
            label: head.label,
            condition: Some(&condition),
            body: &looped,
            advance: &advances,
            span,
        })
        .map(drop)
    }
}

/// A `&mut` of `element`, read in the binding at `place` itself, so that a write reaches it.
fn walked_element(mut element: HirExpr, place: &HirExpr) -> HirExpr {
    if let HirExprKind::Index { object, .. } | HirExprKind::TensorIndex { object, .. } =
        &mut element.kind
    {
        **object = place.clone();
    }
    lent(element)
}

fn extent(value: usize, span: Span) -> HirExpr {
    let kind = HirExprKind::Literal(Literal::Integer(value as i128, None));
    HirExpr::new(kind, HirType::U64, span)
}

/// Element or row `at` of the tensor `held` names along its first axis, and how many there
/// are. `None` when an extent is not known.
fn tensor_row(held: &HirExpr, at: &HirExpr) -> Option<(HirExpr, usize)> {
    let HirType::Tensor {
        element,
        shape,
        names,
    } = held.ty.referent()
    else {
        return None;
    };
    let (count, rest) = shape.split_first()?;
    let mut axes = vec![HirTensorAxis::Position(at.clone())];
    for extent in rest {
        axes.push(HirTensorAxis::Range {
            start: 0,
            end: (*extent)?,
            reversed: false,
            step: 1,
        });
    }
    let ty = match rest {
        [] => (**element).clone(),
        _ => HirType::Tensor {
            element: element.clone(),
            shape: rest.to_vec(),
            names: AxisNames(names.0.iter().skip(1).cloned().collect()),
        },
    };
    let object = Box::new(held.clone());
    let row = HirExprKind::TensorIndex { object, axes };
    Some((HirExpr::new(row, ty, held.span), (*count)?))
}
