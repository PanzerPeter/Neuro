//! Statements and control flow on the tape: a statement list, an `if` chain forked into
//! one tape per arm, and every loop as one [`Loop`] with the slots its body reassigns.

use std::collections::HashMap;

use ast_types::{BinaryOp, UnaryOp};
use neuro_hir::{
    AxisNames, HirCollectionKind, HirExpr, HirExprKind, HirPlace, HirStmt, HirTarget,
    HirTensorApply, HirTensorAxis, HirType, MapView,
};
use shared_types::{Literal, Span};

use crate::LoweringError;
use crate::autodiff::emit;
use crate::extents::{guard, panic_text};
use crate::iterator_adapters::STEP_NOT_POSITIVE;

use super::borrows::{UNKNOWN_BORROW, is_mutable_borrow, lent};
use super::calls::{KEY_AT, SLOT_COUNT, SLOT_LIVE, VALUE_AT, builtin_call};
use super::exits::{Frame, FrameKind};
use super::leaf::{is_arithmetic, local_root};
use super::positions::{
    bool_leaf, describe_stmt, integer_leaf, integer_min, is_float_valued, known_bool, stmt_span,
};
use super::{
    ArmBody, ENTRY_PREFIX, ForRange, HIDDEN_PREFIX, KERNEL_CALL, Leaf, Linearizer, Loop, Node, Op,
};

/// `loop { C; if !t { break }; B }` split into `C`, `t` and `B`. Any other `loop` is `None`.
pub(super) fn guarded_loop(body: &[HirStmt]) -> Option<(&[HirStmt], &HirExpr, &[HirStmt])> {
    let exit = body.iter().position(is_loop_exit)?;
    let HirStmt::If { condition, .. } = &body[exit] else {
        return None;
    };
    let HirExprKind::Unary { operand: test, .. } = &condition.kind else {
        return None;
    };
    Some((&body[..exit], test, &body[exit + 1..]))
}

/// `if !t { break }`, with no label, value or other arm.
pub(super) fn is_loop_exit(stmt: &HirStmt) -> bool {
    let HirStmt::If {
        condition,
        then_block,
        else_if_blocks,
        else_block: None,
        ..
    } = stmt
    else {
        return false;
    };
    matches!(
        condition.kind,
        HirExprKind::Unary {
            op: UnaryOp::Not,
            ..
        }
    ) && else_if_blocks.is_empty()
        && matches!(
            then_block.as_slice(),
            [HirStmt::Break {
                label: None,
                value: None,
                ..
            }]
        )
}

/// A loop, whatever it was written as. `advance` runs after the body on every iteration, a
/// `continue` included, and `condition` is `None` for a `loop`.
struct Looped<'a> {
    label: Option<&'a str>,
    condition: Option<&'a HirExpr>,
    body: &'a [HirStmt],
    advance: &'a [HirStmt],
    span: Span,
}

/// The prefix of the name of a loop's records. No user name contains `__`.
const STACK_PREFIX: &str = "__ad_s";

impl<'f> Linearizer<'f> {
    pub(super) fn stmt(&mut self, stmt: &HirStmt) -> Result<(), LoweringError> {
        match stmt {
            HirStmt::VarDecl {
                name,
                init: Some(init),
                ..
            }
            | HirStmt::Const {
                name, value: init, ..
            } => {
                let leaf = match is_mutable_borrow(&init.ty) {
                    true => match self.lend(init)? {
                        Some(place) => Leaf::Const(lent(place)),
                        None => return Err(self.refuse(UNKNOWN_BORROW, init.span)),
                    },
                    false => self.leaf(init)?,
                };
                self.declare(name, leaf);
                Ok(())
            }
            HirStmt::VarDecl {
                name, init: None, ..
            } => {
                self.declare(name, Leaf::Unset);
                Ok(())
            }
            HirStmt::Assign { value, span, .. } if is_mutable_borrow(&value.ty) => {
                Err(self.refuse(UNKNOWN_BORROW, *span))
            }
            HirStmt::Assign { place, value, span } if self.filled(place).is_some() => {
                self.fill_element(place, value, *span)
            }
            HirStmt::Assign { place, value, span } if self.is_local(place, *span) => {
                let leaf = self.leaf(value)?;
                self.write(&place.to_expr(*span), leaf, *span)
            }
            HirStmt::TensorCompoundAssign {
                place,
                op,
                value,
                ty,
                span,
            } if (is_arithmetic(*op) || !is_float_valued(ty)) && self.is_local(place, *span) => {
                let target = place.to_expr(*span);
                let left = self.leaf(&target)?;
                let right = self.leaf(value)?;
                self.known_extents(&[&left, &right], *span)?;
                let op = Op::Binary {
                    op: *op,
                    left,
                    right,
                };
                let leaf = self.push(ty, *span, op);
                self.write(&target, leaf, *span)
            }
            HirStmt::If {
                condition,
                then_block,
                else_if_blocks,
                else_block,
                span,
            } => self
                .if_chain(
                    condition,
                    then_block,
                    else_if_blocks,
                    else_block.as_deref(),
                    false,
                    *span,
                )
                .map(drop),
            HirStmt::While {
                label,
                condition,
                body,
                span,
            } => self
                .looped(&Looped {
                    label: label.as_deref(),
                    condition: Some(condition),
                    body,
                    advance: &[],
                    span: *span,
                })
                .map(drop),
            HirStmt::ForRange {
                label,
                index,
                iterator,
                start,
                end,
                inclusive,
                reversed,
                step,
                body,
                span,
            } => self.for_range(
                ForRange {
                    label: label.as_deref(),
                    index: index.as_deref(),
                    iterator,
                    start,
                    end,
                    inclusive: *inclusive,
                    reversed: *reversed,
                    step: step.as_deref(),
                },
                body,
                *span,
            ),
            HirStmt::ForEach { .. } => self.for_each(stmt),
            HirStmt::Return { value, span } => {
                let value = value.as_ref().map(|value| self.leaf(value)).transpose()?;
                self.return_from(value, *span);
                Ok(())
            }
            HirStmt::Break { label, value, span } => {
                let value = value.as_ref().map(|value| self.leaf(value)).transpose()?;
                self.leave_loop(label.as_deref(), false, value, *span)
            }
            HirStmt::Continue { label, span } => {
                self.leave_loop(label.as_deref(), true, None, *span)
            }
            HirStmt::ValElse {
                scrutinee,
                test,
                bindings,
                else_binding,
                else_block,
                span,
            } => self.val_else(
                scrutinee,
                (test, bindings),
                else_binding.as_ref(),
                else_block,
                *span,
            ),
            HirStmt::Expr(expr) => self.effect(expr),
            other => Err(self.refuse(describe_stmt(other), stmt_span(other))),
        }
    }

    /// Whether `place` is a local binding of the body or a part of one, which is what an
    /// assignment may write: a parameter's value belongs to the caller.
    fn is_local(&self, place: &HirPlace, span: Span) -> bool {
        local_root(&place.to_expr(span)).is_some_and(|name| self.aliases.contains_key(name))
    }

    /// The tensor a generated loop fills whose element `place` is: a tape's own, or one of the
    /// derivative a second pass reads. No source can spell its name, and an element write to any other tensor is refused.
    fn filled(&self, place: &HirPlace) -> Option<Leaf> {
        let HirPlace::TensorIndex { object, .. } = place else {
            return None;
        };
        let HirExprKind::Variable(name) = &object.kind else {
            return None;
        };
        let generated = [HIDDEN_PREFIX, ENTRY_PREFIX, emit::TEMP_PREFIX]
            .iter()
            .any(|prefix| name.starts_with(prefix));
        self.aliases.get(name).filter(|_| generated).cloned()
    }

    /// `place = value`, or `place = place + v`, on an element of a tensor a generated loop
    /// fills.
    fn fill_element(
        &mut self,
        place: &HirPlace,
        value: &HirExpr,
        span: Span,
    ) -> Result<(), LoweringError> {
        let (
            Some(object),
            HirPlace::TensorIndex {
                object: written,
                axes,
                ..
            },
        ) = (self.filled(place), place)
        else {
            return Err(self.malformed("a filled tensor with no name"));
        };
        let (value, add) = match &value.kind {
            HirExprKind::Binary {
                op: BinaryOp::Add,
                left,
                right,
            } if matches!(&left.kind, HirExprKind::TensorIndex { object, axes: read }
                if object.kind == written.kind && read == axes) =>
            {
                (&**right, true)
            }
            _ => (value, false),
        };
        let at = self.spot(axes)?;
        let value = self.leaf(value)?;
        let ty = object.ty().clone();
        let op = Op::Write {
            object,
            at,
            value: Box::new(value),
            add,
            replaces: false,
        };
        let leaf = self.push(&ty, span, op);
        self.write(written, leaf, span)
    }

    /// An expression in statement position, its value dropped.
    pub(super) fn effect(&mut self, expr: &HirExpr) -> Result<(), LoweringError> {
        match &expr.kind {
            HirExprKind::If {
                condition,
                then_block,
                else_if_blocks,
                else_block,
            } => self
                .if_chain(
                    condition,
                    then_block,
                    else_if_blocks,
                    else_block.as_deref(),
                    false,
                    expr.span,
                )
                .map(drop),
            HirExprKind::Block { stmts } => self.block_value(stmts, false).map(drop),
            HirExprKind::Match { scrutinee, arms } => self
                .match_value(scrutinee, arms, false, expr.span)
                .map(drop),
            HirExprKind::Loop { label, body } => {
                self.loop_value(label.as_deref(), body, expr.span).map(drop)
            }
            _ if self.calls_a_kernel(expr) => Err(self.refuse(KERNEL_CALL, expr.span)),
            HirExprKind::Call { .. } => self.leaf(expr).map(drop),
            // The arity check an array pattern leaves behind, which has been made.
            HirExprKind::ArrayRest { .. } => Ok(()),
            _ => Err(self.refuse(describe_stmt(&HirStmt::Expr(expr.clone())), expr.span)),
        }
    }

    /// `loop { body }` and the value its `break`s carry.
    pub(super) fn loop_value(
        &mut self,
        label: Option<&str>,
        body: &[HirStmt],
        span: Span,
    ) -> Result<Leaf, LoweringError> {
        if let Some((prelude, test, body)) = guarded_loop(body) {
            return self.exit_tested_loop(label, prelude, test, body, span);
        }
        self.looped(&Looped {
            label,
            condition: None,
            body,
            advance: &[],
            span,
        })
    }

    /// Whether `expr` calls a `@kernel` function by name.
    fn calls_a_kernel(&self, expr: &HirExpr) -> bool {
        let HirExprKind::Call { callee, .. } = &expr.kind else {
            return false;
        };
        let HirExprKind::Variable(name) = &callee.kind else {
            return false;
        };
        self.functions
            .function(name)
            .is_some_and(|function| matches!(function.target, HirTarget::Kernel { .. }))
    }

    /// `if condition { then } else if ... else { otherwise }`, whose arms end in its value
    /// when `valued`.
    pub(super) fn if_chain(
        &mut self,
        condition: &HirExpr,
        then_block: &[HirStmt],
        else_ifs: &[(HirExpr, Vec<HirStmt>)],
        otherwise: Option<&[HirStmt]>,
        valued: bool,
        span: Span,
    ) -> Result<Option<Leaf>, LoweringError> {
        let condition = self.leaf(condition)?;
        self.fork(
            condition,
            [
                &mut |this: &mut Self| this.arm(then_block, valued),
                &mut |this: &mut Self| match (else_ifs.split_first(), otherwise) {
                    (Some(((next, block), rest)), _) => {
                        this.if_chain(next, block, rest, otherwise, valued, span)
                    }
                    (None, Some(block)) => this.arm(block, valued),
                    (None, None) => Ok(None),
                },
            ],
            span,
        )
    }

    /// A branch on `condition` between two arms. Every binding the arms leave different, and
    /// the value when the branch has one, leaves through a slot. When one arm always leaves
    /// the body or the iteration, the branch stays open over the other, so what follows is
    /// part of that arm and its values need no slot.
    pub(super) fn fork(
        &mut self,
        condition: Leaf,
        [then, otherwise]: [ArmBody<'_, 'f>; 2],
        span: Span,
    ) -> Result<Option<Leaf>, LoweringError> {
        let before = self.aliases.clone();
        if let Some(known) = known_bool(&condition) {
            let taken = self.scoped(&before, if known { then } else { otherwise })?;
            self.nodes.extend(taken.nodes);
            self.aliases = taken.exit;
            self.guard(span);
            return Ok(taken.value);
        }
        let then = self.scoped(&before, then)?;
        let then_exits = self.leaves(&then);
        let otherwise = self.scoped(&before, otherwise)?;
        let otherwise_exits = self.leaves(&otherwise);
        self.aliases = before;
        let value = if then_exits == otherwise_exits {
            self.join(condition, [then, otherwise], span)?
        } else {
            let (exited, mut live) = if then_exits {
                (then, otherwise)
            } else {
                (otherwise, then)
            };
            let value = live.value.take();
            self.open(condition, exited, live, then_exits, span);
            value
        };
        self.guard(span);
        Ok(value)
    }

    /// Whether every path through `arm` leaves the current body or iteration.
    fn leaves(&self, arm: &super::Scoped) -> bool {
        self.frames
            .last()
            .and_then(|frame| arm.exit.get(&frame.skip))
            .and_then(known_bool)
            == Some(true)
    }

    /// `loop { prelude; if !test { break }; body }`, as `while { prelude; test } { body }`
    /// when the prelude declares nothing the body could read. That is the form a derivative's
    /// own forward replay gives a `while`, so a second derivative reads one back through it.
    fn exit_tested_loop(
        &mut self,
        label: Option<&str>,
        prelude: &[HirStmt],
        test: &HirExpr,
        body: &[HirStmt],
        span: Span,
    ) -> Result<Leaf, LoweringError> {
        let declares = prelude.iter().any(
            |stmt| matches!(stmt, HirStmt::VarDecl { name, .. } if !name.starts_with(ENTRY_PREFIX)),
        );
        let mut looped = Looped {
            label,
            condition: Some(test),
            body,
            advance: &[],
            span,
        };
        if prelude.is_empty() {
            return self.looped(&looped);
        }
        if declares {
            return self.flagged_loop(prelude, test, &looped);
        }
        let mut stmts = prelude.to_vec();
        stmts.push(HirStmt::Expr(test.clone()));
        let condition = HirExpr::new(HirExprKind::Block { stmts }, HirType::Bool, span);
        looped.condition = Some(&condition);
        self.looped(&looped)
    }

    /// The same loop as `more = true; while more { prelude; if test { body } else { more =
    /// false } }`. A [`Loop`]'s condition is not replayed by its reverse pass and its writes
    /// do not outlive the last test, so one that writes a binding or leaves the loop runs in
    /// the body instead.
    fn flagged_loop(
        &mut self,
        prelude: &[HirStmt],
        test: &HirExpr,
        original: &Looped<'_>,
    ) -> Result<Leaf, LoweringError> {
        let span = original.span;
        let more = self.hidden();
        self.declare(&more, bool_leaf(true, span));
        let mut body = prelude.to_vec();
        body.push(HirStmt::If {
            condition: test.clone(),
            then_block: original.body.to_vec(),
            else_if_blocks: Vec::new(),
            else_block: Some(vec![HirStmt::Assign {
                place: HirPlace::Var {
                    name: more.clone(),
                    ty: HirType::Bool,
                },
                value: HirExpr::new(
                    HirExprKind::Literal(Literal::Boolean(false)),
                    HirType::Bool,
                    span,
                ),
                span,
            }]),
            span,
        });
        let condition = HirExpr::new(HirExprKind::Variable(more), HirType::Bool, span);
        self.looped(&Looped {
            condition: Some(&condition),
            body: &body,
            ..*original
        })
    }

    /// Linearize a loop and give the value its `break`s carry. Each pass reads what the body
    /// reassigns through slots, and a part a pass leaves changed without a slot gets one for
    /// the next, until a pass changes nothing new: two bindings that hold one value before
    /// the loop can part only once the first of them is seen to move.
    fn looped(&mut self, looped: &Looped<'_>) -> Result<Leaf, LoweringError> {
        let span = looped.span;
        let (stop, skip, result) = (self.hidden(), self.hidden(), self.hidden());
        for flag in [&stop, &skip] {
            let _ = self.aliases.insert(flag.clone(), bool_leaf(false, span));
        }
        let _ = self.aliases.insert(result.clone(), Leaf::Unset);
        self.frames.push(Frame {
            kind: FrameKind::Loop {
                label: looped.label.map(str::to_string),
                stop: stop.clone(),
                broken: false,
            },
            skip: skip.clone(),
            value: result.clone(),
        });

        let before = self.aliases.clone();
        let mut state = before.clone();
        let mut names: Vec<String> = state.keys().cloned().collect();
        names.sort();
        let mut carried = Vec::new();
        loop {
            let mut header = None;
            let stopped = state.get(&stop).cloned().unwrap_or(Leaf::Unset);
            let mut pass = self.scoped(&state, &mut |this: &mut Self| {
                let guards = this.guards.len();
                let test = this.loop_test(&stopped, looped.condition, span)?;
                if this.guards.len() > guards || this.aliases != state {
                    return Ok(None);
                }
                header = Some((std::mem::take(&mut this.nodes), test));
                this.declare(&skip, bool_leaf(false, span));
                this.block(looped.body)?;
                let _ = this.close_guards(guards, None)?;
                let _ = this.aliases.insert(skip.clone(), bool_leaf(false, span));
                for stmt in looped.advance {
                    this.stmt(stmt)?;
                }
                Ok(None)
            })?;
            let Some((condition, test)) = header else {
                // The condition writes a binding or leaves the loop.
                let _ = self.frames.pop();
                self.aliases = before;
                self.forget([&stop, &skip, &result]);
                let Some(condition) = looped.condition else {
                    return Err(self.malformed("a loop with no condition has one that writes"));
                };
                return self.flagged_loop(&[], condition, looped);
            };
            let mut again = false;
            let mut outs = HashMap::new();
            for name in &names {
                let (Some(held), Some(out)) = (state.get_mut(name), pass.exit.get(name)) else {
                    return Err(self.malformed("a loop body lost a binding it did not declare"));
                };
                again |= self.carry(held, out, &mut pass.nodes, &mut carried, &mut outs, span)?;
            }
            if again {
                continue;
            }
            let outs = carried
                .iter()
                .map(|carried| {
                    let own = || carried.slot.leaf();
                    outs.remove(&carried.slot.name).unwrap_or_else(own)
                })
                .collect();
            let frame = self.frames.pop();
            // With no condition and no `break`, the loop only ends by leaving the body.
            let endless = known_bool(&test) == Some(true)
                || (looped.condition.is_none_or(is_true)
                    && matches!(
                        frame.map(|frame| frame.kind),
                        Some(FrameKind::Loop { broken: false, .. })
                    ));
            let count = self.fresh();
            let record = format!("{STACK_PREFIX}{}", self.next);
            self.next += 1;
            self.nodes.push(Node::Loop(Loop {
                carried,
                condition,
                test,
                body: pass.nodes,
                outs,
                count,
                record,
                span,
            }));
            let value = state.remove(&result).unwrap_or(Leaf::Unset);
            self.aliases = state;
            self.forget([&stop, &skip, &result]);
            if endless && let Some(outer) = self.frames.last() {
                let _ = self
                    .aliases
                    .insert(outer.skip.clone(), bool_leaf(true, span));
            }
            self.guard(span);
            return Ok(value);
        }
    }

    fn forget(&mut self, names: [&String; 3]) {
        for name in names {
            let _ = self.aliases.remove(name);
        }
    }

    /// Whether another iteration runs: nothing has stopped the loop, and its condition holds.
    fn loop_test(
        &mut self,
        stopped: &Leaf,
        condition: Option<&HirExpr>,
        span: Span,
    ) -> Result<Leaf, LoweringError> {
        let test = match (known_bool(stopped), condition) {
            (Some(_), Some(condition)) => return self.leaf(condition),
            (Some(_), None) => return Ok(bool_leaf(true, span)),
            (None, Some(condition)) if !is_true(condition) => self.fork(
                stopped.clone(),
                [
                    &mut |_: &mut Self| Ok(Some(bool_leaf(false, span))),
                    &mut |this: &mut Self| this.leaf(condition).map(Some),
                ],
                span,
            )?,
            (None, _) => {
                let op = Op::Unary {
                    op: UnaryOp::Not,
                    operand: stopped.clone(),
                };
                Some(self.push(&HirType::Bool, span, op))
            }
        };
        test.ok_or_else(|| self.malformed("a loop condition with no value"))
    }

    /// `for x in items { body }` over an array, a slice, a `Vec`, a map or a tensor's first
    /// axis, as the counted loop reading element `i` that it is. The sequence and its length
    /// are read once, before the first iteration, as the primal reads them.
    fn for_each(&mut self, stmt: &HirStmt) -> Result<(), LoweringError> {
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
        let walked = match is_mutable_borrow(&iterable.ty) {
            true => match self.lend(iterable)? {
                Some(place) => Some(place),
                None => return Err(self.refuse(UNKNOWN_BORROW, iterable.span)),
            },
            false => None,
        };
        let items = self.leaf(walked.as_ref().unwrap_or(iterable))?;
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
                if let Some(place) = &walked {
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
                if let Some(place) = &walked {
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
    pub(super) fn walk(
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
    pub(super) fn for_range(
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

/// `val name = init`.
fn bind(name: &str, init: HirExpr) -> HirStmt {
    HirStmt::VarDecl {
        name: name.to_string(),
        ty: init.ty.clone(),
        span: init.span,
        init: Some(init),
        mutable: false,
    }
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

/// Whether `condition` is the literal `true`.
fn is_true(condition: &HirExpr) -> bool {
    matches!(condition.kind, HirExprKind::Literal(Literal::Boolean(true)))
}
