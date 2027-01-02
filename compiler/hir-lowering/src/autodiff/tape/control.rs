//! Statements and control flow on the tape: a statement list, an `if` chain forked into
//! one tape per arm, and every loop as one [`Loop`] with the slots its body reassigns.

mod counted;

use std::collections::HashMap;

use ast_types::{BinaryOp, UnaryOp};
use neuro_hir::{HirExpr, HirExprKind, HirPlace, HirStmt, HirTarget, HirType};
use shared_types::{Literal, Span};

use crate::LoweringError;
use crate::autodiff::emit;

use super::exits::{Frame, FrameKind};
use super::leaf::is_arithmetic;
use super::positions::{bool_leaf, describe_stmt, is_float_valued, known_bool, stmt_span};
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
                let leaf = self.held(init)?;
                self.declare(name, leaf);
                Ok(())
            }
            HirStmt::VarDecl {
                name, init: None, ..
            } => {
                self.declare(name, Leaf::Unset);
                Ok(())
            }
            HirStmt::Assign { place, value, span } if self.filled(place).is_some() => {
                self.fill_element(place, value, *span)
            }
            HirStmt::Assign { place, value, span } if self.is_written(&place.to_expr(*span)) => {
                let leaf = self.held(value)?;
                self.write(&place.to_expr(*span), leaf, *span)
            }
            HirStmt::TensorCompoundAssign {
                place,
                op,
                value,
                ty,
                span,
            } if (is_arithmetic(*op) || !is_float_valued(ty))
                && self.is_written(&place.to_expr(*span)) =>
            {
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
                let value = value.as_ref().map(|value| self.held(value)).transpose()?;
                self.return_from(value, *span);
                Ok(())
            }
            HirStmt::Break { label, value, span } => {
                let value = value.as_ref().map(|value| self.held(value)).transpose()?;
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
        self.local(name).filter(|_| generated).cloned()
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
                let _ = this.aliases.insert(skip.clone(), bool_leaf(false, span));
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

/// Whether `condition` is the literal `true`.
fn is_true(condition: &HirExpr) -> bool {
    matches!(condition.kind, HirExprKind::Literal(Literal::Boolean(true)))
}
