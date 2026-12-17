//! Control flow: `if` chains, `while` loops and counted `for` ranges, as `cf` branches
//! between blocks.

use super::{
    Binding, BodyEmitter, LoopTargets, Lowered, Refused, Sink, int_width, is_unsigned, scalar_type,
    statement_kind, stmt_span,
};
use crate::guards::GuardKind;
use neuro_hir::{HirExpr, HirStmt, HirType};

impl BodyEmitter<'_> {
    pub(super) fn if_chain(
        &mut self,
        condition: &HirExpr,
        then_block: &[HirStmt],
        else_if_blocks: &[(HirExpr, Vec<HirStmt>)],
        else_block: &Option<Vec<HirStmt>>,
        result: Option<&Sink>,
        exit: &str,
    ) -> Lowered<()> {
        let join = self.block();
        let mut condition = condition;
        let mut then_block = then_block;
        let mut rest = else_if_blocks;
        loop {
            let tested = self.expr(condition, exit)?;
            let then = self.block();
            let otherwise = self.block();
            self.cond_branch(&tested, &then, &otherwise);
            self.start(&then);
            self.arm(then_block, result, exit)?;
            self.branch(&join);
            self.start(&otherwise);
            let Some(((next_condition, next_block), remaining)) = rest.split_first() else {
                break;
            };
            condition = next_condition;
            then_block = next_block;
            rest = remaining;
        }
        if let Some(else_block) = else_block {
            self.arm(else_block, result, exit)?;
        }
        self.branch(&join);
        self.start(&join);
        Ok(())
    }

    /// One arm's statements, its tail stored into `result` when the `if` has a value.
    pub(super) fn arm(
        &mut self,
        statements: &[HirStmt],
        result: Option<&Sink>,
        exit: &str,
    ) -> Lowered<()> {
        let (Some(sink), Some((HirStmt::Expr(tail), leading))) = (result, statements.split_last())
        else {
            return self.statements(statements, exit);
        };
        self.scopes.push(Vec::new());
        for statement in leading {
            if self.terminated {
                break;
            }
            self.statement(statement, exit)?;
        }
        let stored = match self.terminated {
            true => Ok(()),
            false => self.sink(sink, tail, exit),
        };
        self.scopes.pop();
        stored
    }

    /// `while`, or `loop` when there is no `condition`. `value` is a valued `loop`'s result
    /// slot, which its `break`s store into.
    pub(super) fn while_loop(
        &mut self,
        label: &Option<String>,
        condition: Option<&HirExpr>,
        body: &[HirStmt],
        value: Option<Sink>,
        exit: &str,
    ) -> Lowered<()> {
        let head = self.block();
        let inside = self.block();
        let after = self.block();
        self.branch(&head);
        self.start(&head);
        match condition {
            Some(condition) => {
                let tested = self.expr(condition, exit)?;
                self.cond_branch(&tested, &inside, &after);
            }
            None => self.branch(&inside),
        }
        self.start(&inside);
        self.loops.push(LoopTargets {
            label: label.clone(),
            next: head.clone(),
            exit: after.clone(),
            value,
        });
        self.statements(body, exit)?;
        self.loops.pop();
        self.branch(&head);
        self.start(&after);
        Ok(())
    }

    /// `for i in start..end` (or `..=`), `.rev()` and `.step(n)` included, walked as the host
    /// walks it. The bounds, then the stride, are read once before the loop, and a stride
    /// that is not positive fails on every tier. The induction variable counts up from
    /// `start` even when reversed: the binding is then `start + last - k`, stored at the top
    /// of the body, so nothing steps below `start` (which wraps at an unsigned zero). A
    /// stepped or inclusive loop leaves when the distance still to `end` is short of the
    /// stride, rather than adding it first, which wraps near the type's maximum.
    pub(super) fn for_range(&mut self, range: &HirStmt, exit: &str) -> Lowered<()> {
        let HirStmt::ForRange {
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
        } = range
        else {
            return Err(Refused::new(stmt_span(range), statement_kind(range)));
        };
        let ty = start.ty.clone();
        let Some(width) = int_width(&ty) else {
            return Err(Refused::new(*span, "a loop over a non-integer range"));
        };
        let mlir = format!("i{width}");
        let first = self.expr(start, exit)?;
        let last = self.expr(end, exit)?;
        let stride = match step {
            Some(step) => Some(self.range_stride(step, &ty, exit)?),
            None => None,
        };
        let induction = self.slot(&mlir);
        self.line(&format!(
            "memref.store {first}, {induction}[] : memref<{mlir}>"
        ));
        // `.enumerate()` counts the values walked, from 0, as a `u64`.
        let count = match index {
            Some(_) => {
                let count = self.slot("i64");
                let zero = self.assign("arith.constant 0 : i64");
                self.line(&format!("memref.store {zero}, {count}[] : memref<i64>"));
                Some(count)
            }
            None => None,
        };
        let (binding, origin) = if *reversed {
            let top = match inclusive {
                true => last.clone(),
                false => {
                    let one = self.assign(&format!("arith.constant 1 : {mlir}"));
                    self.assign(&format!("arith.subi {last}, {one} : {mlir}"))
                }
            };
            let origin = self.assign(&format!("arith.addi {first}, {top} : {mlir}"));
            (self.slot(&mlir), Some(origin))
        } else {
            (induction.clone(), None)
        };

        let head = self.block();
        let inside = self.block();
        let next = self.block();
        let after = self.block();
        self.branch(&head);
        self.start(&head);
        let current = self.assign(&format!("memref.load {induction}[] : memref<{mlir}>"));
        let order = match (inclusive, is_unsigned(&ty)) {
            (false, false) => "slt",
            (false, true) => "ult",
            (true, false) => "sle",
            (true, true) => "ule",
        };
        let more = self.assign(&format!("arith.cmpi {order}, {current}, {last} : {mlir}"));
        self.cond_branch(&more, &inside, &after);

        self.start(&inside);
        if let Some(origin) = origin {
            let mirrored = self.assign(&format!("arith.subi {origin}, {current} : {mlir}"));
            self.line(&format!(
                "memref.store {mirrored}, {binding}[] : memref<{mlir}>"
            ));
        }
        let mut names = vec![(
            iterator.to_string(),
            Binding::Slot {
                slot: binding,
                ty: ty.clone(),
            },
        )];
        if let (Some(name), Some(count)) = (index, &count) {
            // The binding is the count's own slot: the body cannot write it, and `next`
            // advances it.
            names.push((
                name.clone(),
                Binding::Slot {
                    slot: count.clone(),
                    ty: HirType::U64,
                },
            ));
        }
        self.scopes.push(names);
        self.loops.push(LoopTargets {
            label: label.clone(),
            next: next.clone(),
            exit: after.clone(),
            value: None,
        });
        let walked = self.statements(body, exit);
        self.loops.pop();
        self.scopes.pop();
        walked?;
        self.branch(&next);

        self.start(&next);
        if let Some(count) = &count {
            let so_far = self.assign(&format!("memref.load {count}[] : memref<i64>"));
            let one = self.assign("arith.constant 1 : i64");
            let more = self.assign(&format!("arith.addi {so_far}, {one} : i64"));
            self.line(&format!("memref.store {more}, {count}[] : memref<i64>"));
        }
        let current = self.assign(&format!("memref.load {induction}[] : memref<{mlir}>"));
        let increment = match &stride {
            Some(stride) => stride.clone(),
            None => self.assign(&format!("arith.constant 1 : {mlir}")),
        };
        if stride.is_some() || *inclusive {
            // An inclusive range may still yield `end`, so a stride landing on it goes on.
            let overshoots = if *inclusive { "ult" } else { "ule" };
            let left = self.assign(&format!("arith.subi {last}, {current} : {mlir}"));
            let done = self.assign(&format!(
                "arith.cmpi {overshoots}, {left}, {increment} : {mlir}"
            ));
            let advance = self.block();
            self.cond_branch(&done, &after, &advance);
            self.start(&advance);
        }
        let stepped = self.assign(&format!("arith.addi {current}, {increment} : {mlir}"));
        self.line(&format!(
            "memref.store {stepped}, {induction}[] : memref<{mlir}>"
        ));
        self.branch(&head);
        self.start(&after);
        Ok(())
    }

    /// A `.step(n)` stride, read once: a zero one would never leave the loop and a negative
    /// one has no meaning, so either fails, on every tier, as on the host.
    pub(super) fn range_stride(
        &mut self,
        step: &HirExpr,
        ty: &HirType,
        exit: &str,
    ) -> Lowered<String> {
        let mlir = scalar_type(ty).unwrap_or("i64");
        let stride = self.expr(step, exit)?;
        let zero = self.assign(&format!("arith.constant 0 : {mlir}"));
        let not_positive = if is_unsigned(ty) { "eq" } else { "sle" };
        let failed = self.assign(&format!(
            "arith.cmpi {not_positive}, {stride}, {zero} : {mlir}"
        ));
        self.fail_if(&failed, GuardKind::RangeStep, step.span.start);
        Ok(stride)
    }
}
