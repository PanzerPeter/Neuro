//! `@checkpoint`: code whose reverse pass runs it again instead of reading what it kept.
//!
//! Such code is one block of the tape, a [`Branch`] marked so. Its forward pass keeps nothing
//! but *states*: what a loop's slots hold at the start of some of its iterations, and at its
//! end. Its reverse pass runs the block again, keeping records this time, except that a loop
//! with states is not run: its slots are given the last state, and the reverse pass of the loop
//! runs one segment at a time, from the state it starts at, just before undoing it.
//!
//! ```text
//! forward:  loop { state every ~sqrt(n) iterations; body }  state at the end
//! reverse:  while left > 0 {
//!               if left == recorded_from { take a state; run the body from it up to left }
//!               left -= 1; take a record; undo one iteration
//!           }
//! ```
//!
//! A nested loop is counted with its outermost one: all of them share a clock of iterations and
//! the spacing, and one takes a state once it has itself run that many iterations. So a short
//! inner loop has no state and is recorded whole with the outer iteration it is in, a long one
//! is cut into segments of its own, and either way an iteration is run at most once more.
//!
//! The states of a loop are one stack per run of the block, taken last first like its records.
//! Running an outer segment goes the other way, first iteration first, so it reads the states
//! of the inner loops it meets by position. A *cursor* per loop says how many times it was
//! met and where its next state is, and each state of an outer loop holds the cursors of the
//! loops inside it.

use ast_types::BinaryOp;
use neuro_hir::{HirExpr, HirExprKind, HirPlace, HirStmt, HirType};

use super::{Kept, Reads, Record, Sweep, declared, settle, stacked};
use crate::LoweringError;
use crate::autodiff::emit::{self, Emitter};
use crate::autodiff::rules::Adjoints;
use crate::autodiff::tape::{Branch, Leaf, Loop, Node, Slot};

/// How a forward pass is run.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Pass {
    /// Keeping what the reverse pass reads.
    Records,
    /// Keeping the states of its loops alone.
    States,
    /// Keeping nothing.
    Alone,
}

/// The iterations run since an outermost loop began, and how many a loop runs between states.
#[derive(Clone)]
pub(super) struct Clock {
    steps: String,
    spacing: String,
}

/// The bindings of a loop in a block run again, by the record name of the loop.
struct Names {
    /// The stack of states, where the forward pass makes it and where the reverse one takes it.
    states: String,
    left: String,
    /// The cursor: how many times the loop was met, and how many states those have.
    met: String,
    read: String,
    /// Of the run of the loop being undone: where its states start, and the first iteration
    /// whose record is on the stack.
    base: String,
    from: String,
}

impl Names {
    fn of(record: &str) -> Self {
        let name = |part: &str| format!("{record}_{part}");
        Self {
            states: name("states"),
            left: name("left"),
            met: name("met"),
            read: name("read"),
            base: name("base"),
            from: name("from"),
        }
    }

    /// What the cursor held when the loop `outer` began.
    fn before(cursor: &str, outer: &str) -> String {
        format!("{cursor}_in{outer}")
    }

    fn cursor(&self) -> [&str; 2] {
        [&self.met, &self.read]
    }
}

/// The loops of `nodes` a derivative reaches, outer before inner. One in a block of its own is
/// that block's.
fn loops<'t>(sweep: &Sweep<'_, '_>, nodes: &'t [Node]) -> Vec<&'t Loop> {
    let mut found = Vec::new();
    for node in nodes {
        match node {
            Node::Loop(looped) if sweep.records.contains_key(&looped.record) => {
                found.push(looped);
                found.extend(loops(sweep, &looped.body));
            }
            Node::Branch(branch) if !branch.checkpoint => {
                for arm in &branch.arms {
                    found.extend(loops(sweep, &arm.nodes));
                }
            }
            _ => {}
        }
    }
    found
}

/// The cursors a state of `looped` holds: those of the loops inside it.
fn inner_cursors(sweep: &Sweep<'_, '_>, looped: &Loop) -> Vec<String> {
    loops(sweep, &looped.body)
        .into_iter()
        .flat_map(|inner| Names::of(&inner.record).cursor().map(str::to_string))
        .collect()
}

/// A state is the slots, the iteration they start, which run of the loop it is of, and the
/// cursors inside.
fn state_type(sweep: &Sweep<'_, '_>, looped: &Loop) -> HirType {
    let slots = looped.carried.iter().map(|c| c.slot.ty.clone());
    let counters = 2 + inner_cursors(sweep, looped).len();
    stacked(slots.chain(std::iter::repeat_n(HirType::I64, counters)))
}

/// The states `branch`'s forward pass keeps, one stack per loop.
pub(super) fn states(sweep: &Sweep<'_, '_>, branch: &Branch) -> Vec<Kept> {
    loops(sweep, &branch.arms[0].nodes)
        .into_iter()
        .map(|looped| {
            let ty = state_type(sweep, looped);
            Kept::new(&Names::of(&looped.record).states, &ty)
        })
        .collect()
}

fn slots(looped: &Loop) -> Vec<&Slot> {
    looped.carried.iter().map(|carried| &carried.slot).collect()
}

fn integer(name: &str, em: &Emitter) -> HirExpr {
    let kind = HirExprKind::Variable(name.to_string());
    HirExpr::new(kind, HirType::I64, em.span())
}

fn when(condition: HirExpr, then_block: Vec<HirStmt>, else_block: Option<Vec<HirStmt>>) -> HirStmt {
    HirStmt::If {
        span: condition.span,
        condition,
        then_block,
        else_if_blocks: Vec::new(),
        else_block,
    }
}

/// `stmts` without the bindings neither the rest of them nor `after` reads, and without the
/// calls run only for an effect, which the first run had.
pub(super) fn read_only(stmts: Vec<HirStmt>, after: &mut [HirStmt]) -> Vec<HirStmt> {
    let mut reads = Reads::of(after);
    let mut kept = Vec::with_capacity(stmts.len());
    for mut stmt in stmts.into_iter().rev() {
        let needed = match &stmt {
            HirStmt::VarDecl { name, .. } => reads.names.contains(name),
            HirStmt::Expr(HirExpr {
                kind: HirExprKind::Call { callee, .. },
                ..
            }) => !matches!(callee.kind, HirExprKind::Variable(_)),
            // An element of a tensor being filled, which its binding made.
            HirStmt::Assign {
                place: HirPlace::TensorIndex { object, .. },
                ..
            } => match &object.kind {
                HirExprKind::Variable(name) => reads.names.contains(name.as_str()),
                _ => true,
            },
            _ => true,
        };
        if needed {
            reads.extend(Reads::of(std::slice::from_mut(&mut stmt)));
            kept.push(stmt);
        }
    }
    kept.reverse();
    kept
}

impl<'s, 'f> Sweep<'s, 'f> {
    /// Emit the block `branch` as an expression leaving what it gives its slots.
    pub(super) fn forward_checkpoint(
        &mut self,
        em: &mut Emitter,
        branch: &Branch,
    ) -> Result<(), LoweringError> {
        let span = em.span();
        let keeps = self.pass == Pass::Records && self.records.contains_key(&branch.record);
        let states = match keeps {
            true => states(self, branch),
            false => Vec::new(),
        };
        for stack in &states {
            em.declare_stack(&stack.name, &stack.ty);
        }
        let [arm, _] = &branch.arms;
        let pass = match keeps {
            true => Pass::States,
            false => Pass::Alone,
        };
        let outer = std::mem::replace(&mut self.pass, pass);
        let clock = self.clock.take();
        let merges: Vec<&Slot> = branch.merges.iter().collect();
        let (mut stmts, values) = em.nested(|em| {
            for looped in self.loops_with_states(&arm.nodes) {
                for cursor in Names::of(&looped.record).cursor() {
                    em.declare_mut(cursor.to_string(), em.count(0));
                }
            }
            self.forward(em, &arm.nodes)?;
            let settled = settle(em, &merges, &arm.outs, &arm.nodes)?;
            // A loop's block gives its slots under their own names.
            let own = settled.values.into_iter().zip(&merges);
            Ok(own
                .map(|(value, slot)| {
                    value.unwrap_or_else(|| emit::operand_owned(&slot.leaf(), span))
                })
                .collect::<Vec<_>>())
        })?;
        self.pass = outer;
        self.clock = clock;
        let types: Vec<HirType> = values.iter().map(|value| value.ty.clone()).collect();
        let (value, ty) = match <[HirExpr; 1]>::try_from(values) {
            Ok([value]) => {
                let ty = value.ty.clone();
                (Some(value), ty)
            }
            Err(values) if values.is_empty() => (None, HirType::Void),
            Err(elements) => {
                let ty = HirType::Tuple(types);
                let kind = HirExprKind::TupleLiteral { elements };
                (Some(HirExpr::new(kind, ty.clone(), span)), ty)
            }
        };
        stmts.extend(value.map(HirStmt::Expr));
        let block = HirExpr::new(HirExprKind::Block { stmts }, ty.clone(), span);
        match merges.as_slice() {
            [] => em.push(HirStmt::Expr(block)),
            [slot] => em.declare_mut(slot.name.clone(), block),
            slots => {
                let name = em.fresh();
                em.declare(name.clone(), block);
                let whole = Leaf::Var { name, ty };
                for (index, slot) in slots.iter().enumerate() {
                    em.declare_part(&slot.name, &whole, index, &slot.ty);
                }
            }
        }
        Ok(())
    }

    /// The loops of `nodes` this pass keeps states of.
    fn loops_with_states<'t>(&self, nodes: &'t [Node]) -> Vec<&'t Loop> {
        match self.pass {
            Pass::States => loops(self, nodes),
            Pass::Records | Pass::Alone => Vec::new(),
        }
    }

    /// The reverse pass of the block `branch`: the block run again, then undone.
    pub(super) fn reverse_checkpoint(
        &mut self,
        em: &mut Emitter,
        branch: &Branch,
        adjoints: &mut Adjoints,
    ) -> Result<(), LoweringError> {
        let mut seeds = Vec::new();
        for (slot, out) in branch.merges.iter().zip(&branch.arms[0].outs) {
            if slot.active
                && let Some(adjoint) = adjoints.materialize(em, &slot.name, &slot.ty)?
            {
                seeds.push((out, adjoint));
            }
        }
        if seeds.is_empty() {
            return Ok(());
        }
        let nodes = &branch.arms[0].nodes;
        self.enter(declared(nodes).into_iter(), true);
        let reruns = std::mem::replace(&mut self.reruns, true);
        let stacks = std::mem::take(&mut self.stacks);
        let (mut undone, placeholders) = em.nested(|em| {
            let mut inner = Adjoints::default();
            for (out, adjoint) in &seeds {
                self.seed(em, &mut inner, out, adjoint);
            }
            self.reverse(em, nodes, &mut inner)?;
            inner.export(em, adjoints)
        })?;
        self.reruns = reruns;
        let records = std::mem::replace(&mut self.stacks, stacks);

        let (again, ()) = em.nested(|em| self.forward(em, nodes))?;
        let again = read_only(again, &mut undone);
        let (mut stmts, ()) = em.nested(|em| {
            for stack in &records {
                em.declare_stack(&stack.name, &stack.ty);
            }
            for looped in loops(self, nodes) {
                let names = Names::of(&looped.record);
                let made = Leaf::Var {
                    name: names.states.clone(),
                    ty: state_type(self, looped),
                };
                let span = em.span();
                em.declare_mut(names.left.clone(), emit::operand_owned(&made, span));
                for cursor in names.cursor() {
                    em.declare_mut(cursor.to_string(), em.count(0));
                }
            }
            Ok(())
        })?;
        stmts.extend(again);
        stmts.extend(undone);
        let _ = self.frames.pop();
        em.stmts.extend(placeholders);
        let block = HirExprKind::Block { stmts };
        em.push(HirStmt::Expr(HirExpr::new(block, HirType::Void, em.span())));
        let _ = self
            .records
            .insert(branch.record.clone(), Record::Checkpoint);
        Ok(())
    }

    /// The bindings a run of `looped` leaves for its reverse pass beside its slots.
    pub(super) fn run_names(&self, looped: &Loop) -> Vec<String> {
        if !self.segmented.contains(&looped.record) {
            return Vec::new();
        }
        let names = Names::of(&looped.record);
        let mut bound = vec![names.base, names.from];
        let cursors = inner_cursors(self, looped);
        bound.extend(cursors.iter().map(|c| Names::before(c, &looped.record)));
        bound
    }

    /// Give `looped`'s slots, just declared, what the loop leaves: by running it, keeping
    /// states, or from its last state where it has any.
    pub(super) fn forward_segments(
        &mut self,
        em: &mut Emitter,
        looped: &Loop,
        kept: &[Kept],
    ) -> Result<(), LoweringError> {
        match self.pass {
            Pass::States => self.run_with_states(em, looped),
            _ => self.meet(em, looped, kept),
        }
    }

    fn run_with_states(&mut self, em: &mut Emitter, looped: &Loop) -> Result<(), LoweringError> {
        let names = Names::of(&looped.record);
        let outermost = self.clock.is_none();
        let clock = self.clock.clone().unwrap_or_else(|| Clock {
            steps: em.fresh(),
            spacing: em.fresh(),
        });
        if outermost {
            em.declare_mut(clock.steps.clone(), em.count(0));
            em.declare_mut(clock.spacing.clone(), em.count(1));
        }
        self.clock = Some(clock.clone());
        let (last, base) = (em.fresh(), em.fresh());
        em.declare_mut(last.clone(), integer(&clock.steps, em));
        em.declare(base.clone(), integer(&names.read, em));

        let (due, ()) = em.nested(|em| {
            self.push_state(em, looped);
            em.assign(&last, &HirType::I64, integer(&clock.steps, em));
            // The spacing stays within a factor of two of the root of the steps so far, which
            // bounds the states and the longest segment by a multiple of it alike.
            let spacing = || integer(&clock.spacing, em);
            let square = em.integer(BinaryOp::Multiply, spacing(), spacing());
            let grown = em.integer(BinaryOp::Multiply, em.count(4), square);
            let past = em.test(BinaryOp::GreaterEqual, integer(&clock.steps, em), grown);
            let doubled = em.integer(BinaryOp::Multiply, spacing(), em.count(2));
            let (double, ()) = em.nested(|em| {
                em.assign(&clock.spacing, &HirType::I64, doubled);
                Ok(())
            })?;
            em.push(when(past, double, None));
            Ok(())
        })?;
        let since = em.integer(
            BinaryOp::Subtract,
            integer(&clock.steps, em),
            integer(&last, em),
        );
        let spaced = em.test(BinaryOp::GreaterEqual, since, integer(&clock.spacing, em));
        let (tick, ()) = em.nested(|em| {
            em.push(when(spaced, due, None));
            em.step(&clock.steps, 1);
            Ok(())
        })?;
        self.run_loop(em, looped, &[], tick)?;

        let (end, ()) = em.nested(|em| {
            self.push_state(em, looped);
            Ok(())
        })?;
        let any = em.compare(BinaryOp::Greater, &names.read, Some(&base));
        em.push(when(any, end, None));
        em.step(&names.met, 1);
        if outermost {
            self.clock = None;
        }
        Ok(())
    }

    /// Push the state `looped` is in.
    fn push_state(&self, em: &mut Emitter, looped: &Loop) {
        let names = Names::of(&looped.record);
        let mut parts: Vec<HirExpr> = looped
            .carried
            .iter()
            .map(|carried| emit::copied(&carried.slot.leaf(), em.span()))
            .collect();
        parts.push(integer(&looped.count, em));
        parts.push(integer(&names.met, em));
        for cursor in inner_cursors(self, looped) {
            parts.push(integer(&cursor, em));
        }
        em.push_onto(&names.states, &state_type(self, looped), parts);
        em.step(&names.read, 1);
    }

    /// Come to `looped` while running the code around it again: skip it for the last state of
    /// this run of it, or run it, keeping records, when it has none.
    fn meet(
        &mut self,
        em: &mut Emitter,
        looped: &Loop,
        kept: &[Kept],
    ) -> Result<(), LoweringError> {
        let names = Names::of(&looped.record);
        let ty = state_type(self, looped);
        let slots = slots(looped);
        let cursors = inner_cursors(self, looped);
        for cursor in &cursors {
            em.declare(Names::before(cursor, &looped.record), integer(cursor, em));
        }
        em.declare(names.base.clone(), integer(&names.read, em));

        let run = em.stack_part(&names.left, &ty, &names.read, slots.len() + 1);
        let same = em.test(BinaryOp::Equal, run, integer(&names.met, em));
        let more = em.test(
            BinaryOp::Less,
            integer(&names.read, em),
            em.stack_length(&names.left, &ty),
        );
        let (next, ()) = em.nested(|em| {
            em.step(&names.read, 1);
            Ok(())
        })?;
        em.push(HirStmt::While {
            label: None,
            condition: em.test(BinaryOp::And, more, same),
            body: next,
            span: em.span(),
        });
        em.step(&names.met, 1);

        em.declare_mut(names.from.clone(), em.count(0));
        let (skip, ()) = em.nested(|em| {
            let last = em.fresh();
            let at = em.integer(BinaryOp::Subtract, integer(&names.read, em), em.count(1));
            em.declare(last.clone(), at);
            for (index, slot) in slots.iter().enumerate() {
                let held = em.stack_part(&names.left, &ty, &last, index);
                em.assign(&slot.name, &slot.ty, emit::copied_place(held));
            }
            let end = em.stack_part(&names.left, &ty, &last, slots.len());
            em.assign(&looped.count, &HirType::I64, end);
            em.assign(&names.from, &HirType::I64, integer(&looped.count, em));
            for (index, cursor) in cursors.iter().enumerate() {
                let held = em.stack_part(&names.left, &ty, &last, slots.len() + 2 + index);
                em.assign(cursor, &HirType::I64, held);
            }
            Ok(())
        })?;
        let (run, ()) = em.nested(|em| self.run_loop(em, looped, kept, Vec::new()))?;
        let any = em.compare(BinaryOp::Greater, &names.read, Some(&names.base));
        em.push(when(any, skip, Some(run)));
        Ok(())
    }

    /// Before undoing a loop whose records start at the iteration `from`: drop the state it
    /// ended in. Gives the binding that says where its records start from here on.
    pub(super) fn begin_segments(
        &self,
        em: &mut Emitter,
        looped: &Loop,
    ) -> Result<String, LoweringError> {
        let names = Names::of(&looped.record);
        let from = em.fresh();
        em.declare_mut(from.clone(), integer(&names.from, em));
        let ty = state_type(self, looped);
        let (last, _) = em.nested(|em| Ok(em.take_last(&names.left, &ty)))?;
        em.push(when(em.compare(BinaryOp::Greater, &from, None), last, None));
        Ok(from)
    }

    /// `if left == from { ... }`: run the segment of `looped` that ends before the iteration
    /// `left`, keeping its records.
    pub(super) fn refill(
        &mut self,
        em: &mut Emitter,
        looped: &Loop,
        kept: &[Kept],
        (left, from): (&str, &str),
    ) -> Result<(), LoweringError> {
        let names = Names::of(&looped.record);
        let ty = state_type(self, looped);
        let slots = slots(looped);
        let cursors = inner_cursors(self, looped);
        let (segment, ()) = em.nested(|em| {
            // Where the first segment starts, unless a state says otherwise.
            self.enter_loop(em, looped)?;
            for cursor in &cursors {
                let before = integer(&Names::before(cursor, &looped.record), em);
                em.assign(cursor, &HirType::I64, before);
            }
            em.assign(from, &HirType::I64, em.count(0));
            let (state, ()) = em.nested(|em| {
                let state = em.take_last(&names.left, &ty);
                let part = |em: &mut Emitter, index: usize, ty: &HirType| {
                    let part = em.tuple_field(&state, index, ty.clone());
                    emit::operand_owned(&part, em.span())
                };
                for (index, slot) in slots.iter().enumerate() {
                    let value = part(em, index, &slot.ty);
                    em.assign(&slot.name, &slot.ty, value);
                }
                let start = part(em, slots.len(), &HirType::I64);
                em.assign(from, &HirType::I64, start);
                for (index, cursor) in cursors.iter().enumerate() {
                    let value = part(em, slots.len() + 2 + index, &HirType::I64);
                    em.assign(cursor, &HirType::I64, value);
                }
                Ok(())
            })?;
            let any = em.test(
                BinaryOp::Greater,
                em.stack_length(&names.left, &ty),
                integer(&names.base, em),
            );
            em.push(when(any, state, None));
            em.assign(&looped.count, &HirType::I64, integer(from, em));
            let (body, ()) = em.nested(|em| self.run_iteration(em, looped, kept))?;
            em.push(HirStmt::While {
                label: None,
                condition: em.compare(BinaryOp::Less, &looped.count, Some(left)),
                body,
                span: em.span(),
            });
            Ok(())
        })?;
        em.push(when(
            em.compare(BinaryOp::Equal, left, Some(from)),
            segment,
            None,
        ));
        Ok(())
    }
}
