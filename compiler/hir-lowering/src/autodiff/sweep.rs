//! The two passes of a derivative over a tape: the reverse sweep that sends each value's
//! adjoint back to its operands, and the forward pass that keeps what the sweep reads.
//!
//! The reverse pass is emitted first. The names its statements read, matched against the
//! values each nested tape binds, are exactly what the forward pass has to keep, so no rule
//! states what it needs and nothing else is stored. At the function's own level a value is
//! simply still in scope. Inside a branch or a loop it goes in a record:
//!
//! - a branch has an enum with one variant per arm, which the arm taken builds and the
//!   reverse pass matches on;
//! - a loop has a stack, a `Vec` holding one tuple per iteration. It belongs to the function,
//!   not to the loop, so a nested loop goes on pushing onto one buffer, and the reverse
//!   pass, which undoes iterations last first, takes them back in the order it needs;
//! - a call has the record its forward function returns ([`callee`]).
//!
//! Records hold values and no operations. A value is moved into its record, never copied,
//! unless something still reads it: a loop-carried one is moved out of its slot just before
//! the slot is given the next. A borrow is taken again rather than kept, except one a
//! `@no_grad` call returned: that call is not run twice, so what it lent is copied. A loop's
//! counter is its first value plus the iteration's number, and an element of a tensor the
//! function owns, at such a position or a fixed one, is read again, so neither is stored.
//!
//! What a nested reverse pass sends to a value defined outside it goes into a running sum, a
//! mutable binding declared before the outermost construct the value is outside of and handed
//! to the pass around that one as the value's contribution once it is done. A tensor's is
//! added in place, a single element to its own place, so reading one weight in a loop costs
//! one add per iteration and no tensor. A reverse function called there is lent the sum to
//! add into.

mod checkpoint;

use std::collections::{BTreeMap, HashMap, HashSet};

use ast_types::{BinaryOp, UnaryOp};
use neuro_hir::{
    HirCollectionKind, HirEnum, HirEnumField, HirEnumVariant, HirExpr, HirExprKind, HirItem,
    HirMatchArm, HirMatchBinding, HirMatchTest, HirStmt, HirType,
};
use shared_types::{Literal, Span};

use super::callee::{self, Pair};
use super::emit::{self, Emitter};
use super::names::{self, Reads};
use super::rules::{self, Adjoints};
use super::tape::{
    Arm, Branch, Carried, ChainedCall, Entry, Functions, Leaf, Loop, Node, Op, Slot, Spot,
    Traversal, is_float_valued,
};
use crate::{LoweringError, is_integer};
use checkpoint::{Clock, Pass};

/// The variants of a branch's record: nothing yet, then one per arm.
const VARIANTS: [&str; 3] = ["Empty", "Then", "Else"];

/// A value the forward pass keeps for the reverse pass.
#[derive(Clone)]
pub(super) struct Kept {
    pub(super) name: String,
    pub(super) ty: HirType,
    /// The borrow this is a copy of the referent of, for one no second run may take again.
    lent: Option<Leaf>,
}

impl Kept {
    pub(super) fn new(name: &str, ty: &HirType) -> Self {
        Self {
            name: name.to_string(),
            ty: ty.clone(),
            lent: None,
        }
    }
}

/// What the forward pass does for one construct because its reverse pass was emitted.
enum Record {
    /// The enum's name and what each arm keeps in it.
    Branch(String, [Vec<Kept>; 2]),
    /// What each iteration pushes.
    Loop(Vec<Kept>),
    Call(Pair),
    /// A block run again has a reverse pass, for which its loops keep states.
    Checkpoint,
}

/// One derivative being emitted over one tape.
pub(super) struct Sweep<'s, 'f> {
    functions: &'s Functions<'f>,
    /// The `@grad` function a refusal names.
    root: &'s str,
    active: &'s HashSet<String>,
    /// By a construct's record name, or a call's entry.
    records: HashMap<String, Record>,
    /// The stacks the forward pass pushes onto, declared at the function's top.
    pub(super) stacks: Vec<Kept>,
    pass: Pass,
    /// The clock of the outermost loop being run with states.
    clock: Option<Clock>,
    /// Whether the code being undone was just run again, so its loops may have states.
    reruns: bool,
    /// The loops that may have states, by record name.
    segmented: HashSet<String>,
    /// The constructs being undone, outermost first.
    frames: Vec<Frame>,
    /// The slots of the loops being undone that the iteration's number gives back.
    counters: HashSet<String>,
    /// The inputs whose adjoint the function adds into a tensor it is lent, each with the
    /// parameter borrowing it.
    pub(super) lent: HashMap<String, Running>,
}

/// A running sum: its binding, and that binding's type, a tensor's borrow for one lent.
type Running = (String, HirType);

/// A construct being undone: the values its own tapes bind, and the running sum of each
/// value outside it that no construct around it binds.
struct Frame {
    bound: HashSet<String>,
    /// Whether it is a block run again, which must change no result: it sums nothing itself, so
    /// that what it sends out is added in the order the same code without it adds.
    block: bool,
    sums: BTreeMap<String, (Leaf, String)>,
    /// The values outside a branch whose adjoint each of its arms gives back whole.
    turned: HashSet<String>,
}

/// A value bound by a tape at its own level.
struct Local {
    kept: Kept,
    /// How to have it again without keeping it: a borrow, or an element whose tensor and
    /// position the reverse pass still has.
    again: Option<HirExpr>,
}

/// The value each slot is given at the end of an arm or an iteration, and the names moved.
struct Settled {
    values: Vec<Option<HirExpr>>,
    moved: HashSet<String>,
}

impl<'s, 'f> Sweep<'s, 'f> {
    pub(super) fn new(
        functions: &'s Functions<'f>,
        root: &'s str,
        active: &'s HashSet<String>,
    ) -> Self {
        Self {
            functions,
            root,
            active,
            records: HashMap::new(),
            stacks: Vec::new(),
            pass: Pass::Records,
            clock: None,
            reruns: false,
            segmented: HashSet::new(),
            frames: Vec::new(),
            counters: HashSet::new(),
            lent: HashMap::new(),
        }
    }

    /// Start undoing a construct whose tapes bind `bound`.
    fn enter<'n>(&mut self, bound: impl Iterator<Item = &'n str>, block: bool) {
        self.frames.push(Frame {
            block,
            bound: bound.map(str::to_string).collect(),
            sums: BTreeMap::new(),
            turned: HashSet::new(),
        });
    }

    /// Whether the pass being emitted takes the whole adjoint of `value` from a construct in
    /// it. Further out it would be added to a sum, which an element store adds one number to.
    fn is_passed_on(&self, value: &Leaf) -> bool {
        value.var_name().is_some_and(|name| {
            self.active.contains(name)
                && match self.frames.last() {
                    Some(frame) => frame.bound.contains(name) || frame.turned.contains(name),
                    None => !self.lent.contains_key(name),
                }
        })
    }

    /// Declare the running sums of the construct just undone, whose statements are still to be
    /// emitted, and hand them to the pass around it.
    fn leave(&mut self, em: &mut Emitter, adjoints: &mut Adjoints) -> Result<(), LoweringError> {
        let sums = self.frames.pop().map(|frame| frame.sums);
        for (target, name) in sums.unwrap_or_default().into_values() {
            let zero = emit::zero_like(&target, em.span())?;
            em.declare_mut(name.clone(), zero);
            let ty = target.value_ty().clone();
            adjoints.add(&target, Leaf::Var { name, ty });
        }
        Ok(())
    }

    /// The running sum a contribution to `target` goes into, `None` for a value of the pass
    /// being emitted.
    fn running(&mut self, em: &mut Emitter, target: &Leaf) -> Option<Running> {
        let name = target.var_name()?;
        let binds = |frame: &Frame| frame.bound.contains(name);
        let depth = self.frames.iter().rposition(binds).map_or(0, |at| at + 1);
        if depth == 0
            && let Some(lent) = self.lent.get(name)
        {
            return Some(lent.clone());
        }
        let frame = self.frames.iter_mut().skip(depth).find(|f| !f.block)?;
        let (_, running) = frame
            .sums
            .entry(name.to_string())
            .or_insert_with(|| (target.clone(), em.fresh()));
        Some((running.clone(), target.value_ty().clone()))
    }

    /// Add what `inner` still holds, which is everything sent outside the nested tape, to the
    /// running sums.
    fn collect(&mut self, em: &mut Emitter, inner: &mut Adjoints) -> Result<(), LoweringError> {
        for target in inner.pending() {
            let Some((name, ty)) = self.running(em, &target) else {
                return Err(LoweringError::Malformed {
                    detail: "derivative transform: an adjoint with nowhere to go".to_string(),
                });
            };
            inner.deposit(em, &target, (&name, &ty))?;
        }
        Ok(())
    }

    /// Put in front of `reverse` the borrows it reads that `nodes` bound, taken again, and
    /// give the other values of `nodes` and `more` it reads, in a fixed order.
    pub(super) fn kept(
        &self,
        em: &Emitter,
        nodes: &[Node],
        more: &[Kept],
        reverse: &mut Vec<HirStmt>,
    ) -> Vec<Kept> {
        let mut reads = Reads::of(reverse);
        let mut kept = Vec::new();
        let mut again = Vec::new();
        for local in self.locals(em.span(), nodes).into_iter().rev() {
            if !reads.names.contains(&local.kept.name) {
                continue;
            }
            match local.again {
                Some(borrow) => {
                    let borrow = match lent_by_a_call(&local.kept, &borrow) {
                        Some((copy, borrow)) => {
                            kept.push(copy);
                            borrow
                        }
                        None => borrow,
                    };
                    reads.add(&borrow);
                    again.push(HirStmt::VarDecl {
                        name: local.kept.name,
                        ty: local.kept.ty,
                        init: Some(borrow),
                        mutable: false,
                        span: em.span(),
                    });
                }
                None => kept.push(local.kept),
            }
        }
        kept.reverse();
        kept.extend(
            more.iter()
                .filter(|kept| reads.names.contains(&kept.name))
                .cloned(),
        );
        again.reverse();
        let _ = reverse.splice(0..0, again);
        kept
    }

    /// Whether the element of `object` at `at` can be read a second time where the constructs
    /// being undone are, for less than storing it once per iteration costs: the tensor belongs
    /// to the function, and the position is fixed or counts a loop.
    fn reads_again(&self, object: &Leaf, at: &Spot) -> bool {
        let outside = |name: &str| !self.frames.iter().any(|frame| frame.bound.contains(name));
        let had = |leaf: &Leaf| match leaf {
            Leaf::Const(_) => true,
            Leaf::Var { name, .. } => self.counters.contains(name) || outside(name),
            _ => false,
        };
        !self.frames.is_empty()
            && object.var_name().is_some_and(outside)
            && match at {
                Spot::Axes(positions) => positions.iter().all(had),
                Spot::Flat(at) => had(at),
                Spot::Region(_) => false,
            }
    }

    /// Everything `nodes` binds at its own level, in order.
    fn locals(&self, span: Span, nodes: &[Node]) -> Vec<Local> {
        let mut locals = Vec::with_capacity(nodes.len());
        let mut bind = |name: &str, ty: &HirType, again: Option<HirExpr>| {
            let kept = Kept::new(name, ty);
            locals.push(Local { kept, again });
        };
        for node in nodes {
            match node {
                Node::Entry(entry) => {
                    let again = match (&entry.op, &entry.ty) {
                        (Op::Constant(borrow), HirType::Reference { .. }) => Some(borrow.clone()),
                        (Op::Read { object, at }, _) if self.reads_again(object, at) => {
                            let kind = HirExprKind::TensorIndex {
                                object: Box::new(emit::operand(object, span)),
                                axes: at.axes(span),
                            };
                            Some(HirExpr::new(kind, entry.ty.clone(), span))
                        }
                        _ => None,
                    };
                    bind(&entry.name, &entry.ty, again);
                    if let Some(Record::Call(Pair {
                        record: Some(ty), ..
                    })) = self.records.get(&entry.name)
                    {
                        bind(&record_of(entry), ty, None);
                    }
                }
                Node::Branch(branch) => {
                    for slot in &branch.merges {
                        bind(&slot.name, &slot.ty, None);
                    }
                    match self.records.get(&branch.record) {
                        Some(Record::Branch(name, _)) => {
                            bind(&branch.record, &HirType::Enum(name.clone()), None);
                        }
                        Some(Record::Checkpoint) => {
                            for states in checkpoint::states(self, branch) {
                                bind(&states.name, &states.ty, None);
                            }
                        }
                        _ => {}
                    }
                }
                Node::Loop(looped) => {
                    for carried in &looped.carried {
                        bind(&carried.slot.name, &carried.slot.ty, None);
                    }
                    bind(&looped.count, &HirType::I64, None);
                    for name in self.run_names(looped) {
                        bind(&name, &HirType::I64, None);
                    }
                }
            }
        }
        locals
    }

    /// Emit the forward computation of `nodes`, with every operand borrowed, keeping what
    /// the reverse pass emitted before it reads.
    pub(super) fn forward(
        &mut self,
        em: &mut Emitter,
        nodes: &[Node],
    ) -> Result<(), LoweringError> {
        for node in nodes {
            match node {
                // A `@no_grad` call returning nothing is run for its effect.
                Node::Entry(entry) if entry.ty == HirType::Void => {
                    let call = replay(em, entry)?;
                    em.push(HirStmt::Expr(call));
                }
                Node::Entry(entry) => match &entry.op {
                    Op::Call(call) => self.forward_call(em, entry, call),
                    Op::Write {
                        object,
                        at,
                        value,
                        add,
                        replaces,
                    } => {
                        let start = match replaces {
                            true => emit::copied(object, em.span()),
                            false => emit::operand_owned(object, em.span()),
                        };
                        em.declare_mut(entry.name.clone(), start);
                        let outer = em.at(entry.span);
                        em.write_element(&entry.name, &entry.ty, at, value, *add);
                        let _ = em.at(outer);
                    }
                    _ => {
                        let init = replay(em, entry)?;
                        em.declare(entry.name.clone(), init);
                    }
                },
                Node::Branch(branch) if branch.checkpoint => {
                    self.forward_checkpoint(em, branch)?;
                }
                Node::Branch(branch) => self.forward_branch(em, branch)?,
                Node::Loop(looped) => self.forward_loop(em, looped)?,
            }
        }
        Ok(())
    }

    /// What the pass being emitted keeps under `name`.
    fn record(&self, name: &str) -> Option<&Record> {
        self.records
            .get(name)
            .filter(|_| self.pass == Pass::Records)
    }

    fn forward_call(&mut self, em: &mut Emitter, entry: &Entry, call: &ChainedCall) {
        let span = entry.span;
        let Some(Record::Call(pair)) = self.record(&entry.name) else {
            let mut calls = self.functions.calls.borrow_mut();
            let forward = calls.forward(self.root, &call.signature, span);
            let value = emit::call(&forward, &call.inputs, Vec::new(), &entry.ty, span);
            em.declare(entry.name.clone(), value);
            return;
        };
        let Some(record) = &pair.record else {
            let value = emit::call(&pair.forward, &call.inputs, Vec::new(), &entry.ty, span);
            em.declare(entry.name.clone(), value);
            return;
        };
        let ty = HirType::Tuple(vec![entry.ty.clone(), record.clone()]);
        let both = em.fresh();
        em.declare(
            both.clone(),
            emit::call(&pair.forward, &call.inputs, Vec::new(), &ty, span),
        );
        let both = Leaf::Var { name: both, ty };
        em.declare_part(&entry.name, &both, 0, &entry.ty);
        em.declare_part(&record_of(entry), &both, 1, record);
    }

    fn forward_branch(&mut self, em: &mut Emitter, branch: &Branch) -> Result<(), LoweringError> {
        let span = em.span();
        let started = started(&branch.merges, &branch.arms);
        let record = match self.record(&branch.record) {
            Some(Record::Branch(name, kept)) => Some((name.clone(), kept.clone())),
            _ => None,
        };
        let variant = |tag: usize, name: &str, payload: Vec<HirExpr>| {
            let kind = HirExprKind::EnumConstruct {
                enum_name: name.to_string(),
                variant: VARIANTS[tag].to_string(),
                tag: tag as u32,
                payload,
            };
            HirExpr::new(kind, HirType::Enum(name.to_string()), span)
        };
        let merges: Vec<&Slot> = branch.merges.iter().collect();
        let mut blocks = Vec::with_capacity(branch.arms.len());
        for (index, arm) in branch.arms.iter().enumerate() {
            let outs: Vec<Leaf> = (arm.outs.iter().zip(&started))
                .map(|(out, start)| match start {
                    Some(start) if start == out => Leaf::Unset,
                    _ => out.clone(),
                })
                .collect();
            let (block, ()) = em.nested(|em| {
                self.forward(em, &arm.nodes)?;
                let settled = settle(em, &merges, &outs, &arm.nodes)?;
                if let Some((name, kept)) = &record {
                    let payload = kept[index]
                        .iter()
                        .map(|kept| given(kept, settled.moved.contains(&kept.name), em))
                        .collect();
                    let built = variant(index + 1, name, payload);
                    let ty = built.ty.clone();
                    em.assign(&branch.record, &ty, built);
                }
                assign(em, &merges, settled);
                Ok(())
            })?;
            blocks.push(block);
        }
        for (slot, start) in merges.iter().zip(&started) {
            let initial = match start {
                Some(start) => {
                    let held = em.snapshot(start)?;
                    // The slot holds the same value until an arm's last statements set it, so
                    // no arm keeps the one it started from alive.
                    if let Some(from) = start.var_name()
                        && !blocks
                            .iter_mut()
                            .any(|block| Reads::of(block).captured.contains(from))
                    {
                        for block in &mut blocks {
                            names::rename(block, from, &slot.name);
                        }
                    }
                    emit::operand_owned(&held, span)
                }
                None => em.zero(&slot.ty)?,
            };
            em.declare_mut(slot.name.clone(), initial);
        }
        if let Some((name, _)) = &record {
            em.declare_mut(branch.record.clone(), variant(0, name, Vec::new()));
        }
        push_if(em, &branch.condition, blocks, branch.span)
    }

    /// Declare `looped`'s slots, holding what they do before the loop, and its counter.
    fn enter_loop(&self, em: &mut Emitter, looped: &Loop) -> Result<(), LoweringError> {
        for carried in &looped.carried {
            let initial = em.snapshot(&carried.entry)?;
            em.declare_mut(
                carried.slot.name.clone(),
                emit::operand_owned(&initial, em.span()),
            );
        }
        em.declare_mut(looped.count.clone(), em.count(0));
        Ok(())
    }

    fn forward_loop(&mut self, em: &mut Emitter, looped: &Loop) -> Result<(), LoweringError> {
        self.enter_loop(em, looped)?;
        let kept = match self.record(&looped.record) {
            Some(Record::Loop(kept)) => kept.clone(),
            _ => Vec::new(),
        };
        if self.pass != Pass::Alone && self.segmented.contains(&looped.record) {
            return self.forward_segments(em, looped, &kept);
        }
        self.run_loop(em, looped, &kept, Vec::new())
    }

    /// `loop { condition; if !test { break }; first; iteration }`, each iteration pushing
    /// `kept`.
    fn run_loop(
        &mut self,
        em: &mut Emitter,
        looped: &Loop,
        kept: &[Kept],
        first: Vec<HirStmt>,
    ) -> Result<(), LoweringError> {
        let span = em.span();
        let (body, ()) = em.nested(|em| {
            self.forward(em, &looped.condition)?;
            let stop = HirStmt::Break {
                label: None,
                value: None,
                span,
            };
            let finished = HirExpr::new(
                HirExprKind::Unary {
                    op: UnaryOp::Not,
                    operand: Box::new(emit::operand(&looped.test, span)),
                },
                HirType::Bool,
                span,
            );
            em.push(HirStmt::If {
                condition: finished,
                then_block: vec![stop],
                else_if_blocks: Vec::new(),
                else_block: None,
                span,
            });
            em.stmts.extend(first);
            self.run_iteration(em, looped, kept)
        })?;
        em.push(HirStmt::Expr(HirExpr::new(
            HirExprKind::Loop { label: None, body },
            HirType::Void,
            looped.span,
        )));
        Ok(())
    }

    /// One iteration of `looped`: its body, `kept` pushed, and the slots given their next
    /// values.
    fn run_iteration(
        &mut self,
        em: &mut Emitter,
        looped: &Loop,
        kept: &[Kept],
    ) -> Result<(), LoweringError> {
        let slots: Vec<&Slot> = looped.carried.iter().map(|carried| &carried.slot).collect();
        let (body, ()) = em.nested(|em| self.forward(em, &looped.body))?;
        let (mut left, ()) = em.nested(|em| {
            let settled = settle(em, &slots, &looped.outs, &looped.body)?;
            if !kept.is_empty() {
                // A slot about to be given its next value hands over the one it holds.
                let stays: HashSet<&str> = slots
                    .iter()
                    .zip(&settled.values)
                    .filter(|(_, value)| value.is_none())
                    .map(|(slot, _)| slot.name.as_str())
                    .collect();
                let parts: Vec<HirExpr> = kept
                    .iter()
                    .map(|kept| {
                        let read = settled.moved.contains(&kept.name)
                            || stays.contains(kept.name.as_str());
                        given(kept, read, em)
                    })
                    .collect();
                let ty = stacked(kept.iter().map(|kept| kept.ty.clone()));
                em.push_onto(&looped.record, &ty, parts);
            }
            assign(em, &slots, settled);
            em.step(&looped.count, 1);
            Ok(())
        })?;
        // A second run is for its records and slots alone.
        em.stmts.extend(
            match self.pass == Pass::Records && self.segmented.contains(&looped.record) {
                true => checkpoint::read_only(body, &mut left),
                false => body,
            },
        );
        em.stmts.extend(left);
        Ok(())
    }

    /// Sweep `nodes` backwards. `adjoints` holds the contributions reaching their values and
    /// receives those their operands are sent.
    pub(super) fn reverse(
        &mut self,
        em: &mut Emitter,
        nodes: &[Node],
        adjoints: &mut Adjoints,
    ) -> Result<(), LoweringError> {
        for node in nodes.iter().rev() {
            match node {
                Node::Entry(entry) if entry.active => {
                    if let Op::Call(call) = &entry.op {
                        self.reverse_call(em, entry, call, adjoints)?;
                        continue;
                    }
                    let Some(adjoint) = adjoints.materialize(em, &entry.name, &entry.ty)? else {
                        continue;
                    };
                    if let Op::Traverse(traversal) = &entry.op {
                        self.reverse_traversal(em, traversal, &adjoint, adjoints)?;
                        continue;
                    }
                    rules::propagate(em, entry, &adjoint, self.active, adjoints)?;
                }
                Node::Entry(_) => {}
                Node::Branch(branch) if branch.checkpoint => {
                    self.reverse_checkpoint(em, branch, adjoints)?;
                }
                Node::Branch(branch) => self.reverse_branch(em, branch, adjoints)?,
                Node::Loop(looped) => self.reverse_loop(em, looped, adjoints)?,
            }
        }
        Ok(())
    }

    /// A chained call undone: its reverse function takes back the record its forward one
    /// returned.
    fn reverse_call(
        &mut self,
        em: &mut Emitter,
        entry: &Entry,
        call: &ChainedCall,
        adjoints: &mut Adjoints,
    ) -> Result<(), LoweringError> {
        let parts = result_parts(&entry.name, &entry.ty);
        let mut seeds = Vec::with_capacity(parts.len());
        for (name, ty) in &parts {
            seeds.push(adjoints.materialize(em, name, ty)?);
        }
        if seeds.iter().all(Option::is_none) {
            return Ok(());
        }
        let span = em.span();
        let mut seeded = Vec::with_capacity(seeds.len());
        for (seed, (_, ty)) in seeds.into_iter().zip(&parts) {
            seeded.push(match seed {
                Some(seed) => emit::operand_owned(&seed, span),
                None => em.zero(ty)?,
            });
        }
        let lent = self.lend(em, &call.inputs, &call.active);
        let lends: Vec<usize> = lent.iter().map(|(index, _)| *index).collect();
        let returned: Vec<usize> = call
            .active
            .iter()
            .copied()
            .filter(|index| !lends.contains(index))
            .collect();
        let types: Vec<HirType> = returned
            .iter()
            .map(|index| call.inputs[*index].value_ty().clone())
            .collect();
        let ty = callee::returned(types.clone());
        let borrows = lent.into_iter().map(|(_, borrow)| borrow);
        let wanted = callee::Active {
            inputs: &call.active,
            lent: &lends,
        };
        let pair = callee::pair(self.functions, self.root, &call.signature, wanted, span)?;
        let inputs: Vec<Leaf> = call
            .inputs
            .iter()
            .zip(&pair.reads)
            .filter(|(_, read)| **read)
            .map(|(input, _)| input.clone())
            .collect();
        let mut moved = Vec::with_capacity(seeded.len() + 1);
        if let Some(ty) = &pair.record {
            let name = HirExprKind::Variable(record_of(entry));
            moved.push(HirExpr::new(name, ty.clone(), span));
        }
        moved.extend(seeded);
        moved.extend(borrows);
        let reverse = pair.reverse.clone();
        let _ = self.records.insert(entry.name.clone(), Record::Call(pair));
        let result = em.call(&reverse, &inputs, moved, ty);
        for (index, contribution) in returned.iter().zip(parts_of(em, &result, types)) {
            adjoints.add(&call.inputs[*index], contribution);
        }
        Ok(())
    }

    /// The tensors among `inputs` at `active` whose adjoint a reverse function called here adds
    /// into its running sum, each with the borrow of that sum. One sum is lent once per call,
    /// since two `&mut` of it may not overlap.
    fn lend(
        &mut self,
        em: &mut Emitter,
        inputs: &[Leaf],
        active: &[usize],
    ) -> Vec<(usize, HirExpr)> {
        let mut lent: Vec<(usize, HirExpr)> = Vec::new();
        for index in active {
            let input = &inputs[*index];
            if !matches!(input.value_ty(), HirType::Tensor { .. }) {
                continue;
            }
            let Some((name, ty)) = self.running(em, input) else {
                continue;
            };
            let borrow = emit::lent(&name, &ty, em.span());
            if !lent.iter().any(|(_, other)| *other == borrow) {
                lent.push((*index, borrow));
            }
        }
        lent
    }

    /// A `.map` or `.zip` undone: one loop over the elements, each calling the function's joint
    /// function once for the partials of every active input. An element's is added at its
    /// position, a capture's to the sum over the elements.
    fn reverse_traversal(
        &mut self,
        em: &mut Emitter,
        traversal: &Traversal,
        adjoint: &Leaf,
        adjoints: &mut Adjoints,
    ) -> Result<(), LoweringError> {
        let span = em.span();
        let tensors: Vec<&Leaf> = std::iter::once(&traversal.receiver)
            .chain(&traversal.other)
            .collect();
        let position = em.fresh();
        let at = Spot::Flat(Leaf::Var {
            name: position.clone(),
            ty: HirType::U64,
        });
        // The loop binds nothing a contribution could go to.
        self.enter(std::iter::empty(), false);
        let (body, ()) = em.nested(|em| {
            let elements = tensors.iter().map(|tensor| em.read_element(tensor, &at));
            let mut inputs: Vec<Leaf> = elements.collect();
            inputs.extend(traversal.captures.iter().cloned());
            let captures: Vec<usize> = traversal
                .active
                .iter()
                .copied()
                .filter(|index| *index >= tensors.len())
                .collect();
            let lent = self.lend(em, &inputs, &captures);
            let lends: Vec<usize> = lent.iter().map(|(index, _)| *index).collect();
            let returned: Vec<usize> = traversal
                .active
                .iter()
                .copied()
                .filter(|index| !lends.contains(index))
                .collect();
            let types: Vec<HirType> = returned
                .iter()
                .map(|index| inputs[*index].value_ty().clone())
                .collect();
            let wanted = callee::Active {
                inputs: &traversal.active,
                lent: &lends,
            };
            let mut calls = self.functions.calls.borrow_mut();
            let joint = calls.joint(self.root, &traversal.signature, wanted, span);
            drop(calls);
            let seed = em.read_element(adjoint, &at);
            let mut moved = vec![emit::operand_owned(&seed, span)];
            moved.extend(lent.into_iter().map(|(_, borrow)| borrow));
            let result = em.call(&joint, &inputs, moved, callee::returned(types.clone()));
            for (index, partial) in returned.iter().zip(parts_of(em, &result, types)) {
                let target = tensors.get(*index).copied().unwrap_or(&inputs[*index]);
                let Some((name, ty)) = self.running(em, target) else {
                    return Err(LoweringError::Malformed {
                        detail: "derivative transform: a partial with nowhere to go".to_string(),
                    });
                };
                match *index < tensors.len() {
                    true => em.write_element(&name, &ty, &at, &partial, true),
                    false => em.add_into(&name, &ty, &partial)?,
                }
            }
            Ok(())
        })?;
        self.leave(em, adjoints)?;
        em.for_each(
            position,
            emit::element_count(&traversal.receiver, span),
            body,
        );
        Ok(())
    }

    /// Seed `inner` with `seed`, the adjoint of a value an arm or a loop body leaves in
    /// `out`, which the nested pass takes over.
    fn seed(&self, em: &mut Emitter, inner: &mut Adjoints, out: &Leaf, seed: &Leaf) {
        if !out.var_name().is_some_and(|n| self.active.contains(n)) {
            return;
        }
        let taken = em.take(seed);
        inner.add(out, taken);
    }

    fn reverse_branch(
        &mut self,
        em: &mut Emitter,
        branch: &Branch,
        adjoints: &mut Adjoints,
    ) -> Result<(), LoweringError> {
        let mut seeds = Vec::new();
        for (index, slot) in branch.merges.iter().enumerate() {
            if !slot.active {
                continue;
            }
            if let Some(adjoint) = adjoints.materialize(em, &slot.name, &slot.ty)? {
                seeds.push((index, adjoint));
            }
        }
        if seeds.is_empty() {
            return Ok(());
        }
        let span = em.span();
        // The adjoint of a slot turns into that of the tensor it started from in place, as a
        // loop's does: a sum would be a whole tensor per branch.
        let mut turned = Vec::new();
        for (slot, start) in started(&branch.merges, &branch.arms)
            .into_iter()
            .enumerate()
        {
            let Some(start) = start.filter(|start| self.is_passed_on(start)) else {
                continue;
            };
            if let Some((_, adjoint)) = seeds.iter_mut().find(|(index, _)| *index == slot) {
                let name = em.fresh();
                em.declare_mut(name.clone(), emit::operand_owned(adjoint, span));
                let ty = adjoint.ty().clone();
                *adjoint = Leaf::Var { name, ty };
                turned.push((start, adjoint.clone()));
            }
        }
        let arms = branch.arms.iter();
        self.enter(arms.flat_map(|arm| declared(&arm.nodes)), false);
        if let Some(frame) = self.frames.last_mut() {
            let names = turned.iter().filter_map(|(start, _)| start.var_name());
            frame.turned = names.map(str::to_string).collect();
        }
        let mut blocks = Vec::with_capacity(branch.arms.len());
        let mut kept: [Vec<Kept>; 2] = Default::default();
        for (arm, kept) in branch.arms.iter().zip(&mut kept) {
            let (mut block, ()) = em.nested(|em| {
                let mut inner = Adjoints::default();
                for (index, adjoint) in &seeds {
                    self.seed(em, &mut inner, &arm.outs[*index], adjoint);
                }
                self.reverse(em, &arm.nodes, &mut inner)?;
                for (start, running) in &turned {
                    let (Some(name), Some(into)) = (start.var_name(), running.var_name()) else {
                        continue;
                    };
                    let before = match inner.materialize(em, name, start.ty())? {
                        Some(adjoint) => emit::operand_owned(&adjoint, span),
                        None => emit::zero_like(start, span)?,
                    };
                    em.assign(into, start.ty(), before);
                }
                self.collect(em, &mut inner)
            })?;
            // A value the arm leaves in a slot is read there instead of being kept twice.
            let reads = Reads::of(&mut block);
            let mut seen = HashSet::new();
            for (slot, out) in branch.merges.iter().zip(&arm.outs) {
                if let Leaf::Var { name, ty } = out
                    && *ty == slot.ty
                    && reads.names.contains(name)
                    && !reads.captured.contains(name)
                    && declared(&arm.nodes).contains(name.as_str())
                    && seen.insert(name)
                {
                    names::rename(&mut block, name, &slot.name);
                }
            }
            *kept = self.kept(em, &arm.nodes, &[], &mut block);
            blocks.push(block);
        }
        self.leave(em, adjoints)?;
        for (start, running) in turned {
            adjoints.add(&start, running);
        }
        if kept.iter().all(Vec::is_empty) {
            return push_if(em, &branch.condition, blocks, branch.span);
        }
        let name = self.functions.calls.borrow_mut().arms(|name| {
            let variant = |name: &str, kept: &[Kept]| HirEnumVariant {
                name: name.to_string(),
                fields: kept
                    .iter()
                    .map(|kept| HirEnumField {
                        name: None,
                        ty: kept.ty.clone(),
                    })
                    .collect(),
                span,
            };
            HirItem::Enum(HirEnum {
                name,
                variants: vec![
                    variant(VARIANTS[0], &[]),
                    variant(VARIANTS[1], &kept[0]),
                    variant(VARIANTS[2], &kept[1]),
                ],
                span,
            })
        });
        let arms = blocks
            .into_iter()
            .zip(&kept)
            .enumerate()
            .map(|(index, (stmts, kept))| HirMatchArm {
                tests: vec![HirMatchTest::Tag {
                    tag: index as u32 + 1,
                }],
                bindings: kept
                    .iter()
                    .enumerate()
                    .map(|(slot, kept)| {
                        HirMatchBinding::of_payload_slot(kept.name.clone(), kept.ty.clone(), slot)
                    })
                    .collect(),
                guard: None,
                body: HirExpr::new(HirExprKind::Block { stmts }, HirType::Void, span),
            })
            .collect();
        let scrutinee = HirExprKind::Variable(branch.record.clone());
        let scrutinee = HirExpr::new(scrutinee, HirType::Enum(name.clone()), span);
        let matched = HirExprKind::Match {
            scrutinee: Box::new(scrutinee),
            arms,
        };
        em.push(HirStmt::Expr(HirExpr::new(matched, HirType::Void, span)));
        let _ = self
            .records
            .insert(branch.record.clone(), Record::Branch(name, kept));
        Ok(())
    }

    fn reverse_loop(
        &mut self,
        em: &mut Emitter,
        looped: &Loop,
        adjoints: &mut Adjoints,
    ) -> Result<(), LoweringError> {
        let mut after = Vec::new();
        for (index, carried) in looped.carried.iter().enumerate() {
            let slot = &carried.slot;
            if slot.active {
                after.push((index, adjoints.materialize(em, &slot.name, &slot.ty)?));
            }
        }
        if after.iter().all(|(_, adjoint)| adjoint.is_none()) {
            return Ok(());
        }
        let span = em.span();
        // The adjoint of each active carried value at the iteration boundary the sweep has
        // reached, starting from the loop's exit.
        let mut running = Vec::with_capacity(after.len());
        for (index, adjoint) in after {
            let init = match adjoint {
                Some(adjoint) => emit::operand_owned(&adjoint, span),
                None => emit::zero_like(&looped.carried[index].slot.leaf(), span)?,
            };
            let name = em.fresh();
            em.declare_mut(name.clone(), init);
            running.push((index, name));
        }

        let countdown = em.fresh();
        let remaining = HirExpr::new(
            HirExprKind::Variable(looped.count.clone()),
            HirType::I64,
            span,
        );
        em.declare_mut(countdown.clone(), remaining);
        let counters: Vec<&Carried> = looped
            .carried
            .iter()
            .zip(&looped.outs)
            .filter(|(carried, out)| counts(carried, out, &looped.body))
            .map(|(carried, _)| carried)
            .collect();
        self.counters
            .extend(counters.iter().map(|c| c.slot.name.clone()));
        let slots = looped.carried.iter().map(|c| c.slot.name.as_str());
        self.enter(slots.chain(declared(&looped.body)), false);
        let (mut body, ()) = em.nested(|em| {
            let mut inner = Adjoints::default();
            for (index, name) in &running {
                let adjoint = Leaf::Var {
                    name: name.clone(),
                    ty: looped.carried[*index].slot.ty.clone(),
                };
                self.seed(em, &mut inner, &looped.outs[*index], &adjoint);
            }
            self.reverse(em, &looped.body, &mut inner)?;
            for (index, name) in &running {
                let slot = &looped.carried[*index].slot;
                let before = match inner.materialize(em, &slot.name, &slot.ty)? {
                    Some(adjoint) => emit::operand_owned(&adjoint, span),
                    None => emit::zero_like(&slot.leaf(), span)?,
                };
                em.assign(name, &slot.ty, before);
            }
            self.collect(em, &mut inner)
        })?;

        // A tensor an iteration leaves in a slot is what the next one starts with, so it is
        // read from the record already taken back rather than kept a second time.
        let reads = Reads::of(&mut body);
        let mut seen = HashSet::new();
        for (carried, out) in looped.carried.iter().zip(&looped.outs) {
            let slot = &carried.slot;
            if let Leaf::Var { name, ty } = out
                && *ty == slot.ty
                && matches!(ty, HirType::Tensor { .. })
                && reads.names.contains(name)
                && !reads.captured.contains(name)
                && declared(&looped.body).contains(name.as_str())
                && seen.insert(name)
            {
                let left = em.fresh();
                let last = em.snapshot(&slot.leaf())?;
                em.declare_mut(left.clone(), emit::operand_owned(&last, span));
                names::rename(&mut body, name, &left);
                body.push(HirStmt::Assign {
                    place: neuro_hir::HirPlace::Var {
                        name: left,
                        ty: ty.clone(),
                    },
                    value: emit::operand_owned(&slot.leaf(), span),
                    span,
                });
            }
        }
        let slots: Vec<Kept> = looped
            .carried
            .iter()
            .filter(|carried| !self.counters.contains(&carried.slot.name))
            .map(|carried| Kept::new(&carried.slot.name, &carried.slot.ty))
            .collect();
        let kept = self.kept(em, &looped.body, &slots, &mut body);
        let reads = Reads::of(&mut body);
        for carried in counters {
            let slot = &carried.slot;
            if reads.names.contains(&slot.name) {
                body.insert(0, em.counted(slot, &carried.entry, &countdown));
            }
        }
        let _ = self
            .records
            .insert(looped.record.clone(), Record::Loop(kept.clone()));
        let from = if self.reruns {
            let _ = self.segmented.insert(looped.record.clone());
            Some(self.begin_segments(em, looped)?)
        } else {
            None
        };
        let (mut undone, ()) = em.nested(|em| {
            if let Some(from) = &from {
                self.refill(em, looped, &kept, (&countdown, from))?;
            }
            em.step(&countdown, -1);
            if !kept.is_empty() {
                let ty = stacked(kept.iter().map(|kept| kept.ty.clone()));
                let record = em.take_last(&looped.record, &ty);
                for (index, kept) in kept.iter().enumerate() {
                    em.declare_part(&kept.name, &record, index, &kept.ty);
                }
                self.stacks.push(Kept::new(&looped.record, &ty));
            }
            Ok(())
        })?;
        undone.extend(body);
        self.leave(em, adjoints)?;
        em.push(HirStmt::While {
            label: None,
            condition: em.compare(BinaryOp::Greater, &countdown, None),
            body: undone,
            span,
        });
        for (index, name) in running {
            let carried = &looped.carried[index];
            if carried
                .entry
                .var_name()
                .is_some_and(|entry| self.active.contains(entry))
            {
                let adjoint = Leaf::Var {
                    name,
                    ty: carried.slot.ty.clone(),
                };
                adjoints.add(&carried.entry, adjoint);
            }
        }
        Ok(())
    }
}

/// Whether `carried`, given `out` by `body`, is its first value plus the iteration's number.
/// A signed counter that starts below zero can be further from its start than its type
/// reaches, so only one that starts at a literal it cannot be is recognised.
fn counts(carried: &Carried, out: &Leaf, body: &[Node]) -> bool {
    let from = |leaf: &Leaf| match leaf {
        Leaf::Const(expr) => match &expr.kind {
            HirExprKind::Literal(Literal::Integer(value, _)) => Some(*value),
            _ => None,
        },
        _ => None,
    };
    let ty = &carried.slot.ty;
    let unsigned = matches!(ty, HirType::U8 | HirType::U16 | HirType::U32 | HirType::U64);
    (unsigned || (is_integer(ty) && from(&carried.entry).is_some_and(|value| value >= 0)))
        && body.iter().any(|node| match node {
            Node::Entry(entry) => {
                out.var_name() == Some(entry.name.as_str())
                    && matches!(&entry.op, Op::Binary { op: BinaryOp::Add, left, right }
                        if left.var_name() == Some(carried.slot.name.as_str())
                            && from(right) == Some(1))
            }
            _ => false,
        })
}

/// For a borrow a `@no_grad` call returned, which runs once: a copy of the tensor or string
/// it lends, and the borrow of that copy to read in its place.
fn lent_by_a_call(borrow: &Kept, made: &HirExpr) -> Option<(Kept, HirExpr)> {
    let HirExprKind::Call { callee, .. } = &made.kind else {
        return None;
    };
    let ty = borrow.ty.referent();
    if !matches!(callee.kind, HirExprKind::Variable(_))
        || !matches!(ty, HirType::Tensor { .. } | HirType::String)
    {
        return None;
    }
    let name = format!("{}_lent", borrow.name);
    let read = HirExpr::new(HirExprKind::Variable(name.clone()), ty.clone(), made.span);
    let kind = HirExprKind::Reference {
        operand: Box::new(read),
        mutable: false,
    };
    let copy = Kept {
        name,
        ty: ty.clone(),
        lent: Some(Leaf::Var {
            name: borrow.name.clone(),
            ty: borrow.ty.clone(),
        }),
    };
    Some((copy, HirExpr::new(kind, borrow.ty.clone(), made.span)))
}

/// The `Vec` holding one tuple of `parts` per push.
fn stacked(parts: impl Iterator<Item = HirType>) -> HirType {
    HirType::Collection {
        kind: HirCollectionKind::Vec,
        args: vec![HirType::Tuple(parts.collect())],
    }
}

/// The binding holding the record the chained call `entry` returned. No tape name ends so.
fn record_of(entry: &Entry) -> String {
    format!("{}_record", entry.name)
}

/// The float parts of a call's result under the names their adjoints are collected by: the
/// result itself, or each float element of a tuple.
fn result_parts(name: &str, ty: &HirType) -> Vec<(String, HirType)> {
    let HirType::Tuple(elements) = ty else {
        return vec![(name.to_string(), ty.clone())];
    };
    elements
        .iter()
        .enumerate()
        .filter(|(_, ty)| is_float_valued(ty))
        .map(|(index, ty)| (rules::part_name(name, index), ty.clone()))
        .collect()
}

/// `kept` as its record takes it: moved, or copied when something `still_reads` it.
pub(super) fn given(kept: &Kept, still_reads: bool, em: &Emitter) -> HirExpr {
    if let Some(lent) = &kept.lent {
        return emit::copied(lent, em.span());
    }
    let leaf = Leaf::Var {
        name: kept.name.clone(),
        ty: kept.ty.clone(),
    };
    if still_reads {
        return emit::copied(&leaf, em.span());
    }
    emit::operand_owned(&leaf, em.span())
}

/// The tensor each of `slots` holds before its branch: the one an arm leaves there without
/// having made it, if any, so that arm copies nothing and no zeros are filled in for it. A loop
/// storing into one of two tensors would otherwise cost both of them whole per iteration.
fn started(slots: &[Slot], arms: &[Arm; 2]) -> Vec<Option<Leaf>> {
    let mut taken: Vec<Option<Leaf>> = Vec::with_capacity(slots.len());
    for (index, slot) in slots.iter().enumerate() {
        let start = arms.iter().find_map(|arm| match arm.outs.get(index)? {
            out @ Leaf::Var { name, ty }
                if ty == &slot.ty
                    && matches!(ty, HirType::Tensor { .. })
                    && !declared(&arm.nodes).contains(name.as_str())
                    && !taken.iter().flatten().any(|start| start == out) =>
            {
                Some(out.clone())
            }
            _ => None,
        });
        taken.push(start);
    }
    taken
}

/// The value each slot takes from `outs`, as a parallel assignment: every value is taken
/// before any slot changes, because one slot's new value may be another's old one.
///
/// A value `nodes` declared, used by no later slot, is moved; anything else is copied,
/// since it is still read after this block (a value of the enclosing tape) or is about
/// to be overwritten (a slot of the same loop). A borrow (a field read) is always copied,
/// since the slot owns its value.
fn settle(
    em: &mut Emitter,
    slots: &[&Slot],
    outs: &[Leaf],
    nodes: &[Node],
) -> Result<Settled, LoweringError> {
    let span = em.span();
    let locals = declared(nodes);
    let mut values = Vec::with_capacity(outs.len());
    let mut moves = HashSet::new();
    for (index, (slot, out)) in slots.iter().zip(outs).enumerate() {
        let name = out.var_name();
        // A path that leaves without setting the value leaves the slot as it is.
        if name == Some(slot.name.as_str()) || *out == Leaf::Unset {
            values.push(None);
            continue;
        }
        let borrowed = matches!(out.ty(), HirType::Reference { .. });
        let moved = name.filter(|name| {
            !borrowed
                && locals.contains(name)
                && !outs[index + 1..]
                    .iter()
                    .any(|later| later.var_name() == Some(name))
        });
        let owned = match moved {
            Some(name) => {
                let _ = moves.insert(name.to_string());
                out.clone()
            }
            None => em.snapshot(out)?,
        };
        values.push(Some(emit::operand_owned(&owned, span)));
    }
    Ok(Settled {
        values,
        moved: moves,
    })
}

fn assign(em: &mut Emitter, slots: &[&Slot], settled: Settled) {
    for (slot, value) in slots.iter().zip(settled.values) {
        if let Some(value) = value {
            em.assign(&slot.name, &slot.ty, value);
        }
    }
}

/// The names a tape binds at its own level: its entries and the slots of the branches
/// and loops it holds.
fn declared(nodes: &[Node]) -> HashSet<&str> {
    let mut names = HashSet::new();
    for node in nodes {
        match node {
            Node::Entry(entry) => {
                let _ = names.insert(entry.name.as_str());
            }
            Node::Branch(branch) => {
                names.extend(branch.merges.iter().map(|slot| slot.name.as_str()));
            }
            Node::Loop(looped) => {
                names.extend(looped.carried.iter().map(|c| c.slot.name.as_str()));
            }
        }
    }
    names
}

fn push_if(
    em: &mut Emitter,
    condition: &Leaf,
    blocks: Vec<Vec<HirStmt>>,
    span: Span,
) -> Result<(), LoweringError> {
    let Ok([then_block, else_block]) = <[Vec<HirStmt>; 2]>::try_from(blocks) else {
        return Err(LoweringError::Malformed {
            detail: "derivative transform: a branch without two arms".to_string(),
        });
    };
    em.push(HirStmt::If {
        condition: emit::operand(condition, span),
        then_block,
        else_if_blocks: Vec::new(),
        else_block: Some(else_block),
        span,
    });
    Ok(())
}

/// The forward computation of one tape entry, with every operand borrowed.
fn replay(em: &mut Emitter, entry: &Entry) -> Result<HirExpr, LoweringError> {
    let span = em.span();
    let read = |leaf: &Leaf| Box::new(emit::operand(leaf, span));
    let kind = match &entry.op {
        Op::Binary { op, left, right } => HirExprKind::Binary {
            op: *op,
            left: read(left),
            right: read(right),
        },
        Op::Unary { op, operand } => HirExprKind::Unary {
            op: *op,
            operand: read(operand),
        },
        Op::Reduce { receiver, op, axis } => HirExprKind::TensorReduce {
            receiver: read(receiver),
            op: *op,
            axis: *axis,
        },
        Op::Literal(elements) => HirExprKind::TensorLiteral {
            elements: elements
                .iter()
                .map(|leaf| emit::operand(leaf, span))
                .collect(),
        },
        Op::Read { object, at } => HirExprKind::TensorIndex {
            object: read(object),
            axes: at.axes(span),
        },
        Op::Taken { value, .. } => return Ok(value.as_ref().clone()),
        Op::Select {
            mask,
            on_true,
            on_false,
        } => HirExprKind::TensorSelect {
            mask: read(mask),
            on_true: read(on_true),
            on_false: read(on_false),
        },
        Op::Join {
            parts,
            axis,
            new_axis,
        } => HirExprKind::TensorJoin {
            parts: parts.iter().map(|leaf| emit::operand(leaf, span)).collect(),
            axis: *axis,
            new_axis: *new_axis,
        },
        Op::ShapeCast {
            receiver,
            permutation,
        } => {
            let copy = em.copy(receiver)?;
            HirExprKind::TensorShapeCast {
                receiver: Box::new(emit::operand_owned(&copy, span)),
                permutation: permutation.clone(),
                dims: Vec::new(),
            }
        }
        Op::Convert(operand) => HirExprKind::Cast {
            value: read(operand),
        },
        Op::Math { op, operand, args } => HirExprKind::Math {
            op: *op,
            operand: read(operand),
            args: args.iter().map(|arg| *read(arg)).collect(),
        },
        Op::Einsum {
            operands,
            inputs,
            output,
            extents,
        } => HirExprKind::TensorEinsum {
            operands: operands
                .iter()
                .map(|leaf| emit::operand(leaf, span))
                .collect(),
            inputs: inputs.clone(),
            output: output.clone(),
            extents: extents.iter().copied().map(Some).collect(),
        },
        // The tuple is a call's result, bound just before and read by nothing else.
        Op::Part { of, index } => HirExprKind::TupleIndex {
            object: Box::new(emit::operand_owned(of, span)),
            index: *index,
        },
        Op::Call(_) | Op::Write { .. } => {
            return Err(LoweringError::Malformed {
                detail: "derivative transform: a call or an element write replayed as a value"
                    .to_string(),
            });
        }
        Op::Traverse(traversal) => {
            let Traversal {
                kind,
                receiver,
                other,
                forward,
                ..
            } = &**traversal;
            let traversal =
                emit::traversal(*kind, receiver, other.as_ref(), forward, &entry.ty, span);
            return Ok(traversal);
        }
        Op::Constant(expr) => return Ok(expr.clone()),
    };
    Ok(HirExpr::new(kind, entry.ty.clone(), entry.span))
}

/// Each value a reverse function returned, whose types are `types`.
fn parts_of(em: &mut Emitter, result: &Leaf, types: Vec<HirType>) -> Vec<Leaf> {
    if types.len() == 1 {
        return vec![result.clone()];
    }
    types
        .into_iter()
        .enumerate()
        .map(|(index, ty)| em.tuple_field(result, index, ty))
        .collect()
}
