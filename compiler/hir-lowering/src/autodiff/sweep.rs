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
//! - a call has the record its forward function returns ([`callee`](super::callee)).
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
mod forward;
mod reverse;

use std::collections::{BTreeMap, HashMap, HashSet};

use neuro_hir::{HirCollectionKind, HirExpr, HirExprKind, HirStmt, HirType};
use shared_types::Span;

use super::callee::Pair;
use super::emit::{self, Emitter};
use super::names::Reads;
use super::rules::{self, Adjoints};
use super::tape::{Arm, Entry, Functions, Leaf, Node, Op, Slot, Spot, is_float_valued};
use crate::LoweringError;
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
