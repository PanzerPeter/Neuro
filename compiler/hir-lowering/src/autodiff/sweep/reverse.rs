//! The reverse pass: each tape entry undone, its adjoint sent back to its operands.

use std::collections::HashSet;

use ast_types::BinaryOp;
use neuro_hir::{
    HirEnum, HirEnumField, HirEnumVariant, HirExpr, HirExprKind, HirItem, HirMatchArm,
    HirMatchBinding, HirMatchTest, HirStmt, HirType,
};
use shared_types::Literal;

use crate::autodiff::callee;
use crate::autodiff::emit::{self, Emitter};
use crate::autodiff::names::{self, Reads};
use crate::autodiff::rules::{self, Adjoints};
use crate::autodiff::tape::{
    Branch, Carried, ChainedCall, Entry, Leaf, Loop, Node, Op, Spot, Traversal,
};
use crate::{LoweringError, is_integer};

use super::forward::push_if;
use super::{Kept, Record, Sweep, VARIANTS, declared, record_of, result_parts, stacked, started};

impl<'s, 'f> Sweep<'s, 'f> {
    /// Sweep `nodes` backwards. `adjoints` holds the contributions reaching their values and
    /// receives those their operands are sent.
    pub(in crate::autodiff) fn reverse(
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
        // Only a borrow some `@no_grad` function returns is kept, so no other program has a
        // second pair for the sake of this.
        let lasting: Vec<usize> = (0..call.inputs.len())
            .filter(|index| {
                self.functions.lends
                    && matches!(call.signature.inputs[*index], HirType::Reference { .. })
                    && self.lasts(&emit::operand(&call.inputs[*index], span))
            })
            .collect();
        let wanted = callee::Active {
            inputs: &call.active,
            lent: &lends,
            lasting: &lasting,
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
                lasting: &[],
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
    pub(super) fn seed(&self, em: &mut Emitter, inner: &mut Adjoints, out: &Leaf, seed: &Leaf) {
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
            *kept = self.kept(em, &arm.nodes, &[], &mut block)?;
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
        let kept = self.kept(em, &looped.body, &slots, &mut body)?;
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
