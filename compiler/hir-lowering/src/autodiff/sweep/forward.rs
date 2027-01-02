//! The forward pass: each tape entry computed again, keeping what the reverse pass reads.

use std::collections::HashSet;

use ast_types::UnaryOp;
use neuro_hir::{HirExpr, HirExprKind, HirStmt, HirType};
use shared_types::Span;

use crate::LoweringError;
use crate::autodiff::emit::{self, Emitter};
use crate::autodiff::names::{self, Reads};
use crate::autodiff::tape::{Branch, ChainedCall, Entry, Leaf, Loop, Node, Op, Slot, Traversal};

use super::checkpoint::{self, Pass};
use super::{Kept, Record, Sweep, VARIANTS, assign, given, record_of, settle, stacked, started};

impl<'s, 'f> Sweep<'s, 'f> {
    /// Emit the forward computation of `nodes`, with every operand borrowed, keeping what
    /// the reverse pass emitted before it reads.
    pub(in crate::autodiff) fn forward(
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
    pub(super) fn enter_loop(&self, em: &mut Emitter, looped: &Loop) -> Result<(), LoweringError> {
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
    pub(super) fn run_loop(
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
    pub(super) fn run_iteration(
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
}

pub(super) fn push_if(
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
