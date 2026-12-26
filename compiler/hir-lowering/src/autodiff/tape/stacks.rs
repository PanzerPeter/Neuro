//! The record stacks of a derivative being read back for the second one.
//!
//! The first derivative keeps a loop's values on a `Vec` its forward pass pushes tuples onto
//! and its reverse pass takes them off ([`super::super::sweep`]). Such a `Vec` is no tape
//! value: a push and a take are nodes of their own, and what a take gives is as active as
//! what was ever pushed there.

use neuro_hir::{HirExpr, HirExprKind, HirType};
use shared_types::Span;

use crate::LoweringError;
use crate::autodiff::emit::{STACK_PUSH, STACK_TAKE};

use super::leaf::is_aggregate;
use super::positions::is_slot_type;
use super::{Leaf, Linearizer, Node, Slot};

/// The prefix of a stack's name. No user name contains `__`.
const STACK_PREFIX: &str = "__ad_s";

/// What is known of a stack once its push has been read.
#[derive(Default)]
pub(super) struct Stack {
    /// A pushed record with each stored part named by its position. `None` before the push.
    shape: Option<Leaf>,
    /// The type of each stored part, and whether it has an adjoint.
    parts: Vec<(HirType, bool)>,
}

impl<'f> Linearizer<'f> {
    pub(super) fn fresh_stack(&mut self) -> String {
        let name = format!("{STACK_PREFIX}{}", self.next);
        self.next += 1;
        name
    }

    /// Bind `name` to a stack of this tape when `init` makes a generated one.
    pub(super) fn declares_stack(&mut self, name: &str, init: &HirExpr) -> bool {
        if !name.starts_with(STACK_PREFIX) {
            return false;
        }
        if !matches!(init.kind, HirExprKind::CollectionNew { .. }) {
            return false;
        }
        let stack = self.fresh_stack();
        let _ = self.stacks.insert(stack.clone(), Stack::default());
        let ty = init.ty.clone();
        self.declare(name, Leaf::Var { name: stack, ty });
        true
    }

    /// The push or the take `callee(args)` is, when it is one of a stack's: the record taken,
    /// or [`Leaf::Unset`] for a push.
    pub(super) fn stack_step(
        &mut self,
        callee: &HirExpr,
        args: &[HirExpr],
        span: Span,
    ) -> Result<Option<Leaf>, LoweringError> {
        let HirExprKind::FieldAccess { object, field } = &callee.kind else {
            return Ok(None);
        };
        let HirExprKind::Variable(name) = &object.kind else {
            return Ok(None);
        };
        let Some(name) = self.aliases.get(name).and_then(Leaf::var_name) else {
            return Ok(None);
        };
        if !self.stacks.contains_key(name) {
            return Ok(None);
        }
        let stack = name.to_string();
        match (field.as_str(), args) {
            (STACK_PUSH, [record]) => {
                let record = self.leaf(record)?;
                self.push_record(stack, &record, span)?;
                Ok(Some(Leaf::Unset))
            }
            (STACK_TAKE, []) => self.take_record(stack).map(Some),
            _ => Err(self.malformed("a step no stack has")),
        }
    }

    fn push_record(
        &mut self,
        stack: String,
        record: &Leaf,
        span: Span,
    ) -> Result<(), LoweringError> {
        let mut values = Vec::new();
        let shape = self.flatten(record, &mut values, span)?;
        let mut parts: Vec<(HirType, bool)> = values
            .iter()
            .map(|value| (value.value_ty().clone(), self.is_active(value)))
            .collect();
        if let Some(known) = self.stacks.get(&stack) {
            for (part, known) in parts.iter_mut().zip(&known.parts) {
                part.1 |= known.1;
            }
        }
        let active = parts.iter().map(|(_, active)| *active).collect();
        let known = Stack {
            shape: Some(shape),
            parts,
        };
        let _ = self.stacks.insert(stack.clone(), known);
        self.nodes.push(Node::Push {
            stack,
            values,
            active,
        });
        Ok(())
    }

    /// `leaf` with every part a record has to store replaced by its position in `values`. A
    /// literal is the same in every record.
    fn flatten(
        &mut self,
        leaf: &Leaf,
        values: &mut Vec<Leaf>,
        span: Span,
    ) -> Result<Leaf, LoweringError> {
        if is_aggregate(leaf.value_ty()) {
            let Leaf::Built { parts, ty } = self.expand(leaf, span)? else {
                return Err(self.malformed("an aggregate with no parts"));
            };
            let mut flat = Vec::with_capacity(parts.len());
            for (name, part) in parts {
                flat.push((name, self.flatten(&part, values, span)?));
            }
            return Ok(Leaf::Built { parts: flat, ty });
        }
        match leaf {
            Leaf::Unset
            | Leaf::Const(HirExpr {
                kind: HirExprKind::Literal(_),
                ..
            }) => Ok(leaf.clone()),
            _ if is_slot_type(leaf.value_ty()) => {
                let name = values.len().to_string();
                values.push(leaf.clone());
                let ty = leaf.value_ty().clone();
                Ok(Leaf::Var { name, ty })
            }
            _ => Err(self.refuse(
                "a value of this type kept from a loop, under `order: 2`",
                span,
            )),
        }
    }

    fn take_record(&mut self, stack: String) -> Result<Leaf, LoweringError> {
        let Some(Stack {
            shape: Some(shape),
            parts,
        }) = self.stacks.get(&stack)
        else {
            return Err(self.malformed("a record taken off a stack nothing is pushed onto"));
        };
        let (shape, parts) = (shape.clone(), parts.clone());
        let mut taken = Vec::with_capacity(parts.len());
        for (ty, active) in parts {
            let name = self.fresh();
            if active {
                let _ = self.active.insert(name.clone());
            }
            taken.push(Slot { name, ty, active });
        }
        let record = named(&shape, &taken);
        self.nodes.push(Node::Pop { stack, taken });
        Ok(record)
    }
}

/// `shape` with each position read as the slot of `taken` there.
fn named(shape: &Leaf, taken: &[Slot]) -> Leaf {
    match shape {
        Leaf::Built { parts, ty } => Leaf::Built {
            parts: parts
                .iter()
                .map(|(name, part)| (name.clone(), named(part, taken)))
                .collect(),
            ty: ty.clone(),
        },
        Leaf::Var { name, .. } => name
            .parse::<usize>()
            .ok()
            .and_then(|index| taken.get(index))
            .map_or(Leaf::Unset, Slot::leaf),
        _ => shape.clone(),
    }
}
