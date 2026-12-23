//! Leaving early: `return`, `break`, `continue` and a panic.
//!
//! A tape has branches and loops and no jump, so an exit is a flag: every loop and every
//! function body being linearized is a [`Frame`] whose flags are ordinary bindings of the
//! tape, and the branches and loops between an exit and its target carry them like any other
//! binding a path reassigns. What follows an exit runs under a [`Guard`]: a branch left open
//! until its statement list ends, holding the rest of the list, and the rest of the
//! expression the exit sits in, in the arm that did not leave.

use std::collections::{HashMap, HashSet};

use shared_types::Span;

use crate::LoweringError;

use super::positions::{bool_leaf, known_bool};
use super::{Leaf, Linearizer, Node, Scoped};

/// A loop or a function body being linearized. Each flag and the value name a binding.
pub(super) struct Frame {
    pub(super) kind: FrameKind,
    /// Holds where the rest of this body, or of this iteration, is not run.
    pub(super) skip: String,
    /// What the frame evaluates to: the returned value, or a `break` value.
    pub(super) value: String,
}

pub(super) enum FrameKind {
    Body,
    Loop {
        label: Option<String>,
        /// Holds where no further iteration is run.
        stop: String,
        /// Whether some `break` ends the loop, so the code after it can run.
        broken: bool,
    },
}

/// A branch still open: one arm has left, and the statements being linearized are the other.
pub(super) struct Guard {
    condition: Leaf,
    exited: Scoped,
    /// Whether the arm that left is the one `condition` selects.
    exited_first: bool,
    before: HashMap<String, Leaf>,
    /// What the enclosing scope had declared when the branch opened.
    declared: HashSet<String>,
    outer: Vec<Node>,
    span: Span,
}

impl<'f> Linearizer<'f> {
    fn skip_flag(&self) -> Option<&Leaf> {
        self.aliases.get(&self.frames.last()?.skip)
    }

    /// Whether every path to this point has left the current body or iteration.
    pub(super) fn exited(&self) -> bool {
        self.skip_flag().and_then(known_bool) == Some(true)
    }

    /// Leave every frame from the innermost to `target`. With `again` the loop at `target`
    /// goes on to its next iteration.
    pub(super) fn leave(&mut self, target: usize, again: bool, span: Span) {
        for (index, frame) in self.frames.iter().enumerate().skip(target) {
            let _ = self
                .aliases
                .insert(frame.skip.clone(), bool_leaf(true, span));
            if let FrameKind::Loop { stop, .. } = &frame.kind
                && !(again && index == target)
            {
                let _ = self.aliases.insert(stop.clone(), bool_leaf(true, span));
            }
        }
    }

    /// `return value`, whose value is already linearized.
    pub(super) fn return_from(&mut self, value: Option<Leaf>, span: Span) {
        if let (Some(value), Some(body)) = (value, self.frames.first()) {
            let _ = self.aliases.insert(body.value.clone(), value);
        }
        self.leave(0, false, span);
    }

    /// `break` or, with `again`, `continue`, of the loop `label` names or the innermost.
    pub(super) fn leave_loop(
        &mut self,
        wanted: Option<&str>,
        again: bool,
        value: Option<Leaf>,
        span: Span,
    ) -> Result<(), LoweringError> {
        let target = self
            .frames
            .iter_mut()
            .enumerate()
            .rev()
            .find_map(|(index, frame)| match &mut frame.kind {
                FrameKind::Loop { label, broken, .. }
                    if wanted.is_none() || label.as_deref() == wanted =>
                {
                    *broken |= !again;
                    Some((index, frame.value.clone()))
                }
                _ => None,
            });
        let Some((target, name)) = target else {
            return Err(self.malformed("an exit of a loop that is not open"));
        };
        if let Some(value) = value {
            let _ = self.aliases.insert(name, value);
        }
        self.leave(target, again, span);
        Ok(())
    }

    /// Put what follows under the current frame's flag, when only some paths have left it.
    pub(super) fn guard(&mut self, span: Span) {
        let Some(flag) = self.skip_flag().cloned() else {
            return;
        };
        if known_bool(&flag).is_some() {
            return;
        }
        let Some(skip) = self.frames.last().map(|frame| frame.skip.clone()) else {
            return;
        };
        let mut left = self.aliases.clone();
        let _ = left.insert(skip.clone(), bool_leaf(true, span));
        let mut stays = self.aliases.clone();
        let _ = stays.insert(skip, bool_leaf(false, span));
        let exited = Scoped {
            nodes: Vec::new(),
            value: None,
            exit: left,
        };
        let stays = Scoped {
            nodes: Vec::new(),
            value: None,
            exit: stays,
        };
        self.open(flag, exited, stays, true, span);
    }

    /// Leave a branch on `condition` open over its arm `live`, the other having left.
    /// `self.aliases` is what the bindings were before the branch.
    pub(super) fn open(
        &mut self,
        condition: Leaf,
        exited: Scoped,
        live: Scoped,
        exited_first: bool,
        span: Span,
    ) {
        let declared = self
            .scopes
            .last()
            .map(|scope| scope.declared.clone())
            .unwrap_or_default();
        self.guards.push(Guard {
            condition,
            exited,
            exited_first,
            before: std::mem::replace(&mut self.aliases, live.exit),
            declared,
            outer: std::mem::replace(&mut self.nodes, live.nodes),
            span,
        });
    }

    /// Close every branch opened since there were `base` of them, `value` being the value the
    /// statements inside gave.
    pub(super) fn close_guards(
        &mut self,
        base: usize,
        mut value: Option<Leaf>,
    ) -> Result<Option<Leaf>, LoweringError> {
        while self.guards.len() > base {
            let Some(guard) = self.guards.pop() else {
                break;
            };
            value = self.close(guard, value)?;
        }
        Ok(value)
    }

    fn close(&mut self, guard: Guard, value: Option<Leaf>) -> Result<Option<Leaf>, LoweringError> {
        let Guard {
            condition,
            exited,
            exited_first,
            before,
            declared,
            outer,
            span,
        } = guard;
        let nodes = std::mem::replace(&mut self.nodes, outer);
        let mut exit = std::mem::replace(&mut self.aliases, before);
        // A name this scope declared is gone when the scope ends. One it declared since the
        // branch opened hides an outer binding, and that binding is what the arms join.
        let mut hidden = Vec::new();
        if let Some(scope) = self.scopes.last() {
            for name in &scope.declared {
                let outer = if declared.contains(name) {
                    exited.exit.get(name)
                } else {
                    hidden.push(name.clone());
                    scope.shadowed.get(name)
                };
                if let Some(outer) = outer {
                    let _ = exit.insert(name.clone(), outer.clone());
                }
            }
        }
        let live = Scoped { nodes, value, exit };
        let arms = if exited_first {
            [exited, live]
        } else {
            [live, exited]
        };
        let value = self.join(condition, arms, span)?;
        if let Some(scope) = self.scopes.last_mut() {
            for name in hidden {
                if let (Some(outer), Some(joined)) =
                    (scope.shadowed.get_mut(&name), self.aliases.get(&name))
                {
                    *outer = joined.clone();
                }
            }
        }
        Ok(value)
    }
}
