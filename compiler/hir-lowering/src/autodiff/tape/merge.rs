//! Joining the values two paths leave in one binding, and finding what a loop carries. An
//! aggregate is joined part by part, so only the parts that differ take a slot.

use std::collections::{HashMap, HashSet};

use neuro_hir::{HirExpr, HirExprKind, HirType};
use shared_types::Span;

use crate::LoweringError;
use crate::autodiff::emit;

use super::borrows::{is_borrow, lent_place};
use super::leaf::is_aggregate;
use super::positions::{bool_leaf, integer_value, is_slot_type, known_bool};
use super::sequences::values_of;
use super::views::is_root;
use super::{Arm, Branch, Carried, Leaf, Linearizer, Node, RUN_TIME_TARGET, Scoped, Slot};

/// The arms of a branch being joined: their tapes, and the slots their values leave through.
struct Merge {
    condition: Leaf,
    arms: [Vec<Node>; 2],
    /// The names each arm's tape binds, which nothing after the branch can read.
    local: [HashSet<String>; 2],
    merges: Vec<Slot>,
    outs: [Vec<Leaf>; 2],
    span: Span,
}

/// A part of two aggregates: its name, and what each side holds there.
type Pair = (String, Leaf, Leaf);

/// The parts of two aggregates under every name either has. An enum holds the payloads of
/// the variants it was built as, so the two sides may name different ones.
fn paired(a: Leaf, b: Leaf) -> Option<(HirType, Vec<Pair>)> {
    if is_borrow(&a) != is_borrow(&b) && a != Leaf::Unset && b != Leaf::Unset {
        return None;
    }
    let (ty, mut left, mut right) = match (a, b) {
        (Leaf::Built { parts, ty }, Leaf::Built { parts: right, .. }) => (ty, parts, right),
        (Leaf::Built { parts, ty }, Leaf::Unset) => (ty, parts, Vec::new()),
        (Leaf::Unset, Leaf::Built { parts, ty }) => (ty, Vec::new(), parts),
        _ => return None,
    };
    let take = |parts: &mut Vec<(String, Leaf)>, name: &str| {
        let at = parts.iter().position(|(part, _)| part == name);
        at.map_or(Leaf::Unset, |at| parts.remove(at).1)
    };
    let mut pairs = Vec::with_capacity(left.len().max(right.len()));
    while !left.is_empty() {
        let (name, a) = left.remove(0);
        let b = take(&mut right, &name);
        pairs.push((name, a, b));
    }
    pairs.extend(right.into_iter().map(|(name, b)| (name, Leaf::Unset, b)));
    Some((ty, pairs))
}

/// Whether `a` and `b` are the same value. One constant written at two places is: a flag
/// every path sets, or the tag of a variant every path builds, has to stay a constant.
fn same(a: &Leaf, b: &Leaf) -> bool {
    a == b
        || known_bool(a).is_some_and(|value| known_bool(b) == Some(value))
        || (a.ty() == b.ty()
            && integer_value(a).is_some_and(|value| integer_value(b) == Some(value)))
}

/// Whether reading `leaf` reads one of `names`.
fn refers(leaf: &Leaf, names: &HashSet<String>) -> bool {
    fn place_refers(place: &HirExpr, names: &HashSet<String>) -> bool {
        match &place.kind {
            HirExprKind::Literal(_) => false,
            HirExprKind::Variable(name) => names.contains(name),
            HirExprKind::FieldAccess { object, .. } | HirExprKind::TupleIndex { object, .. } => {
                place_refers(object, names)
            }
            HirExprKind::Index { object, index } => {
                place_refers(object, names) || place_refers(index, names)
            }
            HirExprKind::Deref { operand } => place_refers(operand, names),
            _ => true,
        }
    }
    match leaf {
        Leaf::Var { name, .. } => names.contains(name),
        Leaf::Const(place) => place_refers(place, names),
        Leaf::Built { parts, .. } => parts.iter().any(|(_, part)| refers(part, names)),
        Leaf::Function { captures, .. } => captures.iter().any(|(_, held)| refers(held, names)),
        Leaf::Unset => false,
    }
}

fn names_of(nodes: &[Node]) -> HashSet<String> {
    let mut names = HashSet::new();
    for node in nodes {
        match node {
            Node::Entry(entry) => {
                let _ = names.insert(entry.name.clone());
            }
            Node::Branch(branch) => names.extend(branch.merges.iter().map(|s| s.name.clone())),
            Node::Loop(looped) => {
                names.extend(looped.carried.iter().map(|c| c.slot.name.clone()));
            }
        }
    }
    names
}

fn checkpoint(merge: Merge, record: String) -> Branch {
    let [nodes, _] = merge.arms;
    let [outs, unset] = merge.outs;
    Branch {
        condition: merge.condition,
        merges: merge.merges,
        arms: [
            Arm { nodes, outs },
            Arm {
                nodes: Vec::new(),
                outs: unset,
            },
        ],
        record,
        checkpoint: true,
        span: merge.span,
    }
}

/// Make each outermost loop of `nodes` a block the reverse pass runs again. The loop's slots
/// are read outside the block under the names they have in it.
pub(super) fn checkpoint_loops(nodes: &mut Vec<Node>) {
    let marked = std::mem::take(nodes).into_iter().map(|node| match node {
        Node::Branch(mut branch) if !branch.checkpoint => {
            for arm in &mut branch.arms {
                checkpoint_loops(&mut arm.nodes);
            }
            Node::Branch(branch)
        }
        Node::Loop(looped) => {
            let merges: Vec<Slot> = looped.carried.iter().map(|c| c.slot.clone()).collect();
            let record = format!("{}_run", looped.count);
            let span = looped.span;
            Node::Branch(checkpoint(
                Merge {
                    condition: bool_leaf(true, span),
                    local: [HashSet::new(), HashSet::new()],
                    outs: [
                        merges.iter().map(Slot::leaf).collect(),
                        vec![Leaf::Unset; merges.len()],
                    ],
                    arms: [vec![Node::Loop(looped)], Vec::new()],
                    merges,
                    span,
                },
                record,
            ))
        }
        node => node,
    });
    nodes.extend(marked);
}

/// What `leaf`, a value of a loop's body, is before the loop: each slot of `carried` in it is
/// what the slot starts from.
fn entering(leaf: &Leaf, carried: &[Carried]) -> Leaf {
    match leaf {
        Leaf::Built { parts, ty } => Leaf::Built {
            parts: parts
                .iter()
                .map(|(name, part)| (name.clone(), entering(part, carried)))
                .collect(),
            ty: ty.clone(),
        },
        _ => carried
            .iter()
            .find(|c| leaf.var_name() == Some(c.slot.name.as_str()))
            .map_or_else(|| leaf.clone(), |c| c.entry.clone()),
    }
}

/// Whether slots can hold `leaf` part by part.
fn is_held(leaf: &Leaf) -> bool {
    match leaf {
        Leaf::Built { parts, .. } => parts.iter().all(|(_, part)| is_held(part)),
        Leaf::Function { .. } => false,
        Leaf::Unset => true,
        _ if lent_place(leaf).is_some() => true,
        Leaf::Var { .. } | Leaf::Const(_) => {
            is_slot_type(leaf.value_ty()) || is_aggregate(leaf.value_ty())
        }
    }
}

impl<'f> Linearizer<'f> {
    /// Close a branch on `condition` over two finished arms: every binding they leave
    /// different, and the value when either has one, becomes what the arm taken left.
    pub(super) fn join(
        &mut self,
        condition: Leaf,
        [then, otherwise]: [Scoped; 2],
        span: Span,
    ) -> Result<Option<Leaf>, LoweringError> {
        let mut merge = Merge {
            condition,
            local: [names_of(&then.nodes), names_of(&otherwise.nodes)],
            arms: [then.nodes, otherwise.nodes],
            merges: Vec::new(),
            outs: [Vec::new(), Vec::new()],
            span,
        };
        let value = match (then.value, otherwise.value) {
            (None, None) => None,
            (a, b) => Some(self.merge(
                &mut merge,
                a.unwrap_or(Leaf::Unset),
                b.unwrap_or(Leaf::Unset),
            )?),
        };
        let mut names: Vec<String> = self.aliases.keys().cloned().collect();
        names.sort();
        for name in names {
            let (Some(a), Some(b)) = (then.exit.get(&name), otherwise.exit.get(&name)) else {
                return Err(self.malformed("an arm lost a binding it did not declare"));
            };
            let joined = self.merge(&mut merge, a.clone(), b.clone())?;
            let _ = self.aliases.insert(name, joined);
        }
        let [then_nodes, otherwise_nodes] = merge.arms;
        if merge.merges.is_empty() && then_nodes.is_empty() && otherwise_nodes.is_empty() {
            return Ok(value);
        }
        let [then_outs, otherwise_outs] = merge.outs;
        let record = self.fresh();
        self.nodes.push(Node::Branch(Branch {
            condition: merge.condition,
            merges: merge.merges,
            arms: [
                Arm {
                    nodes: then_nodes,
                    outs: then_outs,
                },
                Arm {
                    nodes: otherwise_nodes,
                    outs: otherwise_outs,
                },
            ],
            record,
            checkpoint: false,
            span,
        }));
        Ok(value)
    }

    /// The values `work` gives where `condition` holds, each [`Leaf::Unset`] where it does not.
    pub(super) fn only_if(
        &mut self,
        condition: Leaf,
        span: Span,
        work: impl FnOnce(&mut Self) -> Result<Vec<Leaf>, LoweringError>,
    ) -> Result<Vec<Leaf>, LoweringError> {
        let outer = std::mem::take(&mut self.nodes);
        let values = work(self);
        let nodes = std::mem::replace(&mut self.nodes, outer);
        let mut merge = Merge {
            condition,
            local: [names_of(&nodes), HashSet::new()],
            arms: [nodes, Vec::new()],
            merges: Vec::new(),
            outs: [Vec::new(), Vec::new()],
            span,
        };
        let mut left = values?;
        for value in &mut left {
            *value = self.merge(&mut merge, value.clone(), Leaf::Unset)?;
        }
        let [nodes, otherwise] = merge.arms;
        let [outs, unset] = merge.outs;
        let record = self.fresh();
        self.nodes.push(Node::Branch(Branch {
            condition: merge.condition,
            merges: merge.merges,
            arms: [
                Arm { nodes, outs },
                Arm {
                    nodes: otherwise,
                    outs: unset,
                },
            ],
            record,
            checkpoint: false,
            span,
        }));
        Ok(left)
    }

    /// Append `nodes`, code of a `@checkpoint` function, as one block the reverse pass runs
    /// again, and give `values` as read outside it. Code no derivative reaches, or whose
    /// values no slot holds, is appended as it is.
    pub(super) fn checkpointed(
        &mut self,
        nodes: Vec<Node>,
        values: Vec<Leaf>,
        span: Span,
    ) -> Result<Vec<Leaf>, LoweringError> {
        if !values.iter().any(|value| self.holds_active(value)) || !values.iter().all(is_held) {
            self.nodes.extend(nodes);
            return Ok(values);
        }
        let mut merge = Merge {
            condition: bool_leaf(true, span),
            local: [names_of(&nodes), HashSet::new()],
            arms: [nodes, Vec::new()],
            merges: Vec::new(),
            outs: [Vec::new(), Vec::new()],
            span,
        };
        let mut left = values;
        for value in &mut left {
            *value = self.merge(&mut merge, value.clone(), Leaf::Unset)?;
        }
        let record = self.fresh();
        self.nodes.push(Node::Branch(checkpoint(merge, record)));
        Ok(left)
    }

    /// One value standing for `a` after the first arm and `b` after the second.
    fn merge(&mut self, merge: &mut Merge, a: Leaf, b: Leaf) -> Result<Leaf, LoweringError> {
        if same(&a, &b) {
            return Ok(a);
        }
        // A path that left before giving the value is never followed by a read of it, so
        // the other path's value stands, unless its arm is the only place it can be read.
        for (side, unset, value) in [(1, &a, &b), (0, &b, &a)] {
            if *unset == Leaf::Unset && !refers(value, &merge.local[side]) {
                return Ok(value.clone());
            }
        }
        if (known_bool(&a), known_bool(&b)) == (Some(true), Some(false)) {
            return Ok(merge.condition.clone());
        }
        if matches!(a, Leaf::Function { .. }) || matches!(b, Leaf::Function { .. }) {
            return Err(self.refuse(RUN_TIME_TARGET, merge.span));
        }
        if let Some(sliced) = self.joined_as([(&a, &merge.local[0]), (&b, &merge.local[1])]) {
            let a = self.within(&mut merge.arms[0], &mut merge.local[0], |this| {
                this.viewed(&a, sliced, merge.span)
            })?;
            let b = self.within(&mut merge.arms[1], &mut merge.local[1], |this| {
                this.viewed(&b, sliced, merge.span)
            })?;
            let left = self.within(&mut merge.arms[0], &mut merge.local[0], |this| {
                this.sourced_alike(&a, &b, merge.span)
            })?;
            let right = self.within(&mut merge.arms[1], &mut merge.local[1], |this| {
                this.sourced_alike(&b, &a, merge.span)
            })?;
            return self.merge_parts(merge, left, right);
        }
        if values_of(&a).is_some() || values_of(&b).is_some() {
            let held = [
                self.within(&mut merge.arms[0], &mut merge.local[0], |this| {
                    this.held_alike(&a, &b, merge.span)
                })?,
                self.within(&mut merge.arms[1], &mut merge.local[1], |this| {
                    this.held_alike(&b, &a, merge.span)
                })?,
            ];
            let [a, b] = held;
            return self.merge_parts(merge, a, b);
        }
        if is_aggregate(a.value_ty()) || is_aggregate(b.value_ty()) {
            let a = self.expand_in(&mut merge.arms[0], &mut merge.local[0], &a, merge.span)?;
            let b = self.expand_in(&mut merge.arms[1], &mut merge.local[1], &b, merge.span)?;
            return self.merge_parts(merge, a, b);
        }
        let a = self.within(&mut merge.arms[0], &mut merge.local[0], |this| {
            this.settled(&a, merge.span)
        })?;
        let b = self.within(&mut merge.arms[1], &mut merge.local[1], |this| {
            this.settled(&b, merge.span)
        })?;
        let ty = if a == Leaf::Unset { b.ty() } else { a.ty() }.clone();
        let slot = self.slot(&ty, &[&a, &b], merge.span)?;
        let leaf = slot.leaf();
        merge.merges.push(slot);
        merge.outs[0].push(a);
        merge.outs[1].push(b);
        Ok(leaf)
    }

    fn merge_parts(&mut self, merge: &mut Merge, a: Leaf, b: Leaf) -> Result<Leaf, LoweringError> {
        let Some((ty, pairs)) = paired(a, b) else {
            return Err(self.malformed("two arms giving values of different kinds"));
        };
        let mut parts = Vec::with_capacity(pairs.len());
        let borrowed = matches!(ty, HirType::Reference { .. });
        for (name, a, b) in pairs {
            let joined = if borrowed && is_root(&name) {
                let sides = [(&a, &merge.local[0]), (&b, &merge.local[1])];
                self.joined_root(sides, merge.span)?
            } else {
                self.merge(merge, a, b)?
            };
            parts.push((name, joined));
        }
        Ok(Leaf::Built { parts, ty })
    }

    /// [`Self::expand`] with the reads it makes appended to `nodes`.
    fn expand_in(
        &mut self,
        nodes: &mut Vec<Node>,
        local: &mut HashSet<String>,
        leaf: &Leaf,
        span: Span,
    ) -> Result<Leaf, LoweringError> {
        self.within(nodes, local, |this| this.expand(leaf, span))
    }

    /// Run `work` with the entries it makes appended to `nodes`.
    fn within(
        &mut self,
        nodes: &mut Vec<Node>,
        local: &mut HashSet<String>,
        work: impl FnOnce(&mut Self) -> Result<Leaf, LoweringError>,
    ) -> Result<Leaf, LoweringError> {
        let outer = std::mem::take(&mut self.nodes);
        let expanded = work(self);
        let reads = std::mem::replace(&mut self.nodes, outer);
        local.extend(names_of(&reads));
        nodes.extend(reads);
        expanded
    }

    /// Compare `state`, what a loop body starts an iteration with, to `out`, what it leaves.
    /// A part that changes and has no slot yet gets one in `carried`, and `state` then reads
    /// it; `outs` collects what each slot is left. Returns whether `state` or a slot's
    /// activity changed, which means the body must be linearized again.
    pub(super) fn carry(
        &mut self,
        state: &mut Leaf,
        out: &Leaf,
        body: &mut Vec<Node>,
        carried: &mut Vec<Carried>,
        outs: &mut HashMap<String, Leaf>,
        span: Span,
    ) -> Result<bool, LoweringError> {
        if let Some(name) = state.var_name()
            && let Some(slot) = carried
                .iter_mut()
                .map(|c| &mut c.slot)
                .find(|s| s.name == name)
        {
            let widened = !slot.active && self.is_active(out) && slot.is_float();
            if widened {
                slot.active = true;
                let _ = self.active.insert(slot.name.clone());
            }
            let slot = slot.name.clone();
            let out = self.within(body, &mut HashSet::new(), |this| this.settled(out, span))?;
            let _ = outs.insert(slot, out);
            return Ok(widened);
        }
        if same(state, out) || *out == Leaf::Unset {
            return Ok(false);
        }
        if matches!(state, Leaf::Function { .. }) || matches!(out, Leaf::Function { .. }) {
            return Err(self.refuse(RUN_TIME_TARGET, span));
        }
        // A slot of the loop holds another value on the next iteration, so none is a root either.
        let mut local = names_of(body);
        local.extend(carried.iter().map(|c| c.slot.name.clone()));
        let viewed = self.joined_as([(state, &local), (out, &local)]);
        let gathers = values_of(state).is_some() || values_of(out).is_some();
        if viewed.is_some()
            || gathers
            || is_aggregate(state.value_ty())
            || is_aggregate(out.value_ty())
        {
            let (was_built, before, after) = if let Some(sliced) = viewed {
                let entered = entering(state, carried);
                let before = match sliced {
                    true if *state != Leaf::Unset => self.carried_slice(state, &entered, span)?,
                    _ => self.viewed(state, sliced, span)?,
                };
                let after = self.within(body, &mut HashSet::new(), |this| {
                    this.viewed(out, sliced, span)
                })?;
                let started = self.sourced_alike(&before, &after, span)?;
                let after = self.within(body, &mut HashSet::new(), |this| {
                    this.sourced_alike(&after, &before, span)
                })?;
                (started == *state, started, after)
            } else if gathers {
                let before = match values_of(state) {
                    Some(_) => state.clone(),
                    None => self.held_alike(&entering(state, carried), out, span)?,
                };
                let after = self.within(body, &mut HashSet::new(), |this| {
                    this.held_alike(out, state, span)
                })?;
                (values_of(state).is_some(), before, after)
            } else {
                let was_built = matches!(state, Leaf::Built { .. });
                let before = self.expand(state, span)?;
                let after = self.expand_in(body, &mut HashSet::new(), out, span)?;
                (was_built, before, after)
            };
            let Some((ty, pairs)) = paired(before, after) else {
                return Err(self.malformed("a loop leaving a value of another kind"));
            };
            let mut changed = !was_built;
            let mut parts = Vec::with_capacity(pairs.len());
            let roots = matches!(ty, HirType::Reference { .. });
            let local = names_of(body);
            for (name, mut state, out) in pairs {
                if roots && is_root(&name) {
                    // A place seen for the first time: the values it reads may need no slot.
                    changed |= state == Leaf::Unset && out != Leaf::Unset;
                    let root = self.joined_root([(&state, &local), (&out, &local)], span)?;
                    parts.push((name, root));
                    continue;
                }
                changed |= self.carry(&mut state, &out, body, carried, outs, span)?;
                parts.push((name, state));
            }
            *state = Leaf::Built { parts, ty };
            return Ok(changed);
        }
        let ty = if *state == Leaf::Unset {
            out.ty()
        } else {
            state.ty()
        }
        .clone();
        let slot = self.slot(&ty, &[state], span)?;
        let entry = match state {
            Leaf::Unset => Leaf::Const(emit::zero(&slot.ty, span)?),
            // What an earlier pass took for a borrow of what is outside.
            _ => {
                let entered = entering(state, carried);
                self.settled(&entered, span)?
            }
        };
        *state = slot.leaf();
        carried.push(Carried { slot, entry });
        Ok(true)
    }
}
