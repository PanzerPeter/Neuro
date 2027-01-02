// Borrows: the transient ones a statement takes, the persistent ones a binding holds, and the
// marks that stand for a borrow the body cannot see.

use super::{
    BorrowProvenance, CLOSURE_PARAM_PREFIX, FN_PARAM_PREFIX, FRAME_SLOT_PREFIX,
    PARAM_ORIGIN_PREFIX, SELF_SINK, SymbolTable, TransientBorrow, closure_param_origin,
    fn_param_origin, is_frame_slot,
};
use crate::types::Type;

impl BorrowProvenance {
    /// Whether the borrow points at a binding of the scope at index `floor` or one nested
    /// inside it. What a closure parameter borrows outlives the closure body.
    fn points_from(&self, floor: usize) -> bool {
        self.scope >= floor
            && !self.through
            && closure_param_origin(&self.place).is_none()
            && fn_param_origin(&self.place).is_none()
    }
}

impl SymbolTable {
    /// Total borrows currently active against the whole of `place` (persistent plus
    /// transient) as `(shared, exclusive)`, a borrow of any part of it included. `None`
    /// when the name is not a live binding (e.g. a constant or an undefined name). Drives
    /// the coexistence checks at each borrow site.
    pub(crate) fn borrow_counts(&self, place: &str) -> Option<(u32, u32)> {
        self.borrow_counts_at(place, "")
    }

    /// [`borrow_counts`] for the sub-place `path` of `place`: the borrows of it, of a
    /// part of it, and of a place containing it. A borrow of a disjoint sibling does not
    /// count.
    ///
    /// [`borrow_counts`]: SymbolTable::borrow_counts
    pub(crate) fn borrow_counts_at(&self, place: &str, path: &str) -> Option<(u32, u32)> {
        let counts = self.lookup(place)?.borrows_touching(path);
        Some((
            counts.shared_persistent + counts.shared_transient,
            counts.exclusive_persistent + counts.exclusive_transient,
        ))
    }

    /// Borrows against `place` held by a live reference binding, as
    /// `(shared, exclusive)`. Unlike [`borrow_counts`] this excludes the transient
    /// borrows taken earlier in the current statement, which end with the call or
    /// expression that took them rather than freezing the place for the statement.
    ///
    /// [`borrow_counts`]: SymbolTable::borrow_counts
    pub(crate) fn persistent_borrow_counts(&self, place: &str) -> Option<(u32, u32)> {
        self.persistent_borrow_counts_at(place, "")
    }

    /// [`persistent_borrow_counts`] for the sub-place `path` of `place`.
    ///
    /// [`persistent_borrow_counts`]: SymbolTable::persistent_borrow_counts
    pub(crate) fn persistent_borrow_counts_at(
        &self,
        place: &str,
        path: &str,
    ) -> Option<(u32, u32)> {
        let counts = self.lookup(place)?.borrows_touching(path);
        Some((counts.shared_persistent, counts.exclusive_persistent))
    }

    /// Register a borrow of `place` that lives only for the current statement
    /// (a call argument, a condition, a returned reference). Cleared by
    /// [`clear_transient_borrows`]. No-op when `place` is not a live binding.
    ///
    /// [`clear_transient_borrows`]: SymbolTable::clear_transient_borrows
    pub(crate) fn add_transient_borrow(&mut self, place: &str, exclusive: bool) {
        self.add_transient_borrow_at(place, "", exclusive);
    }

    /// [`add_transient_borrow`] of the sub-place `path` of `place`.
    ///
    /// [`add_transient_borrow`]: SymbolTable::add_transient_borrow
    pub(crate) fn add_transient_borrow_at(&mut self, place: &str, path: &str, exclusive: bool) {
        if let Some(info) = self.lookup_mut(place) {
            let count = info.counts_at(path).transient(exclusive);
            *count = count.saturating_add(1);
        }
    }

    /// End one transient borrow of the sub-place `path` of `place` before its statement
    /// does: a function value lent to a call, or borrowed by its own call, is free again
    /// once the call returns.
    pub(crate) fn release_transient_borrow_at(&mut self, place: &str, path: &str, exclusive: bool) {
        if let Some(info) = self.lookup_mut(place) {
            let count = info.counts_at(path).transient(exclusive);
            *count = count.saturating_sub(1);
        }
    }

    /// [`release_transient_borrow_at`] of the whole of `place`.
    ///
    /// [`release_transient_borrow_at`]: SymbolTable::release_transient_borrow_at
    pub(crate) fn release_transient_borrow(&mut self, place: &str, exclusive: bool) {
        self.release_transient_borrow_at(place, "", exclusive);
    }

    /// Promote the transient borrow of `place` taken while checking an
    /// initializer into a persistent borrow held by `holder` (`val holder = &place`).
    /// The borrow is released when `holder` leaves scope (see [`pop_scope`]).
    ///
    /// [`pop_scope`]: SymbolTable::pop_scope
    pub(crate) fn attach_borrow(&mut self, holder: &str, place: &str, exclusive: bool) {
        self.attach_borrow_at(holder, place, "", exclusive);
    }

    /// [`attach_borrow`] of the sub-place `path` of `place` (`val holder = &place.a`), so
    /// that `holder` freezes that part and leaves its siblings free.
    ///
    /// [`attach_borrow`]: SymbolTable::attach_borrow
    pub(crate) fn attach_borrow_at(
        &mut self,
        holder: &str,
        place: &str,
        path: &str,
        exclusive: bool,
    ) {
        if let Some(info) = self.lookup_mut(place) {
            let counts = info.counts_at(path);
            let transient = counts.transient(exclusive);
            *transient = transient.saturating_sub(1);
            // `r = &r.part` replaces `r`, so nothing is left to freeze.
            if holder == place {
                return;
            }
            let persistent = counts.persistent(exclusive);
            *persistent = persistent.saturating_add(1);
        }
        let Some(scope) = self.defining_depth(place) else {
            return;
        };
        if let Some(info) = self.lookup_mut(holder) {
            info.borrows.push(BorrowProvenance {
                place: place.to_string(),
                path: path.to_string(),
                scope,
                exclusive,
                through: false,
            });
        }
    }

    /// [`attach_borrow_at`] of a part reached through the reference `place` holds
    /// (`val holder = &place.a` with `place: &T`): `holder` points at what `place` points at,
    /// so it takes the borrows `place` holds too.
    ///
    /// [`attach_borrow_at`]: SymbolTable::attach_borrow_at
    pub(crate) fn attach_reborrow_at(
        &mut self,
        holder: &str,
        place: &str,
        path: &str,
        exclusive: bool,
    ) {
        self.attach_borrow_at(holder, place, path, exclusive);
        self.follow_reference(holder, place);
    }

    /// Mark the borrow of the reference binding `place` that `holder` just took as one that
    /// goes through it, and give `holder` the borrows `place` holds.
    fn follow_reference(&mut self, holder: &str, place: &str) {
        if let Some(info) = self.lookup_mut(holder)
            && let Some(last) = info.borrows.last_mut()
            && last.place == place
        {
            last.through = true;
        }
        self.inherit_borrows(holder, place);
    }

    /// Record that `holder` points at the slot of `binding`, a reference parameter or
    /// `self`, which a closure borrowed. What such a binding refers to outlives the call,
    /// but its slot does not, so this travels as a place of its own, one the escape rules
    /// always count as local. Nothing can be frozen through it: the real borrow of
    /// `binding` sits beside it.
    pub(crate) fn hold_frame_slot(&mut self, holder: &str, binding: &str) {
        if let Some(info) = self.lookup_mut(holder) {
            info.borrows.push(BorrowProvenance {
                place: format!("{FRAME_SLOT_PREFIX}{binding}"),
                path: String::new(),
                scope: 0,
                exclusive: false,
                through: false,
            });
        }
    }

    /// Mark `param`, a parameter, as carrying whatever its caller lent it. The mark is a
    /// place no binding has, so it freezes nothing, and a copy of the parameter, or a value
    /// built from one, inherits it like any borrow: it is how the escape rules see that a
    /// value came in through `param`, which a body held to its signature's lifetimes needs.
    pub(crate) fn hold_param_origin(&mut self, param: &str) {
        if let Some(info) = self.lookup_mut(param) {
            info.borrows.push(BorrowProvenance {
                place: format!("{PARAM_ORIGIN_PREFIX}{param}"),
                path: String::new(),
                scope: 0,
                exclusive: false,
                through: false,
            });
        }
    }

    /// Mark `param`, a closure's parameter, as carrying a borrow that lasts for one call of
    /// the closure. The mark stands in the parameter's scope, so a holder declared outside
    /// the closure (a capture) that takes it outlives it, and [`Self::borrows_outliving`]
    /// reports that. Like [`Self::hold_param_origin`]'s mark, it freezes nothing.
    pub(crate) fn hold_closure_param_origin(&mut self, param: &str) {
        self.hold_scoped_mark(param, CLOSURE_PARAM_PREFIX);
    }

    /// Mark `param`, a closure's function-valued parameter, so that a store of it into a
    /// capture can be found when the closure's body ends
    /// ([`Self::take_fn_param_escapes`]). What such a parameter borrows is decided by each
    /// call, so the store itself is judged there, not here.
    pub(crate) fn hold_fn_param_origin(&mut self, param: &str) {
        self.hold_scoped_mark(param, FN_PARAM_PREFIX);
    }

    fn hold_scoped_mark(&mut self, param: &str, prefix: &str) {
        let Some(scope) = self.defining_depth(param) else {
            return;
        };
        if let Some(info) = self.lookup_mut(param) {
            info.borrows.push(BorrowProvenance {
                place: format!("{prefix}{param}"),
                path: String::new(),
                scope,
                exclusive: false,
                through: false,
            });
        }
    }

    /// Mark `holder` as holding a closure that keeps a function value it is called with in
    /// its own environment. Like a borrow, the mark travels to every copy of `holder` and to
    /// what is built from it; it freezes nothing and outlives nothing.
    pub(crate) fn hold_self_sink(&mut self, holder: &str) {
        if let Some(info) = self.lookup_mut(holder) {
            info.borrows.push(BorrowProvenance {
                place: SELF_SINK.to_string(),
                path: String::new(),
                scope: 0,
                exclusive: false,
                through: false,
            });
        }
    }

    /// Whether `holder` took [`Self::hold_self_sink`]'s mark.
    pub(crate) fn is_self_sink(&self, holder: &str) -> bool {
        self.lookup(holder)
            .is_some_and(|info| info.borrows.iter().any(|prov| prov.place == SELF_SINK))
    }

    /// The bindings declared outside the scope at index `scope` that took the
    /// [`Self::hold_fn_param_origin`] mark of `param`, defined there: the captures the
    /// closure's body stored `param` in, each with the index of the scope defining it. Each
    /// loses the mark, which means nothing once the closure's scope closes.
    pub(crate) fn take_fn_param_escapes(
        &mut self,
        param: &str,
        scope: usize,
    ) -> Vec<(String, usize)> {
        let mark = format!("{FN_PARAM_PREFIX}{param}");
        let mut holders = Vec::new();
        for (depth, outer) in self.scopes.iter_mut().take(scope).enumerate() {
            for (name, info) in outer.iter_mut() {
                let before = info.borrows.len();
                info.borrows
                    .retain(|prov| prov.place != mark || prov.scope != scope);
                if info.borrows.len() != before {
                    holders.push((name.clone(), depth));
                }
            }
        }
        holders
    }

    /// The places `holder` borrows exclusively, each with the index of the scope that
    /// defines it: what a closure captured by `&mut`, where a call through it can store.
    pub(crate) fn exclusive_borrows(&self, holder: &str) -> Vec<(String, usize)> {
        self.lookup(holder)
            .map(|info| {
                info.borrows
                    .iter()
                    .filter(|prov| prov.exclusive)
                    .map(|prov| (prov.place.clone(), prov.scope))
                    .collect()
            })
            .unwrap_or_default()
    }

    pub(crate) fn mark_scope_bound(&mut self, holder: &str) {
        if let Some(info) = self.lookup_mut(holder) {
            info.scope_bound = true;
        }
    }

    /// Record that `holder` borrows the whole binding `place` names right now. No-op when
    /// either name is not a live binding.
    pub(crate) fn set_block_referent(&mut self, holder: &str, place: &str) {
        let scope = self.defining_depth(place);
        if let Some(info) = self.lookup_mut(holder) {
            info.block_referent = scope;
        }
    }

    /// Make `holder` hold an exclusive borrow of the `&mut` binding `place`, a reborrow
    /// that took no transient count to promote: a `&mut` binding passed bare to a call
    /// is checked per call. Released when `holder` dies.
    pub(crate) fn hold_reborrow(&mut self, holder: &str, place: &str) {
        self.hold_reborrow_at(holder, place, "", true);
    }

    /// [`hold_reborrow`] of the sub-place `path` of the reference binding `place`, shared
    /// or exclusive: what a call's result keeps of a reference it was handed bare, or of
    /// a receiver reached through one.
    ///
    /// [`hold_reborrow`]: SymbolTable::hold_reborrow
    pub(crate) fn hold_reborrow_at(
        &mut self,
        holder: &str,
        place: &str,
        path: &str,
        exclusive: bool,
    ) {
        if holder == place {
            return;
        }
        if let Some(info) = self.lookup_mut(place) {
            let count = info.counts_at(path).persistent(exclusive);
            *count = count.saturating_add(1);
        }
        let Some(scope) = self.defining_depth(place) else {
            return;
        };
        if let Some(info) = self.lookup_mut(holder) {
            info.borrows.push(BorrowProvenance {
                place: place.to_string(),
                path: path.to_string(),
                scope,
                exclusive,
                through: false,
            });
        }
        self.follow_reference(holder, place);
    }

    /// Make `holder` hold every borrow `source` holds. A copy of a reference, or a
    /// closure over one, keeps the borrowee frozen for as long as it lives, which may be
    /// longer than `source` does.
    pub(crate) fn inherit_borrows(&mut self, holder: &str, source: &str) {
        // `r = r.next()`: what `r` held before is the assignment's to give back.
        if holder == source {
            return;
        }
        if let Some(held) = self.lookup(source).map(|info| info.borrows.clone()) {
            self.hold_all(holder, held);
        }
    }

    /// What the result of calling the function value `callee` may hold: the borrows its
    /// captures took. When the result is a borrow of a value that holds none itself
    /// (`plain`), a captured reference is followed to what it points at, since the result
    /// cannot point at the slot of the reference.
    pub(crate) fn call_result_borrows(&self, callee: &str, plain: bool) -> Vec<BorrowProvenance> {
        let Some(info) = self.lookup(callee) else {
            return Vec::new();
        };
        let mut result = Vec::new();
        for prov in &info.borrows {
            if plain && is_frame_slot(&prov.place) {
                continue;
            }
            let captured = self
                .scopes
                .get(prov.scope)
                .and_then(|scope| scope.get(&prov.place))
                .filter(|info| plain && matches!(info.ty, Type::Reference { .. }));
            let mut held = prov.clone();
            if let Some(reference) = captured {
                held.through = true;
                result.extend(reference.borrows.iter().cloned());
            }
            result.push(held);
        }
        result
    }

    /// [`Self::borrows_from_scope`] of a call of the function value `callee`.
    pub(crate) fn call_result_places(
        &self,
        callee: &str,
        plain: bool,
        floor: usize,
    ) -> Vec<String> {
        self.call_result_borrows(callee, plain)
            .into_iter()
            .filter(|prov| prov.points_from(floor))
            .map(|prov| prov.place)
            .collect()
    }

    /// Make `holder` hold each of `held`, borrows another binding holds or `holder` itself
    /// held until [`Self::release_borrow_of`] took them.
    pub(crate) fn hold_all(&mut self, holder: &str, held: Vec<BorrowProvenance>) {
        if held.is_empty() || self.lookup(holder).is_none() {
            return;
        }
        for prov in &held {
            let target = self
                .scopes
                .get_mut(prov.scope)
                .and_then(|scope| scope.get_mut(&prov.place));
            if let Some(info) = target {
                let count = info.counts_at(&prov.path).persistent(prov.exclusive);
                *count = count.saturating_add(1);
            }
        }
        if let Some(info) = self.lookup_mut(holder) {
            info.borrows.extend(held);
        }
    }

    /// Every place `holder` borrows: what a reference binding points at, and what a
    /// struct, enum, tuple or array value it holds was built around. Lets the
    /// returned-reference check trace a returned value back to the places it points
    /// into and reject it when one of them is itself function-local.
    pub(crate) fn borrowed_places(&self, holder: &str) -> Vec<String> {
        self.lookup(holder)
            .map(|info| {
                info.borrows
                    .iter()
                    .filter(|prov| !prov.through)
                    .map(|prov| prov.place.clone())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// The places `holder` borrows that are declared in the scope at index `floor` or one
    /// nested inside it.
    pub(crate) fn borrows_from_scope(&self, holder: &str, floor: usize) -> Vec<String> {
        self.lookup(holder)
            .map(|info| {
                info.borrows
                    .iter()
                    .filter(|prov| prov.points_from(floor))
                    .map(|prov| prov.place.clone())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// The places `holder` borrows, and whether exclusively.
    pub(crate) fn held_borrows(&self, holder: &str) -> Vec<(String, bool)> {
        self.lookup(holder)
            .map(|info| {
                info.borrows
                    .iter()
                    .map(|prov| (prov.place.clone(), prov.exclusive))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// How many borrows `holder` holds. Paired with [`SymbolTable::borrows_outliving`] to
    /// judge only the borrows one store added.
    pub(crate) fn borrow_count(&self, holder: &str) -> usize {
        self.lookup(holder).map_or(0, |info| info.borrows.len())
    }

    /// The places among `holder`'s borrows from index `from` on that are declared in a
    /// scope nested inside `holder`'s own: they die while `holder` still points at them.
    pub(crate) fn borrows_outliving(&self, holder: &str, from: usize) -> Vec<String> {
        let Some(depth) = self.defining_depth(holder) else {
            return Vec::new();
        };
        self.lookup(holder)
            .map(|info| {
                info.borrows
                    .iter()
                    .skip(from)
                    .filter(|prov| prov.scope > depth && !prov.through)
                    .map(|prov| prov.place.clone())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Release the persistent borrow held by `holder`, if any: used before a
    /// `mut` reference binding is reassigned, so its previous borrowee is freed
    /// before the new borrow is checked. Returns what it released, for a new value that
    /// was made from the old one. No-op when `holder` holds no borrow.
    pub(crate) fn release_borrow_of(&mut self, holder: &str) -> Vec<BorrowProvenance> {
        let held = self
            .lookup_mut(holder)
            .map(|info| std::mem::take(&mut info.borrows))
            .unwrap_or_default();
        for prov in &held {
            self.release_persistent(prov);
        }
        held
    }

    pub(super) fn release_persistent(&mut self, prov: &BorrowProvenance) {
        // A scope index past the end is the scope being popped: the place died with it.
        let target = self
            .scopes
            .get_mut(prov.scope)
            .and_then(|scope| scope.get_mut(&prov.place));
        if let Some(info) = target {
            let count = info.counts_at(&prov.path).persistent(prov.exclusive);
            *count = count.saturating_sub(1);
        }
    }

    /// Drop every transient borrow. Called at the end of each statement: a borrow
    /// passed to a call or used in a condition lives only for that statement, so
    /// it must not block a later borrow of the same place. Persistent
    /// borrows (held by live reference bindings) are untouched.
    pub(crate) fn clear_transient_borrows(&mut self) {
        for scope in &mut self.scopes {
            for info in scope.values_mut() {
                for counts in info.borrowed.values_mut() {
                    counts.shared_transient = 0;
                    counts.exclusive_transient = 0;
                }
            }
        }
    }

    /// Every live transient borrow, as the scope index, name and sub-place it counts
    /// against plus its `(shared, exclusive)` counts.
    pub(crate) fn transient_borrows(&self) -> Vec<TransientBorrow> {
        let mut found = Vec::new();
        for (scope, bindings) in self.scopes.iter().enumerate() {
            for (name, info) in bindings {
                for (path, counts) in &info.borrowed {
                    if counts.shared_transient > 0 || counts.exclusive_transient > 0 {
                        found.push(TransientBorrow {
                            scope,
                            name: name.clone(),
                            path: path.clone(),
                            shared: counts.shared_transient,
                            exclusive: counts.exclusive_transient,
                        });
                    }
                }
            }
        }
        found
    }

    /// Replace every transient borrow with `borrows`. A place listed more than once
    /// takes the largest count any entry gives it, so a set gathered from several
    /// alternative paths holds what the worst of them holds.
    pub(crate) fn set_transient_borrows(&mut self, borrows: &[TransientBorrow]) {
        self.clear_transient_borrows();
        for borrow in borrows {
            let target = self
                .scopes
                .get_mut(borrow.scope)
                .and_then(|scope| scope.get_mut(&borrow.name));
            if let Some(info) = target {
                let counts = info.counts_at(&borrow.path);
                counts.shared_transient = counts.shared_transient.max(borrow.shared);
                counts.exclusive_transient = counts.exclusive_transient.max(borrow.exclusive);
            }
        }
    }
}
