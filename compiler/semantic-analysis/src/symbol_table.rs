// Symbol table with lexical scoping support

use std::collections::{BTreeMap, HashMap};

use shared_types::Span;

use crate::types::Type;

/// A borrow held by a reference binding: the place it points at and whether the
/// borrow is exclusive (`&mut`). Lets the borrow be released when the holding
/// binding leaves scope.
#[derive(Debug, Clone, PartialEq)]
struct BorrowProvenance {
    place: String,
    /// The sub-place of `place` borrowed, keyed as [`MoveState`] keys a move: empty for
    /// the whole binding.
    path: String,
    /// Index of the scope that defined `place` when the borrow was taken. The release
    /// goes to that binding, not to whatever the name resolves to later: once an inner
    /// shadow dies, its name resolves to the outer binding, whose borrow must survive.
    scope: usize,
    exclusive: bool,
}

/// What a binding has given away: the whole value, or individual sub-places of it.
///
/// A sub-place is keyed by its path below the binding (`"label"`, `"0"`, `"0.name"`)
/// so that `val (a, b) = pair` moves two different elements rather than the same root
/// twice. Only a statically nameable step joins a path; a runtime array index cannot be
/// one, so a move through it takes the whole binding instead.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct MoveState {
    /// The span at which the whole value was moved out, or `None` while the binding
    /// still owns it.
    pub(crate) whole: Option<Span>,
    parts: BTreeMap<String, Span>,
}

impl MoveState {
    /// The span of the move that makes reading the sub-place `path` invalid: the whole
    /// binding, an ancestor of `path`, or a descendant (which leaves `path` itself
    /// partially moved). `path` is empty for the binding read as a whole.
    fn conflict(&self, path: &str) -> Option<Span> {
        if let Some(span) = self.whole {
            return Some(span);
        }
        self.parts
            .iter()
            .find(|(moved, _)| is_path_related(moved, path))
            .map(|(_, span)| *span)
    }

    /// The span of any outstanding move, whole or partial: reading the binding as a
    /// whole conflicts with every one of them.
    pub(crate) fn conflict_with_whole(&self) -> Option<Span> {
        self.conflict("")
    }

    fn clear(&mut self) {
        self.whole = None;
        self.parts.clear();
    }

    /// Add every move `other` has and this state lacks: a place moved on either path
    /// is moved where the two paths meet.
    fn join(&mut self, other: &MoveState) {
        if self.whole.is_none() {
            self.whole = other.whole;
        }
        for (path, span) in &other.parts {
            self.parts.entry(path.clone()).or_insert(*span);
        }
    }

    /// The span of a move this state has and `before` did not, if any. A loop body
    /// uses it to report a move its next iteration would perform again.
    fn introduced_since(&self, before: &MoveState) -> Option<Span> {
        if let (None, Some(span)) = (before.whole, self.whole) {
            return Some(span);
        }
        self.parts
            .iter()
            .find(|(path, _)| !before.parts.contains_key(*path))
            .map(|(_, span)| *span)
    }
}

/// Whether reading `path` touches storage that a move of `moved` already gave away:
/// either path contains the other. The empty path is the whole binding, and contains
/// every sub-place.
fn is_path_related(moved: &str, path: &str) -> bool {
    let contains = |outer: &str, inner: &str| {
        outer.is_empty() || inner == outer || inner.starts_with(&format!("{}.", outer))
    };
    contains(moved, path) || contains(path, moved)
}

/// Where a `@grad` call's result stands against the `.backward()` its borrows wait for.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum GradLoss {
    /// Bound from a `@grad` call; holds every differentiated argument's borrow until its
    /// `.backward()` runs.
    Pending,
    /// Bound from a `@grad` call whose differentiated argument at this position is not a
    /// place the checker can hold a borrow on, so no `.backward()` may follow.
    Untracked(usize),
    /// Its `.backward()` has run and the borrows are released.
    Done,
}

/// The borrows live against one sub-place of a binding.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct BorrowCounts {
    /// Held by a reference binding (`val r = &x`) until it leaves scope.
    shared_persistent: u32,
    exclusive_persistent: u32,
    /// Live only for the current statement (call arguments, conditions, return values).
    /// Cleared at the end of every statement so a transient borrow never leaks past the
    /// statement taking it.
    shared_transient: u32,
    exclusive_transient: u32,
}

impl BorrowCounts {
    fn add(&mut self, other: &BorrowCounts) {
        self.shared_persistent = self
            .shared_persistent
            .saturating_add(other.shared_persistent);
        self.exclusive_persistent = self
            .exclusive_persistent
            .saturating_add(other.exclusive_persistent);
        self.shared_transient = self.shared_transient.saturating_add(other.shared_transient);
        self.exclusive_transient = self
            .exclusive_transient
            .saturating_add(other.exclusive_transient);
    }

    fn persistent(&mut self, exclusive: bool) -> &mut u32 {
        match exclusive {
            true => &mut self.exclusive_persistent,
            false => &mut self.shared_persistent,
        }
    }

    fn transient(&mut self, exclusive: bool) -> &mut u32 {
        match exclusive {
            true => &mut self.exclusive_transient,
            false => &mut self.shared_transient,
        }
    }
}

/// Information about a symbol (variable)
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SymbolInfo {
    pub(crate) ty: Type,
    pub(crate) mutable: bool,
    /// What this binding has given away. Drives use-after-move detection.
    pub(crate) moves: MoveState,
    /// The borrows taken against this binding, keyed by the sub-place each one
    /// borrows (`""` for the whole binding, `"a"` for `x.a`). Two borrows conflict only
    /// when one path contains the other, so `&mut x.a` and `&mut x.b` coexist.
    borrowed: BTreeMap<String, BorrowCounts>,
    /// The borrows this binding holds: the one place a reference binding borrows
    /// (`val r = &x`), or every differentiated argument of the `@grad` call a loss came
    /// from. Released when this binding dies.
    borrows: Vec<BorrowProvenance>,
    /// Set on a `val` bound directly to a `@grad` call's result.
    pub(crate) grad_loss: Option<GradLoss>,
    /// Holds a value lent for the call: a `mut` function parameter or a closure over one,
    /// which may only be called, lent or bound.
    pub(crate) scope_bound: bool,
    /// Index of the scope defining the binding a `val r = &mut x` borrows whole, set only
    /// inside a `pool` and only when `x` reaches no storage but its own, so every write
    /// through `r` lands in `x`. Kept per binding, so a shadow never inherits it.
    pub(crate) block_referent: Option<usize>,
    /// Declared with a type annotation, which lowering keeps too, so a constructor
    /// assigned to the binding is sized from the names the annotation writes.
    pub(crate) annotated: bool,
}

impl SymbolInfo {
    pub(crate) fn new(ty: Type, mutable: bool) -> Self {
        Self {
            ty,
            mutable,
            moves: MoveState::default(),
            borrowed: BTreeMap::new(),
            borrows: Vec::new(),
            grad_loss: None,
            scope_bound: false,
            block_referent: None,
            annotated: false,
        }
    }

    /// The counts kept for the sub-place `path`, created empty on first use.
    fn counts_at(&mut self, path: &str) -> &mut BorrowCounts {
        self.borrowed.entry(path.to_string()).or_default()
    }

    /// Every borrow that touches the sub-place `path`: one of it, of a part of it, or of
    /// a place containing it.
    fn borrows_touching(&self, path: &str) -> BorrowCounts {
        let mut total = BorrowCounts::default();
        for (borrowed, counts) in &self.borrowed {
            if is_path_related(borrowed, path) {
                total.add(counts);
            }
        }
        total
    }
}

/// The key a binding is held under between [`SymbolTable::define_pending`] and
/// [`SymbolTable::commit_pending`]. `__` is rejected in every declared name, so no source
/// name can reach it.
pub(crate) fn pending_key(name: &str) -> String {
    format!("__pending_{name}")
}

/// Where a [`SymbolTable::hold_frame_slot`] place starts. `$` is in no source name.
const FRAME_SLOT_PREFIX: &str = "$slot ";

/// The binding behind a place [`SymbolTable::hold_frame_slot`] recorded, if `place` is one.
pub(crate) fn frame_slot_binding(place: &str) -> Option<&str> {
    place.strip_prefix(FRAME_SLOT_PREFIX)
}

/// Whether `place` is one [`SymbolTable::hold_frame_slot`] recorded.
pub(crate) fn is_frame_slot(place: &str) -> bool {
    frame_slot_binding(place).is_some()
}

/// Where a [`SymbolTable::hold_param_origin`] place starts. `'` is in no source name.
const PARAM_ORIGIN_PREFIX: &str = "'param ";

/// The parameter whose borrows a [`SymbolTable::hold_param_origin`] place stands for, if
/// `place` is one.
pub(crate) fn param_origin(place: &str) -> Option<&str> {
    place.strip_prefix(PARAM_ORIGIN_PREFIX)
}

/// Where a [`SymbolTable::hold_closure_param_origin`] place starts. `'` is in no source name.
const CLOSURE_PARAM_PREFIX: &str = "'closure ";

/// The closure parameter a [`SymbolTable::hold_closure_param_origin`] place stands for, if
/// `place` is one.
pub(crate) fn closure_param_origin(place: &str) -> Option<&str> {
    place.strip_prefix(CLOSURE_PARAM_PREFIX)
}

/// Where a [`SymbolTable::hold_fn_param_origin`] place starts. `'` is in no source name.
const FN_PARAM_PREFIX: &str = "'fnparam ";

/// The closure parameter a [`SymbolTable::hold_fn_param_origin`] place stands for, if
/// `place` is one.
pub(crate) fn fn_param_origin(place: &str) -> Option<&str> {
    place.strip_prefix(FN_PARAM_PREFIX)
}

/// The place [`SymbolTable::hold_self_sink`] marks a binding with. `'` is in no source name.
const SELF_SINK: &str = "'fnsink";

/// One binding's transient borrow counts at one sub-place, captured so alternative paths
/// (the arms of a `match`) can each start from the same state.
#[derive(Debug, Clone)]
pub(crate) struct TransientBorrow {
    scope: usize,
    name: String,
    path: String,
    shared: u32,
    exclusive: u32,
}

/// Symbol table with lexical scoping support
#[derive(Debug)]
pub(crate) struct SymbolTable {
    /// Stack of scopes (innermost scope is last)
    scopes: Vec<HashMap<String, SymbolInfo>>,
    /// Parallel to `scopes`: whether the scope was opened by a shadowing declaration
    /// rather than by a `{ }`. Such a scope closes with the block that holds it.
    implicit: Vec<bool>,
}

impl SymbolTable {
    pub(crate) fn new() -> Self {
        Self {
            scopes: vec![HashMap::new()],
            implicit: vec![false],
        }
    }

    /// Enter a new scope (e.g., function body, block)
    pub(crate) fn push_scope(&mut self) {
        self.scopes.push(HashMap::new());
        self.implicit.push(false);
    }

    /// Exit the current scope, releasing every borrow held by a binding that
    /// dies with it. A reference binding (`val r = &x`) holds a borrow against an
    /// outer place; once `r` is gone the borrow is over, so the outer place's
    /// persistent borrow count is decremented. Borrows targeting a
    /// place that lived in the same dying scope need no release: the place is
    /// gone too, so a target absent from the surviving scopes is simply skipped.
    ///
    /// The scopes shadowing declarations opened inside the block close with it, newest
    /// first, so a shadowed binding lives to the end of its block.
    pub(crate) fn pop_scope(&mut self) {
        while self.scopes.len() > 1 {
            let Some(dying) = self.scopes.pop() else {
                return;
            };
            let implicit = self.implicit.pop().unwrap_or(false);
            for info in dying.values() {
                for prov in &info.borrows {
                    self.release_persistent(prov);
                }
            }
            if !implicit {
                return;
            }
        }
    }

    /// Define a `val` / `mut` binding, which may reuse a name the current block already
    /// binds. The new binding goes in a scope of its own, so the shadowed one keeps
    /// its moves and borrows, and both stay alive until the block ends.
    ///
    /// The binding is entered under [`pending_key`] and named by [`commit_pending`]. In
    /// between, its initializer's moves and borrows are recorded, and a name the
    /// initializer reads must still resolve to the binding it shadows: `val x = x` moves
    /// the outer `x`, and `val x = &x` borrows it.
    pub(crate) fn define_pending(&mut self, name: &str, ty: Type, mutable: bool) {
        let occupied = self.scopes.len() > 1
            && self
                .scopes
                .last()
                .is_some_and(|scope| scope.contains_key(name));
        if occupied {
            self.scopes.push(HashMap::new());
            self.implicit.push(true);
        }
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(pending_key(name), SymbolInfo::new(ty, mutable));
        }
    }

    /// Give the binding [`define_pending`] entered its own name.
    pub(crate) fn commit_pending(&mut self, name: &str) {
        let Some(scope) = self.scopes.last_mut() else {
            return;
        };
        if let Some(info) = scope.remove(&pending_key(name)) {
            scope.insert(name.to_string(), info);
        }
    }

    /// Define a variable in the current scope
    pub(crate) fn define(&mut self, name: String, ty: Type, mutable: bool) -> Result<(), String> {
        if let Some(current_scope) = self.scopes.last_mut() {
            if current_scope.contains_key(&name) {
                return Err(name);
            }
            current_scope.insert(name, SymbolInfo::new(ty, mutable));
            Ok(())
        } else {
            Err(name)
        }
    }

    /// How many scopes are currently open. Paired with [`SymbolTable::defining_depth`]
    /// to tell a binding declared inside a region from one that outlives it, which is
    /// what a `pool` block needs to know about an assignment's target.
    pub(crate) fn depth(&self) -> usize {
        self.scopes.len()
    }

    /// Index of the innermost scope that defines `name`, or `None` when the name is
    /// not a live binding.
    pub(crate) fn defining_depth(&self, name: &str) -> Option<usize> {
        self.scopes
            .iter()
            .rposition(|scope| scope.contains_key(name))
    }

    /// Look up a variable in all scopes (innermost to outermost)
    pub(crate) fn lookup(&self, name: &str) -> Option<&SymbolInfo> {
        for scope in self.scopes.iter().rev() {
            if let Some(info) = scope.get(name) {
                return Some(info);
            }
        }
        None
    }

    fn lookup_mut(&mut self, name: &str) -> Option<&mut SymbolInfo> {
        for scope in self.scopes.iter_mut().rev() {
            if let Some(info) = scope.get_mut(name) {
                return Some(info);
            }
        }
        None
    }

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
            });
        }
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

    /// Mark `holder` as holding a scope-bound closure.
    pub(crate) fn mark_annotated(&mut self, holder: &str) {
        if let Some(info) = self.lookup_mut(holder) {
            info.annotated = true;
        }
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
    /// is checked per call. Released when `holder` dies or runs its `.backward()`.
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
            });
        }
    }

    /// Make `holder` hold every borrow `source` holds. A copy of a reference, or a
    /// closure over one, keeps the borrowee frozen for as long as it lives, which may be
    /// longer than `source` does.
    pub(crate) fn inherit_borrows(&mut self, holder: &str, source: &str) {
        let Some(held) = self.lookup(source).map(|info| info.borrows.clone()) else {
            return;
        };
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

    /// Record where `holder`, a `@grad` call's result, stands against its `.backward()`.
    pub(crate) fn set_grad_loss(&mut self, holder: &str, state: GradLoss) {
        if let Some(info) = self.lookup_mut(holder) {
            info.grad_loss = Some(state);
        }
    }

    /// Run `holder`'s `.backward()` in the checker's model: every borrow it holds ends.
    pub(crate) fn finish_backward(&mut self, holder: &str) {
        self.release_borrow_of(holder);
        self.set_grad_loss(holder, GradLoss::Done);
    }

    /// Every place `holder` borrows: what a reference binding points at, and what a
    /// struct, enum, tuple or array value it holds was built around. Lets the
    /// returned-reference check trace a returned value back to the places it points
    /// into and reject it when one of them is itself function-local.
    pub(crate) fn borrowed_places(&self, holder: &str) -> Vec<String> {
        self.lookup(holder)
            .map(|info| info.borrows.iter().map(|prov| prov.place.clone()).collect())
            .unwrap_or_default()
    }

    /// The places `holder` borrows that are declared in the scope at index `floor` or one
    /// nested inside it.
    pub(crate) fn borrows_from_scope(&self, holder: &str, floor: usize) -> Vec<String> {
        self.lookup(holder)
            .map(|info| {
                info.borrows
                    .iter()
                    // What a closure parameter borrows outlives the closure body.
                    .filter(|prov| {
                        prov.scope >= floor
                            && closure_param_origin(&prov.place).is_none()
                            && fn_param_origin(&prov.place).is_none()
                    })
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
                    .filter(|prov| prov.scope > depth)
                    .map(|prov| prov.place.clone())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Release the persistent borrow held by `holder`, if any: used before a
    /// `mut` reference binding is reassigned, so its previous borrowee is freed
    /// before the new borrow is checked. No-op when `holder` holds no borrow.
    pub(crate) fn release_borrow_of(&mut self, holder: &str) {
        let held = self
            .lookup_mut(holder)
            .map(|info| std::mem::take(&mut info.borrows))
            .unwrap_or_default();
        for prov in &held {
            self.release_persistent(prov);
        }
    }

    fn release_persistent(&mut self, prov: &BorrowProvenance) {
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

    /// Mark the binding named `name` as moved-out at `span` (innermost match).
    /// No-op when the name is not bound (e.g. a constant, which is a value, not
    /// a moveable owner).
    pub(crate) fn mark_moved(&mut self, name: &str, span: Span) {
        if let Some(info) = self.lookup_mut(name) {
            info.moves.whole = Some(span);
        }
    }

    /// Mark the sub-place `path` of `name` as moved-out at `span`, leaving the
    /// binding's other sub-places owned. An empty `path` is the whole binding.
    pub(crate) fn mark_place_moved(&mut self, name: &str, path: &str, span: Span) {
        if path.is_empty() {
            self.mark_moved(name, span);
            return;
        }
        if let Some(info) = self.lookup_mut(name) {
            info.moves.parts.insert(path.to_string(), span);
        }
    }

    /// Clear the moved state of `name`: the binding owns a fresh value again
    /// (e.g. after reassigning a `mut`).
    pub(crate) fn clear_moved(&mut self, name: &str) {
        if let Some(info) = self.lookup_mut(name) {
            info.moves.clear();
        }
    }

    /// Clear the moves of `name` at or below the sub-place `path`: a store into the
    /// place refills what left it. A move of the whole binding or of an ancestor of
    /// `path` stays, since the place itself left with it.
    pub(crate) fn clear_moved_within(&mut self, name: &str, path: &str) {
        if let Some(info) = self.lookup_mut(name) {
            info.moves
                .parts
                .retain(|moved, _| !(moved == path || moved.starts_with(&format!("{}.", path))));
        }
    }

    /// Narrow the moves of `name` to the ones a store into its sub-place `path` cannot
    /// write past, the whole binding and the ancestors of `path`, handing back the prior
    /// state. The place's own moves are what the store refills, and a sibling's are
    /// storage the store does not touch.
    pub(crate) fn narrow_moves_to_ancestors(
        &mut self,
        name: &str,
        path: &str,
    ) -> Option<MoveState> {
        let info = self.lookup_mut(name)?;
        let prior = info.moves.clone();
        info.moves
            .parts
            .retain(|moved, _| path.starts_with(&format!("{}.", moved)));
        Some(prior)
    }

    /// Put back a move state [`narrow_moves_to_ancestors`] handed out.
    ///
    /// [`narrow_moves_to_ancestors`]: SymbolTable::narrow_moves_to_ancestors
    pub(crate) fn restore_moved(&mut self, name: &str, moves: MoveState) {
        if let Some(info) = self.lookup_mut(name) {
            info.moves = moves;
        }
    }

    /// The span of the move that makes reading sub-place `path` of `name` invalid,
    /// or `None` when that storage is still owned. An empty `path` reads the whole
    /// binding, which any outstanding move conflicts with.
    pub(crate) fn place_moved_at(&self, name: &str, path: &str) -> Option<Span> {
        self.lookup(name)?.moves.conflict(path)
    }

    /// Capture the moved-state of every currently-visible binding, in a stable
    /// order. Paired with [`restore_moves`] to bound a conditional region (an
    /// `if`/`while`/`for` body) so that a move inside one path is not seen on a
    /// sibling path that never executed it. The scope stack must be identical at the
    /// matching `restore_moves` call so the flat order lines up.
    ///
    /// [`restore_moves`]: SymbolTable::restore_moves
    pub(crate) fn snapshot_moves(&self) -> Vec<MoveState> {
        let mut snapshot = Vec::new();
        for scope in &self.scopes {
            for info in scope.values() {
                snapshot.push(info.moves.clone());
            }
        }
        snapshot
    }

    /// Every binding that was intact at [`snapshot_moves`] and is moved-out now,
    /// with the span of the move. Walks the scope stack in the same flat order as
    /// the snapshot, so it must be called with the same scope stack.
    ///
    /// A loop body uses this to tell a move it performed on a binding declared
    /// outside the loop (which the next iteration would perform again) from one
    /// the body re-established before the iteration ended.
    ///
    /// [`snapshot_moves`]: SymbolTable::snapshot_moves
    pub(crate) fn moves_since(&self, snapshot: &[MoveState]) -> Vec<(String, Span)> {
        let mut introduced = Vec::new();
        let mut idx = 0;
        for scope in &self.scopes {
            for (name, info) in scope {
                if let Some(before) = snapshot.get(idx)
                    && let Some(span) = info.moves.introduced_since(before)
                {
                    introduced.push((name.clone(), span));
                }
                idx += 1;
            }
        }
        introduced
    }

    /// Join the move states of a conditional region's arms into the current one, each
    /// captured by [`snapshot_moves`] at the end of an arm that falls through to the
    /// region's end, with the same scope stack as now. A binding that any such arm
    /// moved may have been moved once the region ends, so it is moved from here on.
    ///
    /// [`snapshot_moves`]: SymbolTable::snapshot_moves
    pub(crate) fn join_moves(&mut self, arms: &[Vec<MoveState>]) {
        let mut idx = 0;
        for scope in &mut self.scopes {
            for info in scope.values_mut() {
                for arm in arms {
                    if let Some(state) = arm.get(idx) {
                        info.moves.join(state);
                    }
                }
                idx += 1;
            }
        }
    }

    /// Set the move state to the join of a conditional region's arms alone, for a region
    /// whose arms cover every path (an `if` with an `else`, a `match`): one of them ran,
    /// so a place every arm refilled is owned again. With no arm falling through, the
    /// region's end is unreachable and the state is left as it is.
    pub(crate) fn settle_moves(&mut self, arms: &[Vec<MoveState>]) {
        let Some((first, rest)) = arms.split_first() else {
            return;
        };
        self.restore_moves(first);
        self.join_moves(rest);
    }

    /// Restore moved-state captured by [`snapshot_moves`]. Entries beyond the
    /// snapshot length (bindings introduced after the snapshot) are left as-is.
    ///
    /// [`snapshot_moves`]: SymbolTable::snapshot_moves
    pub(crate) fn restore_moves(&mut self, snapshot: &[MoveState]) {
        let mut idx = 0;
        for scope in &mut self.scopes {
            for info in scope.values_mut() {
                if let Some(state) = snapshot.get(idx) {
                    info.moves = state.clone();
                }
                idx += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symbol_table_scoping() {
        let mut table = SymbolTable::new();

        // Define in global scope
        assert!(table.define("x".to_string(), Type::I32, false).is_ok());
        assert_eq!(table.lookup("x"), Some(&SymbolInfo::new(Type::I32, false)));

        // Define in nested scope
        table.push_scope();
        assert!(table.define("y".to_string(), Type::Bool, true).is_ok());
        assert_eq!(table.lookup("y"), Some(&SymbolInfo::new(Type::Bool, true)));
        assert_eq!(table.lookup("x"), Some(&SymbolInfo::new(Type::I32, false))); // Can still see outer scope

        // Shadow variable
        assert!(table.define("x".to_string(), Type::F64, true).is_ok());
        assert_eq!(table.lookup("x"), Some(&SymbolInfo::new(Type::F64, true))); // Sees inner definition

        // Pop scope
        table.pop_scope();
        assert_eq!(table.lookup("x"), Some(&SymbolInfo::new(Type::I32, false))); // Back to outer definition
        assert_eq!(table.lookup("y"), None); // Inner variable gone
    }

    #[test]
    fn symbol_table_duplicate_definition() {
        let mut table = SymbolTable::new();
        assert!(table.define("x".to_string(), Type::I32, false).is_ok());
        assert!(table.define("x".to_string(), Type::Bool, true).is_err());
    }

    #[test]
    fn symbol_table_mutability_tracking() {
        let mut table = SymbolTable::new();

        // Immutable variable
        assert!(table.define("x".to_string(), Type::I32, false).is_ok());
        let x_info = table.lookup("x").unwrap();
        assert!(!x_info.mutable);
        assert_eq!(x_info.ty, Type::I32);

        // Mutable variable
        assert!(table.define("y".to_string(), Type::F64, true).is_ok());
        let y_info = table.lookup("y").unwrap();
        assert!(y_info.mutable);
        assert_eq!(y_info.ty, Type::F64);
    }
}
