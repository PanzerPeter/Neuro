// Borrows across scope and loop boundaries: what a closing scope, a loop's carried borrows,
// a returned value and each loop protocol's item hold.

use super::borrow_targets::{
    Carried, borrow_target_path, borrows_through_reference, carried_by, peel_parens,
    tail_borrow_targets,
};
use super::tail_expr;
use crate::errors::TypeError;
use crate::type_checkers::TypeChecker;
use crate::type_checkers::lifetime_flow::RECEIVER;
use crate::types::Type;
use ast_types::{Expr, Stmt};

impl TypeChecker {
    /// Close the innermost block scope, and with it every function-body `const` the block
    /// declared, so a later block or function cannot read one.
    pub(crate) fn pop_scope(&mut self) {
        self.symbols.pop_scope();
        let depth = self.symbols.depth();
        while let Some((name, at)) = self.local_constants.last()
            && *at > depth
        {
            self.constants.remove(name);
            self.constant_values.remove(name);
            self.local_constants.pop();
        }
    }

    /// Whether the result of the method call `callee` borrows its receiver: a method of a
    /// declared type whose return type takes an elided lifetime from `self`. Any other
    /// callee (a builtin method, a trait object's, a type parameter's) is assumed to.
    pub(super) fn result_borrows_receiver(&self, callee: &Expr) -> bool {
        if let Expr::FieldAccess { object, field, .. } = callee
            && let Some(borrows) = self.collection_result_borrows_receiver(object, &field.name)
        {
            return borrows;
        }
        self.callee_key(callee)
            .is_none_or(|key| self.self_borrowing_methods.contains(&key))
    }

    /// Make `holder` hold the borrow `value` is: one of `place` itself (`&place.a`,
    /// `place.slice(r)`), or of what it points at when `value` reaches through a reference.
    pub(super) fn hold_place_borrow(
        &mut self,
        holder: &str,
        value: &Expr,
        place: &str,
        exclusive: bool,
    ) {
        let path = borrow_target_path(value);
        if borrows_through_reference(self, value) {
            self.symbols
                .attach_reborrow_at(holder, place, &path, exclusive);
        } else {
            self.symbols
                .attach_borrow_at(holder, place, &path, exclusive);
        }
    }

    /// Make `holder` hold the borrows `value`, of type `ty`, carries into it: a struct,
    /// enum, tuple or array built around a borrow, a call's result, a block, `if` or
    /// `match` value, a copied binding, or a closure. Each is a way for a borrow to
    /// outlive the binding or the statement that took it: the block's binding dies with
    /// the block, and an inner reference copied (or captured) into an outer binding dies
    /// before it.
    pub(crate) fn hold_carried_borrows(&mut self, holder: &str, value: &Expr, ty: &Type) {
        if !self.may_hold_borrow(ty) {
            return;
        }
        let carried = carried_by(self, value, ty);
        self.hold_carried(holder, carried, ty);
    }

    /// Make `holder`, a binding of type `ty` a pattern or a loop takes out of `value`, hold
    /// every borrow `value` carries: what a method call lends from its receiver included.
    pub(crate) fn hold_part_borrows(&mut self, holder: &str, value: &Expr, ty: &Type) {
        if !self.may_hold_borrow(ty) {
            return;
        }
        let mut carried = Carried::default();
        tail_borrow_targets(self, value, &mut Vec::new(), &mut Vec::new(), &mut carried);
        self.hold_carried(holder, carried, ty);
        self.hold_mutable_loan(holder, value);
    }

    fn hold_carried(&mut self, holder: &str, mut carried: Carried, ty: &Type) {
        // `it.next()` yields what `it` holds, a borrow of its container, and borrows `it`
        // itself only when the method's return type takes an elided lifetime from `self`.
        // Only the part of the binding the receiver names is borrowed.
        for (root, callee) in std::mem::take(&mut carried.receivers) {
            if !self.result_borrows_receiver(&callee) {
                continue;
            }
            let path = match &callee {
                Expr::FieldAccess { object, .. } => Self::borrow_path(object),
                _ => String::new(),
            };
            if self.reborrowed_base(&callee).is_some() {
                self.symbols.attach_reborrow_at(holder, &root, &path, false);
            } else {
                self.symbols.attach_borrow_at(holder, &root, &path, false);
            }
        }
        let from_loops = self.loop_borrows(&carried.loops);
        for (place, exclusive) in carried.places.into_iter().chain(from_loops) {
            self.symbols.attach_borrow(holder, &place, exclusive);
        }
        for (place, exclusive) in carried.reborrowed {
            self.symbols
                .attach_reborrow_at(holder, &place, "", exclusive);
        }
        let plain = self.borrows_a_plain_value(ty);
        for callee in carried.callees {
            let held = self.symbols.call_result_borrows(&callee, plain);
            self.symbols.hold_all(holder, held);
        }
        for (reference, exclusive) in carried.reborrows {
            self.symbols
                .hold_reborrow_at(holder, &reference, "", exclusive);
        }
        for span in carried.closures {
            if self.self_sinking_closures.contains(&span) {
                self.symbols.hold_self_sink(holder);
            }
            let borrows = self.borrowing_closures.get(&span).cloned();
            for (place, exclusive) in borrows.into_iter().flatten() {
                self.symbols.attach_borrow(holder, &place, exclusive);
                if self.current_fn_outliving.contains(&place) {
                    self.symbols.hold_frame_slot(holder, &place);
                }
            }
        }
        for name in carried.live {
            self.symbols.inherit_borrows(holder, &name);
        }
    }

    /// Refuse `value`, of type `ty`, leaving the scopes from index `floor` on while it
    /// holds a borrow of a binding one of them declares: that binding dies as it leaves.
    /// The borrow is checked here because once the scope closes, the name it was taken
    /// under means nothing, or an outer binding it shadowed.
    pub(crate) fn refuse_dying_borrows(&mut self, value: &Expr, ty: &Type, floor: usize) {
        if !self.may_hold_borrow(ty) {
            return;
        }
        let value = match peel_parens(value).resolved() {
            // Under elision a method's reference comes from its receiver, not its arguments:
            // `m.get(&key)` may end a block that declares `key`.
            Expr::Call { func, args, .. } if !self.holds_function_value(ty) => {
                match func.as_ref() {
                    Expr::FieldAccess { object, field, .. } => {
                        self.refuse_dying_receiver(object, &field.name, floor);
                        // `.split(sep)` keeps its separator's borrow as well as the receiver's.
                        if self.holds_separator(ty) {
                            for arg in args {
                                self.refuse_dying_borrows(arg, ty, floor);
                            }
                        }
                        object.as_ref()
                    }
                    _ => value,
                }
            }
            other => other,
        };
        let mut carried = Carried::default();
        tail_borrow_targets(self, value, &mut Vec::new(), &mut Vec::new(), &mut carried);
        let mut carried = carried.receivers_as_places(self);
        let from_loops = self.loop_borrows(&carried.loops);
        carried.places.extend(from_loops);
        // A place reached through a reference is a reborrow of what the reference points
        // at, so it dies with that, and the reference binding itself may go first.
        let reborrowed = std::mem::take(&mut carried.reborrowed);
        carried.live.extend(reborrowed.into_iter().map(|p| p.0));
        // A closure points at the slot of what it borrows, reference or not.
        let closures = carried
            .closures
            .iter()
            .filter_map(|span| self.borrowing_closures.get(span))
            .flatten()
            .map(|(place, _)| place.clone());
        let mut dying: Vec<String> = carried
            .places
            .into_iter()
            .map(|(place, _)| place)
            .chain(closures)
            .filter(|place| {
                self.symbols
                    .defining_depth(place)
                    .is_some_and(|depth| depth >= floor)
            })
            .collect();
        for name in &carried.live {
            dying.extend(self.symbols.borrows_from_scope(name, floor));
        }
        let plain = self.borrows_a_plain_value(ty);
        for callee in &carried.callees {
            dying.extend(self.symbols.call_result_places(callee, plain, floor));
        }
        if let Some(place) = dying.into_iter().next() {
            self.record_error(TypeError::BorrowLeavesScope {
                place,
                span: value.span(),
            });
        }
    }

    /// Refuse a method result that points into `object`, an owned binding the scope from
    /// index `floor` declares.
    pub(super) fn refuse_dying_receiver(&mut self, object: &Expr, method: &str, floor: usize) {
        if let Some(root) = Self::place_root_name(object)
            && self
                .symbols
                .defining_depth(&root)
                .is_some_and(|depth| depth >= floor)
            && self
                .projection_type(object)
                .is_some_and(|ty| self.result_borrows_owned_receiver(&ty, method))
        {
            self.record_error(TypeError::BorrowLeavesScope {
                place: root,
                span: object.span(),
            });
        }
    }

    /// [`Self::refuse_dying_borrows`] over what `tail`, a block's last statement, yields:
    /// a trailing `if` yields each arm's last expression.
    pub(crate) fn refuse_dying_tail(&mut self, tail: &Stmt, ty: &Type, floor: usize) {
        match tail {
            Stmt::Expr(value) => self.refuse_dying_borrows(value, ty, floor),
            Stmt::If {
                then_block,
                else_if_blocks,
                else_block,
                ..
            } => {
                let arms = std::iter::once(then_block)
                    .chain(else_if_blocks.iter().map(|(_, block)| block))
                    .chain(else_block.iter());
                for block in arms {
                    if let Some(value) = tail_expr(block) {
                        self.refuse_dying_borrows(value, ty, floor);
                    }
                }
            }
            _ => {}
        }
    }

    /// The places the value loops at `spans` carry out of their `break`s.
    pub(super) fn loop_borrows(&self, spans: &[shared_types::Span]) -> Vec<(String, bool)> {
        spans
            .iter()
            .filter_map(|span| self.loop_break_borrows.get(span))
            .flatten()
            .cloned()
            .collect()
    }

    /// Record the borrows `value`, of type `ty`, carries out of the loop a `break` with
    /// `label` leaves, for the binding that holds the loop's value. A borrow of a binding
    /// the loop declares is refused instead: that binding dies as the `break` leaves.
    ///
    /// Resolved to places here rather than when the loop's value is bound, because a
    /// binding the value copies (`val q = &s; break q`) is out of scope by then.
    pub(crate) fn carry_break_borrows(
        &mut self,
        label: Option<&shared_types::Identifier>,
        value: &Expr,
        ty: &Type,
    ) {
        if !self.may_hold_borrow(ty) {
            return;
        }
        let Some(floor) = self.loop_target_mut(label).map(|ctx| ctx.scope_floor) else {
            return;
        };
        self.refuse_dying_borrows(value, ty, floor);
        let carried = carried_by(self, value, ty).receivers_as_places(self);
        let mut borrows = carried.places;
        borrows.extend(carried.reborrowed);
        borrows.extend(self.loop_borrows(&carried.loops));
        for span in &carried.closures {
            borrows.extend(
                self.borrowing_closures
                    .get(span)
                    .into_iter()
                    .flatten()
                    .cloned(),
            );
        }
        for name in carried.live.iter().chain(&carried.callees) {
            borrows.extend(self.symbols.held_borrows(name));
        }
        borrows.retain(|(place, _)| {
            self.symbols
                .defining_depth(place)
                .is_some_and(|depth| depth < floor)
        });
        if let Some(ctx) = self.loop_target_mut(label) {
            ctx.break_borrows.extend(borrows);
        }
    }

    /// Whether `value` is a value lent for the call: a closure over a `mut` function
    /// parameter, or a binding already holding one.
    pub(crate) fn yields_scope_bound_closure(&self, value: &Expr) -> bool {
        match peel_parens(value) {
            Expr::Closure { span, .. } => self.scope_bound_closures.contains(span),
            Expr::Identifier(ident) => self
                .symbols
                .lookup(&ident.name)
                .is_some_and(|info| info.scope_bound),
            _ => false,
        }
    }

    /// Make `holder`, a binding of reference type `ty` that `init` just initialized,
    /// hold a borrow of the receiver a method call's returned reference may come from.
    ///
    /// The returned reference borrows one of the call's borrowed inputs (lifetime
    /// elision): `hold_carried_borrows` takes the arguments, and this the receiver, as
    /// shared or exclusive as the method takes it. Without this the borrow reached the
    /// binding attached to nothing, and the borrowee rules let the source be moved or
    /// freed while the reference still read it.
    pub(crate) fn hold_returned_borrows(&mut self, holder: &str, init: &Expr, ty: &Type) {
        let Expr::Call { func, .. } = peel_parens(init) else {
            return;
        };
        if self
            .callee_flow(func)
            .is_some_and(|flow| !flow.result_takes(RECEIVER))
        {
            return;
        }
        let Expr::FieldAccess { object, .. } = func.as_ref() else {
            return;
        };
        if self.hold_mutable_loan(holder, init) {
            return;
        }
        let path = Self::borrow_path(object);
        if !matches!(ty, Type::Reference { .. }) {
            return;
        }
        // A consuming receiver is gone once the call returns, so nothing borrows it.
        let (Some(key), Some(root)) = (self.callee_key(func), Self::place_root_name(object)) else {
            return;
        };
        if self.consuming_self_methods.contains(&key) {
            return;
        }
        // `-> &'a T` in an `impl<'a>` hands out what the receiver borrows, not a part of it.
        if !self.result_borrows_receiver(func) {
            self.symbols.inherit_borrows(holder, &root);
            return;
        }
        let mutable = self.mut_self_methods.contains(&key);
        let root_reference = match self.symbols.lookup(&root).map(|symbol| &symbol.ty) {
            Some(Type::Reference { mutable, .. }) => Some(*mutable),
            _ => None,
        };
        match (mutable, root_reference) {
            (true, Some(_)) => self.symbols.hold_reborrow(holder, &root),
            (_, None) => self.symbols.attach_borrow_at(holder, &root, &path, mutable),
            // A shared result through a `&mut` binding freezes writes through it while
            // the result lives, as `&v.items[0]` does.
            (false, Some(true)) => self.symbols.hold_reborrow_at(holder, &root, &path, false),
            // Nothing writes through a `&` binding, so its result freezes nothing more.
            (false, Some(false)) => {}
        }
    }

    /// Hold the receiver of `m.get_mut(k)` exclusively: it hands out a `&mut` inside its
    /// `Option`, where every other method result carries a shared borrow. Whether it did.
    fn hold_mutable_loan(&mut self, holder: &str, value: &Expr) -> bool {
        if let Expr::Call { func, .. } = peel_parens(value)
            && let Expr::FieldAccess { object, field, .. } = func.as_ref()
            && self.collection_lends_mutably(object, &field.name)
            && let Some(root) = Self::place_root_name(object)
        {
            let path = Self::borrow_path(object);
            self.symbols.attach_borrow_at(holder, &root, &path, true);
            return true;
        }
        false
    }

    /// The binding type of a counted loop over an array, slice or `Vec` of `element`.
    ///
    /// The head's receiver mode is the binding's: a by-value head hands the loop
    /// the elements, so it is a consuming position and owns nothing after the loop (a
    /// `Vec` of `Copy` elements included; an array of them is itself `Copy` and is
    /// copied). A borrowed head moves nothing and binds `&T`, or `&mut T` through a
    /// mutable borrow, for every element type, so a generic body and its instances
    /// agree on what the loop binds.
    pub(crate) fn counted_loop_item(
        &mut self,
        iterable: &Expr,
        iterable_ty: &Type,
        element: Type,
    ) -> Type {
        match iterable_ty {
            Type::Reference { mutable, .. } => Type::Reference {
                inner: Box::new(element),
                mutable: *mutable,
            },
            _ => {
                if self.is_type_move_tracked(iterable_ty) {
                    self.record_move(iterable);
                }
                element
            }
        }
    }

    /// A `&mut` binding passed bare as a loop head is reborrowed for the whole loop: the
    /// loop walks what it refers to, so the body may not change that through the binding.
    /// A head that lends mutably keeps the binding from being read as well; a `m.keys()`
    /// view lends shared, so `exclusive` is false there.
    pub(super) fn hold_head_reborrow(
        &mut self,
        iterator: &str,
        head: &Expr,
        head_ty: &Type,
        exclusive: bool,
    ) {
        let Expr::Identifier(id) = peel_parens(head) else {
            return;
        };
        // A binding the loop name shadows is out of the body's reach already.
        if matches!(head_ty, Type::Reference { mutable: true, .. }) && id.name != iterator {
            self.symbols
                .hold_reborrow_at(iterator, &id.name, "", exclusive);
        }
    }

    /// Make `iterator` borrow a value the loop body declares, when what it binds can hold
    /// a borrow: the row or element a borrowed tensor head lends exists for one step, so
    /// nothing derived from it may leave the body.
    pub(super) fn hold_step_borrow(&mut self, iterator: &str, ty: &Type) {
        let exclusive = matches!(ty, Type::Reference { mutable: true, .. });
        // A space keeps the name out of reach of every program binding.
        let step = format!("{iterator} (one loop step)");
        if self.may_hold_borrow(ty)
            && self
                .symbols
                .define(step.clone(), Type::Void, exclusive)
                .is_ok()
        {
            self.symbols.attach_borrow(iterator, &step, exclusive);
        }
    }

    /// What one step of a `for` over a map binds: the entry `(K, V)` from a by-value
    /// head, which consumes the map, and `(&K, &V)` or `(&K, &mut V)` through a borrow.
    /// A key is never lent mutably: rewritten in place, it would sit in the wrong slot.
    pub(super) fn map_loop_item(
        &mut self,
        iterable: &Expr,
        iterable_ty: &Type,
        (key, value): (Type, Type),
    ) -> Type {
        match iterable_ty {
            Type::Reference { mutable, .. } => Type::Tuple(vec![
                Type::Reference {
                    inner: Box::new(key),
                    mutable: false,
                },
                Type::Reference {
                    inner: Box::new(value),
                    mutable: *mutable,
                },
            ]),
            _ => self.counted_loop_item(iterable, iterable_ty, Type::Tuple(vec![key, value])),
        }
    }

    /// What one step of a `for` over the nominal type `head` binds, through the
    /// `IntoIterator` / `Iterator` protocol.
    ///
    /// A by-value head is consumed into the loop's iterator. `&mut it` over an `Iterator`
    /// drives `it` in place, as `next(&mut self)` already would, and leaves it usable
    /// after the loop. Any other borrow has no protocol impl to resolve against: one on
    /// `&Items` has no syntax yet.
    pub(super) fn protocol_loop_item(
        &mut self,
        iterable: &Expr,
        iterable_ty: &Type,
        head: &Type,
    ) -> Option<Type> {
        // A type parameter iterates by its `Iterator<Item = T>` bound, which also makes
        // `&mut it` drive it in place.
        let item = match (iterable_ty, head) {
            (Type::Reference { mutable: false, .. }, _) => None,
            (_, Type::Generic(param)) => self.bound_iterator_item(
                param,
                super::super::iteration::NEXT_METHOD,
                iterable.span(),
            ),
            (Type::Reference { .. }, _) => self.iterator_item(head),
            _ => self.iteration_item(head),
        };
        if let Some(item) = item {
            if !matches!(iterable_ty, Type::Reference { .. }) {
                self.record_move(iterable);
            }
            return Some(item);
        }
        // The referent peel is what makes a borrow of a protocol type look resolvable,
        // so a borrowed head that misses names the borrow rather than the type.
        let error = match iterable_ty {
            Type::Reference { .. } if self.iteration_item(head).is_some() => {
                TypeError::BorrowedIterableHead {
                    found: iterable_ty.clone(),
                    span: iterable.span(),
                }
            }
            _ => TypeError::NotIterable {
                found: head.clone(),
                span: iterable.span(),
            },
        };
        self.record_error(error);
        None
    }
}
