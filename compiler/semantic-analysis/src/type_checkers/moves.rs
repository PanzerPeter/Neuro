//! Move-by-default ownership analysis.
//!
//! A non-`Copy` value is *moved* out of its source binding when it is placed
//! into a new owner: the initializer of a `val`/`mut`, the right-hand side of an
//! assignment, a `return` value, or a by-value call argument. After a move the
//! source binding is invalid, and reading it is a `UseOfMovedValue` error
//! (emitted from the `Expr::Identifier` arm in `expressions/mod.rs`).
//!
//! It flags only place expressions in a consuming position. Each arm of an `if` or
//! a `match` starts from the state before the region (see
//! `SymbolTable::snapshot_moves`), and past the region the moves of every arm that
//! falls through are joined back in (`SymbolTable::join_moves`): the binding may be
//! gone, so a later read is a use of a moved value.
//!
//! A move out of a *sub-place* (`l.w`, `(o).inner.w`) is recorded against the
//! place's ROOT binding rather than the one field, because the language leaves a
//! struct whose field has been moved out partially moved and unusable as a whole.
//! Reaching the place through a borrow is not a move at all but an error: a
//! `&self` method that consumes `self.w` would release a buffer its caller still
//! owns, once per call.
//!
//! A loop body is the one region where restoring the state is not the whole
//! story. The restore is right for what follows the loop (it may run zero times,
//! so the binding may still own its value there) but a move that is still
//! outstanding when the body *ends* is one the next iteration performs again on a
//! binding that owns nothing. `report_loop_body_moves` reports those before the
//! restore, which is what keeps the second iteration from freeing the same buffer
//! twice.

use ast_types::{Expr, Stmt};
use shared_types::{Literal, Span};

use crate::errors::TypeError;
use crate::types::Type;

use super::TypeChecker;
use crate::symbol_table::MoveState;

/// The method receiver. It is bound as the struct type rather than `&Struct`, so
/// that a field read and a `&mut self` field write stay ordinary field access, which
/// leaves the receiver's OWNERSHIP unrecorded in its type: `self_is_owned` carries it
/// instead. A borrowed receiver's fields belong to the caller and may not be moved
/// out; a consuming one's are the callee's. `self` is a keyword, so no other binding
/// can wear the name.
const SELF_RECEIVER: &str = "self";

/// The binding a place is rooted in, looking through a borrow written in the place itself:
/// `d` for `*&d`, and `self` for `*self`, which the parser reads as `*&self`.
fn borrowee_name(place: &Expr) -> Option<String> {
    match place {
        Expr::Identifier(ident) => Some(ident.name.clone()),
        Expr::Paren(object, _)
        | Expr::Deref {
            operand: object, ..
        }
        | Expr::Reference {
            operand: object, ..
        }
        | Expr::FieldAccess { object, .. }
        | Expr::TupleIndex { object, .. }
        | Expr::Index { object, .. } => borrowee_name(object),
        _ => None,
    }
}

impl TypeChecker {
    /// Record the move that occurs when `expr` appears in a consuming position.
    ///
    /// Moves apply to a place expression (an identifier or a field path rooted
    /// in one, either possibly wrapped in parentheses) whose value has a
    /// move-tracked type. A literal, a `.clone()` call, or any compound
    /// expression produces a fresh value and moves nothing here; nested
    /// consuming positions (e.g. an argument inside a call) are handled where
    /// that call's arguments are checked.
    pub(crate) fn record_move(&mut self, expr: &Expr) {
        self.record_move_outside(expr, &[]);
    }

    /// [`Self::record_move`] for a value that may be the tail of an `if`, a `match` or
    /// a block. Such an expression yields one of its arms' tails, so each tail is moved
    /// the way a place written in the consuming position itself would be. `local` holds
    /// the names the arms declare: their scopes have closed by now, so a tail naming one
    /// of them moved an arm-local value, not an outer binding of the same name.
    fn record_move_outside(&mut self, expr: &Expr, local: &[String]) {
        let mut place = expr;
        while let Expr::Paren(inner, _) = place {
            place = inner;
        }

        match place {
            Expr::If {
                then_block,
                else_if_blocks,
                else_block,
                ..
            } => {
                self.record_tail_move(then_block, local);
                for (_, block) in else_if_blocks {
                    self.record_tail_move(block, local);
                }
                if let Some(block) = else_block {
                    self.record_tail_move(block, local);
                }
                return;
            }
            Expr::Block { stmts, .. } | Expr::Unsafe { stmts, .. } => {
                self.record_tail_move(stmts, local);
                return;
            }
            Expr::Match { arms, .. } => {
                for arm in arms {
                    let mut names = local.to_vec();
                    for pattern in &arm.patterns {
                        names.extend(pattern.binding_names());
                    }
                    self.record_move_outside(&arm.body, &names);
                }
                return;
            }
            _ => {}
        }
        if Self::place_root_name(place).is_some_and(|root| local.contains(&root)) {
            return;
        }
        if let Some((slot_ty, behind_borrow)) = self.slot_place_type(place)
            && self.is_type_move_tracked(&slot_ty)
        {
            let name = borrowee_name(place).unwrap_or_else(|| "value".to_string());
            self.record_error(match behind_borrow {
                true => TypeError::CannotMoveOutOfBorrow {
                    name,
                    span: place.span(),
                },
                false => TypeError::CannotMoveOutOfCollection {
                    ty: slot_ty,
                    span: place.span(),
                },
            });
            return;
        }

        // A constant is a value, not an owner, so it cannot be moved from.
        if let Expr::Identifier(ident) = place {
            let binding_ty = self.symbols.lookup(&ident.name).map(|info| info.ty.clone());

            if binding_ty.is_some_and(|ty| self.is_type_move_tracked(&ty)) {
                self.reject_move_of_borrowee(&ident.name, "", ident.span);
                self.symbols.mark_moved(&ident.name, ident.span);
            }
            return;
        }

        if let Some(holder) = self.temporary_drop_parts.get(&place.span()) {
            self.record_error(TypeError::CannotMoveOutOfDrop {
                ty: holder.clone(),
                span: place.span(),
            });
            return;
        }
        let Some((place_ty, behind_borrow)) = self.place_origin(place) else {
            return;
        };
        if !self.is_type_move_tracked(&place_ty) {
            return;
        }
        let Some(root) = Self::place_root_name(place) else {
            return;
        };

        if behind_borrow {
            self.record_error(TypeError::CannotMoveOutOfBorrow {
                name: root,
                span: place.span(),
            });
            return;
        }

        if let Some(holder) = self.destructor_holder(place) {
            self.record_error(TypeError::CannotMoveOutOfDrop {
                ty: holder,
                span: place.span(),
            });
            return;
        }
        self.reject_move_of_borrowee(&root, &Self::borrow_path(place), place.span());
        let path = Self::place_path(place).unwrap_or_default();
        self.symbols.mark_place_moved(&root, &path, place.span());
    }

    /// The type implementing `Drop` that `place` would move a part out of, if any. Its
    /// destructor reads every field, after the part's new owner may have released it.
    fn destructor_holder(&self, place: &Expr) -> Option<Type> {
        let object = match place {
            Expr::Paren(inner, _) => return self.destructor_holder(inner),
            Expr::FieldAccess { object, .. }
            | Expr::TupleIndex { object, .. }
            | Expr::Index { object, .. } => object,
            _ => return None,
        };
        if let Some((ty, _)) = self.place_origin(object)
            && self.type_implements_trait(ty.referent(), "Drop")
        {
            return Some(ty.referent().clone());
        }
        self.destructor_holder(object)
    }

    /// Record `object.field`, of type `field_ty`, in `temporary_drop_parts` when `object`
    /// is a temporary (no binding roots it) that is, or sits inside, a value whose type
    /// implements `Drop`, and the field is an owner. A by-value use of it is then refused
    /// as a move out of that value would be; a borrow or a method call on it is not
    /// a move, and the backend keeps the whole temporary to the end of the statement.
    pub(crate) fn note_temporary_drop_part(
        &mut self,
        object: &Expr,
        object_ty: &Type,
        field_ty: &Type,
        span: Span,
    ) {
        if matches!(object_ty, Type::Reference { .. })
            || self.place_origin(object).is_some()
            || !self.is_type_move_tracked(field_ty)
        {
            return;
        }
        let mut inner = object;
        while let Expr::Paren(expr, _) = inner {
            inner = expr;
        }
        let holder = match self.type_implements_trait(object_ty, "Drop") {
            true => Some(object_ty.clone()),
            false => self.temporary_drop_parts.get(&inner.span()).cloned(),
        };
        if let Some(holder) = holder {
            self.temporary_drop_parts.insert(span, holder);
        }
    }

    /// Move the value a block yields: its trailing expression, or a trailing `if` with an
    /// `else`, which the parser shapes as a statement.
    pub(crate) fn record_tail_move(&mut self, stmts: &[Stmt], outer: &[String]) {
        let mut local = outer.to_vec();
        for stmt in stmts {
            match stmt {
                Stmt::VarDecl { name, .. } => local.push(name.name.clone()),
                Stmt::ValElse { pattern, .. } => local.extend(pattern.binding_names()),
                _ => {}
            }
        }
        match stmts.last() {
            Some(Stmt::Expr(tail)) => self.record_move_outside(tail, &local),
            Some(Stmt::If {
                then_block,
                else_if_blocks,
                else_block: Some(else_block),
                ..
            }) => {
                self.record_tail_move(then_block, &local);
                for (_, block) in else_if_blocks {
                    self.record_tail_move(block, &local);
                }
                self.record_tail_move(else_block, &local);
            }
            _ => {}
        }
    }

    /// The path of a sub-place below its root binding, as the move state keys it:
    /// `"label"` for `t.label`, `"0"` for `t.0`, `"1.name"` for `t.1.name`.
    ///
    /// `None` means the place has no statically nameable path (a runtime array index
    /// is the case that matters) and a move through it is recorded against the whole
    /// binding, because the compiler cannot say which element left.
    pub(crate) fn place_path(place: &Expr) -> Option<String> {
        match place {
            Expr::Paren(inner, _) => Self::place_path(inner),
            Expr::Identifier(_) => Some(String::new()),
            Expr::FieldAccess { object, field, .. } => {
                Some(Self::join_path(&Self::place_path(object)?, &field.name))
            }
            Expr::TupleIndex { object, index, .. } => Some(Self::join_path(
                &Self::place_path(object)?,
                &index.to_string(),
            )),
            Expr::Index { object, index, .. } => {
                let Expr::Literal(Literal::Integer(value, _), _) = index.as_ref() else {
                    return None;
                };
                Some(Self::join_path(
                    &Self::place_path(object)?,
                    &value.to_string(),
                ))
            }
            _ => None,
        }
    }

    /// The sub-place a borrow of `place`, or an access to it, counts against: its
    /// statically nameable prefix below the root binding. A runtime index stops the path
    /// at what it indexes, so `&mut p.v[i]` borrows all of `p.v`, and a dereference or a
    /// temporary stops it at the root, so `&mut (*r).a` borrows all of `r`.
    pub(crate) fn borrow_path(place: &Expr) -> String {
        Self::nameable_prefix(place).0
    }

    /// The nameable prefix of `place`, and whether it is all of `place`.
    fn nameable_prefix(place: &Expr) -> (String, bool) {
        let (base, segment) = match place {
            Expr::Paren(inner, _) => return Self::nameable_prefix(inner),
            Expr::Identifier(_) => return (String::new(), true),
            Expr::FieldAccess { object, field, .. } => (object, field.name.clone()),
            Expr::TupleIndex { object, index, .. } => (object, index.to_string()),
            Expr::Index { object, index, .. } => match index.as_ref() {
                Expr::Literal(Literal::Integer(value, _), _) => (object, value.to_string()),
                _ => return (Self::nameable_prefix(object).0, false),
            },
            _ => return (String::new(), false),
        };
        match Self::nameable_prefix(base) {
            (prefix, true) => (Self::join_path(&prefix, &segment), true),
            stopped => stopped,
        }
    }

    fn join_path(prefix: &str, segment: &str) -> String {
        if prefix.is_empty() {
            segment.to_string()
        } else {
            format!("{}.{}", prefix, segment)
        }
    }

    /// Record the part of type `part_ty` at `span`, reached through `object`, when `object`
    /// is a borrow no binding holds (`*view(&d)`, `(&d).items`). [`Self::place_origin`]
    /// cannot see that one, and the part belongs to the borrowee all the same.
    pub(crate) fn note_temporary_borrow_part(
        &mut self,
        object: &Expr,
        object_ty: &Type,
        part_ty: &Type,
        span: Span,
    ) {
        if matches!(object_ty, Type::Reference { .. }) && self.place_origin(object).is_none() {
            self.slot_reads.insert(span, (part_ty.clone(), true));
        }
    }

    /// The type of `place` when it is a `Vec` or slice element, or what a temporary borrow
    /// reaches, or a field or element of one, with whether it sits behind a borrow. `None`
    /// for every other place. The expression was checked before it is moved, which is what
    /// recorded it.
    fn slot_place_type(&self, place: &Expr) -> Option<(Type, bool)> {
        if let Some(slot) = self.slot_reads.get(&place.span()) {
            return Some(slot.clone());
        }
        match place {
            Expr::Paren(inner, _) => self.slot_place_type(inner),
            // An array inside a slot is part of the slot.
            Expr::Index { object, .. } => {
                let (object_ty, behind_borrow) = self.slot_place_type(object)?;
                match object_ty.referent() {
                    Type::Array { element, .. } => Some(((**element).clone(), behind_borrow)),
                    _ => None,
                }
            }
            Expr::FieldAccess { object, field, .. } => {
                let (object_ty, behind_borrow) = self.slot_place_type(object)?;
                let Type::Struct(name) = object_ty.referent() else {
                    return None;
                };
                self.struct_defs
                    .get(name)?
                    .iter()
                    .find(|(n, _)| n == &field.name)
                    .map(|(_, ty)| (ty.clone(), behind_borrow))
            }
            Expr::TupleIndex { object, index, .. } => {
                let (object_ty, behind_borrow) = self.slot_place_type(object)?;
                self.tuple_element_type(object_ty.referent(), *index)
                    .map(|ty| (ty, behind_borrow))
            }
            _ => None,
        }
    }

    /// Record the move of the receiver of a consuming (`self`) method call, or reject
    /// the call when the receiver is not the caller's to give away.
    ///
    /// Two shapes reach the callee without owning what they name: a `&T` / `&mut T`
    /// receiver, and the `self` of a borrowing method. Both would have the callee
    /// destroy a value its owner still holds, so both are errors rather than moves. A
    /// temporary receiver (`Point::new(1.0, 2.0).into_tuple()`) owns its value and is
    /// simply consumed, which is why no place root is required here.
    pub(crate) fn record_consumed_receiver(&mut self, object: &Expr, obj_ty: &Type, span: Span) {
        let root = Self::place_root_name(object);
        if matches!(obj_ty, Type::Reference { .. })
            || (root.as_deref() == Some(SELF_RECEIVER) && !self.self_is_owned)
        {
            self.record_error(TypeError::CannotMoveOutOfBorrow {
                name: root.unwrap_or_else(|| "value".to_string()),
                span,
            });
            return;
        }
        self.record_move(object);
    }

    /// Reject moving the sub-place `path` of `name` out from under a live borrow of any
    /// part of it: the borrow would be left pointing at storage the binding no longer owns.
    ///
    /// Every borrow counts, transient ones included: a `&mut` in flight as another
    /// operand of the same call is exactly as dangling as one a binding holds.
    ///
    /// An exclusive borrow held by a *binding* is the one case skipped, because it
    /// froze the name against any access at all and the read arm has already reported
    /// naming it here; reporting again would name one mistake twice.
    fn reject_move_of_borrowee(&mut self, name: &str, path: &str, span: Span) {
        let Some((shared, exclusive)) = self.symbols.borrow_counts_at(name, path) else {
            return;
        };
        if shared + exclusive == 0 {
            return;
        }
        if self
            .symbols
            .persistent_borrow_counts_at(name, path)
            .is_some_and(|(_, persistent_exclusive)| persistent_exclusive > 0)
        {
            return;
        }
        self.record_error(TypeError::CannotMoveWhileBorrowed {
            name: name.to_string(),
            span,
        });
    }

    /// Where the binding `expr` is rooted in was moved out, if it already has been.
    ///
    /// Used where a consuming position is checked *after* another consuming position
    /// in the same expression has been recorded, so that the second one sees the
    /// first one's move instead of reading a binding that only still looks owned.
    pub(crate) fn place_moved_at(&self, expr: &Expr) -> Option<(String, Span)> {
        let mut place = expr;
        while let Expr::Paren(inner, _) = place {
            place = inner;
        }
        let root = Self::place_root_name(place)?;
        let path = Self::place_path(place).unwrap_or_default();
        let moved_at = self.symbols.place_moved_at(&root, &path)?;
        Some((root, moved_at))
    }

    /// The type a place expression denotes, paired with whether reaching it
    /// crossed a reference.
    ///
    /// `None` means the expression is not a place rooted in a binding (a call
    /// result or a literal) which owns nothing a caller could move out of.
    pub(crate) fn place_origin(&self, place: &Expr) -> Option<(Type, bool)> {
        match place {
            Expr::Paren(inner, _) => self.place_origin(inner),
            Expr::Identifier(ident) => self.symbols.lookup(&ident.name).map(|info| {
                let borrowed_receiver = ident.name == SELF_RECEIVER && !self.self_is_owned;
                (info.ty.clone(), borrowed_receiver)
            }),
            Expr::Deref { operand, .. } => match self.place_origin(operand)?.0 {
                Type::Reference { inner, .. } => Some((*inner, true)),
                _ => None,
            },
            Expr::FieldAccess { object, field, .. } => {
                let (object_ty, behind_borrow) = self.place_origin(object)?;
                let behind_borrow = behind_borrow || matches!(object_ty, Type::Reference { .. });
                let Type::Struct(name) = object_ty.referent() else {
                    return None;
                };
                let field_ty = self
                    .struct_defs
                    .get(name)?
                    .iter()
                    .find(|(n, _)| n == &field.name)
                    .map(|(_, ty)| ty.clone())?;
                Some((field_ty, behind_borrow))
            }
            // An array element and a tuple element are places in their own right. The
            // move is still recorded against the ROOT binding, because an aggregate
            // with an element moved out is partially moved and unusable as a whole:
            // the same rule a struct field follows, and the reason a runtime index
            // needs no per-element state here.
            Expr::Index { object, .. } => {
                let (object_ty, behind_borrow) = self.place_origin(object)?;
                let behind_borrow = behind_borrow || matches!(object_ty, Type::Reference { .. });
                match object_ty.referent() {
                    Type::Array { element, .. } => Some(((**element).clone(), behind_borrow)),
                    _ => None,
                }
            }
            Expr::TupleIndex { object, index, .. } => {
                let (object_ty, behind_borrow) = self.place_origin(object)?;
                let behind_borrow = behind_borrow || matches!(object_ty, Type::Reference { .. });
                self.tuple_element_type(object_ty.referent(), *index)
                    .map(|ty| (ty, behind_borrow))
            }
            _ => None,
        }
    }

    /// Report every binding the just-checked loop body moved out of and did not
    /// replace, given the move state captured before the body ran.
    ///
    /// A loop body's moves are restored afterwards because the loop may run zero
    /// times, but a move that is still outstanding when the body ends is a move the
    /// *next* iteration performs again on a binding that no longer owns anything:
    /// a double free at run time rather than a diagnostic. Call this with the scope
    /// stack the snapshot was taken on: bindings declared inside the body have gone
    /// with its scope, which is what leaves only the outer ones.
    pub(crate) fn report_loop_body_moves(&mut self, snapshot: &[MoveState], body: &[Stmt]) {
        // A body that always leaves the loop runs its move once, so there is no
        // second iteration to catch.
        if stmts_exit_loop(body) {
            return;
        }

        for (name, span) in self.symbols.moves_since(snapshot) {
            self.record_error(TypeError::MovedInLoopBody { name, span });
        }
    }
}

/// Whether a statement list always leaves the enclosing loop before falling off its
/// end, via `break` or `return`.
///
/// `continue` is deliberately not an exit: it starts the next iteration, which is
/// exactly the repetition this predicate exists to detect. Nested loops are not
/// descended into either: a `break` inside one targets that loop, not this one.
fn stmts_exit_loop(stmts: &[Stmt]) -> bool {
    stmts.iter().any(stmt_exits_loop)
}

fn stmt_exits_loop(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Break { .. } | Stmt::Return { .. } => true,
        Stmt::If {
            then_block,
            else_if_blocks,
            else_block: Some(else_block),
            ..
        } => {
            stmts_exit_loop(then_block)
                && else_if_blocks
                    .iter()
                    .all(|(_, block)| stmts_exit_loop(block))
                && stmts_exit_loop(else_block)
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests;
