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
            let name = Self::place_root_name(place).unwrap_or_else(|| "value".to_string());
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

    /// The type of `place` when it is a `Vec` or slice element, or a field or tuple
    /// element of one, with whether the element sits behind a borrow (a slice). `None`
    /// for every other place, a temporary collection's element included only when its
    /// index was checked, which every index expression is before it is moved.
    fn slot_place_type(&self, place: &Expr) -> Option<(Type, bool)> {
        match place {
            Expr::Paren(inner, _) => self.slot_place_type(inner),
            Expr::Index { object, span, .. } => match self.slot_reads.get(span) {
                Some(slot) => Some(slot.clone()),
                // An array inside a slot is part of the slot.
                None => {
                    let (object_ty, behind_borrow) = self.slot_place_type(object)?;
                    match object_ty.referent() {
                        Type::Array { element, .. } => Some(((**element).clone(), behind_borrow)),
                        _ => None,
                    }
                }
            },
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
mod tests {
    use crate::type_check;
    use syntax_parsing::parse;

    fn errors(source: &str) -> Vec<String> {
        let ast = parse(source).expect("source should parse");
        match type_check(&ast) {
            Ok(_) => Vec::new(),
            Err(errs) => errs.iter().map(|e| e.to_string()).collect(),
        }
    }

    #[test]
    fn move_then_use_is_rejected() {
        let errs = errors(
            r#"
            func main() -> i32 {
                val s1: string = "Hello"
                val s2: string = s1
                val n: u64 = s1.len()
                return 0
            }
            "#,
        );
        assert!(
            errs.iter().any(|e| e.contains("use of moved value 's1'")),
            "expected use-of-moved diagnostic, got {errs:?}"
        );
    }

    #[test]
    fn move_into_call_then_use_is_rejected() {
        let errs = errors(
            r#"
            func consume(s: string) -> i32 { 0 }
            func main() -> i32 {
                val greeting: string = "Hi"
                val r: i32 = consume(greeting)
                val n: u64 = greeting.len()
                return 0
            }
            "#,
        );
        assert!(
            errs.iter()
                .any(|e| e.contains("use of moved value 'greeting'")),
            "expected use-of-moved diagnostic, got {errs:?}"
        );
    }

    #[test]
    fn clone_does_not_move_receiver() {
        let errs = errors(
            r#"
            func main() -> i32 {
                val a: string = "hello"
                val b: string = a.clone()
                if a == b {
                    return 1
                }
                return 0
            }
            "#,
        );
        assert!(errs.is_empty(), "clone must not move; got {errs:?}");
    }

    #[test]
    fn copy_scalars_do_not_move() {
        let errs = errors(
            r#"
            func main() -> i32 {
                val a: i32 = 5
                val b: i32 = a
                val c: i32 = a + b
                return c
            }
            "#,
        );
        assert!(errs.is_empty(), "scalars are Copy; got {errs:?}");
    }

    #[test]
    fn a_move_in_one_branch_is_a_move_after_the_branch() {
        // `s` is moved only when the `if` runs its arm, so after the `if` it may be gone
        // and the later read is a use of a moved value. Accepting it read a buffer the
        // callee had already released.
        let errs = errors(
            r#"
            func consume(s: string) -> i32 { 0 }
            func main() -> i32 {
                val s: string = "hi"
                if true {
                    val r: i32 = consume(s)
                }
                val n: u64 = s.len()
                return 0
            }
            "#,
        );
        assert!(
            errs.iter().any(|e| e.contains("use of moved value 's'")),
            "a conditional move must reach past the branch; got {errs:?}"
        );
    }

    #[test]
    fn a_move_in_a_branch_that_leaves_does_not_reach_past_it() {
        // The arm that moved `s` returns, so every path reaching the read kept `s`. The
        // same holds for a sibling arm, for a `match` arm, and for an arm that gives
        // the binding a fresh value before it ends.
        let errs = errors(
            r#"
            enum E { A, B }
            func consume(s: string) -> i32 { 0 }
            func main() -> i32 {
                mut s: string = "hi"
                val e = E::A
                if false {
                    return consume(s)
                } else if true {
                    val r: i32 = consume(s)
                    s = "again"
                }
                match e {
                    E::A => { return consume(s) },
                    E::B => {}
                }
                return s.len() as i32
            }
            "#,
        );
        assert!(errs.is_empty(), "no path moved `s`; got {errs:?}");
    }

    #[test]
    fn a_move_in_one_match_arm_is_a_move_after_the_match() {
        let errs = errors(
            r#"
            enum E { A, B }
            func consume(s: string) -> i32 { 0 }
            func main() -> i32 {
                val s: string = "hi"
                val e = E::A
                val k = match e {
                    E::A => consume(s),
                    E::B => 1
                }
                return s.len() as i32 + k
            }
            "#,
        );
        assert!(
            errs.iter().any(|e| e.contains("use of moved value 's'")),
            "a move in one arm must reach past the match; got {errs:?}"
        );
    }

    #[test]
    fn non_copy_struct_move_then_use_is_rejected() {
        let errs = errors(
            r#"
            struct Point { x: i32, y: i32 }
            func main() -> i32 {
                val a = Point { x: 1, y: 2 }
                val b = a
                val r = a.x
                return 0
            }
            "#,
        );
        assert!(
            errs.iter().any(|e| e.contains("use of moved value 'a'")),
            "a non-Copy struct must move; got {errs:?}"
        );
    }

    #[test]
    fn copy_struct_does_not_move() {
        let errs = errors(
            r#"
            @derive(Copy, Clone)
            struct Point { x: i32, y: i32 }
            func main() -> i32 {
                val a = Point { x: 1, y: 2 }
                val b = a
                val r = a.x
                return 0
            }
            "#,
        );
        assert!(errs.is_empty(), "a Copy struct must not move; got {errs:?}");
    }

    #[test]
    fn move_in_a_tail_expression_is_counted_once() {
        // The tail expression is the implicit return, and it is the last use of `p`.
        // Checking it twice would see the move it performed itself.
        let errs = errors(
            r#"
            struct Point { x: i32, y: i32 }
            func total(p: Point) -> i32 { p.x + p.y }
            func main() -> i32 {
                val p = Point { x: 1, y: 2 }
                total(p)
            }
            "#,
        );
        assert!(
            errs.is_empty(),
            "a move in the tail expression must not report itself; got {errs:?}"
        );
    }

    #[test]
    fn move_in_a_tail_method_expression_is_counted_once() {
        let errs = errors(
            r#"
            struct Sink { n: i32 }
            impl Sink {
                func swallow(&self, s: string) -> i32 { self.n }
            }
            func main() -> i32 {
                val s: Sink = Sink { n: 1 }
                val text: string = "hi"
                s.swallow(text)
            }
            "#,
        );
        assert!(
            errs.is_empty(),
            "a move in a tail method call must not report itself; got {errs:?}"
        );
    }

    #[test]
    fn a_real_use_after_move_in_a_tail_expression_is_reported_once() {
        // The genuine error still fires, and only once, since the tail is no
        // longer checked twice.
        let errs = errors(
            r#"
            func consume(s: string) -> i32 { 0 }
            func main() -> i32 {
                val s: string = "hi"
                val first: i32 = consume(s)
                consume(s)
            }
            "#,
        );
        let moved: Vec<_> = errs
            .iter()
            .filter(|e| e.contains("use of moved value 's'"))
            .collect();
        assert_eq!(
            moved.len(),
            1,
            "expected exactly one use-of-moved diagnostic, got {errs:?}"
        );
    }

    #[test]
    fn derive_copy_with_non_copy_field_is_rejected() {
        let errs = errors(
            r#"
            @derive(Copy)
            struct Holder { name: string }
            func main() -> i32 { 0 }
            "#,
        );
        assert!(
            errs.iter().any(|e| e.contains("cannot be `Copy`")),
            "Copy with a string field must be rejected; got {errs:?}"
        );
    }

    #[test]
    fn struct_clone_does_not_move_receiver() {
        let errs = errors(
            r#"
            @derive(Clone)
            struct Point { x: i32, y: i32 }
            func main() -> i32 {
                val a = Point { x: 1, y: 2 }
                val b = a.clone()
                val r = a.x
                return r
            }
            "#,
        );
        assert!(
            errs.is_empty(),
            "clone must not move the receiver; got {errs:?}"
        );
    }

    #[test]
    fn clone_on_non_clone_struct_is_rejected() {
        let errs = errors(
            r#"
            struct Point { x: i32, y: i32 }
            func main() -> i32 {
                val a = Point { x: 1, y: 2 }
                val b = a.clone()
                return 0
            }
            "#,
        );
        assert!(
            errs.iter()
                .any(|e| e.contains("method") || e.contains("clone")),
            "clone on a non-Clone struct must be rejected; got {errs:?}"
        );
    }

    #[test]
    fn borrowing_a_string_does_not_move_it() {
        // Passing `&s` borrows rather than moves, so `s` stays usable afterward.
        let errs = errors(
            r#"
            func describe(s: &string) -> u64 { s.len() }
            func main() -> i32 {
                val s: string = "hello"
                val n: u64 = describe(&s)
                val m: u64 = describe(&s)
                return 0
            }
            "#,
        );
        assert!(errs.is_empty(), "borrowing must not move; got {errs:?}");
    }

    #[test]
    fn borrowing_a_struct_does_not_move_it() {
        let errs = errors(
            r#"
            struct Point { x: i32, y: i32 }
            func read(p: &Point) -> i32 { p.x }
            func main() -> i32 {
                val pt = Point { x: 1, y: 2 }
                val a: i32 = read(&pt)
                val b: i32 = read(&pt)
                return 0
            }
            "#,
        );
        assert!(
            errs.is_empty(),
            "borrowing a struct must not move it; got {errs:?}"
        );
    }

    #[test]
    fn borrowing_a_temporary_is_rejected() {
        let errs = errors(
            r#"
            func main() -> i32 {
                val r = &5
                return 0
            }
            "#,
        );
        assert!(
            errs.iter().any(|e| e.contains("cannot borrow")),
            "borrowing a literal must be rejected; got {errs:?}"
        );
    }

    #[test]
    fn mutable_borrow_of_a_mut_binding_is_accepted() {
        // `&mut` of a `mut` binding type-checks, and `*r` reads/writes through it.
        let errs = errors(
            r#"
            func main() -> i32 {
                mut x: i32 = 5
                val r: &mut i32 = &mut x
                *r = 9
                return *r
            }
            "#,
        );
        assert!(
            errs.is_empty(),
            "&mut of a mut binding is valid; got {errs:?}"
        );
    }

    #[test]
    fn mutable_borrow_of_a_val_binding_is_rejected() {
        let errs = errors(
            r#"
            func main() -> i32 {
                val x: i32 = 5
                val r: &mut i32 = &mut x
                return 0
            }
            "#,
        );
        assert!(
            errs.iter().any(|e| e.contains("cannot mutably borrow")),
            "&mut of a val must be rejected; got {errs:?}"
        );
    }

    #[test]
    fn dereferencing_a_non_reference_is_rejected() {
        let errs = errors(
            r#"
            func main() -> i32 {
                val x: i32 = 5
                val y: i32 = *x
                return 0
            }
            "#,
        );
        assert!(
            errs.iter().any(|e| e.contains("cannot dereference")),
            "deref of a non-reference must be rejected; got {errs:?}"
        );
    }

    #[test]
    fn writing_through_an_immutable_reference_is_rejected() {
        let errs = errors(
            r#"
            func main() -> i32 {
                mut x: i32 = 5
                val r: &i32 = &x
                *r = 9
                return 0
            }
            "#,
        );
        assert!(
            errs.iter().any(|e| e.contains("immutable reference")),
            "writing through &T must be rejected; got {errs:?}"
        );
    }

    #[test]
    fn mut_self_method_type_checks_and_allows_field_write() {
        // A `&mut self` method may assign to `self.field`, and calling it on
        // a `mut` binding is sound.
        let errs = errors(
            r#"
            struct Counter { value: i32 }
            impl Counter {
                func increment(&mut self) { self.value = self.value + 1 }
            }
            func main() -> i32 {
                mut c = Counter { value: 0 }
                c.increment()
                return 0
            }
            "#,
        );
        assert!(errs.is_empty(), "&mut self must type-check; got {errs:?}");
    }

    #[test]
    fn mut_self_field_write_through_self_in_ref_self_is_rejected() {
        // A `&self` method is read-only: assigning to `self.field` must fail.
        let errs = errors(
            r#"
            struct Counter { value: i32 }
            impl Counter {
                func bad(&self) { self.value = 1 }
            }
            func main() -> i32 { 0 }
            "#,
        );
        assert!(
            errs.iter()
                .any(|e| e.contains("immutable") || e.contains("cannot assign")),
            "writing self.field in a &self method must be rejected; got {errs:?}"
        );
    }

    #[test]
    fn mut_self_on_immutable_binding_is_rejected() {
        let errs = errors(
            r#"
            struct Counter { value: i32 }
            impl Counter {
                func increment(&mut self) { self.value = self.value + 1 }
            }
            func main() -> i32 {
                val c = Counter { value: 0 }
                c.increment()
                return 0
            }
            "#,
        );
        assert!(
            errs.iter().any(|e| e.contains("cannot mutably borrow 'c'")),
            "calling &mut self on a val must be rejected; got {errs:?}"
        );
    }

    #[test]
    fn mut_self_call_while_shared_borrowed_is_rejected() {
        let errs = errors(
            r#"
            struct Counter { value: i32 }
            impl Counter {
                func increment(&mut self) { self.value = self.value + 1 }
            }
            func main() -> i32 {
                mut c = Counter { value: 0 }
                val r = &c
                c.increment()
                return r.value
            }
            "#,
        );
        assert!(
            errs.iter()
                .any(|e| e.contains("cannot borrow 'c' as mutable")),
            "calling &mut self while shared-borrowed must conflict; got {errs:?}"
        );
    }

    #[test]
    fn mut_self_on_field_of_immutable_binding_is_rejected() {
        // Mutating `o.inner` through a `&mut self` method needs the *root* binding
        // `o` to be mutable; a `val` root is rejected. Semantic-only: nested
        // struct fields are not lowered yet, so this exercises the check in isolation.
        let errs = errors(
            r#"
            struct Inner { v: i32 }
            struct Outer { inner: Inner }
            impl Inner {
                func bump(&mut self) { self.v = self.v + 1 }
            }
            func main() -> i32 {
                val o = Outer { inner: Inner { v: 0 } }
                o.inner.bump()
                return 0
            }
            "#,
        );
        assert!(
            errs.iter().any(|e| e.contains("cannot mutably borrow 'o'")),
            "a &mut self call rooted in a val binding must be rejected; got {errs:?}"
        );
    }

    #[test]
    fn mut_self_on_temporary_receiver_is_rejected() {
        // A call-result receiver has no place to borrow, so a `&mut self` call on it
        // is rejected like any `&mut` of a temporary value.
        let errs = errors(
            r#"
            struct C { v: i32 }
            impl C {
                func new() -> C { C { v: 0 } }
                func bump(&mut self) { self.v = self.v + 1 }
            }
            func main() -> i32 {
                C::new().bump()
                return 0
            }
            "#,
        );
        assert!(
            errs.iter().any(|e| e.contains("cannot borrow")),
            "a &mut self call on a temporary must be rejected; got {errs:?}"
        );
    }

    #[test]
    fn a_consuming_call_moves_its_receiver() {
        let errs = errors(
            r#"
            struct Wrapper { label: string }
            impl Wrapper {
                func unwrap(self) -> string { self.label }
            }
            func main() -> i32 {
                val w = Wrapper { label: "x" }
                val a = w.unwrap()
                val b = w.unwrap()
                return 0
            }
            "#,
        );
        assert!(
            errs.iter().any(|e| e.contains("use of moved value 'w'")),
            "a consuming call must move its receiver; got {errs:?}"
        );
    }

    #[test]
    fn a_copy_receiver_is_not_consumed() {
        // `self` on a `Copy` struct duplicates rather than moves, which is what lets an
        // operator-trait method keep its operand usable after the call.
        let errs = errors(
            r#"
            @derive(Copy, Clone)
            struct P { v: i32 }
            impl P {
                func into_v(self) -> i32 { self.v }
            }
            func main() -> i32 {
                val p = P { v: 1 }
                val a = p.into_v()
                return p.into_v()
            }
            "#,
        );
        assert!(
            errs.is_empty(),
            "a Copy receiver is not consumed; got {errs:?}"
        );
    }

    #[test]
    fn a_borrowing_method_cannot_consume_its_receiver() {
        let errs = errors(
            r#"
            struct Wrapper { label: string }
            impl Wrapper {
                func unwrap(self) -> string { self.label }
                func leak(&self) -> string { self.unwrap() }
            }
            func main() -> i32 { 0 }
            "#,
        );
        assert!(
            errs.iter().any(|e| e.contains("cannot move out of 'self'")),
            "a `&self` body owns nothing to give away; got {errs:?}"
        );
    }

    #[test]
    fn a_consuming_method_may_move_a_field_out_of_self() {
        let errs = errors(
            r#"
            struct Wrapper { label: string }
            impl Wrapper {
                func unwrap(self) -> string { self.label }
            }
            func main() -> i32 { 0 }
            "#,
        );
        assert!(
            errs.is_empty(),
            "a consuming receiver owns its fields; got {errs:?}"
        );
    }

    #[test]
    fn a_reference_receiver_cannot_be_consumed() {
        let errs = errors(
            r#"
            struct Wrapper { label: string }
            impl Wrapper {
                func unwrap(self) -> string { self.label }
            }
            func take(w: &Wrapper) -> string { w.unwrap() }
            func main() -> i32 { 0 }
            "#,
        );
        assert!(
            errs.iter().any(|e| e.contains("cannot move out of 'w'")),
            "a `&Wrapper` parameter owns nothing to give away; got {errs:?}"
        );
    }

    #[test]
    fn a_consuming_method_may_not_return_a_reference_into_self() {
        // The receiver is destroyed when the method returns, so a borrow of it would
        // outlive the value it points at.
        let errs = errors(
            r#"
            struct Wrapper { label: string }
            impl Wrapper {
                func peek(self) -> &string { &self.label }
            }
            func main() -> i32 { 0 }
            "#,
        );
        assert!(
            !errs.is_empty(),
            "a reference into a consumed receiver must be rejected; got {errs:?}"
        );
    }

    #[test]
    fn moving_a_field_marks_the_whole_binding() {
        // A struct with a field moved out is partially moved and unusable as a
        // whole, so the root binding is what the diagnostic names.
        let errs = errors(
            r#"
            struct Holder { name: string }
            func consume(s: string) -> i32 { 0 }
            func main() -> i32 {
                val h = Holder { name: "hi" }
                val r: i32 = consume(h.name)
                val n: u64 = h.name.len()
                return 0
            }
            "#,
        );
        assert!(
            errs.iter().any(|e| e.contains("use of moved value 'h'")),
            "a moved-out field must move its struct; got {errs:?}"
        );
    }

    #[test]
    fn moving_a_copy_field_moves_nothing() {
        let errs = errors(
            r#"
            struct Point { x: i32, y: i32 }
            func consume(v: i32) -> i32 { v }
            func main() -> i32 {
                val p = Point { x: 1, y: 2 }
                val r: i32 = consume(p.x)
                return p.y
            }
            "#,
        );
        assert!(errs.is_empty(), "a Copy field moves nothing; got {errs:?}");
    }

    #[test]
    fn moving_a_field_out_of_a_borrowed_receiver_is_rejected() {
        let errs = errors(
            r#"
            struct Holder { name: string }
            func consume(s: string) -> i32 { 0 }
            impl Holder {
                func give(&self) -> i32 { consume(self.name) }
            }
            func main() -> i32 { 0 }
            "#,
        );
        assert!(
            errs.iter().any(|e| e.contains("cannot move out of 'self'")),
            "a &self receiver owns nothing to give away; got {errs:?}"
        );
    }

    #[test]
    fn reading_a_borrowee_while_mutably_borrowed_is_rejected() {
        let errs = errors(
            r#"
            func main() -> i32 {
                mut n: i32 = 1
                val r: &mut i32 = &mut n
                val read: i32 = n
                *r = 5
                return 0
            }
            "#,
        );
        assert!(
            errs.iter()
                .any(|e| e.contains("cannot use 'n' while it is mutably borrowed")),
            "reading a place under a live &mut must be rejected; got {errs:?}"
        );
    }

    #[test]
    fn reading_a_borrowee_while_shared_borrowed_is_accepted() {
        let errs = errors(
            r#"
            func main() -> i32 {
                val n: i32 = 1
                val r: &i32 = &n
                val read: i32 = n
                return read + *r
            }
            "#,
        );
        assert!(
            errs.is_empty(),
            "a shared borrow must still allow reads; got {errs:?}"
        );
    }

    #[test]
    fn moving_a_borrowee_while_shared_borrowed_is_rejected() {
        let errs = errors(
            r#"
            func consume(s: string) -> u64 { s.len() }
            func main() -> i32 {
                val s: string = "hello"
                val b: &string = &s
                val n: u64 = consume(s)
                return 0
            }
            "#,
        );
        assert!(
            errs.iter()
                .any(|e| e.contains("cannot move out of 's' while it is borrowed")),
            "moving out from under a live & must be rejected; got {errs:?}"
        );
    }

    #[test]
    fn moving_a_borrowed_field_names_the_root_binding() {
        let errs = errors(
            r#"
            struct Holder { name: string }
            func consume(s: string) -> u64 { s.len() }
            func main() -> i32 {
                val h = Holder { name: "hi" }
                val b: &Holder = &h
                val n: u64 = consume(h.name)
                return 0
            }
            "#,
        );
        assert!(
            errs.iter()
                .any(|e| e.contains("cannot move out of 'h' while it is borrowed")),
            "a borrowed struct must not give a field away; got {errs:?}"
        );
    }

    #[test]
    fn assigning_to_a_borrowee_is_rejected() {
        let errs = errors(
            r#"
            func main() -> i32 {
                mut n: i32 = 1
                val r: &i32 = &n
                n = 5
                return *r
            }
            "#,
        );
        assert!(
            errs.iter()
                .any(|e| e.contains("cannot assign to 'n' while it is borrowed")),
            "writing a place under a live borrow must be rejected; got {errs:?}"
        );
    }

    #[test]
    fn taking_a_borrow_is_not_a_borrowee_read() {
        // `&x` names `x` in order to borrow it; that is the borrow site's own rule,
        // not an access through the name, so only one diagnostic may fire here.
        let errs = errors(
            r#"
            func main() -> i32 {
                mut n: i32 = 1
                val a: &mut i32 = &mut n
                val b: &mut i32 = &mut n
                return 0
            }
            "#,
        );
        assert!(
            !errs
                .iter()
                .any(|e| e.contains("cannot use 'n' while it is mutably borrowed")),
            "a borrow operand must not report a borrowee read; got {errs:?}"
        );
    }

    #[test]
    fn a_borrow_released_at_scope_exit_frees_the_name() {
        let errs = errors(
            r#"
            func main() -> i32 {
                mut n: i32 = 1
                if true {
                    val r: &mut i32 = &mut n
                    *r = 5
                }
                return n
            }
            "#,
        );
        assert!(
            errs.is_empty(),
            "a borrow that has left scope must not freeze the name; got {errs:?}"
        );
    }

    #[test]
    fn a_transient_borrow_does_not_freeze_the_name_for_the_statement() {
        // `bump(&mut n)` has returned by the time the next operand is evaluated, so
        // its borrow is over even though the statement is not.
        let errs = errors(
            r#"
            func bump(n: &mut i32) -> i32 {
                *n = *n + 1
                return *n
            }
            func combine(a: i32, b: i32) -> i32 { a + b }
            func main() -> i32 {
                mut n: i32 = 1
                return combine(bump(&mut n), n)
            }
            "#,
        );
        assert!(
            errs.is_empty(),
            "a returned call's borrow must not outlive the call; got {errs:?}"
        );
    }

    #[test]
    fn an_operators_borrowed_operand_ends_with_the_operator() {
        // `&y * 2.0` is a fresh tensor holding no borrow, so `y` may move after it in the
        // same expression; a borrow a binding holds still blocks the move.
        let ok = errors(
            r#"
            func main() -> i32 {
                val y: Tensor<f32, [2]> = [1.0, 2.0]
                val a = &y * 2.0 + (1.0 - y)
                return 0
            }
            "#,
        );
        assert!(ok.is_empty(), "the product holds no borrow; got {ok:?}");
        let held = errors(
            r#"
            func main() -> i32 {
                val y: Tensor<f32, [2]> = [1.0, 2.0]
                val r = &y
                val a = r * 2.0 + (1.0 - y)
                return 0
            }
            "#,
        );
        assert!(
            held.iter()
                .any(|e| e.contains("cannot move out of 'y' while it is borrowed")),
            "a held borrow must still block the move; got {held:?}"
        );
    }

    #[test]
    fn reassigning_a_mut_revives_the_binding() {
        let errs = errors(
            r#"
            func consume(s: string) -> i32 { 0 }
            func main() -> i32 {
                mut s: string = "a"
                val r: i32 = consume(s)
                s = "b"
                val n: u64 = s.len()
                return 0
            }
            "#,
        );
        assert!(
            errs.is_empty(),
            "reassignment should clear the moved state; got {errs:?}"
        );
    }

    #[test]
    fn sibling_sub_places_are_moved_independently() {
        let errs = errors(
            r#"
            struct Two { a: string, b: string }
            func main() -> i32 {
                val t: Two = Two { a: "x", b: "y" }
                val first: string = t.a
                val second: string = t.b
                val pair: (string, string) = ("p", "q")
                val left: string = pair.0
                val right: string = pair.1
                return 0
            }
            "#,
        );
        assert!(
            errs.is_empty(),
            "two different elements are two different moves; got {errs:?}"
        );
    }

    #[test]
    fn a_partially_moved_aggregate_may_not_be_read_whole() {
        let errs = errors(
            r#"
            struct Two { a: string, b: string }
            func take(t: Two) -> i32 { 0 }
            func main() -> i32 {
                val t: Two = Two { a: "x", b: "y" }
                val first: string = t.a
                return take(t)
            }
            "#,
        );
        assert!(
            errs.iter().any(|e| e.contains("use of moved value 't'")),
            "the whole value is gone once a part of it is; got {errs:?}"
        );
    }

    #[test]
    fn a_runtime_index_move_takes_the_whole_array() {
        // No static path names the element that left, so the binding as a whole goes.
        let errs = errors(
            r#"
            func main() -> i32 {
                val names: [string; 2] = ["a", "b"]
                mut i: i32 = 0
                val taken: string = names[i]
                val other: string = names[1]
                return 0
            }
            "#,
        );
        assert!(
            errs.iter()
                .any(|e| e.contains("use of moved value 'names'")),
            "a move through a runtime index must be conservative; got {errs:?}"
        );
    }
}
