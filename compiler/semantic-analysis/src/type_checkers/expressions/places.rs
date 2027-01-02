// Place expressions: borrows, dereferences, indexing, and ranges.
//
// Reached from the `check_expr` dispatch in this module's `mod.rs`. Every file
// here adds methods to the same `impl TypeChecker` block.

use super::TypeChecker;
use crate::errors::TypeError;
use crate::type_checkers::statements::temporary_borrow_position;
use crate::types::Type;
use ast_types::{Expr, TensorIndexArg};
use shared_types::{Literal, Span};

impl TypeChecker {
    /// The root binding name of a place expression, peeling parentheses, field
    /// access, and dereference (`(o).inner` and `*o` both root at `o`). A receiver
    /// with no place root (a call or literal temporary) yields `None`.
    pub(crate) fn place_root_name(expr: &Expr) -> Option<String> {
        match expr {
            Expr::Identifier(ident) => Some(ident.name.clone()),
            Expr::Paren(inner, _) => Self::place_root_name(inner),
            Expr::FieldAccess { object, .. } => Self::place_root_name(object),
            Expr::Deref { operand, .. } => Self::place_root_name(operand),
            Expr::Index { object, .. } | Expr::TupleIndex { object, .. } => {
                Self::place_root_name(object)
            }
            _ => None,
        }
    }

    /// Whether `expr` is exactly a binding (an identifier, possibly parenthesised),
    /// as opposed to a sub-place like a field access. Borrow tracking is keyed by
    /// binding, so only a bare binding registers a tracked borrow.
    pub(crate) fn is_bare_binding(expr: &Expr) -> bool {
        match expr {
            Expr::Identifier(_) => true,
            Expr::Paren(inner, _) => Self::is_bare_binding(inner),
            _ => false,
        }
    }

    /// Diagnose a read of the sub-place `path` of `name` while a `&mut` of any part of it
    /// is live. A shared borrow tolerates reads, so only the exclusive count matters. A
    /// name at the base of a longer place is judged by the place's outermost link.
    ///
    /// Only borrows held by a live reference binding freeze the name. A transient
    /// `&mut` handed to a call ends when that call returns, so a later operand of the
    /// same statement (`combine(bump(&mut y), y)`) reads a place nothing is
    /// borrowing any more, and the statement-wide transient count cannot tell that
    /// from a borrow still in flight.
    ///
    /// Not called for the operand of `&`/`&mut` itself: taking a borrow is not an
    /// access through the name, and the exclusivity rule at the borrow site already
    /// reports the conflicting case. [`in_borrow_operand`] is what tells the two apart.
    ///
    /// [`in_borrow_operand`]: TypeChecker::in_borrow_operand
    pub(crate) fn check_borrowee_read(&mut self, name: &str, path: &str, span: Span) {
        if self.in_borrow_operand {
            return;
        }
        let Some((_, exclusive)) = self.symbols.persistent_borrow_counts_at(name, path) else {
            return;
        };
        if exclusive > 0 {
            self.record_error(TypeError::CannotUseWhileMutablyBorrowed {
                name: name.to_string(),
                span,
            });
        }
    }

    /// Borrow `&place` / `&mut place`. The operand is read for its type only: a borrow
    /// never moves the borrowed value.
    pub(super) fn check_reference_expr(
        &mut self,
        operand: &Expr,
        mutable: bool,
        span: &Span,
        expected: Option<&Type>,
    ) -> Option<Type> {
        // A live binding (`val`/`mut`/parameter) is a borrowable place, and so is a
        // field or an element of one. A `const` is an inlined value with no address, and
        // temporaries (literals, calls, operator results) are not places.
        let mut place = operand;
        while let Expr::Paren(inner, _) = place {
            place = inner;
        }
        let binding = match place {
            Expr::Identifier(ident) => self
                .symbols
                .lookup(&ident.name)
                .map(|info| (ident.name.clone(), info.mutable)),
            _ if self.is_borrowable_sub_place(place) => Self::place_root_name(place)
                .and_then(|root| self.symbols.lookup(&root).map(|info| (root, info.mutable))),
            _ => None,
        };
        let Some((name, is_mut_binding)) = binding else {
            // A string literal's bytes are part of the program image, so a shared borrow of
            // one cannot outlive what it points at, wherever it is kept.
            if !mutable && matches!(place, Expr::Literal(Literal::String(_), _)) {
                let expected = match expected {
                    Some(Type::Reference { inner, .. }) => Some(inner.as_ref()),
                    _ => None,
                };
                let inner = self.check_expr(place, expected)?;
                return Some(Type::Reference {
                    inner: Box::new(inner),
                    mutable: false,
                });
            }
            if !mutable && self.temporary_borrow_slot == Some(*span) {
                return self.check_temporary_borrow(operand, *span, expected);
            }
            // An operand an earlier error left untyped has been reported already.
            if self
                .check_borrow_operand(operand)
                .is_some_and(|ty| !matches!(ty, Type::Unknown))
            {
                self.record_error(TypeError::CannotBorrowValue { span: *span });
            }
            return Some(Type::Unknown);
        };
        let inner = self.check_borrow_operand(operand)?;
        if matches!(inner, Type::Unknown) {
            return Some(Type::Unknown);
        }
        // `&mut` demands a writable place: a `mut` binding, or a sub-place reached
        // through a `&mut`, which is as writable as that reference whatever its root
        // was declared. You cannot acquire write access through a reference to a value
        // you may not write directly.
        let writable = match place {
            Expr::Identifier(_) => is_mut_binding,
            _ => self
                .nearest_reference(place, &inner)
                .filter(|_| !matches!(inner, Type::Reference { .. }))
                .unwrap_or(is_mut_binding),
        };
        if mutable && !writable {
            self.record_error(TypeError::CannotBorrowMutably { name, span: *span });
            return Some(Type::Unknown);
        }

        // Aliasing exclusivity. A `&mut` borrow is exclusive:
        // no other borrow of the place, of a part of it or of a place containing it may
        // be live at the same time (a disjoint sibling field may). A
        // shared `&` borrow tolerates other shared borrows but excludes an
        // active `&mut`. The counts sum persistent borrows (held by live
        // reference bindings) and transient borrows (taken earlier in this
        // same statement, e.g. another argument of the same call).
        let path = Self::borrow_path(place);
        if let Some((shared, exclusive)) = self.symbols.borrow_counts_at(&name, &path) {
            if mutable {
                if shared > 0 || exclusive > 0 {
                    self.record_error(TypeError::CannotMutablyBorrowWhileBorrowed {
                        name: name.clone(),
                        span: *span,
                    });
                }
            } else if exclusive > 0 {
                self.record_error(TypeError::CannotBorrowWhileMutablyBorrowed {
                    name: name.clone(),
                    span: *span,
                });
            }
        }
        // Every fresh borrow starts transient; a `val r = &place` initializer
        // is promoted to a persistent borrow by the `VarDecl` handler.
        self.symbols.add_transient_borrow_at(&name, &path, mutable);

        Some(Type::Reference {
            inner: Box::new(inner),
            mutable,
        })
    }

    /// The type of `operand`, a whole argument of a builtin tensor call, which only reads it:
    /// a shared borrow of a temporary may stand there, as in any call.
    pub(crate) fn check_call_operand(
        &mut self,
        operand: &Expr,
        expected: Option<&Type>,
    ) -> Option<Type> {
        self.temporary_borrow_slot = temporary_borrow_position(operand);
        let ty = self.check_expr(operand, expected);
        self.temporary_borrow_slot = None;
        ty
    }

    /// A shared borrow of a temporary passed as a whole call argument. The temporary lives
    /// until the end of its statement, so the borrow may go in as long as the call keeps
    /// none of it, which the call checks once its result is known.
    fn check_temporary_borrow(
        &mut self,
        operand: &Expr,
        span: Span,
        expected: Option<&Type>,
    ) -> Option<Type> {
        let expected = match expected {
            Some(Type::Reference { inner, .. }) => Some(inner.as_ref()),
            _ => None,
        };
        let inner = self.check_expr(operand, expected)?;
        if matches!(inner, Type::Unknown) {
            return Some(Type::Unknown);
        }
        self.call_temporary_borrows.push(span);
        Some(Type::Reference {
            inner: Box::new(inner),
            mutable: false,
        })
    }

    /// Whether `place` is a field or an element reached from a binding through fields,
    /// array, slice or `Vec` elements, tuple elements and dereferences: storage with an
    /// address of its own, which a borrow can point at. A tensor coordinate is not one,
    /// since a tensor element is read out of its buffer rather than named in place, and a
    /// bare `*r` is `r` itself.
    pub(super) fn is_borrowable_sub_place(&self, place: &Expr) -> bool {
        match place {
            Expr::Paren(inner, _) => self.is_borrowable_sub_place(inner),
            Expr::FieldAccess { object, .. } | Expr::TupleIndex { object, .. } => {
                self.is_place_chain(object)
            }
            Expr::Index { object, .. } => {
                self.is_place_chain(object)
                    && self.projection_type(object).is_some_and(|ty| {
                        self.collection_element(&ty).is_some()
                            || matches!(ty.referent(), Type::Array { .. } | Type::Slice(_))
                    })
            }
            _ => false,
        }
    }

    /// The object chain below a borrowed sub-place: a binding, or another link of the
    /// chain [`Self::is_borrowable_sub_place`] accepts, possibly dereferenced.
    fn is_place_chain(&self, expr: &Expr) -> bool {
        match expr {
            Expr::Identifier(_) => true,
            Expr::Paren(inner, _) | Expr::Deref { operand: inner, .. } => {
                self.is_place_chain(inner)
            }
            other => self.is_borrowable_sub_place(other),
        }
    }

    /// Type the base a store navigates to its place (`p.c` in `p.c.x = 1`). The base is
    /// not read: [`Self::refuse_store_while_borrowed`] judges the whole place against the
    /// borrows that overlap it, so a borrow of a sibling (`p.c.y`) does not see the store.
    pub(crate) fn check_store_base(
        &mut self,
        base: impl FnOnce(&mut Self) -> Option<Type>,
    ) -> Option<Type> {
        let outer = std::mem::replace(&mut self.in_borrow_operand, true);
        let ty = base(self);
        self.in_borrow_operand = outer;
        ty
    }

    /// Type the operand of a borrow without treating it as an access to the borrowee.
    ///
    /// `&x` reads `x`'s type, not its value, so the rule that freezes a mutably-borrowed
    /// place against access through its own name does not apply to the borrow site
    /// itself; the exclusivity rules above govern it instead.
    fn check_borrow_operand(&mut self, operand: &Expr) -> Option<Type> {
        let outer = self.in_borrow_operand;
        self.in_borrow_operand = true;
        let ty = self.check_expr(operand, None);
        self.in_borrow_operand = outer;
        ty
    }

    /// Dereference `*operand`: the result is the referent type `T`. The
    /// operand must have a reference type; dereferencing anything else is an
    /// error. Reading through either `&T` or `&mut T` is permitted.
    pub(super) fn check_deref_expr(&mut self, operand: &Expr, span: &Span) -> Option<Type> {
        let operand_ty = self.check_expr(operand, None)?;
        if matches!(operand_ty, Type::Unknown) {
            return Some(Type::Unknown);
        }
        if let Type::Reference { inner, .. } = &operand_ty {
            self.note_temporary_borrow_part(operand, &operand_ty, inner, *span);
        }
        match operand_ty {
            Type::Reference { inner, .. } => Some(*inner),
            other => {
                self.record_error(TypeError::CannotDereference {
                    found: other,
                    span: *span,
                });
                Some(Type::Unknown)
            }
        }
    }

    /// Array indexing `object[index]`: the object is an array (or a
    /// borrow of one, auto-derefed per); the index is an integer; the
    /// result is the element type.
    pub(super) fn check_index_expr(
        &mut self,
        object: &Expr,
        index: &Expr,
        span: &Span,
    ) -> Option<Type> {
        let obj_ty = self.check_index_base(object).unwrap_or(Type::Unknown);
        // A rank-1 tensor is indexed with one argument, which parses as the ordinary
        // index form; the axis rules are the tensor's either way.
        if let Type::Tensor { element, shape } = obj_ty.referent().clone() {
            let axes = [TensorIndexArg::Position(index.clone())];
            return Some(self.check_tensor_index(&element, &shape, &axes, *span));
        }
        // The index is a value of its own, read as one, not a link of the place indexed.
        let in_chain = std::mem::replace(&mut self.in_sub_place, false);
        let in_operand = std::mem::replace(&mut self.in_borrow_operand, false);
        let idx_ty = self.check_expr(index, None).unwrap_or(Type::Unknown);
        self.in_sub_place = in_chain;
        self.in_borrow_operand = in_operand;

        if !matches!(idx_ty, Type::Unknown) && !idx_ty.is_integer() {
            self.record_error(TypeError::IndexNotInteger {
                found: idx_ty,
                span: index.span(),
            });
        }

        if matches!(obj_ty, Type::Unknown) {
            return Some(Type::Unknown);
        }

        if let Some(element) = self.collection_element(&obj_ty) {
            self.slot_reads.insert(*span, (element.clone(), false));
            return Some(element);
        }
        match obj_ty.referent() {
            // A slice indexes exactly like the array or `Vec` it borrows; the only
            // difference is that its bound is a runtime length, not a constant.
            Type::Slice(element) => {
                self.slot_reads.insert(*span, ((**element).clone(), true));
                Some((**element).clone())
            }
            Type::Array { element, .. } => {
                self.note_temporary_borrow_part(object, &obj_ty, element, *span);
                Some((**element).clone())
            }
            other => {
                self.record_error(TypeError::NotIndexable {
                    found: other.clone(),
                    span: *span,
                });
                Some(Type::Unknown)
            }
        }
    }
}
