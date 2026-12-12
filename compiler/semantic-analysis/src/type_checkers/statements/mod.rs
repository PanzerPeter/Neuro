use ast_types::{Expr, Stmt};

use crate::errors::TypeError;
use crate::symbol_table::pending_key;
use crate::types::Type;

use super::backward::gradient_view_root;
use super::resolution::NameSlot;
use super::val_else::{expr_diverges, stmts_diverge};
use super::{LoopContext, TypeChecker};

mod borrow_targets;
mod loops;
mod places;
mod returns;
mod scope_borrows;
pub(crate) use borrow_targets::{
    borrow_target_of, borrow_target_path, function_value_position, peel_parens,
    temporary_borrow_position,
};
pub(crate) use returns::tail_expr;

impl TypeChecker {
    /// Check a statement, then drop any transient borrows it took.
    ///
    /// A borrow passed to a call, used in a condition, or returned lives only for
    /// the statement that created it. Clearing transient borrows here (after the
    /// statement and its nested sub-statements are fully checked)
    /// frees the place for a later borrow without leaking the borrow forward.
    /// Persistent borrows held by reference bindings are untouched; they are
    /// released when their binding leaves scope.
    pub(crate) fn check_stmt(&mut self, stmt: &Stmt) -> Option<()> {
        let result = self.check_stmt_inner(stmt);
        self.symbols.clear_transient_borrows();
        result
    }

    /// Check a statement.
    /// Returns None if there was a fatal error, Some(()) otherwise.
    /// Non-fatal errors are recorded and checking continues.
    fn check_stmt_inner(&mut self, stmt: &Stmt) -> Option<()> {
        match stmt {
            Stmt::VarDecl {
                name,
                ty,
                init,
                mutable,
                span,
            } => {
                if self.in_kernel
                    && self.check_grid_binding(name, init.as_ref(), (*mutable, ty.is_some()))
                {
                    return Some(());
                }
                self.refuse_reserved_binding_name(&name.name, name.span);
                let declared_ty = if let Some(ty) = ty {
                    self.resolve_type_naming(ty, NameSlot::Top)
                } else {
                    None
                };

                // Pass any declared type as the expected hint for inference.
                // `Type::Unknown` comes back for two unrelated reasons: an error was
                // reported here, or the initializer diverges (`panic`, `unreachable`),
                // and the two want opposite treatment below, so record which one it was.
                let errors_before = self.errors.len();
                let init_ty = if let Some(init_expr) = init {
                    if ty.is_some() {
                        self.written_type_sites.insert(init_expr.span());
                    }
                    self.function_value_slot = function_value_position(init_expr);
                    let init_ty = self.check_expr(init_expr, declared_ty.as_ref());
                    self.function_value_slot = None;
                    init_ty
                } else {
                    None
                };
                if let (Some(init_expr), Some(init_ty)) = (init, &init_ty)
                    && self.temporary_views.contains(&init_expr.span())
                    && self.type_holds_reference(init_ty)
                {
                    self.record_error(TypeError::TemporaryBorrowEscapes {
                        span: init_expr.span(),
                    });
                }
                let init_errored = self.errors.len() > errors_before;
                // Read before the binding exists, while the initializer's names mean what
                // it reads.
                let init_routable = init
                    .as_ref()
                    .is_some_and(|init| self.routable_initializer(init));
                // The annotation is the binding site of the dynamic names it writes that
                // are not in scope yet: each takes the extent the initializer has there.
                let declared_ty = declared_ty
                    .map(|decl| self.bind_annotation_names(&decl, init_ty.as_ref(), *span));
                // An annotation that failed to resolve was reported already. The
                // `::new()` it was written to type then has nothing to infer from and
                // would ask for an annotation the binding visibly has.
                if ty.is_some() && declared_ty.is_none() {
                    let reported = self.errors.split_off(errors_before);
                    self.errors.extend(reported.into_iter().filter(|error| {
                        !matches!(error, TypeError::CollectionTypeNotInferable { .. })
                    }));
                }

                let final_ty = match (declared_ty, init_ty) {
                    (Some(decl), Some(init)) => {
                        // A dynamic axis of the annotation takes any extent here: the
                        // name it binds, or checks at run time, is the value's.
                        let anonymous = self.anonymize_dynamic(&decl, *span);
                        if !self.assignable(&init, &anonymous) {
                            self.record_type_mismatch(&decl, init, *span);
                            // Use declared type to avoid cascading errors
                        }
                        decl
                    }
                    (Some(decl), None) => decl,
                    (None, Some(init)) => init,
                    // An initializer whose error was already reported binds at `Unknown`
                    // below, the same as one that came back `Unknown`.
                    (None, None) if init_errored => Type::Unknown,
                    (None, None) => {
                        self.record_error(TypeError::UninitializedVariable {
                            name: name.name.clone(),
                            span: *span,
                        });
                        return None;
                    }
                };

                // A binding whose initializer was already reported is still bound, at
                // `Unknown`, exactly as a parameter whose type failed to resolve is
                // (`declarations/functions.rs`). `Unknown` is compatible with
                // everything, so binding it is what actually stops the cascade;
                // leaving the name undefined turned every later use of it into a
                // second, misleading "undefined variable" report chasing an error
                // already given.
                //
                // In a program already refused, an `Unknown` that no divergence explains
                // came from a value an earlier error left at `Unknown` (`val c = b.sum()`
                // after `b`'s initializer failed), so it is bound the same way.
                let poisoned = !self.errors.is_empty()
                    && init
                        .as_ref()
                        .is_some_and(|init_expr| !expr_diverges(init_expr));
                if (init_errored || poisoned) && matches!(final_ty, Type::Unknown) {
                    self.symbols.define_pending(&name.name, final_ty, *mutable);
                    self.symbols.commit_pending(&name.name);
                    return Some(());
                }

                // A binding needs a value, and `void` is not one. Reaching codegen
                // with it is only answerable there as an internal error, because the
                // value path has no representation for the absence of a value. A
                // diverging initializer (`panic`, `unreachable`) is the same case
                // wearing `Unknown`: it never produces a value to bind either.
                if matches!(final_ty, Type::Void | Type::Unknown) {
                    self.record_error(TypeError::VoidBinding {
                        name: name.name.clone(),
                        span: *span,
                    });
                    return Some(());
                }

                let view_root = init
                    .as_ref()
                    .and_then(|init_expr| gradient_view_root(init_expr, &final_ty));
                let holder = pending_key(&name.name);
                self.symbols.define_pending(&name.name, final_ty, *mutable);

                // Binding the initializer moves it out of its source.
                if let Some(init_expr) = init {
                    self.record_move(init_expr);

                    // A direct `&place` / `&mut place` initializer makes this
                    // binding hold a persistent borrow of that place, live until
                    // the binding leaves scope.
                    if let Some((place, exclusive)) = borrow_target_of(init_expr) {
                        let path = borrow_target_path(init_expr);
                        self.symbols
                            .attach_borrow_at(&holder, &place, &path, exclusive);
                        // A `mut` reference may be pointed elsewhere later.
                        if exclusive && !*mutable {
                            self.note_block_referent(&holder, &place);
                        }
                    } else if let Some(ty) = self.symbols.lookup(&holder).map(|s| s.ty.clone()) {
                        self.hold_carried_borrows(&holder, init_expr, &ty);
                    }
                    if let Some(place) = view_root {
                        self.symbols.attach_borrow(&holder, &place, false);
                    }
                    if let Some(ty) = self.symbols.lookup(&holder).map(|s| s.ty.clone()) {
                        self.hold_returned_borrows(&holder, init_expr, &ty);
                    }
                    if self.yields_scope_bound_closure(init_expr) {
                        self.symbols.mark_scope_bound(&holder);
                    }
                    // Only an immutable binding holds the call's borrows: a `mut` loss may be
                    // reassigned, and `.backward()` would then differentiate a call its value
                    // no longer came from.
                    if !*mutable {
                        self.hold_grad_call_borrows(&holder, &name.name, init_expr);
                    }
                }
                if ty.is_some() {
                    self.symbols.mark_annotated(&holder);
                }
                self.symbols.commit_pending(&name.name);
                if !self.pool_stack.is_empty() {
                    self.note_routable_local(&name.name, *mutable, init_routable);
                }

                Some(())
            }

            Stmt::Assign {
                place,
                op,
                value,
                span,
            } => self.check_assign(place, *op, value, *span),

            Stmt::Return { value, span } => {
                if self.inferring_closure_return && self.current_function_return_type.is_none() {
                    self.record_error(TypeError::ClosureBlockNeedsReturnType { span: *span });
                }
                // Cloned to release the borrow on `self` before `check_expr`.
                let expected_return = self.current_function_return_type.clone();
                if let Some(expr) = value
                    && self.return_type_written
                {
                    self.written_type_sites.insert(expr.span());
                }
                let return_ty = if let Some(expr) = value {
                    self.check_expr(expr, expected_return.as_ref())
                        .unwrap_or(Type::Unknown)
                } else {
                    Type::Void
                };
                self.check_pool_return("return", &return_ty, *span);

                // Check against expected return type (skip if return type is unknown)
                if let Some(expected) = self.current_function_return_type.clone()
                    && !matches!(return_ty, Type::Unknown)
                    && !self.assignable(&return_ty, &expected)
                {
                    self.record_error(TypeError::ReturnTypeMismatch {
                        expected,
                        found: return_ty,
                        span: *span,
                    });
                }

                // Returning a value moves it out of the function.
                if let Some(expr) = value {
                    self.record_move(expr);

                    // A returned reference must outlive the call: reject a borrow of
                    // a function-local place.
                    if expected_return
                        .as_ref()
                        .is_some_and(|ty| self.may_hold_borrow(ty))
                    {
                        self.check_returned_reference(expr);
                    }
                }

                Some(())
            }

            Stmt::If {
                condition,
                then_block,
                else_if_blocks,
                else_block,
                span: _,
            } => {
                if let Some(cond_ty) = self.check_expr(condition, Some(&Type::Bool))
                    && !matches!(cond_ty, Type::Unknown)
                    && !cond_ty.is_bool()
                {
                    self.report_condition_type(cond_ty, condition.span());
                }

                // A move inside one arm must not invalidate the binding in a sibling
                // arm that never ran it, so the state is restored between arms. Past
                // the `if`, a move any arm that falls through made may have happened,
                // so those arms' moves are joined back in at the end.
                let move_snapshot = self.symbols.snapshot_moves();
                let mut fell_through = Vec::new();

                self.symbols.push_scope();
                for stmt in then_block {
                    let _ = self.check_stmt(stmt);
                }
                self.pop_scope();
                if !stmts_diverge(then_block) {
                    fell_through.push(self.symbols.snapshot_moves());
                }
                self.symbols.restore_moves(&move_snapshot);

                for (else_if_cond, else_if_stmts) in else_if_blocks {
                    if let Some(cond_ty) = self.check_expr(else_if_cond, Some(&Type::Bool))
                        && !matches!(cond_ty, Type::Unknown)
                        && !cond_ty.is_bool()
                    {
                        self.report_condition_type(cond_ty, else_if_cond.span());
                    }

                    self.symbols.push_scope();
                    for stmt in else_if_stmts {
                        let _ = self.check_stmt(stmt);
                    }
                    self.pop_scope();
                    if !stmts_diverge(else_if_stmts) {
                        fell_through.push(self.symbols.snapshot_moves());
                    }
                    self.symbols.restore_moves(&move_snapshot);
                }

                if let Some(else_stmts) = else_block {
                    self.symbols.push_scope();
                    for stmt in else_stmts {
                        let _ = self.check_stmt(stmt);
                    }
                    self.pop_scope();
                    if !stmts_diverge(else_stmts) {
                        fell_through.push(self.symbols.snapshot_moves());
                    }
                    self.symbols.restore_moves(&move_snapshot);
                    // Every path ran one arm, so the arms alone say what is moved.
                    self.symbols.settle_moves(&fell_through);
                } else {
                    self.symbols.join_moves(&fell_through);
                }

                Some(())
            }

            Stmt::While {
                label,
                condition,
                body,
                span: _,
            } => {
                if let Some(cond_ty) = self.check_expr(condition, Some(&Type::Bool))
                    && !matches!(cond_ty, Type::Unknown)
                    && !cond_ty.is_bool()
                {
                    self.report_condition_type(cond_ty, condition.span());
                }

                // A `while` always yields unit, so it is not a value loop.
                let _ = self.check_loop_body(label.as_ref(), false, None, body);

                Some(())
            }

            Stmt::ForRange {
                label,
                index,
                iterator,
                start,
                end,
                inclusive: _,
                reversed: _,
                step,
                adapters,
                body,
                span: _,
            } => {
                let start_ty = self.check_range_bounds(start, end, None);
                if let Some(step) = step {
                    self.check_range_step(step, &start_ty);
                }

                // The adapter chain is checked in the enclosing scope: its functions are
                // evaluated once, before the loop, and cannot see the loop binding.
                let element_ty = match start_ty {
                    Type::Unknown => None,
                    ref known => Some(known.clone()),
                };
                let walked: Vec<&Expr> = [start, end].into_iter().chain(step.as_deref()).collect();
                let element_ty = self.check_loop_adapters(element_ty, adapters, &walked);

                // As with `while`, body moves are not guaranteed straight-line;
                // restore the move state after the loop. A `for` yields unit,
                // so it is not a value loop.
                let move_snapshot = self.symbols.snapshot_moves();
                self.loop_stack.push(LoopContext {
                    label: label.as_ref().map(|l| l.name.clone()),
                    is_value_loop: false,
                    break_value_ty: None,
                    expected_ty: None,
                    has_break: false,
                    break_moves: Vec::new(),
                    continue_moves: Vec::new(),
                    scope_floor: self.symbols.depth(),
                    break_borrows: Vec::new(),
                });
                self.symbols.push_scope();
                self.hold_adapter_borrows(adapters);

                self.define_loop_index(index);
                self.refuse_reserved_binding_name(&iterator.name, iterator.span);
                if let Some(element_ty) = element_ty
                    && let Err(duplicate_name) =
                        self.symbols
                            .define(iterator.name.clone(), element_ty, false)
                {
                    self.record_error(TypeError::VariableAlreadyDefined {
                        name: duplicate_name,
                        span: iterator.span,
                    });
                }

                for stmt in body {
                    let _ = self.check_stmt(stmt);
                }

                self.pop_scope();
                let ctx = self.loop_stack.pop();
                self.close_loop_moves(&move_snapshot, body, ctx.as_ref());

                Some(())
            }

            // `for x in arr` over an array, `Vec`, or borrowed slice. `x` binds each
            // element by value. Lowered as a counted loop.
            Stmt::ForEach {
                label,
                index,
                iterator,
                iterable,
                adapters,
                pair,
                body,
                span: _,
            } => {
                let mut reversed = false;
                // `m.keys()` / `m.values()` over a map place is a head form: it borrows the
                // map for the loop and binds a shared borrow of each key or value.
                let view = super::iteration::map_view_receiver(iterable).filter(|(receiver, _)| {
                    self.projection_type(receiver)
                        .is_some_and(|ty| super::iteration::map_entry_types(&ty).is_some())
                });
                // `text.char_indices()` is a head form rather than a method: it types as
                // the `Chars` iterator it drives, and its position binding is the byte
                // offset the lowering reads off that iterator between steps.
                let iterable_ty = match (view, super::iteration::char_indices_receiver(iterable)) {
                    (Some((receiver, _)), _) => {
                        self.check_expr(receiver, None).unwrap_or(Type::Unknown)
                    }
                    (None, Some(receiver)) => {
                        self.check_char_indices_head(receiver, iterable.span())
                    }
                    (None, None) => {
                        let rev = super::iteration::rev_head_receiver(iterable);
                        self.rev_head = rev.map(|_| iterable.span());
                        let ty = self.check_expr(iterable, None).unwrap_or(Type::Unknown);
                        reversed = rev.is_some() && self.rev_head.take().is_none();
                        ty
                    }
                };
                // A reversed head is its receiver, walked from the end: the receiver is
                // what the loop consumes or copies.
                let iterable = match super::iteration::rev_head_receiver(iterable) {
                    Some(receiver) if reversed => receiver,
                    _ => iterable,
                };
                let entry = super::iteration::map_entry_types(&iterable_ty);
                // A borrowed tensor head lends a row (or element) that lives for one step.
                let lends_per_step = matches!(
                    (&iterable_ty, iterable_ty.referent()),
                    (Type::Reference { .. }, Type::Tensor { .. })
                );
                let element_ty = match (view, entry) {
                    (Some((_, half)), Some((key, value))) => Some(Type::Reference {
                        inner: Box::new(if half == 0 { key } else { value }),
                        mutable: false,
                    }),
                    (_, Some(entry)) => Some(self.map_loop_item(iterable, &iterable_ty, entry)),
                    (_, None) => match self.collection_element(&iterable_ty) {
                        Some(element) => {
                            Some(self.counted_loop_item(iterable, &iterable_ty, element))
                        }
                        None => match iterable_ty.referent() {
                            Type::Array { element, .. } | Type::Slice(element) => Some(
                                self.counted_loop_item(iterable, &iterable_ty, (**element).clone()),
                            ),
                            Type::Unknown => None,
                            Type::Tensor { element, shape } => {
                                let (element, shape) = ((**element).clone(), shape.clone());
                                self.tensor_loop_item(iterable, &iterable_ty, element, &shape)
                            }
                            other => {
                                let other = other.clone();
                                self.protocol_loop_item(iterable, &iterable_ty, &other)
                            }
                        },
                    },
                };

                let element_ty = self.check_loop_adapters(element_ty, adapters, &[iterable]);
                // The item is bound even when the head failed to type, which has reported
                // its own error: an unbound name would turn every use in the body into a
                // second, misleading `UndefinedVariable`. A wrong shape is reported once, here.
                let element_ty = match element_ty {
                    Some(ty) if *pair && !matches!(&ty, Type::Unknown) && !is_pair(&ty) => {
                        self.record_error(TypeError::PairHeadOverNonPair {
                            found: ty,
                            span: iterator.span,
                        });
                        Type::Unknown
                    }
                    Some(ty) => ty,
                    None => Type::Unknown,
                };

                // Body moves are not guaranteed straight-line; restore move state after
                // the loop. A `for` yields unit, so it is not a value loop.
                let move_snapshot = self.symbols.snapshot_moves();
                self.loop_stack.push(LoopContext {
                    label: label.as_ref().map(|l| l.name.clone()),
                    is_value_loop: false,
                    break_value_ty: None,
                    expected_ty: None,
                    has_break: false,
                    break_moves: Vec::new(),
                    continue_moves: Vec::new(),
                    scope_floor: self.symbols.depth(),
                    break_borrows: Vec::new(),
                });
                self.symbols.push_scope();
                self.hold_adapter_borrows(adapters);

                self.define_loop_index(index);
                self.refuse_reserved_binding_name(&iterator.name, iterator.span);
                match self
                    .symbols
                    .define(iterator.name.clone(), element_ty.clone(), false)
                {
                    // Each element is a part of the iterable, so it holds what the
                    // iterable borrows: `&v` itself, or what a `[&T; N]` was built from.
                    // A borrowed head is held for the whole loop even when what a step
                    // yields holds nothing (`&mut it` over an iterator of `i32`): the
                    // loop goes on reading the head between steps.
                    Ok(()) => match view {
                        // A view lends from the map it walks, as `&m` would.
                        Some((receiver, _)) => {
                            let lent = Expr::Reference {
                                operand: Box::new(receiver.clone()),
                                mutable: false,
                                span: receiver.span(),
                            };
                            let (head, held) = match iterable_ty {
                                Type::Reference { .. } => (receiver, iterable_ty.clone()),
                                _ => (
                                    &lent,
                                    Type::Reference {
                                        inner: Box::new(iterable_ty.clone()),
                                        mutable: false,
                                    },
                                ),
                            };
                            self.hold_carried_borrows(&iterator.name, head, &held);
                            self.hold_head_reborrow(&iterator.name, receiver, &iterable_ty, false);
                        }
                        None => {
                            let held = match iterable_ty {
                                Type::Reference { .. } => &iterable_ty,
                                _ => &element_ty,
                            };
                            self.hold_carried_borrows(&iterator.name, iterable, held);
                            self.hold_head_reborrow(&iterator.name, iterable, &iterable_ty, true);
                            if lends_per_step {
                                self.hold_step_borrow(&iterator.name, &element_ty);
                            }
                        }
                    },
                    Err(duplicate_name) => self.record_error(TypeError::VariableAlreadyDefined {
                        name: duplicate_name,
                        span: iterator.span,
                    }),
                }

                for stmt in body {
                    let _ = self.check_stmt(stmt);
                }

                self.pop_scope();
                let ctx = self.loop_stack.pop();
                self.close_loop_moves(&move_snapshot, body, ctx.as_ref());

                Some(())
            }

            Stmt::Break { label, value, span } => {
                self.check_loop_control_label(label.as_ref(), *span, true);
                self.record_break_target(label.as_ref());
                if let Some(value_expr) = value {
                    let expected = self.break_target_expected(label.as_ref());
                    let value_ty = self
                        .check_expr(value_expr, expected.as_ref())
                        .unwrap_or(Type::Unknown);
                    self.check_pool_loop_jump(
                        "break",
                        label.as_ref().map(|l| l.name.as_str()),
                        &value_ty,
                        *span,
                    );
                    self.carry_break_borrows(label.as_ref(), value_expr, &value_ty);
                    if !matches!(value_ty, Type::Unknown) {
                        self.record_break_value(label.as_ref(), value_ty, *span);
                    }
                    self.record_move(value_expr);
                }
                self.record_jump_moves(label.as_ref(), true);
                Some(())
            }

            Stmt::Continue { label, span } => {
                self.check_loop_control_label(label.as_ref(), *span, false);
                self.record_jump_moves(label.as_ref(), false);
                Some(())
            }

            Stmt::ValElse {
                pattern,
                ty,
                value,
                else_binding,
                else_block,
                span,
            } => self.check_val_else(
                pattern,
                ty.as_ref(),
                value,
                else_binding.as_ref(),
                else_block,
                *span,
            ),

            Stmt::Const {
                name,
                ty,
                value,
                span,
            } => {
                if self.constants.contains_key(&name.name) {
                    self.record_error(TypeError::ConstAlreadyDefined {
                        name: name.name.clone(),
                        span: name.span,
                    });
                    return None;
                }

                let declared_ty = self.resolve_type(ty)?;

                if !self.is_const_expr(value) {
                    self.record_error(TypeError::InvalidConstExpr { span: value.span() });
                    return None;
                }

                if let Some(expr_ty) = self.check_expr(value, Some(&declared_ty))
                    && !expr_ty.is_compatible_with(&declared_ty)
                {
                    self.record_error(TypeError::Mismatch {
                        expected: declared_ty.clone(),
                        found: expr_ty,
                        span: *span,
                    });
                    return None;
                }
                self.check_const_value(value, &declared_ty);

                self.constants.insert(name.name.clone(), declared_ty);
                self.constant_values
                    .insert(name.name.clone(), value.clone());
                self.local_constants
                    .push((name.name.clone(), self.symbols.depth()));
                Some(())
            }

            Stmt::Expr(expr) => {
                // Expression statements have no expected type context
                let _ = self.check_expr(expr, None);
                Some(())
            }
        }
    }
}

/// Whether `ty` is a two-element tuple, the item a pair head destructures.
fn is_pair(ty: &Type) -> bool {
    matches!(ty, Type::Tuple(elements) if elements.len() == 2)
}
