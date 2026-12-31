//! Statement lowering.

use ast_types::{Expr, Place, Stmt};
use neuro_hir::{AxisNames, HirExpr, HirExprKind, HirPlace, HirStmt, HirTensorAxis, HirType};
use shared_types::Span;

use crate::extents::variable;
use crate::iteration::{
    LoopPosition, char_indices_receiver, map_entry_types, map_loop_item, map_view_receiver,
    rev_head_receiver,
};
use crate::{LoopCtx, Lowerer, LoweringError};

/// The type of an enumerated loop's position binding. `u64` matches `.len()` and
/// the index expression, so the binding indexes the sequence it walks.
const LOOP_INDEX_TYPE: HirType = HirType::U64;

impl Lowerer {
    /// Lower a single statement, threading scope and loop-stack side effects.
    pub(crate) fn lower_stmt(&mut self, stmt: &Stmt) -> Result<HirStmt, LoweringError> {
        match stmt {
            Stmt::VarDecl {
                name,
                ty,
                init,
                mutable,
                span,
            } => {
                let shape = (*mutable, ty.is_some());
                if let Some(alias) = self.grid_binding(&name.name, init.as_ref(), shape, *span) {
                    return Ok(alias);
                }
                let declared = match ty {
                    Some(t) => Some(self.resolve_type(t)?),
                    None => None,
                };
                if let (Some(written), Some(expr)) = (ty, init) {
                    self.written_types.insert(expr.span(), written.clone());
                }
                let init = match init {
                    Some(expr) => Some(self.lower_expr(expr, declared.as_ref())?),
                    None => None,
                };
                // Final type: the declared annotation when present, otherwise the
                // initializer's type (inferred). The checker guarantees one
                // of the two exists for a well-typed binding.
                let final_ty = match (&declared, &init) {
                    (Some(d), _) => d.clone(),
                    (None, Some(e)) => e.ty.clone(),
                    (None, None) => {
                        return Err(LoweringError::Malformed {
                            detail: format!(
                                "binding '{}' has neither type nor initializer",
                                name.name
                            ),
                        });
                    }
                };
                if let Some(annotation) = ty {
                    self.bind_annotation_extents(&name.name, annotation, &final_ty, *span);
                }
                self.define(name.name.clone(), final_ty.clone());
                if let (Some(value), false) = (&init, *mutable) {
                    self.note_closure_binding(&name.name, value);
                }
                if let Some(annotation) = ty {
                    let depth = self.scopes.len();
                    self.written_bindings
                        .push((depth, name.name.clone(), annotation.clone()));
                }
                Ok(HirStmt::VarDecl {
                    name: name.name.clone(),
                    ty: final_ty,
                    init,
                    mutable: *mutable,
                    span: *span,
                })
            }

            Stmt::Assign {
                place,
                op,
                value,
                span,
            } => {
                let lowered = self.lower_place(place)?;
                let place_ty = lowered.ty().clone();
                if let (
                    Some(op),
                    HirType::Struct(name) | HirType::Enum(name) | HirType::Newtype { name, .. },
                ) = (op, &place_ty)
                    && let Some(dispatches) = self.operator_assign_impls.get(&(name.clone(), *op))
                {
                    let dispatches = dispatches.clone();
                    let (dispatch, typed) =
                        self.select_operator_dispatch(dispatches, value, false)?;
                    let (method, rhs_param) = (dispatch.method, dispatch.rhs_param);
                    let value = match typed {
                        Some(v) if v.ty == rhs_param => v,
                        _ => self.lower_expr(value, Some(&rhs_param))?,
                    };
                    let target = self.lower_expr(&place.to_expr(), None)?;
                    return Ok(self.build_operator_assign(target, value, method, *span));
                }
                match op {
                    // The type-directed half of the operator-trait dispatch rule. A type
                    // with a `*Assign` impl was taken above and a tensor updates the buffer
                    // it already owns; every other place takes the desugaring, which is
                    // re-formed as an AST node here rather than as HIR so that a user type's
                    // operator-trait impl is still found by the ordinary binary-expression
                    // lowering.
                    Some(op) if matches!(place_ty, HirType::Tensor { .. }) => {
                        // The right-hand side is typed by the ELEMENT, not by the target:
                        // `w *= 2.0` is the scalar broadcast, and a tensor operand ignores
                        // the expectation anyway.
                        let element =
                            crate::expressions::coercion::tensor_element(&place_ty).cloned();
                        let value = self.lower_expr(value, element.as_ref())?;
                        Ok(HirStmt::TensorCompoundAssign {
                            place: lowered,
                            op: *op,
                            value,
                            ty: place_ty,
                            span: *span,
                        })
                    }
                    Some(op) => {
                        let desugared = Expr::Binary {
                            left: Box::new(place.to_expr()),
                            op: *op,
                            right: Box::new(value.clone()),
                            span: *span,
                        };
                        let value = self.lower_expr(&desugared, Some(&place_ty))?;
                        Ok(HirStmt::Assign {
                            place: lowered,
                            value,
                            span: *span,
                        })
                    }
                    None => {
                        if let Place::Var(name) = place
                            && let Some(written) = self.binding_annotation(&name.name).cloned()
                        {
                            self.written_types.insert(value.span(), written);
                        }
                        // A binding moved whole into a place: every open `pool` builds a
                        // `val` of that name off the arena (`HirExprKind::Pool::routed`).
                        if let Some(moved) = moved_binding(value) {
                            for moves in &mut self.pool_moves {
                                moves.push(moved.to_string());
                            }
                        }
                        let value = self.lower_expr(value, Some(&place_ty))?;
                        Ok(HirStmt::Assign {
                            place: lowered,
                            value,
                            span: *span,
                        })
                    }
                }
            }

            Stmt::Return { value, span } => {
                let value = match value {
                    Some(expr) => {
                        if let Some(written) = self.written_return.clone() {
                            self.written_types.insert(expr.span(), written);
                        }
                        let expected = self.current_return.clone();
                        Some(self.lower_expr(expr, Some(&expected))?)
                    }
                    None => None,
                };
                Ok(HirStmt::Return { value, span: *span })
            }

            Stmt::If {
                condition,
                then_block,
                else_if_blocks,
                else_block,
                span,
            } => {
                let condition = self.lower_expr(condition, Some(&HirType::Bool))?;
                let then_block = self.lower_stmt_block(then_block)?;
                let mut elifs = Vec::with_capacity(else_if_blocks.len());
                for (cond, block) in else_if_blocks {
                    let cond = self.lower_expr(cond, Some(&HirType::Bool))?;
                    elifs.push((cond, self.lower_stmt_block(block)?));
                }
                let else_block = match else_block {
                    Some(block) => Some(self.lower_stmt_block(block)?),
                    None => None,
                };
                Ok(HirStmt::If {
                    condition,
                    then_block,
                    else_if_blocks: elifs,
                    else_block,
                    span: *span,
                })
            }

            Stmt::While {
                label,
                condition,
                body,
                span,
            } => {
                let condition = self.lower_expr(condition, Some(&HirType::Bool))?;
                let body = self.lower_loop_body(label, false, body)?;
                Ok(HirStmt::While {
                    label: label.as_ref().map(|l| l.name.clone()),
                    condition,
                    body,
                    span: *span,
                })
            }

            Stmt::ForRange {
                label,
                index,
                iterator,
                start,
                end,
                inclusive,
                reversed,
                step,
                adapters,
                body,
                span,
            } => {
                let (start, end) = self.lower_range_bounds(start, end, None)?;
                let step = step
                    .as_ref()
                    .map(|step| self.lower_expr(step, Some(&start.ty)).map(Box::new))
                    .transpose()?;
                let iter_ty = start.ty.clone();
                if !adapters.is_empty() {
                    return self.lower_adapted_for_range(
                        label, index, iterator, start, end, *inclusive, *reversed, step, adapters,
                        body, *span,
                    );
                }
                let index_name = index.as_ref().map(|i| i.name.clone());
                let body = self.lower_loop_body_with(label, false, |lo| {
                    if let Some(index) = &index_name {
                        lo.define(index.clone(), LOOP_INDEX_TYPE);
                    }
                    lo.define(iterator.name.clone(), iter_ty.clone());
                    lo.lower_stmt_list(body)
                })?;
                Ok(HirStmt::ForRange {
                    label: label.as_ref().map(|l| l.name.clone()),
                    index: index_name,
                    iterator: iterator.name.clone(),
                    start,
                    end,
                    inclusive: *inclusive,
                    reversed: *reversed,
                    step,
                    body,
                    span: *span,
                })
            }

            Stmt::ForEach {
                label,
                index,
                iterator,
                iterable,
                adapters,
                pair: _,
                body,
                span,
            } => {
                // `text.char_indices()` names no method: it is a head form that drives
                // the same `Chars` iterator `.chars()` yields, with the position taken
                // from that iterator's byte cursor rather than from a step counter.
                if let Some(receiver) = char_indices_receiver(iterable) {
                    let receiver = self.lower_expr(receiver, None)?;
                    let head = self.lower_chars_iterator(receiver, *span)?;
                    return self.lower_protocol_for(
                        label,
                        index,
                        iterator,
                        head,
                        adapters,
                        body,
                        *span,
                        LoopPosition::ByteOffset,
                    );
                }
                // `m.keys()` / `m.values()` over a map walks the map itself; the checker
                // refused the call anywhere else, so a map receiver here is that head.
                let viewed = match map_view_receiver(iterable) {
                    Some((receiver, view)) => {
                        let receiver = self.lower_expr(receiver, None)?;
                        map_entry_types(&receiver.ty).map(|_| (receiver, view))
                    }
                    None => None,
                };
                let mut reversed = false;
                let (iterable, view) = match viewed {
                    Some((receiver, view)) => (receiver, Some(view)),
                    None => {
                        let rev = rev_head_receiver(iterable).is_some();
                        self.rev_head = rev.then(|| iterable.span());
                        let lowered = self.lower_expr(iterable, None)?;
                        reversed = rev && self.rev_head.take().is_none();
                        (lowered, None)
                    }
                };
                let entry = map_entry_types(&iterable.ty);
                let element_ty = match (entry, Self::collection_element(&iterable.ty)) {
                    (Some(entry), _) => map_loop_item(&iterable.ty, entry, view),
                    (None, Some(element)) => borrowed_element(&iterable.ty, element),
                    (None, None) => match iterable.ty.referent() {
                        HirType::Array { element, .. } | HirType::Slice(element) => {
                            borrowed_element(&iterable.ty, (**element).clone())
                        }
                        HirType::Tensor {
                            element,
                            shape,
                            names,
                        } => borrowed_element(&iterable.ty, tensor_row(element, shape, names)),
                        // A nominal head has no counted-loop form; it iterates through
                        // the protocol, which desugars to nodes already in the HIR.
                        other if self.iterates_by_protocol(other) => {
                            return self.lower_protocol_for(
                                label,
                                index,
                                iterator,
                                iterable,
                                adapters,
                                body,
                                *span,
                                LoopPosition::Step,
                            );
                        }
                        other => {
                            return Err(LoweringError::Malformed {
                                detail: format!("for-each over non-iterable type '{}'", other),
                            });
                        }
                    },
                };
                // A by-value tensor head moves into a binding the loop's block owns, so
                // the ordinary drop rules release it on every way out.
                let (source, iterable) = match iterable.ty {
                    HirType::Tensor { .. } => {
                        let (source, read) = self.hold_loop_source(iterable);
                        (Some(source), read)
                    }
                    _ => (None, iterable),
                };
                if !adapters.is_empty() {
                    let adapted = self.lower_adapted_for_each(
                        label, index, iterator, iterable, view, reversed, element_ty, adapters,
                        body, *span,
                    )?;
                    return Ok(with_loop_source(source, adapted, *span));
                }
                let index_name = index.as_ref().map(|i| i.name.clone());
                let body = self.lower_loop_body_with(label, false, |lo| {
                    if let Some(index) = &index_name {
                        lo.define(index.clone(), LOOP_INDEX_TYPE);
                    }
                    lo.define(iterator.name.clone(), element_ty.clone());
                    lo.lower_stmt_list(body)
                })?;
                let counted = HirStmt::ForEach {
                    label: label.as_ref().map(|l| l.name.clone()),
                    index: index_name,
                    iterator: iterator.name.clone(),
                    iterable,
                    view,
                    reversed,
                    body,
                    span: *span,
                };
                Ok(with_loop_source(source, counted, *span))
            }

            Stmt::Break { label, value, span } => {
                let expected = self.break_target_expected(label.as_ref().map(|l| l.name.as_str()));
                let value = match value {
                    Some(expr) => Some(self.lower_expr(expr, expected.as_ref())?),
                    None => None,
                };
                self.record_break_target(label.as_ref().map(|l| l.name.as_str()));
                if let Some(v) = &value {
                    self.record_break_value(label.as_ref().map(|l| l.name.as_str()), v.ty.clone());
                }
                Ok(HirStmt::Break {
                    label: label.as_ref().map(|l| l.name.clone()),
                    value,
                    span: *span,
                })
            }

            Stmt::Continue { label, span } => Ok(HirStmt::Continue {
                label: label.as_ref().map(|l| l.name.clone()),
                span: *span,
            }),

            Stmt::ValElse {
                pattern,
                ty,
                value,
                else_binding,
                else_block,
                span,
            } => self.lower_val_else(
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
                let ty = self.resolve_type(ty)?;
                let value_expr = value;
                let value = self.lower_expr(value, Some(&ty))?;
                // A function-scope const is visible to later statements.
                self.constants.insert(name.name.clone(), ty.clone());
                self.constant_values
                    .insert(name.name.clone(), value_expr.clone());
                Ok(HirStmt::Const {
                    name: name.name.clone(),
                    ty,
                    value,
                    span: *span,
                })
            }

            Stmt::Expr(expr) => Ok(HirStmt::Expr(self.lower_expr(expr, None)?)),
        }
    }

    /// Lower a statement block in a fresh lexical scope (an `if`/`while`/`for` arm).
    pub(crate) fn lower_stmt_block(
        &mut self,
        stmts: &[Stmt],
    ) -> Result<Vec<HirStmt>, LoweringError> {
        self.push_scope();
        let lowered = self.lower_stmt_list(stmts);
        self.pop_scope();
        lowered
    }

    /// Lower `stmt` onto the end of its block, `out`, with what its expressions declare
    /// ahead of it.
    pub(crate) fn lower_stmt_into(
        &mut self,
        stmt: &Stmt,
        out: &mut Vec<HirStmt>,
    ) -> Result<(), LoweringError> {
        self.in_extent_statement(out, |lo, out| {
            out.push(lo.lower_stmt(stmt)?);
            Ok(())
        })
    }

    /// Lower a flat statement list with no scope management of its own.
    pub(crate) fn lower_stmt_list(
        &mut self,
        stmts: &[Stmt],
    ) -> Result<Vec<HirStmt>, LoweringError> {
        let mut out = Vec::with_capacity(stmts.len());
        for stmt in stmts {
            self.lower_stmt_into(stmt, &mut out)?;
        }
        Ok(out)
    }

    /// Lower a loop body under a fresh loop context and scope.
    fn lower_loop_body(
        &mut self,
        label: &Option<shared_types::Identifier>,
        is_value: bool,
        body: &[Stmt],
    ) -> Result<Vec<HirStmt>, LoweringError> {
        self.lower_loop_body_with(label, is_value, |lo| lo.lower_stmt_list(body))
    }

    /// Lower a loop body, running `inner` (which binds any loop variable and lowers
    /// the statements) inside the loop's context and scope. The loop context lets a
    /// `break v` resolve to this loop and accumulate its value type.
    pub(crate) fn lower_loop_body_with(
        &mut self,
        label: &Option<shared_types::Identifier>,
        is_value: bool,
        inner: impl FnOnce(&mut Self) -> Result<Vec<HirStmt>, LoweringError>,
    ) -> Result<Vec<HirStmt>, LoweringError> {
        self.loop_stack.push(LoopCtx {
            label: label.as_ref().map(|l| l.name.clone()),
            is_value,
            value_ty: None,
            expected: None,
            has_break: false,
        });
        self.push_scope();
        let body = inner(self);
        self.pop_scope();
        self.loop_stack.pop();
        body
    }

    /// Record a value-carrying `break`'s type against its target loop: the loop named
    /// by `label`, or the innermost loop. Only a value-capable `loop` accepts one.
    fn record_break_value(&mut self, label: Option<&str>, ty: HirType) {
        if let Some(ctx) = self.break_target(label)
            && ctx.is_value
            && ctx.value_ty.is_none()
        {
            ctx.value_ty = Some(ty);
        }
    }

    /// Record that a `break` targets the loop named by `label`, or the innermost
    /// loop when unlabeled.
    fn record_break_target(&mut self, label: Option<&str>) {
        if let Some(ctx) = self.break_target(label) {
            ctx.has_break = true;
        }
    }

    /// The expected type of the loop a `break` targets, so `break v` lowers `v`
    /// against the same annotation the loop expression carries.
    fn break_target_expected(&mut self, label: Option<&str>) -> Option<HirType> {
        self.break_target(label)
            .and_then(|ctx| ctx.expected.clone())
    }

    /// The loop a `break` refers to: the innermost one carrying `label`, or the
    /// innermost loop when unlabeled.
    fn break_target(&mut self, label: Option<&str>) -> Option<&mut LoopCtx> {
        match label {
            Some(l) => self
                .loop_stack
                .iter_mut()
                .rev()
                .find(|ctx| ctx.label.as_deref() == Some(l)),
            None => self.loop_stack.last_mut(),
        }
    }

    /// Lower an assignment place, resolving the type of the location itself.
    fn lower_place(&mut self, place: &Place) -> Result<HirPlace, LoweringError> {
        match place {
            Place::Var(ident) => {
                let ty = self
                    .lookup(&ident.name)
                    .ok_or_else(|| LoweringError::Malformed {
                        detail: format!("assignment to unbound name '{}'", ident.name),
                    })?;
                if let HirExprKind::Deref { operand } =
                    self.binding_value(&ident.name, ty.clone(), ident.span).kind
                {
                    return Ok(HirPlace::Deref {
                        pointer: operand,
                        ty,
                    });
                }
                Ok(HirPlace::Var {
                    name: ident.name.clone(),
                    ty,
                })
            }

            Place::Field { object, field, .. } => {
                let object =
                    crate::expressions::coercion::auto_deref(self.lower_expr(object, None)?);
                let HirType::Struct(struct_name) = object.ty.referent().clone() else {
                    return Err(LoweringError::Malformed {
                        detail: format!("field assignment into non-struct '{}'", object.ty),
                    });
                };
                let ty = self.struct_field_type(&struct_name, &field.name)?;
                Ok(HirPlace::Field {
                    object: Box::new(object),
                    field: field.name.clone(),
                    ty,
                })
            }

            Place::TupleIndex { object, index, .. } => {
                let object =
                    crate::expressions::coercion::auto_deref(self.lower_expr(object, None)?);
                let HirType::Tuple(elements) = object.ty.referent() else {
                    return Err(LoweringError::Malformed {
                        detail: format!("tuple element assignment into '{}'", object.ty),
                    });
                };
                let ty = elements
                    .get(*index)
                    .cloned()
                    .ok_or_else(|| LoweringError::Malformed {
                        detail: format!(
                            "tuple index {} out of range for arity {}",
                            index,
                            elements.len()
                        ),
                    })?;
                Ok(HirPlace::TupleIndex {
                    object: Box::new(object),
                    index: *index,
                    ty,
                })
            }

            Place::Index { object, index, .. } => {
                let object = self.lower_expr(object, None)?;
                // A rank-1 tensor is indexed with one argument, which parses as the
                // ordinary index form; the axis rules are the tensor's either way.
                if let HirType::Tensor { element, .. } = object.ty.referent() {
                    let ty = (**element).clone();
                    let axes = vec![neuro_hir::HirTensorAxis::Position(
                        self.lower_expr(index, None)?,
                    )];
                    return Ok(HirPlace::TensorIndex {
                        object: Box::new(object),
                        axes,
                        ty,
                    });
                }
                let ty =
                    Self::indexed_element(&object.ty).ok_or_else(|| LoweringError::Malformed {
                        detail: format!("index assignment into non-indexable '{}'", object.ty),
                    })?;
                let index = self.lower_expr(index, None)?;
                Ok(HirPlace::Index {
                    object: Box::new(object),
                    index: Box::new(index),
                    ty,
                })
            }

            Place::TensorIndex {
                object, indices, ..
            } => {
                let object = self.lower_expr(object, None)?;
                let HirType::Tensor { element, shape, .. } = object.ty.referent() else {
                    return Err(LoweringError::Malformed {
                        detail: format!("tensor index assignment into '{}'", object.ty),
                    });
                };
                let ty = (**element).clone();
                let extents = shape.clone();
                if indices.len() != extents.len() {
                    return Err(LoweringError::Malformed {
                        detail: format!(
                            "tensor index names {} axes for a rank-{} tensor",
                            indices.len(),
                            extents.len()
                        ),
                    });
                }
                let mut axes = Vec::with_capacity(indices.len());
                for (position, (index, extent)) in indices.iter().zip(extents.iter()).enumerate() {
                    let axis = match (index, extent) {
                        // A dynamic position is bound before the write, so the check and the
                        // element it writes agree.
                        (ast_types::TensorIndexArg::Position(expr), None) => {
                            let value = self.lower_expr(expr, None)?;
                            let ty = value.ty.clone();
                            let temp = self.fresh_extent_temp();
                            self.extent_statement.before.push(HirStmt::VarDecl {
                                name: temp.clone(),
                                ty: ty.clone(),
                                init: Some(value),
                                mutable: false,
                                span: expr.span(),
                            });
                            HirTensorAxis::Position(variable(&temp, ty, expr.span()))
                        }
                        _ => self.lower_tensor_axis(index, *extent)?,
                    };
                    if extent.is_none()
                        && let Some(check) = crate::tensor_index::dynamic_axis_check(
                            &axis,
                            &object,
                            position,
                            object.span,
                        )
                    {
                        self.extent_statement.before.push(check);
                    }
                    axes.push(axis);
                }
                Ok(HirPlace::TensorIndex {
                    object: Box::new(object),
                    axes,
                    ty,
                })
            }

            Place::Deref { pointer, .. } => {
                let pointer = self.lower_expr(pointer, None)?;
                let HirType::Reference { inner, .. } = &pointer.ty else {
                    return Err(LoweringError::Malformed {
                        detail: format!("assignment through non-reference '{}'", pointer.ty),
                    });
                };
                let ty = (**inner).clone();
                Ok(HirPlace::Deref {
                    pointer: Box::new(pointer),
                    ty,
                })
            }
        }
    }

    /// The element type an indexable place yields. A `&mut [T]` place writes through
    /// the borrow into the buffer the slice points at, so it is typed by the element.
    fn indexed_element(ty: &HirType) -> Option<HirType> {
        match ty.referent() {
            HirType::Array { element, .. } | HirType::Slice(element) => Some((**element).clone()),
            collection @ HirType::Collection { .. } => Self::collection_element(collection),
            _ => None,
        }
    }
}

/// What a counted loop over `iterable_ty` binds per element: the element itself for a
/// by-value head, and a borrow of it, of the head's own mutability, for a borrowed one.
/// The backend reads the same distinction off the head's type.
fn borrowed_element(iterable_ty: &HirType, element: HirType) -> HirType {
    match iterable_ty {
        HirType::Reference { mutable, .. } => HirType::Reference {
            inner: Box::new(element),
            mutable: *mutable,
        },
        _ => element,
    }
}

/// What a `for` over a tensor of this type steps through: its element at rank 1, otherwise
/// the tensor of the axes below the leading one, by the checker's rule.
fn tensor_row(element: &HirType, shape: &[Option<usize>], names: &AxisNames) -> HirType {
    match shape {
        [] | [_] => element.clone(),
        [_, rest @ ..] => HirType::Tensor {
            element: Box::new(element.clone()),
            shape: rest.to_vec(),
            names: AxisNames(names.0.iter().skip(1).cloned().collect()),
        },
    }
}

/// `stmt` inside a block that first declares `source`, the binding a loop head moved into.
fn with_loop_source(source: Option<HirStmt>, stmt: HirStmt, span: Span) -> HirStmt {
    match source {
        Some(source) => HirStmt::Expr(HirExpr::new(
            HirExprKind::Block {
                stmts: vec![source, stmt],
            },
            HirType::Void,
            span,
        )),
        None => stmt,
    }
}

/// The binding a stored value moves whole: `name`, through any parentheses.
fn moved_binding(value: &ast_types::Expr) -> Option<&str> {
    match value {
        ast_types::Expr::Identifier(ident) => Some(&ident.name),
        ast_types::Expr::Paren(inner, _) => moved_binding(inner),
        _ => None,
    }
}
