// Outlining every tensor operation into a function whose body `mlir-backend` lowers, so the
// operation runs where its operands live: on the host, or on the device its tensors are on.
//
// Each operation is lifted into a `HirTarget::FollowsOperands` function whose parameters are
// the operation's operands exactly as written, owned or borrowed, so the call moves and
// borrows what the operation did. Nothing in a tensor's type says where it lives, so a
// backend chooses per call at run time between the body it was given for the host and the
// one for a GPU, with the operands evaluated once in between. The operand expressions keep
// their spans in the body, so a check the body reports still names the operation's own
// position.
//
// The LLVM backend has no tensor loops of its own: this pass is how every operation over
// tensor elements reaches MLIR.

use ast_types::BinaryOp;
use neuro_hir::{
    AxisNames, HirCapture, HirExpr, HirExprKind, HirFunction, HirItem, HirParam, HirPlace,
    HirReduceOp, HirSortKind, HirStmt, HirTarget, HirTensorApply, HirTensorAxis, HirType,
};
use shared_types::{Literal, Span};

/// The outlined functions are named with this and a counter. The checker forbids the `__`
/// prefix in user names, as it does for lifted closures (`__closure_N`).
const OUTLINED_PREFIX: &str = "__tensor_op_";

/// An outlined function's parameters are named with this and their position. The `__`
/// prefix keeps them apart from a closure capture, which is passed under its own name.
const OPERAND_PREFIX: &str = "__operand";

/// The binding an index over a temporary object is read through, so its checks see the same tensor.
const TEMPORARY_PREFIX: &str = "__index_source_";

/// The parameter a traversal's function value is passed through, after every other one.
const CALLEE_PARAMETER: &str = "__callee";

/// The locals of a `.reduce` unfolded into a loop: the tensor it walks and its accumulator.
const FOLD_RECEIVER: &str = "__receiver";
const FOLD_ACCUMULATOR: &str = "__acc";

/// An unfolded `.reduce`'s position along `axis`.
fn position_name(axis: usize) -> String {
    format!("__position{axis}")
}

fn index_literal(value: usize, span: Span) -> HirExpr {
    HirExpr::new(
        HirExprKind::Literal(Literal::Integer(value as i128, None)),
        HirType::U64,
        span,
    )
}

/// The local a slice position is bound to while the call site checks it.
const POSITION_LOCAL: &str = "__position";

use crate::extents::{
    INDEX_OUT_OF_BOUNDS, binary, borrow, extent_read, guard, panic_text, u64_value,
};
use crate::tensor_index::dynamic_axis_check;

mod classify;
mod operands;
mod result_shape;
mod rewrite;
use classify::{
    arithmetic, computed_tensor, index_is_checked, is_place, mask_tensor, operator_node, readable,
    scalar, walked_tensor,
};
use operands::{checked_position, lend, lend_out, mutable_borrow};
use result_shape::outlined_operand;
pub(crate) use result_shape::result_extents;

/// The longest axis an `i32` position reaches into, as the `u64` an extent is read as.
const INDEX_AXIS_MAX: u64 = i32::MAX as u64;

/// Outline every tensor operation in the program's host code into a function of `target`,
/// appended to `items`: `FollowsOperands` in a program that moves a tensor to a device,
/// `HostOperation` in one that does not.
pub(crate) fn outline(items: &mut Vec<HirItem>, target: HirTarget) {
    // Each struct's fields, which a traversal's struct capture is handed by.
    let structs = items
        .iter()
        .filter_map(|item| match item {
            HirItem::Struct(def) => Some((
                def.name.clone(),
                def.fields
                    .iter()
                    .map(|field| (field.name.clone(), field.ty.clone()))
                    .collect(),
            )),
            _ => None,
        })
        .collect();
    let mut outliner = Outliner {
        functions: Vec::new(),
        target,
        temporaries: 0,
        structs,
    };
    for item in items.iter_mut() {
        match item {
            // A `@gpu` body is lowered whole, for the host as for the device, and a
            // `@kernel` one is device code.
            HirItem::Function(function) if function.target == HirTarget::Host => {
                outliner.rewrite_stmts(&mut function.body)
            }
            HirItem::Impl(def) => {
                for method in &mut def.methods {
                    outliner.rewrite_stmts(&mut method.body);
                }
            }
            HirItem::Closure(closure) => outliner.rewrite_stmts(&mut closure.body),
            _ => {}
        }
    }
    items.extend(outliner.functions.into_iter().map(HirItem::Function));
}

struct Outliner {
    functions: Vec<HirFunction>,
    target: HirTarget,
    /// Counts the temporaries bound for a checked index's object, so each has its own name.
    temporaries: usize,
    /// Each struct's fields in declaration order.
    structs: std::collections::HashMap<String, Vec<(String, HirType)>>,
}

impl Outliner {
    /// Replace `expr` with a call to an outlined function when it is a tensor operation,
    /// and report whether it did. Its operands are rewritten first, so an operation nested
    /// in one (a reduction's receiver) is outlined on its own.
    fn outline_operation(&mut self, expr: &mut HirExpr) -> bool {
        if let HirExprKind::TensorIndex { object, axes } = &expr.kind
            && index_is_checked(&object.ty, axes)
            && !is_place(object)
        {
            return self.outline_temporary_index(expr);
        }
        if operator_node(expr) {
            let mut operands = Vec::new();
            let body = self.take_tree(placeholder(expr), &mut operands);
            *expr = self.call(body, operands, &[], None, expr.span);
            return true;
        }
        match &mut expr.kind {
            // A sort's result is a fresh tensor (or `.topk`'s pair of them) of the receiver's
            // shape, so the receiver alone decides whether it is computed.
            HirExprKind::TensorSort { receiver, .. } => {
                if !computed_tensor(&receiver.ty) {
                    return false;
                }
                self.rewrite(receiver);
                let span = expr.span;
                let mut sort = placeholder(expr);
                let HirExprKind::TensorSort {
                    receiver,
                    kind,
                    axis,
                    ..
                } = &mut sort.kind
                else {
                    return false;
                };
                let axis = *axis;
                let (top, method) = match kind {
                    HirSortKind::TopK(k) => (Some(*k), Some("topk")),
                    HirSortKind::Indices => (None, Some("argsort")),
                    HirSortKind::Values => (None, None),
                };
                let mut operand = lend_out(receiver, 0, span);
                // Over a dynamic axis, `.topk(k)` past its run-time extent is refused at the
                // call, and so is an index result along one longer than an `i32` reaches.
                if method.is_some() && is_dynamic_axis(&operand.ty, axis) {
                    operand = guarded_operand(operand, span, |tensor| {
                        let extent = || extent_read(borrow(tensor.clone()), axis, span);
                        let mut checks = Vec::new();
                        if let Some(k) = top {
                            let within = binary(
                                BinaryOp::LessEqual,
                                u64_value(k as u64, span),
                                extent(),
                                HirType::Bool,
                                span,
                            );
                            checks.push(guard(within, panic_text(INDEX_OUT_OF_BOUNDS, span), span));
                        }
                        if let Some(method) = method {
                            let reachable = binary(
                                BinaryOp::LessEqual,
                                extent(),
                                u64_value(INDEX_AXIS_MAX, span),
                                HirType::Bool,
                                span,
                            );
                            let message = format!(
                                "`.{method}()` orders an axis longer than an `i32` position reaches"
                            );
                            checks.push(guard(reachable, panic_text(&message, span), span));
                        }
                        checks
                    });
                }
                *expr = self.call(sort, vec![operand], &[], None, span);
                true
            }
            HirExprKind::TensorReduce { receiver, axis, op } => {
                let mask = mask_reduction(*op);
                let read = match mask {
                    true => mask_tensor(&receiver.ty),
                    false => computed_tensor(&receiver.ty),
                };
                if !read || (axis.is_some() && !computed_tensor(&expr.ty)) {
                    return false;
                }
                self.rewrite(receiver);
                let whole = axis.is_none();
                let span = expr.span;
                let method = reduce_method(*op);
                let position = position_reduction(*op);
                // The run a reduction folds is every axis, or the one it names. A static empty
                // run was refused before lowering; a dynamic one is refused here, at run time.
                // A mask's reductions have an answer over no elements, so they refuse none.
                let run: Vec<usize> = match (axis, mask) {
                    (_, true) => Vec::new(),
                    (Some(axis), false) => vec![*axis],
                    (None, false) => (0..tensor_rank(&receiver.ty)).collect(),
                };
                let mut reduce = placeholder(expr);
                let HirExprKind::TensorReduce { receiver, .. } = &mut reduce.kind else {
                    return false;
                };
                let mut operand = lend_out(receiver, 0, span);
                let dynamic: Vec<usize> = run
                    .into_iter()
                    .filter(|&axis| is_dynamic_axis(&operand.ty, axis))
                    .collect();
                if !dynamic.is_empty() {
                    operand = guarded_operand(operand, span, |tensor| {
                        let mut checks = Vec::new();
                        for &axis in &dynamic {
                            let extent = || extent_read(borrow(tensor.clone()), axis, span);
                            let filled = binary(
                                BinaryOp::Greater,
                                extent(),
                                u64_value(0, span),
                                HirType::Bool,
                                span,
                            );
                            let message = format!("`.{method}()` reduces over no elements");
                            checks.push(guard(filled, panic_text(&message, span), span));
                            // A position is an `i32`, so it reaches only so far along the axis.
                            if position {
                                let reachable = binary(
                                    BinaryOp::LessEqual,
                                    extent(),
                                    u64_value(INDEX_AXIS_MAX, span),
                                    HirType::Bool,
                                    span,
                                );
                                let message = format!(
                                    "`.{method}()` reads an axis longer than an `i32` position reaches"
                                );
                                checks.push(guard(reachable, panic_text(&message, span), span));
                            }
                        }
                        checks
                    });
                }
                *expr = match whole {
                    true => self.boxed_call(reduce, vec![operand], &[], None, span),
                    false => self.call(reduce, vec![operand], &[], None, span),
                };
                true
            }
            // A full contraction (`"ii->"`) yields a scalar; one with output letters is a
            // tensor, and so a node of an operator tree, taken above.
            HirExprKind::TensorEinsum { operands, .. } => {
                if computed_tensor(&expr.ty)
                    || !arithmetic(&expr.ty)
                    || !operands.iter().all(readable)
                {
                    return false;
                }
                let span = expr.span;
                let mut einsum = placeholder(expr);
                let mut taken = Vec::new();
                if let HirExprKind::TensorEinsum { operands, .. } = &mut einsum.kind {
                    for operand in operands.iter_mut() {
                        *operand =
                            self.take_read(std::mem::replace(operand, unit(span)), &mut taken);
                    }
                }
                *expr = self.boxed_call(einsum, taken, &[], None, span);
                true
            }
            // A gather reads both operands and allocates its result. Each index is checked
            // where the body reads it; a dynamic axis is measured at the call, since an `i32`
            // index reaches only so far along it.
            HirExprKind::TensorGather {
                object,
                indices,
                axis,
            } => {
                if !walked_tensor(&object.ty) || !walked_tensor(&indices.ty) {
                    return false;
                }
                self.rewrite(object);
                self.rewrite(indices);
                let (span, axis) = (expr.span, *axis);
                let mut gather = placeholder(expr);
                let HirExprKind::TensorGather {
                    object, indices, ..
                } = &mut gather.kind
                else {
                    return false;
                };
                let mut table = lend_out(object, 0, span);
                let ids = lend_out(indices, 1, span);
                if is_dynamic_axis(&table.ty, axis) {
                    table = guarded_operand(table, span, |tensor| {
                        let reachable = binary(
                            BinaryOp::LessEqual,
                            extent_read(borrow(tensor), axis, span),
                            u64_value(INDEX_AXIS_MAX, span),
                            HirType::Bool,
                            span,
                        );
                        let message =
                            "`.gather` indexes an axis longer than an `i32` index reaches";
                        vec![guard(reachable, panic_text(message, span), span)]
                    });
                }
                *expr = self.call(gather, vec![table, ids], &[], None, span);
                true
            }
            HirExprKind::TensorApply { .. } => self.outline_apply(expr),
            _ => false,
        }
    }

    /// Outline `.map(f)`, `.zip(other, f)` or `.reduce(init, f)` over a tensor of scalars
    /// whose answer is a scalar too. The function value is the last parameter, which is how
    /// a host body calls it. A closure literal whose captures are all scalars also stays in
    /// the body with its captures passed under their own names, which is where the literal
    /// loads them from and how a GPU body calls it.
    fn outline_apply(&mut self, expr: &mut HirExpr) -> bool {
        let HirExprKind::TensorApply {
            kind,
            receiver,
            operand,
            callee,
        } = &mut expr.kind
        else {
            return false;
        };
        let admitted = walked_tensor(&receiver.ty)
            && match (*kind, operand.as_deref()) {
                (HirTensorApply::Map, None) => computed_tensor(&expr.ty),
                (HirTensorApply::Zip, Some(other)) => {
                    computed_tensor(&expr.ty) && walked_tensor(&other.ty)
                }
                (HirTensorApply::Reduce, Some(_)) => scalar(&expr.ty),
                _ => false,
            };
        if !admitted {
            if *kind == HirTensorApply::Reduce && walked_tensor(&receiver.ty) {
                self.unfold_reduce(expr);
                return true;
            }
            return false;
        }
        let captures = match &callee.kind {
            HirExprKind::Closure { captures, .. }
                if captures
                    .iter()
                    .all(|capture| self.capture_params(capture, callee.span).is_some()) =>
            {
                Some(captures.clone())
            }
            _ => None,
        };
        let reduce = *kind == HirTensorApply::Reduce;
        self.rewrite(receiver);
        if let Some(operand) = operand {
            self.rewrite(operand);
        }
        self.rewrite(callee);
        let span = expr.span;
        let mut apply = placeholder(expr);
        let HirExprKind::TensorApply {
            receiver,
            operand,
            callee,
            ..
        } = &mut apply.kind
        else {
            return false;
        };
        let mut operands = vec![lend_out(receiver, 0, span)];
        if let Some(operand) = operand {
            // A `.zip`'s second tensor is read like the receiver; a `.reduce`'s seed is a
            // scalar, passed as it is.
            let taken = std::mem::replace(operand.as_mut(), unit(span));
            let taken = if reduce { taken } else { lend(taken) };
            **operand = parameter(1, &taken);
            operands.push(taken);
        }
        let function = match captures {
            Some(_) => (**callee).clone(),
            None => {
                let parameter = HirExpr::new(
                    HirExprKind::Variable(CALLEE_PARAMETER.to_string()),
                    callee.ty.clone(),
                    callee.span,
                );
                std::mem::replace(callee.as_mut(), parameter)
            }
        };
        let captures = captures.unwrap_or_default();
        *expr = match reduce {
            true => self.boxed_call(apply, operands, &captures, Some(function), span),
            false => self.call(apply, operands, &captures, Some(function), span),
        };
        true
    }

    /// `.reduce(init, f)` whose accumulator is no scalar, which no outlined body can carry, as
    /// the loop it is: `{ val r = receiver; mut acc = init; val f = f; for each position in
    /// row-major order { acc = f(acc, r[position]) }; acc }`. The operands are evaluated in
    /// the order the call writes them, and every element read is scalar code.
    fn unfold_reduce(&mut self, expr: &mut HirExpr) {
        let span = expr.span;
        let accumulator = expr.ty.clone();
        let HirExprKind::TensorApply {
            receiver,
            operand: Some(seed),
            callee,
            ..
        } = &mut expr.kind
        else {
            return;
        };
        self.rewrite(receiver);
        self.rewrite(seed);
        self.rewrite(callee);
        let receiver = lend(std::mem::replace(receiver.as_mut(), unit(span)));
        let seed = std::mem::replace(seed.as_mut(), unit(span));
        let callee = std::mem::replace(callee.as_mut(), unit(span));
        let extents: Vec<Option<usize>> = match receiver.ty.referent() {
            HirType::Tensor { shape, .. } => shape.clone(),
            _ => Vec::new(),
        };
        let receiver_local = receiver.ty.clone();
        let element = element(&receiver.ty).cloned().unwrap_or(HirType::Void);
        let local = |name: &str, ty: &HirType| {
            HirExpr::new(HirExprKind::Variable(name.to_string()), ty.clone(), span)
        };
        let declare = |name: &str, init: HirExpr, mutable: bool| HirStmt::VarDecl {
            name: name.to_string(),
            ty: init.ty.clone(),
            init: Some(init),
            mutable,
            span,
        };
        let positions = (0..extents.len())
            .map(|axis| HirTensorAxis::Position(local(&position_name(axis), &HirType::U64)))
            .collect();
        let read = HirExpr::new(
            HirExprKind::TensorIndex {
                object: Box::new(local(FOLD_RECEIVER, &receiver.ty)),
                axes: positions,
            },
            element,
            span,
        );
        let step = HirExpr::new(
            HirExprKind::Call {
                callee: Box::new(local(CALLEE_PARAMETER, &callee.ty)),
                args: vec![local(FOLD_ACCUMULATOR, &accumulator), read],
            },
            accumulator.clone(),
            span,
        );
        let mut body = vec![HirStmt::Assign {
            place: HirPlace::Var {
                name: FOLD_ACCUMULATOR.to_string(),
                ty: accumulator.clone(),
            },
            value: step,
            span,
        }];
        for (axis, extent) in extents.iter().enumerate().rev() {
            // A dynamic axis runs to the receiver's run-time extent, read from the local the
            // receiver is declared as.
            let end = match extent {
                Some(value) => index_literal(*value, span),
                None => extent_read(borrow(local(FOLD_RECEIVER, &receiver_local)), axis, span),
            };
            body = vec![HirStmt::ForRange {
                label: None,
                index: None,
                iterator: position_name(axis),
                start: index_literal(0, span),
                end,
                inclusive: false,
                reversed: false,
                step: None,
                body,
                span,
            }];
        }
        let mut stmts = vec![
            declare(FOLD_RECEIVER, receiver, false),
            declare(FOLD_ACCUMULATOR, seed, true),
            declare(CALLEE_PARAMETER, callee, false),
        ];
        stmts.extend(body);
        stmts.push(HirStmt::Expr(local(FOLD_ACCUMULATOR, &accumulator)));
        *expr = HirExpr::new(HirExprKind::Block { stmts }, accumulator, span);
    }

    /// `place OP= value` on a computed tensor as a call to a function that updates its
    /// target through a `&mut` parameter, so the buffer the place addresses is the one
    /// written, wherever it lives. `None` for a value no body takes.
    fn outline_compound(
        &mut self,
        place: &HirPlace,
        op: BinaryOp,
        value: &mut HirExpr,
        ty: &HirType,
        span: Span,
    ) -> Option<HirExpr> {
        let arithmetic = computed_tensor(ty)
            && matches!(
                op,
                BinaryOp::Add
                    | BinaryOp::Subtract
                    | BinaryOp::Multiply
                    | BinaryOp::Divide
                    | BinaryOp::Modulo
            );
        let logic =
            mask_tensor(ty) && matches!(op, BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor);
        let admitted = (arithmetic || logic)
            && (computed_tensor(&value.ty) || mask_tensor(&value.ty) || value.ty == *element(ty)?);
        if !admitted {
            return None;
        }
        let target = mutable_borrow(place, ty, span);
        // The value is evaluated before the target is touched, as the statement orders it.
        let value = std::mem::replace(value, unit(span));
        let body = HirStmt::TensorCompoundAssign {
            place: HirPlace::Deref {
                pointer: Box::new(parameter(1, &target)),
                ty: ty.clone(),
            },
            op,
            value: parameter(0, &value),
            ty: ty.clone(),
            span,
        };
        Some(self.define(
            vec![body],
            HirType::Void,
            vec![value, target],
            (&[], None),
            span,
        ))
    }

    /// The operator tree rooted at `expr` with each operand replaced by the parameter it
    /// becomes, pushing the operands in evaluation order.
    fn take_tree(&mut self, mut expr: HirExpr, operands: &mut Vec<HirExpr>) -> HirExpr {
        if !operator_node(&expr) {
            self.rewrite(&mut expr);
            let variable = parameter(operands.len(), &expr);
            operands.push(expr);
            return variable;
        }
        let span = expr.span;
        match &mut expr.kind {
            HirExprKind::Binary { left, right, .. } => {
                **left = self.take_tree(std::mem::replace(left, unit(span)), operands);
                **right = self.take_tree(std::mem::replace(right, unit(span)), operands);
            }
            HirExprKind::Unary { operand, .. } => {
                **operand = self.take_tree(std::mem::replace(operand, unit(span)), operands);
            }
            HirExprKind::TensorSelect {
                mask,
                on_true,
                on_false,
            } => {
                for operand_slot in [mask, on_true, on_false] {
                    **operand_slot =
                        self.take_tree(std::mem::replace(operand_slot, unit(span)), operands);
                }
            }
            HirExprKind::TensorShapeCast { receiver, .. }
            | HirExprKind::Cast { value: receiver } => {
                **receiver = self.take_tree(std::mem::replace(receiver, unit(span)), operands);
            }
            HirExprKind::Math { operand, args, .. } => {
                **operand = self.take_read(std::mem::replace(operand, unit(span)), operands);
                for arg in args {
                    *arg = self.take_tree(std::mem::replace(arg, unit(span)), operands);
                }
            }
            HirExprKind::TensorIndex { object, axes } => {
                let extents = match object.ty.referent() {
                    HirType::Tensor { shape, .. } => shape.clone(),
                    _ => Vec::new(),
                };
                // Only a place reaches here as a checked object (see `operator_node`), so the
                // checks can borrow it where the call evaluates them.
                let source = (**object).clone();
                let before = operands.len();
                **object = self.take_read(std::mem::replace(object, unit(span)), operands);
                // A constant range over a dynamic axis is checked before the object is lent.
                let mut range_checks = Vec::new();
                for (index, (axis, extent)) in axes.iter().zip(extents.iter()).enumerate() {
                    if let (HirTensorAxis::Range { .. } | HirTensorAxis::From { .. }, None) =
                        (axis, extent)
                        && let Some(check) = dynamic_axis_check(axis, &source, index, span)
                    {
                        range_checks.push(check);
                    }
                }
                if !range_checks.is_empty() && operands.len() == before + 1 {
                    let lent = operands.pop().unwrap_or_else(|| unit(span));
                    let mut stmts = range_checks;
                    stmts.push(HirStmt::Expr(lent.clone()));
                    operands.push(HirExpr::new(HirExprKind::Block { stmts }, lent.ty, span));
                }
                for (index, (axis, extent)) in axes.iter_mut().zip(extents).enumerate() {
                    if let HirTensorAxis::Position(position) = axis {
                        self.rewrite(position);
                        let bound = match extent {
                            Some(value) => index_literal(value, span),
                            None => extent_read(borrow(source.clone()), index, span),
                        };
                        let checked =
                            checked_position(std::mem::replace(position, unit(span)), bound, span);
                        *position = parameter(operands.len(), &checked);
                        operands.push(checked);
                    }
                }
            }
            HirExprKind::TensorEinsum {
                operands: inputs, ..
            }
            | HirExprKind::TensorJoin { parts: inputs, .. } => {
                for input in inputs.iter_mut() {
                    *input = self.take_read(std::mem::replace(input, unit(span)), operands);
                }
            }
            _ => {}
        }
        expr
    }

    /// An operand a node only reads: another node of the tree, or a leaf lent to the call.
    fn take_read(&mut self, expr: HirExpr, operands: &mut Vec<HirExpr>) -> HirExpr {
        if operator_node(&expr) {
            return self.take_tree(expr, operands);
        }
        let mut expr = expr;
        self.rewrite(&mut expr);
        let operand = lend(expr);
        let variable = parameter(operands.len(), &operand);
        operands.push(operand);
        variable
    }

    /// Define an outlined function computing `body` over `operands`, `captures` and
    /// a traversal's function value, and return the call to it.
    fn call(
        &mut self,
        body: HirExpr,
        operands: Vec<HirExpr>,
        captures: &[HirCapture],
        callee: Option<HirExpr>,
        span: Span,
    ) -> HirExpr {
        let ret = body.ty.clone();
        let extents = result_extents(&body, &outlined_operand);
        let call = self.define(
            vec![HirStmt::Expr(body)],
            ret,
            operands,
            (captures, callee),
            span,
        );
        if let Some(function) = self.functions.last_mut() {
            function.result_extents = extents;
        }
        call
    }

    /// A checked index whose object is a temporary: the temporary is bound first, so the
    /// checks and the read see one tensor. The object is outlined on its own, and the index
    /// over the binding is then outlined as any place's would be.
    fn outline_temporary_index(&mut self, expr: &mut HirExpr) -> bool {
        let span = expr.span;
        let ty = expr.ty.clone();
        let HirExprKind::TensorIndex { object, .. } = &mut expr.kind else {
            return false;
        };
        self.rewrite(object);
        let temp = format!("{TEMPORARY_PREFIX}{}", self.temporaries);
        self.temporaries += 1;
        let object_ty = object.ty.clone();
        let taken = std::mem::replace(
            object.as_mut(),
            HirExpr::new(HirExprKind::Variable(temp.clone()), object_ty.clone(), span),
        );
        let mut index = std::mem::replace(expr, unit(span));
        self.outline_operation(&mut index);
        *expr = HirExpr::new(
            HirExprKind::Block {
                stmts: vec![
                    HirStmt::VarDecl {
                        name: temp,
                        ty: object_ty,
                        init: Some(taken),
                        mutable: false,
                        span,
                    },
                    HirStmt::Expr(index),
                ],
            },
            ty,
            span,
        );
        true
    }

    /// [`Self::call`] for a body yielding a scalar, which a GPU body cannot return: its
    /// result is a buffer the caller allocates. So the body leaves it in a one-element
    /// tensor, and the call site reads that element back.
    fn boxed_call(
        &mut self,
        body: HirExpr,
        operands: Vec<HirExpr>,
        captures: &[HirCapture],
        callee: Option<HirExpr>,
        span: Span,
    ) -> HirExpr {
        let element = body.ty.clone();
        let boxed = HirExpr::new(
            HirExprKind::TensorLiteral {
                elements: vec![body],
            },
            HirType::Tensor {
                element: Box::new(element.clone()),
                shape: vec![Some(1)],
                names: AxisNames::default(),
            },
            span,
        );
        let call = self.call(boxed, operands, captures, callee, span);
        let first = HirExpr::new(
            HirExprKind::Literal(Literal::Integer(0, None)),
            HirType::U64,
            span,
        );
        HirExpr::new(
            HirExprKind::TensorIndex {
                object: Box::new(call),
                axes: vec![HirTensorAxis::Position(first)],
            },
            element,
            span,
        )
    }

    fn define(
        &mut self,
        body: Vec<HirStmt>,
        ret: HirType,
        operands: Vec<HirExpr>,
        (captures, callee): (&[HirCapture], Option<HirExpr>),
        span: Span,
    ) -> HirExpr {
        let name = format!("{OUTLINED_PREFIX}{}", self.functions.len());
        let mut params: Vec<HirParam> = operands
            .iter()
            .enumerate()
            .map(|(index, operand)| HirParam {
                name: parameter_name(index),
                ty: operand.ty.clone(),
                span: operand.span,
            })
            .collect();
        let mut args = operands;
        for capture in captures {
            for (name, arg) in self.capture_params(capture, span).unwrap_or_default() {
                params.push(HirParam {
                    name,
                    ty: arg.ty.clone(),
                    span,
                });
                args.push(arg);
            }
        }
        if let Some(callee) = callee {
            params.push(HirParam {
                name: CALLEE_PARAMETER.to_string(),
                ty: callee.ty.clone(),
                span: callee.span,
            });
            args.push(callee);
        }
        let callee = HirExpr::new(
            HirExprKind::Variable(name.clone()),
            HirType::Function {
                params: params.iter().map(|param| param.ty.clone()).collect(),
                ret: Box::new(ret.clone()),
            },
            span,
        );
        self.functions.push(HirFunction {
            result_extents: Vec::new(),
            name,
            params,
            return_type: ret.clone(),
            body,
            target: self.target,
            span,
        });
        HirExpr::new(
            HirExprKind::Call {
                callee: Box::new(callee),
                args,
            },
            ret,
            span,
        )
    }
}

impl Outliner {
    /// The parameters a traversal's closure capture reaches a device body through, with the
    /// argument each is passed: a scalar as itself, a tensor of static shape borrowed (the
    /// call stages it on the device like an operand), and a struct, tuple or array of
    /// scalars as one scalar per leaf, named by its path (`p.x`, `t.0`, `a.3`), which no
    /// identifier can be. `None` for a capture no device body can be handed.
    fn capture_params(&self, capture: &HirCapture, span: Span) -> Option<Vec<(String, HirExpr)>> {
        // A borrowed capture's type is the closure's reference; the variable holds the value.
        let ty = if capture.borrowed {
            capture.ty.referent().clone()
        } else {
            capture.ty.clone()
        };
        let read = HirExpr::new(
            HirExprKind::Variable(capture.name.clone()),
            ty.clone(),
            span,
        );
        if let HirType::Tensor { shape, .. } = ty.referent() {
            if shape.iter().any(Option::is_none) {
                return None;
            }
            let lent = match ty {
                HirType::Reference { .. } => read,
                _ => lend(read),
            };
            return Some(vec![(capture.name.clone(), lent)]);
        }
        let mut leaves = Vec::new();
        self.leaf_params(&capture.name, read, &mut leaves)
            .then_some(leaves)
    }

    /// Push one `(path, read)` per scalar leaf of `read`, a value of a struct, tuple, array or
    /// newtype type; whether every leaf was a scalar.
    fn leaf_params(&self, path: &str, read: HirExpr, leaves: &mut Vec<(String, HirExpr)>) -> bool {
        let span = read.span;
        let ty = read.ty.referent().clone();
        if scalar(&ty) {
            leaves.push((path.to_string(), read));
            return true;
        }
        let part = |kind, ty: &HirType| HirExpr::new(kind, ty.clone(), span);
        match &ty {
            HirType::Newtype { inner, .. } => {
                let object = Box::new(read);
                self.leaf_params(
                    path,
                    part(HirExprKind::NewtypeAccess { object }, inner),
                    leaves,
                )
            }
            HirType::Tuple(parts) => parts.iter().enumerate().all(|(index, ty)| {
                let object = Box::new(read.clone());
                let kind = HirExprKind::TupleIndex { object, index };
                self.leaf_params(&format!("{path}.{index}"), part(kind, ty), leaves)
            }),
            HirType::Struct(name) => {
                let Some(fields) = self.structs.get(name) else {
                    return false;
                };
                fields.iter().all(|(field, ty)| {
                    let object = Box::new(read.clone());
                    let kind = HirExprKind::FieldAccess {
                        object,
                        field: field.clone(),
                    };
                    self.leaf_params(&format!("{path}.{field}"), part(kind, ty), leaves)
                })
            }
            HirType::Array { element, size } => (0..*size).all(|index| {
                let position = HirExpr::new(
                    HirExprKind::Literal(Literal::Integer(index as i128, None)),
                    HirType::U64,
                    span,
                );
                let kind = HirExprKind::Index {
                    object: Box::new(read.clone()),
                    index: Box::new(position),
                };
                self.leaf_params(&format!("{path}.{index}"), part(kind, element), leaves)
            }),
            _ => false,
        }
    }
}

fn parameter_name(index: usize) -> String {
    format!("{OPERAND_PREFIX}{index}")
}

fn element(ty: &HirType) -> Option<&HirType> {
    match ty.referent() {
        HirType::Tensor { element, .. } => Some(element),
        _ => None,
    }
}

/// The rank of a tensor type, or 0 for any other type.
fn tensor_rank(ty: &HirType) -> usize {
    match ty.referent() {
        HirType::Tensor { shape, .. } => shape.len(),
        _ => 0,
    }
}

/// The method a reduction was written as, for its run-time diagnostic.
fn reduce_method(op: HirReduceOp) -> &'static str {
    match op {
        HirReduceOp::Sum => "sum",
        HirReduceOp::Mean => "mean",
        HirReduceOp::Max => "max",
        HirReduceOp::Min => "min",
        HirReduceOp::Any => "any",
        HirReduceOp::All => "all",
        HirReduceOp::Count => "count",
        HirReduceOp::ArgMax => "argmax",
        HirReduceOp::ArgMin => "argmin",
    }
}

/// Whether `op` answers with positions rather than values.
fn position_reduction(op: HirReduceOp) -> bool {
    matches!(op, HirReduceOp::ArgMax | HirReduceOp::ArgMin)
}

/// Whether `op` reduces a mask.
fn mask_reduction(op: HirReduceOp) -> bool {
    matches!(op, HirReduceOp::Any | HirReduceOp::All | HirReduceOp::Count)
}

fn is_dynamic_axis(ty: &HirType, axis: usize) -> bool {
    matches!(
        ty.referent(),
        HirType::Tensor { shape, .. } if shape.get(axis).is_some_and(Option::is_none)
    )
}

/// `operand` bound to a local for the length of `checks`, which read that local, and then
/// handed on as the operand itself: the checks run where the call evaluates its operands.
fn guarded_operand(
    operand: HirExpr,
    span: Span,
    checks: impl FnOnce(HirExpr) -> Vec<HirStmt>,
) -> HirExpr {
    let ty = operand.ty.clone();
    let local = format!("{TEMPORARY_PREFIX}operand");
    let read = HirExpr::new(HirExprKind::Variable(local.clone()), ty.clone(), span);
    let mut stmts = vec![HirStmt::VarDecl {
        name: local,
        ty: ty.clone(),
        init: Some(operand),
        mutable: false,
        span,
    }];
    stmts.extend(checks(read.clone()));
    stmts.push(HirStmt::Expr(read));
    HirExpr::new(HirExprKind::Block { stmts }, ty, span)
}

/// The parameter an outlined body reads in place of `operand`, at the operand's own span.
fn parameter(index: usize, operand: &HirExpr) -> HirExpr {
    HirExpr::new(
        HirExprKind::Variable(parameter_name(index)),
        operand.ty.clone(),
        operand.span,
    )
}

/// `expr` taken out of its slot, leaving a unit literal until the slot is refilled.
fn placeholder(expr: &mut HirExpr) -> HirExpr {
    std::mem::replace(expr, unit(expr.span))
}

fn unit(span: Span) -> HirExpr {
    HirExpr::new(
        HirExprKind::TupleLiteral { elements: vec![] },
        HirType::Void,
        span,
    )
}
