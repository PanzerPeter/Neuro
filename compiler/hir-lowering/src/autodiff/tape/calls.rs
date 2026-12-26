//! Calls in a `@grad` body: a user function or a function value chained to its own
//! derivative or inlined onto the tape,
//! a call folded at compile time, and the short-circuit operators.

use std::collections::HashMap;

use ast_types::BinaryOp;
use neuro_hir::{
    HirCapture, HirExpr, HirExprKind, HirFieldInit, HirParam, HirStmt, HirTensorApply, HirType,
};
use shared_types::{Literal, Span};

use crate::LoweringError;
use crate::autodiff::RECEIVER;
use crate::autodiff::callee::{self, passed_type};
use crate::autodiff::emit::{self, tensor_parts};

use super::leaf::{
    clone_call, is_aggregate, is_copied_field, is_place_type, local_root, place_of, receiver_path,
};
use super::positions::{coordinates, integer_leaf, is_float_valued, is_scalar};
use super::{
    CLONE_METHOD, ChainedCall, GPU_CALL, Lambda, Leaf, Linearizer, MAX_UNROLLED_ELEMENTS,
    METHOD_SEPARATOR, Op, RUN_TIME_TARGET, Rerun, Traversal,
};

/// What a recursive call passing a struct that holds a `wrt:` field is refused as. Such a
/// call is inlined, so that the field's reads inside it are the field's own borrow, and
/// inlining cannot unfold recursion.
const RECURSION_THROUGH_WRT: &str =
    "a recursive call passing a struct that holds a `wrt:` field; pass the field's tensor instead";

/// The builtins that stop the program, `assert` only when its condition is false.
const FAILURES: [&str; 3] = ["panic", "unreachable", ASSERT];
const ASSERT: &str = "assert";

/// The method borrowing part of a sequence or a string, whose argument is a range.
const SLICE_METHOD: &str = "slice";

/// The prelude-private steps of a walk over a map: how many slots there are, whether a
/// hashed one holds an entry, and a borrow of its key or value.
pub(super) const SLOT_COUNT: &str = "__slot_count";
pub(super) const SLOT_LIVE: &str = "__slot_live";
pub(super) const KEY_AT: &str = "__key_at";
pub(super) const VALUE_AT: &str = "__value_at";

/// A generated closure's element parameters, `__ad_element0` and `__ad_element1`.
const ELEMENT_PREFIX: &str = "__ad_element";

/// A `.map` partial's parameter holding the adjoint's element.
const ADJOINT_ELEMENT: &str = "__ad_adjoint";

impl<'f> Linearizer<'f> {
    /// A call to a user function, or through a function value whose target is known here,
    /// linearized in place.
    pub(super) fn call(
        &mut self,
        callee: &HirExpr,
        args: &[HirExpr],
        expr: &HirExpr,
    ) -> Result<Leaf, LoweringError> {
        let span = expr.span;
        let target = match &callee.kind {
            HirExprKind::Variable(name)
                if FAILURES.contains(&name.as_str())
                    && self.functions.callee(name).is_none()
                    && !self.aliases.contains_key(name)
                    && !self.params.contains_key(name) =>
            {
                return self.failure(name, args, expr);
            }
            HirExprKind::Variable(_) | HirExprKind::Closure { .. } => self.leaf(callee)?,
            HirExprKind::FieldAccess { object, field } => {
                return self.method_call(object, field, args, expr);
            }
            HirExprKind::Path { type_name, member } => {
                let key = format!("{type_name}{METHOD_SEPARATOR}{member}");
                if self.functions.callee(&key).is_none() {
                    return Err(self.refuse("a call to a builtin or a method", span));
                }
                let leaves = args
                    .iter()
                    .map(|arg| self.leaf(arg))
                    .collect::<Result<Vec<_>, _>>()?;
                return self.chain(&key, Vec::new(), leaves, span);
            }
            _ => return Err(self.refuse("a call to a builtin or a method", span)),
        };
        let Leaf::Function {
            target,
            captures,
            ty,
        } = target
        else {
            // A local or a parameter of function type with no known target.
            let bound = matches!(&callee.kind, HirExprKind::Variable(name)
                if self.aliases.contains_key(name) || self.params.contains_key(name));
            if bound {
                return Err(self.refuse(RUN_TIME_TARGET, span));
            }
            return Err(self.refuse("a call to a builtin or a method", span));
        };
        if self.functions.marks.no_grad.contains(&target) {
            return self.constant_call(&target, &ty, args, span);
        }
        let mut leaves = Vec::with_capacity(args.len());
        for arg in args {
            leaves.push(self.leaf(arg)?);
        }
        self.chain(&target, captures, leaves, span)
    }

    /// `object.method(args)` on a struct, enum or newtype receiver: the method of the
    /// receiver's type, called with the receiver as its first argument. The derived
    /// `.clone()` of a struct is the receiver itself, since no tape value is ever written.
    fn method_call(
        &mut self,
        object: &HirExpr,
        method: &str,
        args: &[HirExpr],
        expr: &HirExpr,
    ) -> Result<Leaf, LoweringError> {
        let span = expr.span;
        let owner = match object.ty.referent() {
            HirType::Struct(name) | HirType::Enum(name) | HirType::Newtype { name, .. } => {
                Some(name)
            }
            _ => None,
        };
        let key = owner.map(|name| format!("{name}{METHOD_SEPARATOR}{method}"));
        let Some(key) = key.filter(|key| self.functions.callee(key).is_some()) else {
            if method == CLONE_METHOD
                && args.is_empty()
                && matches!(object.ty.referent(), HirType::Struct(_))
            {
                return self.leaf(object);
            }
            return self.builtin_method(object, method, args, expr);
        };
        let receiver = self.leaf(object)?;
        let mut leaves = Vec::with_capacity(args.len() + 1);
        leaves.push(receiver);
        for arg in args {
            leaves.push(self.leaf(arg)?);
        }
        if self.writes_receiver(&key, object) {
            let (value, receiver) = self.inline_body(&key, Vec::new(), leaves, true, span)?;
            if let Some(receiver) = receiver {
                self.write(object, receiver, span)?;
            }
            return Ok(value);
        }
        self.chain(&key, Vec::new(), leaves, span)
    }

    /// Whether the method `key` takes `&mut self` and `object` is a local aggregate of the
    /// body. Its body then runs on the binding's value, and what it leaves there is written
    /// back, since the borrow is exclusive for the call. Any other receiver belongs to the
    /// caller, and a write to it is refused where it is made.
    fn writes_receiver(&self, key: &str, object: &HirExpr) -> bool {
        let mutable = self
            .functions
            .callee(key)
            .and_then(|callee| callee.params.first())
            .is_some_and(|param| {
                param.name == RECEIVER
                    && matches!(param.ty, HirType::Reference { mutable: true, .. })
            });
        mutable
            && is_aggregate(object.ty.referent())
            && local_root(object).is_some_and(|name| self.aliases.contains_key(name))
    }

    /// A call that stops the program: `panic`, `unreachable`, or an `assert` that fails. It
    /// runs where the primal runs it, and what follows a panic belongs to no path.
    fn failure(
        &mut self,
        name: &str,
        args: &[HirExpr],
        expr: &HirExpr,
    ) -> Result<Leaf, LoweringError> {
        let span = expr.span;
        let mut operands = Vec::with_capacity(args.len());
        for arg in args {
            let leaf = self.leaf(arg)?;
            operands.push(emit::operand(&leaf, arg.span));
        }
        let HirExprKind::Call { callee, .. } = &expr.kind else {
            return Err(self.malformed("a panic that is not a call"));
        };
        let kind = HirExprKind::Call {
            callee: callee.clone(),
            args: operands,
        };
        let call = HirExpr::new(kind, HirType::Void, span);
        let _ = self.push(&HirType::Void, span, Op::Constant(call));
        if name != ASSERT {
            self.leave(0, false, span);
        }
        Ok(Leaf::Unset)
    }

    /// The number of elements of the sequence, or bytes of the string, `value` stands for.
    pub(super) fn length(&mut self, value: &Leaf, span: Span) -> Result<Leaf, LoweringError> {
        if let HirType::Array { size, .. } = value.value_ty() {
            return Ok(integer_leaf(*size as i128, &HirType::U64, span));
        }
        let Some(place) = place_of(value, span) else {
            return Err(self.malformed("the length of a value with no place"));
        };
        let call = builtin_call(place, "len", Vec::new(), &HirType::U64, span);
        Ok(self.push(&HirType::U64, span, Op::Constant(call)))
    }

    /// `object.method(args)` for a method the compiler provides, or a call of the function
    /// the field `method` holds. A builtin is run as written, and only one that changes
    /// nothing and gives a value with no derivative: on a number, `bool` or `char` receiver
    /// any that gives such a value, on a sequence or a string those that only read it.
    fn builtin_method(
        &mut self,
        object: &HirExpr,
        method: &str,
        args: &[HirExpr],
        expr: &HirExpr,
    ) -> Result<Leaf, LoweringError> {
        let span = expr.span;
        let mut receiver = self.leaf(object)?;
        if let Leaf::Built { parts, .. } = &receiver
            && let Some((
                _,
                Leaf::Function {
                    target, captures, ..
                },
            )) = parts.iter().find(|(name, _)| name == method)
        {
            let (target, captures) = (target.clone(), captures.clone());
            let mut leaves = Vec::with_capacity(args.len());
            for arg in args {
                leaves.push(self.leaf(arg)?);
            }
            return self.chain(&target, captures, leaves, span);
        }
        // Part of a sequence, string or map of the caller's, borrowed where it lives.
        let view = [SLICE_METHOD, KEY_AT, VALUE_AT].contains(&method)
            && matches!(expr.ty, HirType::Reference { .. });
        let constant = view || (is_scalar(&expr.ty) && !is_float_valued(&expr.ty));
        let reads = match receiver.value_ty() {
            HirType::Array { .. } | HirType::Slice(_) | HirType::Collection { .. } => {
                view || ["len", "is_empty", SLOT_COUNT, SLOT_LIVE].contains(&method)
            }
            HirType::String => true,
            ty => is_copied_field(ty),
        };
        if !(constant && reads) {
            return Err(self.refuse("a call to a builtin method", span));
        }
        if let (HirType::Array { .. }, "len") = (receiver.value_ty(), method) {
            return self.length(&receiver, span);
        }
        // A sequence the body built lives nowhere until something borrows it.
        if let Leaf::Built { ty, .. } = &receiver
            && is_rebuilt(&receiver)
            && !self.holds_active(&receiver)
        {
            let whole = Op::Constant(emit::operand(&receiver, span));
            receiver = self.push(&ty.clone(), span, whole);
        }
        let mut operands = Vec::with_capacity(args.len());
        for arg in args {
            operands.push(match &arg.kind {
                HirExprKind::Range {
                    start,
                    end,
                    inclusive,
                } => {
                    let kind = HirExprKind::Range {
                        start: Box::new(self.copied_operand(start)?),
                        end: Box::new(self.copied_operand(end)?),
                        inclusive: *inclusive,
                    };
                    HirExpr::new(kind, arg.ty.clone(), arg.span)
                }
                _ => self.copied_operand(arg)?,
            });
        }
        let Some(place) = place_of(&receiver, span) else {
            return Err(self.refuse("a call to a builtin method", span));
        };
        let call = builtin_call(place, method, operands, &expr.ty, span);
        Ok(self.push(&expr.ty, span, Op::Constant(call)))
    }

    /// Whether a derivative reaches any part of `leaf`.
    pub(super) fn holds_active(&self, leaf: &Leaf) -> bool {
        match leaf {
            Leaf::Built { parts, .. } => parts.iter().any(|(_, part)| self.holds_active(part)),
            _ => self.is_active(leaf),
        }
    }

    /// `arg` as an operand of a builtin run as written: a number, `bool` or `char`.
    fn copied_operand(&mut self, arg: &HirExpr) -> Result<HirExpr, LoweringError> {
        let leaf = self.leaf(arg)?;
        if !is_copied_field(leaf.ty()) {
            return Err(self.refuse("a call to a builtin method", arg.span));
        }
        Ok(emit::operand(&leaf, arg.span))
    }

    /// A call of `target` on `args` chained to the callee's own derivative: the forward
    /// pass calls its generated forward function, the reverse pass its reverse function for
    /// the inputs active here. A function value argument specializes the pair on its target.
    /// A call this cannot pass its inputs to (an aggregate taken by value, a capture holding a
    /// function value) or whose result is not a number or a tensor is inlined.
    fn chain(
        &mut self,
        target: &str,
        captures: Vec<(String, Leaf)>,
        args: Vec<Leaf>,
        span: Span,
    ) -> Result<Leaf, LoweringError> {
        let Some(callee) = self.functions.callee(target) else {
            return Err(self.malformed("a function value names no function"));
        };
        if self
            .functions
            .function(target)
            .is_some_and(|function| function.target.has_gpu_body())
        {
            return Err(self.refuse(GPU_CALL, span));
        }
        if callee.params.len() != args.len() || callee.captures.len() != captures.len() {
            return Err(self.malformed("a call whose argument count is not its callee's"));
        }
        // A function value is not passed: the generated pair is specialized on its target,
        // and its captures are passed after the callee's own.
        let mut inputs = Vec::with_capacity(args.len() + captures.len());
        let mut targets = Vec::new();
        for (param, arg) in args.iter().enumerate() {
            match arg {
                Leaf::Function {
                    target, captures, ..
                } => targets.push((param, target.clone(), captures.clone())),
                _ => inputs.push(arg.clone()),
            }
        }
        inputs.extend(captures.iter().map(|(_, leaf)| leaf.clone()));
        for (_, _, captured) in &targets {
            inputs.extend(captured.iter().map(|(_, leaf)| leaf.clone()));
        }
        let targets: Vec<callee::Target> = targets
            .into_iter()
            .map(|(param, target, captured)| callee::Target {
                param,
                target,
                captures: captured.into_iter().map(|(name, _)| name).collect(),
            })
            .collect();
        let passed: Option<Vec<HirType>> = inputs.iter().map(passed_type).collect();
        let reaches_wrt = inputs.iter().any(|input| self.reaches_wrt(input));
        if reaches_wrt && self.inlining.contains(&target) {
            return Err(self.refuse(RECURSION_THROUGH_WRT, span));
        }
        let (Some(passed), true, false) =
            (passed, callee::is_returned(callee.return_type), reaches_wrt)
        else {
            return self.inline(target, captures, args, span);
        };
        let active: Vec<usize> = (0..inputs.len())
            .filter(|index| {
                self.is_active(&inputs[*index]) && is_float_valued(inputs[*index].value_ty())
            })
            .collect();
        let result = callee.return_type.clone();
        let differentiable = match &result {
            HirType::Tuple(elements) => elements.iter().any(is_float_valued),
            ty => is_float_valued(ty),
        };
        let call = Op::Call(Box::new(ChainedCall {
            signature: callee::Signature {
                target: target.to_string(),
                targets,
                inputs: passed,
                result: result.clone(),
            },
            inputs,
            active: if differentiable { active } else { Vec::new() },
        }));
        let value = self.push(&result, span, call);
        let HirType::Tuple(elements) = &result else {
            return Ok(value);
        };
        let mut parts = Vec::with_capacity(elements.len());
        for (index, ty) in elements.iter().enumerate() {
            let of = value.clone();
            let part = self.push(ty, span, Op::Part { of, index });
            parts.push((index.to_string(), part));
        }
        Ok(Leaf::Built { parts, ty: result })
    }

    /// Whether `input` is a struct or array holding a `wrt:` field: the receiver, or a place
    /// under it on a listed path. A generated function would take it as a constant, so a
    /// call passing it is inlined, where every read of the field is the field's own borrow.
    pub(super) fn reaches_wrt(&self, input: &Leaf) -> bool {
        if self.wrt.is_empty() {
            return false;
        }
        match input {
            Leaf::Var { name, .. } => name == RECEIVER,
            Leaf::Const(place) => receiver_path(place)
                .is_some_and(|path| self.wrt.iter().any(|(listed, _)| listed.starts_with(&path))),
            Leaf::Built { .. } | Leaf::Function { .. } | Leaf::Unset => false,
        }
    }

    /// A call to the `@no_grad` function `target`, run as written and a constant to the
    /// derivative. Its arguments are read, never consumed or written: the reverse pass reads
    /// a tape value again after the call, so a value taken by value is passed as a copy, a
    /// borrow as a shared one, and a number as it is. A call returning nothing is an entry
    /// the replay emits as a statement.
    pub(super) fn constant_call(
        &mut self,
        target: &str,
        ty: &HirType,
        args: &[HirExpr],
        span: Span,
    ) -> Result<Leaf, LoweringError> {
        let Some(function) = self.functions.function(target) else {
            return Err(self.malformed("a `@no_grad` call names no function"));
        };
        if super::visible_params(function).len() != args.len() {
            return Err(self.malformed("a call whose argument count is not its callee's"));
        }
        let mut operands = Vec::with_capacity(args.len());
        for (param, arg) in function.params.iter().zip(args) {
            let leaf = self.leaf(arg)?;
            if !is_rebuilt(&leaf) {
                return Err(self.refuse(
                    "an argument a `@no_grad` call takes that holds an enum or a function the body built",
                    arg.span,
                ));
            }
            let read = emit::operand_owned(&leaf, arg.span);
            let operand = match &param.ty {
                HirType::Reference { inner, .. }
                    if matches!(**inner, HirType::Slice(_))
                        && !matches!(leaf.value_ty(), HirType::Slice(_)) =>
                {
                    slice_view(read, &param.ty)
                }
                HirType::Tensor { .. } => clone_call(read, &param.ty),
                HirType::Reference { mutable: false, .. }
                    if !matches!(leaf.ty(), HirType::Reference { .. }) =>
                {
                    HirExpr::new(
                        HirExprKind::Reference {
                            operand: Box::new(read),
                            mutable: false,
                        },
                        param.ty.clone(),
                        arg.span,
                    )
                }
                HirType::Reference { mutable: false, .. } => read,
                HirType::Reference { mutable: true, .. } => {
                    return Err(
                        self.refuse("an argument a `@no_grad` call borrows mutably", arg.span)
                    );
                }
                // A struct the body built is a fresh literal already.
                _ if matches!(leaf, Leaf::Built { .. }) => read,
                other => match self.copied(read, other) {
                    Some(copy) => copy,
                    None => {
                        return Err(self.refuse(
                            "an argument a `@no_grad` call takes by value that the derivative cannot copy (an enum, a collection, or a type with a `Drop` impl); pass it by reference",
                            arg.span,
                        ));
                    }
                },
            };
            operands.push(operand);
        }
        let callee = HirExpr::new(HirExprKind::Variable(target.to_string()), ty.clone(), span);
        let call = HirExprKind::Call {
            callee: Box::new(callee),
            args: operands,
        };
        let call = HirExpr::new(call, function.return_type.clone(), span);
        Ok(self.push(&function.return_type, span, Op::Constant(call)))
    }

    /// A copy of the value `read` of type `ty`, field by field: the derivative reads its
    /// arguments again after a call that takes one by value, so the call is given a copy.
    /// `None` for a value the derivative cannot copy: an enum, a collection, or a type
    /// whose `Drop` impl a copy would run twice.
    fn copied(&self, read: HirExpr, ty: &HirType) -> Option<HirExpr> {
        let span = read.span;
        let part = |kind: HirExprKind, ty: &HirType| HirExpr::new(kind, ty.clone(), span);
        let kind = match ty {
            _ if is_copied_field(ty) => return Some(read),
            HirType::Tensor { .. } | HirType::String => return Some(clone_call(read, ty)),
            HirType::Struct(name) if !self.functions.dropped.contains(name.as_str()) => {
                let declared = self.functions.structs.get(name.as_str())?;
                let mut fields = Vec::with_capacity(declared.fields.len());
                for field in &declared.fields {
                    let access = HirExprKind::FieldAccess {
                        object: Box::new(read.clone()),
                        field: field.name.clone(),
                    };
                    fields.push(HirFieldInit {
                        name: field.name.clone(),
                        value: Box::new(self.copied(part(access, &field.ty), &field.ty)?),
                        span,
                    });
                }
                HirExprKind::StructLiteral {
                    name: name.clone(),
                    fields,
                    base: None,
                }
            }
            HirType::Array { element, size } => {
                let mut elements = Vec::with_capacity(*size);
                for index in 0..*size {
                    let position = HirExprKind::Literal(Literal::Integer(index as i128, None));
                    let access = HirExprKind::Index {
                        object: Box::new(read.clone()),
                        index: Box::new(part(position, &HirType::U64)),
                    };
                    elements.push(self.copied(part(access, element), element)?);
                }
                HirExprKind::ArrayLiteral { elements }
            }
            _ => return None,
        };
        Some(part(kind, ty))
    }

    /// The body of the function or closure `target` run at the call on `args`, under
    /// empty aliases and scopes so nothing of the caller leaks in or out. A closure's
    /// `captures` are bound beside its parameters.
    // ponytail: every call site gets its own copy of the callee's tape and recursion is
    // refused; kept for traversals and for a call `chain` cannot pass, until those are
    // chained too.
    pub(super) fn inline(
        &mut self,
        target: &str,
        captures: Vec<(String, Leaf)>,
        args: Vec<Leaf>,
        span: Span,
    ) -> Result<Leaf, LoweringError> {
        self.inline_body(target, captures, args, false, span)
            .map(|(value, _)| value)
    }

    /// [`Self::inline`]. With `writes`, the body may write its first parameter, and what it
    /// leaves there is given back beside the result.
    fn inline_body(
        &mut self,
        target: &str,
        captures: Vec<(String, Leaf)>,
        args: Vec<Leaf>,
        writes: bool,
        span: Span,
    ) -> Result<(Leaf, Option<Leaf>), LoweringError> {
        let Some(callee) = self.functions.callee(target) else {
            return Err(self.malformed("a function value names no function"));
        };
        if self
            .functions
            .function(target)
            .is_some_and(|function| function.target.has_gpu_body())
        {
            return Err(self.refuse(GPU_CALL, span));
        }
        if self.inlining.contains(&callee.name) {
            return Err(self.refuse("a recursive call", span));
        }
        let valued = *callee.return_type != HirType::Void;
        if !valued && !writes {
            return Err(self.refuse("a call to a function that returns nothing", span));
        }
        if callee.params.len() != args.len() || callee.captures.len() != captures.len() {
            return Err(self.malformed("a call whose argument count is not its callee's"));
        }
        let mut params: HashMap<String, Leaf> = captures.into_iter().collect();
        for (param, arg) in callee.params.iter().zip(args) {
            let _ = params.insert(param.name.clone(), arg);
        }
        let mut written = HashMap::new();
        let receiver = callee.params.first().filter(|_| writes);
        if let Some(receiver) = receiver
            && let Some(value) = params.remove(&receiver.name)
        {
            let _ = written.insert(receiver.name.clone(), value);
        }
        let aliases = std::mem::replace(&mut self.aliases, written);
        let params = std::mem::replace(&mut self.params, params);
        let scopes = std::mem::take(&mut self.scopes);
        self.inlining.push(callee.name);
        let outer = std::mem::take(&mut self.nodes);
        let value = self.body_value(callee.body, valued);
        let nodes = std::mem::replace(&mut self.nodes, outer);
        let _ = self.inlining.pop();
        let mut left = std::mem::replace(&mut self.aliases, aliases);
        self.params = params;
        self.scopes = scopes;
        let value = value?;
        if valued && value.is_none() {
            return Err(self.malformed("a call whose callee returns no value"));
        }
        let receiver = receiver.and_then(|receiver| left.remove(&receiver.name));
        let value = value.unwrap_or(Leaf::Unset);
        if self.rerun == Rerun::Nothing || !self.functions.marks.checkpoint.contains(target) {
            self.nodes.extend(nodes);
            return Ok((value, receiver));
        }
        let written = receiver.is_some();
        let left = [value, receiver.unwrap_or(Leaf::Unset)];
        let [value, receiver] = self.checkpointed(nodes, left, span)?;
        Ok((value, written.then_some(receiver)))
    }

    /// A block: its statements in a scope of their own, then its tail when it is `valued`.
    pub(super) fn block_value(
        &mut self,
        stmts: &[HirStmt],
        valued: bool,
    ) -> Result<Option<Leaf>, LoweringError> {
        let before = self.aliases.clone();
        let inner = self.scoped(&before, &mut |this: &mut Self| this.arm(stmts, valued))?;
        self.nodes.extend(inner.nodes);
        self.aliases = inner.exit;
        if let Some(HirStmt::Expr(HirExpr { span, .. })) = stmts.last() {
            self.guard(*span);
        } else if let Some(stmt) = stmts.last() {
            self.guard(super::positions::stmt_span(stmt));
        }
        Ok(inner.value)
    }

    /// `.map(f)`, `.zip(other, f)` or `.reduce(init, f)`. A `.map` or `.zip` is one
    /// traversal with a rule of its own ([`Self::traversal`]); a `.reduce`, and a `.map` or
    /// `.zip` that rule cannot take, is unrolled ([`Self::unrolled`]).
    pub(super) fn traverse(
        &mut self,
        kind: HirTensorApply,
        receiver: &HirExpr,
        operand: Option<&HirExpr>,
        callee: &HirExpr,
        expr: &HirExpr,
    ) -> Result<Leaf, LoweringError> {
        let Leaf::Function {
            target, captures, ..
        } = self.leaf(callee)?
        else {
            return Err(self.refuse(RUN_TIME_TARGET, expr.span));
        };
        let object = self.leaf(receiver)?;
        let operand = operand.map(|operand| self.leaf(operand)).transpose()?;
        if kind == HirTensorApply::Reduce && self.functions.marks.no_grad.contains(&target) {
            return self.constant_fold(&target, &object, operand.as_ref(), expr);
        }
        if kind != HirTensorApply::Reduce
            && let Some(value) =
                self.traversal(kind, &target, &captures, &object, operand.as_ref(), expr)?
        {
            return Ok(value);
        }
        self.unrolled(kind, &target, &captures, &object, operand, expr)
    }

    /// `.reduce(init, f)` of a `@no_grad` function, run as written and a constant to the
    /// derivative, as a call of one is.
    fn constant_fold(
        &mut self,
        target: &str,
        object: &Leaf,
        init: Option<&Leaf>,
        expr: &HirExpr,
    ) -> Result<Leaf, LoweringError> {
        let span = expr.span;
        let Some(callee) = self.functions.callee(target) else {
            return Err(self.malformed("a function value names no function"));
        };
        let elements: Vec<Leaf> = callee
            .params
            .iter()
            .enumerate()
            .map(|(index, param)| Leaf::Var {
                name: format!("{ELEMENT_PREFIX}{index}"),
                ty: param.ty.clone(),
            })
            .collect();
        let params: Vec<HirParam> = elements
            .iter()
            .filter_map(|leaf| {
                Some(HirParam {
                    name: leaf.var_name()?.to_string(),
                    ty: leaf.ty().clone(),
                    span,
                })
            })
            .collect();
        let ret = callee.return_type.clone();
        let body = emit::call(target, &elements, Vec::new(), &ret, span);
        let types = params.iter().map(|param| param.ty.clone()).collect();
        let mut calls = self.functions.calls.borrow_mut();
        let lambda = Lambda {
            name: calls.closure(params, ret.clone(), body, Vec::new(), span),
            captures: Vec::new(),
            params: types,
            ret,
        };
        drop(calls);
        let kind = HirTensorApply::Reduce;
        let fold = emit::traversal(kind, object, init, &lambda, &expr.ty, span);
        Ok(self.push(&expr.ty, span, Op::Constant(fold)))
    }

    /// `.map(f)` or `.zip(other, f)` as one traversal of a generated closure calling `f`'s
    /// forward function, and in the reverse pass one traversal per active input calling
    /// `f`'s reverse function for that input on every element. `None` when a capture cannot
    /// be passed (a function value, an aggregate), an active capture is a tensor (its
    /// partial per element is a whole tensor) or a struct holding a `wrt:` field (its
    /// partial would be lost), or `f` returns what no call can chain. A `@no_grad` `f` is
    /// called itself, since it has no derivative and its body may be past this transform.
    fn traversal(
        &mut self,
        kind: HirTensorApply,
        target: &str,
        captures: &[(String, Leaf)],
        object: &Leaf,
        other: Option<&Leaf>,
        expr: &HirExpr,
    ) -> Result<Option<Leaf>, LoweringError> {
        let span = expr.span;
        let Some(callee) = self.functions.callee(target) else {
            return Err(self.malformed("a function value names no function"));
        };
        if self
            .functions
            .function(target)
            .is_some_and(|function| function.target.has_gpu_body())
        {
            return Err(self.refuse(GPU_CALL, span));
        }
        let elements: Vec<&Leaf> = std::iter::once(object).chain(other).collect();
        if callee.params.len() != elements.len() || callee.captures.len() != captures.len() {
            return Err(self.malformed("a traversal whose function takes other arguments"));
        }
        let result = callee.return_type.clone();
        if !callee::is_returned(&result) {
            return Ok(None);
        }
        // Inside the closures: the elements as parameters, then the callee's captures, each
        // a tape value the closure captures by its tape name.
        let mut inner = Vec::with_capacity(elements.len() + captures.len());
        let mut passed = Vec::with_capacity(inner.capacity());
        let mut params = Vec::with_capacity(elements.len() + 1);
        for (index, leaf) in elements.iter().enumerate() {
            let HirType::Tensor { element, .. } = leaf.value_ty() else {
                return Err(self.malformed("a traversal over a non-tensor"));
            };
            let name = format!("{ELEMENT_PREFIX}{index}");
            inner.push(Leaf::Var {
                name: name.clone(),
                ty: (**element).clone(),
            });
            passed.push((**element).clone());
            params.push(HirParam {
                name,
                ty: (**element).clone(),
                span,
            });
        }
        let mut held: Vec<HirCapture> = Vec::new();
        for (_, leaf) in captures {
            let Some(ty) = passed_type(leaf) else {
                return Ok(None);
            };
            let active_tensor =
                self.is_active(leaf) && matches!(leaf.value_ty(), HirType::Tensor { .. });
            if active_tensor || self.reaches_wrt(leaf) {
                return Ok(None);
            }
            passed.push(ty);
            // A place is rooted at a binding the closure does not capture, so the closure
            // captures a borrow of it.
            let borrowed_place = match leaf {
                Leaf::Const(place) if is_place_type(&place.ty) => {
                    Some(self.borrow_of(place.clone()))
                }
                _ => None,
            };
            let leaf = borrowed_place.as_ref().unwrap_or(leaf);
            let Leaf::Var { name, ty } = leaf else {
                inner.push(leaf.clone());
                continue;
            };
            // An owned aggregate is borrowed, as a closure written in the body would.
            let (ty, borrowed) = match ty {
                ty if is_place_type(ty) || matches!(ty, HirType::Tensor { .. }) => {
                    let reference = HirType::Reference {
                        inner: Box::new(ty.clone()),
                        mutable: true,
                    };
                    (reference, true)
                }
                _ => (ty.clone(), false),
            };
            if !held.iter().any(|capture| capture.name == *name) {
                held.push(HirCapture {
                    name: name.clone(),
                    ty: ty.clone(),
                    borrowed,
                });
            }
            inner.push(Leaf::Var {
                name: name.clone(),
                ty,
            });
        }
        let no_grad = self.functions.marks.no_grad.contains(target);
        let constant = no_grad || !is_float_valued(&result);
        let active: Vec<usize> = (0..inner.len())
            .filter(|index| {
                let leaf = match index.checked_sub(elements.len()) {
                    None => elements[*index],
                    Some(capture) => &captures[capture].1,
                };
                !constant && self.is_active(leaf) && is_float_valued(&passed[*index])
            })
            .collect();

        let signature = callee::Signature {
            target: target.to_string(),
            targets: Vec::new(),
            inputs: passed.clone(),
            result: result.clone(),
        };
        let element_types: Vec<HirType> = params.iter().map(|param| param.ty.clone()).collect();
        let mut calls = self.functions.calls.borrow_mut();
        let forward = match no_grad {
            true => target.to_string(),
            false => calls.forward(self.function, &signature, span),
        };
        let body = emit::call(&forward, &inner, Vec::new(), &result, span);
        let forward = Lambda {
            name: calls.closure(params.clone(), result.clone(), body, held.clone(), span),
            captures: held.clone(),
            params: element_types.clone(),
            ret: result.clone(),
        };
        let mut derivatives = Vec::with_capacity(active.len());
        for index in active {
            let reverse = calls.joint(self.function, &signature, &[index], false, span);
            let ty = passed[index].referent().clone();
            // A `.map`'s partial takes the adjoint element as the seed; a `.zip`'s takes a
            // unit seed, its traversal already holding two tensors, and is scaled after.
            let (params, seed) = match kind {
                HirTensorApply::Map => {
                    let seed = HirParam {
                        name: ADJOINT_ELEMENT.to_string(),
                        ty: result.clone(),
                        span,
                    };
                    let leaf = Leaf::Var {
                        name: ADJOINT_ELEMENT.to_string(),
                        ty: result.clone(),
                    };
                    let mut params = params.clone();
                    params.push(seed);
                    (params, leaf)
                }
                _ => {
                    let one = HirExpr::new(
                        HirExprKind::Literal(Literal::Float(1.0, None)),
                        result.clone(),
                        span,
                    );
                    (params.clone(), Leaf::Const(one))
                }
            };
            let seed = emit::operand_owned(&seed, span);
            let body = emit::call(&reverse, &inner, vec![seed], &ty, span);
            let types = params.iter().map(|param| param.ty.clone()).collect();
            let lambda = Lambda {
                name: calls.closure(params, ty.clone(), body, held.clone(), span),
                captures: held.clone(),
                params: types,
                ret: ty,
            };
            let leaf = match index.checked_sub(elements.len()) {
                None => elements[index].clone(),
                Some(capture) => captures[capture].1.clone(),
            };
            derivatives.push((lambda, leaf));
        }
        drop(calls);
        let op = Op::Traverse(Box::new(Traversal {
            kind,
            receiver: object.clone(),
            other: other.cloned(),
            forward,
            derivatives,
        }));
        Ok(Some(self.push(&expr.ty, span, op)))
    }

    /// A traversal unrolled: one element read per position and one inlined call of the
    /// function per element, in the row-major order the backend walks, so a `.reduce` folds
    /// in the same order and rounds the same way.
    // ponytail: unrolled per element, hence MAX_UNROLLED_ELEMENTS and a static shape; a
    // `.reduce` waits on a counted loop's checkpointed reverse pass, and a `.map` / `.zip`
    // with an active tensor capture on a partial summed over elements.
    fn unrolled(
        &mut self,
        kind: HirTensorApply,
        target: &str,
        captures: &[(String, Leaf)],
        object: &Leaf,
        operand: Option<Leaf>,
        expr: &HirExpr,
    ) -> Result<Leaf, LoweringError> {
        let span = expr.span;
        let Some((element, extents)) = tensor_parts(object.ty()) else {
            return Err(self.refuse(
                "a `.reduce` over a tensor of dynamic shape, or a `.map` / `.zip` of one whose function reads a tensor the derivative depends on",
                span,
            ));
        };
        let element = element.clone();
        let count = extents
            .iter()
            .try_fold(1usize, |count, extent| count.checked_mul(*extent))
            .filter(|count| *count <= MAX_UNROLLED_ELEMENTS);
        let Some(count) = count else {
            let construct = format!(
                "a `.reduce` over more than {MAX_UNROLLED_ELEMENTS} elements, or a `.map` / `.zip` of that many whose function reads a tensor the derivative depends on"
            );
            return Err(self.refuse(&construct, span));
        };
        let read = |this: &mut Self, object: &Leaf, element: &HirType, flat: usize| {
            let positions = coordinates(flat, &extents, span);
            let object = object.clone();
            this.push(element, span, Op::Read { object, positions })
        };

        if kind == HirTensorApply::Reduce {
            let mut acc = operand.ok_or_else(|| self.malformed("a `.reduce` with no seed"))?;
            for flat in 0..count {
                let value = read(self, object, &element, flat);
                acc = self.inline(target, captures.to_vec(), vec![acc, value], span)?;
            }
            return Ok(acc);
        }
        let other = match operand {
            Some(other) => match tensor_parts(other.ty()) {
                Some((element, _)) => Some((element.clone(), other)),
                None => return Err(self.malformed("a `.zip` over a non-tensor operand")),
            },
            None => None,
        };
        let mut results = Vec::with_capacity(count);
        for flat in 0..count {
            let mut args = vec![read(self, object, &element, flat)];
            if let Some((element, other)) = &other {
                args.push(read(self, other, element, flat));
            }
            results.push(self.inline(target, captures.to_vec(), args, span)?);
        }
        Ok(self.push(&expr.ty, span, Op::Literal(results)))
    }

    /// `a && b` is `if a { b } else { false }` and `a || b` is `if a { true } else { b }`,
    /// so the right operand runs only when the primal would run it.
    pub(super) fn short_circuit(
        &mut self,
        op: BinaryOp,
        left: &HirExpr,
        right: &HirExpr,
        expr: &HirExpr,
    ) -> Result<Leaf, LoweringError> {
        let first = self.leaf(left)?;
        let mut second = |this: &mut Self| this.leaf(right);
        match op {
            BinaryOp::And => self.both(first, &mut second, expr.span),
            _ => self.either(first, &mut second, expr.span),
        }
    }
}

/// `object.method(args)` as every backend spells a builtin method call.
pub(super) fn builtin_call(
    object: HirExpr,
    method: &str,
    args: Vec<HirExpr>,
    ty: &HirType,
    span: Span,
) -> HirExpr {
    let callee = HirExprKind::FieldAccess {
        object: Box::new(object),
        field: method.to_string(),
    };
    let kind = HirExprKind::Call {
        callee: Box::new(HirExpr::new(callee, ty.clone(), span)),
        args,
    };
    HirExpr::new(kind, ty.clone(), span)
}

/// The array or `Vec` at `read` as the slice borrow `ty`.
fn slice_view(read: HirExpr, ty: &HirType) -> HirExpr {
    let span = read.span;
    let borrow = match read.ty {
        HirType::Reference { .. } => read,
        _ => {
            let reference = HirType::Reference {
                inner: Box::new(read.ty.clone()),
                mutable: false,
            };
            let kind = HirExprKind::Reference {
                operand: Box::new(read),
                mutable: false,
            };
            HirExpr::new(kind, reference, span)
        }
    };
    let kind = HirExprKind::SliceCoerce {
        value: Box::new(borrow),
    };
    HirExpr::new(kind, ty.clone(), span)
}

/// Whether the derivative can write `leaf` as an expression again. A built enum's variant
/// may be known only at run time, and a function value has no storage to read.
fn is_rebuilt(leaf: &Leaf) -> bool {
    match leaf {
        Leaf::Built { parts, ty } => {
            !matches!(ty, HirType::Enum(_)) && parts.iter().all(|(_, part)| is_rebuilt(part))
        }
        Leaf::Function { .. } | Leaf::Unset => false,
        Leaf::Var { .. } | Leaf::Const(_) => true,
    }
}
