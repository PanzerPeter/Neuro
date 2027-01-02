//! Calls in a `@grad` body: a user function or a function value chained to its own
//! derivative or inlined onto the tape,
//! a call folded at compile time, and the short-circuit operators.

use std::collections::HashMap;

use ast_types::BinaryOp;
use neuro_hir::{HirCapture, HirExpr, HirExprKind, HirParam, HirStmt, HirTensorApply, HirType};
use shared_types::Span;

use crate::LoweringError;
use crate::autodiff::METHOD_SEPARATOR;
use crate::autodiff::callee::{self, passed_type};
use crate::autodiff::emit;
use crate::autodiff::{RECEIVER, is_reverse_name};

use super::borrows::{UNKNOWN_BORROW, is_borrow, is_mutable_borrow};
use super::leaf::{clone_call, is_copied_field, is_place_type, place_of, receiver_path};
use super::positions::{integer_leaf, is_float_valued, is_scalar};
use super::sequences::values_of;
use super::views::slice_parts;
use super::{
    CLONE_METHOD, ChainedCall, GPU_CALL, Lambda, Leaf, Linearizer, Op, RUN_TIME_TARGET, Rerun,
    Traversal,
};

/// What a recursive call passing a struct that holds a `wrt:` field is refused as. Such a
/// call is inlined, so that the field's reads inside it are the field's own borrow, and
/// inlining cannot unfold recursion.
const RECURSION_THROUGH_WRT: &str =
    "a recursive call passing a struct that holds a `wrt:` field; pass the field's tensor instead";

/// What a `grad` in a body a derivative goes through is refused as.
const NESTED_GRAD: &str = "a `grad` inside a function a derivative goes through; the second derivative is what `@grad(order: 2)` returns";

/// The builtins that stop the program, `assert` only when its condition is false.
const FAILURES: [&str; 3] = ["panic", "unreachable", ASSERT];
const ASSERT: &str = "assert";

/// The method borrowing part of a sequence or a string, whose argument is a range.
pub(super) const SLICE_METHOD: &str = "slice";

/// The prelude-private steps of a walk over a map: how many slots there are, whether a
/// hashed one holds an entry, and a borrow of its key or value.
pub(super) const SLOT_COUNT: &str = "__slot_count";
pub(super) const SLOT_LIVE: &str = "__slot_live";
pub(super) const KEY_AT: &str = "__key_at";
pub(super) const VALUE_AT: &str = "__value_at";

/// A generated closure's element parameters, `__ad_element0` and `__ad_element1`.
const ELEMENT_PREFIX: &str = "__ad_element";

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
        if let HirExprKind::Variable(name) | HirExprKind::FieldAccess { field: name, .. } =
            &callee.kind
            && is_reverse_name(name)
        {
            return Err(self.refuse(NESTED_GRAD, span));
        }
        let target = match &callee.kind {
            HirExprKind::Variable(name)
                if FAILURES.contains(&name.as_str())
                    && self.functions.callee(name).is_none()
                    && self.local(name).is_none()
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
                if self.functions.marks.no_grad.contains(&key) {
                    let args: Vec<&HirExpr> = args.iter().collect();
                    return self.constant_call(&key, callee.clone(), &args, span);
                }
                let args: Vec<&HirExpr> = args.iter().collect();
                return self.passed(&key, Vec::new(), &args, span);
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
                if self.local(name).is_some() || self.params.contains_key(name));
            if bound {
                return Err(self.refuse(RUN_TIME_TARGET, span));
            }
            return Err(self.refuse("a call to a builtin or a method", span));
        };
        if self.functions.marks.no_grad.contains(&target) {
            let args: Vec<&HirExpr> = args.iter().collect();
            let callee = HirExpr::new(HirExprKind::Variable(target.clone()), ty, span);
            return self.constant_call(&target, callee, &args, span);
        }
        let args: Vec<&HirExpr> = args.iter().collect();
        self.passed(&target, captures, &args, span)
    }

    /// A call of `target` on `args`.
    fn passed(
        &mut self,
        target: &str,
        captures: Vec<(String, Leaf)>,
        args: &[&HirExpr],
        span: Span,
    ) -> Result<Leaf, LoweringError> {
        let params: Vec<HirType> = self
            .functions
            .callee(target)
            .map(|callee| callee.params.iter().map(|param| param.ty.clone()).collect())
            .unwrap_or_default();
        let leaves = self.arguments(&params, args)?;
        self.chain(target, captures, leaves, span)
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
        if self.functions.marks.no_grad.contains(&key) {
            // Called by its path, where the receiver is the first argument.
            let path = HirExprKind::Path {
                type_name: owner.cloned().unwrap_or_default(),
                member: method.to_string(),
            };
            let ty = self.functions.callee(&key).map(|callee| HirType::Function {
                params: callee.params.iter().map(|param| param.ty.clone()).collect(),
                ret: Box::new(callee.return_type.clone()),
            });
            let callee = HirExpr::new(path, ty.unwrap_or(HirType::Void), span);
            let args: Vec<&HirExpr> = std::iter::once(object).chain(args).collect();
            return self.constant_call(&key, callee, &args, span);
        }
        let args: Vec<&HirExpr> = std::iter::once(object).chain(args).collect();
        self.passed(&key, Vec::new(), &args, span)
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
        if let Some((_, _, length)) = slice_parts(value) {
            return Ok(length.clone());
        }
        let value = &self.settled(value, span)?;
        if let HirType::Array { size, .. } = value.value_ty() {
            return Ok(integer_leaf(*size as i128, &HirType::U64, span));
        }
        if let Some(values) = values_of(value) {
            let count = emit::extent(values, 0, span);
            return Ok(self.push(&HirType::U64, span, Op::Constant(count)));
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
        if self.is_borrowed(object)
            && let Some(borrow) = self.lend(object)?
        {
            let value = self.through(&borrow, span, &|this, place| {
                this.builtin_method(place, method, args, expr).map(Some)
            })?;
            return value.ok_or_else(|| self.malformed("a method call has no value"));
        }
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
            let args: Vec<&HirExpr> = args.iter().collect();
            return self.passed(&target, captures, &args, span);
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
        let counted = matches!(receiver.value_ty(), HirType::Array { .. });
        let sliced = slice_parts(&receiver).is_some();
        if (counted || sliced || values_of(&receiver).is_some()) && method == "len" {
            return self.length(&receiver, span);
        }
        // The elements of a part of an array the derivative reaches are the array's own.
        if method == SLICE_METHOD
            && (sliced || self.holds_active(&receiver) || self.reaches_wrt(&receiver))
            && let [
                HirExpr {
                    kind:
                        HirExprKind::Range {
                            start,
                            end,
                            inclusive,
                        },
                    ..
                },
            ] = args
        {
            let (start, end) = (self.leaf(start)?, self.leaf(end)?);
            return self.sliced_checked(&receiver, (&start, &end), *inclusive, span);
        }
        receiver = self.solid(&receiver, span)?;
        // A sequence the body built lives nowhere until something borrows it.
        if let Leaf::Built { ty, .. } = &receiver
            && is_rebuilt(&receiver)
            && !self.holds_active(&receiver)
        {
            receiver = self.stored_whole(ty.clone(), receiver, span);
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

    /// The aggregate `built`, of type `ty`, in a binding of its own.
    fn stored_whole(&mut self, ty: HirType, built: Leaf, span: Span) -> Leaf {
        let whole = Op::Constant(emit::operand(&built, span));
        let held = self.push(&ty, span, whole);
        self.note_whole(&held, built);
        held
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
        // A generated function has no way to write a local of this one.
        if callee
            .params
            .iter()
            .any(|param| self.functions.holds_borrow(&param.ty))
        {
            return self.inline(target, captures, args, span);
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

    /// A call to the `@no_grad` function or method `target`, named by `callee`, run as written
    /// and a constant to the derivative. Its arguments are read, never consumed or written:
    /// the reverse pass reads a tape value again after the call, so a value taken by value is
    /// passed as a copy, a borrow as a shared one, and a number as it is. A call returning
    /// nothing is an entry the replay emits as a statement.
    pub(super) fn constant_call(
        &mut self,
        target: &str,
        callee: HirExpr,
        args: &[&HirExpr],
        span: Span,
    ) -> Result<Leaf, LoweringError> {
        let functions = self.functions;
        let Some(function) = functions.callee(target) else {
            return Err(self.malformed("a `@no_grad` call names no function"));
        };
        if function.params.len() != args.len() {
            return Err(self.malformed("a call whose argument count is not its callee's"));
        }
        let mut operands = Vec::with_capacity(args.len());
        for (param, arg) in function.params.iter().zip(args) {
            if matches!(param.ty, HirType::Reference { mutable: true, .. }) {
                return Err(self.refuse("an argument a `@no_grad` call borrows mutably", arg.span));
            }
            let leaf = self.leaf(arg)?;
            let mut leaf = self.solid(&leaf, arg.span)?;
            if !is_rebuilt(&leaf) {
                return Err(self.refuse(
                    "an argument a `@no_grad` call takes that holds an enum or a function the body built, or a `&mut`",
                    arg.span,
                ));
            }
            // What the call lends back may be part of it, so it has to outlive the call.
            if let (Leaf::Built { ty, .. }, HirType::Reference { .. }, HirType::Reference { .. }) =
                (&leaf, &param.ty, function.return_type)
            {
                leaf = self.stored_whole(ty.clone(), leaf, arg.span);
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
                // A struct the body built is a fresh literal already.
                _ if matches!(leaf, Leaf::Built { .. }) => read,
                other => match functions.copied(read, other)? {
                    Some(copy) => copy,
                    None => {
                        return Err(self.refuse(
                            "an argument a `@no_grad` call takes by value that the derivative cannot copy (a function value, or a type with a `Drop` impl and no `Clone`); pass it by reference",
                            arg.span,
                        ));
                    }
                },
            };
            operands.push(operand);
        }
        let call = HirExprKind::Call {
            callee: Box::new(callee),
            args: operands,
        };
        let call = HirExpr::new(call, function.return_type.clone(), span);
        Ok(self.push(function.return_type, span, Op::Constant(call)))
    }

    /// The body of the function or closure `target` run at the call on `args`. Its names are
    /// its own; the caller's bindings stay in reach of the `&mut`s it was passed. A closure's
    /// `captures` are bound beside its parameters.
    // ponytail: every call site gets its own copy of the callee's tape and recursion is
    // refused; kept for a call `chain` cannot pass, until those are chained too.
    pub(super) fn inline(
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
        if self.inlining.contains(&callee.name) {
            return Err(self.refuse("a recursive call", span));
        }
        let valued = *callee.return_type != HirType::Void;
        let writes = callee
            .params
            .iter()
            .any(|param| self.functions.holds_borrow(&param.ty));
        if !valued && !writes {
            return Err(self.refuse("a call to a function that returns nothing", span));
        }
        if callee.params.len() != args.len() || callee.captures.len() != captures.len() {
            return Err(self.malformed("a call whose argument count is not its callee's"));
        }
        let mut params: HashMap<String, Leaf> = captures.into_iter().collect();
        for (param, arg) in callee.params.iter().zip(args) {
            if is_mutable_borrow(&param.ty) && !is_borrow(&arg) {
                return Err(self.refuse(UNKNOWN_BORROW, span));
            }
            let _ = params.insert(param.name.clone(), arg);
        }
        let before = self.aliases.clone();
        let names = std::mem::take(&mut self.names);
        let params = std::mem::replace(&mut self.params, params);
        let scopes = std::mem::take(&mut self.scopes);
        self.inlining.push(callee.name);
        let outer = std::mem::take(&mut self.nodes);
        let value = self.body_value(callee.body, valued);
        let nodes = std::mem::replace(&mut self.nodes, outer);
        let _ = self.inlining.pop();
        self.names = names;
        self.params = params;
        self.scopes = scopes;
        let value = value?;
        if valued && value.is_none() {
            return Err(self.malformed("a call whose callee returns no value"));
        }
        let value = value.unwrap_or(Leaf::Unset);
        if self.rerun == Rerun::Nothing || !self.functions.marks.checkpoint.contains(target) {
            self.nodes.extend(nodes);
            return Ok(value);
        }
        // What the body wrote leaves the block that is run again as its result does.
        let mut written: Vec<String> = before
            .iter()
            .filter(|(key, held)| self.aliases.get(*key) != Some(held))
            .map(|(key, _)| key.clone())
            .collect();
        written.sort();
        let mut values = vec![value];
        values.extend(
            written
                .iter()
                .filter_map(|key| self.aliases.get(key).cloned()),
        );
        let mut values = self.checkpointed(nodes, values, span)?;
        let value = values.remove(0);
        self.aliases.extend(written.into_iter().zip(values));
        Ok(value)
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
    /// traversal with a rule of its own ([`Self::traversal`]). A `.reduce`, whose steps each
    /// read the last, and a `.map` or `.zip` that rule cannot take, is a loop
    /// ([`Self::walk`]).
    pub(super) fn traverse(
        &mut self,
        kind: HirTensorApply,
        receiver: &HirExpr,
        operand: Option<&HirExpr>,
        callee: &HirExpr,
        expr: &HirExpr,
    ) -> Result<Leaf, LoweringError> {
        let function = self.leaf(callee)?;
        let Leaf::Function {
            target, captures, ..
        } = &function
        else {
            return Err(self.refuse(RUN_TIME_TARGET, expr.span));
        };
        let object = self.leaf(receiver)?;
        let operand = operand.map(|operand| self.leaf(operand)).transpose()?;
        if kind != HirTensorApply::Reduce
            && let Some(value) =
                self.traversal(kind, target, captures, &object, operand.as_ref(), expr)?
        {
            return Ok(value);
        }
        self.walk(kind, function, object, operand, expr)
    }

    /// `.map(f)` or `.zip(other, f)` as one traversal of a generated closure calling `f`'s
    /// forward function. The reverse pass is one loop calling `f`'s joint function once per
    /// element for every active input ([`super::Traversal`]). `None` when a capture cannot be
    /// passed (a function value, an aggregate the body built) or is a struct holding a `wrt:`
    /// field (its partial would be lost), or `f` returns what no call can chain. A
    /// `@no_grad` `f` is called itself, since it has no derivative and its body may be past
    /// this transform.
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
            if self.reaches_wrt(leaf) {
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
            inputs: passed,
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
            name: calls.closure(params, result.clone(), body, held.clone(), span),
            captures: held,
            params: element_types,
            ret: result,
        };
        drop(calls);
        let op = Op::Traverse(Box::new(Traversal {
            kind,
            receiver: object.clone(),
            other: other.cloned(),
            forward,
            signature,
            captures: captures.iter().map(|(_, leaf)| leaf.clone()).collect(),
            active,
        }));
        Ok(Some(self.push(&expr.ty, span, op)))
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
pub(super) fn slice_view(read: HirExpr, ty: &HirType) -> HirExpr {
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
            !matches!(ty, HirType::Enum(_))
                && !is_borrow(leaf)
                && parts.iter().all(|(_, part)| is_rebuilt(part))
        }
        Leaf::Function { .. } | Leaf::Unset => false,
        // A `&mut` is of a binding the derivative does not have.
        Leaf::Var { .. } | Leaf::Const(_) => !is_borrow(leaf),
    }
}
