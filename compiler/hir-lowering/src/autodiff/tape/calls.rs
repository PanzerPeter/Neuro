//! Calls in a `@grad` body: a user function or a function value chained to its own
//! derivative or inlined onto the tape,
//! a call folded at compile time, and the short-circuit operators.

use std::collections::HashMap;

use ast_types::BinaryOp;
use neuro_hir::{HirCapture, HirExpr, HirExprKind, HirParam, HirStmt, HirTensorApply, HirType};
use shared_types::{Literal, Span};

use crate::LoweringError;
use crate::autodiff::callee::{self, passed_type};
use crate::autodiff::emit::{self, tensor_parts};

use super::leaf::{clone_call, is_copied_field};
use super::positions::{coordinates, is_float_valued};
use super::{
    ArmBody, GPU_CALL, Lambda, Leaf, Linearizer, MAX_UNROLLED_ELEMENTS, Op, RUN_TIME_TARGET,
    Traversal,
};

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
        span: Span,
    ) -> Result<Leaf, LoweringError> {
        let target = match &callee.kind {
            HirExprKind::Variable(_) | HirExprKind::Closure { .. } => self.leaf(callee)?,
            _ => return Err(self.refuse("a method call", span)),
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
        if self.functions.no_grad.contains(&target) {
            return self.constant_call(&target, &ty, args, span);
        }
        let mut leaves = Vec::with_capacity(args.len());
        for arg in args {
            leaves.push(self.leaf(arg)?);
        }
        self.chain(&target, captures, leaves, span)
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
        let (Some(passed), true) = (passed, callee::is_returned(callee.return_type)) else {
            return self.inline(target, captures, args, span);
        };
        let active: Vec<usize> = (0..inputs.len())
            .filter(|index| {
                self.is_active(&inputs[*index]) && is_float_valued(inputs[*index].value_ty())
            })
            .collect();
        let result = callee.return_type.clone();
        let mut calls = self.functions.calls.borrow_mut();
        let signature = callee::Signature {
            target,
            targets: &targets,
            inputs: &passed,
            result: &result,
        };
        let function = calls.forward(self.function, &signature, span);
        // ponytail: under `split` a call with k active inputs makes k reverse calls, each
        // replaying the callee; a tape that reads a tuple-valued call is the upgrade (LIM-337).
        let sets = match (active.is_empty() || !is_float_valued(&result), self.split) {
            (true, _) => Vec::new(),
            (false, false) => vec![active],
            (false, true) => active.into_iter().map(|index| vec![index]).collect(),
        };
        let derivatives = sets
            .into_iter()
            .map(|set| {
                let name = calls.reverse(self.function, &signature, &set, self.split, span);
                (name, set)
            })
            .collect();
        drop(calls);
        let op = Op::Call {
            function,
            inputs,
            derivatives,
        };
        Ok(self.push(&result, span, op))
    }

    /// A call to the `@no_grad` function `target`, run as written and a constant to the
    /// derivative. Its arguments are read, never consumed or written: the reverse pass reads
    /// a tape value again after the call, so an owned tensor is passed as a copy, a borrow
    /// as a shared one, a number as it is, and anything else is refused.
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
        if function.return_type == HirType::Void {
            return Err(self.refuse("a call to a function that returns nothing", span));
        }
        if super::visible_params(function).len() != args.len() {
            return Err(self.malformed("a call whose argument count is not its callee's"));
        }
        let mut operands = Vec::with_capacity(args.len());
        for (param, arg) in function.params.iter().zip(args) {
            let leaf = self.leaf(arg)?;
            let read = emit::operand_owned(&leaf, arg.span);
            let operand = match &param.ty {
                HirType::Tensor { .. } => clone_call(read, &param.ty),
                HirType::Reference { mutable: false, .. } if !matches!(leaf.ty(), HirType::Reference { .. }) => {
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
                other if is_copied_field(other) => read,
                _ => {
                    return Err(self.refuse(
                        "an argument a `@no_grad` call borrows mutably, or takes by value when it is neither a number nor a tensor",
                        arg.span,
                    ))
                }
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
        if *callee.return_type == HirType::Void {
            return Err(self.refuse("a call to a function that returns nothing", span));
        }
        if callee.params.len() != args.len() || callee.captures.len() != captures.len() {
            return Err(self.malformed("a call whose argument count is not its callee's"));
        }
        let mut params: HashMap<String, Leaf> = captures.into_iter().collect();
        for (param, arg) in callee.params.iter().zip(args) {
            let _ = params.insert(param.name.clone(), arg);
        }
        let aliases = std::mem::take(&mut self.aliases);
        let params = std::mem::replace(&mut self.params, params);
        let scopes = std::mem::take(&mut self.scopes);
        self.inlining.push(callee.name);
        let value = self.body_value(callee.body, callee.return_type);
        let _ = self.inlining.pop();
        self.aliases = aliases;
        self.params = params;
        self.scopes = scopes;
        value
    }

    /// A block's value: its statements in a scope of their own, then its tail.
    pub(super) fn block_value(
        &mut self,
        stmts: &[HirStmt],
        ty: &HirType,
    ) -> Result<Leaf, LoweringError> {
        let before = self.aliases.clone();
        let inner = self.scoped(&before, &mut |this: &mut Self| this.arm(stmts, Some(ty)))?;
        self.nodes.extend(inner.nodes);
        self.aliases = inner.exit;
        inner
            .value
            .ok_or_else(|| self.malformed("a block value has no tail"))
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
        if kind != HirTensorApply::Reduce
            && let Some(value) =
                self.traversal(kind, &target, &captures, &object, operand.as_ref(), expr)?
        {
            return Ok(value);
        }
        self.unrolled(kind, &target, &captures, &object, operand, expr)
    }

    /// `.map(f)` or `.zip(other, f)` as one traversal of a generated closure calling `f`'s
    /// forward function, and in the reverse pass one traversal per active input calling
    /// `f`'s reverse function for that input on every element. `None` when a capture cannot
    /// be passed (a function value, an aggregate), an active capture is a tensor (its
    /// partial per element is a whole tensor), or `f` returns what no call can chain.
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
            if self.is_active(leaf) && matches!(leaf.value_ty(), HirType::Tensor { .. }) {
                return Ok(None);
            }
            passed.push(ty);
            let Leaf::Var { name, ty } = leaf else {
                inner.push(leaf.clone());
                continue;
            };
            // An owned aggregate is borrowed, as a closure written in the body would.
            let (ty, borrowed) = match ty {
                HirType::Tensor { .. } | HirType::Struct(_) | HirType::Array { .. } => {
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
        let constant = self.functions.no_grad.contains(target) || !is_float_valued(&result);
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
            target,
            targets: &[],
            inputs: &passed,
            result: &result,
        };
        let element_types: Vec<HirType> = params.iter().map(|param| param.ty.clone()).collect();
        let mut calls = self.functions.calls.borrow_mut();
        let forward = calls.forward(self.function, &signature, span);
        let body = emit::call(&forward, &inner, None, &result, span);
        let forward = Lambda {
            name: calls.closure(params.clone(), result.clone(), body, held.clone(), span),
            captures: held.clone(),
            params: element_types.clone(),
            ret: result.clone(),
        };
        let mut derivatives = Vec::with_capacity(active.len());
        for index in active {
            let reverse = calls.reverse(self.function, &signature, &[index], self.split, span);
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
            let body = emit::call(&reverse, &inner, Some(&seed), &ty, span);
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
        let condition = self.leaf(left)?;
        let decided = Leaf::Const(HirExpr::new(
            HirExprKind::Literal(Literal::Boolean(op == BinaryOp::Or)),
            HirType::Bool,
            expr.span,
        ));
        let mut evaluate = |this: &mut Self| this.leaf(right).map(Some);
        let mut known = |_: &mut Self| Ok(Some(decided.clone()));
        let arms: [ArmBody<'_, 'f>; 2] = if op == BinaryOp::And {
            [&mut evaluate, &mut known]
        } else {
            [&mut known, &mut evaluate]
        };
        let value = self.fork(condition, Some(&expr.ty), arms, expr.span)?;
        value.ok_or_else(|| self.malformed("a short-circuit operator has no value"))
    }
}
