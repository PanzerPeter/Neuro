//! The adjoint of each tape operation, and the accumulation of adjoints per value.
//!
//! A value used in several places receives one contribution per use, and its adjoint is
//! their sum. Contributions are collected until the sweep reaches the value's own entry,
//! which comes after every use in reverse order, so each adjoint is summed exactly once.

use std::collections::{HashMap, HashSet};

use ast_types::{BinaryOp, UnaryOp};
use neuro_hir::{HirMathOp, HirReduceOp, HirTensorApply, HirType};

use super::emit::{Emitter, element_type, tensor_parts, tensor_type};
use super::tape::{Entry, Leaf, Op, Traversal, literal_offset};
use crate::LoweringError;

#[derive(Default)]
pub(super) struct Adjoints {
    whole: HashMap<String, Vec<Leaf>>,
    /// The value type of every target that has received a contribution.
    types: HashMap<String, HirType>,
    /// Contributions to single elements of a tensor, from element reads, by offset.
    elements: HashMap<String, Vec<(usize, Leaf)>>,
    /// How many values each contribution was handed to. An add passes its own adjoint
    /// through to both operands, and a tensor given to two owners must be copied before
    /// either can consume it.
    owners: HashMap<String, usize>,
}

impl Adjoints {
    pub(super) fn add(&mut self, target: &Leaf, contribution: Leaf) {
        let Some(name) = target.var_name() else {
            return;
        };
        self.note(target);
        if let Some(held) = contribution.var_name() {
            *self.owners.entry(held.to_string()).or_default() += 1;
        }
        self.whole
            .entry(name.to_string())
            .or_default()
            .push(contribution);
    }

    fn owners_of(&self, contribution: &Leaf) -> usize {
        contribution
            .var_name()
            .and_then(|name| self.owners.get(name).copied())
            .unwrap_or(0)
    }

    fn release(&mut self, contribution: &Leaf) {
        if let Some(count) = contribution
            .var_name()
            .and_then(|name| self.owners.get_mut(name))
        {
            *count = count.saturating_sub(1);
        }
    }

    fn note(&mut self, target: &Leaf) {
        if let Some(name) = target.var_name() {
            let _ = self
                .types
                .entry(name.to_string())
                .or_insert_with(|| target.value_ty().clone());
        }
    }

    /// Every target still holding a contribution, with its value type, in name order.
    /// After a nested sweep these are exactly the values defined outside it.
    pub(super) fn pending(&self) -> Vec<(String, HirType)> {
        let mut pending: Vec<(String, HirType)> = self
            .whole
            .keys()
            .chain(self.elements.keys())
            .filter_map(|name| Some((name.clone(), self.types.get(name)?.clone())))
            .collect();
        pending.sort_by(|a, b| a.0.cmp(&b.0));
        pending.dedup_by(|a, b| a.0 == b.0);
        pending
    }

    fn add_element(&mut self, target: &Leaf, flat: usize, contribution: Leaf) {
        self.note(target);
        let Some(target) = target.var_name() else {
            return;
        };
        self.elements
            .entry(target.to_string())
            .or_default()
            .push((flat, contribution));
    }

    /// The adjoint of `target`, a value of type `ty`, summed from its contributions and
    /// owned by `target` alone. `None` when nothing reached it: its adjoint is zero and
    /// nothing upstream of it needs visiting.
    pub(super) fn materialize(
        &mut self,
        em: &mut Emitter,
        target: &str,
        ty: &HirType,
    ) -> Result<Option<Leaf>, LoweringError> {
        let mut whole = self.whole.remove(target).unwrap_or_default();
        if let Some(elements) = self.elements.remove(target) {
            whole.push(scatter(em, &elements, ty)?);
        }
        // Whether another value still holds the lone contribution, read before this one
        // lets go of its share.
        let shared = matches!(whole.as_slice(), [only] if self.owners_of(only) > 1);
        for contribution in &whole {
            self.release(contribution);
        }
        let mut contributions = whole.into_iter();
        let Some(first) = contributions.next() else {
            return Ok(None);
        };
        let Some(second) = contributions.next() else {
            if shared && tensor_parts(ty).is_some() {
                return em.copy(&first).map(Some);
            }
            return Ok(Some(first));
        };
        let mut sum = em.binary(BinaryOp::Add, &first, &second)?;
        for next in contributions {
            sum = em.binary(BinaryOp::Add, &sum, &next)?;
        }
        Ok(Some(sum))
    }
}

/// A tensor of type `ty` holding the summed element contributions at their offsets and
/// zero everywhere else.
// ponytail: one HIR element per tensor element, so a read of a large tensor costs a
// literal its size; a scatter node would make it O(reads) if large parameters need it.
fn scatter(
    em: &mut Emitter,
    elements: &[(usize, Leaf)],
    ty: &HirType,
) -> Result<Leaf, LoweringError> {
    let (element, extents) = tensor_parts(ty).ok_or_else(|| LoweringError::Malformed {
        detail: "derivative transform: an element read of a non-tensor".to_string(),
    })?;
    let count = extents.iter().product::<usize>();
    let zero = em.float(0.0, element);
    let mut slots = Vec::with_capacity(count);
    for offset in 0..count {
        let mut here = elements.iter().filter(|(flat, _)| *flat == offset);
        let Some((_, first)) = here.next() else {
            slots.push(zero.clone());
            continue;
        };
        let mut sum = first.clone();
        for (_, next) in here {
            sum = em.binary(BinaryOp::Add, &sum, next)?;
        }
        slots.push(sum);
    }
    Ok(em.literal(&slots, ty))
}

/// Send `adjoint`, the adjoint of `entry`'s value, back to each active operand.
pub(super) fn propagate(
    em: &mut Emitter,
    entry: &Entry,
    adjoint: &Leaf,
    active: &HashSet<String>,
    adjoints: &mut Adjoints,
) -> Result<(), LoweringError> {
    let is_active = |leaf: &Leaf| leaf.var_name().is_some_and(|name| active.contains(name));
    match &entry.op {
        Op::Binary { op, left, right } => {
            binary(em, *op, [left, right], adjoint, is_active, adjoints)
        }
        Op::Unary {
            op: UnaryOp::Negate,
            operand,
        } => {
            if is_active(operand) {
                let contribution = em.negate(adjoint)?;
                adjoints.add(operand, contribution);
            }
            Ok(())
        }
        Op::Reduce { receiver, op, axis } if is_active(receiver) => {
            let contribution = reduce(em, receiver.value_ty(), *op, *axis, adjoint)?;
            adjoints.add(receiver, contribution);
            Ok(())
        }
        Op::Reduce { .. } => Ok(()),
        Op::Literal(elements) => {
            for (offset, element) in elements.iter().enumerate() {
                if is_active(element) {
                    let contribution = em.element(adjoint, offset)?;
                    adjoints.add(element, contribution);
                }
            }
            Ok(())
        }
        Op::Read { object, positions } if is_active(object) => {
            match literal_offset(object.value_ty(), positions) {
                Some(flat) => adjoints.add_element(object, flat, adjoint.clone()),
                None => {
                    let contribution = em.scatter(adjoint, positions, object.value_ty())?;
                    adjoints.add(object, contribution);
                }
            }
            Ok(())
        }
        Op::Slice {
            object,
            axes,
            sources: None,
        } if is_active(object) => {
            let contribution = em.scatter_slice(adjoint, axes, object.value_ty())?;
            adjoints.add(object, contribution);
            Ok(())
        }
        Op::Slice {
            object,
            sources: Some(sources),
            ..
        } if is_active(object) => {
            for (offset, source) in sources.iter().enumerate() {
                let element = em.element(adjoint, offset)?;
                adjoints.add_element(object, *source, element);
            }
            Ok(())
        }
        Op::ShapeCast {
            receiver,
            permutation,
        } if is_active(receiver) => {
            let (element, extents) =
                tensor_parts(receiver.value_ty()).ok_or_else(|| LoweringError::Malformed {
                    detail: "derivative transform: a shape cast of a non-tensor".to_string(),
                })?;
            // Result axis `d` came from receiver axis `permutation[d]`, so the adjoint goes
            // back through the inverse order.
            let back = permutation.as_ref().map(|order| {
                let mut inverse = vec![0; order.len()];
                for (result_axis, source_axis) in order.iter().enumerate() {
                    inverse[*source_axis] = result_axis;
                }
                inverse
            });
            let ty = tensor_type(element, &extents);
            let contribution = em.shape_cast(adjoint, ty, back)?;
            adjoints.add(receiver, contribution);
            Ok(())
        }
        Op::Convert(operand) if is_active(operand) => {
            let contribution = em.convert(adjoint, operand.value_ty());
            adjoints.add(operand, contribution);
            Ok(())
        }
        // `sign` is flat wherever it has a derivative, so it sends nothing back.
        Op::Math { op, operand, args } if is_active(operand) && *op != HirMathOp::Sign => {
            let value = Leaf::Var {
                name: entry.name.clone(),
                ty: entry.ty.clone(),
            };
            let contribution = math(em, *op, operand, args, &value, adjoint)?;
            adjoints.add(operand, contribution);
            Ok(())
        }
        Op::Einsum {
            operands,
            inputs,
            output,
            extents,
        } => {
            for (index, operand) in operands.iter().enumerate() {
                if is_active(operand) {
                    let contribution =
                        einsum(em, operands, inputs, output, extents, index, adjoint)?;
                    adjoints.add(operand, contribution);
                }
            }
            Ok(())
        }
        Op::Call {
            inputs,
            derivatives,
            ..
        } => {
            // Each call moves its seed in, so every call but the last gets a copy.
            let last = derivatives.len().saturating_sub(1);
            for (call, (derivative, active)) in derivatives.iter().enumerate() {
                let seed = match adjoint.ty() {
                    HirType::Tensor { .. } if call < last => em.copy(adjoint)?,
                    _ => adjoint.clone(),
                };
                let adjoint = &seed;
                let types: Vec<HirType> = active
                    .iter()
                    .map(|index| inputs[*index].value_ty().clone())
                    .collect();
                if let [ty] = types.as_slice() {
                    let contribution = em.call(derivative, inputs, adjoint, ty.clone());
                    adjoints.add(&inputs[active[0]], contribution);
                    continue;
                }
                let tuple = em.call(derivative, inputs, adjoint, HirType::Tuple(types.clone()));
                for (field, (index, ty)) in active.iter().zip(types).enumerate() {
                    let contribution = em.tuple_field(&tuple, field, ty);
                    adjoints.add(&inputs[*index], contribution);
                }
            }
            Ok(())
        }
        // The partial of a `.map` input already carries its adjoint element; a `.zip`'s is
        // scaled by it. A capture's adjoint sums its partials over every element.
        Op::Traverse(traversal) => {
            let Traversal {
                kind,
                receiver,
                other,
                derivatives,
                ..
            } = &**traversal;
            for (lambda, input) in derivatives {
                let partial = match (kind, other) {
                    (HirTensorApply::Zip, Some(other)) => {
                        let unit = em.zip(receiver, other, lambda);
                        em.binary(BinaryOp::Multiply, &unit, adjoint)?
                    }
                    _ => em.zip(receiver, adjoint, lambda),
                };
                let contribution = match input.value_ty() {
                    HirType::Tensor { .. } => partial,
                    _ => em.sum_all(&partial),
                };
                adjoints.add(input, contribution);
            }
            Ok(())
        }
        Op::Read { .. }
        | Op::Slice { .. }
        | Op::ShapeCast { .. }
        | Op::Convert(_)
        | Op::Math { .. }
        | Op::Unary { .. }
        | Op::Constant(_) => Ok(()),
    }
}

/// The adjoint of `x`, the operand of `op`, from the function's value `y` and the result's
/// `adjoint`. Where the rule can be written in `y`, it is, so the reverse pass does not
/// evaluate the function a second time.
fn math(
    em: &mut Emitter,
    op: HirMathOp,
    x: &Leaf,
    args: &[Leaf],
    y: &Leaf,
    adjoint: &Leaf,
) -> Result<Leaf, LoweringError> {
    let element = element_type(x.ty()).clone();
    match op {
        HirMathOp::Exp => em.binary(BinaryOp::Multiply, adjoint, y),
        HirMathOp::Log => em.binary(BinaryOp::Divide, adjoint, x),
        HirMathOp::Sqrt => {
            let two = em.float(2.0, &element);
            let twice = em.binary(BinaryOp::Multiply, y, &two)?;
            em.binary(BinaryOp::Divide, adjoint, &twice)
        }
        // `1 - tanh(x)^2`, spread as `adjoint - adjoint * y * y` so no scalar stands on the
        // left of a tensor.
        HirMathOp::Tanh => {
            let scaled = em.binary(BinaryOp::Multiply, adjoint, y)?;
            let squared = em.binary(BinaryOp::Multiply, &scaled, y)?;
            em.binary(BinaryOp::Subtract, adjoint, &squared)
        }
        HirMathOp::Sin => {
            let slope = em.math(HirMathOp::Cos, x, &[]);
            em.binary(BinaryOp::Multiply, adjoint, &slope)
        }
        HirMathOp::Cos => {
            let sine = em.math(HirMathOp::Sin, x, &[]);
            let scaled = em.binary(BinaryOp::Multiply, adjoint, &sine)?;
            em.negate(&scaled)
        }
        // `2/sqrt(pi) * exp(-x^2)`.
        HirMathOp::Erf => {
            let square = em.binary(BinaryOp::Multiply, x, x)?;
            let negated = em.negate(&square)?;
            let bell = em.math(HirMathOp::Exp, &negated, &[]);
            let scale = em.float(std::f64::consts::FRAC_2_SQRT_PI, &element);
            let slope = em.binary(BinaryOp::Multiply, &bell, &scale)?;
            em.binary(BinaryOp::Multiply, adjoint, &slope)
        }
        // `sign(x)`, which the language fixes at 0 for exactly 0. `abs` is a primitive, not a
        // branch, so the executed-path rule does not pick a side there.
        HirMathOp::Abs => {
            let sign = em.math(HirMathOp::Sign, x, &[]);
            em.binary(BinaryOp::Multiply, adjoint, &sign)
        }
        // `p * x^(p - 1)` with respect to the base; the exponent is not differentiated.
        HirMathOp::Pow => {
            let [p] = args else {
                return Err(LoweringError::Malformed {
                    detail: "derivative transform: a `.pow` without one exponent".to_string(),
                });
            };
            let one = em.float(1.0, &element);
            let lowered = em.binary(BinaryOp::Subtract, p, &one)?;
            let power = em.math(HirMathOp::Pow, x, &[&lowered]);
            let slope = em.binary(BinaryOp::Multiply, &power, p)?;
            em.binary(BinaryOp::Multiply, adjoint, &slope)
        }
        // The adjoint where `lo <= x <= hi`, which is where the result is `x` itself, and 0
        // elsewhere. The bounds are not differentiated. Selected on `y == x` rather than
        // computed from `y - x`, which is NaN for an infinite `x` on an infinite bound.
        HirMathOp::Clamp => {
            let zero = em.float(0.0, &element);
            Ok(em.select_equal(y, x, adjoint, &zero))
        }
        // A mask is no float, so the tape never records `.is_nan()` as an operation.
        HirMathOp::Sign | HirMathOp::IsNan => Err(LoweringError::Malformed {
            detail: format!("derivative transform: `{op:?}` reached its own rule"),
        }),
    }
}

/// The adjoint of operand `index` of `einsum(inputs -> output)`: the contraction of the
/// result's adjoint with every OTHER operand, onto that operand's own letters. A letter
/// the operand summed away alone appears in no input of it, so its adjoint is copied
/// along that axis. An empty `output` makes the adjoint a scalar, which scales the rest.
fn einsum(
    em: &mut Emitter,
    operands: &[Leaf],
    inputs: &[Vec<usize>],
    output: &[usize],
    extents: &[usize],
    index: usize,
    adjoint: &Leaf,
) -> Result<Leaf, LoweringError> {
    let target = &operands[index];
    let (element, _) = tensor_parts(target.value_ty()).ok_or_else(|| LoweringError::Malformed {
        detail: "derivative transform: an `einsum` operand that is not a tensor".to_string(),
    })?;
    let letters = &inputs[index];
    let ty = tensor_type(
        element,
        &letters
            .iter()
            .map(|letter| extents[*letter])
            .collect::<Vec<_>>(),
    );
    let mut rest: Vec<&Leaf> = Vec::with_capacity(operands.len());
    let mut rest_inputs = Vec::with_capacity(operands.len());
    if !output.is_empty() {
        rest.push(adjoint);
        rest_inputs.push(output.to_vec());
    }
    for (other, (operand, subscript)) in operands.iter().zip(inputs).enumerate() {
        if other != index {
            rest.push(operand);
            rest_inputs.push(subscript.clone());
        }
    }
    if rest.is_empty() {
        // A one-operand contraction to a scalar: every element fed the result once.
        return em.fill(adjoint, &ty);
    }
    let product = em.einsum(&rest, rest_inputs, letters.clone(), extents.to_vec(), ty);
    if output.is_empty() {
        return em.binary(BinaryOp::Multiply, &product, adjoint);
    }
    Ok(product)
}

fn binary(
    em: &mut Emitter,
    op: BinaryOp,
    [left, right]: [&Leaf; 2],
    adjoint: &Leaf,
    is_active: impl Fn(&Leaf) -> bool,
    adjoints: &mut Adjoints,
) -> Result<(), LoweringError> {
    if op == BinaryOp::MatMul {
        return matmul(em, [left, right], adjoint, is_active, adjoints);
    }
    if is_active(left) {
        let toward = match op {
            BinaryOp::Multiply => em.binary(BinaryOp::Multiply, adjoint, right)?,
            BinaryOp::Divide => em.binary(BinaryOp::Divide, adjoint, right)?,
            _ => adjoint.clone(),
        };
        let contribution = unbroadcast(em, toward, left.value_ty())?;
        adjoints.add(left, contribution);
    }
    if is_active(right) {
        let toward = match op {
            BinaryOp::Subtract => em.negate(adjoint)?,
            BinaryOp::Multiply => em.binary(BinaryOp::Multiply, adjoint, left)?,
            // d(a / b)/db = -a / b^2.
            BinaryOp::Divide => {
                let scaled = em.binary(BinaryOp::Multiply, adjoint, left)?;
                let squared = em.binary(BinaryOp::Multiply, right, right)?;
                let quotient = em.binary(BinaryOp::Divide, &scaled, &squared)?;
                em.negate(&quotient)?
            }
            _ => adjoint.clone(),
        };
        let contribution = unbroadcast(em, toward, right.value_ty())?;
        adjoints.add(right, contribution);
    }
    Ok(())
}

/// `C = A @ B` with `A: [.., m, k]`, `B: [.., k, n]`: `dA = dC @ Bᵀ` and `dB = Aᵀ @ dC`, written
/// as contractions so that neither operand has to be transposed, which would consume it. Each
/// is taken over the result's batch axes and then summed down to the operand's own shape,
/// which undoes the batch broadcast as `unbroadcast` does for an element-wise operator.
fn matmul(
    em: &mut Emitter,
    [left, right]: [&Leaf; 2],
    adjoint: &Leaf,
    is_active: impl Fn(&Leaf) -> bool,
    adjoints: &mut Adjoints,
) -> Result<(), LoweringError> {
    let (Some((element, a)), Some((_, b))) = (tensor_parts(left.ty()), tensor_parts(right.ty()))
    else {
        return Err(LoweringError::Malformed {
            detail: "derivative transform: `@` on a non-tensor".to_string(),
        });
    };
    let (Some((a_batch, [m, k])), Some((b_batch, [_, n]))) =
        (a.split_last_chunk::<2>(), b.split_last_chunk::<2>())
    else {
        return Err(LoweringError::Malformed {
            detail: "derivative transform: `@` on operands that are not matrices".to_string(),
        });
    };
    // Letters: one per result batch axis, then the rows of A, the columns of B and the
    // contracted axis, then one of extent 1 per stretched operand batch axis.
    let rank = a_batch.len().max(b_batch.len());
    let at = |shape: &[usize], axis: usize| {
        (axis + shape.len())
            .checked_sub(rank)
            .map_or(1, |own| shape[own])
    };
    let batch: Vec<usize> = (0..rank)
        .map(|axis| at(a_batch, axis).max(at(b_batch, axis)))
        .collect();
    let (rows, columns, inner) = (rank, rank + 1, rank + 2);
    let mut extents = batch.clone();
    extents.extend([*m, *n, *k]);
    let letters = |shape: &[usize], extents: &mut Vec<usize>| -> Vec<usize> {
        let offset = rank - shape.len();
        shape
            .iter()
            .enumerate()
            .map(|(axis, extent)| {
                if *extent == batch[offset + axis] {
                    return offset + axis;
                }
                extents.push(1);
                extents.len() - 1
            })
            .collect()
    };
    let a_letters = letters(a_batch, &mut extents);
    let b_letters = letters(b_batch, &mut extents);
    let with = |head: &[usize], tail: [usize; 2]| [head, &tail].concat();
    let result: Vec<usize> = (0..rank).collect();
    if is_active(left) {
        let ty = tensor_type(element, &with(&batch, [*m, *k]));
        let full = em.einsum(
            &[adjoint, right],
            vec![
                with(&result, [rows, columns]),
                with(&b_letters, [inner, columns]),
            ],
            with(&result, [rows, inner]),
            extents.clone(),
            ty,
        );
        let contribution = unbroadcast(em, full, left.value_ty())?;
        adjoints.add(left, contribution);
    }
    if is_active(right) {
        let ty = tensor_type(element, &with(&batch, [*k, *n]));
        let full = em.einsum(
            &[left, adjoint],
            vec![
                with(&a_letters, [rows, inner]),
                with(&result, [rows, columns]),
            ],
            with(&result, [inner, columns]),
            extents,
            ty,
        );
        let contribution = unbroadcast(em, full, right.value_ty())?;
        adjoints.add(right, contribution);
    }
    Ok(())
}

/// The adjoint of a reduction's receiver, of type `receiver`: the result's adjoint spread
/// back over every element it summarised.
fn reduce(
    em: &mut Emitter,
    receiver: &HirType,
    op: HirReduceOp,
    axis: Option<usize>,
    adjoint: &Leaf,
) -> Result<Leaf, LoweringError> {
    let (element, extents) = tensor_parts(receiver).ok_or_else(|| LoweringError::Malformed {
        detail: "derivative transform: a reduction of a non-tensor".to_string(),
    })?;
    let Some(axis) = axis else {
        let spread = if op == HirReduceOp::Mean {
            let count = em.float(extents.iter().product::<usize>() as f64, element);
            em.binary(BinaryOp::Divide, adjoint, &count)?
        } else {
            adjoint.clone()
        };
        return em.fill(&spread, receiver);
    };
    // Put the reduced axis back at extent 1, then let broadcasting stretch it.
    let mut kept = extents.clone();
    kept[axis] = 1;
    let restored = em.reshape(adjoint, tensor_type(element, &kept))?;
    let one = em.float(1.0, element);
    let ones = em.fill(&one, receiver)?;
    let spread = em.binary(BinaryOp::Multiply, &ones, &restored)?;
    if op != HirReduceOp::Mean {
        return Ok(spread);
    }
    let count = em.float(extents[axis] as f64, element);
    em.binary(BinaryOp::Divide, &spread, &count)
}

/// Sum `contribution` down to the shape of the operand it belongs to, undoing the
/// broadcast that stretched the operand to the result's shape.
fn unbroadcast(
    em: &mut Emitter,
    contribution: Leaf,
    target: &HirType,
) -> Result<Leaf, LoweringError> {
    let Some((current_element, current)) = tensor_parts(contribution.ty()) else {
        return Ok(contribution);
    };
    let Some((_, wanted)) = tensor_parts(target) else {
        // A scalar operand was stretched over every element.
        return Ok(em.sum_all(&contribution));
    };
    if current == wanted {
        return Ok(contribution);
    }
    let element = current_element.clone();
    if wanted.is_empty() {
        let total = em.sum_all(&contribution);
        return Ok(em.literal(&[total], target));
    }
    let mut value = contribution;
    for _ in wanted.len()..current.len() {
        value = em.sum_axis(&value, 0)?;
    }
    let mut stretched = false;
    for (axis, extent) in wanted.iter().enumerate().rev() {
        let Some((_, now)) = tensor_parts(value.ty()) else {
            break;
        };
        if *extent == 1 && now[axis] != 1 {
            value = em.sum_axis(&value, axis)?;
            stretched = true;
        }
    }
    if !stretched {
        return Ok(value);
    }
    em.reshape(&value, tensor_type(&element, &wanted))
}
