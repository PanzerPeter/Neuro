//! The adjoint of each tape operation, and the accumulation of adjoints per value.
//!
//! A value used in several places receives one contribution per use, and its adjoint is
//! their sum. Contributions are collected until the sweep reaches the value's own entry,
//! which comes after every use in reverse order, so each adjoint is summed exactly once.

use std::collections::{HashMap, HashSet};

use ast_types::{BinaryOp, UnaryOp};
use neuro_hir::{HirMathOp, HirReduceOp, HirStmt, HirTensorAxis, HirType};

use super::emit::{self, Emitter, element_type, tensor_parts, tensor_type};
use super::regions::{Part, Region};
use super::tape::{Entry, Leaf, Op, Spot, literal_offset};
use crate::LoweringError;

#[derive(Default)]
pub(super) struct Adjoints {
    whole: HashMap<String, Vec<Leaf>>,
    /// Every target that has received a contribution.
    targets: HashMap<String, Leaf>,
    /// Contributions to single elements of a tensor, from element reads, by offset.
    elements: HashMap<String, Vec<(usize, Leaf)>>,
    /// The same at positions known only at run time, and to larger parts of the tensor.
    placed: HashMap<String, Vec<(Spot, Leaf)>>,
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
                .targets
                .entry(name.to_string())
                .or_insert_with(|| target.clone());
        }
    }

    /// Every target still holding a contribution, in name order. After a nested sweep these
    /// are exactly the values defined outside it.
    pub(super) fn pending(&self) -> Vec<Leaf> {
        let mut names: Vec<&String> = self
            .whole
            .keys()
            .chain(self.elements.keys())
            .chain(self.placed.keys())
            .collect();
        names.sort();
        names.dedup();
        names
            .into_iter()
            .filter_map(|name| self.targets.get(name).cloned())
            .collect()
    }

    /// Add everything `target` has received to the running sum `into`, a binding of type `ty`.
    /// An element goes to its own place, so a read costs one add whatever the tensor's size.
    pub(super) fn deposit(
        &mut self,
        em: &mut Emitter,
        target: &Leaf,
        (into, ty): (&str, &HirType),
    ) -> Result<(), LoweringError> {
        let Some(name) = target.var_name() else {
            return Ok(());
        };
        for (at, value) in self.single_elements(em, name) {
            em.write_element(into, ty, &at, &value, true);
        }
        match self.materialize(em, name, target.value_ty())? {
            Some(contribution) => em.add_into(into, ty, &contribution),
            None => Ok(()),
        }
    }

    /// Hand everything still held, at the end of a block, to the pass around it, each
    /// contribution as it is. Gives the declarations, to stand before the block, of the
    /// bindings that carry them out.
    pub(super) fn export(
        &mut self,
        em: &mut Emitter,
        outer: &mut Adjoints,
    ) -> Result<Vec<HirStmt>, LoweringError> {
        let mut declared = Vec::new();
        // What a region holds has no value outside the block to take run-time extents from. It
        // is given its own by the assignment, and its indices are still read after it.
        let mut carry = |em: &mut Emitter, value: &Leaf, like: Option<&Leaf>| {
            if !matches!(value, Leaf::Var { .. }) {
                return Ok(value.clone());
            }
            let name = em.fresh();
            let (zero, given) = match like {
                Some(like) => (
                    emit::zero_like(like, em.span())?,
                    emit::operand_owned(value, em.span()),
                ),
                None => (em.zero(value.value_ty())?, emit::copied(value, em.span())),
            };
            let ty = zero.ty.clone();
            let (made, ()) = em.nested(|em| {
                em.declare_mut(name.clone(), zero);
                Ok(())
            })?;
            declared.extend(made);
            em.assign(&name, &ty, given);
            Ok::<_, LoweringError>(Leaf::Var { name, ty })
        };
        for target in self.pending() {
            let name = target.var_name().unwrap_or_default().to_string();
            for value in self.whole.remove(&name).unwrap_or_default() {
                let shared = self.owners_of(&value) > 1;
                self.release(&value);
                let owned = match shared && matches!(target.value_ty(), HirType::Tensor { .. }) {
                    true => em.copy(&value)?,
                    false => value,
                };
                outer.add(&target, carry(em, &owned, Some(&target))?);
            }
            for (flat, value) in self.elements.remove(&name).unwrap_or_default() {
                let value = carry(em, &value, Some(&value))?;
                outer.add_element(&target, flat, value);
            }
            for (at, value) in self.placed.remove(&name).unwrap_or_default() {
                let at = match at {
                    Spot::Region(region) => {
                        let at = region.map(em, &mut |em, value| carry(em, value, None))?;
                        let value = carry(em, &value, None)?;
                        outer.add_placed(&target, Spot::Region(Box::new(at)), value);
                        continue;
                    }
                    Spot::Flat(at) => Spot::Flat(carry(em, &at, Some(&at))?),
                    Spot::Axes(positions) => Spot::Axes(
                        positions
                            .iter()
                            .map(|at| carry(em, at, Some(at)))
                            .collect::<Result<_, _>>()?,
                    ),
                };
                let value = carry(em, &value, Some(&value))?;
                outer.add_placed(&target, at, value);
            }
        }
        Ok(declared)
    }

    /// The contributions to single elements of the tensor `name`, taken out.
    fn single_elements(&mut self, em: &Emitter, name: &str) -> Vec<(Spot, Leaf)> {
        let known = self.elements.remove(name).unwrap_or_default();
        let mut placed: Vec<(Spot, Leaf)> = known
            .into_iter()
            .map(|(flat, value)| (Spot::Flat(em.offset(flat)), value))
            .collect();
        placed.extend(self.placed.remove(name).unwrap_or_default());
        placed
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

    fn add_placed(&mut self, target: &Leaf, at: Spot, contribution: Leaf) {
        self.note(target);
        let Some(target) = target.var_name() else {
            return;
        };
        self.placed
            .entry(target.to_string())
            .or_default()
            .push((at, contribution));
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
        let sparse = |elements: &Vec<(usize, Leaf)>| is_sparse(elements.len(), ty);
        if !self.elements.get(target).is_some_and(sparse)
            && let Some(elements) = self.elements.remove(target)
        {
            whole.push(scatter(em, &elements, ty)?);
        }
        let single = self.single_elements(em, target);
        let sum = self.summed(em, whole, ty)?;
        if single.is_empty() {
            return Ok(sum);
        }
        let start = match (&sum, self.targets.get(target)) {
            (Some(sum), _) => emit::operand_owned(sum, em.span()),
            (None, Some(leaf)) => emit::zero_like(leaf, em.span())?,
            (None, None) => return Ok(None),
        };
        let name = em.fresh();
        em.declare_mut(name.clone(), start);
        for (at, value) in single {
            em.write_element(&name, ty, &at, &value, true);
        }
        let ty = ty.clone();
        Ok(Some(Leaf::Var { name, ty }))
    }

    /// The sum of `whole`, contributions to one value of type `ty`, owned by it alone.
    fn summed(
        &mut self,
        em: &mut Emitter,
        whole: Vec<Leaf>,
        ty: &HirType,
    ) -> Result<Option<Leaf>, LoweringError> {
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
            if shared && matches!(ty, HirType::Tensor { .. }) {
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

/// Whether `reads` element contributions to a tensor of type `ty` are added into a zero
/// tensor one by one rather than written as a literal, which has one entry per element.
fn is_sparse(reads: usize, ty: &HirType) -> bool {
    /// The most elements a literal is always short enough for.
    const LITERAL: usize = 64;
    let Some((_, extents)) = tensor_parts(ty) else {
        return true;
    };
    let count: usize = extents.iter().product();
    count > LITERAL && reads < count
}

/// A tensor of type `ty` holding the summed element contributions at their offsets and
/// zero everywhere else.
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

/// What the adjoint of element `index` of the tuple `name` is collected under.
pub(super) fn part_name(name: &str, index: usize) -> String {
    format!("{name}.{index}")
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
            let contribution = reduce(em, receiver, *op, *axis, adjoint)?;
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
        Op::Read { object, at } if is_active(object) => {
            match literal_offset(object.value_ty(), at) {
                Some(flat) => adjoints.add_element(object, flat, adjoint.clone()),
                None => adjoints.add_placed(object, at.clone(), adjoint.clone()),
            }
            Ok(())
        }
        // Unless the write `replaces` what was in the element, that is a sum so far, or a zero no
        // derivative reaches, and the adjoint of the tensor before the write is that of the
        // tensor after it. One that is replaced reaches the result no more.
        Op::Write {
            object,
            at,
            value,
            replaces,
            ..
        } => {
            if is_active(value) {
                let contribution = em.read_element(adjoint, at);
                adjoints.add(value, contribution);
            }
            if is_active(object) && *replaces {
                let name = em.fresh();
                em.declare_mut(name.clone(), emit::copied(adjoint, em.span()));
                let zero = em.float(0.0, element_type(&entry.ty));
                em.write_element(&name, &entry.ty, at, &zero, false);
                let ty = entry.ty.clone();
                adjoints.add(object, Leaf::Var { name, ty });
            } else if is_active(object) {
                adjoints.add(object, adjoint.clone());
            }
            Ok(())
        }
        Op::Taken { object, at, .. } => {
            if is_active(object) {
                adjoints.add_placed(object, at.clone(), adjoint.clone());
            }
            Ok(())
        }
        Op::Select {
            mask,
            on_true,
            on_false,
        } => {
            let zero = em.float(0.0, element_type(adjoint.ty()));
            for (operand, [here, there]) in
                [(on_true, [adjoint, &zero]), (on_false, [&zero, adjoint])]
            {
                if is_active(operand) {
                    let toward = em.select(mask, here, there, &entry.ty);
                    let contribution = unbroadcast(em, toward, operand.value_ty())?;
                    adjoints.add(operand, contribution);
                }
            }
            Ok(())
        }
        Op::Join {
            parts,
            axis,
            new_axis,
        } => join(em, parts, (*axis, *new_axis), adjoint, is_active, adjoints),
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
                    let distinct = distinct(&inputs[index]);
                    if distinct.len() == inputs[index].len() {
                        adjoints.add(operand, contribution);
                        continue;
                    }
                    let along = inputs[index]
                        .iter()
                        .filter_map(|letter| distinct.iter().position(|other| other == letter));
                    let region = Region {
                        part: Part::Diagonal(along.collect()),
                        ty: contribution.value_ty().clone(),
                    };
                    adjoints.add_placed(operand, Spot::Region(Box::new(region)), contribution);
                }
            }
            Ok(())
        }
        Op::Part { of, index } => {
            if let Some(name) = of.var_name() {
                let part = Leaf::Var {
                    name: part_name(name, *index),
                    ty: entry.ty.clone(),
                };
                adjoints.add(&part, adjoint.clone());
            }
            Ok(())
        }
        // The sweep undoes both, whose generated functions it asks for.
        Op::Call(_) | Op::Traverse(_) => Ok(()),
        Op::Read { .. }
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
pub(super) fn math(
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
/// along that axis. An empty `output` makes the adjoint a scalar, which scales the rest. A
/// letter the operand repeats has one axis in what this gives, to be added along the diagonal.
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
    let letters = distinct(&inputs[index]);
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
        let like = Leaf::Var {
            name: String::new(),
            ty,
        };
        return em.fill(adjoint, &like);
    }
    let product = em.einsum(&rest, rest_inputs, letters.clone(), extents.to_vec(), ty);
    if output.is_empty() {
        return em.binary(BinaryOp::Multiply, &product, adjoint);
    }
    Ok(product)
}

/// `letters`, each once, in the order they first appear.
fn distinct(letters: &[usize]) -> Vec<usize> {
    let mut seen = HashSet::new();
    let letters = letters.iter().copied();
    letters.filter(|letter| seen.insert(*letter)).collect()
}

/// Each active part of a join gets the slice of the result's adjoint it filled.
fn join(
    em: &mut Emitter,
    parts: &[Leaf],
    (axis, new_axis): (usize, bool),
    adjoint: &Leaf,
    is_active: impl Fn(&Leaf) -> bool,
    adjoints: &mut Adjoints,
) -> Result<(), LoweringError> {
    let mut start = 0;
    for (index, part) in parts.iter().enumerate() {
        let (_, extents) = tensor_parts(part.ty()).ok_or_else(|| LoweringError::Malformed {
            detail: "derivative transform: a joined part of unknown shape".to_string(),
        })?;
        let range = |start: usize, end: usize| HirTensorAxis::Range {
            start,
            end,
            reversed: false,
            step: 1,
        };
        let mut axes: Vec<HirTensorAxis> = extents.iter().map(|e| range(0, *e)).collect();
        if new_axis {
            axes.insert(
                axis,
                HirTensorAxis::Position(emit::operand(&em.offset(index), em.span())),
            );
        } else {
            axes[axis] = range(start, start + extents[axis]);
            start += extents[axis];
        }
        if !is_active(part) {
            continue;
        }
        let ty = part.value_ty().clone();
        // An index that keeps no axis reads a number, not a tensor.
        let contribution = if extents.is_empty() {
            let element = em.element(adjoint, index)?;
            em.literal(&[element], &ty)
        } else {
            let region = Region {
                part: Part::Slice(axes),
                ty,
            };
            em.read_element(adjoint, &Spot::Region(Box::new(region)))
        };
        adjoints.add(part, contribution);
    }
    Ok(())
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

/// The adjoint of a reduction's receiver: the result's adjoint spread back over every
/// element it summarised.
fn reduce(
    em: &mut Emitter,
    receiver: &Leaf,
    op: HirReduceOp,
    axis: Option<usize>,
    adjoint: &Leaf,
) -> Result<Leaf, LoweringError> {
    let known = tensor_parts(receiver.ty());
    let Some(axis) = axis else {
        let element = element_type(receiver.ty());
        let spread = if op == HirReduceOp::Mean {
            let count = match &known {
                Some((_, extents)) => em.float(extents.iter().product::<usize>() as f64, element),
                None => {
                    let count = emit::element_count(receiver, em.span());
                    em.convert(&Leaf::Const(count), element)
                }
            };
            em.binary(BinaryOp::Divide, adjoint, &count)?
        } else {
            adjoint.clone()
        };
        return em.fill(&spread, receiver);
    };
    let (element, extents) = known.ok_or_else(|| LoweringError::Malformed {
        detail: "derivative transform: a reduction of a non-tensor".to_string(),
    })?;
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
    let tensor = |ty: &HirType| matches!(ty.referent(), HirType::Tensor { .. });
    if tensor(contribution.ty()) && !tensor(target) {
        // A scalar operand was stretched over every element.
        return Ok(em.sum_all(&contribution));
    }
    // An operator on a tensor of run-time extents and another tensor is refused on the tape.
    let (Some((current_element, current)), Some((_, wanted))) =
        (tensor_parts(contribution.ty()), tensor_parts(target))
    else {
        return Ok(contribution);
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
