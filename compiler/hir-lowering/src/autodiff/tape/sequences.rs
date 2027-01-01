//! Element stores, and the numbers of an array or a `Vec` written at a run-time position.
//!
//! An array the body builds is one tape value per element, so a store at a position known only
//! at run time would be a branch per element. When the elements are numbers they are gathered
//! into a rank-1 tensor instead, the one part ([`VALUES_PART`]) of the sequence from then on, and a
//! store is an [`Op::Write`]. A `Vec` is held so once the body changes it, since how many
//! elements it has is known only at run time.

use neuro_hir::{
    HirCollectionKind, HirExpr, HirExprKind, HirFunction, HirItem, HirParam, HirPlace, HirStmt,
    HirTarget, HirTensorAxis, HirType,
};
use shared_types::Span;

use crate::autodiff::emit::{self, Emitter};
use crate::{LoweringError, is_full_float, is_integer};

use super::calls::builtin_call;
use super::leaf::{Step, place_of};
use super::positions::{integer_leaf, literal_index};
use super::views::{is_view, slice_parts};
use super::{Functions, Leaf, Linearizer, Op, Spot};

/// The part of a built sequence holding all its numbers.
const VALUES_PART: &str = "values";

/// The parameter a generated conversion reads, and the value it builds.
const SOURCE: &str = "__ad_source";
const BUILT: &str = "__ad_built";

/// The tensor holding the numbers of `leaf`, when it is a sequence held so.
pub(super) fn values_of(leaf: &Leaf) -> Option<&Leaf> {
    match leaf {
        Leaf::Built { parts, .. } => match parts.as_slice() {
            [(name, values)] if name == VALUES_PART => Some(values),
            _ => None,
        },
        _ => None,
    }
}

/// The element type of the array or `Vec` type `ty`, and an array's length.
fn sequence(ty: &HirType) -> Option<(&HirType, Option<usize>)> {
    match ty {
        HirType::Array { element, size } => Some((element, Some(*size))),
        HirType::Collection {
            kind: HirCollectionKind::Vec,
            args,
        } => args.first().map(|element| (element, None)),
        _ => None,
    }
}

/// The tensor the numbers of a sequence of type `ty` are gathered into.
fn gathered_type(ty: &HirType) -> Option<HirType> {
    let (element, size) = sequence(ty)?;
    (is_full_float(element) || is_integer(element)).then(|| match size {
        Some(size) => emit::tensor_type(element, &[size]),
        None => HirType::Tensor {
            element: Box::new(element.clone()),
            shape: vec![None],
            names: Default::default(),
        },
    })
}

impl Functions<'_> {
    /// The function giving the numbers of a sequence of type `from` as the tensor `to`, or back.
    fn conversion(
        &self,
        from: &HirType,
        to: &HirType,
        span: Span,
    ) -> Result<String, LoweringError> {
        let key = format!("{} to {}", crate::mangle_type(from), crate::mangle_type(to));
        let known = self.calls.borrow().copies.get(&key).cloned().flatten();
        if let Some(known) = known {
            return Ok(known);
        }
        let name = self.calls.borrow_mut().conversion(key);
        let source = Leaf::Var {
            name: SOURCE.to_string(),
            ty: HirType::Reference {
                inner: Box::new(from.clone()),
                mutable: false,
            },
        };
        let built = Leaf::Var {
            name: BUILT.to_string(),
            ty: to.clone(),
        };
        let mut em = Emitter::new(span, self.regions());
        let at = em.fresh();
        let read = emit::operand_owned(&source, span);
        let position = HirExpr::new(HirExprKind::Variable(at.clone()), HirType::U64, span);
        let index = |object: HirExpr, element: &HirType, tensor: bool| {
            let object = Box::new(object);
            let kind = match tensor {
                true => HirExprKind::TensorIndex {
                    object,
                    axes: vec![HirTensorAxis::Flat(position.clone())],
                },
                false => HirExprKind::Index {
                    object,
                    index: Box::new(position.clone()),
                },
            };
            HirExpr::new(kind, element.clone(), span)
        };
        let count = match from {
            HirType::Tensor { .. } => emit::element_count(&source, span),
            HirType::Array { size, .. } => {
                emit::operand(&integer_leaf(*size as i128, &HirType::U64, span), span)
            }
            _ => builtin_call(read.clone(), "len", Vec::new(), &HirType::U64, span),
        };
        let counted = em.fresh();
        em.declare(counted.clone(), count);
        let count = HirExpr::new(HirExprKind::Variable(counted), HirType::U64, span);
        let whole = emit::operand_owned(&built, span);
        let store = match to {
            HirType::Tensor { element, shape, .. } => {
                let dynamic = shape.iter().any(Option::is_none);
                let zero = emit::zero(element, span)?;
                let kind = HirExprKind::TensorFill {
                    value: Box::new(zero),
                    dims: dynamic.then(|| count.clone()).into_iter().collect(),
                };
                em.declare_mut(BUILT.to_string(), HirExpr::new(kind, to.clone(), span));
                HirStmt::Assign {
                    place: HirPlace::TensorIndex {
                        object: Box::new(whole.clone()),
                        axes: vec![HirTensorAxis::Flat(position.clone())],
                        ty: (**element).clone(),
                    },
                    value: index(read, element, false),
                    span,
                }
            }
            _ => {
                let empty = HirExprKind::CollectionNew {
                    capacity: Some(Box::new(count.clone())),
                };
                em.declare_mut(BUILT.to_string(), HirExpr::new(empty, to.clone(), span));
                let element = emit::element_type(from).clone();
                let pushed = index(read, &element, true);
                HirStmt::Expr(builtin_call(
                    whole.clone(),
                    "push",
                    vec![pushed],
                    &HirType::Void,
                    span,
                ))
            }
        };
        em.for_each(at, count, vec![store]);
        em.push(HirStmt::Return {
            value: Some(whole),
            span,
        });
        self.calls.borrow_mut().add(HirItem::Function(HirFunction {
            result_extents: Vec::new(),
            name: name.clone(),
            params: vec![HirParam {
                name: SOURCE.to_string(),
                ty: source.ty().clone(),
                span,
            }],
            return_type: to.clone(),
            body: em.stmts,
            target: HirTarget::Host,
            span,
        }));
        Ok(name)
    }
}

impl<'f> Linearizer<'f> {
    /// `leaf`, an array or a `Vec` of numbers, held as one tensor. `None` for any other value.
    pub(super) fn gathered(
        &mut self,
        leaf: &Leaf,
        span: Span,
    ) -> Result<Option<Leaf>, LoweringError> {
        if values_of(leaf).is_some() {
            return Ok(Some(leaf.clone()));
        }
        let ty = leaf.value_ty().clone();
        let Some(gathered) = gathered_type(&ty) else {
            return Ok(None);
        };
        // A listed element is its own borrow, which a conversion would read past.
        let parts = match self.reaches_wrt(leaf) {
            true => self.expand(leaf, span)?,
            false => leaf.clone(),
        };
        let values = match &parts {
            Leaf::Built { parts, .. } => {
                let elements = parts.iter().map(|(_, part)| part.clone()).collect();
                self.push(&gathered, span, Op::Literal(elements))
            }
            _ => self.converted(&parts, &ty, &gathered, span)?,
        };
        Ok(Some(Leaf::Built {
            parts: vec![(VALUES_PART.to_string(), values)],
            ty,
        }))
    }

    fn converted(
        &mut self,
        leaf: &Leaf,
        from: &HirType,
        to: &HirType,
        span: Span,
    ) -> Result<Leaf, LoweringError> {
        if place_of(leaf, span).is_none() {
            return Err(self.malformed("a sequence with no place"));
        }
        let function = self.functions.conversion(from, to, span)?;
        let call = emit::call(&function, std::slice::from_ref(leaf), Vec::new(), to, span);
        Ok(self.push(to, span, Op::Constant(call)))
    }

    /// `leaf` with every sequence in it held as numbers written out again, so that the whole
    /// can be given as a value: an array as its elements, a `Vec` as a new one.
    pub(super) fn solid(&mut self, leaf: &Leaf, span: Span) -> Result<Leaf, LoweringError> {
        if let Some((of, start, length)) = slice_parts(leaf)
            && !is_view(of)
        {
            return self.solid_slice(leaf, [of, start, length], span);
        }
        let leaf = &self.settled(leaf, span)?;
        let Leaf::Built { parts, ty } = leaf else {
            return Ok(leaf.clone());
        };
        let Some(values) = values_of(leaf).cloned() else {
            let mut solid = Vec::with_capacity(parts.len());
            for (name, part) in parts {
                let viewed = is_view(part);
                let mut part = self.solid(part, span)?;
                if viewed {
                    part = self.as_held(ty, name, part, span);
                }
                solid.push((name.clone(), part));
            }
            let (parts, ty) = (solid, ty.clone());
            return Ok(Leaf::Built { parts, ty });
        };
        let Some((element, size)) = sequence(ty) else {
            return Err(self.malformed("numbers held for a value that is no sequence"));
        };
        let Some(size) = size else {
            return self.converted(&values, &values.value_ty().clone(), ty, span);
        };
        let mut parts = Vec::with_capacity(size);
        for index in 0..size {
            let at = integer_leaf(index as i128, &HirType::U64, span);
            let read = self.element_of(&values, &at, element, span);
            parts.push((index.to_string(), read));
        }
        let ty = ty.clone();
        Ok(Leaf::Built { parts, ty })
    }

    /// Element `index` of a sequence whose numbers `values` holds.
    pub(super) fn element_of(
        &mut self,
        values: &Leaf,
        index: &Leaf,
        element: &HirType,
        span: Span,
    ) -> Leaf {
        let object = values.clone();
        let at = Spot::Axes(vec![index.clone()]);
        self.push(element, span, Op::Read { object, at })
    }

    /// `tensor` with `value` stored at `at`.
    pub(super) fn stored(&mut self, tensor: &Leaf, at: Spot, value: Leaf, span: Span) -> Leaf {
        self.stores = true;
        let op = Op::Write {
            object: tensor.clone(),
            at,
            value: Box::new(value),
            add: false,
            replaces: true,
        };
        self.push(&tensor.value_ty().clone(), span, op)
    }

    /// The sequence or tensor `base` with `value` stored at the position `index`. A literal
    /// position of an array held part by part is not one of these.
    pub(super) fn with_element(
        &mut self,
        base: &Leaf,
        index: &Leaf,
        value: Leaf,
        span: Span,
    ) -> Result<Leaf, LoweringError> {
        let at = Spot::Axes(vec![index.clone()]);
        if matches!(base.value_ty(), HirType::Tensor { .. }) {
            return Ok(self.stored(base, at, value, span));
        }
        if let Some(held) = self.gathered(base, span)?
            && let Some(values) = values_of(&held)
        {
            let values = self.stored(values, at, value, span);
            return Ok(Leaf::Built {
                parts: vec![(VALUES_PART.to_string(), values)],
                ty: base.value_ty().clone(),
            });
        }
        let HirType::Array { size, .. } = *base.value_ty() else {
            return Err(self.refuse(
                "an element store into a `Vec` whose elements are not numbers",
                span,
            ));
        };
        let Leaf::Built { parts, ty } = self.expand(base, span)? else {
            return Err(self.malformed("an array with no parts"));
        };
        self.check_position(index, size, span);
        let mut stored = Vec::with_capacity(parts.len());
        for (at, (name, part)) in parts.into_iter().enumerate() {
            let here = self.is_at(index, at, span);
            let chosen = self.fork(
                here,
                [
                    &mut |_: &mut Self| Ok(Some(value.clone())),
                    &mut |_: &mut Self| Ok(Some(part.clone())),
                ],
                span,
            )?;
            stored.push((name, chosen.unwrap_or(Leaf::Unset)));
        }
        Ok(Leaf::Built { parts: stored, ty })
    }

    /// Panic as the store or the read it stands for does, when `index` is past the end of
    /// `sequence`.
    pub(super) fn check_in_range(
        &mut self,
        sequence: &Leaf,
        index: &Leaf,
        span: Span,
    ) -> Result<(), LoweringError> {
        if let HirType::Array { size, .. } = *sequence.value_ty() {
            self.check_position(index, size, span);
            return Ok(());
        }
        let element = match sequence.value_ty() {
            HirType::Collection { args, .. } => args.first().cloned(),
            HirType::Tensor { element, .. } => Some((**element).clone()),
            _ => None,
        };
        // Reading the element is the check; a position past the end stops there.
        let element = element.unwrap_or(HirType::Void);
        self.project(sequence, Step::Element(index), &element, span)
            .map(drop)
    }

    /// Whether `base` is an array held part by part that a store at `index` only renames a
    /// part of.
    pub(super) fn is_part_store(&self, base: &Leaf, index: &Leaf) -> bool {
        matches!(base.value_ty(), HirType::Array { .. })
            && values_of(base).is_none()
            && literal_index(index).flatten().is_some()
    }

    /// The two values a path chose between, both held as numbers when one of them is.
    pub(super) fn held_alike(
        &mut self,
        leaf: &Leaf,
        other: &Leaf,
        span: Span,
    ) -> Result<Leaf, LoweringError> {
        if values_of(other).is_none() || *leaf == Leaf::Unset {
            return Ok(leaf.clone());
        }
        match self.gathered(leaf, span)? {
            Some(held) => Ok(held),
            None => Err(self.malformed("a sequence of numbers joined with another value")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuro_hir::static_shape;

    #[test]
    fn numbers_are_gathered_and_other_elements_are_not() {
        let array = |element: HirType| HirType::Array {
            element: Box::new(element),
            size: 3,
        };
        let HirType::Tensor { shape, .. } = gathered_type(&array(HirType::F32)).expect("numbers")
        else {
            panic!("an array's numbers are a tensor");
        };
        assert_eq!(shape, static_shape(&[3]));
        assert!(gathered_type(&array(HirType::I32)).is_some());
        assert!(gathered_type(&array(HirType::Bool)).is_none());
        assert!(gathered_type(&array(HirType::F16)).is_none());
    }
}
