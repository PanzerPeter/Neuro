//! `&mut` borrows of a local binding.
//!
//! A tape value is never written, so a `&mut` has nothing to point at. What it borrows is a
//! place of the body instead: a read through it reads the place's value of that moment, and a
//! write gives the borrowed binding a new version. A binding, a struct's field or a parameter
//! of an inlined callee holds the borrow as that place. One a path chose holds every place it
//! may be, as a view does ([`super::views`]), and a read or a write goes to each of them in a
//! branch on which it is.

use ast_types::BinaryOp;
use neuro_hir::{HirExpr, HirExprKind, HirTensorAxis, HirType};
use shared_types::Span;

use crate::LoweringError;

use super::leaf::{local_root, place_of};
use super::positions::{integer_leaf, integer_value, literal_position};
use super::{ENTRY_PREFIX, Functions, HIDDEN_PREFIX, Leaf, Linearizer, Op};

/// What a `&mut` the tape cannot follow is refused as.
pub(super) const UNKNOWN_BORROW: &str = "a `&mut` of anything but a local binding or a part of one";

/// What is done at each place a borrow may stand for.
pub(super) type AtPlace<'a, 'f> =
    &'a dyn Fn(&mut Linearizer<'f>, &HirExpr) -> Result<Option<Leaf>, LoweringError>;

pub(super) fn is_mutable_borrow(ty: &HirType) -> bool {
    matches!(ty, HirType::Reference { mutable: true, .. })
}

/// Whether `leaf` is a `&mut`, of one place or of one a path chose.
pub(super) fn is_borrow(leaf: &Leaf) -> bool {
    match leaf {
        Leaf::Built { ty, .. } => is_mutable_borrow(ty),
        _ => lent_place(leaf).is_some(),
    }
}

/// `&mut place`, as a binding holding the borrow is known to the tape.
pub(super) fn lent(place: HirExpr) -> HirExpr {
    let span = place.span;
    let ty = HirType::Reference {
        inner: Box::new(place.ty.clone()),
        mutable: true,
    };
    let kind = HirExprKind::Reference {
        operand: Box::new(place),
        mutable: true,
    };
    HirExpr::new(kind, ty, span)
}

/// The place `leaf` borrows, when it is a `&mut` of one place.
pub(super) fn lent_place(leaf: &Leaf) -> Option<&HirExpr> {
    match leaf {
        Leaf::Const(HirExpr {
            kind:
                HirExprKind::Reference {
                    operand,
                    mutable: true,
                },
            ..
        }) => Some(operand),
        _ => None,
    }
}

/// What the place `expr` is a part of, or is read through.
fn within(expr: &HirExpr) -> Option<&HirExpr> {
    match &expr.kind {
        HirExprKind::FieldAccess { object, .. }
        | HirExprKind::TupleIndex { object, .. }
        | HirExprKind::NewtypeAccess { object }
        | HirExprKind::Index { object, .. }
        | HirExprKind::TensorIndex { object, .. } => Some(object),
        HirExprKind::Deref { operand } => Some(operand),
        _ => None,
    }
}

impl Functions<'_> {
    /// Whether a value of `ty` is or holds a `&mut`, which only an inlined body can follow.
    pub(super) fn holds_borrow(&self, ty: &HirType) -> bool {
        self.finds_borrow(ty, false, &mut Vec::new())
    }

    /// Whether a value of `ty` is or holds a borrow of any kind.
    pub(super) fn holds_any_borrow(&self, ty: &HirType) -> bool {
        self.finds_borrow(ty, true, &mut Vec::new())
    }

    /// Whether `ty` is or holds a `&mut`, or a `&` when `shared` ones count.
    fn finds_borrow(&self, ty: &HirType, shared: bool, seen: &mut Vec<String>) -> bool {
        match ty {
            HirType::Reference { inner, mutable } => {
                shared || *mutable || self.finds_borrow(inner, shared, seen)
            }
            HirType::Struct(name) | HirType::Enum(name) => {
                if seen.contains(name) {
                    return false;
                }
                seen.push(name.clone());
                let fields = self.structs.get(name.as_str()).map(|of| &of.fields);
                let variants = self.enums.get(name.as_str()).map(|of| &of.variants);
                fields
                    .into_iter()
                    .flatten()
                    .any(|field| self.finds_borrow(&field.ty, shared, seen))
                    || variants
                        .into_iter()
                        .flatten()
                        .flat_map(|variant| &variant.fields)
                        .any(|field| self.finds_borrow(&field.ty, shared, seen))
            }
            HirType::Tuple(elements) => elements
                .iter()
                .any(|ty| self.finds_borrow(ty, shared, seen)),
            HirType::Collection { args, .. } => {
                args.iter().any(|ty| self.finds_borrow(ty, shared, seen))
            }
            HirType::Array { element, .. } | HirType::Slice(element) => {
                self.finds_borrow(element, shared, seen)
            }
            HirType::Newtype { inner, .. } => self.finds_borrow(inner, shared, seen),
            _ => false,
        }
    }
}

impl<'f> Linearizer<'f> {
    /// Whether the binding or the part `expr` is a `&mut`. The receiver of a `&mut self` method
    /// has the type it borrows.
    pub(super) fn is_borrowed(&self, expr: &HirExpr) -> bool {
        is_mutable_borrow(&expr.ty)
            || matches!(&expr.kind, HirExprKind::Variable(name)
                if self.held_by(name).is_some_and(is_borrow))
    }

    /// What the binding or the parameter `name` holds.
    fn held_by(&self, name: &str) -> Option<&Leaf> {
        self.local(name).or_else(|| self.params.get(name))
    }

    /// The last `&mut` the place `expr` is reached through: `r.cell` of `r.cell.held`, when the
    /// field `cell` holds one.
    fn reached_through<'e>(&self, expr: &'e HirExpr) -> Option<&'e HirExpr> {
        let object = within(expr)?;
        match self.is_borrowed(object) {
            true => Some(object),
            false => self.reached_through(object),
        }
    }

    /// The place `expr` with the `&mut` of [`reached_through`] replaced by the `place` it borrows.
    fn rebased(&self, expr: &HirExpr, place: &HirExpr) -> HirExpr {
        let at = |object: &HirExpr| match self.is_borrowed(object) {
            true => Box::new(place.clone()),
            false => Box::new(self.rebased(object, place)),
        };
        let kind = match &expr.kind {
            HirExprKind::Deref { operand } if self.is_borrowed(operand) => {
                return HirExpr::new(place.kind.clone(), place.ty.clone(), expr.span);
            }
            HirExprKind::Deref { operand } => HirExprKind::Deref {
                operand: at(operand),
            },
            HirExprKind::FieldAccess { object, field } => HirExprKind::FieldAccess {
                object: at(object),
                field: field.clone(),
            },
            HirExprKind::TupleIndex { object, index } => HirExprKind::TupleIndex {
                object: at(object),
                index: *index,
            },
            HirExprKind::NewtypeAccess { object } => {
                HirExprKind::NewtypeAccess { object: at(object) }
            }
            HirExprKind::Index { object, index } => HirExprKind::Index {
                object: at(object),
                index: index.clone(),
            },
            HirExprKind::TensorIndex { object, axes } => HirExprKind::TensorIndex {
                object: at(object),
                axes: axes.clone(),
            },
            kind => kind.clone(),
        };
        HirExpr::new(kind, expr.ty.clone(), expr.span)
    }

    /// The value of `expr`, where a `&mut` stays the borrow it is.
    pub(super) fn held(&mut self, expr: &HirExpr) -> Result<Leaf, LoweringError> {
        if !is_mutable_borrow(&expr.ty) {
            return self.leaf(expr);
        }
        match self.lend(expr)? {
            Some(borrow) => Ok(borrow),
            None => Err(self.refuse(UNKNOWN_BORROW, expr.span)),
        }
    }

    /// The `&mut` value `borrow`, `None` for one that is not of a local of the body. Its
    /// positions are worked out now, as the borrow does.
    pub(super) fn lend(&mut self, borrow: &HirExpr) -> Result<Option<Leaf>, LoweringError> {
        if let Some(through) = self.reached_through(borrow) {
            return self.at_each(borrow, through, &|this, place| this.lend(place));
        }
        match &borrow.kind {
            HirExprKind::Reference {
                operand,
                mutable: true,
            } => match is_mutable_borrow(&operand.ty) && !is_mutable_borrow(borrow.ty.referent()) {
                true => self.lend(operand),
                false => self.lend_place(operand),
            },
            HirExprKind::SliceCoerce { value } => self.lend(value),
            HirExprKind::Variable(name) => {
                Ok(self.held_by(name).filter(|leaf| is_borrow(leaf)).cloned())
            }
            HirExprKind::FieldAccess { .. }
            | HirExprKind::TupleIndex { .. }
            | HirExprKind::Index { .. }
            | HirExprKind::Block { .. }
            | HirExprKind::If { .. }
            | HirExprKind::Match { .. }
            | HirExprKind::Loop { .. }
            | HirExprKind::Call { .. } => {
                let held = self.value(borrow)?;
                Ok(Some(held).filter(|leaf| is_borrow(leaf) || *leaf == Leaf::Unset))
            }
            _ => Ok(None),
        }
    }

    /// `&mut place`, and `None` for a place that is not in a local of the body.
    pub(super) fn lend_place(&mut self, place: &HirExpr) -> Result<Option<Leaf>, LoweringError> {
        if let Some(through) = self.reached_through(place) {
            return self.at_each(place, through, &|this, place| this.lend_place(place));
        }
        if self.is_borrowed(place) && !is_mutable_borrow(&place.ty) {
            return self.lend(place);
        }
        Ok(self.fixed(place)?.map(|place| Leaf::Const(lent(place))))
    }

    /// Run `work` on the place `expr` once for each place the `&mut` it is reached `through`
    /// may be of. `None` when that borrow, or `work` on some place, has none.
    fn at_each(
        &mut self,
        expr: &HirExpr,
        through: &HirExpr,
        work: AtPlace<'_, 'f>,
    ) -> Result<Option<Leaf>, LoweringError> {
        let Some(borrow) = self.lend(through)? else {
            return Ok(None);
        };
        self.through(&borrow, expr.span, &|this, place| {
            work(this, &this.rebased(expr, place))
        })
    }

    /// What `work` gives at the place `borrow` is of. A borrow that a path chose is a branch
    /// with an arm for each place.
    pub(super) fn through(
        &mut self,
        borrow: &Leaf,
        span: Span,
        work: AtPlace<'_, 'f>,
    ) -> Result<Option<Leaf>, LoweringError> {
        if *borrow == Leaf::Unset {
            return Ok(Some(Leaf::Unset));
        }
        let (which, places) = self.lent_places(borrow, span)?;
        self.in_arms(&which, &places, span, work)
    }

    fn in_arms(
        &mut self,
        which: &Leaf,
        places: &[(usize, HirExpr)],
        span: Span,
        work: AtPlace<'_, 'f>,
    ) -> Result<Option<Leaf>, LoweringError> {
        match places {
            [] => Err(self.malformed("a `&mut` of no place")),
            [(_, place)] => work(self, place),
            [(at, place), rest @ ..] => {
                let here = self.is_at(which, *at, span);
                self.fork(
                    here,
                    [
                        &mut |this: &mut Self| work(this, place),
                        &mut |this: &mut Self| this.in_arms(which, rest, span, work),
                    ],
                    span,
                )
            }
        }
    }

    /// The value `expr` has now, when it is a `&mut` or is read through one. `None` when it is
    /// neither, or the borrow is not one the tape follows.
    pub(super) fn read_through(&mut self, expr: &HirExpr) -> Result<Option<Leaf>, LoweringError> {
        if self.is_borrowed(expr) {
            let Some(borrow) = self.lend(expr)? else {
                return Ok(None);
            };
            return self.behind(&borrow, expr.span).map(Some);
        }
        match self.reached_through(expr) {
            Some(through) => self.at_each(expr, through, &|this, place| this.leaf(place).map(Some)),
            None => Ok(None),
        }
    }

    /// `leaf`, or the value it borrows when it is a `&mut`.
    pub(super) fn behind(&mut self, leaf: &Leaf, span: Span) -> Result<Leaf, LoweringError> {
        if !is_borrow(leaf) {
            return Ok(leaf.clone());
        }
        let value = self.through(leaf, span, &|this, place| this.leaf(place).map(Some))?;
        value.ok_or_else(|| self.malformed("a read through a `&mut` has no value"))
    }

    /// Store `value` at `target`, when that is reached through a `&mut`. Returns whether it is.
    pub(super) fn write_through(
        &mut self,
        target: &HirExpr,
        value: &Leaf,
        span: Span,
    ) -> Result<bool, LoweringError> {
        // `t = value` of a parameter `t: &mut T` stores a `T` in what it borrows.
        if self.is_borrowed(target) && !is_borrow(value) {
            let Some(borrow) = self.lend(target)? else {
                return Err(self.refuse(UNKNOWN_BORROW, target.span));
            };
            let _ = self.through(&borrow, span, &|this, place| {
                this.write(place, value.clone(), span)?;
                Ok(None)
            })?;
            return Ok(true);
        }
        let Some(through) = self.reached_through(target) else {
            return Ok(false);
        };
        let Some(borrow) = self.lend(through)? else {
            return Err(self.refuse(UNKNOWN_BORROW, through.span));
        };
        let _ = self.through(&borrow, span, &|this, place| {
            this.write(&this.rebased(target, place), value.clone(), span)?;
            Ok(None)
        })?;
        Ok(true)
    }

    /// Whether `place` is one a body may write: a local binding of it, a part of one, or
    /// what a `&mut` borrows.
    pub(super) fn is_written(&self, place: &HirExpr) -> bool {
        self.is_borrowed(place)
            || self.reached_through(place).is_some()
            || local_root(place).is_some_and(|name| self.local(name).is_some())
    }

    /// `place` with the binding it is rooted at named by its key, and every position in it as
    /// it is now.
    fn fixed(&mut self, place: &HirExpr) -> Result<Option<HirExpr>, LoweringError> {
        let span = place.span;
        let kind = match &place.kind {
            HirExprKind::Variable(name) => match self.key(name) {
                Some(key) => HirExprKind::Variable(key),
                None => return Ok(None),
            },
            HirExprKind::FieldAccess { object, field } => {
                let Some(object) = self.fixed(object)? else {
                    return Ok(None);
                };
                HirExprKind::FieldAccess {
                    object: Box::new(object),
                    field: field.clone(),
                }
            }
            HirExprKind::TupleIndex { object, index } => {
                let Some(object) = self.fixed(object)? else {
                    return Ok(None);
                };
                HirExprKind::TupleIndex {
                    object: Box::new(object),
                    index: *index,
                }
            }
            HirExprKind::Index { object, index } => {
                let Some(object) = self.fixed(object)? else {
                    return Ok(None);
                };
                let at = self.fixed_position(index)?;
                if !self.is_in_range(index) {
                    let held = self.leaf(&object)?;
                    let position = Leaf::Const(at.clone());
                    self.check_in_range(&held, &position, index.span)?;
                }
                HirExprKind::Index {
                    object: Box::new(object),
                    index: Box::new(at),
                }
            }
            // Only a walk over a tensor borrows its elements, each at the walk's own position.
            HirExprKind::TensorIndex { object, axes } => {
                let Some(object) = self.fixed(object)? else {
                    return Ok(None);
                };
                let mut fixed = Vec::with_capacity(axes.len());
                for axis in axes {
                    fixed.push(match axis {
                        HirTensorAxis::Position(at) => {
                            HirTensorAxis::Position(self.fixed_position(at)?)
                        }
                        HirTensorAxis::Flat(at) => HirTensorAxis::Flat(self.fixed_position(at)?),
                        _ => return Ok(None),
                    });
                }
                HirExprKind::TensorIndex {
                    object: Box::new(object),
                    axes: fixed,
                }
            }
            _ if within(place).is_some() => return Ok(None),
            // A temporary lives in a binding of its own.
            _ => {
                let value = self.held(place)?;
                let name = self.hidden();
                self.declare(&name, value);
                HirExprKind::Variable(name)
            }
        };
        Ok(Some(HirExpr::new(kind, place.ty.clone(), span)))
    }

    /// The tape value `index` has now.
    fn fixed_position(&mut self, index: &HirExpr) -> Result<HirExpr, LoweringError> {
        if literal_position(index).is_some() {
            return Ok(index.clone());
        }
        let at = self.leaf(index)?;
        place_of(&at, index.span)
            .ok_or_else(|| self.malformed("the position of a borrow has no value"))
    }

    /// Whether the position `index` needs no check: a walk's own, or one of a borrow already
    /// made. A literal was checked against an array's length, and a store checks any other.
    fn is_in_range(&self, index: &HirExpr) -> bool {
        literal_position(index).is_some()
            || matches!(&index.kind, HirExprKind::Variable(name)
                if name.starts_with(HIDDEN_PREFIX)
                    || (name.starts_with(ENTRY_PREFIX) && self.key(name).is_none()))
    }

    /// The leaves of a call's `args`, whose callee takes them as `params`.
    pub(super) fn arguments(
        &mut self,
        params: &[HirType],
        args: &[&HirExpr],
    ) -> Result<Vec<Leaf>, LoweringError> {
        let mut leaves = Vec::with_capacity(args.len());
        for (index, arg) in args.iter().enumerate() {
            let writes = params.get(index).is_some_and(is_mutable_borrow);
            leaves.push(match writes && !is_mutable_borrow(&arg.ty) {
                // A method's receiver is borrowed by the call.
                true => match self.lend_place(arg)? {
                    Some(borrow) => borrow,
                    None => return Err(self.refuse(UNKNOWN_BORROW, arg.span)),
                },
                false if writes => self.held(arg)?,
                false => self.leaf(arg)?,
            });
        }
        Ok(leaves)
    }

    /// `index == at` for the element `at` of a sequence.
    pub(super) fn is_at(&mut self, index: &Leaf, at: usize, span: Span) -> Leaf {
        let op = Op::Binary {
            op: BinaryOp::Equal,
            left: index.clone(),
            right: integer_leaf(at as i128, index.value_ty(), span),
        };
        self.push(&HirType::Bool, span, op)
    }

    /// Which place the borrow `leaf` is of, and each it may be, its positions filled in.
    fn lent_places(
        &self,
        leaf: &Leaf,
        span: Span,
    ) -> Result<(Leaf, Vec<(usize, HirExpr)>), LoweringError> {
        let (which, mut places) = match lent_place(leaf) {
            Some(place) => (Leaf::Unset, vec![(0, place.clone())]),
            None => self.chosen_places(leaf, span)?,
        };
        if let Some(known) = integer_value(&which) {
            places.retain(|(at, _)| *at as i128 == known);
        }
        // The borrow checker keeps a borrow inside the scope of what it borrows.
        let lives =
            |place: &HirExpr| local_root(place).is_some_and(|name| self.aliases.contains_key(name));
        if !places.iter().all(|(_, place)| lives(place)) {
            return Err(self.refuse("a `&mut` of a value that is gone", span));
        }
        Ok((which, places))
    }
}
