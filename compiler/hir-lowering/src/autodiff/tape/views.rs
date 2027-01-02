//! Borrows a path chose, and parts of a sequence.
//!
//! A borrow is taken again in the reverse pass instead of stored, so one that leaves a branch
//! or a loop has to be written as an expression of values a slot can hold. It is held as a
//! *view*: an aggregate whose parts are which of the known places it borrows ([`WHICH`]) and
//! every run-time scalar each place reads. Two views are then joined like any other aggregate,
//! part by part. Reading one writes `if which == 0 { &a } else { &b }` out again.
//!
//! Part of a sequence is held as where its elements are ([`OF`]: a view, or an array the body
//! built), its start and its length. A slice of a slice adds the two starts, so a loop that
//! drops an element per iteration carries two numbers.

use std::collections::{HashMap, HashSet};

use ast_types::{BinaryOp, UnaryOp};
use neuro_hir::{HirExpr, HirExprKind, HirStmt, HirTensorAxis, HirType};
use shared_types::Span;

use crate::LoweringError;
use crate::autodiff::emit;
use crate::extents::panic_text;

use super::borrows::{is_borrow, is_mutable_borrow, lent, lent_place};
use super::calls::{SLICE_METHOD, builtin_call, slice_view};
use super::leaf::{MAX_ARRAY_PARTS, Step, is_copied_field, place_of};
use super::positions::{bool_leaf, integer_leaf, integer_value};
use super::sequences::values_of;
use super::{HIDDEN_PREFIX, Leaf, Linearizer, Op};

/// The part of a view holding which of its places it borrows.
const WHICH: &str = "which";

/// The prefix of the parts of a view that belong to one place: `&2` holds the binding place 2
/// is rooted at, and `&2.0` the first value it reads.
const PLACE_PREFIX: &str = "&";

/// The parts of a slice: what its elements are part of, the first of them, and how many.
const OF: &str = "of";
const START: &str = "start";
const LENGTH: &str = "length";

/// How many borrows deep a view may hold another. A loop walking down a tree goes one deeper
/// on every pass, and no number of passes would settle it.
const MAX_DEPTH: usize = 4;

/// How many steps a `&mut` a path chose may be from its binding, for the same reason.
const MAX_STEPS: usize = 16;

const SLICE_RANGE: &str = "slice range out of bounds";
const SLICE_INDEX: &str = "slice index out of bounds";

const ENDLESS: &str = "a borrow a loop moves deeper into what it borrowed on every iteration";
const LOCAL_ROOT: &str =
    "a collection made inside a branch or a loop, or a borrow of one, carried out of it";
const MIXED_SOURCES: &str = "a slice that is part of an array the body built on one path and of another sequence on another";

/// How the tape got a borrow it bound.
#[derive(Clone)]
enum Made {
    /// As this expression.
    Borrow(HirExpr),
    /// From this view, written out.
    View(Leaf),
    /// It is no borrow but the storage given to an aggregate the body built.
    Whole(Leaf),
}

#[derive(Default)]
pub(super) struct Views {
    /// Every place some view borrows, the values it reads left open.
    places: Vec<HirExpr>,
    made: HashMap<String, Made>,
}

fn part<'l>(leaf: &'l Leaf, wanted: &str) -> Option<&'l Leaf> {
    let Leaf::Built { parts, ty } = leaf else {
        return None;
    };
    let borrowed = matches!(ty, HirType::Reference { .. });
    let (_, part) = parts.iter().find(|(name, _)| borrowed && name == wanted)?;
    Some(part)
}

/// Whether `leaf` is a shared borrow a path chose.
pub(super) fn is_view(leaf: &Leaf) -> bool {
    !is_borrow(leaf) && part(leaf, WHICH).is_some()
}

/// What the elements of a slice are part of, its start and its length.
pub(super) fn slice_parts(leaf: &Leaf) -> Option<(&Leaf, &Leaf, &Leaf)> {
    Some((part(leaf, OF)?, part(leaf, START)?, part(leaf, LENGTH)?))
}

/// Whether the part `name` holds the binding a place of a view is rooted at, which no slot can
/// stand for.
pub(super) fn is_root(name: &str) -> bool {
    name.strip_prefix(PLACE_PREFIX)
        .is_some_and(|rest| !rest.contains('.'))
}

fn hole(at: usize) -> String {
    format!("{PLACE_PREFIX}{at}")
}

fn element_of(ty: &HirType) -> Option<&HirType> {
    match ty.referent() {
        HirType::Array { element, .. } | HirType::Slice(element) => Some(element),
        HirType::Collection { args, .. } => args.first(),
        _ => None,
    }
}

fn shared(inner: HirType) -> HirType {
    HirType::Reference {
        inner: Box::new(inner),
        mutable: false,
    }
}

/// A view or a slice nested in `leaf`, at most how deep.
fn depth(leaf: &Leaf) -> usize {
    match leaf {
        Leaf::Built { parts, .. } => {
            let inner = parts.iter().map(|(_, part)| depth(part)).max();
            inner.unwrap_or_default() + usize::from(is_view(leaf))
        }
        _ => 0,
    }
}

fn leaf_of(expr: &HirExpr) -> Leaf {
    match &expr.kind {
        HirExprKind::Variable(name) => Leaf::Var {
            name: name.clone(),
            ty: expr.ty.clone(),
        },
        _ => Leaf::Const(expr.clone()),
    }
}

/// What a rebuilt place has instead of a node, `None` to go on into the node.
type Replace<'a> = &'a mut dyn FnMut(&HirExpr) -> Option<HirExpr>;

/// `expr`, a place or a borrow of one, with the nodes `replace` names replaced and no spans, so
/// that one place written twice is equal. `None` for an expression that is neither.
fn rebuilt(expr: &HirExpr, replace: Replace<'_>) -> Option<HirExpr> {
    if let Some(replaced) = replace(expr) {
        return Some(replaced);
    }
    let mut inner = |expr: &HirExpr| rebuilt(expr, replace).map(Box::new);
    let kind = match &expr.kind {
        HirExprKind::Variable(_) | HirExprKind::Literal(_) => expr.kind.clone(),
        HirExprKind::FieldAccess { object, field } => HirExprKind::FieldAccess {
            object: inner(object)?,
            field: field.clone(),
        },
        HirExprKind::TupleIndex { object, index } => HirExprKind::TupleIndex {
            object: inner(object)?,
            index: *index,
        },
        HirExprKind::NewtypeAccess { object } => HirExprKind::NewtypeAccess {
            object: inner(object)?,
        },
        HirExprKind::Index { object, index } => HirExprKind::Index {
            object: inner(object)?,
            index: inner(index)?,
        },
        HirExprKind::TensorIndex { object, axes } => {
            let mut at = Vec::with_capacity(axes.len());
            for axis in axes {
                at.push(match axis {
                    HirTensorAxis::Position(axis) => HirTensorAxis::Position(*inner(axis)?),
                    HirTensorAxis::Flat(axis) => HirTensorAxis::Flat(*inner(axis)?),
                    _ => return None,
                });
            }
            HirExprKind::TensorIndex {
                object: inner(object)?,
                axes: at,
            }
        }
        HirExprKind::Reference { operand, mutable } => {
            let operand = inner(operand)?;
            match operand.kind {
                HirExprKind::Deref { operand } => return Some(*operand),
                _ => HirExprKind::Reference {
                    operand,
                    mutable: *mutable,
                },
            }
        }
        HirExprKind::Deref { operand } => {
            let operand = inner(operand)?;
            match operand.kind {
                HirExprKind::Reference { operand, .. } => return Some(*operand),
                _ => HirExprKind::Deref { operand },
            }
        }
        HirExprKind::SliceCoerce { value } => HirExprKind::SliceCoerce {
            value: inner(value)?,
        },
        HirExprKind::Range {
            start,
            end,
            inclusive,
        } => HirExprKind::Range {
            start: inner(start)?,
            end: inner(end)?,
            inclusive: *inclusive,
        },
        HirExprKind::Call { callee, args } => {
            let HirExprKind::FieldAccess { .. } = callee.kind else {
                return None;
            };
            let mut passed = Vec::with_capacity(args.len());
            for arg in args {
                passed.push(*inner(arg)?);
            }
            HirExprKind::Call {
                callee: inner(callee)?,
                args: passed,
            }
        }
        // A payload read, whose arms are generated and bear the span of the whole.
        HirExprKind::Match { scrutinee, arms } => {
            let mut arms = arms.clone();
            for arm in &mut arms {
                arm.body = match &arm.body.kind {
                    HirExprKind::Variable(_) => {
                        HirExpr::new(arm.body.kind.clone(), arm.body.ty.clone(), NOWHERE)
                    }
                    _ => panic_text(super::leaf::WRONG_VARIANT, NOWHERE),
                };
            }
            HirExprKind::Match {
                scrutinee: inner(scrutinee)?,
                arms,
            }
        }
        _ => return None,
    };
    Some(HirExpr::new(kind, expr.ty.clone(), NOWHERE))
}

const NOWHERE: Span = Span { start: 0, end: 0 };

impl<'f> Linearizer<'f> {
    /// Remember how the borrow `name` was made, when it can be made again at will. One that a
    /// function returned cannot.
    pub(super) fn note_borrow(&mut self, name: &str, made: &HirExpr) {
        let called = matches!(&made.kind, HirExprKind::Call { callee, .. }
            if !matches!(callee.kind, HirExprKind::FieldAccess { .. }));
        if !called && !is_mutable_borrow(&made.ty) {
            let made = Made::Borrow(made.clone());
            let _ = self.views.made.insert(name.to_string(), made);
        }
    }

    /// Remember that the binding `whole` is the storage given to `built`.
    pub(super) fn note_whole(&mut self, whole: &Leaf, built: Leaf) {
        if let Some(name) = whole.var_name() {
            let made = Made::Whole(built);
            let _ = self.views.made.insert(name.to_string(), made);
        }
    }

    /// The view or the aggregate `leaf` was written out from, or `leaf` itself.
    fn resolved(&self, leaf: &Leaf) -> Leaf {
        match leaf.var_name().and_then(|name| self.views.made.get(name)) {
            Some(Made::View(leaf) | Made::Whole(leaf)) => leaf.clone(),
            _ => leaf.clone(),
        }
    }

    /// Whether `leaf` stands for storage no slot can hold and no parts can replace.
    fn is_lent(&self, leaf: &Leaf) -> bool {
        match leaf {
            Leaf::Built { .. } => is_view(leaf) || slice_parts(leaf).is_some(),
            Leaf::Var { .. } | Leaf::Const(_) => match leaf.value_ty() {
                HirType::Collection { .. } | HirType::Slice(_) | HirType::Newtype { .. } => true,
                HirType::Array { size, .. } => *size > MAX_ARRAY_PARTS && !self.reaches_wrt(leaf),
                _ => false,
            },
            Leaf::Function { .. } | Leaf::Unset => false,
        }
    }

    /// Whether `a` and `b` are joined as views, and then whether as slices.
    pub(super) fn joined_as(&self, a: &Leaf, b: &Leaf) -> Option<bool> {
        if is_borrow(a) || is_borrow(b) {
            return Some(false);
        }
        if !self.is_lent(a) && !self.is_lent(b) {
            return None;
        }
        let is_slice = |leaf: &Leaf| matches!(leaf.value_ty(), HirType::Slice(_));
        let set = *a != Leaf::Unset && *b != Leaf::Unset;
        // What slices are part of, already views.
        let source = |leaf: &Leaf| *leaf == Leaf::Unset || (is_view(leaf) && is_slice(leaf));
        if source(a) && source(b) {
            return Some(false);
        }
        let sliced = is_slice(a) || is_slice(b) || (set && a.value_ty() != b.value_ty());
        if !sliced && (values_of(a).is_some() || values_of(b).is_some()) {
            return None;
        }
        Some(sliced)
    }

    /// `leaf` as the view or, when `sliced`, the slice that [`Self::joined_as`] asks for.
    pub(super) fn viewed(
        &mut self,
        leaf: &Leaf,
        sliced: bool,
        span: Span,
    ) -> Result<Leaf, LoweringError> {
        match (leaf, sliced) {
            (Leaf::Unset, _) => Ok(Leaf::Unset),
            (_, true) => self.as_slice(leaf, span),
            (_, false) => self.view(leaf, span),
        }
    }

    /// `leaf` as a view of one place.
    fn view(&mut self, leaf: &Leaf, span: Span) -> Result<Leaf, LoweringError> {
        if let Some(place) = lent_place(leaf) {
            return self.lent_view(place, span);
        }
        let leaf = self.resolved(leaf);
        if matches!(leaf, Leaf::Built { .. }) {
            return Ok(leaf);
        }
        let Some(place) = place_of(&leaf, span) else {
            return Err(self.malformed("a borrow of a value with no place"));
        };
        let borrow = match &place.ty {
            HirType::Reference { .. } => place,
            ty => {
                let ty = shared(ty.clone());
                let kind = HirExprKind::Reference {
                    operand: Box::new(place),
                    mutable: false,
                };
                HirExpr::new(kind, ty, span)
            }
        };
        let mut open = Vec::new();
        let mut root = None;
        let place = self.opened(&borrow, &mut open, &mut root);
        let Some(place) = place else {
            return Err(self.refuse("a borrow of this value carried out of a branch", span));
        };
        if open.iter().map(depth).max().unwrap_or_default() >= MAX_DEPTH {
            return Err(self.refuse(ENDLESS, span));
        }
        let ty = place.ty.clone();
        Ok(self.view_of(place, ty, open, root.unwrap_or(Leaf::Unset)))
    }

    /// The view of type `ty` of `place`, which reads `open`.
    fn view_of(&mut self, place: HirExpr, ty: HirType, open: Vec<Leaf>, root: Leaf) -> Leaf {
        let places = &mut self.views.places;
        let at = places
            .iter()
            .position(|known| *known == place)
            .unwrap_or_else(|| {
                places.push(place);
                places.len() - 1
            });
        let marker = format!("{PLACE_PREFIX}{at}");
        let which = integer_leaf(at as i128, &HirType::U32, NOWHERE);
        let mut parts = vec![(WHICH.to_string(), which)];
        for (index, value) in open.into_iter().enumerate() {
            parts.push((format!("{marker}.{index}"), value));
        }
        parts.push((marker, root));
        Leaf::Built { parts, ty }
    }

    /// `&mut place` as a view of one place. Its root is a binding's key and no value, so the
    /// part that stands for it only says the place is there.
    fn lent_view(&mut self, place: &HirExpr, span: Span) -> Result<Leaf, LoweringError> {
        let mut open = Vec::new();
        let mut steps = 0;
        let fixed = rebuilt(place, &mut |node| {
            steps += 1;
            match &node.kind {
                HirExprKind::Variable(name) if name.contains(HIDDEN_PREFIX) => {
                    Some(HirExpr::new(node.kind.clone(), node.ty.clone(), NOWHERE))
                }
                HirExprKind::Variable(_) | HirExprKind::Literal(_) => {
                    open.push(leaf_of(node));
                    let name = HirExprKind::Variable(hole(open.len() - 1));
                    Some(HirExpr::new(name, node.ty.clone(), NOWHERE))
                }
                _ => None,
            }
        });
        let Some(fixed) = fixed else {
            return Err(self.malformed("a `&mut` of a value with no place"));
        };
        if steps > MAX_STEPS {
            return Err(self.refuse(ENDLESS, span));
        }
        let ty = lent(fixed.clone()).ty;
        Ok(self.view_of(fixed, ty, open, bool_leaf(true, NOWHERE)))
    }

    /// Which place the `&mut` a path chose is of, and each it may be.
    pub(super) fn chosen_places(
        &self,
        borrow: &Leaf,
        span: Span,
    ) -> Result<(Leaf, Vec<(usize, HirExpr)>), LoweringError> {
        let (Some(which), Leaf::Built { parts, .. }) = (part(borrow, WHICH), borrow) else {
            return Err(self.malformed("a `&mut` that borrows no place"));
        };
        let mut places = Vec::new();
        for (name, _) in parts.iter().filter(|(name, _)| is_root(name)) {
            let (at, place) = self.known_place(name)?;
            let place = rebuilt(place, &mut |node| {
                let HirExprKind::Variable(hole) = &node.kind else {
                    return None;
                };
                let index = hole.strip_prefix(PLACE_PREFIX)?;
                let value = part(borrow, &format!("{name}.{index}"))?;
                Some(emit::operand(value, span))
            });
            let Some(mut place) = place else {
                return Err(self.malformed("a place that cannot be borrowed again"));
            };
            place.span = span;
            places.push((at, place));
        }
        Ok((which.clone(), places))
    }

    /// The place the part `name` of a view stands for, and its number.
    fn known_place(&self, name: &str) -> Result<(usize, &HirExpr), LoweringError> {
        let at: usize = name[PLACE_PREFIX.len()..].parse().unwrap_or(usize::MAX);
        match self.views.places.get(at) {
            Some(place) => Ok((at, place)),
            None => Err(self.malformed("a view of an unknown place")),
        }
    }

    /// `expr` down to the binding it is rooted at, each scalar or view it reads moved to `open`.
    fn opened(
        &self,
        expr: &HirExpr,
        open: &mut Vec<Leaf>,
        root: &mut Option<Leaf>,
    ) -> Option<HirExpr> {
        rebuilt(expr, &mut |node| {
            let value = match &node.kind {
                HirExprKind::Variable(name) if !is_copied_field(&node.ty) => {
                    match self.views.made.get(name) {
                        Some(Made::Borrow(made)) => return self.opened(made, open, root),
                        Some(Made::View(view)) => view.clone(),
                        Some(Made::Whole(_)) | None => {
                            *root = Some(leaf_of(node));
                            return None;
                        }
                    }
                }
                HirExprKind::Variable(_) => leaf_of(node),
                HirExprKind::Literal(_) if is_copied_field(&node.ty) => leaf_of(node),
                _ => return None,
            };
            open.push(value);
            let name = HirExprKind::Variable(hole(open.len() - 1));
            Some(HirExpr::new(name, node.ty.clone(), NOWHERE))
        })
    }

    /// The sequence `leaf` as the part of one that is all of it, or the part it already is.
    pub(super) fn as_slice(&mut self, leaf: &Leaf, span: Span) -> Result<Leaf, LoweringError> {
        let leaf = self.resolved(leaf);
        if slice_parts(&leaf).is_some() {
            return Ok(leaf);
        }
        let made = leaf.var_name().and_then(|name| self.views.made.get(name));
        if let Some(Made::Borrow(made)) = made
            && let HirExprKind::Call { callee, args } = &made.kind
            && let HirExprKind::FieldAccess { object, field } = &callee.kind
            && field == SLICE_METHOD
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
            ] = args.as_slice()
        {
            let (object, start, end) = (leaf_of(object), leaf_of(start), leaf_of(end));
            let inclusive = *inclusive;
            let whole = self.as_slice(&object, span)?;
            let (start, end) = self.range(&start, &end, inclusive, span);
            return self.sliced(&whole, &start, &end, span);
        }
        let Some(element) = element_of(leaf.ty()).cloned() else {
            return Err(self.malformed("a slice of a value that holds no elements"));
        };
        let slice = shared(HirType::Slice(Box::new(element)));
        let length = self.length(&leaf, span)?;
        let of = match &leaf {
            Leaf::Built { .. } => leaf,
            _ if self.reaches_wrt(&leaf) => self.expand(&leaf, span)?,
            _ => match self.view(&leaf, span)? {
                // Of whatever sequences its places are, it is joined with any other.
                Leaf::Built { parts, .. } => Leaf::Built {
                    parts,
                    ty: slice.clone(),
                },
                other => other,
            },
        };
        let start = integer_leaf(0, &HirType::U64, span);
        Ok(Leaf::Built {
            parts: vec![
                (OF.to_string(), of),
                (START.to_string(), start),
                (LENGTH.to_string(), length),
            ],
            ty: slice,
        })
    }

    /// The bounds of `start..end` as `u64`, the end exclusive.
    fn range(&mut self, start: &Leaf, end: &Leaf, inclusive: bool, span: Span) -> (Leaf, Leaf) {
        let start = self.as_position(start, span);
        let mut end = self.as_position(end, span);
        if inclusive {
            let one = integer_leaf(1, &HirType::U64, span);
            end = self.position_op(BinaryOp::Add, &end, &one, span);
        }
        (start, end)
    }

    fn as_position(&mut self, leaf: &Leaf, span: Span) -> Leaf {
        match integer_value(leaf) {
            Some(value) if value >= 0 => integer_leaf(value, &HirType::U64, span),
            _ if *leaf.ty() == HirType::U64 => leaf.clone(),
            _ => self.push(&HirType::U64, span, Op::Convert(leaf.clone())),
        }
    }

    /// `left op right` on two positions, worked out here when both are known.
    fn position_op(&mut self, op: BinaryOp, left: &Leaf, right: &Leaf, span: Span) -> Leaf {
        let known = (integer_value(left), integer_value(right));
        let folded = match (op, known) {
            (BinaryOp::Add, (Some(a), Some(b))) => a.checked_add(b),
            (BinaryOp::Subtract, (Some(a), Some(b))) => a.checked_sub(b).filter(|v| *v >= 0),
            (BinaryOp::Add, (Some(0), None)) => return right.clone(),
            (BinaryOp::Add | BinaryOp::Subtract, (None, Some(0))) => return left.clone(),
            _ => None,
        };
        if let Some(value) = folded {
            return integer_leaf(value, &HirType::U64, span);
        }
        let op = Op::Binary {
            op,
            left: left.clone(),
            right: right.clone(),
        };
        self.push(&HirType::U64, span, op)
    }

    /// Elements `start..end` of the slice `whole`, which has them.
    pub(super) fn sliced(
        &mut self,
        whole: &Leaf,
        start: &Leaf,
        end: &Leaf,
        span: Span,
    ) -> Result<Leaf, LoweringError> {
        let Some((of, first, _)) = slice_parts(whole) else {
            return Err(self.malformed("a part of a value that is no slice"));
        };
        let of = of.clone();
        let first = self.position_op(BinaryOp::Add, &first.clone(), start, span);
        let length = self.position_op(BinaryOp::Subtract, end, start, span);
        Ok(Leaf::Built {
            parts: vec![
                (OF.to_string(), of),
                (START.to_string(), first),
                (LENGTH.to_string(), length),
            ],
            ty: whole.ty().clone(),
        })
    }

    /// `value.slice(start..end)`, which panics as the method does.
    pub(super) fn sliced_checked(
        &mut self,
        value: &Leaf,
        (start, end): (&Leaf, &Leaf),
        inclusive: bool,
        span: Span,
    ) -> Result<Leaf, LoweringError> {
        let whole = self.as_slice(value, span)?;
        let length = self.length(&whole, span)?;
        let (start, end) = self.range(start, end, inclusive, span);
        self.require(&start, BinaryOp::LessEqual, &end, SLICE_RANGE, span);
        self.require(&end, BinaryOp::LessEqual, &length, SLICE_RANGE, span);
        let part = self.sliced(&whole, &start, &end, span)?;
        self.settled(&part, span)
    }

    /// Panic with `message` unless `left op right`, where `op` is `<` or `<=`. It is one
    /// operation of the tape and no branch, since the path it stops has no derivative.
    fn require(&mut self, left: &Leaf, op: BinaryOp, right: &Leaf, message: &str, span: Span) {
        if let (Some(a), Some(b)) = (integer_value(left), integer_value(right))
            && (a < b || (a == b && op == BinaryOp::LessEqual))
        {
            return;
        }
        let holds = Op::Binary {
            op,
            left: left.clone(),
            right: right.clone(),
        };
        let holds = self.push(&HirType::Bool, span, holds);
        let fails = HirExprKind::Unary {
            op: UnaryOp::Not,
            operand: Box::new(emit::operand(&holds, span)),
        };
        let check = HirExprKind::If {
            condition: Box::new(HirExpr::new(fails, HirType::Bool, span)),
            then_block: vec![HirStmt::Expr(panic_text(message, span))],
            else_if_blocks: Vec::new(),
            else_block: None,
        };
        let check = HirExpr::new(check, HirType::Void, span);
        let _ = self.push(&HirType::Void, span, Op::Constant(check));
    }

    /// Element `index`, of type `ty`, of the slice `slice` of an array the body built.
    pub(super) fn slice_element(
        &mut self,
        slice: &Leaf,
        index: &Leaf,
        ty: &HirType,
        span: Span,
    ) -> Result<Leaf, LoweringError> {
        let Some((of, start, length)) = slice_parts(slice) else {
            return Err(self.malformed("an element of a value that is no slice"));
        };
        let (of, start, length) = (of.clone(), start.clone(), length.clone());
        let index = self.as_position(index, span);
        self.require(&index, BinaryOp::Less, &length, SLICE_INDEX, span);
        let at = self.position_op(BinaryOp::Add, &start, &index, span);
        self.project(&of, Step::Element(&at), ty, span)
    }

    /// `leaf` as the tape reads it: a view written out as a borrow, and any other value as it is.
    pub(super) fn settled(&mut self, leaf: &Leaf, span: Span) -> Result<Leaf, LoweringError> {
        let outside = slice_parts(leaf).is_some_and(|(of, _, _)| is_view(of));
        if !outside && !is_view(leaf) {
            return Ok(leaf.clone());
        }
        let borrow = self.written_out(leaf, span)?;
        let ty = borrow.ty.clone();
        let held = self.push(&ty, span, Op::Constant(borrow));
        if let Some(name) = held.var_name() {
            let made = Made::View(leaf.clone());
            let _ = self.views.made.insert(name.to_string(), made);
        }
        Ok(held)
    }

    /// A view or a slice of one as an expression. What it reads for a place it does not borrow
    /// is never evaluated, since it may be a position of an empty sequence.
    fn written_out(&self, leaf: &Leaf, span: Span) -> Result<HirExpr, LoweringError> {
        let Some((of, start, length)) = slice_parts(leaf) else {
            return self.chosen(leaf, None, span);
        };
        let whole = self.chosen(of, Some(leaf.ty()), span)?;
        let first = emit::operand(start, span);
        let end = match integer_value(start) {
            Some(0) => emit::operand(length, span),
            _ => {
                let kind = HirExprKind::Binary {
                    op: BinaryOp::Add,
                    left: Box::new(first.clone()),
                    right: Box::new(emit::operand(length, span)),
                };
                HirExpr::new(kind, HirType::U64, span)
            }
        };
        let range = HirExprKind::Range {
            start: Box::new(first),
            end: Box::new(end),
            inclusive: false,
        };
        let range = HirExpr::new(range, HirType::Void, span);
        Ok(builtin_call(
            whole,
            SLICE_METHOD,
            vec![range],
            leaf.ty(),
            span,
        ))
    }

    fn chosen(
        &self,
        view: &Leaf,
        slice: Option<&HirType>,
        span: Span,
    ) -> Result<HirExpr, LoweringError> {
        let (Some(which), Leaf::Built { parts, .. }) = (part(view, WHICH), view) else {
            return Err(self.malformed("a view that borrows no place"));
        };
        let known = integer_value(which);
        let mut chosen: Option<HirExpr> = None;
        for (name, _) in parts.iter().filter(|(name, _)| is_root(name)) {
            let (at, place) = self.known_place(name)?;
            if known.is_some_and(|known| known != at as i128) {
                continue;
            }
            let mut failure = None;
            let borrow = rebuilt(place, &mut |node| {
                let HirExprKind::Variable(hole) = &node.kind else {
                    return None;
                };
                let index = hole.strip_prefix(PLACE_PREFIX)?;
                let value = part(view, &format!("{name}.{index}"))?;
                if !is_view(value) && slice_parts(value).is_none() {
                    return Some(emit::operand(value, span));
                }
                match self.written_out(value, span) {
                    Ok(written) => Some(written),
                    Err(error) => {
                        failure = Some(error);
                        Some(node.clone())
                    }
                }
            });
            if let Some(error) = failure {
                return Err(error);
            }
            let Some(mut borrow) = borrow else {
                return Err(self.malformed("a place that cannot be borrowed again"));
            };
            borrow.span = span;
            if let Some(ty) = slice
                && !matches!(borrow.ty.referent(), HirType::Slice(_))
            {
                borrow = slice_view(borrow, ty);
            }
            chosen = Some(match chosen {
                None => borrow,
                Some(others) => {
                    let wanted = integer_leaf(at as i128, &HirType::U32, span);
                    let test = HirExprKind::Binary {
                        op: BinaryOp::Equal,
                        left: Box::new(emit::operand(which, span)),
                        right: Box::new(emit::operand(&wanted, span)),
                    };
                    let ty = borrow.ty.clone();
                    let kind = HirExprKind::If {
                        condition: Box::new(HirExpr::new(test, HirType::Bool, span)),
                        then_block: vec![HirStmt::Expr(borrow)],
                        else_if_blocks: Vec::new(),
                        else_block: Some(vec![HirStmt::Expr(others)]),
                    };
                    HirExpr::new(kind, ty, span)
                }
            });
        }
        chosen.ok_or_else(|| self.malformed("a view that borrows no place"))
    }

    /// The slice `leaf` with what it is part of held as `other`'s is, so the two join by parts.
    pub(super) fn sourced_alike(
        &mut self,
        leaf: &Leaf,
        other: &Leaf,
        span: Span,
    ) -> Result<Leaf, LoweringError> {
        let (Some((of, start, length)), Some((others, _, _))) =
            (slice_parts(leaf), slice_parts(other))
        else {
            return Ok(leaf.clone());
        };
        let (mut of, start, length) = (of.clone(), start.clone(), length.clone());
        if is_view(&of) && is_view(others) {
            return Ok(leaf.clone());
        }
        // An array of the caller's is the array of its elements.
        let places = &self.views.places;
        let size = |of: &Leaf| {
            let ty = match part(of, WHICH) {
                Some(which) => &places.get(usize::try_from(integer_value(which)?).ok()?)?.ty,
                None => of.ty(),
            };
            match ty.referent() {
                HirType::Array { size, .. } => Some(*size),
                _ => None,
            }
        };
        let sizes = (size(&of), size(others));
        let both_held = !is_view(&of) && !is_view(others);
        let longest = match sizes {
            (Some(here), Some(there)) if here == there && both_held => return Ok(leaf.clone()),
            (Some(here), Some(there)) => here.max(there),
            (None, None) if both_held => return Ok(leaf.clone()),
            _ => return Err(self.refuse(MIXED_SOURCES, span)),
        };
        if is_view(&of) {
            let whole = self.settled(&of, span)?;
            of = self.expand(&whole, span)?;
        }
        // The shorter one has no value at the rest, which no path reads.
        let mut of = self.solid(&of, span)?;
        if let Leaf::Built {
            ty: HirType::Array { size, .. },
            ..
        } = &mut of
        {
            *size = longest;
        }
        Ok(self.resliced(leaf, of, start, length))
    }

    /// Part of an array the body built, as storage a call can be lent.
    pub(super) fn solid_slice(
        &mut self,
        slice: &Leaf,
        [of, start, length]: [&Leaf; 3],
        span: Span,
    ) -> Result<Leaf, LoweringError> {
        let whole = self.solid(of, span)?;
        let ty = whole.ty().clone();
        let whole = self.push(&ty, span, Op::Constant(emit::operand(&whole, span)));
        let view = self.view(&whole, span)?;
        let part = self.resliced(slice, view, start.clone(), length.clone());
        self.settled(&part, span)
    }

    /// The part `name` of an aggregate of type `of`, written out as `part`, as its owner holds
    /// it: read through the borrow a view gave when the aggregate owns it.
    pub(super) fn as_held(&self, of: &HirType, name: &str, part: Leaf, span: Span) -> Leaf {
        let declared = match of {
            HirType::Struct(owner) => self.functions.structs.get(owner.as_str()).and_then(|s| {
                let field = s.fields.iter().find(|field| field.name == name);
                field.map(|field| &field.ty)
            }),
            HirType::Tuple(elements) => name.parse().ok().and_then(|at: usize| elements.get(at)),
            HirType::Array { element, .. } => Some(&**element),
            _ => None,
        };
        match (declared, place_of(&part, span)) {
            (Some(declared), Some(place))
                if matches!(place.ty, HirType::Reference { .. })
                    && !matches!(declared, HirType::Reference { .. }) =>
            {
                let operand = Box::new(place);
                let kind = HirExprKind::Deref { operand };
                Leaf::Const(HirExpr::new(kind, declared.clone(), span))
            }
            _ => part,
        }
    }

    fn resliced(&self, slice: &Leaf, of: Leaf, start: Leaf, length: Leaf) -> Leaf {
        Leaf::Built {
            parts: vec![
                (OF.to_string(), of),
                (START.to_string(), start),
                (LENGTH.to_string(), length),
            ],
            ty: slice.ty().clone(),
        }
    }

    /// The view `state`, which a loop carries, as a slice: what it borrows goes on through the
    /// loop's slots, and `entered` is what it was before the loop.
    pub(super) fn carried_slice(
        &mut self,
        state: &Leaf,
        entered: &Leaf,
        span: Span,
    ) -> Result<Leaf, LoweringError> {
        let whole = self.as_slice(entered, span)?;
        match slice_parts(&whole) {
            Some((_, start, length)) if is_view(state) => {
                Ok(self.resliced(&whole, state.clone(), start.clone(), length.clone()))
            }
            _ if slice_parts(state).is_some() => Ok(state.clone()),
            _ => Ok(whole),
        }
    }

    /// The binding a place is rooted at, on the one or the two paths that borrow it. Nothing
    /// outside an arm or an iteration can name a binding of its own.
    pub(super) fn joined_root(
        &self,
        sides: [(&Leaf, &HashSet<String>); 2],
        span: Span,
    ) -> Result<Leaf, LoweringError> {
        for (root, local) in sides {
            if root.var_name().is_some_and(|name| local.contains(name)) {
                return Err(self.refuse(LOCAL_ROOT, span));
            }
        }
        let [(a, _), (b, _)] = sides;
        Ok(if *a == Leaf::Unset { b } else { a }.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expr(kind: HirExprKind, ty: HirType, at: usize) -> HirExpr {
        HirExpr::new(kind, ty, Span::new(at, at + 1))
    }

    /// `&rows[index].items`, written at `at`.
    fn items_of(index: &str, at: usize) -> HirExpr {
        let row = HirType::Struct("Row".to_string());
        let items = HirType::Collection {
            kind: neuro_hir::HirCollectionKind::Vec,
            args: vec![HirType::F32],
        };
        let rows = HirType::Slice(Box::new(row.clone()));
        let rows = expr(HirExprKind::Variable("rows".to_string()), shared(rows), at);
        let index = expr(HirExprKind::Variable(index.to_string()), HirType::U64, at);
        let element = HirExprKind::Index {
            object: Box::new(rows),
            index: Box::new(index),
        };
        let field = HirExprKind::FieldAccess {
            object: Box::new(expr(element, row, at)),
            field: "items".to_string(),
        };
        let borrow = HirExprKind::Reference {
            operand: Box::new(expr(field, items.clone(), at)),
            mutable: false,
        };
        expr(borrow, shared(items), at)
    }

    /// A loop settles only because the place it borrows at each position is one place.
    #[test]
    fn a_place_read_at_two_positions_is_one_place() {
        let opened = |index: &str, at: usize| {
            let mut open = Vec::new();
            let place = rebuilt(&items_of(index, at), &mut |node| match &node.kind {
                HirExprKind::Variable(name) if node.ty == HirType::U64 => {
                    open.push(name.clone());
                    let hole = HirExprKind::Variable(hole(0));
                    Some(HirExpr::new(hole, HirType::U64, NOWHERE))
                }
                _ => None,
            });
            (place.expect("a place"), open)
        };
        let (first, read) = opened("i", 3);
        let (second, other) = opened("j", 90);
        assert_eq!(first, second);
        assert_eq!(
            (read, other),
            (vec!["i".to_string()], vec!["j".to_string()])
        );
    }

    #[test]
    fn a_borrow_read_through_is_the_place_itself() {
        let borrow = items_of("i", 0);
        let ty = borrow.ty.referent().clone();
        let read = HirExprKind::Deref {
            operand: Box::new(borrow.clone()),
        };
        let again = HirExprKind::Reference {
            operand: Box::new(expr(read, ty, 7)),
            mutable: false,
        };
        let again = expr(again, borrow.ty.clone(), 7);
        let plain = |expr: &HirExpr| rebuilt(expr, &mut |_| None);
        assert_eq!(plain(&again), plain(&borrow));
    }
}
