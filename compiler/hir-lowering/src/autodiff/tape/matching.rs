//! `match` and `val ... else`: a branch per arm, tried in order. A pattern's tests and
//! bindings read the parts of the matched value, so a payload the body computed is
//! differentiated through like any other tape value.

use ast_types::BinaryOp;
use neuro_hir::{
    HirExpr, HirExprKind, HirMatchArm, HirMatchBinding, HirMatchTest, HirPatternStep, HirStmt,
    HirType,
};
use shared_types::{Literal, Span};

use crate::LoweringError;

use super::leaf::{Step, TAG_PART, payload_part, place_of, through_borrow};
use super::positions::{bool_leaf, integer_leaf, integer_value, known_bool};
use super::{Leaf, Linearizer, Op};

/// The variant whose payload the `else |name|` of a `val ... else` binds.
const FAILURE_VARIANT: &str = "Err";

/// The tag `test` requires of the enum value it tests.
fn matched_tag(test: &HirMatchTest) -> Option<u32> {
    match test {
        HirMatchTest::Tag { tag } => Some(*tag),
        HirMatchTest::All(tests) => tests.iter().find_map(matched_tag),
        _ => None,
    }
}

/// What `test` requires of the part `step` reaches.
fn test_of_part<'t>(test: &'t HirMatchTest, step: &HirPatternStep) -> Option<&'t HirMatchTest> {
    match test {
        HirMatchTest::Part { step: at, test } if at == step => Some(test),
        HirMatchTest::All(tests) => tests.iter().find_map(|test| test_of_part(test, step)),
        _ => None,
    }
}

/// `value`, the low bits of a pattern's literal, as a constant of type `ty`.
fn pattern_leaf(value: i64, ty: &HirType, span: Span) -> Leaf {
    let literal = match ty {
        HirType::Bool => return bool_leaf(value != 0, span),
        HirType::Char => match u32::try_from(value).ok().and_then(char::from_u32) {
            Some(scalar) => Literal::Char(scalar),
            None => Literal::Integer(value.into(), None),
        },
        HirType::U64 => Literal::Integer((value as u64).into(), None),
        _ => Literal::Integer(value.into(), None),
    };
    Leaf::Const(HirExpr::new(
        HirExprKind::Literal(literal),
        ty.clone(),
        span,
    ))
}

impl<'f> Linearizer<'f> {
    /// `match scrutinee { arms }`, whose arms give its value when `valued`.
    pub(super) fn match_value(
        &mut self,
        scrutinee: &HirExpr,
        arms: &[HirMatchArm],
        valued: bool,
        span: Span,
    ) -> Result<Option<Leaf>, LoweringError> {
        let value = self.leaf(scrutinee)?;
        self.match_arms(&value, arms, valued, span)
    }

    fn match_arms(
        &mut self,
        value: &Leaf,
        arms: &[HirMatchArm],
        valued: bool,
        span: Span,
    ) -> Result<Option<Leaf>, LoweringError> {
        let Some((arm, rest)) = arms.split_first() else {
            return Err(self.malformed("a `match` no arm of which is taken"));
        };
        let mut taken = self.scoped(&self.aliases.clone(), &mut |this: &mut Self| {
            this.arm_holds(value, arm, span).map(Some)
        })?;
        let mut holds = taken.value.take().unwrap_or(Leaf::Unset);
        if rest.is_empty() {
            // The checker proved the arms exhaustive, so the last one is taken when no other
            // is, unless it matches a variant the body never builds.
            if known_bool(&holds) == Some(false) {
                self.aliases = taken.exit;
                return Ok(valued.then_some(Leaf::Unset));
            }
            holds = bool_leaf(true, span);
        } else {
            self.nodes.extend(taken.nodes);
        }
        self.aliases = taken.exit;
        let taken = holds;
        self.fork(
            taken,
            [
                &mut |this: &mut Self| {
                    this.bind(value, &arm.tests, &arm.bindings, span)?;
                    this.arm_value(&arm.body, valued)
                },
                &mut |this: &mut Self| this.match_arms(value, rest, valued, span),
            ],
            span,
        )
    }

    /// The value of an arm's body, `None` when the `match` has none or the body leaves.
    fn arm_value(&mut self, body: &HirExpr, valued: bool) -> Result<Option<Leaf>, LoweringError> {
        self.arm(std::slice::from_ref(&HirStmt::Expr(body.clone())), valued)
    }

    /// Whether some alternative of `arm` matches `value` and its guard holds.
    fn arm_holds(
        &mut self,
        value: &Leaf,
        arm: &HirMatchArm,
        span: Span,
    ) -> Result<Leaf, LoweringError> {
        let mut holds = bool_leaf(false, span);
        for test in &arm.tests {
            holds = self.either(holds, &mut |this| this.test(value, test, span), span)?;
        }
        let Some(guard) = &arm.guard else {
            return Ok(holds);
        };
        self.both(
            holds,
            &mut |this| {
                this.bind(value, &arm.tests, &arm.bindings, span)?;
                this.leaf(guard)
            },
            span,
        )
    }

    /// `first && second`, the second evaluated only where the first holds.
    pub(super) fn both(
        &mut self,
        first: Leaf,
        second: &mut dyn FnMut(&mut Self) -> Result<Leaf, LoweringError>,
        span: Span,
    ) -> Result<Leaf, LoweringError> {
        let value = self.fork(
            first,
            [
                &mut |this: &mut Self| second(this).map(Some),
                &mut |_: &mut Self| Ok(Some(bool_leaf(false, span))),
            ],
            span,
        )?;
        value.ok_or_else(|| self.malformed("a condition has no value"))
    }

    /// `first || second`, the second evaluated only where the first does not hold.
    pub(super) fn either(
        &mut self,
        first: Leaf,
        second: &mut dyn FnMut(&mut Self) -> Result<Leaf, LoweringError>,
        span: Span,
    ) -> Result<Leaf, LoweringError> {
        let value = self.fork(
            first,
            [
                &mut |_: &mut Self| Ok(Some(bool_leaf(true, span))),
                &mut |this: &mut Self| second(this).map(Some),
            ],
            span,
        )?;
        value.ok_or_else(|| self.malformed("a condition has no value"))
    }

    /// Whether `value` passes `test`.
    fn test(
        &mut self,
        value: &Leaf,
        test: &HirMatchTest,
        span: Span,
    ) -> Result<Leaf, LoweringError> {
        match test {
            HirMatchTest::Wildcard => Ok(bool_leaf(true, span)),
            HirMatchTest::Never => Ok(bool_leaf(false, span)),
            HirMatchTest::All(tests) => self.all(value, tests, matched_tag(test), span),
            HirMatchTest::Part { step, test } => {
                let part = self.part(value, step, None, span)?;
                self.test(&part, test, span)
            }
            HirMatchTest::Tag { tag } => self.has_tag(value, *tag, span),
            HirMatchTest::IntEq { value: wanted } => {
                let value = self.scalar_of(value.clone(), span);
                let wanted = pattern_leaf(*wanted, value.ty(), span);
                Ok(self.compare(BinaryOp::Equal, &value, wanted, span))
            }
            HirMatchTest::IntRange { lo, hi } => {
                let value = self.scalar_of(value.clone(), span);
                let (lo, hi) = (
                    pattern_leaf(*lo, value.ty(), span),
                    pattern_leaf(*hi, value.ty(), span),
                );
                let above = self.compare(BinaryOp::GreaterEqual, &value, lo, span);
                let below = self.compare(BinaryOp::LessEqual, &value, hi, span);
                let op = Op::Binary {
                    op: BinaryOp::And,
                    left: above,
                    right: below,
                };
                Ok(self.push(&HirType::Bool, span, op))
            }
            HirMatchTest::StrEq { value: wanted } => {
                let Some(place) = place_of(value, span) else {
                    return Err(self.malformed("a string pattern over another value"));
                };
                let kind = HirExprKind::Match {
                    scrutinee: Box::new(through_borrow(place)),
                    arms: self.decided_by(
                        HirMatchTest::StrEq {
                            value: wanted.clone(),
                        },
                        span,
                    ),
                };
                let holds = HirExpr::new(kind, HirType::Bool, span);
                Ok(self.push(&HirType::Bool, span, Op::Constant(holds)))
            }
            HirMatchTest::SliceLen { len, exact } => {
                let length = self.length(value, span)?;
                let op = if *exact {
                    BinaryOp::Equal
                } else {
                    BinaryOp::GreaterEqual
                };
                let wanted = integer_leaf((*len).into(), &HirType::U64, span);
                Ok(self.compare(op, &length, wanted, span))
            }
        }
    }

    /// Whether `value` passes every one of `tests`, each made only where the ones before it
    /// hold: a later one may read a part an earlier one proves exists.
    fn all(
        &mut self,
        value: &Leaf,
        tests: &[HirMatchTest],
        tag: Option<u32>,
        span: Span,
    ) -> Result<Leaf, LoweringError> {
        let Some((first, rest)) = tests.split_first() else {
            return Ok(bool_leaf(true, span));
        };
        let holds = match first {
            HirMatchTest::Part { step, test } => {
                let part = self.part(value, step, tag, span)?;
                self.test(&part, test, span)?
            }
            _ => self.test(value, first, span)?,
        };
        if rest.is_empty() {
            return Ok(holds);
        }
        self.both(holds, &mut |this| this.all(value, rest, tag, span), span)
    }

    /// `left op right` on two numbers, `bool`s or `char`s, decided here when both are
    /// constants: the variant a value was just built as selects its arm at compile time.
    fn compare(&mut self, op: BinaryOp, left: &Leaf, right: Leaf, span: Span) -> Leaf {
        if let (Some(a), Some(b)) = (integer_value(left), integer_value(&right)) {
            return bool_leaf(
                match op {
                    BinaryOp::GreaterEqual => a >= b,
                    BinaryOp::LessEqual => a <= b,
                    _ => a == b,
                },
                span,
            );
        }
        if let (Some(a), Some(b), BinaryOp::Equal) = (known_bool(left), known_bool(&right), op) {
            return bool_leaf(a == b, span);
        }
        let op = Op::Binary {
            op,
            left: left.clone(),
            right,
        };
        self.push(&HirType::Bool, span, op)
    }

    /// The arms of a generated `match` answering whether its value passes `test`.
    fn decided_by(&self, test: HirMatchTest, span: Span) -> Vec<HirMatchArm> {
        [(test, true), (HirMatchTest::Wildcard, false)]
            .into_iter()
            .map(|(test, answer)| HirMatchArm {
                tests: vec![test],
                bindings: Vec::new(),
                guard: None,
                body: HirExpr::new(
                    HirExprKind::Literal(Literal::Boolean(answer)),
                    HirType::Bool,
                    span,
                ),
            })
            .collect()
    }

    fn has_tag(&mut self, value: &Leaf, tag: u32, span: Span) -> Result<Leaf, LoweringError> {
        if let Leaf::Built { parts, .. } = value {
            let Some((_, held)) = parts.iter().find(|(name, _)| name == TAG_PART) else {
                return Err(self.malformed("an enum value with no tag"));
            };
            let held = held.clone();
            // The value holds the payload of every variant the body built it as.
            let HirType::Enum(name) = value.value_ty() else {
                return Err(self.malformed("a variant test of a value that is not an enum"));
            };
            let declared = self.functions.enums.get(name.as_str());
            let carries = declared
                .and_then(|declared| declared.variants.get(tag as usize))
                .is_some_and(|variant| !variant.fields.is_empty());
            let payload = payload_part(tag, 0);
            if carries && !parts.iter().any(|(part, _)| *part == payload) {
                return Ok(bool_leaf(false, span));
            }
            let wanted = integer_leaf(tag.into(), &HirType::U32, span);
            return Ok(self.compare(BinaryOp::Equal, &held, wanted, span));
        }
        let Some(place) = place_of(value, span) else {
            return Err(self.malformed("a variant test of a value with no place"));
        };
        let kind = HirExprKind::Match {
            scrutinee: Box::new(through_borrow(place)),
            arms: self.decided_by(HirMatchTest::Tag { tag }, span),
        };
        let holds = HirExpr::new(kind, HirType::Bool, span);
        Ok(self.push(&HirType::Bool, span, Op::Constant(holds)))
    }

    /// Bind what an arm's pattern names: from the one alternative it has, or from the first
    /// of several that matches.
    fn bind(
        &mut self,
        value: &Leaf,
        tests: &[HirMatchTest],
        bindings: &[HirMatchBinding],
        span: Span,
    ) -> Result<(), LoweringError> {
        for binding in bindings {
            let bound = self.binding(value, tests, &binding.paths, span)?;
            self.declare(&binding.name, bound);
        }
        Ok(())
    }

    fn binding(
        &mut self,
        value: &Leaf,
        tests: &[HirMatchTest],
        paths: &[Vec<HirPatternStep>],
        span: Span,
    ) -> Result<Leaf, LoweringError> {
        let (Some((test, tests)), Some((path, paths))) = (tests.split_first(), paths.split_first())
        else {
            return Err(self.malformed("a pattern binding with no path"));
        };
        if paths.is_empty() {
            return self.follow(value, path, Some(test), span);
        }
        let holds = self.test(value, test, span)?;
        let bound = self.fork(
            holds,
            [
                &mut |this: &mut Self| this.follow(value, path, Some(test), span).map(Some),
                &mut |this: &mut Self| this.binding(value, tests, paths, span).map(Some),
            ],
            span,
        )?;
        bound.ok_or_else(|| self.malformed("a pattern binding has no value"))
    }

    /// The part of `value` at the end of `path`, `test` being what the pattern requires.
    fn follow(
        &mut self,
        value: &Leaf,
        path: &[HirPatternStep],
        test: Option<&HirMatchTest>,
        span: Span,
    ) -> Result<Leaf, LoweringError> {
        let Some((step, rest)) = path.split_first() else {
            return Ok(value.clone());
        };
        let below = test.and_then(|test| test_of_part(test, step));
        let part = self.part(value, step, test.and_then(matched_tag), span)?;
        self.follow(&part, rest, below, span)
    }

    /// The part `step` reaches, `tag` being the variant `value` is known to be.
    fn part(
        &mut self,
        value: &Leaf,
        step: &HirPatternStep,
        tag: Option<u32>,
        span: Span,
    ) -> Result<Leaf, LoweringError> {
        match step {
            HirPatternStep::Deref { .. } => self.behind(value, span),
            HirPatternStep::EnumPayload { slot, ty } => {
                let Some(tag) = tag.or_else(|| self.failure_tag(value.value_ty())) else {
                    return Err(self.malformed("a payload read of no known variant"));
                };
                self.payload(value, (tag, *slot), ty, span)
            }
            HirPatternStep::Element { index, ty } => {
                let index = integer_leaf((*index).into(), &HirType::U64, span);
                self.project(value, Step::Element(&index), ty, span)
            }
            HirPatternStep::Field { index, ty } => {
                let HirType::Struct(name) = value.value_ty() else {
                    return self.project(value, Step::Tuple(*index), ty, span);
                };
                let declared = self.functions.structs.get(name.as_str()).copied();
                let Some(field) = declared.and_then(|declared| declared.fields.get(*index)) else {
                    return Err(self.malformed("a pattern on a field its struct does not have"));
                };
                self.project(value, Step::Field(&field.name), ty, span)
            }
            HirPatternStep::Rest { start, ty } => {
                let HirType::Array { .. } = ty else {
                    let whole = self.as_slice(value, span)?;
                    let end = self.length(&whole, span)?;
                    let start = integer_leaf((*start).into(), &HirType::U64, span);
                    let rest = self.sliced(&whole, &start, &end, span)?;
                    return self.settled(&rest, span);
                };
                let start = *start as usize;
                let value = self.solid(value, span)?;
                let Leaf::Built { parts, .. } = self.expand(&value, span)? else {
                    return Err(self.malformed("the rest of a value that is not an array"));
                };
                let parts = parts
                    .into_iter()
                    .skip(start)
                    .enumerate()
                    .map(|(index, (_, value))| (index.to_string(), value))
                    .collect();
                Ok(Leaf::Built {
                    parts,
                    ty: ty.clone(),
                })
            }
        }
    }

    /// The tag of a `Result`'s failure, whose payload an `else |name|` binds without a test.
    fn failure_tag(&self, ty: &HirType) -> Option<u32> {
        let HirType::Enum(name) = ty else {
            return None;
        };
        let declared = self.functions.enums.get(name.as_str())?;
        let at = declared
            .variants
            .iter()
            .position(|v| v.name == FAILURE_VARIANT)?;
        u32::try_from(at).ok()
    }

    /// `val PATTERN = scrutinee else |name| { ... }`. The `else` block leaves, so what
    /// follows, the pattern's bindings first, is the other arm.
    pub(super) fn val_else(
        &mut self,
        scrutinee: &HirExpr,
        (test, bindings): (&HirMatchTest, &[HirMatchBinding]),
        else_binding: Option<&HirMatchBinding>,
        else_block: &[HirStmt],
        span: Span,
    ) -> Result<(), LoweringError> {
        let value = self.leaf(scrutinee)?;
        let holds = self.test(&value, test, span)?;
        let _ = self.fork(
            holds,
            [&mut |_: &mut Self| Ok(None), &mut |this: &mut Self| {
                if let Some(HirMatchBinding { name, paths, .. }) = else_binding {
                    let path = paths.first().map(Vec::as_slice).unwrap_or_default();
                    let bound = this.follow(&value, path, None, span)?;
                    this.declare(name, bound);
                }
                this.block(else_block).map(|()| None)
            }],
            span,
        )?;
        if self.exited() {
            return Ok(());
        }
        self.bind(&value, std::slice::from_ref(test), bindings, span)
    }
}
