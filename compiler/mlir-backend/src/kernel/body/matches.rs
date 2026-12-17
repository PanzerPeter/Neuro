//! `match` and `val ... else`: the value a match produces, its arms, and each arm's test,
//! over a scalar or over the place of a struct, tuple, array or enum.

use super::values::Place;
use super::{
    Binding, BodyEmitter, Lowered, Refused, Sink, int_like_width, is_aggregate, is_unsigned,
    signed_bits, value_type,
};
use neuro_hir::{
    HirExpr, HirMatchArm, HirMatchBinding, HirMatchTest, HirPatternStep, HirStmt, HirType,
};
use shared_types::Span;

/// What a pattern looks at: a scalar's value, or a non-scalar's place, with its type.
#[derive(Clone)]
pub(super) enum Subject {
    Value(String, HirType),
    Place(Place, HirType),
}

impl BodyEmitter<'_> {
    /// The scrutinee `expr` as a pattern sees it.
    pub(super) fn subject(&mut self, expr: &HirExpr, exit: &str) -> Lowered<Subject> {
        let ty = expr.ty.referent().clone();
        if value_type(&ty).is_some() && !matches!(expr.ty, HirType::Reference { .. }) {
            return Ok(Subject::Value(self.expr(expr, exit)?, ty));
        }
        if value_type(&ty).is_some() || is_aggregate(&ty) {
            return Ok(Subject::Place(self.place(expr, exit)?, ty));
        }
        Err(Refused::new(
            expr.span,
            "a `match` on a value a GPU thread does not hold",
        ))
    }

    /// `match` as the host tests it: each arm's alternatives in turn, then its guard, and the
    /// first arm passing both runs, with its bindings naming parts of the scrutinee. The
    /// checker has proven the arms exhaustive, so the fall-through past the last one is
    /// never taken.
    pub(super) fn match_value(
        &mut self,
        scrutinee: &HirExpr,
        arms: &[HirMatchArm],
        expr: &HirExpr,
        result: Option<&Sink>,
        exit: &str,
    ) -> Lowered<()> {
        let subject = self.subject(scrutinee, exit)?;
        let join = self.block();
        for arm in arms {
            let mut flags = Vec::with_capacity(arm.tests.len());
            for test in &arm.tests {
                flags.push(self.test(&subject, test, expr.span)?);
            }
            let mut matched = None;
            for flag in &flags {
                matched = Some(match matched {
                    None => flag.clone(),
                    Some(all) => self.assign(&format!("arith.ori {all}, {flag} : i1")),
                });
            }
            let matched = match matched {
                Some(matched) => matched,
                None => self.assign("arith.constant false"),
            };
            let body = self.block();
            let next = self.block();
            self.cond_branch(&matched, &body, &next);
            self.start(&body);
            let mut bindings = Vec::with_capacity(arm.bindings.len());
            for binding in &arm.bindings {
                let bound = self.bind(&subject, binding, &flags, expr.span)?;
                bindings.push((binding.name.clone(), bound));
            }
            self.scopes.push(bindings);
            let walked = self.match_arm(arm, result, &next, exit);
            self.scopes.pop();
            walked?;
            self.branch(&join);
            self.start(&next);
        }
        self.branch(&join);
        self.start(&join);
        Ok(())
    }

    /// `val pattern = scrutinee else { ... }`: the bindings live on after the statement when
    /// the test passes, and the `else` block, which leaves, runs when it fails.
    pub(super) fn val_else(
        &mut self,
        scrutinee: &HirExpr,
        test: &HirMatchTest,
        (bindings, else_binding): (&[HirMatchBinding], Option<&HirMatchBinding>),
        else_block: &[HirStmt],
        span: Span,
        exit: &str,
    ) -> Lowered<()> {
        let subject = self.subject(scrutinee, exit)?;
        let passed = self.test(&subject, test, span)?;
        let go_on = self.block();
        let otherwise = self.block();
        self.cond_branch(&passed, &go_on, &otherwise);
        self.start(&otherwise);
        let mut names = Vec::new();
        if let Some(binding) = else_binding {
            let bound = self.bind(&subject, binding, std::slice::from_ref(&passed), span)?;
            names.push((binding.name.clone(), bound));
        }
        self.scopes.push(names);
        let walked = self.statements(else_block, exit);
        self.scopes.pop();
        walked?;
        self.branch(&go_on);
        self.start(&go_on);
        for binding in bindings {
            let bound = self.bind(&subject, binding, std::slice::from_ref(&passed), span)?;
            self.define(&binding.name, bound);
        }
        Ok(())
    }

    /// The part of `subject` that `steps` lead to.
    fn navigate(
        &mut self,
        subject: &Subject,
        steps: &[HirPatternStep],
        span: Span,
    ) -> Lowered<Subject> {
        let mut at = subject.clone();
        for step in steps {
            let Subject::Place(place, _) = &at else {
                if matches!(step, HirPatternStep::Deref { .. }) {
                    continue;
                }
                return Err(Refused::new(span, "a pattern step into a scalar"));
            };
            let missing = || Refused::new(span, "a pattern step the value does not have");
            at = match step {
                HirPatternStep::Deref { ty } => {
                    Subject::Place(place.clone(), ty.referent().clone())
                }
                HirPatternStep::EnumPayload { slot, ty } => {
                    Subject::Place(place.payload(*slot, ty).ok_or_else(missing)?, ty.clone())
                }
                HirPatternStep::Field { index, ty } => {
                    Subject::Place(place.field(*index).ok_or_else(missing)?, ty.clone())
                }
                HirPatternStep::Element { index, ty } => {
                    let position = self.assign(&format!("arith.constant {index} : index"));
                    Subject::Place(place.element(position).ok_or_else(missing)?, ty.clone())
                }
                HirPatternStep::Rest { start, ty } => {
                    let rest = self.fresh(ty, span)?;
                    let size = place.size().unwrap_or(0);
                    for index in (*start as usize)..size {
                        let from = self.assign(&format!("arith.constant {index} : index"));
                        let to = self.assign(&format!(
                            "arith.constant {} : index",
                            index - *start as usize
                        ));
                        let (Some(to), Some(from)) = (rest.element(to), place.element(from)) else {
                            return Err(missing());
                        };
                        self.copy(&to, &from, span)?;
                    }
                    Subject::Place(rest, ty.clone())
                }
            };
        }
        Ok(at)
    }

    /// The scalar a subject holds.
    fn scalar_of(&mut self, subject: &Subject, span: Span) -> Lowered<(String, HirType)> {
        match subject {
            Subject::Value(value, ty) => Ok((value.clone(), ty.clone())),
            Subject::Place(place, ty) => Ok((self.load_leaf(place, span)?, ty.clone())),
        }
    }

    /// What `binding` names: a scalar part read now, a non-scalar part copied, a borrowed
    /// part the place itself. With several alternatives naming different parts, `flags`
    /// (which alternative matched) picks among them.
    fn bind(
        &mut self,
        subject: &Subject,
        binding: &HirMatchBinding,
        flags: &[String],
        span: Span,
    ) -> Lowered<Binding> {
        let first = binding.paths.first().cloned().unwrap_or_default();
        let same = binding.paths.iter().all(|path| *path == first);
        if same || binding.paths.len() != flags.len() {
            let part = self.navigate(subject, &first, span)?;
            return self.bind_part(part, &binding.ty, span);
        }
        let Some(mlir) = value_type(&binding.ty) else {
            return Err(Refused::new(
                span,
                "alternatives binding a non-scalar at different places",
            ));
        };
        let mut chosen: Option<String> = None;
        for (path, flag) in binding.paths.iter().zip(flags).rev() {
            let part = self.navigate(subject, path, span)?;
            let (value, _) = self.scalar_of(&part, span)?;
            chosen = Some(match chosen {
                None => value,
                Some(rest) => {
                    self.assign(&format!("arith.select {flag}, {value}, {rest} : {mlir}"))
                }
            });
        }
        Ok(Binding::Param {
            value: chosen.unwrap_or_default(),
            ty: binding.ty.clone(),
        })
    }

    fn bind_part(&mut self, part: Subject, ty: &HirType, span: Span) -> Lowered<Binding> {
        match part {
            Subject::Value(value, _) => Ok(Binding::Param {
                value,
                ty: ty.clone(),
            }),
            Subject::Place(place, _) if matches!(ty, HirType::Reference { .. }) => {
                Ok(Binding::Place(place))
            }
            Subject::Place(place, part_ty) if value_type(&part_ty).is_some() => {
                Ok(Binding::Param {
                    value: self.load_leaf(&place, span)?,
                    ty: ty.clone(),
                })
            }
            Subject::Place(place, _) => {
                let copy = self.fresh(ty, span)?;
                self.copy(&copy, &place, span)?;
                Ok(Binding::Place(copy))
            }
        }
    }

    /// One alternative of a pattern as an `i1`.
    pub(super) fn test(
        &mut self,
        subject: &Subject,
        test: &HirMatchTest,
        span: Span,
    ) -> Lowered<String> {
        match test {
            HirMatchTest::Wildcard => Ok(self.assign("arith.constant true")),
            HirMatchTest::Never => Ok(self.assign("arith.constant false")),
            HirMatchTest::Tag { tag } => {
                let Subject::Place(place, _) = subject else {
                    return Err(Refused::new(span, "a variant test on a scalar"));
                };
                let tag_place = place
                    .tag()
                    .ok_or_else(|| Refused::new(span, "a variant test on a non-enum"))?;
                let have = self.load_leaf(&tag_place, span)?;
                let want = self.assign(&format!("arith.constant {tag} : i32"));
                Ok(self.assign(&format!("arith.cmpi eq, {have}, {want} : i32")))
            }
            HirMatchTest::All(tests) => {
                let mut all = self.assign("arith.constant true");
                for test in tests {
                    let one = self.test(subject, test, span)?;
                    all = self.assign(&format!("arith.andi {all}, {one} : i1"));
                }
                Ok(all)
            }
            HirMatchTest::Part { step, test } => {
                let part = self.navigate(subject, std::slice::from_ref(step), span)?;
                self.test(&part, test, span)
            }
            HirMatchTest::IntEq { .. } | HirMatchTest::IntRange { .. } => {
                let (value, ty) = self.scalar_of(subject, span)?;
                let width = match &ty {
                    HirType::Bool => Some(1),
                    other => int_like_width(other),
                };
                let (Some(mlir), Some(width)) = (value_type(&ty), width) else {
                    return Err(Refused::new(span, "a `match` on a non-scalar"));
                };
                let unsigned = is_unsigned(&ty) || matches!(ty, HirType::Char);
                self.match_test(test, &value, (mlir, width), unsigned, span)
            }
            HirMatchTest::SliceLen { .. } | HirMatchTest::StrEq { .. } => Err(Refused::new(
                span,
                "a `match` on a value a GPU thread does not hold",
            )),
        }
    }

    /// One arm past its tests: the guard, which falls through to `next` when it fails, then
    /// the body, its value stored into `result` when the `match` has one.
    pub(super) fn match_arm(
        &mut self,
        arm: &HirMatchArm,
        result: Option<&Sink>,
        next: &str,
        exit: &str,
    ) -> Lowered<()> {
        if let Some(guard) = &arm.guard {
            let passed = self.expr(guard, exit)?;
            let run = self.block();
            self.cond_branch(&passed, &run, next);
            self.start(&run);
        }
        match result {
            Some(sink) => self.sink(sink, &arm.body, exit),
            None => self.expr(&arm.body, exit).map(|_| ()),
        }
    }

    /// One alternative of a `match` arm as an `i1`. A pattern's value is the low `width`
    /// bits of an `i64`, read against the scrutinee's own signedness for a range.
    pub(super) fn match_test(
        &mut self,
        test: &HirMatchTest,
        value: &str,
        (mlir, width): (&str, u32),
        unsigned: bool,
        span: Span,
    ) -> Lowered<String> {
        let constant = |bits: i64| match width {
            1 => format!("arith.constant {}", bits & 1 != 0),
            _ => format!(
                "arith.constant {} : {mlir}",
                signed_bits(i128::from(bits), width)
            ),
        };
        Ok(match test {
            HirMatchTest::Wildcard => self.assign("arith.constant true"),
            HirMatchTest::Never => self.assign("arith.constant false"),
            HirMatchTest::IntEq { value: want } => {
                let want = self.assign(&constant(*want));
                self.assign(&format!("arith.cmpi eq, {value}, {want} : {mlir}"))
            }
            HirMatchTest::IntRange { lo, hi } => {
                let (at_least, at_most) = if unsigned {
                    ("uge", "ule")
                } else {
                    ("sge", "sle")
                };
                let lo = self.assign(&constant(*lo));
                let hi = self.assign(&constant(*hi));
                let above = self.assign(&format!("arith.cmpi {at_least}, {value}, {lo} : {mlir}"));
                let below = self.assign(&format!("arith.cmpi {at_most}, {value}, {hi} : {mlir}"));
                self.assign(&format!("arith.andi {above}, {below} : i1"))
            }
            _ => return Err(Refused::new(span, "a `match` on a non-scalar")),
        })
    }
}
