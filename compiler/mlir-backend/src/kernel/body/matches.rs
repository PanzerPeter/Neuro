//! `match`: the value a match produces, its arms, and each arm's test.

use super::{
    Binding, BodyEmitter, Lowered, Refused, int_like_width, is_unsigned, signed_bits, value_type,
};
use neuro_hir::{HirExpr, HirMatchArm, HirMatchTest, HirType};
use shared_types::Span;

impl BodyEmitter<'_> {
    /// `match` on an integer, `bool` or `char`, as the host tests it: each arm's
    /// alternatives in turn, then its guard, and the first arm passing both runs, with a
    /// bare binding naming the scrutinee. The checker has proven the arms exhaustive, so
    /// the fall-through past the last one is never taken.
    pub(super) fn match_value(
        &mut self,
        scrutinee: &HirExpr,
        arms: &[HirMatchArm],
        expr: &HirExpr,
        exit: &str,
    ) -> Lowered<String> {
        let ty = &scrutinee.ty;
        let width = match ty {
            HirType::Bool => Some(1),
            other => int_like_width(other),
        };
        let (Some(mlir), Some(width)) = (value_type(ty), width) else {
            return Err(Refused::new(expr.span, "a `match` on a non-scalar"));
        };
        let unsigned = is_unsigned(ty) || matches!(ty, HirType::Char);
        let value = self.expr(scrutinee, exit)?;
        let result = value_type(&expr.ty).map(|ty| (self.slot(ty), ty));
        let join = self.block();
        for arm in arms {
            let mut matched = None;
            for test in &arm.tests {
                let one = self.match_test(test, &value, (mlir, width), unsigned, expr.span)?;
                matched = Some(match matched {
                    None => one,
                    Some(all) => self.assign(&format!("arith.ori {all}, {one} : i1")),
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
                if binding.paths.iter().any(|path| !path.is_empty()) {
                    return Err(Refused::new(expr.span, "a `match` binding of a payload"));
                }
                let bound = Binding::Param {
                    value: value.clone(),
                    ty: ty.clone(),
                };
                bindings.push((binding.name.clone(), bound));
            }
            self.scopes.push(bindings);
            let walked = self.match_arm(arm, result.as_ref(), &next, exit);
            self.scopes.pop();
            walked?;
            self.branch(&join);
            self.start(&next);
        }
        self.branch(&join);
        self.start(&join);
        Ok(match result {
            Some((slot, ty)) => self.assign(&format!("memref.load {slot}[] : memref<{ty}>")),
            None => String::new(),
        })
    }

    /// One arm past its tests: the guard, which falls through to `next` when it fails, then
    /// the body, its value stored into `result` when the `match` has one.
    pub(super) fn match_arm(
        &mut self,
        arm: &HirMatchArm,
        result: Option<&(String, &'static str)>,
        next: &str,
        exit: &str,
    ) -> Lowered<()> {
        if let Some(guard) = &arm.guard {
            let passed = self.expr(guard, exit)?;
            let run = self.block();
            self.cond_branch(&passed, &run, next);
            self.start(&run);
        }
        let value = self.expr(&arm.body, exit)?;
        if let Some((slot, ty)) = result
            && !self.terminated
        {
            self.line(&format!("memref.store {value}, {slot}[] : memref<{ty}>"));
        }
        Ok(())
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
            HirMatchTest::Tag { .. } | HirMatchTest::All(_) | HirMatchTest::Part { .. } => {
                return Err(Refused::new(span, "a `match` on an enum"));
            }
            // `match_value` refuses a non-scalar scrutinee before any test is read.
            HirMatchTest::SliceLen { .. } | HirMatchTest::StrEq { .. } => {
                return Err(Refused::new(span, "a `match` on a non-scalar"));
            }
        })
    }
}
