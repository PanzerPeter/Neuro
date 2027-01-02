// Releasing what a taken arm's bindings left of the matched value.

use inkwell::values::{IntValue, PointerValue};
use neuro_hir::{HirMatchArm, HirMatchBinding, HirMatchTest, HirPatternStep};

use crate::codegen::context::CodegenContext;
use crate::errors::{CodegenError, CodegenResult};
use crate::types::Type;

use super::{ArmRemainder, matched_tag, part_test};

impl<'ctx> CodegenContext<'ctx> {
    /// Release what the taken arm's bindings left of the matched value: under the
    /// remainder's ownership, the alternative that matched (read from its slot when the
    /// arm has several) walks its own test and binding paths.
    pub(super) fn release_arm_remainder(
        &mut self,
        arm: &HirMatchArm,
        remainder: &ArmRemainder<'ctx>,
    ) -> CodegenResult<()> {
        let parent_fn = self
            .current_function
            .ok_or_else(|| CodegenError::InternalError("match outside function".to_string()))?;
        let run_bb = self
            .context
            .append_basic_block(parent_fn, "match.rest.release");
        let join_bb = self
            .context
            .append_basic_block(parent_fn, "match.rest.done");
        self.builder
            .build_conditional_branch(remainder.owned, run_bb, join_bb)?;
        self.builder.position_at_end(run_bb);
        let paths = |alternative: usize| -> Vec<&[HirPatternStep]> {
            arm.bindings
                .iter()
                .filter_map(|binding| binding.paths.get(alternative).map(Vec::as_slice))
                .collect()
        };
        match remainder.matched {
            None => {
                let test = arm.tests.first();
                self.release_unbound_parts(
                    remainder.scrut_alloca,
                    &remainder.scrut_sem,
                    test,
                    &paths(0),
                )?;
            }
            Some(matched) => {
                let i32_ty = self.context.i32_type();
                let index = self
                    .builder
                    .build_load(i32_ty, matched, "match.alt.taken")?
                    .into_int_value();
                let cases: Vec<_> = (0..arm.tests.len())
                    .map(|alternative| {
                        (
                            i32_ty.const_int(alternative as u64, false),
                            self.context.append_basic_block(parent_fn, "match.rest.alt"),
                        )
                    })
                    .collect();
                self.builder.build_switch(index, join_bb, &cases)?;
                for (alternative, (_, case_bb)) in cases.iter().enumerate() {
                    self.builder.position_at_end(*case_bb);
                    self.release_unbound_parts(
                        remainder.scrut_alloca,
                        &remainder.scrut_sem,
                        arm.tests.get(alternative),
                        &paths(alternative),
                    )?;
                    self.builder.build_unconditional_branch(join_bb)?;
                }
                self.builder.position_at_end(join_bb);
                return Ok(());
            }
        }
        self.builder.build_unconditional_branch(join_bb)?;
        self.builder.position_at_end(join_bb);
        Ok(())
    }

    /// Release every owning part of the value at `place`, of type `sem`, that `test`
    /// matched and no binding path in `bound` (each relative to `place`) takes. A path
    /// ending here takes the whole part; a part no path enters is released whole. Only
    /// an enum's payload slots, an array's elements and a tuple's or struct's fields are
    /// walked into: any other shape a path enters is left as it is.
    fn release_unbound_parts(
        &mut self,
        place: PointerValue<'ctx>,
        sem: &Type,
        test: Option<&HirMatchTest>,
        bound: &[&[HirPatternStep]],
    ) -> CodegenResult<()> {
        if bound.iter().any(|path| path.is_empty()) {
            return Ok(());
        }
        // The checker refuses a binding that takes an owner out of a struct or an enum with
        // its own `Drop`, so a path into one only copied `Copy` fields into their slots: the whole
        // value, destructor included, is still the remainder's to release.
        let user_drop = self.runs_user_drop(sem);
        if bound.is_empty() || user_drop {
            if self.holds_owner(sem) {
                self.emit_captured_drop(place, sem)?;
            }
            return Ok(());
        }
        match sem {
            Type::Enum(name) => {
                let Some(tag) = test.and_then(matched_tag) else {
                    return Ok(());
                };
                let fields = self
                    .type_mapper
                    .enum_payload_types(name)
                    .and_then(|variants| variants.get(tag as usize))
                    .cloned()
                    .unwrap_or_default();
                for (slot, field_ty) in fields.iter().enumerate() {
                    let below: Vec<&[HirPatternStep]> = bound
                        .iter()
                        .filter_map(|path| match path.split_first() {
                            Some((HirPatternStep::EnumPayload { slot: s, .. }, rest))
                                if *s == slot =>
                            {
                                Some(rest)
                            }
                            _ => None,
                        })
                        .collect();
                    let part_test = test.and_then(|t| {
                        part_test(t, |step| {
                            matches!(step, HirPatternStep::EnumPayload { slot: s, .. } if *s == slot)
                        })
                    });
                    let slot_ptr = self.payload_slot(place, sem, slot)?;
                    self.release_unbound_parts(slot_ptr, field_ty, part_test, &below)?;
                }
            }
            Type::Array { element, size } => {
                for index in 0..*size as u64 {
                    let rest_covers = bound.iter().any(|path| {
                        matches!(path.first(), Some(HirPatternStep::Rest { start, .. }) if *start <= index)
                    });
                    if rest_covers {
                        continue;
                    }
                    let below: Vec<&[HirPatternStep]> = bound
                        .iter()
                        .filter_map(|path| match path.split_first() {
                            Some((HirPatternStep::Element { index: i, .. }, rest))
                                if *i == index =>
                            {
                                Some(rest)
                            }
                            _ => None,
                        })
                        .collect();
                    let part_test = test.and_then(|t| {
                        part_test(t, |step| {
                            matches!(step, HirPatternStep::Element { index: i, .. } if *i == index)
                        })
                    });
                    let element_ptr = self.sequence_part(place, sem, index)?;
                    self.release_unbound_parts(element_ptr, element, part_test, &below)?;
                }
            }
            Type::Tuple(_) | Type::Struct(_) => {
                for (index, (_, field_ty)) in self.held_positions(sem).iter().enumerate() {
                    let below: Vec<&[HirPatternStep]> = bound
                        .iter()
                        .filter_map(|path| match path.split_first() {
                            Some((HirPatternStep::Field { index: i, .. }, rest)) if *i == index => {
                                Some(rest)
                            }
                            _ => None,
                        })
                        .collect();
                    let part_test = test.and_then(|t| {
                        part_test(t, |step| {
                            matches!(step, HirPatternStep::Field { index: i, .. } if *i == index)
                        })
                    });
                    let field_ptr = self.field_part(place, sem, index)?;
                    self.release_unbound_parts(field_ptr, field_ty, part_test, &below)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Release what `bindings`, the bindings of the one alternative `test` decides, left of
    /// the value at `place` when `owned` holds. A `val-else` that matched takes what it
    /// binds and is the remainder's last owner.
    pub(crate) fn release_remainder(
        &mut self,
        owned: IntValue<'ctx>,
        place: PointerValue<'ctx>,
        sem: &Type,
        test: &HirMatchTest,
        bindings: &[HirMatchBinding],
    ) -> CodegenResult<()> {
        let parent_fn = self
            .current_function
            .ok_or_else(|| CodegenError::InternalError("val-else outside function".to_string()))?;
        let run_bb = self
            .context
            .append_basic_block(parent_fn, "valelse.rest.release");
        let join_bb = self
            .context
            .append_basic_block(parent_fn, "valelse.rest.done");
        self.builder
            .build_conditional_branch(owned, run_bb, join_bb)?;
        self.builder.position_at_end(run_bb);
        let bound: Vec<&[HirPatternStep]> = bindings
            .iter()
            .filter_map(|binding| binding.paths.first().map(Vec::as_slice))
            .collect();
        self.release_unbound_parts(place, sem, Some(test), &bound)?;
        self.builder.build_unconditional_branch(join_bb)?;
        self.builder.position_at_end(join_bb);
        Ok(())
    }
}
