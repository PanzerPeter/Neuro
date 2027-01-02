// Codegen for `match` expressions.
//
// The scrutinee is evaluated once into an alloca, and every test and binding walks to its
// part of that place. An arm tries its alternatives in turn: each test branches away at
// its first failure, since a later test may read a part that only exists when an earlier
// one held, and an alternative that holds stores its bindings into the arm's slots and
// jumps to the one shared body. There a guard decides, and a failing one resumes at the
// alternative after the one that matched. The frontend guarantees exhaustiveness, so the
// final fall-through is `unreachable`.

mod bindings;
mod remainder;

use inkwell::IntPredicate;
use inkwell::basic_block::BasicBlock;
use inkwell::types::BasicTypeEnum;
use inkwell::values::{BasicValueEnum, IntValue, PointerValue};
use neuro_hir::{HirExpr, HirExprKind, HirMatchArm, HirMatchTest, HirPatternStep, HirType};

use crate::codegen::context::CodegenContext;
use crate::codegen::drops::{UNBOUND_TEMPORARY, is_pure_place};
use crate::errors::{CodegenError, CodegenResult};
use crate::types::Type;
use bindings::BindingSlot;

/// A binding's saved prior state in the name maps, restored when the arm's blocks are
/// done so bindings do not leak to sibling arms or shadow the outer scope. `constant` is
/// what the name meant in `const_values`, which a body-level `const` shadows.
pub(crate) struct SavedBinding<'ctx> {
    name: String,
    ptr: Option<PointerValue<'ctx>>,
    ty: Option<BasicTypeEnum<'ctx>>,
    sem: Option<Type>,
    constant: Option<BasicValueEnum<'ctx>>,
}

/// What a taken arm's bindings left of the matched value, which the arm releases: the
/// scrutinee's slot and type, whether the match owns it, and which alternative matched
/// when the arm has several.
pub(crate) struct ArmRemainder<'ctx> {
    scrut_alloca: PointerValue<'ctx>,
    scrut_sem: Type,
    owned: IntValue<'ctx>,
    matched: Option<PointerValue<'ctx>>,
}

/// The tag `test` requires of the value it tests, if it requires one at this level.
fn matched_tag(test: &HirMatchTest) -> Option<u32> {
    match test {
        HirMatchTest::Tag { tag } => Some(*tag),
        HirMatchTest::All(tests) => tests.iter().find_map(matched_tag),
        _ => None,
    }
}

/// The test `test` makes of the part one step reaches, the step chosen by `is_step`.
fn part_test(
    test: &HirMatchTest,
    is_step: impl Fn(&HirPatternStep) -> bool + Copy,
) -> Option<&HirMatchTest> {
    match test {
        HirMatchTest::Part { step, test } if is_step(step) => Some(test),
        HirMatchTest::All(tests) => tests.iter().find_map(|t| part_test(t, is_step)),
        _ => None,
    }
}

/// Who releases what an arm's bindings take out of the scrutinee.
#[derive(Clone, Copy)]
pub(crate) enum ArmOwnership {
    /// A `match` arm: the caller has opened a scope for these bindings, and the payload
    /// they take is theirs for the arm's duration. `shares` says the scrutinee keeps its
    /// function values, so a binding of one takes a count of its own.
    Arm { shares: bool },
    /// The scrutinee is matched through a shared borrow, whose owner keeps every payload. The
    /// checker refuses such an arm in a program; a derivative's copy of an enum is one.
    Lent,
}

/// The value a `match` tests, and what its arms need to settle who owns it.
struct MatchedValue<'a, 'ctx> {
    scrutinee: &'a HirExpr,
    value: BasicValueEnum<'ctx>,
    /// The match's own copy of the value, which every pattern reads.
    alloca: PointerValue<'ctx>,
    /// The drop flags cleared in the matched place, with what each held.
    disowned: &'a [(PointerValue<'ctx>, IntValue<'ctx>)],
    ownership: ArmOwnership,
}

impl<'ctx> CodegenContext<'ctx> {
    /// Lower a `match` expression, returning its value (a placeholder for a
    /// `Void` match used in statement position).
    pub(crate) fn codegen_match(
        &mut self,
        scrutinee: &HirExpr,
        arms: &[HirMatchArm],
        result_ty: &Type,
    ) -> CodegenResult<BasicValueEnum<'ctx>> {
        let parent_fn = self
            .current_function
            .ok_or_else(|| CodegenError::InternalError("match outside function".to_string()))?;

        let scrut_sem = Type::from_hir(&scrutinee.ty);
        let scrut_val = self.codegen_expr(scrutinee)?;
        let scrut_alloca = self.entry_alloca(scrut_val.get_type(), "match.scrut")?;
        self.builder.build_store(scrut_alloca, scrut_val)?;

        // A binding an arm takes by value carries whatever the scrutinee held out of it.
        // Which position leaves depends on the tag, which is not knowable here, so every
        // owner the scrutinee holds is disowned at once: a part of the variant the taken
        // arm did not bind leaks rather than being released twice. An arm whose bindings
        // own nothing takes nothing, as the checker rules (the scrutinee stays usable
        // after it), so it hands the scrutinee its flags back.
        //
        // A scrutinee whose only owners are function values is copied, not moved, since
        // the language lets it be read again: it keeps its counts, and a binding takes
        // its own. So does a binding out of a place nothing here disowned, one reached
        // through a borrow.
        let copies = self.shares_on_copy(scrut_sem.referent());
        let mut disowned = Vec::new();
        if !copies && arms.iter().any(|arm| self.arm_takes_scrutinee(arm)) {
            disowned = self.mark_held_moved_for_drop(scrutinee)?;
        }
        let lent = !copies
            && matches!(&scrutinee.kind, HirExprKind::Deref { operand }
                if matches!(operand.ty, HirType::Reference { mutable: false, .. }));
        let ownership = match lent {
            true => ArmOwnership::Lent,
            false => ArmOwnership::Arm {
                shares: is_pure_place(scrutinee) && disowned.is_empty(),
            },
        };
        // What an arm that binds leaves unbound is the arm's to release, when the match
        // took the scrutinee over: a place it disowned, which owned what the flags held,
        // or a temporary no one else owns.
        let remainder_owned = if !disowned.is_empty() {
            let mut all = self.context.bool_type().const_int(1, false);
            for (_, owned) in &disowned {
                all = self.builder.build_and(all, *owned, "match.owned.all")?;
            }
            Some(all)
        } else if !copies && self.is_fresh_value(scrutinee) && self.pool_depth == 0 {
            Some(self.context.bool_type().const_int(1, false))
        } else {
            None
        };

        let is_void = matches!(result_ty, Type::Void);
        let result_slot = if is_void {
            None
        } else {
            let llvm_ty = self.get_any_llvm_type(result_ty)?;
            Some(self.entry_alloca(llvm_ty, "match.result")?)
        };

        let merge_bb = self.context.append_basic_block(parent_fn, "match.merge");

        // Pre-create one test block per arm plus a fall-through block.
        let mut test_bbs = Vec::with_capacity(arms.len() + 1);
        for i in 0..arms.len() {
            test_bbs.push(
                self.context
                    .append_basic_block(parent_fn, &format!("match.test{}", i)),
            );
        }
        let fail_bb = self.context.append_basic_block(parent_fn, "match.fail");
        test_bbs.push(fail_bb);

        self.builder.build_unconditional_branch(test_bbs[0])?;

        for (i, arm) in arms.iter().enumerate() {
            let body_bb = self
                .context
                .append_basic_block(parent_fn, &format!("match.arm{}", i));
            let next_bb = test_bbs[i + 1];

            self.builder.position_at_end(test_bbs[i]);
            let slots_of_arm = self.binding_slots(&arm.bindings)?;
            let (guard_failed, matched) = self.codegen_alternatives(
                arm,
                &slots_of_arm,
                scrut_alloca,
                &scrut_sem,
                body_bb,
                next_bb,
            )?;
            let remainder = remainder_owned.map(|owned| ArmRemainder {
                scrut_alloca,
                scrut_sem: scrut_sem.clone(),
                owned,
                matched,
            });

            self.builder.position_at_end(body_bb);
            let matched = MatchedValue {
                scrutinee,
                value: scrut_val,
                alloca: scrut_alloca,
                disowned: &disowned,
                ownership,
            };
            self.codegen_arm_body(
                arm,
                &slots_of_arm,
                &matched,
                (result_slot, remainder),
                merge_bb,
                guard_failed,
            )?;
        }

        // Exhaustiveness is guaranteed by the type checker, so no value reaches here.
        self.builder.position_at_end(fail_bb);
        self.builder.build_unreachable()?;

        self.builder.position_at_end(merge_bb);
        match result_slot {
            Some(slot) => {
                let llvm_ty = self.get_any_llvm_type(result_ty)?;
                self.builder
                    .build_load(llvm_ty, slot, "match.val")
                    .map_err(CodegenError::from)
            }
            None => Ok(self.context.i32_type().const_int(0, false).into()),
        }
    }

    /// Emit an arm's alternatives from the current block: each that holds stores its
    /// bindings and jumps to `body_bb`, and the last that fails reaches `next_bb`. Returns
    /// where a failed guard goes, which is the alternative after the one that matched, and
    /// for an arm of several alternatives the slot recording which one did.
    fn codegen_alternatives(
        &mut self,
        arm: &HirMatchArm,
        binding_slots: &[BindingSlot<'ctx>],
        scrut_alloca: PointerValue<'ctx>,
        scrut_sem: &Type,
        body_bb: BasicBlock<'ctx>,
        next_bb: BasicBlock<'ctx>,
    ) -> CodegenResult<(BasicBlock<'ctx>, Option<PointerValue<'ctx>>)> {
        let parent_fn = self
            .current_function
            .ok_or_else(|| CodegenError::InternalError("match outside function".to_string()))?;
        let i32_ty = self.context.i32_type();
        let matched = if arm.tests.len() > 1 {
            Some(self.entry_alloca(i32_ty, "match.alt.index")?)
        } else {
            None
        };

        let mut resume = Vec::new();
        for (alternative, test) in arm.tests.iter().enumerate() {
            let miss_bb = if alternative + 1 == arm.tests.len() {
                next_bb
            } else {
                let miss_bb = self.context.append_basic_block(parent_fn, "match.alt");
                resume.push((i32_ty.const_int(alternative as u64, false), miss_bb));
                miss_bb
            };
            self.codegen_pattern_test(test, scrut_alloca, scrut_sem, miss_bb)?;
            self.store_bindings(
                &arm.bindings,
                binding_slots,
                alternative,
                scrut_alloca,
                scrut_sem,
            )?;
            if let Some(matched) = matched {
                self.builder
                    .build_store(matched, i32_ty.const_int(alternative as u64, false))?;
            }
            self.builder.build_unconditional_branch(body_bb)?;
            self.builder.position_at_end(miss_bb);
        }

        let Some(matched) = matched.filter(|_| arm.guard.is_some()) else {
            return Ok((next_bb, matched));
        };
        let guard_failed = self
            .context
            .append_basic_block(parent_fn, "match.guard.retry");
        self.builder.position_at_end(guard_failed);
        let index = self
            .builder
            .build_load(i32_ty, matched, "match.alt.matched")?
            .into_int_value();
        self.builder.build_switch(index, next_bb, &resume)?;
        Ok((guard_failed, Some(matched)))
    }

    /// Lower `test` of the value at `place`, branching to `fail_bb` at the first failure
    /// and leaving the builder where every test held.
    pub(crate) fn codegen_pattern_test(
        &mut self,
        test: &HirMatchTest,
        place: PointerValue<'ctx>,
        sem: &Type,
        fail_bb: BasicBlock<'ctx>,
    ) -> CodegenResult<()> {
        let holds = match test {
            HirMatchTest::Wildcard => return Ok(()),
            HirMatchTest::Never => self.context.bool_type().const_zero(),
            HirMatchTest::All(tests) => {
                for test in tests {
                    self.codegen_pattern_test(test, place, sem, fail_bb)?;
                }
                return Ok(());
            }
            HirMatchTest::Part { step, test } => {
                let (part, part_sem) = self.pattern_part(place, sem, step)?;
                return self.codegen_pattern_test(test, part, &part_sem, fail_bb);
            }
            HirMatchTest::Tag { tag } => {
                let tag_val = self.load_enum_tag(place, sem)?;
                let want = self.context.i32_type().const_int(*tag as u64, false);
                self.builder
                    .build_int_compare(IntPredicate::EQ, tag_val, want, "match.tag")?
            }
            HirMatchTest::IntEq { value } => {
                let scalar = self.load_match_scalar(place, sem)?;
                let want = scalar.get_type().const_int(*value as u64, false);
                self.builder
                    .build_int_compare(IntPredicate::EQ, scalar, want, "match.eq")?
            }
            HirMatchTest::IntRange { lo, hi } => {
                let scalar = self.load_match_scalar(place, sem)?;
                let unsigned = sem.is_unsigned_int() || matches!(sem, Type::Char);
                let (ge_pred, le_pred) = if unsigned {
                    (IntPredicate::UGE, IntPredicate::ULE)
                } else {
                    (IntPredicate::SGE, IntPredicate::SLE)
                };
                let lo_c = scalar.get_type().const_int(*lo as u64, false);
                let hi_c = scalar.get_type().const_int(*hi as u64, false);
                let ge = self
                    .builder
                    .build_int_compare(ge_pred, scalar, lo_c, "match.ge")?;
                let le = self
                    .builder
                    .build_int_compare(le_pred, scalar, hi_c, "match.le")?;
                self.builder.build_and(ge, le, "match.range")?
            }
            HirMatchTest::StrEq { value } => {
                return self.codegen_str_test(value, place, sem, fail_bb);
            }
            HirMatchTest::SliceLen { len, exact } => {
                let (_, actual) = self.load_slice_parts(place, sem)?;
                let want = actual.get_type().const_int(*len, false);
                let predicate = if *exact {
                    IntPredicate::EQ
                } else {
                    IntPredicate::UGE
                };
                self.builder
                    .build_int_compare(predicate, actual, want, "match.len")?
            }
        };
        let parent_fn = self
            .current_function
            .ok_or_else(|| CodegenError::InternalError("match outside function".to_string()))?;
        let pass_bb = self.context.append_basic_block(parent_fn, "match.pass");
        self.builder
            .build_conditional_branch(holds, pass_bb, fail_bb)?;
        self.builder.position_at_end(pass_bb);
        Ok(())
    }

    /// Test the `string` at `place` against the bytes of `value`: the length first, so the
    /// byte compare only runs when it can match and always has a constant size, which
    /// LLVM expands into a few wide loads, as a C++ compiler does for a `memcmp` against a
    /// literal.
    fn codegen_str_test(
        &mut self,
        value: &str,
        place: PointerValue<'ctx>,
        sem: &Type,
        fail_bb: BasicBlock<'ctx>,
    ) -> CodegenResult<()> {
        let parent_fn = self
            .current_function
            .ok_or_else(|| CodegenError::InternalError("match outside function".to_string()))?;
        let fat = self
            .builder
            .build_load(self.get_any_llvm_type(sem)?, place, "match.str")?
            .into_struct_value();
        let len = self.string_len(fat)?;
        let want_len = self.context.i64_type().const_int(value.len() as u64, false);
        let len_eq =
            self.builder
                .build_int_compare(IntPredicate::EQ, len, want_len, "match.str.len")?;
        let bytes_bb = self
            .context
            .append_basic_block(parent_fn, "match.str.bytes");
        self.builder
            .build_conditional_branch(len_eq, bytes_bb, fail_bb)?;
        self.builder.position_at_end(bytes_bb);
        if value.is_empty() {
            return Ok(());
        }
        let data = self
            .builder
            .build_extract_value(fat, 0, "match.str.data")?
            .into_pointer_value();
        let want = self.text_global(value, "match.str.lit");
        let memcmp = self.get_or_declare_memcmp();
        let order = self
            .builder
            .build_call(
                memcmp,
                &[data.into(), want.as_pointer_value().into(), want_len.into()],
                "match.str.cmp",
            )?
            .try_as_basic_value()
            .basic()
            .ok_or_else(|| CodegenError::InternalError("memcmp returned void".to_string()))?
            .into_int_value();
        let holds = self.builder.build_int_compare(
            IntPredicate::EQ,
            order,
            self.context.i32_type().const_zero(),
            "match.str.eq",
        )?;
        let pass_bb = self.context.append_basic_block(parent_fn, "match.pass");
        self.builder
            .build_conditional_branch(holds, pass_bb, fail_bb)?;
        self.builder.position_at_end(pass_bb);
        Ok(())
    }

    /// The address of payload slot `slot` of the enum value at `place`.
    fn payload_slot(
        &mut self,
        place: PointerValue<'ctx>,
        sem: &Type,
        slot: usize,
    ) -> CodegenResult<PointerValue<'ctx>> {
        let i64_ty = self.context.i64_type();
        let enum_llvm = self.get_any_llvm_type(sem)?.into_struct_type();
        let payload = self
            .builder
            .build_struct_gep(enum_llvm, place, 1, "match.payload")?;
        let payload_llvm = enum_llvm.get_field_type_at_index(1).ok_or_else(|| {
            CodegenError::InternalError("an enum with no payload field".to_string())
        })?;
        let indices = [i64_ty.const_zero(), i64_ty.const_int(slot as u64, false)];
        // SAFETY: the checker proved `slot` a field of the variant whose tag test guards
        // this read, and the payload array has a slot per field.
        Ok(unsafe {
            self.builder
                .build_in_bounds_gep(payload_llvm, payload, &indices, "match.slot")?
        })
    }

    /// The address of field `index` of the tuple or struct at `place`.
    fn field_part(
        &mut self,
        place: PointerValue<'ctx>,
        sem: &Type,
        index: usize,
    ) -> CodegenResult<PointerValue<'ctx>> {
        let llvm = self.get_any_llvm_type(sem)?.into_struct_type();
        self.builder
            .build_struct_gep(llvm, place, index as u32, "match.field")
            .map_err(CodegenError::from)
    }

    /// The place `step` reaches from the value of type `sem` at `place`, and its type.
    fn pattern_part(
        &mut self,
        place: PointerValue<'ctx>,
        sem: &Type,
        step: &HirPatternStep,
    ) -> CodegenResult<(PointerValue<'ctx>, Type)> {
        let part = match step {
            HirPatternStep::EnumPayload { slot, .. } => self.payload_slot(place, sem, *slot)?,
            HirPatternStep::Element { index, .. } => self.sequence_part(place, sem, *index)?,
            HirPatternStep::Field { index, .. } => self.field_part(place, sem, *index)?,
            HirPatternStep::Rest { start, .. } => {
                let tail = self.sequence_part(place, sem, *start)?;
                if matches!(sem, Type::Array { .. }) {
                    tail
                } else {
                    let (_, len) = self.load_slice_parts(place, sem)?;
                    let start = len.get_type().const_int(*start, false);
                    let rest_len = self.builder.build_int_sub(len, start, "match.rest.len")?;
                    let fat_llvm = self.get_any_llvm_type(sem)?;
                    let fat = self.entry_alloca(fat_llvm, "match.rest")?;
                    let value = fat_llvm.into_struct_type().get_undef();
                    let value = self
                        .builder
                        .build_insert_value(value, tail, 0, "match.rest")?;
                    let value =
                        self.builder
                            .build_insert_value(value, rest_len, 1, "match.rest")?;
                    self.builder.build_store(fat, value.into_struct_value())?;
                    fat
                }
            }
            HirPatternStep::Deref { .. } => {
                let ptr_ty = self.context.ptr_type(inkwell::AddressSpace::default());
                self.builder
                    .build_load(ptr_ty, place, "match.deref")?
                    .into_pointer_value()
            }
        };
        let ty = match step {
            HirPatternStep::EnumPayload { ty, .. }
            | HirPatternStep::Element { ty, .. }
            | HirPatternStep::Rest { ty, .. }
            | HirPatternStep::Field { ty, .. }
            | HirPatternStep::Deref { ty } => ty,
        };
        Ok((part, Type::from_hir(ty)))
    }

    /// The address of element `index` of the array or slice at `place`.
    fn sequence_part(
        &mut self,
        place: PointerValue<'ctx>,
        sem: &Type,
        index: u64,
    ) -> CodegenResult<PointerValue<'ctx>> {
        let i64_ty = self.context.i64_type();
        let index = i64_ty.const_int(index, false);
        if matches!(sem, Type::Array { .. }) {
            let array_llvm = self.get_any_llvm_type(sem)?;
            // SAFETY: the checker bounds a pattern's elements by the array's length.
            return unsafe {
                self.builder.build_in_bounds_gep(
                    array_llvm,
                    place,
                    &[i64_ty.const_zero(), index],
                    "match.elem",
                )
            }
            .map_err(CodegenError::from);
        }
        let Type::Slice(element) = sem.referent() else {
            return Err(CodegenError::InternalError(
                "an array pattern needs an array or a slice".to_string(),
            ));
        };
        let element_llvm = self.get_any_llvm_type(element)?;
        let (data, _) = self.load_slice_parts(place, sem)?;
        // SAFETY: a `SliceLen` test ahead of every element read proved the index in bounds.
        unsafe {
            self.builder
                .build_in_bounds_gep(element_llvm, data, &[index], "match.elem")
        }
        .map_err(CodegenError::from)
    }

    /// The data pointer and length of the slice borrow at `place`.
    fn load_slice_parts(
        &self,
        place: PointerValue<'ctx>,
        sem: &Type,
    ) -> CodegenResult<(PointerValue<'ctx>, IntValue<'ctx>)> {
        let fat = self
            .builder
            .build_load(self.get_any_llvm_type(sem)?, place, "match.slice")?
            .into_struct_value();
        let data = self.builder.build_extract_value(fat, 0, "match.data")?;
        let len = self
            .builder
            .build_extract_value(fat, 1, "match.slice.len")?;
        Ok((data.into_pointer_value(), len.into_int_value()))
    }

    /// Bring the arm's stored bindings into scope, evaluate its guard (if any), then its
    /// body into the result slot, branching to `merge_bb` on success or `guard_failed`
    /// when the guard fails. Bindings are removed from the name maps before returning.
    ///
    /// Ownership crosses once the guard has passed. Until then the matched value is whole,
    /// so a later arm finds it intact and an exit inside the guard releases all of it.
    fn codegen_arm_body(
        &mut self,
        arm: &HirMatchArm,
        binding_slots: &[BindingSlot<'ctx>],
        matched: &MatchedValue<'_, 'ctx>,
        (result_slot, remainder): (Option<PointerValue<'ctx>>, Option<ArmRemainder<'ctx>>),
        merge_bb: BasicBlock<'ctx>,
        guard_failed: BasicBlock<'ctx>,
    ) -> CodegenResult<()> {
        let takes = self.arm_takes_scrutinee(arm);
        if !takes || arm.guard.is_some() {
            self.restore_matched_owners(matched.disowned)?;
        }

        // An arm binding takes its payload BY VALUE out of a scrutinee the match already
        // disowned, so for the arm's duration the binding is the only owner. Its own drop
        // scope keeps the release inside the arm, where the value is live.
        self.push_drop_scope();
        let mut guard_saved = None;
        if let Some(guard) = &arm.guard {
            guard_saved =
                Some(self.register_bindings(&arm.bindings, binding_slots, ArmOwnership::Lent)?);
            self.codegen_guard(guard, matched, takes, guard_failed)?;
        }
        let registered = self.register_bindings(&arm.bindings, binding_slots, matched.ownership)?;
        let saved = guard_saved.unwrap_or(registered);
        if !takes {
            // A temporary scrutinee no arm binding takes from has no other owner, and
            // nothing in this arm can name it.
            self.drop_unbound_temporary(matched.scrutinee, matched.value)?;
        }
        // Taken: what the arm's bindings left of the value is released here.
        if let Some(remainder) = remainder.filter(|_| takes) {
            self.release_arm_remainder(arm, &remainder)?;
        }

        match result_slot {
            Some(slot) => {
                let val = self.codegen_expr(&arm.body)?;
                if !self.current_block_terminated() {
                    self.mark_moved_for_drop(&arm.body)?;
                    self.builder.build_store(slot, val)?;
                }
            }
            None => {
                // Void match: the body is evaluated for its effect. A unit-returning
                // call must route through the call dispatch so its `void` result is
                // discarded rather than treated as a missing value.
                if let HirExprKind::Call { callee, args } = &arm.body.kind {
                    self.codegen_call_dispatch(callee, args, &arm.body.span)?;
                } else {
                    self.codegen_expr(&arm.body)?;
                }
            }
        }

        if !self.current_block_terminated() {
            self.emit_top_scope_drops()?;
            self.builder.build_unconditional_branch(merge_bb)?;
        }

        self.pop_drop_scope();
        self.restore_bindings(saved);
        Ok(())
    }

    /// Evaluate an arm's guard while the matched value still owns all it holds, and leave
    /// the builder where the guard passed. A temporary scrutinee is registered for the
    /// guard alone, so a `?` or `return` inside it releases the value. The flags of a
    /// matched place are cleared again on failure, for the next arm, and on success when
    /// the arm `takes` it.
    fn codegen_guard(
        &mut self,
        guard: &HirExpr,
        matched: &MatchedValue<'_, 'ctx>,
        takes: bool,
        guard_failed: BasicBlock<'ctx>,
    ) -> CodegenResult<()> {
        let parent_fn = self
            .current_function
            .ok_or_else(|| CodegenError::InternalError("guard outside function".to_string()))?;
        self.push_drop_scope();
        if self.is_fresh_value(matched.scrutinee) && self.pool_depth == 0 {
            let sem = Type::from_hir(&matched.scrutinee.ty);
            self.register_owned_binding(UNBOUND_TEMPORARY, matched.alloca, &sem)?;
        }
        // What the guard built to read goes with the scope it is registered in, whichever
        // way the guard turns out.
        let mark = self.statement_temporaries.len();
        let holds = self.codegen_expr(guard)?.into_int_value();
        self.release_statement_temporaries(mark)?;
        self.pop_drop_scope();
        if self.current_block_terminated() {
            // The guard always leaves, so the arm is unreachable: park it in a block of its own.
            let dead_bb = self.context.append_basic_block(parent_fn, "match.guard.ok");
            self.builder.position_at_end(dead_bb);
            return Ok(());
        }

        let pass_bb = self.context.append_basic_block(parent_fn, "match.guard.ok");
        let fail_bb = if matched.disowned.is_empty() {
            guard_failed
        } else {
            self.context
                .append_basic_block(parent_fn, "match.guard.fail")
        };
        self.builder
            .build_conditional_branch(holds, pass_bb, fail_bb)?;
        if fail_bb != guard_failed {
            self.builder.position_at_end(fail_bb);
            self.clear_matched_owners(matched.disowned)?;
            self.builder.build_unconditional_branch(guard_failed)?;
        }
        self.builder.position_at_end(pass_bb);
        if takes {
            self.clear_matched_owners(matched.disowned)?;
        }
        Ok(())
    }

    /// Hand the matched place the drop flags the match took from it.
    fn restore_matched_owners(
        &self,
        disowned: &[(PointerValue<'ctx>, IntValue<'ctx>)],
    ) -> CodegenResult<()> {
        for (flag_ptr, owned) in disowned {
            self.builder.build_store(*flag_ptr, *owned)?;
        }
        Ok(())
    }

    /// Take the matched place's drop flags back.
    fn clear_matched_owners(
        &self,
        disowned: &[(PointerValue<'ctx>, IntValue<'ctx>)],
    ) -> CodegenResult<()> {
        let unowned = self.context.bool_type().const_zero();
        for (flag_ptr, _) in disowned {
            self.builder.build_store(*flag_ptr, unowned)?;
        }
        Ok(())
    }

    /// Load the discriminant tag (field 0) of the enum at `place`.
    fn load_enum_tag(
        &self,
        place: PointerValue<'ctx>,
        sem: &Type,
    ) -> CodegenResult<IntValue<'ctx>> {
        let enum_llvm = self.get_any_llvm_type(sem)?.into_struct_type();
        let tag_ptr = self
            .builder
            .build_struct_gep(enum_llvm, place, 0, "match.tag.ptr")?;
        let tag = self
            .builder
            .build_load(self.context.i32_type(), tag_ptr, "match.tag")?;
        Ok(tag.into_int_value())
    }

    /// Load the scalar (integer / `char` / `bool`) at `place`.
    fn load_match_scalar(
        &self,
        place: PointerValue<'ctx>,
        sem: &Type,
    ) -> CodegenResult<IntValue<'ctx>> {
        let val = self
            .builder
            .build_load(self.get_any_llvm_type(sem)?, place, "match.scalar")?;
        Ok(val.into_int_value())
    }
}
