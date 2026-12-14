// `pool` blocks: the head of a pool's registered cells, registering a `PoolAware` value
// with its pool, and the sweep that releases them at the block's end.

use crate::codegen::context::{CodegenContext, DropEntry, DropTarget};
use crate::errors::{CodegenError, CodegenResult};
use crate::types::Type;
use inkwell::module::Linkage;
use inkwell::values::{BasicValueEnum, FunctionValue, GlobalValue, PointerValue};
use inkwell::{AddressSpace, IntPredicate};

const POOL_HEAD_GLOBAL: &str = "__neuro_pool_head";
const POOL_REGISTER_FN: &str = "__neuro_pool_register";
const POOL_SWEEP_FN: &str = "__neuro_pool_sweep";

/// Fields of a registration cell: the previously registered cell, the instance, its
/// `bulk_release` thunk, and the instance's drop flag. Pushing onto the head is what
/// makes the list reverse-registration order the moment it is walked forward.
const CELL_NEXT: u32 = 0;
const CELL_INSTANCE: u32 = 1;
const CELL_RELEASE: u32 = 2;
const CELL_FLAG: u32 = 3;
const CELL_FIELDS: u64 = 4;
/// Fields past the header in a binding's cell (`pool_registration_slot`): the drop flag
/// and the instance itself.
const SLOT_FLAG: u32 = 4;
const SLOT_INSTANCE: u32 = 5;

/// The prelude struct `register_with_pool` names. Matched here by name, the way the
/// trait itself is: a program that shadows it withdraws the opt-in with it.
const POOL_HANDLE_STRUCT: &str = "PoolHandle";

impl<'ctx> CodegenContext<'ctx> {
    /// Read the registration list's head, which a `pool` body saves on entry and hands
    /// back to [`emit_pool_sweep`](CodegenContext::emit_pool_sweep) as the point the
    /// sweep must stop at. A nested block therefore releases its own registrations and
    /// leaves the enclosing block's alone.
    pub(crate) fn emit_pool_head(&self) -> CodegenResult<PointerValue<'ctx>> {
        let ptr_type = self.context.ptr_type(AddressSpace::default());
        Ok(self
            .builder
            .build_load(ptr_type, self.pool_head().as_pointer_value(), "pool.head")?
            .into_pointer_value())
    }

    /// Run `bulk_release` over everything registered since `stop`, newest first, and
    /// unlink each cell as it goes. Emitted immediately before the mark restore: the
    /// cells themselves live in the arena, so the restore reclaims them too.
    pub(crate) fn emit_pool_sweep(&self, stop: PointerValue<'ctx>) -> CodegenResult<()> {
        let sweep = self.get_or_build_pool_sweep()?;
        self.builder.build_call(sweep, &[stop.into()], "")?;
        Ok(())
    }

    /// The struct or enum a `pool` body registers its `PoolAware` values through, when one
    /// is open and the type opts in. `None` leaves the binding on the ordinary drop
    /// path, which is what every type outside a pool takes.
    pub(crate) fn pool_registered_type(&self, ty: &Type) -> Option<String> {
        if self.pool_depth == 0 {
            return None;
        }
        let (Type::Struct(name) | Type::Enum(name)) = ty else {
            return None;
        };
        self.pool_aware_types.contains(name).then(|| name.clone())
    }

    /// Storage for a `PoolAware` binding of LLVM type `llvm_ty` that the innermost open
    /// `pool` releases, and its drop flag: both inside the binding's own registration
    /// cell, pushed onto the list the block's closing brace sweeps in reverse. Returns
    /// `(storage, flag)`; the flag is armed.
    ///
    /// A cell per evaluation is what lets a loop register one value per iteration: a
    /// stack slot and flag would be shared by every iteration, so the sweep would see the
    /// last value through every cell and release it once. The cell lives in the arena,
    /// so the mark restore reclaims it after the sweep, and a mutation made after
    /// registration is what `bulk_release` reads. When the allocator fails the binding
    /// falls back to a stack slot and goes unregistered, and so unreleased: out of
    /// memory, nothing better is left.
    pub(crate) fn pool_registration_slot(
        &mut self,
        struct_name: &str,
        llvm_ty: inkwell::types::BasicTypeEnum<'ctx>,
    ) -> CodegenResult<(PointerValue<'ctx>, PointerValue<'ctx>)> {
        let release = self.pool_aware_method(struct_name, "bulk_release")?;
        let ptr_type = self.context.ptr_type(AddressSpace::default());
        let bool_type = self.context.bool_type();
        // The cell's header, then the flag and the instance it points at.
        let slot_type = self.context.struct_type(
            &[
                ptr_type.into(),
                ptr_type.into(),
                ptr_type.into(),
                ptr_type.into(),
                bool_type.into(),
                llvm_ty,
            ],
            false,
        );
        let size = slot_type
            .size_of()
            .ok_or_else(|| CodegenError::InternalError("registration cell has no size".into()))?;
        let register = self.get_or_build_pool_register()?;
        let cell = self
            .builder
            .build_call(
                register,
                &[
                    release.as_global_value().as_pointer_value().into(),
                    size.into(),
                ],
                "pool.cell",
            )?
            .try_as_basic_value()
            .basic()
            .ok_or_else(|| CodegenError::InternalError("pool register returned void".into()))?
            .into_pointer_value();
        let fallback = self.entry_alloca(slot_type, "pool.cell.fallback")?;
        let missing = self.builder.build_is_null(cell, "pool.cell.missing")?;
        let base = self
            .builder
            .build_select(missing, fallback, cell, "pool.cell.base")?
            .into_pointer_value();
        let instance =
            self.builder
                .build_struct_gep(slot_type, base, SLOT_INSTANCE, "pool.instance")?;
        let flag = self
            .builder
            .build_struct_gep(slot_type, base, SLOT_FLAG, "pool.flag")?;
        for (index, value) in [(CELL_INSTANCE, instance), (CELL_FLAG, flag)] {
            let field = self
                .builder
                .build_struct_gep(slot_type, base, index, "pool.cell.field")?;
            self.builder.build_store(field, value)?;
        }
        self.builder
            .build_store(flag, bool_type.const_int(1, false))?;
        Ok((instance, flag))
    }

    /// Bind `name`, at `storage` with drop flag `flag` from
    /// [`pool_registration_slot`](CodegenContext::pool_registration_slot), to the arena
    /// instead of to its own scope exit.
    ///
    /// `announce` calls the type's `register_with_pool` with the active arena's handle,
    /// for a value the block constructs. A value moved in from a binding the block
    /// already registered is not announced: the language has `register_with_pool` called
    /// by the *constructor*, so running it again would register one resource twice. Its
    /// cell is still needed, because the move cleared the source's flag, so this is the
    /// binding the sweep must release.
    pub(crate) fn bind_pool_registered(
        &mut self,
        name: &str,
        struct_name: &str,
        storage: PointerValue<'ctx>,
        flag: PointerValue<'ctx>,
        announce: bool,
    ) -> CodegenResult<()> {
        if announce {
            self.announce_pool_registration(struct_name, storage)?;
        }
        if let Some(scope) = self.drop_scopes.last_mut() {
            scope.push(DropEntry {
                name: name.to_string(),
                storage_ptr: storage,
                flag_ptr: flag,
                target: DropTarget::PoolRegistered,
                held: Vec::new(),
            });
        }
        Ok(())
    }

    /// Call `type_name`'s `register_with_pool` on the value at `storage` with the innermost
    /// open pool's handle.
    pub(crate) fn announce_pool_registration(
        &mut self,
        type_name: &str,
        storage: PointerValue<'ctx>,
    ) -> CodegenResult<()> {
        let registrar = self.pool_aware_method(type_name, "register_with_pool")?;
        let handle = self.emit_pool_handle()?;
        self.builder
            .build_call(registrar, &[storage.into(), handle.into()], "")?;
        Ok(())
    }

    pub(super) fn pool_aware_method(
        &self,
        struct_name: &str,
        method: &str,
    ) -> CodegenResult<FunctionValue<'ctx>> {
        let mangled = format!("{struct_name}__{method}");
        self.functions
            .get(&mangled)
            .copied()
            .ok_or(CodegenError::UndefinedFunction(mangled))
    }

    /// A `PoolHandle` holding the innermost open pool's arena mark. The mark is not a
    /// unique id, since two regions opened with nothing allocated between them share it,
    /// and the field is private, so no program can read it. Stack-allocated per
    /// registration: `register_with_pool` takes it by reference and may not keep it.
    pub(super) fn emit_pool_handle(&self) -> CodegenResult<PointerValue<'ctx>> {
        let mark = *self.pool_marks.last().ok_or_else(|| {
            CodegenError::InternalError("pool registration outside a pool region".to_string())
        })?;
        let handle_type = self.get_any_llvm_type(&Type::Struct(POOL_HANDLE_STRUCT.to_string()))?;
        let handle = self.entry_alloca(handle_type, "pool.handle")?;
        let id = self
            .builder
            .build_struct_gep(handle_type, handle, 0, "pool.handle.id")?;
        self.builder.build_store(id, mark)?;
        Ok(handle)
    }

    /// The `{ next, instance, release, flag }` cell one registration occupies.
    pub(super) fn pool_cell_type(&self) -> inkwell::types::StructType<'ctx> {
        let ptr_type = self.context.ptr_type(AddressSpace::default());
        self.context
            .struct_type(&[ptr_type.into(); CELL_FIELDS as usize], false)
    }

    /// The internal global `name`, created holding `initial` on first use.
    pub(super) fn internal_global(
        &self,
        name: &str,
        initial: BasicValueEnum<'ctx>,
    ) -> GlobalValue<'ctx> {
        if let Some(existing) = self.module.get_global(name) {
            return existing;
        }
        let global = self.module.add_global(initial.get_type(), None, name);
        global.set_linkage(Linkage::Internal);
        global.set_initializer(&initial);
        global
    }

    pub(super) fn pool_head(&self) -> GlobalValue<'ctx> {
        let null = self.context.ptr_type(AddressSpace::default()).const_null();
        self.internal_global(POOL_HEAD_GLOBAL, null.into())
    }

    /// `__neuro_pool_register(release, size) -> cell`: allocate a `size`-byte cell from
    /// the arena, fill in its link and `bulk_release` thunk and push it onto the list.
    /// The caller fills in the instance and flag, which live inside the cell. Null when
    /// the allocator failed, and then nothing is linked.
    pub(super) fn get_or_build_pool_register(&self) -> CodegenResult<FunctionValue<'ctx>> {
        if let Some(existing) = self.module.get_function(POOL_REGISTER_FN) {
            return Ok(existing);
        }
        let ptr_type = self.context.ptr_type(AddressSpace::default());
        let i64_type = self.context.i64_type();
        let function = self.module.add_function(
            POOL_REGISTER_FN,
            ptr_type.fn_type(&[ptr_type.into(), i64_type.into()], false),
            Some(Linkage::Internal),
        );
        // Resolved before the detached body opens: building a helper's body inside
        // another's would leave the builder parked in the wrong block on the way out.
        let alloc = self.get_or_build_arena_alloc()?;
        self.detached(|| {
            let entry = self.context.append_basic_block(function, "entry");
            let link = self.context.append_basic_block(function, "link");
            let done = self.context.append_basic_block(function, "done");
            let cell_type = self.pool_cell_type();

            self.builder.position_at_end(entry);
            let size = self.param(function, 1)?;
            let cell = self
                .builder
                .build_call(alloc, &[size.into()], "pool.cell")?
                .try_as_basic_value()
                .basic()
                .ok_or_else(|| CodegenError::InternalError("arena alloc returned void".into()))?
                .into_pointer_value();
            let missing = self.builder.build_is_null(cell, "pool.cell.missing")?;
            self.builder.build_conditional_branch(missing, done, link)?;

            self.builder.position_at_end(link);
            let head_global = self.pool_head();
            let head =
                self.builder
                    .build_load(ptr_type, head_global.as_pointer_value(), "pool.head")?;
            for (index, value) in [(CELL_NEXT, head), (CELL_RELEASE, self.param(function, 0)?)] {
                let slot =
                    self.builder
                        .build_struct_gep(cell_type, cell, index, "pool.cell.field")?;
                self.builder.build_store(slot, value)?;
            }
            self.builder
                .build_store(head_global.as_pointer_value(), cell)?;
            self.builder.build_unconditional_branch(done)?;

            self.builder.position_at_end(done);
            self.builder.build_return(Some(&cell))?;
            Ok(())
        })?;
        Ok(function)
    }

    pub(super) fn get_or_build_pool_sweep(&self) -> CodegenResult<FunctionValue<'ctx>> {
        if let Some(existing) = self.module.get_function(POOL_SWEEP_FN) {
            return Ok(existing);
        }
        let ptr_type = self.context.ptr_type(AddressSpace::default());
        let bool_type = self.context.bool_type();
        let function = self.module.add_function(
            POOL_SWEEP_FN,
            self.context.void_type().fn_type(&[ptr_type.into()], false),
            Some(Linkage::Internal),
        );
        let release = self.release_fn()?;
        self.detached(|| {
            let entry = self.context.append_basic_block(function, "entry");
            let walk = self.context.append_basic_block(function, "walk");
            let body = self.context.append_basic_block(function, "body");
            let call = self.context.append_basic_block(function, "call");
            let unlink = self.context.append_basic_block(function, "unlink");
            let done = self.context.append_basic_block(function, "done");
            let cell_type = self.pool_cell_type();
            let head_global = self.pool_head();
            let stop = self.param(function, 0)?.into_pointer_value();

            self.builder.position_at_end(entry);
            self.builder.build_unconditional_branch(walk)?;

            self.builder.position_at_end(walk);
            let cell = self
                .builder
                .build_load(ptr_type, head_global.as_pointer_value(), "pool.cell")?
                .into_pointer_value();
            let reached_stop =
                self.builder
                    .build_int_compare(IntPredicate::EQ, cell, stop, "pool.at.stop")?;
            self.builder
                .build_conditional_branch(reached_stop, done, body)?;

            self.builder.position_at_end(body);
            let load_field = |index: u32| -> CodegenResult<PointerValue<'ctx>> {
                let slot =
                    self.builder
                        .build_struct_gep(cell_type, cell, index, "pool.cell.field")?;
                Ok(self
                    .builder
                    .build_load(ptr_type, slot, "pool.cell.value")?
                    .into_pointer_value())
            };
            let next = load_field(CELL_NEXT)?;
            let instance = load_field(CELL_INSTANCE)?;
            let thunk = load_field(CELL_RELEASE)?;
            let flag = load_field(CELL_FLAG)?;
            // Unlinked before the call so a `bulk_release` that itself enters a pool
            // cannot walk a cell this sweep has already claimed.
            self.builder
                .build_store(head_global.as_pointer_value(), next)?;
            let live = self
                .builder
                .build_load(bool_type, flag, "pool.cell.live")?
                .into_int_value();
            self.builder.build_conditional_branch(live, call, unlink)?;

            self.builder.position_at_end(call);
            let thunk_type = self.context.void_type().fn_type(&[ptr_type.into()], false);
            self.builder
                .build_indirect_call(thunk_type, thunk, &[instance.into()], "")?;
            self.builder.build_store(flag, bool_type.const_zero())?;
            self.builder.build_unconditional_branch(unlink)?;

            self.builder.position_at_end(unlink);
            // A no-op for the cells the arena holds; it matters only for one the
            // allocator spilled to the heap because the chunk was full.
            self.builder.build_call(release, &[cell.into()], "")?;
            self.builder.build_unconditional_branch(walk)?;

            self.builder.position_at_end(done);
            self.builder.build_return(None)?;
            Ok(())
        })?;
        Ok(function)
    }
}
