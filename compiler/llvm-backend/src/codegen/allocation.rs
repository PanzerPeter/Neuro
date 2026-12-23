// The heap allocators generated code calls: libc's, with a refused request turned into
// `panic: out of memory`.
//
// The test sits in one internal function per libc allocator rather than at each call, so the
// IR stays small at `-O0` and inlining still shows the optimizer a plain `malloc` it may elide.
// Only the arena calls libc directly, for a chunk it can do without.

use inkwell::IntPredicate;
use inkwell::attributes::{Attribute, AttributeLoc};
use inkwell::module::{Linkage, Module};
use inkwell::values::{BasicMetadataValueEnum, FunctionValue, IntValue, PointerValue};

use crate::ExternalBodies;
use crate::codegen::context::CodegenContext;
use crate::errors::{CodegenError, CodegenResult};

const HEAP_ALLOC_FN: &str = "__neuro_alloc";
const HEAP_ALIGNED_ALLOC_FN: &str = "__neuro_aligned_alloc";
/// `(size: i64)`, which prints the panic and aborts.
const OUT_OF_MEMORY_FN: &str = "__neuro_out_of_memory";
/// What a host body's `malloc` is called until the body is linked.
const BODY_ALLOC_FN: &str = "__neuro_body_alloc";

/// Room for the diagnostic with the longest `u64` in it.
const MESSAGE_CAPACITY: u32 = 96;

impl<'ctx> CodegenContext<'ctx> {
    /// `(size: i64) -> ptr` on the heap, which panics rather than return null for a request of
    /// at least one byte. A zero-byte request may still answer null.
    pub(crate) fn heap_alloc_fn(&self) -> CodegenResult<FunctionValue<'ctx>> {
        self.get_or_build_checked(HEAP_ALLOC_FN, self.get_or_declare_malloc(), 0)
    }

    /// The over-aligned counterpart of [`heap_alloc_fn`](CodegenContext::heap_alloc_fn), in the
    /// host libc's argument order.
    pub(crate) fn heap_aligned_alloc_fn(&self) -> CodegenResult<FunctionValue<'ctx>> {
        let size = if cfg!(target_os = "windows") { 0 } else { 1 };
        self.get_or_build_checked(
            HEAP_ALIGNED_ALLOC_FN,
            self.get_or_declare_aligned_alloc(),
            size,
        )
    }

    /// Build `name`, which forwards to `libc` and checks what it returns. Parameter `size` is
    /// the byte count.
    fn get_or_build_checked(
        &self,
        name: &str,
        libc: FunctionValue<'ctx>,
        size: u32,
    ) -> CodegenResult<FunctionValue<'ctx>> {
        if let Some(existing) = self.module.get_function(name) {
            return Ok(existing);
        }
        let function = self
            .module
            .add_function(name, libc.get_type(), Some(Linkage::Internal));
        self.detached(|| {
            let entry = self.context.append_basic_block(function, "entry");
            self.builder.position_at_end(entry);
            let args: Vec<BasicMetadataValueEnum> =
                function.get_param_iter().map(Into::into).collect();
            let block = self
                .builder
                .build_call(libc, &args, "alloc.block")?
                .try_as_basic_value()
                .basic()
                .ok_or_else(|| CodegenError::InternalError(format!("{name} got no pointer")))?
                .into_pointer_value();
            let size = self.param(function, size)?.into_int_value();
            self.check_allocated(function, block, size)?;
            self.builder.build_return(Some(&block))?;
            Ok(())
        })?;
        Ok(function)
    }

    /// Panic when `block`, which `function` was just handed for `size` bytes, is null and
    /// `size` is not zero. The builder is left where the block is good.
    pub(crate) fn check_allocated(
        &self,
        function: FunctionValue<'ctx>,
        block: PointerValue<'ctx>,
        size: IntValue<'ctx>,
    ) -> CodegenResult<()> {
        let refused = self.context.append_basic_block(function, "alloc.refused");
        let done = self.context.append_basic_block(function, "alloc.done");
        let granted = self.builder.build_is_not_null(block, "alloc.granted")?;
        let empty = self.builder.build_int_compare(
            IntPredicate::EQ,
            size,
            size.get_type().const_zero(),
            "alloc.empty",
        )?;
        let good = self.builder.build_or(granted, empty, "alloc.good")?;
        let branch = self.builder.build_conditional_branch(good, done, refused)?;
        self.mark_cold_branch(branch)?;

        self.builder.position_at_end(refused);
        self.builder
            .build_call(self.out_of_memory_fn(), &[size.into()], "")?;
        self.builder.build_unreachable()?;
        self.builder.position_at_end(done);
        Ok(())
    }

    fn out_of_memory_fn(&self) -> FunctionValue<'ctx> {
        if let Some(existing) = self.module.get_function(OUT_OF_MEMORY_FN) {
            return existing;
        }
        let function = self.module.add_function(
            OUT_OF_MEMORY_FN,
            self.context
                .void_type()
                .fn_type(&[self.context.i64_type().into()], false),
            Some(Linkage::Internal),
        );
        for attribute in ["cold", "noreturn", "noinline", "minsize"] {
            function.add_attribute(
                AttributeLoc::Function,
                self.context
                    .create_enum_attribute(Attribute::get_named_enum_kind_id(attribute), 0),
            );
        }
        function
    }

    /// Write the body of the out-of-memory panic, when the module or one of the `external`
    /// bodies it is about to link allocates. Runs before the stdout drain is placed, which has
    /// to precede the message, and so before those bodies are in.
    pub(crate) fn define_out_of_memory(
        &mut self,
        external: &[ExternalBodies],
    ) -> CodegenResult<()> {
        if external
            .iter()
            .any(|bodies| bodies.llvm_ir.contains("@malloc("))
        {
            self.heap_alloc_fn()?;
        }
        let Some(function) = self.module.get_function(OUT_OF_MEMORY_FN) else {
            return Ok(());
        };
        let resume_at = self.builder.get_insert_block();
        let entry = self.context.append_basic_block(function, "entry");
        self.builder.position_at_end(entry);
        let i8_type = self.context.i8_type();
        let i64_type = self.context.i64_type();
        // On the stack: there may be no heap left to format it in.
        let message = self
            .builder
            .build_alloca(i8_type.array_type(MESSAGE_CAPACITY), "oom.message")?;
        let format = self.text_global(
            "panic: out of memory: the system refused %llu bytes\n\0",
            "oom.format",
        );
        let capacity = i64_type.const_int(u64::from(MESSAGE_CAPACITY), false);
        let size = self.param(function, 0)?;
        let length = self
            .builder
            .build_call(
                self.get_or_declare_snprintf(),
                &[
                    message.into(),
                    capacity.into(),
                    format.as_pointer_value().into(),
                    size.into(),
                ],
                "oom.length",
            )?
            .try_as_basic_value()
            .basic()
            .ok_or_else(|| CodegenError::InternalError("snprintf returned void".to_string()))?
            .into_int_value();
        let length = self
            .builder
            .build_int_z_extend(length, i64_type, "oom.length.wide")?;
        self.emit_write(message.into(), length)?;
        self.emit_abort_unreachable()?;
        if let Some(first) = entry.get_first_instruction() {
            self.process_exit_points.push(first);
        }
        match resume_at {
            Some(block) => self.builder.position_at_end(block),
            None => self.builder.clear_insertion_position(),
        }
        Ok(())
    }

    /// Point the allocations of the host bodies just linked at the checked allocator.
    pub(crate) fn check_body_allocations(&self) -> CodegenResult<()> {
        let Some(declared) = self.module.get_function(BODY_ALLOC_FN) else {
            return Ok(());
        };
        declared.replace_all_uses_with(self.heap_alloc_fn()?);
        // SAFETY: the declaration has no uses left, and nothing else holds it.
        unsafe { declared.delete() };
        Ok(())
    }
}

/// Rename a host body's `malloc`, so that once linked its calls are told apart from the
/// checked allocator's own. Runs after the body is optimized, while `malloc` is still a name
/// the optimizer knows.
pub(crate) fn set_body_allocations_apart(module: &Module<'_>) {
    if let Some(malloc) = module.get_function("malloc") {
        malloc.as_global_value().set_name(BODY_ALLOC_FN);
    }
}
