// Tensor handles, their buffers and the operations over them.

use super::{function_body, module_ir};
use crate::OptimizationLevelSetting;

/// A tensor value is a filled-in `DLManagedTensorVersioned`, not a bare
/// buffer pointer with a conversion step waiting at an FFI boundary.
#[test]
fn a_tensor_value_is_a_populated_dlpack_handle() {
    let source = r#"
        func main() -> i32 {
            val m: Tensor<f32, [2, 3]> = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
            return 0
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);

    // Shape and strides are shared per tensor type; strides count elements, not bytes.
    assert!(
        ir.contains("@__neuro_dlpack_shape_f32_2x3 = private constant [2 x i64] [i64 2, i64 3]")
    );
    assert!(
        ir.contains("@__neuro_dlpack_strides_f32_2x3 = private constant [2 x i64] [i64 3, i64 1]")
    );

    let body = function_body(&ir, "main");
    // version { 1, 1 }: the versioned structure, not the deprecated one.
    assert!(body.contains("store { i32, i32 } { i32 1, i32 1 }"));
    // device { kDLCPU, 0 }.
    assert!(body.contains("store { i32, i32 } { i32 1, i32 0 }"));
    // dtype { kDLFloat, 32 bits, 1 lane }.
    assert!(body.contains("store { i8, i8, i16 } { i8 2, i8 32, i16 1 }"));
    assert!(
        body.contains("store i32 2, ptr %dlpack.field"),
        "ndim is the rank"
    );
    assert!(body.contains("store ptr @__neuro_dlpack_shape_f32_2x3"));
    assert!(body.contains("store ptr @__neuro_dlpack_strides_f32_2x3"));
    assert!(body.contains("store ptr @__neuro_dlpack_deleter"));
}

/// `manager_ctx` carries the compiler's own per-tensor control block, which trails the
/// exchange structure inside the SAME allocation: reserving the field costs a store,
/// not a second `malloc` and not a second free.
#[test]
fn a_handle_carries_a_control_block_inside_its_own_allocation() {
    let source = r#"
        func main() -> i32 {
            val m: Tensor<f32, [2, 3]> = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
            return 0
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    let body = function_body(&ir, "main");

    // The control block is reached from the handle itself, so `manager_ctx` is an
    // interior pointer rather than null.
    assert!(
        body.contains("%dlpack.control = getelementptr inbounds"),
        "the control block trails the handle:\n{body}"
    );
    assert!(
        body.contains("store ptr %dlpack.control, ptr %dlpack.field"),
        "`manager_ctx` addresses the control block:\n{body}"
    );
    // Six f32 elements: the unpadded run the buffer holds.
    assert!(
        body.contains("store i64 24, ptr %dlpack.field"),
        "the control block records the element buffer's byte length:\n{body}"
    );
    // One `malloc` for handle plus control block, one over-aligned allocation for the
    // elements. The reservation added neither.
    assert_eq!(body.matches("call ptr @__neuro_alloc(").count(), 1);
    assert_eq!(body.matches("call ptr @__neuro_aligned_alloc(").count(), 1);
}

/// The element buffer comes from the over-aligned allocator at DLPack's 64-byte
/// alignment, and only the elements themselves are copied into it: the padding is the
/// allocator's.
#[test]
fn a_tensor_buffer_meets_the_dlpack_alignment() {
    let source = r#"
        func main() -> i32 {
            val m: Tensor<f32, [2, 3]> = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
            return 0
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    let body = function_body(&ir, "main");
    // 24 bytes of elements round up to one whole alignment unit, so both arguments
    // are 64 here whichever way round the platform takes them.
    assert!(body.contains("call ptr @__neuro_aligned_alloc(i64 64, i64 64)"));
    assert!(
        body.contains("i64 24)"),
        "six f32 elements are 24 bytes to copy"
    );
}

/// The two spellings of the over-aligned allocator take the same pair of `size_t`s the
/// other way round, so a buffer larger than one alignment unit pins the order: passing
/// them the wrong way round asks for 64 bytes at 256-byte alignment and overruns.
#[test]
fn the_over_aligned_allocator_is_called_in_its_platforms_argument_order() {
    let source = r#"
        func main() -> i32 {
            val m = Tensor::<f32, [64]>::zeros()
            return 0
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    let body = function_body(&ir, "main");
    let expected = if cfg!(target_os = "windows") {
        // `_aligned_malloc(size, alignment)`
        "call ptr @__neuro_aligned_alloc(i64 256, i64 64)"
    } else {
        // `aligned_alloc(alignment, size)`
        "call ptr @__neuro_aligned_alloc(i64 64, i64 256)"
    };
    assert!(body.contains(expected), "expected {expected} in:\n{body}");
}

/// Release runs through the handle's own `deleter` field, so a tensor leaving scope
/// performs exactly the release a foreign owner of the handle would.
#[test]
fn a_tensor_is_released_through_its_own_deleter() {
    let source = r#"
        func main() -> i32 {
            val m = Tensor::<f32, [4, 4]>::identity()
            return 0
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    let body = function_body(&ir, "main");
    assert!(body.contains("%dlpack.deleter = load ptr"));
    assert!(body.contains("call void %dlpack.deleter(ptr %tensor.drop.handle)"));

    // Each block goes back to the allocator that produced it: the buffer to the
    // release paired with the over-aligned allocation, the structure to plain `free`.
    // On Windows `free` cannot release an over-aligned block, so crossing them
    // corrupts the heap rather than leaking.
    let deleter = function_body(&ir, "__neuro_dlpack_deleter");
    let data_free = deleter
        .find("call void @__neuro_aligned_release(ptr %dlpack.data)")
        .expect("the deleter frees the element buffer");
    let self_free = deleter
        .rfind("call void @__neuro_release(ptr %0)")
        .expect("the deleter frees the structure");
    // The buffer is freed before the structure that names it.
    assert!(data_free < self_free);

    // The deleter never reads `manager_ctx`, which on a handle built elsewhere is a foreign
    // producer's context.
    assert!(!deleter.contains("manager"));
}

/// A reduction's receiver that no binding owns is moved into the reduction, which releases
/// it once the fold has read it. Without that release `(&a + &b).sum()` leaks the
/// operator's buffer per evaluation. A call computed on the host is expanded where it is
/// made, so the release is in `main`.
#[test]
fn a_reduction_releases_an_unbound_receiver() {
    let source = r#"
        func main() -> i32 {
            val a: Tensor<i32, [4]> = [1, 2, 3, 4]
            val b: Tensor<i32, [4]> = [1, 2, 3, 4]
            return (&a + &b).sum()
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    // `__tensor_op_0` is the sum of `a` and `b`; `__tensor_op_1` folds it.
    let body = function_body(&ir, "main");
    let fold = body
        .find("call void @__neuro_mlir___tensor_op_1(")
        .expect("the reduction calls its body");
    let release = body[fold..]
        .find("dlpack.deleter")
        .map(|at| at + fold)
        .expect("the temporary is released after the fold");
    assert!(release > fold);
}

/// A checked body's status word is a stack slot of the caller's frame. An expanded call
/// sits wherever it is written, so a slot allocated there was a fresh one per loop
/// iteration, and an integer tensor division in a long enough loop overflowed the stack.
#[test]
fn an_expanded_checked_call_allocates_its_status_word_once() {
    let source = r#"
        func main() -> i32 {
            val a: Tensor<i32, [4]> = [1, 2, 3, 4]
            mut i = 0
            mut s = 0
            while i < 10 {
                val q = &a / &a
                s = s + q[0]
                i = i + 1
            }
            s
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O2);
    let body = function_body(&ir, "main");
    let entry = body.split("\n\n").next().unwrap_or(body);
    assert!(
        entry.contains("%external.status = alloca"),
        "the status word must be allocated in the entry block:\n{body}"
    );
}

/// A receiver that IS a binding keeps its single release at scope exit: releasing it at
/// the reduction as well would free the buffer twice.
#[test]
fn a_reduction_leaves_a_bound_receiver_to_its_own_drop() {
    let source = r#"
        func main() -> i32 {
            val a: Tensor<i32, [4]> = [1, 2, 3, 4]
            return a.sum()
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    // Lent to the reduction, so released once: `a` at its scope exit. The other release is
    // the one-element tensor the sum comes back in.
    let body = function_body(&ir, "main");
    assert_eq!(
        body.matches("call void %dlpack.deleter").count(),
        2,
        "a bound receiver is released exactly once, in:\n{body}"
    );
}

/// The in-place guarantee, read off the IR: a compound assignment allocates nothing.
///
/// The update runs against the buffer the target's handle already addresses, so the
/// handle and its `data` pointer are the same values after the statement as before:
/// which is what keeps a pointer held by an optimizer or a foreign DLPack consumer
/// valid. The desugaring this node replaces would build a second tensor here.
#[test]
fn a_tensor_compound_assignment_allocates_nothing() {
    let source = r#"
        func update(w: &mut Tensor<f32, [8, 8]>) { }

        func step(g: &Tensor<f32, [8, 8]>) -> i32 {
            mut w = Tensor::<f32, [8, 8]>::zeros()
            w -= g
            w += g
            return 0
        }

        func main() -> i32 {
            return 0
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    let body = function_body(&ir, "neuro.fn.step");
    // One allocation for `zeros()`, and none for either update.
    assert_eq!(
        body.matches("call ptr @__neuro_aligned_alloc").count(),
        1,
        "only the construction allocates:\n{body}"
    );
    // Each update is one call of its body, which writes the target's buffer.
    assert_eq!(
        body.matches("call void @__neuro_mlir___tensor_op_").count(),
        2,
        "{body}"
    );
}

/// A tensor's arithmetic is its element's arithmetic, so an integer update carries the
/// same debug-tier overflow guard the scalar operator does, and a float update does
/// not (IEEE-754 has an answer for every pair).
#[test]
fn an_integer_compound_assignment_keeps_the_scalar_overflow_guard() {
    let source = r#"
        func step(g: &Tensor<i32, [4]>) -> i32 {
            mut w = Tensor::<i32, [4]>::zeros()
            w += g
            return 0
        }

        func main() -> i32 {
            return 0
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    let body = function_body(&ir, "__neuro_mlir___tensor_op_0");
    assert!(
        body.contains("@llvm.sadd.with.overflow.i32"),
        "an i32 element overflows the way an i32 scalar does:\n{body}"
    );
}

/// Each element type reaches its own DLPack type code and width.
#[test]
fn every_element_type_carries_its_own_dlpack_dtype() {
    let cases = [
        ("i32", "{ i8 0, i8 32, i16 1 }"),
        ("u8", "{ i8 1, i8 8, i16 1 }"),
        ("f64", "{ i8 2, i8 64, i16 1 }"),
        ("bf16", "{ i8 4, i8 16, i16 1 }"),
        ("bool", "{ i8 6, i8 8, i16 1 }"),
    ];
    for (element, dtype) in cases {
        let source = format!(
            r#"
            func main() -> i32 {{
                val t = Tensor::<{}, [2, 2]>::zeros()
                return 0
            }}
        "#,
            element
        );
        let ir = module_ir(&source, OptimizationLevelSetting::O0);
        let body = function_body(&ir, "main");
        assert!(
            body.contains(&format!("store {{ i8, i8, i16 }} {}", dtype)),
            "`{}` should carry dtype {}",
            element,
            dtype
        );
    }
}

/// A rank-0 tensor has no axis to describe, so DLPack's spelling for a scalar, null
/// `shape` and `strides` with `ndim` 0, is what it gets.
#[test]
fn a_rank_zero_tensor_has_null_shape_and_strides() {
    let source = r#"
        func main() -> i32 {
            val s: Tensor<f32, []> = Tensor::scalar(42.0)
            return 0
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    assert!(!ir.contains("__neuro_dlpack_shape_f32_"));
    let body = function_body(&ir, "main");
    assert!(body.contains("store i32 0, ptr %dlpack.field"), "ndim is 0");
}

/// A statically shaped tensor has its whole shape in its type, so the buffer is a
/// flat row-major array. It lives out of line: the constant lands in `.rodata` and
/// the binding gets an owning copy of it.
#[test]
fn a_tensor_literal_lowers_to_a_flat_row_major_buffer() {
    let source = r#"
        func main() -> i32 {
            val m: Tensor<f32, [2, 3]> = [
                [1.0, 2.0, 3.0],
                [4.0, 5.0, 6.0]
            ]
            return 0
        }
    "#;

    let ir = module_ir(source, OptimizationLevelSetting::O0);
    assert!(
        ir.contains("private constant [6 x float]"),
        "a [2, 3] tensor is a 6-element buffer:\n{ir}"
    );
    assert!(
        ir.contains("float 3.000000e+00") && ir.contains("float 6.000000e+00"),
        "the literal's values must reach the buffer:\n{ir}"
    );
    let body = function_body(&ir, "main");
    assert!(
        body.contains("call ptr @__neuro_alloc(") && body.contains("@memcpy"),
        "the buffer is allocated and copied into, not held as a value:\n{body}"
    );
}

/// A tensor owns its buffer, so a binding releases it when its scope ends, under the
/// same drop flag a move clears.
#[test]
fn a_tensor_binding_frees_its_buffer_at_scope_exit() {
    let source = r#"
        func main() -> i32 {
            val z = Tensor::<f32, [4, 4]>::zeros()
            return 0
        }
    "#;

    let ir = module_ir(source, OptimizationLevelSetting::O0);
    let body = function_body(&ir, "main");
    assert!(
        body.contains("call void %dlpack.deleter("),
        "the binding releases its tensor through the handle's deleter:\n{body}"
    );
    assert!(
        body.contains("drop.run"),
        "the release is guarded by the binding's drop flag:\n{body}"
    );
}

/// BUG-147: a fill is written by a run-time loop, so neither the compiler's memory nor the
/// binary grows with the element count. A constant per element made a large `zeros()`
/// exhaust the compiler's memory and put the whole buffer in `.rodata`.
#[test]
fn regression_bug_147_a_fill_is_written_by_a_loop_not_a_constant_per_element() {
    let source = r#"
        func main() -> i32 {
            val z = Tensor::<f32, [1000, 1000]>::zeros()
            val o = Tensor::<f32, [1000, 1000]>::ones()
            return 0
        }
    "#;

    let ir = module_ir(source, OptimizationLevelSetting::O0);
    assert!(
        ir.contains("tensor.fill.head") && !ir.contains("[1000000 x float] "),
        "a fill is a loop over the buffer, with no per-element constant:\n{ir}"
    );
}

/// The diagonal is what distinguishes `identity()` from `ones()`: each slot compares its
/// row with its column. The values themselves are checked end to end.
#[test]
fn an_identity_tensor_compares_row_and_column_per_slot() {
    let source = r#"
        func main() -> i32 {
            val e = Tensor::<i32, [3, 3]>::identity()
            return 0
        }
    "#;

    let ir = module_ir(source, OptimizationLevelSetting::O0);
    let body = function_body(&ir, "main");
    assert!(
        body.contains("tensor.square.holds = icmp eq") && body.contains("select i1"),
        "identity() selects one on the diagonal and zero elsewhere:\n{body}"
    );
}

/// `.clone()` duplicates the allocation rather than aliasing it, which is what makes
/// the copy independent and both buffer addresses stable.
#[test]
fn a_tensor_clone_duplicates_the_allocation() {
    let source = r#"
        func main() -> i32 {
            val a = Tensor::<f32, [4, 4]>::zeros()
            val b = a.clone()
            return 0
        }
    "#;

    let ir = module_ir(source, OptimizationLevelSetting::O0);
    let body = function_body(&ir, "main");
    // Outside Windows the clone has a device form too, whose handle is one more `malloc`
    // and whose elements the runtime copies on the GPU.
    let device_form = usize::from(!cfg!(target_os = "windows"));
    assert_eq!(
        body.matches("call ptr @__neuro_alloc(").count(),
        2 + device_form,
        "the clone allocates a buffer of its own:\n{body}"
    );
    assert_eq!(
        body.matches("call ptr @memcpy(").count(),
        1,
        "the clone copies the elements rather than aliasing them:\n{body}"
    );
    assert_eq!(
        body.matches("call ptr @__neuro_device_clone(").count(),
        device_form,
        "a device tensor is cloned on its GPU:\n{body}"
    );
}

/// A random fill is a counted loop that computes each element's Philox block inline from the
/// generator's state, with no module-wide generator and no call per element, then moves the
/// generator's position past the fill.
#[test]
fn a_random_fill_draws_inline_from_the_generator_it_is_handed() {
    let source = r#"
        struct Rng { key: u64, stream: u64, position: u64 }

        func main() -> i32 {
            mut rng = Rng { key: 7, stream: 0, position: 0 }
            val r = Tensor::<f32, [8, 4]>::random_uniform(&mut rng, 0.0f32, 1.0f32)
            return 0
        }
    "#;

    let ir = module_ir(source, OptimizationLevelSetting::O0);
    assert!(
        !ir.contains("__neuro_rng"),
        "no module-wide generator:\n{ir}"
    );
    let body = function_body(&ir, "main");
    assert!(
        body.contains("tensor.rand.head") && body.contains("philox.mul"),
        "the fill is a counted loop computing Philox inline:\n{body}"
    );
    assert!(
        body.contains("rng.position.next"),
        "the fill advances the generator:\n{body}"
    );
}

/// A tensor index reads one element or copies a slice out of its receiver, so a
/// receiver no binding owns is released once the read is done. Here one `make()` is
/// indexed and one reduced, and the reduction's result is read by `.item()`: three
/// buffers, three releases. Before the index released its receiver, two of them leaked.
#[test]
fn regression_a_tensor_index_releases_a_temporary_receiver() {
    let source = r#"
        func make() -> Tensor<i32, [4]> {
            [1, 2, 3, 4]
        }

        func main() -> i32 {
            return make()[1] + make().sum(0).item()
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    // The indexed `make()`, the reduced one once the fold has read it, and the reduction's
    // rank-0 result, read by `.item()`.
    let body = function_body(&ir, "main");
    assert_eq!(
        body.matches("call void %dlpack.deleter").count(),
        3,
        "every temporary tensor is released exactly once:\n{body}"
    );
}

/// A slice copies its receiver's elements into a buffer of its own, and a shape cast or
/// a detach hands on the buffer of a receiver it consumed, so none of the three results
/// has another owner. Indexing one that no binding holds released nothing, and each
/// evaluation leaked a buffer.
#[test]
fn regression_a_slice_or_shape_cast_temporary_is_released() {
    let source = r#"
        func make() -> Tensor<i32, [4]> {
            [1, 2, 3, 4]
        }

        func grid() -> Tensor<i32, [2, 2]> {
            [[1, 2], [3, 4]]
        }

        func main() -> i32 {
            return make()[0..2][1] + grid().t()[0, 1] + make().detach()[3]
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    let body = function_body(&ir, "main");
    // The slice's receiver and the slice; the transpose's source and its result; the
    // detached buffer.
    assert_eq!(
        body.matches("call void %dlpack.deleter").count(),
        5,
        "every temporary tensor is released exactly once:\n{body}"
    );
}

/// A tensor computed in statement position has no binding and no consumer, so the
/// statement releases it. Each evaluation leaked one before.
#[test]
fn regression_a_discarded_tensor_result_is_released() {
    let source = r#"
        func main() -> i32 {
            val a: Tensor<f32, [4]> = Tensor::ones()
            &a + &a
            return 0
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    let body = function_body(&ir, "main");
    // The sum, then `a` at its scope exit.
    assert_eq!(
        body.matches("call void %dlpack.deleter").count(),
        2,
        "{body}"
    );
}

/// The prelude enum `.to` takes. `module_ir` drives the pipeline without `neuroc`, which
/// is what prepends the real prelude.
const DEVICE_PRELUDE: &str = "
    enum Device {
        CPU,
        GPU(i32)
    }
";

/// `.to(device)` re-points the tensor's own handle at a buffer on the other side, through
/// the GPU runtime, which a program with a transfer links whether or not it has a `@gpu`
/// function. Windows has no GPU runtime yet, so there a transfer to a GPU is refused at
/// run time and nothing is linked.
#[test]
fn a_transfer_repoints_the_handle_through_the_gpu_runtime() {
    let source = format!(
        "{DEVICE_PRELUDE}
        func main() -> i32 {{
            val a = Tensor::<f32, [4]>::ones()
            val g = a.to(Device::GPU(0))
            val h = g.to(Device::CPU)
            return 0
        }}"
    );
    let ir = module_ir(&source, OptimizationLevelSetting::O0);
    let main = function_body(&ir, "main");
    if cfg!(target_os = "windows") {
        assert!(
            ir.contains("panic: a tensor transfer to a GPU is not supported on Windows yet at"),
            "a transfer to a GPU is refused with a located diagnostic:\n{ir}"
        );
        assert!(
            !ir.contains("@__neuro_device_upload("),
            "no GPU runtime is linked on Windows:\n{ir}"
        );
        return;
    }
    let upload = main
        .find("call ptr @__neuro_device_upload(")
        .unwrap_or_else(|| panic!("expected an upload:\n{main}"));
    let download = main
        .find("call void @__neuro_device_copy(")
        .unwrap_or_else(|| panic!("expected a download:\n{main}"));
    let uploaded = &main[upload..];
    assert!(
        uploaded.contains("store ptr @__neuro_dlpack_device_deleter"),
        "an uploaded tensor is released by the runtime:\n{uploaded}"
    );
    let downloaded = &main[download..];
    assert!(
        downloaded.contains("call void @__neuro_device_free(")
            && downloaded.contains("store ptr @__neuro_dlpack_deleter"),
        "a downloaded tensor frees its device buffer and goes back to the host deleter:\n{downloaded}"
    );
    assert!(
        ir.lines()
            .any(|line| line.starts_with("define internal ptr @__neuro_device_upload(")),
        "the runtime is linked in and internalized:\n{ir}"
    );
}

/// Host code reading a tensor checks where it lives first, so a device tensor aborts with
/// a diagnostic instead of handing the host an address it cannot dereference. A program
/// with no transfer carries the check but not the runtime.
#[test]
fn a_host_read_checks_the_tensor_is_on_the_host() {
    let source = r#"
        func main() -> i32 {
            val a = Tensor::<f32, [4]>::ones()
            val s = a.sum(0)
            return 0
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    let main = function_body(&ir, "main");
    assert!(
        main.contains("%dlpack.on_host = icmp eq i32 %dlpack.device.type, 1"),
        "expected the device check before the read:\n{main}"
    );
    assert!(ir.contains("this tensor lives on a GPU"), "{ir}");
    assert!(!ir.contains("__neuro_device_"), "{ir}");
}
