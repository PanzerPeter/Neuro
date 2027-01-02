// `pool` blocks: the arena mark, what allocates on the arena and what bypasses it.

use super::{function_body, module_ir};
use crate::OptimizationLevelSetting;

/// The prelude declarations the `PoolAware` tests need. `module_ir` drives the
/// pipeline without `neuroc`, which is what prepends the real prelude.
const POOL_AWARE_PRELUDE: &str = "
    struct PoolHandle { id: u64 }
    trait PoolAware {
        func register_with_pool(&self, arena: &PoolHandle)
        func bulk_release(&mut self)
    }
    struct Handle { id: i32 }
    impl PoolAware for Handle {
        func register_with_pool(&self, arena: &PoolHandle) { }
        func bulk_release(&mut self) { }
    }
";

/// The release order, read off the IR: every `PoolAware` value the block
/// owns is registered where it is built, and the sweep that releases them runs
/// before the mark restore that reclaims the memory they live in.
#[test]
fn a_pool_sweeps_its_registrations_before_reclaiming_the_arena() {
    let source = format!(
        "{POOL_AWARE_PRELUDE}
        func main() -> i32 {{
            pool scratch {{
                val first = Handle {{ id: 1 }}
                val second = Handle {{ id: 2 }}
            }}
            return 0
        }}"
    );
    let ir = module_ir(&source, OptimizationLevelSetting::O0);
    let body = function_body(&ir, "main");

    let registrations = body.matches("@__neuro_pool_register(").count();
    assert_eq!(
        registrations, 2,
        "one registration per owned value:\n{body}"
    );
    assert_eq!(
        body.matches("call void @neuro.fn.Handle__register_with_pool")
            .count(),
        2,
        "the type's own hook runs at each construction:\n{body}"
    );

    let sweep = body
        .find("call void @__neuro_pool_sweep")
        .expect("no sweep emitted");
    let reclaim = body
        .find("call void @__neuro_arena_release")
        .expect("no mark restore emitted");
    assert!(sweep < reclaim, "sweep must precede the restore:\n{body}");
}

/// A pool whose values are plain data owes the arena nothing per object, so none of
/// the registry is emitted and its exit stays the single store it was.
#[test]
fn a_pool_without_pool_aware_values_emits_no_registry() {
    let source = r#"
        struct Point { x: i32 }
        func main() -> i32 {
            pool scratch {
                val p = Point { x: 1 }
            }
            return 0
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    assert!(!ir.contains("__neuro_pool_register"), "{ir}");
    assert!(!ir.contains("__neuro_pool_sweep"), "{ir}");
}

/// A tensor operation in a `pool` body allocates its result from the arena, as a tensor
/// built there does: the call computing it is expanded in place, so the allocation is the
/// body's own rather than a callee's.
#[test]
fn a_pool_body_computes_tensor_operations_in_its_arena() {
    let source = r#"
        func main() -> i32 {
            val a: Tensor<f32, [4]> = [1.0, 2.0, 3.0, 4.0]
            mut total = 0.0f32
            pool {
                val doubled = &a * 2.0f32
                total = doubled[3]
            }
            return total as i32
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    let body = function_body(&ir, "main");
    let mark = body
        .find("call i64 @__neuro_arena_mark()")
        .expect("entering a pool reads the arena mark");
    let alloc = body[mark..]
        .find("@__neuro_arena_aligned_alloc(")
        .map(|at| at + mark)
        .expect("the product's buffer comes from the arena");
    let compute = body
        .find("call void @__neuro_mlir___tensor_op_0(")
        .expect("the product is computed in place");
    assert!(alloc < compute, "{body}");
}

/// The arena's shape, read off the IR: a pool block is a mark and a restore, and
/// the allocations between them take the bump path instead of libc.
#[test]
fn a_pool_block_marks_and_restores_the_arena() {
    let source = r#"
        func main() -> i32 {
            pool {
                val joined = "a" + "b"
                println(joined)
            }
            return 0
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    let body = function_body(&ir, "main");

    let mark = body
        .find("call i64 @__neuro_arena_mark()")
        .expect("entering a pool reads the arena mark");
    let alloc = body
        .find("call ptr @__neuro_arena_alloc(")
        .expect("an allocation written inside the block comes from the arena");
    let release = body
        .find("call void @__neuro_arena_release(")
        .expect("leaving a pool restores the mark");
    assert!(mark < alloc && alloc < release);
}

/// A format helper is shared by the whole program, so being built in the middle of a
/// `pool` body must not bake the arena into it: its allocations are a callee's.
#[test]
fn a_helper_first_reached_inside_a_pool_stays_on_the_heap() {
    let source = r#"
        func main() -> i32 {
            val v = 3.25
            pool {
                println("{v:.2}")
            }
            return 0
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    let helper = function_body(&ir, "__neuro_fmt_flt");
    assert!(!helper.contains("@__neuro_arena_alloc("), "{helper}");
    assert!(helper.contains("@__neuro_alloc("), "{helper}");
    let body = function_body(&ir, "main");
    assert!(body.contains("@__neuro_arena_alloc("), "{body}");
}

/// The bump path takes a request only strictly below the chunk's capacity, so no pointer
/// it returns is the chunk's limit, and only when `used + size` did not wrap. A request
/// the chunk cannot hold moves on to the next, reserving one twice the size when the chain
/// ends, and a size so large that `size + align` wraps goes to the heap at once.
#[test]
fn the_bump_path_refuses_the_limit_and_a_wrapped_size() {
    let source = r#"
        func main() -> i32 {
            pool {
                val label = "batch " + "one"
            }
            return 0
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    let body = function_body(&ir, "__neuro_arena_alloc");
    assert!(
        body.contains("icmp ult i64 %arena.end, %chunk.size"),
        "{body}"
    );
    assert!(
        body.contains("icmp uge i64 %arena.end, %arena.used"),
        "{body}"
    );
    assert!(body.contains("icmp ult i64 %arena.need, "), "{body}");
    assert!(body.contains("add i64 %chunk.size, %chunk.size"), "{body}");
    assert!(
        body.contains("call ptr @malloc(i64 %chunk.size.new)"),
        "{body}"
    );
}

/// A collection a `pool` body owns grows on the arena; one declared before the block grows
/// on the heap however deep inside it the push is written.
#[test]
fn only_a_collection_the_block_owns_grows_on_the_arena() {
    let source = r#"
        func main() -> i32 {
            mut outer: Vec<i32> = Vec::new()
            pool {
                mut own: Vec<i32> = Vec::new()
                own.push(1)
                outer.push(2)
            }
            return 0
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    let body = function_body(&ir, "main");
    assert!(
        body.contains("@__neuro_vec_reserve.arena(ptr %own"),
        "{body}"
    );
    assert!(body.contains("@__neuro_vec_reserve(ptr %outer"), "{body}");
    let arena = function_body(&ir, "__neuro_arena_realloc");
    assert!(arena.contains("@__neuro_arena_alloc("), "{arena}");
    assert!(arena.contains("@realloc("), "{arena}");
}

/// The same allocation outside a pool stays on libc: the bump path is entered by
/// where the code is written, never by what it allocates.
#[test]
fn an_allocation_outside_a_pool_stays_on_the_heap() {
    let source = r#"
        func main() -> i32 {
            val joined = "a" + "b"
            println(joined)
            return 0
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    let body = function_body(&ir, "main");
    assert!(body.contains("call ptr @__neuro_alloc("));
    assert!(!body.contains("__neuro_arena"));
}

/// The routing rule, read off the IR: a store whose place outlives the block
/// bypasses the arena, because the mark restore would leave that buffer dangling.
/// Both statements are written inside the same block, so nothing but the target
/// separates them.
#[test]
fn a_store_that_outlives_the_pool_bypasses_the_arena() {
    let source = r#"
        func main() -> i32 {
            mut outer: string = "x"
            pool {
                mut inner: string = "y"
                inner = "a" + "b"
                outer = "c" + "d"
                println(inner)
                println(outer)
            }
            return 0
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    let body = function_body(&ir, "main");

    let arena = body
        .find("call ptr @__neuro_arena_alloc(")
        .expect("the block's own binding keeps the bump path");
    let heap = body[arena..]
        .find("call ptr @__neuro_alloc(")
        .expect("the binding that outlives the block is routed to libc");
    assert!(
        heap > 0,
        "the routed store must follow the pooled one, in:\n{body}"
    );
}

/// The routing reaches a place the store is only rooted in: `outer.text` is a field
/// of a binding declared before the block, so the buffer written into it outlives
/// the arena exactly as the whole binding would.
#[test]
fn a_store_into_a_field_of_an_outliving_binding_is_routed_too() {
    let source = r#"
        struct Row {
            text: string
        }

        func main() -> i32 {
            mut outer = Row { text: "x" }
            pool {
                outer.text = "c" + "d"
            }
            println(outer.text)
            return 0
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    let body = function_body(&ir, "main");
    assert!(
        body.contains("call ptr @__neuro_alloc("),
        "a field of an outliving binding is not the arena's, in:\n{body}"
    );
}

/// Nested pools share one arena: the inner block restores to its own mark, which
/// is why nesting needs no second chunk and no second offset.
#[test]
fn nested_pools_take_nested_marks() {
    let source = r#"
        func main() -> i32 {
            pool outer {
                val a = "a" + "b"
                pool inner {
                    val b = "c" + "d"
                    println(b)
                }
                println(a)
            }
            return 0
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    let body = function_body(&ir, "main");
    assert_eq!(body.matches("call i64 @__neuro_arena_mark()").count(), 2);
    assert_eq!(body.matches("call void @__neuro_arena_release(").count(), 2);
}

/// LIM-071: a `?` leaving a pool restores the mark on its way out when what it returns
/// holds no address: `None`, or an `Err` over a number. Each exit kept the mark, so every
/// failure leaked the rest of the block's arena space for the run.
#[test]
fn a_question_mark_leaving_a_pool_restores_the_mark() {
    let source = r#"
        enum Option<T> { Some(T), None }
        enum Result<T, E> { Ok(T), Err(E) }

        func pick(v: Option<string>) -> Option<i32> {
            pool {
                val joined = "a" + "b"
                val s = v?
                println(joined)
            }
            Option::Some(1)
        }

        func parse(r: Result<string, i32>) -> Result<i32, i32> {
            pool {
                val joined = "a" + "b"
                val s = r?
                println(joined)
            }
            Result::Ok(1)
        }

        func main() -> i32 {
            return 0
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    for name in ["neuro.fn.pick", "neuro.fn.parse"] {
        let body = function_body(&ir, name);
        assert_eq!(
            body.matches("call void @__neuro_arena_release(").count(),
            2,
            "the closing brace and the `?` exit both restore the mark, in:\n{body}"
        );
    }
}
