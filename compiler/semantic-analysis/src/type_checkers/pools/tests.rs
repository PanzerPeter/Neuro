use crate::type_check;
use syntax_parsing::parse;

/// The driver prepends the prelude; `type_check` does not, so these declare the two
/// prelude items the rule reads exactly as `prelude.nr` spells them.
const POOL_AWARE_DECL: &str = "\
struct PoolHandle { id: u64 }
trait PoolAware {
    func register_with_pool(&self, arena: &PoolHandle)
    func bulk_release(&mut self)
}
";

fn errors(source: &str) -> Vec<String> {
    let ast = parse(&format!("{POOL_AWARE_DECL}{source}")).expect("source should parse");
    match type_check(&ast) {
        Ok(_) => Vec::new(),
        Err(errs) => errs.iter().map(|e| e.to_string()).collect(),
    }
}

const DROP_ONLY: &str = "\
struct Handle { id: i32 }
impl Drop for Handle {
    func drop(&mut self) { }
}
";

#[test]
fn a_drop_only_literal_in_a_pool_is_rejected() {
    let errs = errors(&format!(
        "{DROP_ONLY}
func main() -> i32 {{
    pool scratch {{
        val h = Handle {{ id: 1 }}
    }}
    return 0
}}"
    ));
    assert!(
        errs.iter()
            .any(|e| e.contains("'Handle' implements 'Drop'") && e.contains("'scratch'")),
        "expected a Drop-only rejection naming the pool, got {errs:?}"
    );
}

#[test]
fn the_diagnostic_names_the_constructing_function() {
    let errs = errors(&format!(
        "{DROP_ONLY}
func open(id: i32) -> Handle {{ Handle {{ id: id }} }}
func main() -> i32 {{
    pool {{
        val h = open(3)
    }}
    return 0
}}"
    ));
    assert!(
        errs.iter().any(|e| e.contains("returned by 'open'")),
        "expected the callee named, got {errs:?}"
    );
}

#[test]
fn a_pool_aware_type_is_accepted_in_a_pool() {
    let errs = errors(&format!(
        "{DROP_ONLY}
impl PoolAware for Handle {{
    func register_with_pool(&self, arena: &PoolHandle) {{ }}
    func bulk_release(&mut self) {{ }}
}}
func main() -> i32 {{
    pool {{
        val h = Handle {{ id: 1 }}
    }}
    return 0
}}"
    ));
    assert!(errs.is_empty(), "expected no errors, got {errs:?}");
}

/// The rejection reads through an aggregate: a value returned as a struct field, a
/// tuple element or an array element costs the arena the same per-object destructor
/// as a bare one.
#[test]
fn a_drop_only_value_inside_an_aggregate_is_rejected() {
    let errs = errors(&format!(
        "{DROP_ONLY}
struct Wrapper {{ inner: Handle }}
enum Slot {{ Full(Handle), Empty }}
func make_wrapper() -> Wrapper {{ Wrapper {{ inner: Handle {{ id: 1 }} }} }}
func make_pair() -> (Handle, i32) {{ (Handle {{ id: 2 }}, 7) }}
func make_arr() -> [Handle; 2] {{ [Handle {{ id: 3 }}, Handle {{ id: 4 }}] }}
func make_slot() -> Slot {{ Slot::Full(Handle {{ id: 5 }}) }}
func main() -> i32 {{
    pool scratch {{
        val w = make_wrapper()
        val p = make_pair()
        val a = make_arr()
        val s = make_slot()
    }}
    return 0
}}"
    ));
    assert_eq!(
        errs.iter()
            .filter(|e| e.contains("'Handle' implements 'Drop'"))
            .count(),
        4,
        "expected every aggregate to be rejected, got {errs:?}"
    );
}

/// An aggregate of types that own nothing keeps crossing the boundary.
#[test]
fn an_aggregate_without_a_drop_type_is_untouched() {
    let errs = errors(&format!(
        "{DROP_ONLY}
struct Plain {{ n: i32 }}
func make_plain() -> Plain {{ Plain {{ n: 1 }} }}
func make_pair() -> (i32, i32) {{ (1, 2) }}
func main() -> i32 {{
    pool {{
        val p = make_plain()
        val q = make_pair()
    }}
    return 0
}}"
    ));
    assert!(errs.is_empty(), "expected no errors, got {errs:?}");
}

/// The rule is about what the block OWNS. A value built before the block keeps its
/// ordinary destructor and never enters the arena, so reading it inside is fine.
#[test]
fn a_drop_only_value_built_outside_the_pool_is_untouched() {
    let errs = errors(&format!(
        "{DROP_ONLY}
func main() -> i32 {{
    val outer = Handle {{ id: 1 }}
    pool {{
        val n = outer.id
    }}
    return 0
}}"
    ));
    assert!(errs.is_empty(), "expected no errors, got {errs:?}");
}

/// Judging by the place's type alone would refuse a value the block never allocated,
/// along with one it did. A call to a declared function is emitted as its own body
/// outside every arena, which the source proves.
#[test]
fn a_value_a_declared_function_built_may_cross_the_boundary() {
    let errs = errors(
        "func label(n: i32) -> string { \"row {n}\" }
func main() -> i32 {
    mut out: string = \"\"
    pool {
        out = label(1)
    }
    return 0
}",
    );
    assert!(errs.is_empty(), "expected no errors, got {errs:?}");
}

/// The same call with an operand the block already took from the arena: the callee
/// can hand that very pointer back, and routing the call site cannot move a buffer
/// that was allocated before it.
#[test]
fn a_call_taking_an_arena_operand_is_still_rejected() {
    let errs = errors(
        "func echo(s: string) -> string { s }
func main() -> i32 {
    mut out: string = \"\"
    pool scratch {
        val local = \"a\" + \"b\"
        out = echo(local)
    }
    return 0
}",
    );
    assert!(
        errs.iter().any(|e| e.contains("outlives")),
        "expected an escape rejection, got {errs:?}"
    );
}

/// An operand built at the routed call site is not that case: the arena is switched
/// off across the whole store, so the concatenation below is libc's and the callee
/// can only hand back heap memory.
#[test]
fn a_call_taking_an_operand_built_at_the_call_site_is_allowed() {
    let errs = errors(
        "func echo(s: string) -> string { s }
func main() -> i32 {
    mut out: string = \"\"
    pool scratch {
        out = echo(\"a\" + \"b\")
    }
    return 0
}",
    );
    assert!(errs.is_empty(), "expected no errors, got {errs:?}");
}

/// The language rule's own example of an unprovable owner: behind a trait object the
/// callee is not known until runtime, so neither is what it allocates.
#[test]
fn a_value_from_a_dyn_call_may_not_cross_the_boundary() {
    let errs = errors(
        "trait Namer { func name(&self) -> string }
struct Plain { tag: i32 }
impl Namer for Plain {
    func name(&self) -> string { \"plain\" }
}
func main() -> i32 {
    val p = Plain { tag: 1 }
    val d: &dyn Namer = &p
    mut out: string = \"\"
    pool scratch {
        out = d.name()
    }
    return 0
}",
    );
    assert!(
        errs.iter().any(|e| e.contains("outlives")),
        "expected the dyn call to be refused, got {errs:?}"
    );
}

/// The same method reached on the concrete type is provable, which is what makes the
/// test above a statement about dispatch rather than about the method.
#[test]
fn the_same_method_on_a_concrete_receiver_is_accepted() {
    let errs = errors(
        "trait Namer { func name(&self) -> string }
struct Plain { tag: i32 }
impl Namer for Plain {
    func name(&self) -> string { \"plain\" }
}
func main() -> i32 {
    val p = Plain { tag: 1 }
    mut out: string = \"\"
    pool scratch {
        out = p.name()
    }
    return 0
}",
    );
    assert!(errs.is_empty(), "expected no errors, got {errs:?}");
}

/// A receiver the block itself declared may hold arena memory, so a method on it
/// proves nothing about its result even though the method is declared code.
#[test]
fn a_method_on_a_receiver_the_block_built_is_rejected() {
    let errs = errors(
        "struct Wrap { tag: i32 }
impl Wrap {
    func name(&self) -> string { \"wrapped\" }
}
func main() -> i32 {
    mut out: string = \"\"
    pool scratch {
        val w = Wrap { tag: 1 }
        out = w.name()
    }
    return 0
}",
    );
    assert!(
        errs.iter().any(|e| e.contains("outlives")),
        "expected an escape rejection, got {errs:?}"
    );
}

/// A scalar operand carries no pointer at all, so a call taking one proves as much
/// as a call taking none. Without this the rule would refuse every summary line a
/// loop counter feeds, which is the shape it exists to permit.
#[test]
fn a_scalar_the_block_declared_is_a_safe_operand() {
    let errs = errors(
        "func label(n: i32) -> string { \"row {n}\" }
func main() -> i32 {
    mut out: string = \"\"
    pool {
        val step = 3
        out = label(step)
    }
    return 0
}",
    );
    assert!(errs.is_empty(), "expected no errors, got {errs:?}");
}

/// A `&mut self` method can stash its argument in a receiver that outlives the
/// block, which no rule watching the block's own stores can see. This is the shape
/// the retention rule exists for.
const STASH: &str = "\
struct Box { s: string }
impl Box {
    func stash(&mut self, v: string) { self.s = v }
    func peek(&self, v: string) -> i32 { 1 }
}
";

#[test]
fn a_callee_storing_an_arena_argument_is_rejected() {
    let errs = errors(&format!(
        "{STASH}
func main() -> i32 {{
    mut b = Box {{ s: \"\" }}
    pool scratch {{
        b.stash(\"a\" + \"b\")
    }}
    return 0
}}"
    ));
    assert!(
        errs.iter()
            .any(|e| e.contains("'stash'") && e.contains("'b'") && e.contains("'scratch'")),
        "expected the callee, the place and the pool named, got {errs:?}"
    );
}

/// The rule turns on the argument's provenance, not on the method: a value the
/// block never allocated may be stashed anywhere.
#[test]
fn a_callee_storing_an_off_arena_argument_is_accepted() {
    let errs = errors(&format!(
        "{STASH}
func label() -> string {{ \"fixed\" }}
func main() -> i32 {{
    mut b = Box {{ s: \"\" }}
    pool {{
        b.stash(\"literal\")
        b.stash(label())
    }}
    return 0
}}"
    ));
    assert!(errs.is_empty(), "expected no errors, got {errs:?}");
}

/// A `&self` method has no channel to write back through, so it keeps taking
/// arena arguments. Without this the rule would refuse every read of a temporary.
#[test]
fn a_read_only_method_on_an_outer_receiver_is_accepted() {
    let errs = errors(&format!(
        "{STASH}
func main() -> i32 {{
    val b = Box {{ s: \"\" }}
    pool {{
        val n = b.peek(\"a\" + \"b\")
    }}
    return 0
}}"
    ));
    assert!(errs.is_empty(), "expected no errors, got {errs:?}");
}

/// A receiver the block itself declared dies with the arena, so a store into it is
/// exactly as safe as the value being stored.
#[test]
fn a_callee_storing_into_a_receiver_the_block_built_is_accepted() {
    let errs = errors(&format!(
        "{STASH}
func main() -> i32 {{
    pool {{
        mut b = Box {{ s: \"\" }}
        b.stash(\"a\" + \"b\")
    }}
    return 0
}}"
    ));
    assert!(errs.is_empty(), "expected no errors, got {errs:?}");
}

/// Place expressions made a plain `&mut` parameter assignable, so `&mut self` on a
/// method stopped being the only spelling that reaches the caller's memory.
#[test]
fn a_mut_reference_parameter_is_the_same_channel() {
    let errs = errors(&format!(
        "{STASH}
func stash_into(target: &mut Box, v: string) {{ target.s = v }}
func main() -> i32 {{
    mut b = Box {{ s: \"\" }}
    pool scratch {{
        stash_into(&mut b, \"a\" + \"b\")
    }}
    return 0
}}"
    ));
    assert!(
        errs.iter()
            .any(|e| e.contains("'stash_into'") && e.contains("'b'")),
        "expected a plain &mut parameter to be caught, got {errs:?}"
    );
}

/// A shared reference parameter is not a channel back, so it stays open.
#[test]
fn a_shared_reference_parameter_is_not_a_channel() {
    let errs = errors(
        "struct Box { s: string }
func read_from(target: &Box, v: string) -> i32 { 1 }
func main() -> i32 {
    val b = Box { s: \"\" }
    pool {
        val n = read_from(&b, \"a\" + \"b\")
    }
    return 0
}",
    );
    assert!(errs.is_empty(), "expected no errors, got {errs:?}");
}

/// A struct with no destructor is plain data: the bulk arena free reclaims it and
/// nothing else is owed, which is the row the rule must not widen onto.
#[test]
fn a_plain_struct_in_a_pool_is_untouched() {
    let errs = errors(
        "struct Point { x: i32 }
func main() -> i32 {
    pool {
        val p = Point { x: 1 }
    }
    return 0
}",
    );
    assert!(errs.is_empty(), "expected no errors, got {errs:?}");
}
