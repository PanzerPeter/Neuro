use crate::type_check;
use syntax_parsing::parse;

/// The prelude is prepended by the driver, not by `type_check`, so slice-level
/// tests declare the `Option` the fallible readers return.
const OPTION_DECL: &str = "enum Option<T> { Some(T), None }\n";

fn errors(source: &str) -> Vec<String> {
    let ast = parse(&format!("{}{}", OPTION_DECL, source)).expect("source should parse");
    match type_check(&ast) {
        Ok(_) => Vec::new(),
        Err(errs) => errs.iter().map(|e| e.to_string()).collect(),
    }
}

#[test]
fn vec_push_and_len_check() {
    let errs = errors(
        r#"
            func main() -> i32 {
                mut v: Vec<i32> = Vec::new()
                v.push(7)
                val n: u64 = v.len()
                return 0
            }
            "#,
    );
    assert!(errs.is_empty(), "expected no errors, got {errs:?}");
}

#[test]
fn vec_new_without_annotation_is_rejected() {
    let errs = errors(
        r#"
            func main() -> i32 {
                mut v = Vec::new()
                return 0
            }
            "#,
    );
    assert!(
        errs.iter()
            .any(|e| e.contains("cannot infer the element type")),
        "expected an inference diagnostic, got {errs:?}"
    );
}

#[test]
fn regression_bug_102_rejected_annotation_does_not_ask_for_an_annotation() {
    let errs = errors(
        r#"
            func main() -> i32 {
                mut v: Vec<void> = Vec::new()
                return 0
            }
            "#,
    );
    assert_eq!(
        errs.len(),
        1,
        "expected only the element error, got {errs:?}"
    );
    assert!(errs[0].contains("cannot be stored"), "got {errs:?}");
}

#[test]
fn push_on_immutable_vec_is_rejected() {
    let errs = errors(
        r#"
            func main() -> i32 {
                val v: Vec<i32> = Vec::new()
                v.push(1)
                return 0
            }
            "#,
    );
    assert!(
        errs.iter().any(|e| e.contains("mutably")),
        "expected a mutability diagnostic, got {errs:?}"
    );
}

#[test]
fn float_map_key_is_rejected_with_wrapper_hint() {
    let errs = errors(
        r#"
            func main() -> i32 {
                mut m: BTreeMap<f64, i32> = BTreeMap::new()
                return 0
            }
            "#,
    );
    assert!(
        errs.iter().any(|e| e.contains("OrderedF64")),
        "expected the wrapper hint, got {errs:?}"
    );
}

#[test]
fn struct_key_without_trait_impls_is_rejected() {
    let errs = errors(
        r#"
            @derive(Copy, Clone)
            struct Id { n: i32 }
            func main() -> i32 {
                mut m: HashMap<Id, i32> = HashMap::new()
                return 0
            }
            "#,
    );
    assert!(
        errs.iter().any(|e| e.contains("require `PartialEq` on Id")),
        "expected a missing-impl diagnostic, got {errs:?}"
    );
}

#[test]
fn collection_is_moved_on_assignment() {
    let errs = errors(
        r#"
            func main() -> i32 {
                mut a: Vec<i32> = Vec::new()
                val b: Vec<i32> = a
                val n: u64 = a.len()
                return 0
            }
            "#,
    );
    assert!(
        errs.iter().any(|e| e.contains("use of moved value 'a'")),
        "expected a move diagnostic, got {errs:?}"
    );
}

#[test]
fn map_get_yields_option_of_the_value_type() {
    let errs = errors(
        r#"
            func main() -> i32 {
                mut m: HashMap<string, i32> = HashMap::new()
                m.insert("a", 1)
                val hit: Option<&i32> = m.get("a")
                return 0
            }
            "#,
    );
    assert!(errs.is_empty(), "expected no errors, got {errs:?}");
}

#[test]
fn lookup_key_is_not_moved() {
    let errs = errors(
        r#"
            func main() -> i32 {
                mut m: HashMap<string, i32> = HashMap::new()
                val k: string = "key"
                val hit: bool = m.contains_key(k)
                val n: u64 = k.len()
                return 0
            }
            "#,
    );
    assert!(errs.is_empty(), "expected no errors, got {errs:?}");
}

#[test]
fn string_builder_needs_no_annotation() {
    let errs = errors(
        r#"
            func main() -> i32 {
                mut b = StringBuilder::new()
                b.push_str("hi")
                val n: u64 = b.len()
                return 0
            }
            "#,
    );
    assert!(errs.is_empty(), "expected no errors, got {errs:?}");
}

#[test]
fn push_str_accepts_a_borrow_and_leaves_it_usable() {
    let errs = errors(
        r#"
            func main() -> i32 {
                mut b: StringBuilder = StringBuilder::new()
                val piece: string = "text"
                b.push_str(&piece)
                b.push_str(piece)
                val n: u64 = piece.len()
                return 0
            }
            "#,
    );
    assert!(errs.is_empty(), "expected no errors, got {errs:?}");
}

#[test]
fn to_string_yields_an_owned_string() {
    let errs = errors(
        r#"
            func main() -> i32 {
                mut b = StringBuilder::new()
                b.push_str("a")
                val out: string = b.to_string() + "!"
                return 0
            }
            "#,
    );
    assert!(errs.is_empty(), "expected no errors, got {errs:?}");
}

#[test]
fn string_builder_takes_no_type_arguments() {
    let errs = errors(
        r#"
            func main() -> i32 {
                mut b: StringBuilder<i32> = StringBuilder::new()
                return 0
            }
            "#,
    );
    assert!(
        errs.iter().any(|e| e.contains("expects 0 type argument")),
        "expected an arity diagnostic, got {errs:?}"
    );
}

#[test]
fn push_str_on_immutable_builder_is_rejected() {
    let errs = errors(
        r#"
            func main() -> i32 {
                val b = StringBuilder::new()
                b.push_str("x")
                return 0
            }
            "#,
    );
    assert!(
        errs.iter().any(|e| e.contains("mutably")),
        "expected a mutability diagnostic, got {errs:?}"
    );
}

#[test]
fn a_declared_string_builder_type_shadows_the_builder() {
    let errs = errors(
        r#"
            @derive(Copy, Clone)
            struct StringBuilder { n: i32 }
            func main() -> i32 {
                val s: StringBuilder = StringBuilder { n: 1 }
                return s.n
            }
            "#,
    );
    assert!(errs.is_empty(), "expected no errors, got {errs:?}");
}

#[test]
fn the_retired_builder_name_is_not_a_type() {
    let errs = errors(
        r#"
            func fill(b: &mut String) {}
            func main() -> i32 {
                mut b = String::new()
                return 0
            }
            "#,
    );
    assert!(
        errs.iter()
            .any(|e| e.contains("unknown type name 'String'"))
            && errs.iter().any(|e| e.contains("unknown type 'String'")),
        "expected the annotation and the constructor both rejected, got {errs:?}"
    );
}

#[test]
fn any_sized_value_is_a_collection_element() {
    let errs = errors(
        r#"
            struct P { name: string }
            func main() -> i32 {
                mut people: Vec<P> = Vec::new()
                mut builders: Vec<StringBuilder> = Vec::new()
                mut grid: Vec<Vec<i32>> = Vec::new()
                mut index: HashMap<string, Vec<string>> = HashMap::new()
                return 0
            }
            "#,
    );
    assert!(errs.is_empty(), "expected no errors, got {errs:?}");
}

/// A reference and a function value are sized values, so a collection holds them
/// (LIM-241), and the collection's binding holds what each inserted value borrows.
#[test]
fn regression_a_reference_or_function_element_is_held() {
    let errs = errors(
        r#"
            func main() -> i32 {
                val s = "abc"
                val k = 2
                mut v: Vec<&string> = Vec::new()
                mut m: HashMap<i32, &string> = HashMap::new()
                mut f: Vec<(i32) -> i32> = Vec::new()
                v.push(&s)
                m.insert(1, &s)
                f.push(|x: i32| x + k)
                return v[0].len() as i32 + f[0](1)
            }
            "#,
    );
    assert!(errs.is_empty(), "expected no errors, got {errs:?}");
    for (held, frees) in [
        ("v.push(&s)", "val t = s"),
        ("m.insert(1, &s)", "val t = s"),
        ("v[0] = &s", "val t = s"),
        ("f.push(|x: i32| x + s.len() as i32)", "val t = s"),
    ] {
        let errs = errors(&format!(
            r#"
            func main() -> i32 {{
                val keep = "keep".clone()
                val s = "abc".clone()
                mut v: Vec<&string> = Vec::new()
                v.push(&keep)
                mut m: HashMap<i32, &string> = HashMap::new()
                mut f: Vec<(i32) -> i32> = Vec::new()
                {held}
                {frees}
                return v.len() as i32 + m.len() as i32 + f.len() as i32
            }}
            "#
        ));
        assert!(
            errs.iter().any(|e| e.contains("cannot move out of 's'")),
            "{held}: {errs:?}"
        );
    }
    // A collection outliving the borrowee cannot take it.
    let errs = errors(
        r#"
            func main() -> i32 {
                mut v: Vec<&string> = Vec::new()
                {
                    val inner = "inner".clone()
                    v.push(&inner)
                }
                return v.len() as i32
            }
            "#,
    );
    assert!(
        errs.iter().any(|e| e.contains("does not live long enough")),
        "{errs:?}"
    );
    // Nor may one reached through a parameter take a local.
    let errs = errors(
        r#"
            func fill(v: &mut Vec<&string>) {
                val local = "local".clone()
                v.push(&local)
            }
            func main() -> i32 { 0 }
            "#,
    );
    assert!(
        errs.iter()
            .any(|e| e.contains("cannot store a borrow of 'local'")),
        "{errs:?}"
    );
}

#[test]
fn insertion_moves_the_value_and_the_key() {
    let errs = errors(
        r#"
            struct P { name: string }
            func main() -> i32 {
                mut v: Vec<P> = Vec::new()
                val p = P { name: "a" }
                v.push(p)
                val n = p.name.len()
                mut m: HashMap<string, i32> = HashMap::new()
                val k: string = "key"
                m.insert(k, 1)
                val l = k.len()
                return 0
            }
            "#,
    );
    assert!(
        errs.iter().any(|e| e.contains("use of moved value 'p'"))
            && errs.iter().any(|e| e.contains("use of moved value 'k'")),
        "expected both moves reported, got {errs:?}"
    );
}

#[test]
fn a_non_copy_element_by_value_names_the_ways_out() {
    let errs = errors(
        r#"
            struct P { name: string }
            func keep(p: P) -> i32 { 0 }
            func main() -> i32 {
                mut v: Vec<P> = Vec::new()
                v.push(P { name: "a" })
                val p = v[0]
                keep(v[0])
                val s = v[0].name
                return 0
            }
            "#,
    );
    let slot_errors: Vec<&String> = errs
        .iter()
        .filter(|e| e.contains("out of a `Vec` slot"))
        .collect();
    assert_eq!(slot_errors.len(), 3, "got {errs:?}");
    assert!(
        slot_errors[0].contains("&v[i]")
            && slot_errors[0].contains("v[i].clone()")
            && slot_errors[0].contains("v.remove(i)"),
        "got {errs:?}"
    );
}

#[test]
fn a_slot_is_a_place_for_writes_borrows_and_receivers() {
    let errs = errors(
        r#"
            struct P { name: string, n: i32 }
            impl P {
                func bump(&mut self) { self.n += 1 }
            }
            func main() -> i32 {
                mut v: Vec<P> = Vec::new()
                v.push(P { name: "a", n: 1 })
                v[0] = P { name: "b", n: 2 }
                v[0].n = 3
                v[0].bump()
                val n: u64 = v[0].name.len()
                val r: &P = &v[0]
                return r.n
            }
            "#,
    );
    assert!(errs.is_empty(), "expected no errors, got {errs:?}");
}

#[test]
fn readers_lend_and_takers_hand_over() {
    let errs = errors(
        r#"
            func main() -> i32 {
                mut v: Vec<string> = Vec::new()
                v.push("a")
                {
                    val lent: Option<&string> = v.get(0)
                }
                val taken: string = v.remove(0)
                mut m: HashMap<string, i32> = HashMap::new()
                val displaced: Option<i32> = m.insert("a", 1)
                {
                    val shared: Option<&i32> = m.get("a")
                }
                val gone: Option<i32> = m.remove("a")
                return 0
            }
            "#,
    );
    assert!(errs.is_empty(), "expected no errors, got {errs:?}");
}

#[test]
fn get_mut_holds_the_map_exclusively() {
    let errs = errors(
        r#"
            func main() -> i32 {
                mut m: HashMap<string, i32> = HashMap::new()
                val r: Option<&mut i32> = m.get_mut("a")
                val n = m.len()
                return 0
            }
            "#,
    );
    assert!(
        errs.iter()
            .any(|e| e.contains("while it is mutably borrowed")),
        "expected the exclusive borrow to freeze the map, got {errs:?}"
    );
}

#[test]
fn a_borrowed_head_lends_its_elements() {
    let errs = errors(
        r#"
            struct P { name: string }
            func keep(p: P) -> i32 { 0 }
            func main() -> i32 {
                mut v: Vec<P> = Vec::new()
                for p in &v {
                    keep(*p)
                }
                return 0
            }
            "#,
    );
    assert!(
        errs.iter().any(|e| e.contains("cannot move out of 'p'")),
        "got {errs:?}"
    );
}

#[test]
fn a_by_value_head_over_non_copy_elements_consumes_the_vec() {
    let errs = errors(
        r#"
            func main() -> i32 {
                mut v: Vec<string> = Vec::new()
                for s in v {
                    val n = s.len()
                }
                val after = v.len()
                return 0
            }
            "#,
    );
    assert!(
        errs.iter().any(|e| e.contains("use of moved value 'v'")),
        "got {errs:?}"
    );
}

#[test]
fn coalescing_a_borrowed_copy_payload_reads_through() {
    let errs = errors(
        r#"
            func main() -> i32 {
                mut m: HashMap<string, i32> = HashMap::new()
                val n: i32 = m.get("a") ?? 0
                val chained: i32 = m.get("b") ?? m.get("c") ?? -1
                return n + chained
            }
            "#,
    );
    assert!(errs.is_empty(), "expected no errors, got {errs:?}");
}

#[test]
fn with_capacity_takes_an_integer_and_an_annotation() {
    let errs = errors(
        r#"
            func main() -> i32 {
                mut v: Vec<string> = Vec::with_capacity(16)
                mut w: Vec<i32> = Vec::with_capacity("x")
                return 0
            }
            "#,
    );
    assert_eq!(
        errs.len(),
        1,
        "only the string capacity is wrong, got {errs:?}"
    );
}

#[test]
fn unknown_collection_method_is_rejected() {
    let errs = errors(
        r#"
            func main() -> i32 {
                mut v: Vec<i32> = Vec::new()
                v.sort()
                return 0
            }
            "#,
    );
    assert!(
        errs.iter().any(|e| e.contains("sort")),
        "expected a method-not-found diagnostic, got {errs:?}"
    );
}
