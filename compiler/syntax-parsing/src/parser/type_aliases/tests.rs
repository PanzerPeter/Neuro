use crate::errors::ParseError;
use crate::parse;
use ast_types::{Item, Stmt, Type};

/// Pull the declared type of the first `val` in the first function body.
fn first_var_type(items: &[Item]) -> Option<Type> {
    for item in items {
        if let Item::Function(func) = item {
            for stmt in &func.body {
                if let Stmt::VarDecl { ty, .. } = stmt {
                    return ty.clone();
                }
            }
        }
    }
    None
}

fn named(ty: &Type) -> &str {
    match ty {
        Type::Named(ident) => ident.name.as_str(),
        Type::Reference { .. } => "<reference>",
        Type::Array { .. } => "<array>",
        Type::Slice { .. } => "<slice>",
        Type::Tuple { .. } => "<tuple>",
        Type::Generic { .. } => "<generic>",
        Type::Tensor { .. } => "<tensor>",
        Type::ImplTrait { .. } => "<impl trait>",
        Type::DynTrait { .. } => "<dyn trait>",
        Type::Function { .. } => "<function>",
    }
}

#[test]
fn alias_expands_in_var_annotation() {
    let src = "type Meters = f64\nfunc main() -> i32 { val d: Meters = 3.0\n return 0 }";
    let items = parse(src).expect("parses");
    assert_eq!(items.len(), 1);
    let ty = first_var_type(&items).expect("has a var decl");
    assert_eq!(named(&ty), "f64");
}

#[test]
fn alias_chain_resolves_to_ultimate_target() {
    let src = "type A = B\ntype B = i32\nfunc main() -> i32 { val x: A = 1\n return 0 }";
    let items = parse(src).expect("parses");
    let ty = first_var_type(&items).expect("has a var decl");
    assert_eq!(named(&ty), "i32");
}

#[test]
fn alias_naming_a_dynamic_extent_is_refused_at_its_declaration() {
    let err = parse("type Weights = Tensor<f32, [?B, 4]>\nfunc main() -> i32 { return 0 }")
        .expect_err("a named extent in an alias is refused");
    assert!(
        matches!(
            &err,
            ParseError::DynamicNameInAlias { alias, name, .. }
                if alias == "Weights" && name == "B"
        ),
        "got {err:?}"
    );
    let err = parse("type Batch = Vec<Tensor<f32, [?B]>>\nfunc main() -> i32 { return 0 }")
        .expect_err("a name nested in an alias is refused too");
    assert!(
        matches!(err, ParseError::DynamicNameInAlias { .. }),
        "got {err:?}"
    );
}

#[test]
fn alias_of_an_anonymous_extent_is_accepted() {
    let src = "type Batch = Tensor<f32, [?, 4]>\nfunc main() -> i32 { return 0 }";
    assert!(parse(src).is_ok());
}

#[test]
fn alias_expands_in_param_and_return() {
    let src = "type Id = i64\nfunc echo(x: Id) -> Id { x }";
    let items = parse(src).expect("parses");
    let func = items
        .iter()
        .find_map(|i| match i {
            Item::Function(f) => Some(f),
            _ => None,
        })
        .expect("function present");
    assert_eq!(named(&func.params[0].ty), "i64");
    assert_eq!(named(func.return_type.as_ref().unwrap()), "i64");
}

#[test]
fn alias_expands_in_cast_target() {
    let src = "type Real = f64\nfunc main() -> i32 { val x = 1 as Real\n return 0 }";
    let items = parse(src).expect("parses");
    // Only the alias's removal is asserted here; the rewritten cast target is not checked.
    assert_eq!(items.len(), 1);
}

#[test]
fn duplicate_alias_is_rejected() {
    let src = "type A = i32\ntype A = f64\nfunc main() -> i32 { return 0 }";
    let err = parse(src).expect_err("duplicate rejected");
    assert!(matches!(err, ParseError::DuplicateTypeAlias { .. }));
}

#[test]
fn alias_shadowing_builtin_is_rejected() {
    let src = "type i32 = f64\nfunc main() -> i32 { return 0 }";
    let err = parse(src).expect_err("builtin shadow rejected");
    assert!(matches!(err, ParseError::TypeAliasShadowsBuiltin { .. }));
}

#[test]
fn cyclic_alias_is_rejected() {
    let src = "type A = B\ntype B = A\nfunc main() -> i32 { return 0 }";
    let err = parse(src).expect_err("cycle rejected");
    assert!(matches!(err, ParseError::CyclicTypeAlias { .. }));
}

fn function<'a>(items: &'a [Item], name: &str) -> &'a ast_types::FunctionDef {
    items
        .iter()
        .find_map(|i| match i {
            Item::Function(f) if f.name.name == name => Some(f),
            _ => None,
        })
        .expect("function present")
}

/// The names inside a tuple type, in order.
fn tuple_names(ty: &Type) -> Vec<&str> {
    let Type::Tuple { elements, .. } = ty else {
        panic!("expected a tuple type, found {ty:?}");
    };
    elements.iter().map(named).collect()
}

#[test]
fn alias_inside_an_alias_target_expands_in_either_order() {
    // `type Pair = (Elem, Elem)` used to substitute the tuple with `Elem` still in
    // it, so the checker reported `Elem` as an unknown type.
    for src in [
        "type Elem = i32\ntype Pair = (Elem, Elem)\nfunc f(p: Pair) {}",
        "type Pair = (Elem, Elem)\ntype Elem = i32\nfunc f(p: Pair) {}",
        "type Pair = (Inner, i32)\ntype Inner = Elem\ntype Elem = i32\nfunc f(p: Pair) {}",
    ] {
        let items = parse(src).expect("parses");
        assert_eq!(
            tuple_names(&function(&items, "f").params[0].ty),
            ["i32", "i32"],
            "{src}"
        );
    }
}

#[test]
fn cycle_through_a_compound_target_is_rejected() {
    for src in [
        "type A = (B, i32)\ntype B = (A, i32)\nfunc main() {}",
        "type L = Vec<L>\nfunc main() {}",
        "type R = &R\nfunc main() {}",
    ] {
        let err = parse(src).expect_err("an infinite type is rejected");
        assert!(
            matches!(err, ParseError::CyclicTypeAlias { .. }),
            "{src}: {err}"
        );
    }
}

#[test]
fn cycle_is_reported_against_an_alias_on_the_cycle() {
    // `Start` only leads into the cycle; the diagnostic names a member of it.
    let src = "type Start = B\ntype B = C\ntype C = B\nfunc main() {}";
    let err = parse(src).expect_err("cycle rejected");
    let ParseError::CyclicTypeAlias { name, .. } = err else {
        panic!("expected a cycle error, found {err:?}");
    };
    assert!(name == "B" || name == "C", "{name}");
}

#[test]
fn long_alias_chain_resolves() {
    // Each alias used to re-walk the whole chain behind it with a linear visited
    // scan, cubic in the chain length.
    let n = 3000;
    let mut src: String = (0..n)
        .map(|i| format!("type T{i} = T{}\n", i + 1))
        .collect();
    src.push_str(&format!("type T{n} = i32\nfunc f(x: T0) {{}}"));
    let items = parse(&src).expect("parses");
    assert_eq!(named(&function(&items, "f").params[0].ty), "i32");
}

#[test]
fn alias_expands_in_turbofish_and_generic_positions() {
    let src = "type Num = i32\ntype Len = u32\n\
        func f<const N: Len, T: Source<Item = Num>>(x: T) where N > (0 as Len) {\n\
            val y = id::<Num>(1)\n\
        }";
    let items = parse(src).expect("parses");
    let func = function(&items, "f");
    let ast_types::GenericParamKind::Const(len) = &func.generics[0].kind else {
        panic!("expected a const parameter");
    };
    assert_eq!(named(len), "u32");
    assert_eq!(
        named(&func.generics[1].bounds[0].assoc_bindings[0].1),
        "i32"
    );
    let ast_types::Expr::Binary { right, .. } = &func.where_predicates[0] else {
        panic!("expected a comparison predicate");
    };
    let ast_types::Expr::Paren(cast, _) = &**right else {
        panic!("expected a parenthesized cast");
    };
    let ast_types::Expr::Cast { target_type, .. } = &**cast else {
        panic!("expected a cast");
    };
    assert_eq!(named(target_type), "u32");
    let Stmt::VarDecl {
        init: Some(ast_types::Expr::Call { type_args, .. }),
        ..
    } = &func.body[0]
    else {
        panic!("expected a turbofish call");
    };
    let ast_types::GenericArg::Type(arg) = &type_args[0] else {
        panic!("expected a type argument");
    };
    assert_eq!(named(arg), "i32");
}

#[test]
fn alias_expands_in_impl_bindings_and_type_arguments() {
    let src = "type Num = i32\nimpl Add for Wrap<Num> {\n    type Output = Num\n}";
    let items = parse(src).expect("parses");
    let Item::Impl(imp) = &items[0] else {
        panic!("expected an impl");
    };
    assert_eq!(named(&imp.type_args[0]), "i32");
    assert_eq!(named(&imp.assoc_types[0].1), "i32");
}

#[test]
fn generic_parameter_shadows_an_alias_of_the_same_name() {
    let src = "type T = bool\n\
        func id<T>(x: T) -> T { x }\n\
        struct Boxed<T> { v: T }\n\
        func plain(x: T) {}";
    let items = parse(src).expect("parses");
    let id = function(&items, "id");
    assert_eq!(named(&id.params[0].ty), "T");
    assert_eq!(named(id.return_type.as_ref().expect("return type")), "T");
    let Some(Item::Struct(boxed)) = items.get(1) else {
        panic!("expected the struct");
    };
    assert_eq!(named(&boxed.fields[0].ty), "T");
    // Outside the generic item the alias still applies.
    assert_eq!(named(&function(&items, "plain").params[0].ty), "bool");
}
