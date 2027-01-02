//! `import` and `export import`: what each form binds, shadows and lets through.

use ast_types::{Expr, Item, Pattern, Stmt};
use shared_types::Span;
use tempfile::TempDir;

use crate::{ModuleError, StandardLibrary, resolve_program};

use super::{
    declared_names, first_callee, first_pattern, function, ident, resolve, resolve_with_prelude,
    stub_parse, write,
};

#[test]
fn an_import_pulls_in_a_module_nothing_else_references() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "math.nr", "export func sqrt\n");
    let root = write(dir.path(), "main.nr", "import math\nexport func main\n");

    let program = resolve(&root).expect("resolution succeeds");

    // Discovery is reference-driven, so without the import nothing would reach `math.nr`.
    assert_eq!(program.modules.len(), 2);
    assert!(declared_names(&program).contains(&"math::sqrt".to_string()));
}

#[test]
fn an_imported_item_is_usable_unqualified() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "math.nr", "export func sqrt\n");
    let root = write(
        dir.path(),
        "main.nr",
        "import math::{sqrt}\nfunc main\nbare sqrt\n",
    );

    let program = resolve(&root).expect("resolution succeeds");

    assert_eq!(first_callee(&program).as_deref(), Some("math::sqrt"));
}

#[test]
fn an_aliased_item_resolves_to_its_original_name() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "math.nr", "export func sqrt\n");
    let root = write(
        dir.path(),
        "main.nr",
        "import math::sqrt as root\nfunc main\nbare root\n",
    );

    let program = resolve(&root).expect("resolution succeeds");

    assert_eq!(first_callee(&program).as_deref(), Some("math::sqrt"));
}

#[test]
fn an_aliased_module_qualifies_a_path() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "math/mod.nr", "export func dummy\n");
    write(dir.path(), "math/matrix.nr", "export func mul\n");
    let root = write(
        dir.path(),
        "main.nr",
        "import math::matrix as mat\nfunc main\ncall mat::mul\n",
    );

    let program = resolve(&root).expect("resolution succeeds");

    assert_eq!(first_callee(&program).as_deref(), Some("math::matrix::mul"));
}

#[test]
fn a_relative_import_reaches_a_child_module_in_its_list() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "utils/mod.nr", "export func helper\n");
    write(dir.path(), "utils/io.nr", "export func read\n");
    let root = write(
        dir.path(),
        "main.nr",
        "import ./utils::{io}\nfunc main\ncall io::read\n",
    );

    let program = resolve(&root).expect("resolution succeeds");

    // `io` names a child module rather than an item of `utils`, so the list entry binds a
    // module and the qualified call resolves through it.
    assert_eq!(program.modules.len(), 3);
    assert_eq!(first_callee(&program).as_deref(), Some("utils::io::read"));
}

#[test]
fn an_imported_variant_resolves_in_expression_position() {
    let dir = TempDir::new().expect("temp dir");
    let root = write(
        dir.path(),
        "main.nr",
        "import Option::{Some, None}\nfunc main\nbare None\n",
    );

    // `Option` names no module: it is an enum the prelude supplies, invisible to this
    // pass, so the variant is qualified for the type checker rather than resolved here.
    let program = resolve_with_prelude(&root).expect("resolution succeeds");
    assert_eq!(first_callee(&program).as_deref(), Some("Option::None"));
}

#[test]
fn an_imported_variant_resolves_in_pattern_position() {
    let dir = TempDir::new().expect("temp dir");
    let root = write(
        dir.path(),
        "main.nr",
        "import Option::{Some}\nfunc main\npat Some(v)\n",
    );

    let program = resolve_with_prelude(&root).expect("resolution succeeds");

    match first_pattern(&program) {
        Some(Pattern::Enum {
            enum_name, variant, ..
        }) => {
            assert_eq!(enum_name.name, "Option");
            assert_eq!(variant.name, "Some");
        }
        other => panic!("expected a resolved enum pattern, got {:?}", other),
    }
}

#[test]
fn a_payloadless_imported_variant_stops_reading_as_a_binding() {
    let dir = TempDir::new().expect("temp dir");
    let root = write(
        dir.path(),
        "main.nr",
        "import Option::{None}\nfunc main\npatbare None\n",
    );

    let program = resolve_with_prelude(&root).expect("resolution succeeds");

    match first_pattern(&program) {
        Some(Pattern::Enum { variant, .. }) => assert_eq!(variant.name, "None"),
        other => panic!("expected a resolved enum pattern, got {:?}", other),
    }
}

#[test]
fn a_variant_pattern_no_import_accounts_for_is_rejected() {
    let dir = TempDir::new().expect("temp dir");
    let root = write(dir.path(), "main.nr", "export func main\npat Some(v)\n");

    match resolve(&root) {
        Err(ModuleError::UnimportedVariant { variant, .. }) => assert_eq!(variant, "Some"),
        other => panic!("expected UnimportedVariant, got {:?}", other.map(|_| ())),
    }
}

#[test]
fn an_import_of_a_name_the_module_does_not_declare_is_rejected() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "math.nr", "export func sqrt\n");
    let root = write(
        dir.path(),
        "main.nr",
        "import math::{cbrt}\nexport func main\n",
    );

    match resolve(&root) {
        Err(ModuleError::UndeclaredItem { module, item, .. }) => {
            assert_eq!(module, "math");
            assert_eq!(item, "cbrt");
        }
        other => panic!("expected UndeclaredItem, got {:?}", other.map(|_| ())),
    }
}

#[test]
fn a_variant_import_whose_head_names_no_enum_is_rejected() {
    let dir = TempDir::new().expect("temp dir");
    // The single-segment fallback exists for enums the prelude supplies. A head that
    // names no module and no enum used to fall through it as a binding meaning nothing.
    let root = write(
        dir.path(),
        "main.nr",
        "import Nothing::{AtAll}\nfunc main\n",
    );

    match resolve_with_prelude(&root) {
        Err(ModuleError::UnknownImportHead { head, .. }) => assert_eq!(head, "Nothing"),
        other => panic!("expected UnknownImportHead, got {:?}", other.map(|_| ())),
    }
}

#[test]
fn an_import_naming_no_module_is_rejected() {
    let dir = TempDir::new().expect("temp dir");
    let root = write(dir.path(), "main.nr", "import nosuch\nexport func main\n");

    match resolve(&root) {
        Err(ModuleError::UnknownModule { head, .. }) => assert_eq!(head, "nosuch"),
        other => panic!("expected UnknownModule, got {:?}", other.map(|_| ())),
    }
}

#[test]
fn one_name_may_not_be_imported_twice() {
    let dir = TempDir::new().expect("temp dir");
    let root = write(
        dir.path(),
        "main.nr",
        "enum Maybe\nimport Option::{Some}\nimport Maybe::{Some}\nfunc main\n",
    );

    // Two imports binding `Some` would leave the name meaning whichever came last.
    match resolve_with_prelude(&root) {
        Err(ModuleError::DuplicateImport { name, .. }) => assert_eq!(name, "Some"),
        other => panic!("expected DuplicateImport, got {:?}", other.map(|_| ())),
    }
}

#[test]
fn export_import_makes_a_name_reachable_through_the_importer() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "internal.nr", "export func parse\n");
    write(
        dir.path(),
        "facade.nr",
        "export import ./internal::{parse}\n",
    );
    let root = write(dir.path(), "main.nr", "call facade::parse\n");

    let program = resolve(&root).expect("resolution succeeds");
    assert_eq!(first_callee(&program).as_deref(), Some("internal::parse"));
}

#[test]
fn a_plain_import_does_not_re_export() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "internal.nr", "export func parse\n");
    write(dir.path(), "facade.nr", "import ./internal::{parse}\n");
    let root = write(dir.path(), "main.nr", "call facade::parse\n");

    match resolve(&root) {
        Err(ModuleError::UndeclaredItem { item, .. }) => assert_eq!(item, "parse"),
        other => panic!("expected UndeclaredItem, got {:?}", other.map(|_| ())),
    }
}

#[test]
fn export_import_carries_the_rename_back_to_the_declaration() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "internal.nr", "export func parse_config\n");
    write(
        dir.path(),
        "facade.nr",
        "export import ./internal::{parse_config as build}\n",
    );
    let root = write(dir.path(), "main.nr", "call facade::build\n");

    let program = resolve(&root).expect("resolution succeeds");
    // The canonical name is the declaration's own; only the route was renamed.
    assert_eq!(
        first_callee(&program).as_deref(),
        Some("internal::parse_config")
    );
}

#[test]
fn a_chain_of_re_exports_resolves_to_the_declaration() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "deep.nr", "export func value\n");
    write(dir.path(), "mid.nr", "export import ./deep::{value}\n");
    write(dir.path(), "top.nr", "export import ./mid::{value as v}\n");
    let root = write(dir.path(), "main.nr", "call top::v\n");

    let program = resolve(&root).expect("resolution succeeds");
    assert_eq!(first_callee(&program).as_deref(), Some("deep::value"));
}

#[test]
fn export_import_of_a_module_is_rejected() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "internal.nr", "export func parse\n");
    let root = write(
        dir.path(),
        "main.nr",
        "export import ./internal\ncall internal::parse\n",
    );

    match resolve(&root) {
        Err(ModuleError::ExportImportNotItem { name, what, .. }) => {
            assert_eq!(name, "internal");
            assert_eq!(what, "a module");
        }
        other => panic!("expected ExportImportNotItem, got {:?}", other.map(|_| ())),
    }
}

#[test]
fn a_re_export_may_not_open_a_private_declaration() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "internal.nr", "func parse\n");
    write(
        dir.path(),
        "facade.nr",
        "export import ./internal::{parse}\n",
    );
    let root = write(dir.path(), "main.nr", "call facade::parse\n");

    match resolve(&root) {
        Err(ModuleError::PrivateItem { item, .. }) => assert_eq!(item, "parse"),
        other => panic!("expected PrivateItem, got {:?}", other.map(|_| ())),
    }
}

#[test]
fn a_name_an_import_binds_does_not_load_a_same_named_sibling_file() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "utils/mod.nr", "export func helper\n");
    write(dir.path(), "utils/io.nr", "export func read\n");
    // An unrelated program beside the root: loading it would collide on `main`.
    write(dir.path(), "io.nr", "func main\n");
    let root = write(
        dir.path(),
        "main.nr",
        "import ./utils::{io}\nfunc main\ncall io::read\n",
    );

    let program = resolve(&root).expect("resolution succeeds");

    assert_eq!(program.modules.len(), 3);
    assert_eq!(first_callee(&program).as_deref(), Some("utils::io::read"));
}

#[test]
fn an_aliased_module_reaches_its_own_children() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "utils/mod.nr", "export func helper\n");
    write(dir.path(), "utils/io.nr", "export func read\n");
    let root = write(
        dir.path(),
        "main.nr",
        "import ./utils as u\nfunc main\ncall u::io::read\n",
    );

    let program = resolve(&root).expect("resolution succeeds");

    assert_eq!(first_callee(&program).as_deref(), Some("utils::io::read"));
}

#[test]
fn an_imported_type_heads_a_path_over_a_same_named_file() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "geometry.nr", "export enum Counter\n");
    // A file named after the import's bound name must not re-point `C::make`.
    write(dir.path(), "C.nr", "export func make\n");
    let root = write(
        dir.path(),
        "main.nr",
        "import geometry::{Counter as C}\nfunc main\ncall C::make\n",
    );

    let program = resolve(&root).expect("resolution succeeds");

    assert_eq!(program.modules.len(), 2);
    assert_eq!(
        first_callee(&program).as_deref(),
        Some("geometry::Counter::make")
    );
}

#[test]
fn a_renamed_import_reaches_impl_bound_and_struct_literal_positions() {
    use ast_types::{GenericParam, GenericParamKind, ImplDef, TraitBound};

    let dir = TempDir::new().expect("temp dir");
    write(
        dir.path(),
        "shapes.nr",
        "export enum Point\nexport enum Shape\n",
    );
    let root = write(dir.path(), "main.nr", "");

    // `impl Sh for Pt { }` and `func make<T: Sh>() { Pt { } }`, after the two renames.
    let imports = "import shapes::{Point as Pt, Shape as Sh}\n";
    let parse = |source: &str, path: &str| -> Result<Vec<Item>, String> {
        if path != "main.nr" {
            return stub_parse(source);
        }
        let mut items = stub_parse(imports)?;
        items.push(Item::Impl(ImplDef {
            module: 0,
            trait_name: Some(ident("Sh")),
            trait_args: Vec::new(),
            type_name: ident("Pt"),
            generics: Vec::new(),
            lifetimes: Vec::new(),
            type_args: Vec::new(),
            type_lifetimes: Vec::new(),
            where_predicates: Vec::new(),
            assoc_types: Vec::new(),
            inherited_assoc: Vec::new(),
            methods: Vec::new(),
            span: Span::new(0, 0),
        }));
        let literal = Stmt::Expr(Expr::StructLiteral {
            name: ident("Pt"),
            fields: Vec::new(),
            base: None,
            span: Span::new(0, 0),
        });
        let Item::Function(mut make) = function("make", false, vec![literal]) else {
            unreachable!("function() builds a function")
        };
        make.generics.push(GenericParam {
            name: ident("T"),
            kind: GenericParamKind::Type,
            bounds: vec![TraitBound {
                trait_name: ident("Sh"),
                assoc_bindings: Vec::new(),
            }],
            span: Span::new(0, 0),
        });
        items.push(Item::Function(make));
        Ok(items)
    };

    let program =
        resolve_program(&root, &parse, StandardLibrary::default()).expect("resolution succeeds");

    let mut seen = Vec::new();
    for item in &program.items {
        match item {
            Item::Impl(def) => {
                seen.push(def.type_name.name.clone());
                seen.extend(def.trait_name.iter().map(|t| t.name.clone()));
            }
            Item::Function(def) if def.name.name == "make" => {
                seen.push(def.generics[0].bounds[0].trait_name.name.clone());
                if let [Stmt::Expr(Expr::StructLiteral { name, .. })] = def.body.as_slice() {
                    seen.push(name.name.clone());
                }
            }
            _ => {}
        }
    }
    assert_eq!(
        seen,
        [
            "shapes::Point",
            "shapes::Shape",
            "shapes::Shape",
            "shapes::Point"
        ]
    );
}

#[test]
fn a_variant_import_of_a_local_enum_ignores_a_same_named_file() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "Shape.nr", "export func Circle\n");
    let root = write(
        dir.path(),
        "main.nr",
        "enum Shape\nimport Shape::{Circle}\nfunc main\npatbare Circle\n",
    );

    let program = resolve(&root).expect("resolution succeeds");

    assert_eq!(program.modules.len(), 1);
    match first_pattern(&program) {
        Some(Pattern::Enum {
            enum_name, variant, ..
        }) => assert_eq!(
            (enum_name.name.as_str(), variant.name.as_str()),
            ("Shape", "Circle")
        ),
        other => panic!("expected the local enum's variant, got {:?}", other),
    }
}

#[test]
fn a_parent_relative_import_climbs_above_the_file() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "shared/mod.nr", "export func base\n");
    let root = write(
        dir.path(),
        "app/main.nr",
        "import ../shared::{base}\nbare base\n",
    );

    let program = resolve(&root).expect("resolution succeeds");
    // Above the root, the module path keeps a `..` per level so it cannot meet one below.
    assert_eq!(first_callee(&program).as_deref(), Some("..::shared::base"));
}

#[test]
fn an_import_may_not_shadow_a_declaration() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "math.nr", "export func sqrt\n");
    let root = write(dir.path(), "main.nr", "import math::{sqrt}\nfunc sqrt\n");

    match resolve(&root) {
        Err(ModuleError::ImportShadowsDeclaration { name, .. }) => assert_eq!(name, "sqrt"),
        other => panic!(
            "expected ImportShadowsDeclaration, got {:?}",
            other.map(|_| ())
        ),
    }
}

#[test]
fn a_single_variant_import_binds_the_variant() {
    let dir = TempDir::new().expect("temp dir");
    let root = write(
        dir.path(),
        "main.nr",
        "enum Shape\nimport Shape::Circle\nfunc main\nbare Circle\n",
    );

    let program = resolve(&root).expect("resolution succeeds");
    let main_body = program.items.iter().find_map(|item| match item {
        Item::Function(def) if def.name.name == "main" => def.body.first().cloned(),
        _ => None,
    });
    match main_body {
        Some(Stmt::Expr(Expr::Call { func, .. })) => match *func {
            Expr::Path {
                type_name, member, ..
            } => assert_eq!(
                (type_name.name, member.name),
                ("Shape".into(), "Circle".into())
            ),
            other => panic!("expected a variant path, got {:?}", other),
        },
        other => panic!("expected a call, got {:?}", other),
    }
}

/// A variant import's head is an enum, and a block sees an enum its enclosing
/// module imported exactly as it sees everything else that module imported.
#[test]
fn regression_a_variant_import_in_a_block_reads_the_enclosing_modules_imports() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "geometry.nr", "export enum Shape\n");
    let root = write(
        dir.path(),
        "main.nr",
        "import geometry::{Shape}\nmodule inner\nimport Shape::{Circle}\nmodule deep\n\
         import Shape::Square\nexport func g\nbare Square\nend\nexport func f\nbare Circle\nend\n\
         call inner::f\n",
    );

    let program = resolve(&root).expect("the block sees the enclosing module's import");
    let variant_of = |function: &str| {
        program.items.iter().find_map(|item| match item {
            Item::Function(def) if def.name.name == function => match def.body.first() {
                Some(Stmt::Expr(Expr::Call { func, .. })) => match func.as_ref() {
                    Expr::Path {
                        type_name, member, ..
                    } => Some((type_name.name.clone(), member.name.clone())),
                    _ => None,
                },
                _ => None,
            },
            _ => None,
        })
    };
    assert_eq!(
        variant_of("inner::f"),
        Some(("geometry::Shape".into(), "Circle".into()))
    );
    assert_eq!(
        variant_of("inner::deep::g"),
        Some(("geometry::Shape".into(), "Square".into()))
    );
}
