//! The implicit prelude, `@no_prelude`, and paths into `std`.

use ast_types::{Item, Pattern};
use tempfile::TempDir;

use crate::ModuleError;

use super::{declared_names, first_callee, first_pattern, param_type, resolve_with_prelude, write};

#[test]
fn the_prelude_binds_a_variant_no_import_mentions() {
    let dir = TempDir::new().expect("temp dir");
    let root = write(dir.path(), "main.nr", "export func main\npat Some(v)\n");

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
fn a_prelude_binding_reaches_a_non_root_module() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "parse.nr", "export func run\npat Ok(v)\n");
    let root = write(dir.path(), "main.nr", "call parse::run\n");

    let program = resolve_with_prelude(&root).expect("resolution succeeds");

    match first_pattern(&program) {
        Some(Pattern::Enum {
            enum_name, variant, ..
        }) => {
            assert_eq!(enum_name.name, "Result");
            assert_eq!(variant.name, "Ok");
        }
        other => panic!("expected a resolved enum pattern, got {:?}", other),
    }
}

#[test]
fn an_explicit_import_of_a_prelude_name_wins_over_it() {
    let dir = TempDir::new().expect("temp dir");
    let root = write(
        dir.path(),
        "main.nr",
        "enum Reading\nimport Reading::{Some}\nexport func main\npat Some(v)\n",
    );

    let program = resolve_with_prelude(&root).expect("resolution succeeds");

    match first_pattern(&program) {
        Some(Pattern::Enum { enum_name, .. }) => assert_eq!(enum_name.name, "Reading"),
        other => panic!("expected a resolved enum pattern, got {:?}", other),
    }
}

#[test]
fn a_local_declaration_shadows_a_prelude_binding() {
    let dir = TempDir::new().expect("temp dir");
    let root = write(dir.path(), "main.nr", "export func None\npatbare None\n");

    let program = resolve_with_prelude(&root).expect("resolution succeeds");

    match first_pattern(&program) {
        Some(Pattern::Binding(name)) => assert_eq!(name.name, "None"),
        other => panic!("expected the name to stay a binding, got {:?}", other),
    }
}

#[test]
fn no_prelude_leaves_a_bare_variant_unbound() {
    let dir = TempDir::new().expect("temp dir");
    let root = write(
        dir.path(),
        "main.nr",
        "no_prelude\nexport func main\npat Some(v)\n",
    );

    match resolve_with_prelude(&root) {
        Err(ModuleError::UnimportedVariant { variant, .. }) => assert_eq!(variant, "Some"),
        other => panic!("expected UnimportedVariant, got {:?}", other.map(|_| ())),
    }
}

#[test]
fn no_prelude_takes_a_bare_prelude_type_away() {
    let dir = TempDir::new().expect("temp dir");
    let root = write(
        dir.path(),
        "main.nr",
        "no_prelude\nexport func main\nbare Option\n",
    );

    match resolve_with_prelude(&root) {
        Err(ModuleError::OptedOutOfPrelude { name, path, .. }) => {
            assert_eq!(name, "Option");
            assert_eq!(path, "std::prelude::Option");
        }
        other => panic!("expected OptedOutOfPrelude, got {:?}", other.map(|_| ())),
    }
}

#[test]
fn no_prelude_names_the_qualified_path_of_a_bare_variant() {
    let dir = TempDir::new().expect("temp dir");
    let root = write(
        dir.path(),
        "main.nr",
        "no_prelude\nexport func main\nbare Some\n",
    );

    match resolve_with_prelude(&root) {
        Err(ModuleError::OptedOutOfPrelude { path, .. }) => {
            assert_eq!(path, "std::prelude::Option::Some")
        }
        other => panic!("expected OptedOutOfPrelude, got {:?}", other.map(|_| ())),
    }
}

#[test]
fn no_prelude_keeps_the_language_traits() {
    let dir = TempDir::new().expect("temp dir");
    let root = write(
        dir.path(),
        "main.nr",
        "no_prelude\nexport func main\nbare Iterator\n",
    );

    resolve_with_prelude(&root).expect("a language trait stays in scope");
}

#[test]
fn a_no_prelude_file_imports_names_and_variants_from_the_prelude() {
    let dir = TempDir::new().expect("temp dir");
    let root = write(
        dir.path(),
        "main.nr",
        "no_prelude\nimport std::prelude::{Option, Some}\nexport func main\nbare Option\npat Some(v)\n",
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
fn a_full_std_path_lands_on_the_prelude_declaration() {
    let dir = TempDir::new().expect("temp dir");
    let root = write(
        dir.path(),
        "main.nr",
        "export func main\ncall std::prelude::Option::Some\n",
    );

    let program = resolve_with_prelude(&root).expect("resolution succeeds");

    assert_eq!(first_callee(&program).as_deref(), Some("Option::Some"));
}

#[test]
fn std_is_never_read_from_a_file_beside_the_program() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "std.nr", "unparsable\n");
    let root = write(
        dir.path(),
        "main.nr",
        "export func main\ncall std::text::trim\n",
    );

    let program = resolve_with_prelude(&root).expect("`std` names the library");

    assert_eq!(program.modules.len(), 1, "the library is not a file module");
    assert!(declared_names(&program).contains(&"std::text::trim".to_string()));
}

#[test]
fn a_private_library_item_is_out_of_reach() {
    let dir = TempDir::new().expect("temp dir");
    let root = write(
        dir.path(),
        "main.nr",
        "export func main\ncall std::text::scan\n",
    );

    match resolve_with_prelude(&root) {
        Err(ModuleError::PrivateItem { item, .. }) => assert_eq!(item, "scan"),
        other => panic!("expected PrivateItem, got {:?}", other.map(|_| ())),
    }
}

/// LIM-272: a root `Result` once displaced the prelude's for every module. The two now
/// coexist: the root's takes the root file's stem as its path.
#[test]
fn a_root_declaration_with_a_prelude_name_coexists_with_it() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "sub.nr", "param run: Result\n");
    let root = write(
        dir.path(),
        "main.nr",
        "enum Result\nimport sub\nexport func main\nparam own: Result\n",
    );

    let program = resolve_with_prelude(&root).expect("resolution succeeds");

    let enums: Vec<&str> = program
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Enum(def) => Some(def.name.name.as_str()),
            _ => None,
        })
        .collect();
    assert!(
        enums.contains(&"Result") && enums.contains(&"main::Result"),
        "{enums:?}"
    );
    assert_eq!(param_type(&program, "own"), "main::Result");
    assert_eq!(param_type(&program, "sub::run"), "Result");
}

#[test]
fn an_inline_block_inherits_its_files_opt_out() {
    let dir = TempDir::new().expect("temp dir");
    let root = write(
        dir.path(),
        "main.nr",
        "no_prelude\nmodule inner\nexport func run\npat Some(v)\nend\nexport func main\n",
    );

    match resolve_with_prelude(&root) {
        Err(ModuleError::UnimportedVariant { variant, .. }) => assert_eq!(variant, "Some"),
        other => panic!("expected UnimportedVariant, got {:?}", other.map(|_| ())),
    }
}

#[test]
fn a_module_that_kept_the_prelude_still_gets_it_beside_one_that_did_not() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "strict.nr", "no_prelude\nexport func run\n");
    let root = write(
        dir.path(),
        "main.nr",
        "call strict::run\nexport func main\npat Err(e)\n",
    );

    let program = resolve_with_prelude(&root).expect("resolution succeeds");

    match first_pattern(&program) {
        Some(Pattern::Enum { enum_name, .. }) => assert_eq!(enum_name.name, "Result"),
        other => panic!("expected a resolved enum pattern, got {:?}", other),
    }
}
