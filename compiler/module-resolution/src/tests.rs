//! Unit tests for discovery, name resolution, and canonical naming.
//!
//! The AST fixtures are built by hand rather than parsed: this slice must compile without
//! `syntax-parsing`, so the parser it is handed here is a stub that maps a marker line to
//! the item or reference it stands for.

mod imports;
mod prelude;

use std::path::{Path, PathBuf};

use ast_types::{
    EnumDef, EnumPatternPayload, Expr, FunctionDef, ImportDef, ImportName, ImportSelection, Item,
    MatchArm, ModuleDef, Parameter, Pattern, Stmt, Type,
};
use shared_types::{Identifier, Literal, Span};
use tempfile::TempDir;

use crate::{
    ModuleError, PreludeVariant, ResolvedProgram, StandardLibrary, StdModule, resolve_program,
};

fn ident(name: &str) -> Identifier {
    Identifier {
        name: name.to_string(),
        span: Span::new(0, 0),
    }
}

fn function(name: &str, exported: bool, body: Vec<Stmt>) -> Item {
    Item::Function(FunctionDef {
        name: ident(name),
        exported,
        // Resolution stamps the real module; the fixture's value is what it overwrites.
        module: 0,
        generics: Vec::new(),
        lifetimes: Vec::new(),
        where_predicates: Vec::new(),
        params: Vec::new(),
        return_type: None,
        body,
        attributes: Vec::new(),
        span: Span::new(0, 0),
    })
}

/// A variant-less enum declaration. Import resolution only asks whether an enum by this
/// name exists, so the fixture never needs its variants.
fn enum_decl(name: &str, exported: bool) -> Item {
    Item::Enum(EnumDef {
        name: ident(name),
        exported,
        generics: Vec::new(),
        lifetimes: Vec::new(),
        variants: Vec::new(),
        span: Span::new(0, 0),
    })
}

/// A function whose one parameter is annotated with `ty`: the type-position site.
fn function_taking(name: &str, ty: &str) -> Item {
    let Item::Function(mut def) = function(name, false, Vec::new()) else {
        unreachable!("function() builds a function")
    };
    def.params.push(Parameter {
        label: ast_types::ParamLabel::Implicit,
        name: ident("value"),
        ty: Type::Named(ident(ty)),
        span: Span::new(0, 0),
    });
    Item::Function(def)
}

/// A statement calling the path `qualifier::member`.
fn call_path(qualifier: &str, member: &str) -> Stmt {
    Stmt::Expr(Expr::Call {
        func: Box::new(Expr::Path {
            type_name: ident(qualifier),
            member: ident(member),
            span: Span::new(0, 0),
        }),
        type_args: Vec::new(),
        args: Vec::new(),
        arg_labels: Default::default(),
        span: Span::new(0, 0),
    })
}

/// A statement calling the bare name `callee`.
fn call_bare(callee: &str) -> Stmt {
    Stmt::Expr(Expr::Call {
        func: Box::new(Expr::Identifier(ident(callee))),
        type_args: Vec::new(),
        args: Vec::new(),
        arg_labels: Default::default(),
        span: Span::new(0, 0),
    })
}

/// A statement matching on `0` with `pattern` as its only arm.
fn match_on(pattern: Pattern) -> Stmt {
    Stmt::Expr(Expr::Match {
        scrutinee: Box::new(Expr::Literal(Literal::Integer(0, None), Span::new(0, 0))),
        arms: vec![MatchArm {
            patterns: vec![pattern],
            guard: None,
            body: Box::new(Expr::Literal(Literal::Integer(0, None), Span::new(0, 0))),
            span: Span::new(0, 0),
        }],
        span: Span::new(0, 0),
    })
}

/// Build one `import` item from the stub's `import <rest>` line.
fn import_item(rest: &str, exported: bool) -> Result<Item, String> {
    let mut parents = 0;
    let mut rest = rest;
    while let Some(stripped) = rest.strip_prefix("../") {
        parents += 1;
        rest = stripped;
    }
    let (relative, rest) = match rest.strip_prefix("./") {
        Some(stripped) => (true, stripped),
        None => (parents > 0, rest),
    };

    let segments = |path: &str| path.split("::").map(ident).collect::<Vec<_>>();
    let (path, selection) = if let Some((head, list)) = rest.split_once("::{") {
        let list = list
            .strip_suffix('}')
            .ok_or_else(|| format!("unterminated import list: {}", rest))?;
        let names = list
            .split(',')
            .map(str::trim)
            .map(|entry| match entry.split_once(" as ") {
                Some((name, alias)) => ImportName {
                    name: ident(name),
                    alias: Some(ident(alias)),
                    span: Span::new(0, 0),
                },
                None => ImportName {
                    name: ident(entry),
                    alias: None,
                    span: Span::new(0, 0),
                },
            })
            .collect();
        (segments(head), ImportSelection::List(names))
    } else if let Some((path, alias)) = rest.split_once(" as ") {
        (segments(path), ImportSelection::Alias(ident(alias)))
    } else {
        (segments(rest), ImportSelection::Module)
    };

    Ok(Item::Import(ImportDef {
        relative,
        parents,
        path,
        selection,
        exported,
        span: Span::new(0, 0),
    }))
}

/// The stub parser: each line is `func NAME`, `export func NAME`, `call QUALIFIER::MEMBER`,
/// `bare NAME`, `local NAME` (a `val NAME = 0`), `param NAME: TYPE`, `import ...`,
/// `export import ...`, `no_prelude`, `pat NAME(BIND)`, or `patbare NAME`: enough surface to
/// drive every resolution rule. A `module NAME` or `export module NAME` line opens an inline
/// block that runs to a matching `end`. `func` without `export` is private to its file, as in
/// real source.
fn stub_parse(source: &str) -> Result<Vec<Item>, String> {
    let mut items = Vec::new();
    let mut calls = Vec::new();
    let mut lines = source.lines().map(str::trim).filter(|l| !l.is_empty());
    while let Some(line) = lines.next() {
        let exported_block = line.strip_prefix("export module ");
        if let Some(name) = exported_block.or_else(|| line.strip_prefix("module ")) {
            items.push(Item::Module(ModuleDef {
                name: ident(name),
                exported: exported_block.is_some(),
                items: stub_parse(&stub_block(&mut lines, name)?)?,
                span: Span::new(0, 0),
            }));
        } else if let Some(name) = line.strip_prefix("export enum ") {
            items.push(enum_decl(name, true));
        } else if let Some(name) = line.strip_prefix("enum ") {
            items.push(enum_decl(name, false));
        } else if let Some(name) = line.strip_prefix("export func ") {
            items.push(function(name, true, Vec::new()));
        } else if let Some(name) = line.strip_prefix("func ") {
            items.push(function(name, false, Vec::new()));
        } else if let Some(path) = line.strip_prefix("call ") {
            let (qualifier, member) = path
                .rsplit_once("::")
                .ok_or_else(|| format!("bad call line: {}", line))?;
            calls.push(call_path(qualifier, member));
        } else if let Some(name) = line.strip_prefix("bare ") {
            calls.push(call_bare(name));
        } else if let Some(name) = line.strip_prefix("local ") {
            calls.push(Stmt::VarDecl {
                name: ident(name),
                ty: None,
                init: Some(Expr::Literal(Literal::Integer(0, None), Span::new(0, 0))),
                mutable: false,
                span: Span::new(0, 0),
            });
        } else if let Some(rest) = line.strip_prefix("param ") {
            let (name, ty) = rest
                .split_once(": ")
                .ok_or_else(|| format!("bad param line: {}", line))?;
            items.push(function_taking(name, ty));
        } else if let Some(rest) = line.strip_prefix("export import ") {
            items.push(import_item(rest, true)?);
        } else if let Some(rest) = line.strip_prefix("import ") {
            items.push(import_item(rest, false)?);
        } else if let Some(rest) = line.strip_prefix("pat ") {
            let (variant, binding) = rest
                .split_once('(')
                .ok_or_else(|| format!("bad pat line: {}", line))?;
            let binding = binding
                .strip_suffix(')')
                .ok_or_else(|| format!("bad pat line: {}", line))?;
            calls.push(match_on(Pattern::UnqualifiedEnum {
                variant: ident(variant),
                payload: EnumPatternPayload::Tuple(vec![Pattern::Binding(ident(binding))]),
                span: Span::new(0, 0),
            }));
        } else if line == "no_prelude" {
            items.push(Item::NoPrelude(Span::new(0, 0)));
        } else if let Some(name) = line.strip_prefix("patbare ") {
            calls.push(match_on(Pattern::Binding(ident(name))));
        } else {
            return Err(format!("unparsable line: {}", line));
        }
    }
    if !calls.is_empty() {
        // Calls land in the last declared function so a fixture never has to name one; a
        // file that declares none gets an `entry` to hold them.
        match items.iter_mut().rev().find_map(|item| match item {
            Item::Function(def) => Some(def),
            _ => None,
        }) {
            Some(def) => def.body.extend(calls),
            None => items.push(function("entry", false, calls)),
        }
    }
    Ok(items)
}

/// Collect the body of a `module NAME` block, up to its matching `end`.
fn stub_block<'a>(lines: &mut impl Iterator<Item = &'a str>, name: &str) -> Result<String, String> {
    let mut depth = 1;
    let mut body = String::new();
    for line in lines {
        if line.starts_with("module ") || line.starts_with("export module ") {
            depth += 1;
        } else if line == "end" {
            depth -= 1;
            if depth == 0 {
                return Ok(body);
            }
        }
        body.push_str(line);
        body.push('\n');
    }
    Err(format!("unterminated module block: {}", name))
}

fn write(dir: &Path, rel: &str, source: &str) -> PathBuf {
    let path = dir.join(rel);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("create module directory");
    }
    std::fs::write(&path, source).expect("write module file");
    path
}

fn resolve(root: &Path) -> Result<ResolvedProgram, ModuleError> {
    resolve_program(
        root,
        &|source, _| stub_parse(source),
        StandardLibrary::default(),
    )
}

/// Resolve with a standard library shaped like the driver's, so a fixture can be written
/// the way source is: `Option` and `Some` bare, with no import above them. `Iterator` stands
/// for the traits a `@no_prelude` file keeps, and `std::text` for a library module that is
/// not the prelude.
fn resolve_with_prelude(root: &Path) -> Result<ResolvedProgram, ModuleError> {
    let std_module = |name: &str, source: &str| StdModule {
        name: name.to_string(),
        display: format!("<std>/{name}.nr"),
        items: stub_parse(source).expect("the stub library parses"),
    };
    let modules = vec![
        std_module(
            "prelude",
            "export enum Option
export enum Result
export enum Iterator
",
        ),
        std_module(
            "text",
            "export func trim
func scan
",
        ),
    ];
    let variants: Vec<PreludeVariant> = [
        ("Option", "Some"),
        ("Option", "None"),
        ("Result", "Ok"),
        ("Result", "Err"),
    ]
    .into_iter()
    .map(|(owner, variant)| PreludeVariant {
        owner: owner.to_string(),
        variant: variant.to_string(),
    })
    .collect();
    let library = StandardLibrary {
        modules,
        variants,
        language_items: vec!["Iterator".to_string()],
    };
    resolve_program(root, &|source, _| stub_parse(source), library)
}

/// The name every function item declares, in program order.
fn declared_names(program: &ResolvedProgram) -> Vec<String> {
    program
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Function(def) => Some(def.name.name.clone()),
            _ => None,
        })
        .collect()
}

/// The callee of the first call anywhere in the resolved program.
fn first_callee(program: &ResolvedProgram) -> Option<String> {
    program
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Function(def) => Some(&def.body),
            _ => None,
        })
        .flatten()
        .find_map(|stmt| match stmt {
            Stmt::Expr(Expr::Call { func, .. }) => match func.as_ref() {
                Expr::Identifier(name) => Some(name.name.clone()),
                Expr::Path {
                    type_name, member, ..
                } => Some(format!("{}::{}", type_name.name, member.name)),
                _ => None,
            },
            _ => None,
        })
}

/// The type annotating the one parameter of the function `name` declares.
fn param_type(program: &ResolvedProgram, name: &str) -> String {
    program
        .items
        .iter()
        .find_map(|item| match item {
            Item::Function(def) if def.name.name == name => match &def.params.first()?.ty {
                Type::Named(ty) => Some(ty.name.clone()),
                _ => None,
            },
            _ => None,
        })
        .unwrap_or_else(|| panic!("no function `{name}` with a named parameter type"))
}

/// The first match-arm pattern anywhere in the resolved program.
fn first_pattern(program: &ResolvedProgram) -> Option<Pattern> {
    program
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Function(def) => Some(&def.body),
            _ => None,
        })
        .flatten()
        .find_map(|stmt| match stmt {
            Stmt::Expr(Expr::Match { arms, .. }) => arms.first()?.patterns.first().cloned(),
            _ => None,
        })
}

#[test]
fn loads_a_sibling_module_and_names_its_items_by_path() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "math.nr", "export func sqrt\n");
    let root = write(dir.path(), "main.nr", "call math::sqrt\n");

    let program = resolve(&root).expect("resolution succeeds");

    assert_eq!(program.modules.len(), 2);
    assert!(declared_names(&program).contains(&"math::sqrt".to_string()));
    assert_eq!(first_callee(&program).as_deref(), Some("math::sqrt"));
}

#[test]
fn descends_into_a_directory_module_through_its_mod_file() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "utils/mod.nr", "export func helper\n");
    write(dir.path(), "utils/io.nr", "export func read\n");
    let root = write(dir.path(), "main.nr", "call utils::io::read\n");

    let program = resolve(&root).expect("resolution succeeds");

    assert_eq!(program.modules.len(), 3);
    assert_eq!(first_callee(&program).as_deref(), Some("utils::io::read"));
    assert_eq!(program.modules[2].path, "utils::io");
}

#[test]
fn a_qualified_type_annotation_takes_its_canonical_name() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "geometry.nr", "export func Point\n");
    let root = write(dir.path(), "main.nr", "param take: geometry::Point\n");

    let program = resolve(&root).expect("resolution succeeds");

    let annotated = program.items.iter().find_map(|item| match item {
        Item::Function(def) if def.name.name == "take" => def.params.first(),
        _ => None,
    });
    match annotated.map(|param| &param.ty) {
        Some(Type::Named(name)) => assert_eq!(name.name, "geometry::Point"),
        other => panic!("expected a bare named type, got {:?}", other),
    }
}

#[test]
fn an_unqualified_associated_path_is_left_alone() {
    let dir = TempDir::new().expect("temp dir");
    let root = write(
        dir.path(),
        "main.nr",
        "export func Point\ncall Point::new\n",
    );

    let program = resolve(&root).expect("resolution succeeds");

    // No `Point.nr` exists, so `Point::new` is an ordinary associated-function path and
    // must survive untouched for the type checker.
    assert_eq!(first_callee(&program).as_deref(), Some("Point::new"));
}

#[test]
fn a_module_reference_never_pulls_in_unrelated_neighbours() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "math.nr", "export func sqrt\n");
    write(dir.path(), "unrelated.nr", "export func sqrt\n");
    let root = write(dir.path(), "main.nr", "call math::sqrt\n");

    // `unrelated.nr` declares a colliding name; it is not loaded, so it cannot collide.
    let program = resolve(&root).expect("resolution succeeds");
    assert_eq!(program.modules.len(), 2);
}

#[test]
fn mutually_referencing_modules_terminate() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "b.nr", "export func twice\ncall a::base\n");
    let root = write(dir.path(), "a.nr", "export func base\ncall b::twice\n");

    let program = resolve(&root).expect("resolution succeeds");
    assert_eq!(program.modules.len(), 2);
}

#[test]
fn an_item_the_module_does_not_declare_is_rejected() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "math.nr", "export func sqrt\n");
    let root = write(dir.path(), "main.nr", "call math::cbrt\n");

    match resolve(&root) {
        Err(ModuleError::UndeclaredItem { module, item, .. }) => {
            assert_eq!(module, "math");
            assert_eq!(item, "cbrt");
        }
        other => panic!("expected UndeclaredItem, got {:?}", other.map(|_| ())),
    }
}

#[test]
fn two_modules_may_each_declare_the_same_name() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "other.nr", "export func shared\n");
    let root = write(
        dir.path(),
        "main.nr",
        "export func shared\ncall other::shared\n",
    );

    let program = resolve(&root).expect("each module has a namespace of its own");
    assert_eq!(declared_names(&program), ["shared", "other::shared"]);
    assert_eq!(first_callee(&program).as_deref(), Some("other::shared"));
}

#[test]
fn a_directory_without_a_mod_file_is_not_a_module() {
    let dir = TempDir::new().expect("temp dir");
    std::fs::create_dir_all(dir.path().join("utils")).expect("create directory");
    let root = write(dir.path(), "main.nr", "call utils::read\n");

    match resolve(&root) {
        Err(ModuleError::MissingModFile { name, .. }) => assert_eq!(name, "utils"),
        other => panic!("expected MissingModFile, got {:?}", other.map(|_| ())),
    }
}

#[test]
fn a_deep_path_with_no_module_head_is_rejected() {
    let dir = TempDir::new().expect("temp dir");
    let root = write(dir.path(), "main.nr", "call nope::inner::thing\n");

    match resolve(&root) {
        Err(ModuleError::UnknownModule { head, .. }) => assert_eq!(head, "nope"),
        other => panic!("expected UnknownModule, got {:?}", other.map(|_| ())),
    }
}

#[test]
fn a_leaf_module_has_no_children() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "math.nr", "export func sqrt\n");
    write(dir.path(), "io.nr", "export func read\n");
    // `math` is a leaf file, so `math::io` must not reach `io.nr` beside it.
    let root = write(dir.path(), "main.nr", "call math::io::read\n");

    match resolve(&root) {
        Err(ModuleError::UndeclaredItem { module, item, .. }) => {
            assert_eq!(module, "math");
            assert_eq!(item, "io");
        }
        other => panic!("expected UndeclaredItem, got {:?}", other.map(|_| ())),
    }
}

#[test]
fn a_block_reaches_its_sibling_through_the_enclosing_module() {
    let dir = TempDir::new().expect("temp dir");
    // A block sees its enclosing module's names, and a sibling block is one of them.
    let root = write(
        dir.path(),
        "main.nr",
        "module leaf\n  export func base\nend\nmodule facade\n  export import leaf::{base}\nend\ncall facade::base\n",
    );

    let program = resolve_with_prelude(&root).expect("a sibling block is in scope");
    assert_eq!(first_callee(&program).as_deref(), Some("leaf::base"));
}

#[test]
fn a_block_named_from_another_file_names_the_block() {
    let dir = TempDir::new().expect("temp dir");
    // `leaf` is a block in the root file, so `other.nr` reaches it through the root's
    // path rather than by its bare name, and must be told so rather than offered an enum.
    write(
        dir.path(),
        "other.nr",
        "import leaf::{base}\nexport func f\n",
    );
    let root = write(
        dir.path(),
        "main.nr",
        "module leaf\n  export func base\nend\ncall other::f\n",
    );

    match resolve_with_prelude(&root) {
        Err(ModuleError::UnreachableInlineModule { head, .. }) => assert_eq!(head, "leaf"),
        other => panic!(
            "expected UnreachableInlineModule, got {:?}",
            other.map(|_| ())
        ),
    }
}

#[test]
fn a_private_item_cannot_be_reached_by_a_qualified_path() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "math.nr", "func sqrt\n");
    let root = write(dir.path(), "main.nr", "call math::sqrt\n");

    match resolve(&root) {
        Err(ModuleError::PrivateItem { module, item, .. }) => {
            assert_eq!(module, "math");
            assert_eq!(item, "sqrt");
        }
        other => panic!("expected PrivateItem, got {:?}", other.map(|_| ())),
    }
}

#[test]
fn a_private_item_cannot_be_imported() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "math.nr", "func sqrt\n");
    let root = write(dir.path(), "main.nr", "import math::{sqrt}\n");

    match resolve(&root) {
        Err(ModuleError::PrivateItem { item, .. }) => assert_eq!(item, "sqrt"),
        other => panic!("expected PrivateItem, got {:?}", other.map(|_| ())),
    }
}

#[test]
fn a_private_item_cannot_be_imported_under_an_alias() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "math.nr", "func sqrt\n");
    let root = write(dir.path(), "main.nr", "import math::sqrt as root\n");

    match resolve(&root) {
        Err(ModuleError::PrivateItem { item, .. }) => assert_eq!(item, "sqrt"),
        other => panic!("expected PrivateItem, got {:?}", other.map(|_| ())),
    }
}

#[test]
fn a_private_item_is_still_usable_inside_its_own_module() {
    let dir = TempDir::new().expect("temp dir");
    // `helper` is private, and `math` names itself in the qualifier: a module is never
    // closed to itself.
    write(
        dir.path(),
        "math.nr",
        "func helper\nexport func sqrt\ncall math::helper\n",
    );
    let root = write(dir.path(), "main.nr", "call math::sqrt\n");

    let program = resolve(&root).expect("resolution succeeds");
    assert!(declared_names(&program).contains(&"math::helper".to_string()));
}

#[test]
fn every_item_carries_the_module_it_was_loaded_from() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "math.nr", "export func sqrt\n");
    let root = write(dir.path(), "main.nr", "call math::sqrt\n");

    let program = resolve(&root).expect("resolution succeeds");

    let module_of = |name: &str| {
        program.items.iter().find_map(|item| match item {
            Item::Function(def) if def.name.name == name => Some(def.module),
            _ => None,
        })
    };
    // The root is module 0 and every other file gets its own id, which is what the type
    // checker measures a private field against.
    assert_eq!(module_of("entry"), Some(0));
    assert_eq!(module_of("math::sqrt"), Some(1));
}

#[test]
fn an_inline_block_is_reached_like_any_other_module() {
    let dir = TempDir::new().expect("temp dir");
    let root = write(
        dir.path(),
        "main.nr",
        "module geometry\nexport func area\nend\ncall geometry::area\n",
    );

    let program = resolve(&root).expect("resolution succeeds");

    // The block is a namespace of its own, so its items carry its path.
    assert_eq!(first_callee(&program).as_deref(), Some("geometry::area"));
    assert!(declared_names(&program).contains(&"geometry::area".to_string()));
}

#[test]
fn an_inline_block_item_is_private_to_the_block() {
    let dir = TempDir::new().expect("temp dir");
    // The file declaring the block is still outside it: `export` is the only way in.
    let root = write(
        dir.path(),
        "main.nr",
        "module geometry\nfunc scale\nend\ncall geometry::scale\n",
    );

    match resolve(&root) {
        Err(ModuleError::PrivateItem { item, .. }) => assert_eq!(item, "scale"),
        other => panic!("expected PrivateItem, got {:?}", other.map(|_| ())),
    }
}

#[test]
fn an_inline_block_wins_over_a_same_named_file() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "geometry.nr", "export func area\n");
    let root = write(
        dir.path(),
        "main.nr",
        "module geometry\nexport func inline_area\nend\ncall geometry::inline_area\n",
    );

    let program = resolve(&root).expect("resolution succeeds");

    assert_eq!(
        first_callee(&program).as_deref(),
        Some("geometry::inline_area")
    );
    // The sibling file was never a candidate, so it was never loaded.
    assert!(!declared_names(&program).contains(&"area".to_string()));
}

#[test]
fn inline_blocks_nest() {
    let dir = TempDir::new().expect("temp dir");
    let root = write(
        dir.path(),
        "main.nr",
        "module outer\nexport module inner\nexport func deep\nend\nend\ncall outer::inner::deep\n",
    );

    let program = resolve(&root).expect("resolution succeeds");
    assert_eq!(
        first_callee(&program).as_deref(),
        Some("outer::inner::deep")
    );
}

#[test]
fn two_inline_blocks_may_not_share_a_name() {
    let dir = TempDir::new().expect("temp dir");
    let root = write(
        dir.path(),
        "main.nr",
        "module m\nexport func first\nend\nmodule m\nexport func second\nend\n",
    );

    match resolve(&root) {
        Err(ModuleError::DuplicateInlineModule { name, .. }) => assert_eq!(name, "m"),
        other => panic!(
            "expected DuplicateInlineModule, got {:?}",
            other.map(|_| ())
        ),
    }
}

/// The library's modules are loaded between the root and the rest, but a file module's
/// stamp is still its index in `ResolvedProgram.modules`.
#[test]
fn a_file_module_is_stamped_with_its_index_in_the_module_table() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "math.nr", "export func sqrt\n");
    let root = write(dir.path(), "main.nr", "export func main\ncall math::sqrt\n");

    let program = resolve_with_prelude(&root).expect("resolution succeeds");

    let stamp = program
        .items
        .iter()
        .find_map(|item| match item {
            Item::Function(def) if def.name.name == "math::sqrt" => Some(def.module),
            _ => None,
        })
        .expect("math::sqrt is in the program");
    assert_eq!(program.modules[stamp as usize].path, "math");
}

#[test]
fn a_bare_path_starts_at_the_program_root() {
    let dir = TempDir::new().expect("temp dir");
    // `utils/mod.nr` writes `io::read`: a bare path starts at the root directory, so it is
    // the root's `io.nr`, not the `utils/io.nr` beside the writer.
    write(dir.path(), "io.nr", "export func read\n");
    write(dir.path(), "utils/io.nr", "export func read\n");
    write(
        dir.path(),
        "utils/mod.nr",
        "export func run\ncall io::read\n",
    );
    let root = write(dir.path(), "main.nr", "call utils::run\n");

    let program = resolve(&root).expect("resolution succeeds");
    let run_body = program.items.iter().find_map(|item| match item {
        Item::Function(def) if def.name.name == "utils::run" => Some(def.body.clone()),
        _ => None,
    });
    let callee = run_body.and_then(|body| match body.first() {
        Some(Stmt::Expr(Expr::Call { func, .. })) => match func.as_ref() {
            Expr::Identifier(name) => Some(name.name.clone()),
            _ => None,
        },
        _ => None,
    });
    assert_eq!(callee.as_deref(), Some("io::read"));
}

#[test]
fn a_local_shadows_an_imported_name() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "math.nr", "export func sqrt\n");
    let root = write(
        dir.path(),
        "main.nr",
        "import math::{sqrt}\nlocal sqrt\nbare sqrt\n",
    );

    let program = resolve(&root).expect("resolution succeeds");
    assert_eq!(first_callee(&program).as_deref(), Some("sqrt"));
}

#[test]
fn a_root_name_is_not_in_scope_elsewhere() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "lib.nr", "export func run\nbare secret\n");
    let root = write(dir.path(), "main.nr", "func secret\ncall lib::run\n");

    match resolve(&root) {
        Err(ModuleError::NotInScope { name, .. }) => assert_eq!(name, "secret"),
        other => panic!("expected NotInScope, got {:?}", other.map(|_| ())),
    }
}

#[test]
fn a_private_block_is_closed_to_other_files() {
    let dir = TempDir::new().expect("temp dir");
    write(
        dir.path(),
        "lib.nr",
        "module inner\nexport func deep\nend\n",
    );
    let root = write(dir.path(), "main.nr", "call lib::inner::deep\n");

    match resolve(&root) {
        Err(ModuleError::PrivateItem { item, .. }) => assert_eq!(item, "inner"),
        other => panic!("expected PrivateItem, got {:?}", other.map(|_| ())),
    }
}

#[test]
fn a_block_reaches_its_enclosing_modules_private_items() {
    let dir = TempDir::new().expect("temp dir");
    let root = write(
        dir.path(),
        "main.nr",
        "func helper\nmodule inner\nexport func deep\nbare helper\nend\ncall inner::deep\n",
    );

    let program = resolve(&root).expect("a block is part of the module around it");
    let deep_calls = program.items.iter().any(|item| match item {
        Item::Function(def) if def.name.name == "inner::deep" => def.body.iter().any(|stmt| {
            matches!(stmt, Stmt::Expr(Expr::Call { func, .. })
                if matches!(func.as_ref(), Expr::Identifier(name) if name.name == "helper"))
        }),
        _ => false,
    });
    assert!(deep_calls);
}

#[test]
fn a_root_block_and_a_root_file_may_not_share_a_path() {
    let dir = TempDir::new().expect("temp dir");
    write(dir.path(), "geometry.nr", "export func area\n");
    write(
        dir.path(),
        "other.nr",
        "export func f\ncall geometry::area\n",
    );
    let root = write(
        dir.path(),
        "main.nr",
        "module geometry\nexport func area\nend\ncall other::f\n",
    );

    match resolve(&root) {
        Err(ModuleError::DuplicateModulePath { path, .. }) => assert_eq!(path, "geometry"),
        other => panic!("expected DuplicateModulePath, got {:?}", other.map(|_| ())),
    }
}
