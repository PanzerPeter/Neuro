# module-resolution

## Purpose
Expand a root `.nr` file into the single item list its program is built from: load every module a path reaches (file, directory, or inline `module { }` block), resolve each name against the scope it is written in, enforce what each module exports, and rewrite every reference to the canonical name of the declaration it reaches.

## Entry Point
- Type: Library function, `resolve_program`
- Input: `root: &Path`, a `&ParseModule` (`dyn Fn(&str, &str) -> Result<Vec<Item>, String>`) parser supplied by the caller (called with a module's source and the path that names it in a diagnostic), and `library: StandardLibrary`: each `std::<name>` module already parsed (`StdModule`), the `std::prelude` variants every module may write bare (`PreludeVariant`), and the prelude traits a `@no_prelude` file keeps
- Output: `Result<ResolvedProgram, ModuleError>`: `items: Vec<ast_types::Item>`, the standard library's first, each stamped with the module it came from and named canonically, and one `ResolvedModule` per module loaded from a file (its path, file and, for an inline block, the id of the module it is written in), indexed by module id

## Shared Kernel
- ast-types: the `Item` / `Stmt` / `Expr` / `Type` tree this slice walks and rewrites
- shared-types: `Identifier`, `Span` on the nodes it rebuilds
- thiserror: `ModuleError` derivation

## Notes
Reads `.nr` files from disk; writes nothing. Spans are never touched: each file is parsed at its own
base in one offset space.

### Structure
- **The parser is injected**, so this slice depends on no feature slice. Its error text arrives
  already rendered, and `ModuleError::Parse` displays it as it is.
- **One walk, two passes.** `walk.rs` visits every place a qualified or imported name can be
  written and tracks locals. Discovery and rewriting are the same traversal with different
  callbacks, so a new position cannot be handled by one and forgotten by the other.
- **The qualifier rides inside `Identifier::name`** (`a::b` plus member `c`); no AST node grew. A
  cross-module struct literal parses as an enum struct variant and is rewritten here.
- **A leading byte order mark is skipped where the file is read** (`loader.rs`). Stripping it in the lexer would shift every span by three bytes.

### Names and paths
- **Canonical names carry the module downstream.** A declaration in a non-root module becomes
  `path::Name`; the root's keep their bare names. Later stages see one list of distinct names and
  know nothing about modules. Only derived `Debug` undoes the path.
- **A module's path is where its file sits under the root directory**, whichever module reached it
  first. A file above the root keeps one `..` segment per level. Two modules with one path are
  `DuplicateModulePath`.
- **Bare-name lookup order:** a local, the module's imports and declarations, the same for each
  enclosing module of a block, then the prelude's variants. A name nothing declares is left for
  the type checker, which knows the builtins. If the root happens to declare it, using it from
  another module is `NotInScope`, since the root's bare name would otherwise match.
- **A path's head is looked up the same way, then starts at the program's root directory**, not
  the writing file's; `./` and `../` are relative to the file. An unknown head in two segments is
  a type the checker owns (`Vec::new`). In three or more it is `UnknownModule`.
- **`loss::Grad` in a type** names a struct the compiler declares under a `@grad` function, so the path
  resolves through the function (or `Type::method`) and the last segment is left for the checker.

### Modules
- **Discovery is reference-driven.** Globbing a directory would pull every unrelated program in
  `examples/` into one build. Each `{...}` entry of an import extends the chain, since a listed
  name may be a child module.
- **A leaf module has no children.** Only a directory with a `mod.nr` opens a level, and one named
  in a path without it is an error.
- **An inline block is an ordinary graph module with a parent.** It sees every enclosing module's
  names, private ones included; the reverse does not hold. Without `export module` it is reachable
  only from inside its declaring module. It holds no file children and wins over a same-named file.
- **The standard library is a set of graph modules under `std`**, embedded and parsed by the
  driver. A `std` head resolves there before the file system, so a `std.nr` beside the program is
  never loaded through it. These modules are not reported as `ResolvedModule`s.

### Visibility and imports
- **Item visibility is settled in one `check_visible`**, since no later pass knows both modules.
  Only the item is gated: `mod::Type::member` checks `Type`. Field visibility needs the receiver's
  type, so the checker settles it from the `ModuleId` stamped here.
- **An import binds names; it does not gate them.** A module may not bind one name twice, nor
  import a name it declares (`ImportShadowsDeclaration`).
- **`export import` records where the declaration really lives**, so a chain lands in one step.
  Only an item can be re-exported. Re-exports settle to a fixpoint before import scopes are built,
  and errors are held until the tables stop growing.
- **A variant import is what is left when nothing named a module**, and only if an enum of that
  name is in scope. Otherwise it is `UnknownImportHead`, or `UnreachableInlineModule` for a block
  out of scope.

### The prelude
- **It is the weakest binding**, consulted after every scope from the module outward.
- **Its names stay bare**, because later stages know them by name. A root declaration of one takes
  the root file's stem instead (`main::Result`), so the two coexist. So does a root function named like
  one the compiler provides (`BUILTIN_FUNCTIONS`), which every other module still reaches bare.
- **An `@intrinsic` declaration is a name with nothing behind it.** `load_std` registers it so
  paths, imports and `@no_prelude` treat it like any other, then drops the item. A program's own
  `@intrinsic` reaches the checker, which rejects it.
- **`@no_prelude` marks a file**, its inline blocks included, and leaves only the driver's
  `language_items`. The declarations are still in the program, so `reject_opted_out` must refuse a
  bare prelude name there, or the type checker would find it.
- **`Tensor`'s syntax carries no name**, so the walk offers a synthetic one for each `Type::Tensor`,
  which is what lets `@no_prelude` take it away. Written through a path or an alias it parses as
  `Type::Generic` and is rebuilt here, a bare name becoming the splice `[..S]` and a one-name slice
  the extent `[N]`. In a constructor (`T::<f32, [2]>::zeros()`) the callee names `Tensor`, so the
  synthetic name is skipped.

### Rewrites that need canonical names
- **Ambiguous patterns.** A bare `None` is a binding until a scope says otherwise. `Name { .. }` is
  an enum pattern when `Name` is a variant and a `Pattern::Struct` otherwise. `module_struct` reads
  `geo::Pt { .. }` as a struct when `geo` is a module.
- **Trait defaults across modules** (`defaults.rs`). The body was resolved in the trait's module,
  so the copy's `MethodDef.module` is the trait's, for field visibility. `rename.rs` renames a
  default's own type parameters that clash with the impl's to `T'`, which no source can write.
- **`inherit_assoc_types`** fills `ImplDef.inherited_assoc` from the type's supertrait impls, by the
  same rule as the checker's `visible_assoc`. With no matching impl, or several, nothing is
  inherited and the checker reports it.
- **`number_trait_arg_impls`** renames the methods of a second impl of one trait for one type
  (`impl Add<&M> for M`) to `add#2`, since later stages key a method by type and name. A
  comparison the parser derived from the required method is renamed with it. Impls without trait
  arguments keep their names, so a true duplicate still collides.
