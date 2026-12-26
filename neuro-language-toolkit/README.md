# Neuro Language Toolkit

VS Code support for [Neuro](https://github.com/PanzerPeter/Neuro), a compiled language for
machine learning with tensors, automatic differentiation and GPU kernels in its type system.
The extension works on `.nr` files.

## Features

- **Syntax highlighting** for the whole language: string interpolation holes and format specs,
  tensor shapes with named and dynamic extents, attributes, lifetimes, labels, and numeric literal
  suffixes. A test in the compiler keeps the grammar's keyword list in step with the lexer.
- **Compiler diagnostics.** Saving or opening a file runs `neuroc check` and puts its errors and
  warnings in the editor and the Problems panel. Errors in imported modules appear in those files.
  A use-after-move error links to the line where the value was moved. Each diagnostic names the
  compiler version it came from, and open files are checked again when `neuroc` is replaced.
- **Outline.** Functions, structs, enums, traits, impl blocks, type aliases, constants and inline
  modules show up in the Outline view, in breadcrumbs, and in Go to Symbol (`Ctrl+Shift+O`).
  Methods appear under their `impl` or `trait`.
- **Completion** for keywords, primitive and standard library types, traits, builtins such as
  `println`, the prelude's `Some`/`None`/`Ok`/`Err`, and attribute names after `@`.
- **Snippets** for common declarations and control flow: `main`, `func`, `struct`, `enum`,
  `trait`, `impl`, `implfor`, `for`, `forin`, `match`, `matchopt`, `matchres`, `test`, and more.
- **Run and test.** A **Run** lens above `main` and a **Run tests in file** lens above the first
  `@test` function. The same commands are on the editor title bar's run menu and in the Command
  Palette. Output goes to the terminal, and compile errors go to the Problems panel.
- Comment toggling, bracket matching, auto-closing pairs, and `// region` folding markers.

## Requirements

Highlighting, the outline, completion and snippets work on their own. Diagnostics and the run and
test commands need the `neuroc` compiler. On x86-64 Linux, download the prebuilt binary; elsewhere, build
it from source. The
[installation guide](https://github.com/PanzerPeter/Neuro/blob/main/docs/getting-started/installation.md)
covers both. Then put `neuroc` on your `PATH` or set `neuro.compilerPath`.

Errors and warnings come from that compiler, not from the extension. If the editor rejects something
the current Neuro documentation allows, look at the version shown beside the error and update `neuroc`.

## Commands

| Command | Default key | What it does |
| --- | --- | --- |
| Neuro: Run File | `Ctrl+F5` | `neuroc run` on the active file |
| Neuro: Run Tests in File | | `neuroc test` on the active file |
| Neuro: Check File | | `neuroc check` on the active file |

The run and test commands save the file first and run from the workspace folder, so a program
that opens files by relative path finds them where the project keeps them.

For your own `tasks.json`, use the `$neuroc` problem matcher to send compile errors to the
Problems panel.

## Settings

| Setting | Default | Description |
| --- | --- | --- |
| `neuro.compilerPath` | `neuroc` | Path to the compiler |
| `neuro.checkOnSave` | `true` | Run `neuroc check` when a file is opened or saved |
| `neuro.runArgs` | `[]` | Extra options for Run File, such as `["-O2"]` |
| `neuro.testArgs` | `[]` | Extra options for Run Tests in File |

In an untrusted workspace the extension never starts the compiler. Highlighting, snippets, the
outline and completion still work.

## Limitations

There is no language server yet; it is planned in the
[roadmap](https://github.com/PanzerPeter/Neuro#quick-roadmap). Until it ships:

- diagnostics refresh on save, not while you type;
- completion does not know your own types or their members (VS Code's word-based suggestions
  fill some of that gap);
- there is no go to definition, hover, rename or formatting.

## Contributing and issues

The extension is developed in the
[`neuro-language-toolkit/`](https://github.com/PanzerPeter/Neuro/tree/main/neuro-language-toolkit)
folder of the Neuro repository. The
[editor support guide](https://github.com/PanzerPeter/Neuro/blob/main/docs/guides/editor-support.md)
explains how to work on the grammar and the extension. Report problems on the
[issue tracker](https://github.com/PanzerPeter/Neuro/issues).

## License

[Neuro Shared Source License](LICENSE).
