# Editor Support

The VS Code extension for `.nr` files ships in the repository under [`neuro-language-toolkit/`](../../neuro-language-toolkit/). Its [README](../../neuro-language-toolkit/README.md) lists what it does, its commands and its settings. There is no Language Server yet; it is on the [Quick Roadmap](../../README.md#quick-roadmap).

## VS Code

The extension highlights `.nr` files, shows `neuroc check` errors and warnings on save, fills the Outline view, completes keywords, types and attribute names, ships snippets, and runs or tests the active file. Comment, bracket and auto-closing behavior come from `language-configuration.json`. Diagnostics and the run and test commands need `neuroc` on `PATH` or in the `neuro.compilerPath` setting. The extension is listed in the Extensions view as **Neuro Language Toolkit** (publisher `NeuroLang`, id `NeuroLang.neuro-language-toolkit`). No build or packaging step is needed: open the Extensions view, search for `NeuroLang.neuro-language-toolkit`, and make sure it is installed and enabled.

Run `Developer: Reload Window` after a grammar change. Editors that are already open do not pick up a new grammar on their own.

## Working on the grammar

The grammar is `neuro-language-toolkit/syntaxes/neuro.tmLanguage.json`, and it has no structural link to the lexer. `compiler/lexical-analysis/tests/tmlanguage_sync.rs` is that link. It checks four things:

- every keyword the lexer tokenizes appears in the grammar;
- the grammar's `#keywords` rule lists only words the lexer tokenizes;
- the declaration rules come before `#keywords` in the top-level `patterns` array, because TextMate resolves a tie between two rules at the same offset by position;
- the attribute names completion offers are the ones the type checker accepts.

Run it with `cargo test -p lexical-analysis --test tmlanguage_sync`. The test does not cover string bodies, escapes, interpolation holes, number shapes, `#types` or `#constants`, so change those by hand. To see the scopes the grammar assigns to a file, install `vscode-textmate` and `vscode-oniguruma` outside the repository, then run `node tools/tmlanguage_scopes.mjs <file.nr>` from that directory.

## Working on the extension

`neuro-language-toolkit/extension.js` is plain CommonJS with no dependencies, so there is no build step: open the folder in VS Code and press `F5` to start an Extension Development Host. It has three parts:

- diagnostics, which run `neuroc check` and read its rendered output (`error:` or `warning[...]:`, then ` --> file:line:col`, then the caret line) back into editor diagnostics. A change to that layout in `compiler/neuroc/src/diagnostics.rs` must be matched in `parseDiagnostics`. The compiler's binary is watched, and replacing it checks the open files again;
- the outline, a line scanner over declarations and braces that skips strings, chars and nested block comments;
- completion, which reads its keyword, type and builtin lists from the grammar, so it follows the grammar without edits. Attribute names are a list of their own, and `tmlanguage_sync.rs` fails when it differs from `IMPLEMENTED_ATTRIBUTES` in `semantic-analysis`.

Run `node --test neuro-language-toolkit/test/extension.test.js` after changing `extension.js`. It needs only Node, and CI runs it too. Package with `npx @vscode/vsce package` from the extension folder.

## Other editors

The grammar is a TextMate grammar in JSON form, with scope name `source.neuro`. Any tool that loads TextMate grammars can use it, together with `language-configuration.json` for comments and brackets. Consult your editor's documentation for how to register a language from a grammar file.

## See also

- [Troubleshooting](troubleshooting.md#vscode-syntax-highlighting-not-working)
- [Lexical analysis](../compiler/components/lexical-analysis.md)
