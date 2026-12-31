# Changelog

Changes to the Neuro VS Code extension. Grammar updates that follow a language change are
listed in the [Neuro changelog](https://github.com/PanzerPeter/Neuro/blob/main/CHANGELOG.md).

## 2.1.1

- `grad(...)` highlights as a builtin function.
- A `grad` snippet inserts `val (loss, g) = grad(...)`.

## 2.1.0

### Added

- Open files are checked again when the `neuroc` binary is replaced or `neuro.compilerPath` changes, so
  errors from an older compiler no longer stay on screen after an upgrade.
- Each diagnostic names the compiler version that reported it, such as `neuroc 6.9.0`.

### Fixed

- A file of a directory module that imports from the program's root (`import model` in `optim/mod.nr`) no
  longer reports a module error. It is checked through the program's `main.nr`.
- An error with no source location was dropped when the same check also printed a warning.
- The compiler's own library sources no longer show errors about reserved builtins.

## 2.0.2

- `@checkpoint` is suggested after `@`.

## 2.0.1

### Changed

- A string literal inside an interpolation hole highlights as a nested string, holes included, and
  `StepBy` highlights as a prelude type.

## 2.0.0

### Changed

- Renamed to `neuro-language-toolkit`, shown as **Neuro Language Toolkit**. The extension id is now
  `NeuroLang.neuro-language-toolkit`, so uninstall `NeuroLang.neuro-language-support` before installing.

## 1.4.0

### Added

- Diagnostics from `neuroc check` when a `.nr` file is opened or saved, in the editor and the
  Problems panel. Errors in imported modules appear in those files, and a use-after-move error
  links to where the value was moved.
- Outline, breadcrumbs and Go to Symbol for functions, structs, enums, traits, impl blocks, type
  aliases, constants and inline modules.
- Completion for keywords, types, traits, builtins, prelude constants and attribute names.
- Snippets for common declarations and control flow.
- Commands to run, test and check the active file, with a Run lens above `main`, a Run tests lens
  above the first `@test`, and buttons in the editor title bar.
- A `$neuroc` problem matcher for user tasks.
- Settings: `neuro.compilerPath`, `neuro.checkOnSave`, `neuro.runArgs`, `neuro.testArgs`.
- A file icon for `.nr` files and a Marketplace icon.

### Changed

- The README is written for the Marketplace page, with links that work outside the repository.
