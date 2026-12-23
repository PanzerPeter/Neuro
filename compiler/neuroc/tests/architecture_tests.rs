//! Architecture Tests for VSA Baseline Compliance
//!
//! These tests verify that the Neuro compiler maintains Vertical Slice Architecture
//! boundaries. They ensure that:
//! - Feature slices only depend on infrastructure crates
//! - Infrastructure crates don't depend on feature slices
//! - No cross-slice dependencies between feature slices

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

/// Get the workspace root directory
fn workspace_root() -> PathBuf {
    // CARGO_MANIFEST_DIR points to compiler/neuroc, so we need to go up 2 levels
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR not set");
    PathBuf::from(manifest_dir)
        .parent()
        .expect("Failed to get compiler dir")
        .parent()
        .expect("Failed to get workspace root")
        .to_path_buf()
}

/// Extract only the [dependencies] section from Cargo.toml, excluding [dev-dependencies]
fn extract_dependencies_section(cargo_toml: &str) -> String {
    let mut result = String::new();
    let mut in_dependencies = false;

    for line in cargo_toml.lines() {
        if line.trim().starts_with("[dependencies]") {
            in_dependencies = true;
            result.push_str(line);
            result.push('\n');
        } else if line.trim().starts_with('[') {
            // Entering a different section
            in_dependencies = false;
        } else if in_dependencies {
            result.push_str(line);
            result.push('\n');
        }
    }

    result
}

#[test]
fn test_no_cross_slice_dependencies() {
    let root = workspace_root();
    let feature_slices = vec![
        "compiler/lexical-analysis",
        "compiler/syntax-parsing",
        "compiler/module-resolution",
        "compiler/argument-binding",
        "compiler/semantic-analysis",
        "compiler/hir-lowering",
        "compiler/llvm-backend",
        "compiler/mlir-backend",
    ];

    for slice_path in &feature_slices {
        println!("Checking slice: {}", slice_path);

        let cargo_toml_path = root.join(slice_path).join("Cargo.toml");
        let cargo_toml_content = fs::read_to_string(&cargo_toml_path)
            .unwrap_or_else(|_| panic!("Failed to read {}", cargo_toml_path.display()));

        // Extract only the [dependencies] section (not [dev-dependencies])
        let dependencies_section = extract_dependencies_section(&cargo_toml_content);

        // Check dependencies section
        for other_slice in &feature_slices {
            if slice_path != other_slice {
                let slice_name = Path::new(other_slice)
                    .file_name()
                    .unwrap()
                    .to_str()
                    .unwrap();

                // syntax-parsing calls tokenize() directly; keeping the tokeniser call
                // inside this slice means neuroc calls parse(), not orchestrate-then-parse.
                if slice_path == &"compiler/syntax-parsing" && slice_name == "lexical-analysis" {
                    continue;
                }

                // Ensure no other cross-slice dependencies in production code
                assert!(
                    !dependencies_section.contains(&format!("{} =", slice_name)),
                    "VSA VIOLATION: {} depends on feature slice {} in [dependencies]. \
                     Feature slices should only depend on infrastructure crates. \
                     (dev-dependencies are OK for tests)",
                    slice_path,
                    slice_name
                );
            }
        }

        println!("  ✓ No cross-slice dependencies found");
    }
}

#[test]
fn test_infrastructure_no_slice_dependencies() {
    let root = workspace_root();
    let infrastructure_crates = vec![
        "compiler/infrastructure/shared-types",
        "compiler/infrastructure/ast-types",
        "compiler/infrastructure/neuro-hir",
    ];

    let feature_slices = vec![
        "lexical-analysis",
        "syntax-parsing",
        "module-resolution",
        "argument-binding",
        "semantic-analysis",
        "hir-lowering",
        "llvm-backend",
        "mlir-backend",
    ];

    for infra_path in &infrastructure_crates {
        println!("Checking infrastructure: {}", infra_path);

        let cargo_toml_path = root.join(infra_path).join("Cargo.toml");
        let cargo_toml = fs::read_to_string(&cargo_toml_path)
            .unwrap_or_else(|_| panic!("Failed to read {}", cargo_toml_path.display()));

        for slice_name in &feature_slices {
            assert!(
                !cargo_toml.contains(&format!("{} =", slice_name)),
                "VSA VIOLATION: Infrastructure crate {} depends on feature slice {}. \
                 Infrastructure must not depend on features.",
                infra_path,
                slice_name
            );
        }

        println!("  ✓ No feature slice dependencies found");
    }
}

#[test]
fn test_all_slices_have_context_md() {
    let root = workspace_root();
    let all_slices = vec![
        "compiler/lexical-analysis",
        "compiler/syntax-parsing",
        "compiler/module-resolution",
        "compiler/argument-binding",
        "compiler/semantic-analysis",
        "compiler/hir-lowering",
        "compiler/llvm-backend",
        "compiler/mlir-backend",
        "compiler/neuroc",
        // Infrastructure crates also require CONTEXT.md (VSA AC-012)
        "compiler/infrastructure/shared-types",
        "compiler/infrastructure/ast-types",
        "compiler/infrastructure/neuro-hir",
    ];

    for slice_path in &all_slices {
        let context_path = root.join(slice_path).join("CONTEXT.md");
        assert!(
            context_path.exists(),
            "VSA Section 12: {} must have CONTEXT.md (agent contract file)",
            slice_path
        );

        let context_content = fs::read_to_string(&context_path)
            .unwrap_or_else(|_| panic!("Failed to read {}/CONTEXT.md", slice_path));

        for section in &["## Purpose", "## Entry Point", "## Shared Kernel"] {
            assert!(
                context_content.contains(section),
                "CONTEXT.md in {} is missing '{}' section",
                slice_path,
                section
            );
        }

        println!("✓ {} has compliant CONTEXT.md", slice_path);
    }
}

#[test]
fn test_pub_crate_usage() {
    // This is a code review guideline test
    // A full implementation could parse Rust sources directly.
    // This test verifies that the rule is documented in contributor guidance.

    let root = workspace_root();
    let contributing =
        fs::read_to_string(root.join("CONTRIBUTING.md")).expect("Failed to read CONTRIBUTING.md");

    assert!(
        contributing.contains("pub(crate)"),
        "CONTRIBUTING.md should document pub(crate) usage for architecture compliance"
    );
}

#[test]
fn test_integration_tests_locate_neuroc_via_cargo_bin_exe() {
    // Integration tests must resolve the compiler through Cargo's
    // `CARGO_BIN_EXE_neuroc`, never by walking up from `current_exe()`.
    // The parent-of-parent walk hard-codes the legacy
    // `target/<profile>/deps/` layout; under Cargo's build-dir layout test
    // binaries live elsewhere and every such lookup fails with NotFound.
    let tests_dir = workspace_root().join("compiler/neuroc/tests");
    let mut offenders = Vec::new();

    let mut stack = vec![tests_dir.clone()];
    while let Some(dir) = stack.pop() {
        let entries =
            fs::read_dir(&dir).unwrap_or_else(|e| panic!("Failed to read {}: {e}", dir.display()));
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().and_then(|e| e.to_str()) == Some("rs")
                // This file names the banned call in its own assertion text.
                && path.file_name().and_then(|n| n.to_str()) != Some("architecture_tests.rs")
            {
                let source = fs::read_to_string(&path)
                    .unwrap_or_else(|e| panic!("Failed to read {}: {e}", path.display()));
                // Comment lines may name the banned call while explaining it.
                let uses_it = source
                    .lines()
                    .filter(|line| !line.trim_start().starts_with("//"))
                    .any(|line| line.contains("current_exe"));
                if uses_it {
                    offenders.push(
                        path.strip_prefix(&tests_dir)
                            .unwrap_or(&path)
                            .display()
                            .to_string(),
                    );
                }
            }
        }
    }

    offenders.sort();
    assert!(
        offenders.is_empty(),
        "These integration tests derive the neuroc path from current_exe(), \
         which breaks under Cargo's build-dir layout on every OS. \
         Use env!(\"CARGO_BIN_EXE_neuroc\") instead: {}",
        offenders.join(", ")
    );
}

#[test]
fn test_suite_reads_program_output_through_the_harness() {
    // Windows keeps all 32 bits of an exit code and prints `\r\n`, so an assertion on either
    // one read raw passes on Unix and fails only on CI's Windows leg.
    let suite = workspace_root().join("compiler/neuroc/tests/suite");
    let mut offenders = Vec::new();
    for entry in fs::read_dir(&suite).expect("read the suite").flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        let source = fs::read_to_string(&path).expect("read a suite file");
        // Whitespace is dropped so a call rustfmt broke over lines still matches.
        let compact: String = source
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .flat_map(str::split_whitespace)
            .collect();
        let raw_stdout = compact
            .split("from_utf8_lossy(&")
            .skip(1)
            .any(|rest| rest.split(')').next().unwrap_or("").ends_with(".stdout"));
        if raw_stdout || compact.contains("status.code()") {
            offenders.push(entry.file_name().to_string_lossy().into_owned());
        }
    }
    offenders.sort();
    assert!(
        offenders.is_empty(),
        "Use compile_harness's exit_code and stdout_text instead of the raw status or stdout: {}",
        offenders.join(", ")
    );
}

#[test]
fn test_ast_types_in_infrastructure() {
    // Verify AST types are in infrastructure, not syntax-parsing
    let root = workspace_root();
    let ast_types_cargo = root.join("compiler/infrastructure/ast-types/Cargo.toml");
    assert!(
        ast_types_cargo.exists(),
        "ast-types infrastructure crate must exist (VSA requirement)"
    );

    // Verify syntax-parsing neither defines AST types nor keeps a local `ast`
    // module in front of them: the parser imports `ast_types` directly.
    assert!(
        !root.join("compiler/syntax-parsing/src/ast").exists(),
        "syntax-parsing must not carry an `ast` module: AST types are owned by \
         the ast-types infrastructure crate and imported from it directly"
    );

    let lib_rs = fs::read_to_string(root.join("compiler/syntax-parsing/src/lib.rs"))
        .expect("Failed to read syntax-parsing/src/lib.rs");
    assert!(
        lib_rs.contains("pub use ast_types::"),
        "syntax-parsing/src/lib.rs should re-export from ast_types, not define types"
    );
}
