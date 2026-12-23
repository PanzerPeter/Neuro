// End-to-end compile-and-run harness for the neuroc integration suite.
// Owns CompileTest: writes a .nr source to a temp dir, drives `neuroc`, and returns
// the compiler output or the linked binary's exit status for assertion.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Output};
use tempfile::TempDir;

/// Path to the `neuroc` binary Cargo built for this test run.
///
/// Cargo sets `CARGO_BIN_EXE_neuroc` for integration tests in the `neuroc`
/// package; it is absolute and already carries the platform executable
/// suffix. Do not derive it from `current_exe()`. That assumes the legacy
/// `target/<profile>/deps/` layout and breaks under Cargo's build-dir layout.
pub fn neuroc_path() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_neuroc"))
}

/// The `libasan` to preload for a leak check, on a machine with one.
pub fn libasan_path() -> Option<PathBuf> {
    if !cfg!(target_os = "linux") {
        return None;
    }
    let output = Command::new("gcc")
        .arg("-print-file-name=libasan.so")
        .output()
        .ok()?;
    let path = PathBuf::from(String::from_utf8_lossy(&output.stdout).trim());
    path.is_absolute().then_some(path)
}

/// A program's exit code as Unix reports it: the low 8 bits. Windows keeps all 32, so a
/// `main` returning 300 would exit 300 there and 44 elsewhere. A negative code is a Windows
/// crash status and stays as it is; a Unix signal is `None`.
pub fn exit_code(status: ExitStatus) -> Option<i32> {
    status
        .code()
        .map(|code| if code < 0 { code } else { code & 0xff })
}

/// What a program printed, with the `\r\n` the Windows CRT writes for `\n` undone.
pub fn stdout_text(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).replace("\r\n", "\n")
}

/// Helper struct for running end-to-end compilation tests
pub struct CompileTest {
    temp_dir: TempDir,
}

impl CompileTest {
    pub fn new() -> Self {
        Self {
            temp_dir: TempDir::new().expect("Failed to create temp directory"),
        }
    }

    /// Write source code to a temporary .nr file and return its path.
    ///
    /// `filename` may carry directories (`utils/mod.nr`) so a multi-file program can be
    /// laid out the way module resolution expects to find it.
    pub fn write_source(&self, filename: &str, source: &str) -> PathBuf {
        let source_path = self.temp_dir.path().join(filename);
        if let Some(parent) = source_path.parent() {
            fs::create_dir_all(parent).expect("Failed to create source directory");
        }
        fs::write(&source_path, source).expect("Failed to write source file");
        source_path
    }

    /// Compile and run `source`, and return its exit code after failing the test on any
    /// memory error or leak the program shows under AddressSanitizer. Where no `libasan`
    /// can be preloaded, or the leak check cannot attach, the run counts as clean.
    pub fn run_leak_checked(&self, filename: &str, source: &str) -> i32 {
        let path = self.write_source(filename, source);
        let exe = self.compile(&path).expect("compile failed");
        let exit = self.run_executable(&exe).expect("run failed");
        let Some(asan) = libasan_path() else {
            return exit;
        };
        let output = Command::new(&exe)
            .env("LD_PRELOAD", asan)
            .env("ASAN_OPTIONS", "detect_leaks=1")
            .output()
            .expect("run under the leak check");
        let stderr = String::from_utf8_lossy(&output.stderr);
        if !stderr.contains("LeakSanitizer has encountered a fatal error") {
            assert!(!stderr.contains("ERROR: "), "{filename}: {stderr}");
        }
        exit
    }

    /// Compile a source file and return the path to the executable
    pub fn compile(&self, source_path: &PathBuf) -> Result<PathBuf, String> {
        let output_path = source_path.with_extension(if cfg!(target_os = "windows") {
            "exe"
        } else {
            ""
        });

        // Run the compiler
        let output = Command::new(neuroc_path())
            .arg("compile")
            .arg(source_path)
            .arg("-o")
            .arg(&output_path)
            .output()
            .expect("Failed to execute neuroc");

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let stdout = String::from_utf8_lossy(&output.stdout);
            return Err(format!(
                "Compilation failed:\nstdout: {}\nstderr: {}",
                stdout, stderr
            ));
        }

        Ok(output_path)
    }

    /// Run an executable and return its exit code
    pub fn run_executable(&self, exe_path: &PathBuf) -> Result<i32, String> {
        let output = Command::new(exe_path)
            .output()
            .map_err(|e| format!("Failed to execute {}: {}", exe_path.display(), e))?;

        Ok(exit_code(output.status).unwrap_or(-1))
    }

    /// Type-check a program without generating code, returning the diagnostics on failure.
    ///
    /// This is `neuroc check`, the front-end-only path. Use it for a test whose subject is
    /// what the type checker accepts or rejects: it skips LLVM entirely, so it neither
    /// needs a linker nor reports a backend error as if it were a type error.
    pub fn check(&self, filename: &str, source: &str) -> Result<(), String> {
        let (accepted, printed) = self.check_output(filename, source);
        if accepted { Ok(()) } else { Err(printed) }
    }

    /// `neuroc check`: whether the program was accepted, and everything it printed, which
    /// on an accepted program is where a warning would be.
    fn check_output(&self, filename: &str, source: &str) -> (bool, String) {
        let source_path = self.write_source(filename, source);
        let output = Command::new(neuroc_path())
            .arg("check")
            .arg(&source_path)
            .output()
            .expect("Failed to execute neuroc");

        let printed = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        (output.status.success(), printed)
    }

    /// Compile and run a program, returning its exit code
    pub fn compile_and_run(&self, filename: &str, source: &str) -> Result<i32, String> {
        let source_path = self.write_source(filename, source);
        let exe_path = self.compile(&source_path)?;
        self.run_executable(&exe_path)
    }
}

/// Compile and run `source`, failing the test unless it does both.
pub fn run(name: &str, source: &str) -> i32 {
    CompileTest::new()
        .compile_and_run(name, source)
        .unwrap_or_else(|e| panic!("{name} should compile and run: {e}"))
}

/// Lay out a multi-file program, compile it from `root`, and run it.
pub fn run_program(files: &[(&str, &str)], root: &str) -> Result<i32, String> {
    let test = CompileTest::new();
    let mut root_path = None;
    for (path, source) in files {
        let written = test.write_source(path, source);
        if *path == root {
            root_path = Some(written);
        }
    }
    let root_path = root_path.ok_or_else(|| format!("{} is not among the written files", root))?;
    let exe = test.compile(&root_path)?;
    test.run_executable(&exe)
}

/// Compile and run `source`, asserting its exit code.
pub fn assert_exit(name: &str, source: &str, expected: i32) {
    assert_eq!(
        run(name, source),
        expected,
        "{name} returned the wrong value"
    );
}

/// [`assert_exit`] for a test whose program is its only input: the failure shows the source.
pub fn run_expecting(source: &str, expected: i32) {
    assert_eq!(
        run("test.nr", source),
        expected,
        "unexpected exit code for program:\n{source}"
    );
}

/// Compile and run `source`, returning what it printed with line endings normalized.
pub fn stdout_of(name: &str, source: &str) -> String {
    let test = CompileTest::new();
    let exe = test
        .compile(&test.write_source(name, source))
        .unwrap_or_else(|e| panic!("{name} should compile: {e}"));
    let output = Command::new(&exe).output().expect("run executable");
    stdout_text(&output)
}

/// Type-check `source`, reporting whether it was accepted and what `neuroc` printed.
pub fn check_source(source: &str) -> (bool, String) {
    CompileTest::new().check_output("test.nr", source)
}

/// The diagnostics of a program `neuroc check` must refuse.
pub fn rejected(name: &str, source: &str) -> String {
    CompileTest::new()
        .check(name, source)
        .expect_err(&format!("{name} should be rejected"))
}

/// The diagnostics of a program `neuroc compile` must refuse, for a rejection that only the
/// full pipeline reaches.
pub fn compile_rejected(name: &str, source: &str) -> String {
    let test = CompileTest::new();
    test.compile(&test.write_source(name, source))
        .expect_err(&format!("{name} should be rejected"))
}

/// Assert `neuroc check` refuses `source` with a diagnostic containing `expected`.
pub fn assert_check_error(name: &str, source: &str, expected: &str) {
    let text = rejected(name, source);
    assert!(
        text.contains(expected),
        "expected a diagnostic containing {expected:?}, got: {text}"
    );
}

/// Compile `source` at `-O{optimization}` into Cargo's test scratch directory, which outlives
/// the call, so a test can run the binary as often as it needs. `tag` names the source and
/// the binary, so it must be unique across the suite: the directory is shared.
pub fn compile_tagged(source: &str, tag: &str, optimization: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let src = dir.join(format!("neuro_{tag}.nr"));
    let exe = dir.join(format!("neuro_{tag}"));
    fs::write(&src, source).expect("write source");

    let output = Command::new(neuroc_path())
        .arg("compile")
        .arg(&src)
        .args(["-O", optimization, "-o"])
        .arg(&exe)
        .output()
        .expect("run neuroc");
    assert!(
        output.status.success(),
        "compile at -O{optimization} failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    exe
}
