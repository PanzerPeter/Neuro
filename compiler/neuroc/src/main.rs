use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use llvm_backend::OptimizationLevelSetting;
use shared_types::SourceMap;
use std::cell::RefCell;
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{self, Command};

/// The entry point every compiled executable must define.
const MAIN_FUNCTION: &str = "main";

/// The attribute that makes a function a test for `neuroc test`.
const TEST_ATTRIBUTE: &str = "test";

/// The chip `@gpu` kernels are compiled for unless `--gpu-arch` names another. NVIDIA
/// kernels ship as PTX, which the CUDA driver compiles for the GPU it finds, so the floor
/// is what matters: every GPU at or above it runs them, and element-wise arithmetic needs
/// nothing newer. An AMD code object has no such floor, so AMD has no default chip.
const DEFAULT_GPU_CHIP: &str = "sm_60";

/// The GPU a build targets: the vendor whose runtime is linked and whose dialect the
/// kernels lower through, and the chip that fixes their ISA.
#[derive(Clone)]
struct GpuArch {
    vendor: llvm_backend::GpuVendor,
    chip: String,
}

impl Default for GpuArch {
    fn default() -> Self {
        Self {
            vendor: llvm_backend::GpuVendor::Nvidia,
            chip: DEFAULT_GPU_CHIP.to_string(),
        }
    }
}

/// The vendor is read off the chip name, the way clang's `--offload-arch` reads it. The
/// rest of the name is checked by `mlir-backend`, which splices it into a pass pipeline.
fn parse_gpu_arch(chip: &str) -> Result<GpuArch, String> {
    let vendor = if chip.starts_with("sm_") {
        llvm_backend::GpuVendor::Nvidia
    } else if chip.starts_with("gfx") {
        llvm_backend::GpuVendor::Amd
    } else {
        return Err(format!(
            "expected an NVIDIA `sm_NN` or an AMD `gfxNNN` chip, such as `sm_80` or `gfx90a`, found `{chip}`"
        ));
    };
    Ok(GpuArch {
        vendor,
        chip: chip.to_string(),
    })
}

/// What a build targets: the GPU and the CPU.
#[derive(Clone, Default)]
struct Target {
    gpu: GpuArch,
    cpu: llvm_backend::TargetCpu,
}

/// What the GPU runtime needs from the platform: `dlopen`, which only glibc 2.34 and
/// later keep in libc itself.
const GPU_RUNTIME_LIBS: &[&str] = &["-ldl"];

mod diagnostics;
mod gpu_bodies;
mod link;
mod std_library;
use diagnostics::{
    render_diagnostic, render_labeled, render_parse_error, report_lowering_error,
    report_type_errors,
};
use gpu_bodies::{gpu_functions, tensor_bodies};
use link::link_object_to_executable;

#[derive(Parser)]
#[command(name = "neuroc")]
#[command(about = "Neuro Programming Language Compiler", long_about = None)]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

/// What `compile` writes to the output path.
///
/// `Obj` stops the pipeline one step before the linker so the object can be linked by
/// something other than a C runtime startup: a shared library a foreign consumer loads,
/// which is what the DLPack differential harness needs to reach a tensor-returning
/// function. It therefore carries no entry-point requirement: a library has no `main`.
///
/// `LlvmIr` stops one step earlier still, at the textual module, for a consumer that
/// rewrites the IR before it becomes machine code. It carries no entry-point requirement
/// for the same reason `Obj` does not.
#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum EmitKind {
    /// A native executable, linked through the platform C compiler
    Exe,
    /// An unlinked object file
    Obj,
    /// Textual LLVM IR
    LlvmIr,
}

/// The flags every command that builds a binary takes.
#[derive(Args)]
struct BuildArgs {
    /// Optimization level (0-3). 0 is a debug build: integer overflow panics. 1-3 are release builds: overflow wraps. Use 2 for speed
    #[arg(short = 'O', long, default_value_t = 0, value_parser = clap::value_parser!(u8).range(0..=3))]
    optimization: u8,

    /// GPU chip for `@gpu` kernels and device tensors: an NVIDIA `sm_NN` (default `sm_60`) or an AMD `gfxNNN`, which builds for HIP and needs ROCm
    #[arg(long, value_name = "CHIP", value_parser = parse_gpu_arch)]
    gpu_arch: Option<GpuArch>,

    /// CPU for host code: `generic`, `native` (this machine's), or a CPU LLVM names, such as `x86-64-v4` or `znver4`. x86-64 builds default to `x86-64-v3`, and the binary refuses to start on a CPU without its features
    #[arg(long, value_name = "CPU", value_parser = llvm_backend::TargetCpu::parse)]
    target_cpu: Option<llvm_backend::TargetCpu>,
}

impl BuildArgs {
    fn target(&self) -> Target {
        Target {
            gpu: self.gpu_arch.clone().unwrap_or_default(),
            cpu: self.target_cpu.clone().unwrap_or_default(),
        }
    }
}

#[derive(Subcommand)]
enum Commands {
    /// Compile Neuro source files
    Compile {
        /// Input source file
        #[arg(value_name = "FILE")]
        input: PathBuf,

        /// Output file path
        #[arg(short, long, value_name = "FILE")]
        output: Option<PathBuf>,

        /// Artifact to write
        #[arg(long, value_name = "KIND", default_value = "exe")]
        emit: EmitKind,

        #[command(flatten)]
        build: BuildArgs,
    },

    /// Compile a Neuro source file and run it immediately
    Run {
        /// Input source file
        #[arg(value_name = "FILE")]
        input: PathBuf,

        #[command(flatten)]
        build: BuildArgs,

        /// Arguments for the program, after `--`: `std::env::args()` lists them after its name
        #[arg(last = true, value_name = "ARGS")]
        args: Vec<std::ffi::OsString>,
    },

    /// Compile a Neuro source file's `@test` functions and run each in its own process
    Test {
        /// Input source file
        #[arg(
            value_name = "FILE",
            required_unless_present = "std",
            conflicts_with = "std"
        )]
        input: Option<PathBuf>,

        /// Run the standard library's own tests instead of a program's
        #[arg(long)]
        std: bool,

        #[command(flatten)]
        build: BuildArgs,
    },

    /// Check syntax and types without generating code
    Check {
        /// Input source file
        #[arg(value_name = "FILE")]
        input: PathBuf,
    },
}

/// Stack for the thread that runs the pipeline. The parser caps nesting, but a long
/// left-leaning chain (`1 + 1 + ...`, `a.b.c...`) parses in a loop and is then walked
/// recursively by every later pass, which overflowed the 8 MiB main stack at about
/// 5000 operands. The reservation is virtual; only the pages a program touches are used.
// ponytail: a bigger stack moves the ceiling (about 160k operands), iterative walkers remove it.
const PIPELINE_STACK_BYTES: usize = 256 << 20;

fn main() {
    env_logger::init();

    let cli = Cli::parse();

    let pipeline = std::thread::Builder::new()
        .name("neuroc".to_string())
        .stack_size(PIPELINE_STACK_BYTES)
        .spawn(move || drive(cli));
    match pipeline.map(|handle| handle.join()) {
        Ok(Ok(())) => {}
        // The panic message is already on stderr; 101 is Rust's own panic status.
        Ok(Err(_)) => process::exit(101),
        Err(e) => {
            eprintln!("Error: failed to start the compiler thread: {e}");
            process::exit(1);
        }
    }
}

fn drive(cli: Cli) {
    match cli.command {
        Commands::Compile {
            input,
            output,
            emit,
            build,
        } => match compile_file(
            &input,
            output.as_deref(),
            build.optimization,
            emit,
            &build.target(),
            Entry::Main,
        ) {
            Ok((output_path, _)) => {
                println!(
                    "Successfully compiled {} -> {}",
                    input.display(),
                    output_path.display()
                );
            }
            Err(e) => report_failure("Compilation failed", &e),
        },

        // `run` forwards the program's own exit code, so a Neuro program's status is
        // what the shell sees; a compiler or linker failure is the driver's own 1.
        Commands::Run { input, build, args } => {
            match run_file(&input, build.optimization, &build.target(), &args) {
                Ok(code) => process::exit(code),
                Err(e) => report_failure("Run failed", &e),
            }
        }

        Commands::Test { input, std, build } => {
            match test_file(input.as_deref(), std, build.optimization, &build.target()) {
                Ok(passed) => process::exit(if passed { 0 } else { 1 }),
                Err(e) => report_failure("Test failed", &e),
            }
        }

        Commands::Check { input } => {
            if let Err(e) = check_file(&input) {
                eprintln!("Error: {}", e);
                process::exit(1);
            }
        }
    }
}

/// Print a failed pipeline's whole error chain to stderr and exit non-zero.
///
/// The chain is printed rather than the root alone because the root names the stage
/// that failed and the causes name what it was doing: "Failed to link object file"
/// without its cause tells the user nothing they can act on.
fn report_failure(prefix: &str, error: &anyhow::Error) -> ! {
    eprintln!("{}: {}", prefix, error);
    let mut chain = error.chain();
    chain.next(); // The root is already printed above.
    for (i, cause) in chain.enumerate() {
        eprintln!("  Caused by ({}): {}", i + 1, cause);
    }
    process::exit(1);
}

/// Compile `input` into a temporary directory, run the result, and return its exit code.
///
/// The executable is never written beside the source: a `run` leaves no artifact behind,
/// which is what separates it from `compile` followed by an invocation. The temporary
/// directory is removed when this function returns, after the child has exited.
fn run_file(
    input: &Path,
    optimization: u8,
    target: &Target,
    args: &[std::ffi::OsString],
) -> Result<i32> {
    let dir = tempfile::tempdir().context("Failed to create temporary directory")?;

    // Keep the source's own name so the program sees a meaningful argv[0] and a crash
    // reports something other than an anonymous temporary.
    let stem = input.file_stem().unwrap_or_else(|| OsStr::new("program"));
    let mut executable = dir.path().join(stem);
    if cfg!(target_os = "windows") {
        executable.set_extension("exe");
    }

    compile_file(
        input,
        Some(&executable),
        optimization,
        EmitKind::Exe,
        target,
        Entry::Main,
    )?;

    let status = Command::new(&executable)
        .args(args)
        .status()
        .with_context(|| format!("Failed to execute {}", executable.display()))?;

    // A child killed by a signal carries no exit code; 1 keeps that a failure rather
    // than reporting the run as a success.
    Ok(status.code().unwrap_or(1))
}

/// Compile `input`'s tests into one executable in a temporary directory and run it once per
/// test, printing each verdict and, for a failure, what the test wrote. Returns whether every
/// test passed. With `library`, the tests are the standard library's own, compiled under an
/// empty program in place of `input`.
///
/// A test passes when its process exits 0. One that panics aborts only its own process, so
/// the next test still runs and nothing needs unwinding.
fn test_file(
    input: Option<&Path>,
    library: bool,
    optimization: u8,
    target: &Target,
) -> Result<bool> {
    let dir = tempfile::tempdir().context("Failed to create temporary directory")?;
    let (input, entry) = match input {
        Some(input) if !library => (input.to_path_buf(), Entry::Tests),
        _ => {
            let root = dir.path().join("std_tests.nr");
            fs::write(&root, "").context("Failed to write the library's test root")?;
            (root, Entry::LibraryTests)
        }
    };
    let stem = input.file_stem().unwrap_or_else(|| OsStr::new("tests"));
    let mut executable = dir.path().join(stem);
    if cfg!(target_os = "windows") {
        executable.set_extension("exe");
    }

    let (_, tests) = compile_file(
        &input,
        Some(&executable),
        optimization,
        EmitKind::Exe,
        target,
        entry,
    )?;

    println!("running {} test(s)", tests.len());
    let mut failures = Vec::new();
    // ponytail: one test at a time; run them on a thread pool if suites grow slow.
    for (index, name) in tests.iter().enumerate() {
        let output = Command::new(&executable)
            .arg(index.to_string())
            .output()
            .with_context(|| format!("Failed to execute {}", executable.display()))?;
        if output.status.success() {
            println!("test {name} ... ok");
        } else {
            println!("test {name} ... FAILED");
            failures.push((name, output));
        }
    }

    if !failures.is_empty() {
        println!("\nfailures:");
        for (name, output) in &failures {
            println!("\n---- {name} ----");
            print!("{}", String::from_utf8_lossy(&output.stdout));
            print!("{}", String::from_utf8_lossy(&output.stderr));
            // A test killed by a signal says nothing of its own.
            if output.status.code().is_none() {
                println!("terminated by {}", output.status);
            }
        }
    }
    println!(
        "\ntest result: {}. {} passed; {} failed",
        if failures.is_empty() { "ok" } else { "FAILED" },
        tests.len() - failures.len(),
        failures.len()
    );
    Ok(failures.is_empty())
}

/// The `@test` functions in declaration order, by the names the backend gives them: the
/// standard library's with `library`, else the program's. The two never run together, so a
/// program's run reports its own tests alone.
fn test_functions(items: &[syntax_parsing::Item], library: bool) -> Vec<String> {
    items
        .iter()
        .filter_map(|item| match item {
            syntax_parsing::Item::Function(def)
                if (def.module == ast_types::PRELUDE_MODULE
                    || def.name.name.starts_with("std::"))
                    == library
                    && def
                        .attributes
                        .iter()
                        .any(|attr| attr.name.name == TEST_ATTRIBUTE) =>
            {
                Some(def.name.name.clone())
            }
            _ => None,
        })
        .collect()
}

/// What a linked executable's entry point runs.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Entry {
    /// The program's `main`, which it must have.
    Main,
    /// The test its first argument names: see `llvm_backend::compile_tests`.
    Tests,
    /// The same, over the standard library's own tests.
    LibraryTests,
}

fn validate_source_file(path: &Path) -> Result<()> {
    match path.extension().and_then(|ext| ext.to_str()) {
        Some("nr") => Ok(()),
        Some(other) => Err(anyhow::anyhow!(
            "Invalid file extension '.{}'. Neuro source files must have .nr extension",
            other
        )),
        None => Err(anyhow::anyhow!(
            "File has no extension. Neuro source files must have .nr extension"
        )),
    }
}

/// One program, ready for the type checker: every module's items merged, the standard
/// library's in front of them.
struct LoadedProgram {
    items: Vec<syntax_parsing::Item>,
    module_count: usize,
    /// The file each module was read from, root first.
    files: Vec<PathBuf>,
    /// Every parsed file, the standard library's included, in the one offset space their
    /// spans share.
    sources: SourceMap,
    /// The module each inline block is written in, by module id (`None` for a file).
    module_parents: Vec<Option<ast_types::ModuleId>>,
}

/// Expand `input`, every module it reaches and the standard library into one program.
///
/// The parser and the parsed standard library are passed in rather than imported by
/// `module-resolution`: that slice depends only on the AST it rewrites, so the driver is
/// the single place it, the parser, and the library source meet.
fn load_program(input: &Path) -> Result<LoadedProgram> {
    let sources = RefCell::new(SourceMap::default());
    let library = std_library::load(&mut sources.borrow_mut())?;

    // The resolver names a module by its path under the root's directory; a diagnostic
    // names it the way the root was named on the command line, so the root keeps its own
    // spelling and every other module reads as a path from where `neuroc` was run.
    let root_dir = input.parent().unwrap_or(Path::new(""));
    // The resolver's own message names the file, the module, and what was expected, so it
    // is reported as-is rather than wrapped in a context line that would hide it behind
    // `check`'s single-line error rendering.
    let program = module_resolution::resolve_program(
        input,
        &|source, path| {
            let path = root_dir.join(path).display().to_string();
            let base = sources.borrow_mut().add(path, source.to_string());
            syntax_parsing::parse_at(source, base)
                .map_err(|e| render_parse_error(&sources.borrow(), base, source, &e))
        },
        library,
    )
    .map_err(|e| match e {
        // Already a rendered diagnostic with its location; printed as a type error is.
        module_resolution::ModuleError::Parse { message, .. } => {
            eprintln!("{}\n", message);
            anyhow::anyhow!("Parsing failed")
        }
        other => anyhow::anyhow!("Module error: {}", other),
    })?;

    let module_count = program.modules.len();
    let files = program.modules.iter().map(|m| m.file.clone()).collect();
    let module_parents = program.modules.iter().map(|m| m.parent).collect();
    let mut items = program.items;
    // Each file settled the `impl` headers naming its own types; with every name now
    // canonical, an `impl` of a type from another module learns its extents too.
    syntax_parsing::kind_passed_sizes(&mut items);

    // Named arguments are resolved against the whole program, so this runs only once the
    // standard library and every module are in one list, and before type checking, which
    // lets every later pass see an ordinary positional call.
    let sources = sources.into_inner();
    argument_binding::bind_arguments(&mut items).map_err(|errors| {
        eprintln!("Argument errors found in {:?}:", input);
        for error in &errors {
            eprintln!(
                "{}\n",
                render_diagnostic(&sources, &error.to_string(), error.span())
            );
        }
        anyhow::anyhow!("{} argument error(s) found", errors.len())
    })?;

    Ok(LoadedProgram {
        items,
        module_count,
        files,
        sources,
        module_parents,
    })
}

/// Check a Neuro source file for syntax and type errors
fn check_file(path: &PathBuf) -> anyhow::Result<()> {
    validate_source_file(path)?;

    let LoadedProgram {
        items: ast,
        module_count,
        sources,
        module_parents,
        ..
    } = load_program(path)?;

    match semantic_analysis::type_check_program(&ast, &module_parents) {
        Ok(warnings) => {
            print_warnings(&sources, &warnings);
            // Typed HIR is the backend-agnostic contract every backend consumes. Building it
            // here exercises the lowering end to end on every checked program.
            let hir = hir_lowering::lower_program(&ast)
                .map_err(|error| report_lowering_error(&sources, &error))?;
            // Whether a `@gpu` body can become a kernel is decided by the backend that
            // lowers it, so a `check` that stopped at HIR would pass a body `compile`
            // refuses. Off Linux nothing can compile one, and `check` stays the type
            // check it is. Which bodies qualify does not depend on the vendor, and
            // NVIDIA's needs no toolkit to serialize, so `check` lowers for it.
            if cfg!(target_os = "linux") && gpu_functions(&hir).next().is_some() {
                // Which bodies qualify does not depend on the tier either.
                tensor_bodies(
                    &hir,
                    &sources,
                    &Target::default(),
                    mlir_backend::Overflow::Checked,
                )?;
            }
            println!(
                "Type checking passed for {:?} ({} module(s), {} HIR items)",
                path,
                module_count,
                hir.items.len()
            );
            Ok(())
        }
        Err(errors) => Err(report_type_errors(path, &sources, &errors)),
    }
}

/// Render lint warnings to stderr, each at its location like an error. Warnings never
/// block compilation; they are informational guidance for the author.
fn print_warnings(sources: &SourceMap, warnings: &[semantic_analysis::Warning]) {
    for warning in warnings {
        let label = format!("warning[{}]", warning.code.name());
        eprintln!(
            "{}\n",
            render_labeled(&label, sources, &warning.message, warning.span)
        );
    }
}

/// Compile a Neuro source file to a native executable, an unlinked object file, or
/// textual LLVM IR.
///
/// Pipeline: read source → parse → type-check → lower to HIR → LLVM IR → object
/// code → link. `emit` decides where it stops. For an executable `output` defaults to
/// the input name without its extension (plus `.exe` on Windows); for an object it
/// defaults to the input name with the platform object extension, and for IR to the
/// input name with `.ll`. `target` is the CPU host code is built for and the GPU `@gpu`
/// bodies and device tensors are built for.
/// `entry` is what the executable's entry point runs.
/// Returns the path it wrote, which `run` needs and `compile` reports, and the tests the
/// entry point indexes, empty unless `entry` runs tests.
fn compile_file(
    input: &Path,
    output: Option<&Path>,
    optimization: u8,
    emit: EmitKind,
    target: &Target,
    entry: Entry,
) -> Result<(PathBuf, Vec<String>)> {
    validate_source_file(input)?;

    log::info!("Compiling {}", input.display());
    log::info!("Using optimization level -O{}", optimization);

    log::debug!("Resolving modules and parsing...");
    let LoadedProgram {
        items: ast,
        module_count,
        files,
        sources,
        module_parents,
    } = load_program(input)?;
    log::debug!("Resolved {} module(s)", module_count);

    // Writing the artifact over one of the program's own files would destroy the source,
    // the invocation C compilers refuse. An output path that does not exist yet names no
    // source, so only one that resolves to a file already there is compared.
    if let Some(out) = output
        && let Ok(resolved) = fs::canonicalize(out)
        && files
            .iter()
            .any(|file| fs::canonicalize(file).is_ok_and(|file| file == resolved))
    {
        anyhow::bail!(
            "the output path {} is a source file of this program; writing it would overwrite the source",
            out.display()
        );
    }

    log::debug!("Type checking...");
    let warnings = semantic_analysis::type_check_program(&ast, &module_parents)
        .map_err(|errors| report_type_errors(input, &sources, &errors))
        .context("Type checking failed")?;
    print_warnings(&sources, &warnings);

    // The LLVM backend consumes this HIR directly: every node carries its resolved type,
    // so the backend no longer re-derives types from the AST.
    log::debug!("Lowering to typed HIR...");
    let hir = hir_lowering::lower_program(&ast)
        .map_err(|error| report_lowering_error(&sources, &error))
        .context("Failed to lower to HIR")?;
    log::debug!("Lowered {} HIR items", hir.items.len());

    // An executable needs an entry point. Without this the pipeline runs to
    // completion and the failure surfaces as the system linker's `undefined
    // reference to 'main'`, which names the C runtime rather than the program.
    // An object file is not linked here and may well be a library, so it is exempt, and a
    // test build brings its own.
    if emit == EmitKind::Exe
        && entry == Entry::Main
        && !hir
            .items
            .iter()
            .any(|item| matches!(item, neuro_hir::HirItem::Function(f) if f.name == MAIN_FUNCTION))
    {
        anyhow::bail!(
            "no `{}` function found in {}: an executable needs an entry point",
            MAIN_FUNCTION,
            input.display()
        );
    }

    log::debug!("Generating LLVM IR and object code...");
    let optimization =
        OptimizationLevelSetting::from_u8(optimization).context("Invalid optimization level")?;

    // The LLVM backend checks integer overflow on the debug tier alone, and so do the bodies
    // computed beside it.
    let overflow = match optimization {
        OptimizationLevelSetting::O0 => mlir_backend::Overflow::Checked,
        _ => mlir_backend::Overflow::Wrapping,
    };
    let external = tensor_bodies(&hir, &sources, target, overflow)?;
    // A `.to(device)` links the GPU runtime as surely as a `@gpu` body does, and only the
    // backend sees which programs make one, so every link where the runtime can exist
    // offers what it needs.
    let libs: &[&str] = if cfg!(target_os = "windows") {
        &[]
    } else {
        GPU_RUNTIME_LIBS
    };

    if emit == EmitKind::LlvmIr {
        let ir = llvm_backend::compile_to_ir(
            &hir,
            optimization,
            &sources,
            &external,
            target.gpu.vendor,
            &target.cpu,
        )
        .map_err(|e| anyhow::anyhow!("Code generation error: {}", e))
        .context("Failed to generate LLVM IR")?;
        let output_path = output
            .map(Path::to_path_buf)
            .unwrap_or_else(|| input.with_extension("ll"));
        fs::write(&output_path, ir)
            .with_context(|| format!("Failed to write LLVM IR file {}", output_path.display()))?;
        return Ok((output_path, Vec::new()));
    }

    let tests = match entry {
        Entry::Main => Vec::new(),
        Entry::Tests => test_functions(&ast, false),
        Entry::LibraryTests => test_functions(&ast, true),
    };
    let object_code = match entry {
        // An object may be a library, so its functions stay callable; an executable is
        // entered at `main` alone.
        Entry::Main if emit == EmitKind::Obj => llvm_backend::compile(
            &hir,
            optimization,
            &sources,
            &external,
            target.gpu.vendor,
            &target.cpu,
        ),
        Entry::Main => llvm_backend::compile_executable(
            &hir,
            optimization,
            &sources,
            &external,
            target.gpu.vendor,
            &target.cpu,
        ),
        Entry::Tests | Entry::LibraryTests => llvm_backend::compile_tests(
            &hir,
            optimization,
            &sources,
            &external,
            target.gpu.vendor,
            &target.cpu,
            &tests,
        ),
    }
    .map_err(|e| anyhow::anyhow!("Code generation error: {}", e))
    .context("Failed to generate object code")?;

    // MSVC expects .obj on Windows; .o is conventional on Unix.
    log::debug!("Writing object file...");
    let object_extension = if cfg!(target_os = "windows") {
        "obj"
    } else {
        "o"
    };

    if emit == EmitKind::Obj {
        let output_path = output
            .map(Path::to_path_buf)
            .unwrap_or_else(|| input.with_extension(object_extension));
        fs::write(&output_path, &object_code)
            .with_context(|| format!("Failed to write object file {}", output_path.display()))?;
        return Ok((output_path, tests));
    }

    // The object lives in a temporary directory that is removed on return, after the
    // linker has read it.
    let dir = tempfile::tempdir().context("Failed to create temporary directory")?;
    let object_path = dir.path().join(format!("program.{}", object_extension));
    fs::write(&object_path, &object_code)
        .context("Failed to write object code to temporary file")?;

    let output_path = if let Some(out) = output {
        out.to_path_buf()
    } else {
        let mut default_output = input.with_extension("");
        if cfg!(target_os = "windows") {
            default_output.set_extension("exe");
        }
        default_output
    };

    log::debug!("Linking to create executable: {}", output_path.display());
    link_object_to_executable(&object_path, &output_path, libs)
        .context("Failed to link object file to executable")?;

    Ok((output_path, tests))
}
