//! The CPU host code is compiled for, which `neuroc --target-cpu` names.
//!
//! On x86-64 a build targets `x86-64-v3` unless told otherwise, and a binary built past the
//! baseline checks at start, from a global constructor, that the CPU it runs on has the
//! features it was built for: one it lacks would otherwise end the program on an illegal
//! instruction somewhere in the middle. Other hosts build for `generic` or `native`.

use inkwell::{context::Context, module::Module};

use crate::errors::CodegenResult;

/// The CPU a build targets when `--target-cpu` names none.
const DEFAULT_X86_CPU: &str = "x86-64-v3";

/// The CPU features a start-up check reads, as LLVM spells them: the x86-64 levels'
/// (`x86-64-v2` through `v4`), which are the ones vector code needs. Each is a bit of one
/// CPUID word: `Leaf1Ecx`, `Leaf7Ebx`, or `ExtendedEcx` (leaf `0x80000001`).
const CHECKED: &[(&str, Word, u32)] = &[
    ("sse3", Word::Leaf1Ecx, 0),
    ("ssse3", Word::Leaf1Ecx, 9),
    ("fma", Word::Leaf1Ecx, 12),
    ("cx16", Word::Leaf1Ecx, 13),
    ("sse4.1", Word::Leaf1Ecx, 19),
    ("sse4.2", Word::Leaf1Ecx, 20),
    ("movbe", Word::Leaf1Ecx, 22),
    ("popcnt", Word::Leaf1Ecx, 23),
    ("xsave", Word::Leaf1Ecx, 26),
    ("avx", Word::Leaf1Ecx, 28),
    ("f16c", Word::Leaf1Ecx, 29),
    ("bmi", Word::Leaf7Ebx, 3),
    ("avx2", Word::Leaf7Ebx, 5),
    ("bmi2", Word::Leaf7Ebx, 8),
    ("avx512f", Word::Leaf7Ebx, 16),
    ("avx512dq", Word::Leaf7Ebx, 17),
    ("avx512cd", Word::Leaf7Ebx, 28),
    ("avx512bw", Word::Leaf7Ebx, 30),
    ("avx512vl", Word::Leaf7Ebx, 31),
    ("lzcnt", Word::ExtendedEcx, 5),
];

/// CPUID leaf 1's `ecx` bit saying the OS has enabled `xgetbv`, which reads which register
/// state it saves.
const OSXSAVE: u32 = 27;

/// The `XCR0` bits an OS sets once it saves the `ymm` halves (SSE and AVX state), and the
/// AVX-512 state on top of them.
const XCR0_AVX: u32 = 0x6;
const XCR0_AVX512: u32 = 0xe6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Word {
    Leaf1Ecx,
    Leaf7Ebx,
    ExtendedEcx,
}

/// Every CPU LLVM names for x86-64 that runs 64-bit code, with the [`CHECKED`] features it
/// has. Generated from `llc -mtriple=x86_64 -mcpu=help` and `clang -march=<cpu> -dM -E`, so
/// it belongs to the LLVM pin: an LLVM bump regenerates it.
const X86_CPUS: &[(&str, &str)] = &[
    ("generic", ""),
    (
        "alderlake",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave",
    ),
    ("amdfam10", "sse3,popcnt,cx16,lzcnt"),
    (
        "arrowlake",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave",
    ),
    (
        "arrowlake-s",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave",
    ),
    ("athlon-fx", ""),
    ("athlon64", ""),
    ("athlon64-sse3", "sse3"),
    ("atom", "sse3,ssse3,cx16,movbe"),
    ("barcelona", "sse3,popcnt,cx16,lzcnt"),
    (
        "bdver1",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,lzcnt,xsave",
    ),
    (
        "bdver2",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,bmi,f16c,fma,lzcnt,xsave",
    ),
    (
        "bdver3",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,bmi,f16c,fma,lzcnt,xsave",
    ),
    (
        "bdver4",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave",
    ),
    ("bonnell", "sse3,ssse3,cx16,movbe"),
    (
        "broadwell",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave",
    ),
    ("btver1", "sse3,ssse3,popcnt,cx16,lzcnt"),
    (
        "btver2",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,bmi,f16c,lzcnt,movbe,xsave",
    ),
    (
        "c86-4g-m4",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave",
    ),
    (
        "c86-4g-m6",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave",
    ),
    (
        "c86-4g-m7",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave,avx512f,avx512bw,avx512cd,avx512dq,avx512vl",
    ),
    (
        "c86-4g-m8",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave,avx512f,avx512bw,avx512cd,avx512dq,avx512vl",
    ),
    (
        "cannonlake",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave,avx512f,avx512bw,avx512cd,avx512dq,avx512vl",
    ),
    (
        "cascadelake",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave,avx512f,avx512bw,avx512cd,avx512dq,avx512vl",
    ),
    (
        "clearwaterforest",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave",
    ),
    (
        "cooperlake",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave,avx512f,avx512bw,avx512cd,avx512dq,avx512vl",
    ),
    (
        "core-avx-i",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,f16c,xsave",
    ),
    (
        "core-avx2",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave",
    ),
    ("core2", "sse3,ssse3,cx16"),
    ("corei7", "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16"),
    (
        "corei7-avx",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,xsave",
    ),
    (
        "diamondrapids",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave,avx512f,avx512bw,avx512cd,avx512dq,avx512vl",
    ),
    (
        "emeraldrapids",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave,avx512f,avx512bw,avx512cd,avx512dq,avx512vl",
    ),
    (
        "goldmont",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,movbe,xsave",
    ),
    (
        "goldmont-plus",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,movbe,xsave",
    ),
    (
        "gracemont",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave",
    ),
    (
        "grandridge",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave",
    ),
    (
        "graniterapids",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave,avx512f,avx512bw,avx512cd,avx512dq,avx512vl",
    ),
    (
        "graniterapids-d",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave,avx512f,avx512bw,avx512cd,avx512dq,avx512vl",
    ),
    (
        "haswell",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave",
    ),
    (
        "icelake-client",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave,avx512f,avx512bw,avx512cd,avx512dq,avx512vl",
    ),
    (
        "icelake-server",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave,avx512f,avx512bw,avx512cd,avx512dq,avx512vl",
    ),
    (
        "ivybridge",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,f16c,xsave",
    ),
    ("k8", ""),
    ("k8-sse3", "sse3"),
    (
        "knl",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave,avx512f,avx512cd",
    ),
    (
        "knm",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave,avx512f,avx512cd",
    ),
    (
        "lunarlake",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave",
    ),
    (
        "meteorlake",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave",
    ),
    ("nehalem", "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16"),
    ("nocona", "sse3,cx16"),
    (
        "novalake",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave,avx512f,avx512bw,avx512cd,avx512dq,avx512vl",
    ),
    ("opteron", ""),
    ("opteron-sse3", "sse3"),
    (
        "pantherlake",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave",
    ),
    ("penryn", "sse3,ssse3,sse4.1,cx16"),
    (
        "raptorlake",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave",
    ),
    (
        "rocketlake",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave,avx512f,avx512bw,avx512cd,avx512dq,avx512vl",
    ),
    (
        "sandybridge",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,xsave",
    ),
    (
        "sapphirerapids",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave,avx512f,avx512bw,avx512cd,avx512dq,avx512vl",
    ),
    (
        "sierraforest",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave",
    ),
    ("silvermont", "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,movbe"),
    (
        "skx",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave,avx512f,avx512bw,avx512cd,avx512dq,avx512vl",
    ),
    (
        "skylake",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave",
    ),
    (
        "skylake-avx512",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave,avx512f,avx512bw,avx512cd,avx512dq,avx512vl",
    ),
    ("slm", "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,movbe"),
    (
        "tigerlake",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave,avx512f,avx512bw,avx512cd,avx512dq,avx512vl",
    ),
    (
        "tremont",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,movbe,xsave",
    ),
    ("westmere", "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16"),
    (
        "wildcatlake",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave",
    ),
    ("x86-64", ""),
    ("x86-64-v2", "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16"),
    (
        "x86-64-v3",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave",
    ),
    (
        "x86-64-v4",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave,avx512f,avx512bw,avx512cd,avx512dq,avx512vl",
    ),
    (
        "znver1",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave",
    ),
    (
        "znver2",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave",
    ),
    (
        "znver3",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave",
    ),
    (
        "znver4",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave,avx512f,avx512bw,avx512cd,avx512dq,avx512vl",
    ),
    (
        "znver5",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave,avx512f,avx512bw,avx512cd,avx512dq,avx512vl",
    ),
    (
        "znver6",
        "sse3,ssse3,sse4.1,sse4.2,popcnt,cx16,avx,avx2,bmi,bmi2,f16c,fma,lzcnt,movbe,xsave,avx512f,avx512bw,avx512cd,avx512dq,avx512vl",
    ),
];

/// The CPU host code is compiled for, with the features LLVM is told it has.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetCpu {
    name: String,
    /// LLVM's feature string: empty for a named CPU, whose name implies its features, and
    /// the host's own list for `native`.
    features: String,
    /// The [`CHECKED`] features the CPU has, which a binary checks for at start.
    required: Vec<&'static str>,
}

impl Default for TargetCpu {
    fn default() -> Self {
        if cfg!(target_arch = "x86_64") {
            Self::named(DEFAULT_X86_CPU).unwrap_or_else(Self::generic)
        } else {
            Self::generic()
        }
    }
}

impl TargetCpu {
    /// The CPU `name` stands for: `generic`, `native` (the CPU this compiler runs on), or a
    /// CPU LLVM names for the host's architecture. Named CPUs are known for x86-64 hosts
    /// only, so another host takes `generic` or `native`.
    ///
    /// # Errors
    ///
    /// A message naming `name` when it is none of those.
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "generic" => Ok(Self::generic()),
            "native" => Ok(Self::native()),
            _ => Self::named(name).ok_or_else(|| {
                if cfg!(target_arch = "x86_64") {
                    format!(
                        "expected `generic`, `native` or an x86-64 CPU LLVM names, such as `x86-64-v2`, `skylake` or `znver4`, found `{name}`"
                    )
                } else {
                    format!(
                        "expected `generic` or `native`: this host takes no named CPU, found `{name}`"
                    )
                }
            }),
        }
    }

    fn generic() -> Self {
        Self {
            name: "generic".to_string(),
            features: String::new(),
            required: Vec::new(),
        }
    }

    fn native() -> Self {
        let features = inkwell::targets::TargetMachine::get_host_cpu_features().to_string();
        let required = if cfg!(target_arch = "x86_64") {
            checked(features.split(',').filter_map(|f| f.strip_prefix('+')))
        } else {
            Vec::new()
        };
        Self {
            name: inkwell::targets::TargetMachine::get_host_cpu_name().to_string(),
            features,
            required,
        }
    }

    fn named(name: &str) -> Option<Self> {
        if !cfg!(target_arch = "x86_64") {
            return None;
        }
        let (_, features) = X86_CPUS.iter().find(|(cpu, _)| *cpu == name)?;
        Some(Self {
            name: name.to_string(),
            features: String::new(),
            required: checked(features.split(',')),
        })
    }

    /// The width of the CPU's vector registers in bytes: 64 with AVX-512, 32 with AVX, and
    /// otherwise the 16 of SSE2 or NEON.
    pub fn vector_bytes(&self) -> u64 {
        if self.has("avx512f") {
            64
        } else if self.has("avx") {
            32
        } else {
            16
        }
    }

    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    pub(crate) fn features(&self) -> &str {
        &self.features
    }

    /// Whether the CPU fuses a multiply and an add in one instruction. Every AArch64 and
    /// RISC-V application core does; an x86-64 one only from the `fma` feature on.
    pub(crate) fn has_fma(&self) -> bool {
        !cfg!(target_arch = "x86_64") || self.has("fma")
    }

    fn has(&self, feature: &str) -> bool {
        self.required.contains(&feature)
    }

    /// The start-up check's IR, or `None` where there is nothing to check: a baseline or a
    /// non-x86 build.
    fn check_ir(&self) -> Option<String> {
        if self.required.is_empty() {
            return None;
        }
        let mask = |word| {
            CHECKED
                .iter()
                .filter(|(feature, at, _)| *at == word && self.has(feature))
                .fold(0u32, |mask, (_, _, bit)| mask | 1 << bit)
        };
        let xcr0 = if self.has("avx512f") {
            XCR0_AVX512
        } else if self.has("avx") {
            XCR0_AVX
        } else {
            0
        };
        let leaf1 = mask(Word::Leaf1Ecx) | if xcr0 != 0 { 1 << OSXSAVE } else { 0 };
        let leaf7 = mask(Word::Leaf7Ebx);
        let extended = mask(Word::ExtendedEcx);
        let message = format!(
            "panic: this program was built for the `{}` CPU, and this CPU lacks a feature it uses: rebuild it with `--target-cpu native`, or `generic` to run anywhere\n",
            self.name
        );
        let length = message.len();
        // CPUID leaf 7 is read only on a CPU whose highest leaf reaches it, and `xgetbv` only
        // once the OS has enabled it. The check itself is built for the baseline, which every
        // x86-64 CPU runs.
        Some(format!(
            r#"@__neuro_cpu_message = private unnamed_addr constant [{length} x i8] c"{text}"
@llvm.global_ctors = appending global [1 x {{ i32, ptr, ptr }}] [{{ i32, ptr, ptr }} {{ i32 0, ptr @__neuro_cpu_check, ptr null }}]

declare i64 @write(i32, ptr, i64)
declare void @abort()

define internal void @__neuro_cpu_check() #0 {{
entry:
  %leaf0 = call {{ i32, i32, i32, i32 }} asm "cpuid", "={{ax}},={{bx}},={{cx}},={{dx}},{{ax}},{{cx}}"(i32 0, i32 0)
  %highest = extractvalue {{ i32, i32, i32, i32 }} %leaf0, 0
  %leaf1 = call {{ i32, i32, i32, i32 }} asm "cpuid", "={{ax}},={{bx}},={{cx}},={{dx}},{{ax}},{{cx}}"(i32 1, i32 0)
  %ecx1 = extractvalue {{ i32, i32, i32, i32 }} %leaf1, 2
  %has1 = and i32 %ecx1, {leaf1}
  %ok1 = icmp eq i32 %has1, {leaf1}
  %extended = call {{ i32, i32, i32, i32 }} asm "cpuid", "={{ax}},={{bx}},={{cx}},={{dx}},{{ax}},{{cx}}"(i32 -2147483647, i32 0)
  %ecxe = extractvalue {{ i32, i32, i32, i32 }} %extended, 2
  %hase = and i32 %ecxe, {extended}
  %oke = icmp eq i32 %hase, {extended}
  %ok1e = and i1 %ok1, %oke
  %reaches7 = icmp uge i32 %highest, 7
  %needs7 = icmp ne i32 {leaf7}, 0
  %read7 = and i1 %reaches7, %needs7
  br i1 %read7, label %leaf7, label %after7

leaf7:
  %l7 = call {{ i32, i32, i32, i32 }} asm "cpuid", "={{ax}},={{bx}},={{cx}},={{dx}},{{ax}},{{cx}}"(i32 7, i32 0)
  %ebx7 = extractvalue {{ i32, i32, i32, i32 }} %l7, 1
  br label %after7

after7:
  %seen7 = phi i32 [ %ebx7, %leaf7 ], [ 0, %entry ]
  %has7 = and i32 %seen7, {leaf7}
  %ok7 = icmp eq i32 %has7, {leaf7}
  %cpu = and i1 %ok1e, %ok7
  %needsx = icmp ne i32 {xcr0}, 0
  %readx = and i1 %cpu, %needsx
  br i1 %readx, label %xcr0, label %decide

xcr0:
  %xgetbv = call {{ i32, i32 }} asm "xgetbv", "={{ax}},={{dx}},{{cx}}"(i32 0)
  %low = extractvalue {{ i32, i32 }} %xgetbv, 0
  %hasx = and i32 %low, {xcr0}
  %okx = icmp eq i32 %hasx, {xcr0}
  br label %decide

decide:
  %ok = phi i1 [ %okx, %xcr0 ], [ %cpu, %after7 ]
  br i1 %ok, label %done, label %fail

fail:
  %written = call i64 @write(i32 2, ptr @__neuro_cpu_message, i64 {length})
  call void @abort()
  unreachable

done:
  ret void
}}

attributes #0 = {{ nounwind "target-cpu"="x86-64" "target-features"="" }}
"#,
            text = message.replace('\n', "\\0A"),
        ))
    }
}

/// The [`CHECKED`] features among `features`.
fn checked<'a>(features: impl Iterator<Item = &'a str>) -> Vec<&'static str> {
    let features: Vec<&str> = features.collect();
    CHECKED
        .iter()
        .map(|(feature, _, _)| *feature)
        .filter(|feature| features.contains(feature))
        .collect()
}

/// Link `cpu`'s start-up check into `module`, where it has one.
pub(crate) fn link_cpu_check<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    cpu: &TargetCpu,
) -> CodegenResult<()> {
    match cpu.check_ir() {
        Some(ir) => crate::codegen::external_bodies::link_ir(context, module, &ir, "the CPU check"),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_is_x86_64_v3_with_avx2_registers() {
        let cpu = TargetCpu::default();
        if cfg!(target_arch = "x86_64") {
            assert_eq!(cpu.name(), "x86-64-v3");
            assert_eq!(cpu.vector_bytes(), 32);
            assert!(cpu.has("avx2") && cpu.has("fma") && !cpu.has("avx512f"));
        } else {
            assert_eq!(cpu.name(), "generic");
            assert_eq!(cpu.vector_bytes(), 16);
        }
    }

    #[test]
    fn vector_width_follows_the_named_cpu() {
        if !cfg!(target_arch = "x86_64") {
            return;
        }
        let width = |name| TargetCpu::parse(name).map(|cpu| cpu.vector_bytes());
        assert_eq!(width("generic"), Ok(16));
        assert_eq!(width("x86-64-v2"), Ok(16));
        assert_eq!(width("sandybridge"), Ok(32));
        assert_eq!(width("x86-64-v4"), Ok(64));
        assert_eq!(width("znver4"), Ok(64));
    }

    #[test]
    fn an_unknown_cpu_is_refused_by_name() {
        let error = TargetCpu::parse("pentium9").expect_err("no such CPU");
        assert!(error.contains("`pentium9`"), "{error}");
        // A 32-bit-only CPU cannot run x86-64 code.
        assert!(TargetCpu::parse("i686").is_err());
    }

    #[test]
    fn only_a_cpu_past_the_baseline_gets_a_check() {
        assert_eq!(TargetCpu::parse("generic").map(|c| c.check_ir()), Ok(None));
        if !cfg!(target_arch = "x86_64") {
            return;
        }
        assert_eq!(TargetCpu::parse("x86-64").map(|c| c.check_ir()), Ok(None));
        let ir = TargetCpu::parse("x86-64-v4")
            .ok()
            .and_then(|c| c.check_ir())
            .unwrap_or_default();
        // avx512f|dq|cd|bw|vl and avx2|bmi|bmi2 in leaf 7's ebx; XCR0 with AVX-512 state.
        let leaf7 = (1u32 << 3) | 1 << 5 | 1 << 8 | 1 << 16 | 1 << 17 | 1 << 28 | 1 << 30 | 1 << 31;
        assert!(ir.contains(&format!("and i32 %seen7, {leaf7}")), "{ir}");
        assert!(ir.contains(&format!("and i32 %low, {XCR0_AVX512}")), "{ir}");
    }

    #[test]
    fn the_check_parses_and_links() {
        if !cfg!(target_arch = "x86_64") {
            return;
        }
        let context = Context::create();
        let module = context.create_module("check");
        let cpu = TargetCpu::parse("x86-64-v3").unwrap_or_default();
        link_cpu_check(&context, &module, &cpu).expect("the check links");
        assert!(module.get_function("__neuro_cpu_check").is_some());
        module.verify().expect("the check verifies");
    }
}
