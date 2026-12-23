// An allocation the system refuses panics with its byte count (BUG-190), wherever the
// allocation is written: a tensor, a collection, a string, a `pool`, or a tensor operation's
// own scratch memory.

use std::path::Path;
use std::process::{Command, Output};

use crate::compile_harness::{assert_exit, compile_tagged, stdout_text};

/// A tensor of 1.6 PB, which no system grants.
const REFUSED: &str = "panic: out of memory: the system refused 1600000000000000 bytes\n";

fn assert_panicked(output: &Output, expected: &str, what: &str) {
    let stderr = String::from_utf8_lossy(&output.stderr).replace("\r\n", "\n");
    assert!(stderr.contains(expected), "{what}: {output:?}");
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        assert_eq!(output.status.signal(), Some(6), "{what}: {output:?}");
    }
    assert!(!output.status.success(), "{what}");
}

fn run(exe: &Path) -> Output {
    Command::new(exe).output().expect("run executable")
}

#[test]
fn regression_refused_tensor_allocation_writes_through_null() {
    let source = r#"
func main() -> i32 {
    val n: u64 = 400000000000000
    println("before")
    mut t = Tensor::<f32, [?]>::zeros(dims: [n])
    t[0] = 1.0
    0
}
"#;
    for level in ["0", "3"] {
        let exe = compile_tagged(source, &format!("refused_tensor_{level}"), level);
        let output = run(&exe);
        assert_panicked(&output, REFUSED, level);
        assert_eq!(stdout_text(&output), "before\n");
    }
}

/// The same refusal from every position an allocation is written in.
#[test]
fn a_refusal_reads_the_same_in_every_position() {
    let forms = [
        (
            "tail",
            "func make(n: u64) -> Tensor<f32, [?]> { Tensor::<f32, [?]>::zeros(dims: [n]) }",
            "val t = make(n)\n    t[0] as i32",
        ),
        (
            "branch",
            "",
            "val t = if n > 1 { Tensor::<f32, [?]>::zeros(dims: [n]) } else { Tensor::<f32, [?]>::zeros(dims: [1]) }\n    t[0] as i32",
        ),
        (
            "closure",
            "",
            "val make = |k: u64| -> Tensor<f32, [?]> { Tensor::<f32, [?]>::zeros(dims: [k]) }\n    val t = make(n)\n    t[0] as i32",
        ),
        (
            "argument",
            "func first(t: Tensor<f32, [?]>) -> i32 { t[0] as i32 }",
            "first(Tensor::<f32, [?]>::zeros(dims: [n]))",
        ),
        (
            "pool",
            "",
            "mut seen = 0\n    pool {\n        val t = Tensor::<f32, [?]>::zeros(dims: [n])\n        seen = t[0] as i32\n    }\n    seen",
        ),
        (
            "vec",
            "",
            "mut v: Vec<i32> = Vec::with_capacity(n)\n    v.push(1)\n    v[0]",
        ),
    ];
    for (name, items, body) in forms {
        let source = format!(
            "{items}\n\nfunc main() -> i32 {{\n    val n: u64 = 400000000000000\n    {body}\n}}\n"
        );
        let exe = compile_tagged(&source, &format!("refused_form_{name}"), "0");
        assert_panicked(&run(&exe), REFUSED, name);
    }
}

/// The byte count of a capacity is multiplied out under a check: a wrapped one would be a
/// small buffer the program then writes past.
#[test]
fn regression_with_capacity_wraps_its_byte_count() {
    let source = r#"
func main() -> i32 {
    val n: u64 = 4611686018427387905
    mut v: Vec<i64> = Vec::with_capacity(n)
    v.push(1)
    v.push(2)
    0
}
"#;
    let exe = compile_tagged(source, "refused_capacity_wrap", "0");
    let output = run(&exe);
    assert_panicked(&output, "panic: capacity overflows at ", "capacity");
    assert!(String::from_utf8_lossy(&output.stderr).contains(":4:"));
}

#[test]
fn a_zero_byte_request_is_no_refusal() {
    let source = r#"
func main() -> i32 {
    val n: u64 = 0
    val t = Tensor::<f32, [?]>::zeros(dims: [n])
    val copy = t.clone()
    mut v: Vec<i32> = Vec::with_capacity(0)
    v.push(3)
    val s = "" + ""
    pool {
        mut w: Vec<i32> = Vec::with_capacity(0)
        w.push(4)
        v.push(w[0])
    }
    v[0] + v[1] + (s.len() as i32)
}
"#;
    assert_exit("zero_byte_request.nr", source, 7);
}

/// Growth, and the scratch a tensor operation takes, under a limit on the address space.
#[cfg(target_os = "linux")]
#[test]
fn regression_refused_growth_writes_through_null() {
    let looped = |setup: &str, step: &str| {
        format!(
            "func main() -> i32 {{\n    {setup}\n    mut i: i64 = 0\n    while i < 100000000 {{\n        {step}\n        i += 1\n    }}\n    0\n}}\n"
        )
    };
    let programs = [
        ("vec", looped("mut v: Vec<i64> = Vec::new()", "v.push(i)")),
        (
            "map",
            looped("mut m: HashMap<i64, i64> = HashMap::new()", "m.insert(i, i)"),
        ),
        (
            "builder",
            looped("mut b = StringBuilder::new()", "b.push_str(\"0123456789\")"),
        ),
        ("concat", looped("mut s = \"abcdefgh\"", "s = s + s")),
        (
            "pool",
            "func main() -> i32 {\n    pool {\n        mut v: Vec<i64> = Vec::new()\n        mut i: i64 = 0\n        while i < 100000000 {\n            v.push(i)\n            i += 1\n        }\n    }\n    0\n}\n"
                .to_string(),
        ),
        (
            "argsort",
            r#"
func order(t: Tensor<f32, [?]>) -> i32 {
    val at = t.argsort()
    at[0]
}

func main() -> i32 {
    val n: u64 = 20000000
    order(Tensor::<f32, [?]>::zeros(dims: [n]))
}
"#
            .to_string(),
        ),
    ];
    for (name, source) in programs {
        let exe = compile_tagged(&source, &format!("refused_growth_{name}"), "2");
        let output = Command::new("sh")
            .args(["-c", "ulimit -v 200000; exec \"$0\""])
            .arg(&exe)
            .output()
            .expect("run executable");
        assert_panicked(&output, "panic: out of memory: the system refused ", name);
    }
}
