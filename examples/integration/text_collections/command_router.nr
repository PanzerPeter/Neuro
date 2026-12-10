// A tiny stack machine driven by text commands. Integration example: struct and string
// literal patterns read through a `&Cmd` borrow of a `Vec` element, a tuple pattern that
// decides on two values at once, `Result<(), string>` checked with `Ok(())`, `while val` over
// `Vec::pop`, a `StringBuilder` trace, and `field: pattern` destructuring of the final state.

struct Cmd {
    verb: string,
    arg: i32
}

struct Machine {
    stack: Vec<i32>,
    steps: i32
}

// The verb is compared by bytes; the argument is bound only where a verb uses it.
func apply(m: &mut Machine, cmd: &Cmd) -> Result<(), string> {
    m.steps += 1
    match cmd {
        Cmd { verb: "push", arg } => {
            m.stack.push(arg)
            Ok(())
        },
        Cmd { verb: "add", .. } | Cmd { verb: "mul", .. } => {
            val is_add = cmd.verb == "add"
            val Some(b) = m.stack.pop() else { return Err("stack empty") }
            val Some(a) = m.stack.pop() else { return Err("stack empty") }
            // Both facts at once: which operation, and whether it overflows a byte.
            val result = match (is_add, a * b > 255) {
                (true, _) => a + b,
                (false, false) => a * b,
                (false, true) => 255
            }
            m.stack.push(result)
            Ok(())
        },
        Cmd { verb: "", .. } => Ok(()),
        _ => Err("unknown verb")
    }
}

func command(verb: string, arg: i32) -> Cmd {
    Cmd { verb: verb, arg: arg }
}

func main() -> i32 {
    mut program: Vec<Cmd> = Vec::new()
    program.push(command("push", 6))
    program.push(command("push", 7))
    program.push(command("mul", 0))
    program.push(command("", 0))
    program.push(command("push", 100))
    program.push(command("push", 3))
    program.push(command("mul", 0))
    program.push(command("add", 0))
    program.push(command("pop", 0))

    mut m = Machine { stack: Vec::new(), steps: 0 }
    mut trace = StringBuilder::new()
    mut failures = 0
    for i in 0..program.len() {
        match apply(&mut m, &program[i]) {
            Ok(()) => trace.push_str("."),
            Err(why) => {
                trace.push_str("!")
                println("step {i}: {why}")
                failures += 1
            }
        }
    }
    val text = trace.to_string()
    println("trace: {text}")

    mut Machine { stack: left, steps: ran } = m
    mut total = 0
    while val Some(v) = left.pop() {
        total += v
    }
    println("ran {ran} steps, {failures} failed, top total {total}")
    // An exit code above 255 is cut to its low byte on Linux and macOS and kept whole on
    // Windows, so the code is taken modulo 256 to read the same everywhere.
    total % 256
}
