// Destructors on enums and on temporaries. An enum may implement `Drop`: its `drop` runs
// once per value, before the active variant's payload is released, and an enum with one
// moves even when every payload is `Copy`. A field read off a temporary whose type has a
// destructor (`open_log(1).lines.len()`) keeps the whole temporary alive to the end of the
// statement, where its destructor runs. Inside a `pool`, a `PoolAware` temporary the block
// only reads joins the block's release list, as a binding does.

enum Conn {
    Open(i32),
    Closed,
}

impl Conn {
    func port(&self) -> i32 {
        match self {
            Conn::Open(p) => p,
            Conn::Closed => 0
        }
    }
}

impl Drop for Conn {
    func drop(&mut self) {
        println("close conn {self.port()}")
    }
}

struct Log {
    lines: Vec<string>,
}

impl Drop for Log {
    func drop(&mut self) {
        println("flush log of {self.lines.len()} lines")
    }
}

func open_log(n: i32) -> Log {
    mut lines: Vec<string> = Vec::new()
    for i in 0..n {
        lines.push("line {i}")
    }
    Log { lines: lines }
}

struct Ticket {
    id: i32,
}

impl Ticket {
    func id(&self) -> i32 { self.id }
}

impl PoolAware for Ticket {
    func register_with_pool(&self, arena: &PoolHandle) {
        println("register ticket {self.id}")
    }
    func bulk_release(&mut self) {
        println("release ticket {self.id}")
    }
}

func serve(c: Conn) -> i32 {
    c.port()
}

func main() -> i32 {
    mut total = 0
    println("enum destructors:")
    {
        val a = Conn::Open(80)
        val idle = Conn::Closed
        // A by-value argument moves the connection; the callee's scope closes it.
        total += serve(Conn::Open(443))
        total += a.port()
    }

    println("a field read off a temporary:")
    total += open_log(2).lines.len() as i32
    total += open_log(3).lines.len() as i32

    println("temporaries in a pool:")
    pool {
        val kept = Ticket { id: 1 }
        total += Ticket { id: 2 }.id()
        total += Ticket { id: 3 }.id
        println("leaving the pool")
    }
    println("total = {total}")
    total % 256
}
