// A warehouse ledger kept in integer tensors, one lane per product. Integration example:
// checked integer tensor arithmetic, a struct with tensor fields and its own `impl`, a `Vec`
// walked with `for`, `.sum()` over a tensor, and format specs. A debug build checks every
// `+ - * /` for overflow and every divisor for zero. The valuation is one long operator
// tree, and the compiler fuses it into a single loop that runs each check once.

struct Shift {
    name: string,
    received: Tensor<i64, [4]>,
    shipped: Tensor<i64, [4]>
}

impl Shift {
    // Units moved through the dock in either direction.
    func traffic(&self) -> i64 {
        (&self.received + &self.shipped).sum()
    }
}

// Stock on hand after a shift, valued in cents and split into whole cases. Each step is
// checked: a negative count or a zero case size fails at the operator that caused it.
func valuation(
    stock: &Tensor<i64, [4]>,
    shift: &Shift,
    cents: &Tensor<i64, [4]>,
    per_case: &Tensor<i64, [4]>
) -> Tensor<i64, [4]> {
    (stock + &shift.received - &shift.shipped) * cents / per_case
}

func main() -> i32 {
    mut stock: Tensor<i64, [4]> = [120, 40, 75, 300]
    val cents: Tensor<i64, [4]> = [250, 1299, 480, 35]
    val per_case: Tensor<i64, [4]> = [12, 4, 6, 50]

    mut shifts: Vec<Shift> = Vec::new()
    shifts.push(Shift { name: "early", received: [24, 0, 30, 150], shipped: [60, 12, 18, 200] })
    shifts.push(Shift { name: "late", received: [0, 16, 6, 0], shipped: [36, 20, 45, 125] })

    for shift in &shifts {
        val value = valuation(&stock, shift, &cents, &per_case)
        stock = &stock + &shift.received - &shift.shipped
        println("{shift.name:<6} traffic {shift.traffic():>4}  case value {value.sum():>6}")
    }
    println("left    [{stock[0]}, {stock[1]}, {stock[2]}, {stock[3]}]")
    return (stock.sum() % 256) as i32
}
