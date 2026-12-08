// Row reductions on the host: 200 rounds of a row `.sum(1)` and a row `.max(1)` over a
// [4096, 1024] f32 tensor, with one element bumped between rounds so no round can be
// hoisted. Every element is 0 to 3, so each row total stays below 2^24 and is exact in
// f32 whatever order it is added in, which lets the checksum match every row.

func main() -> i32 {
    mut x = Tensor::<f32, [4096, 1024]>::zeros()
    for i in 0..4096 {
        for j in 0..1024 {
            x[i, j] = ((i * 7 + j * 3) % 4) as f32
        }
    }
    mut checksum: i64 = 0
    for r in 0..200 {
        x[r, r] = 5.0f32
        val sums = x.sum(1)
        val maxes = x.max(1)
        checksum += sums[r] as i64 + maxes[r + 1] as i64
    }
    println("checksum = {checksum}")
    return 0
}
