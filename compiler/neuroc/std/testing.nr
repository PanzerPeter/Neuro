// `std::testing`: what a `@test` function checks with beyond `assert`.

// Whether `actual` is within `tolerance` of `expected`. The difference is measured absolutely
// while `expected` is at most 1 in magnitude and relative to it above that, so one tolerance
// serves values near zero and large ones alike. Equal values are close, infinities included;
// NaN is close to nothing. Any float type serves, all three arguments the same one.
export func is_close<T: Float>(actual: T, expected: T, tolerance: T) -> bool {
    if actual == expected {
        return true
    }
    // `x - x` is 0 for a finite `x` and NaN for an infinity or a NaN, which only equality,
    // tested above, can match.
    if (actual - actual).is_nan() || (expected - expected).is_nan() {
        return false
    }
    val magnitude = expected.abs()
    val scale = if magnitude > 1.0 { magnitude } else { 1.0 }
    (actual - expected).abs() <= tolerance * scale
}

// Panic, naming both values, unless `actual` is within `tolerance` of `expected` as
// `is_close` measures it. The panic names the line that called `assert_close`.
@track_caller
export func assert_close<T: Float>(actual: T, expected: T, tolerance: T) {
    if !is_close(actual, expected, tolerance) {
        panic("assert_close: {actual} is not within {tolerance} of {expected}")
    }
}

// Whether every element of `actual` is within `tolerance` of the element of `expected` at the
// same position, as `is_close` measures it. The tensor form of `is_close`: both tensors have one
// shape, and an empty pair is close.
export func all_close<T: Float, S>(actual: &Tensor<T, S>, expected: &Tensor<T, S>, tolerance: T) -> bool {
    close_mask(actual, expected, tolerance).all()
}

// Panic, naming how many elements failed, unless `all_close` holds. The tensor form of
// `assert_close`; the panic names the line that called it.
@track_caller
export func assert_all_close<T: Float, S>(actual: &Tensor<T, S>, expected: &Tensor<T, S>, tolerance: T) {
    val failed = (~close_mask(actual, expected, tolerance)).count()
    if failed > 0 {
        panic("assert_all_close: {failed} elements are not within {tolerance} of the expected ones")
    }
}

// `is_close` element by element: equal elements are close, and otherwise both must be finite
// and within `tolerance * max(1, |expected|)`.
func close_mask<T: Float, S>(actual: &Tensor<T, S>, expected: &Tensor<T, S>, tolerance: T) -> Tensor<bool, S> {
    val equal = actual == expected
    val finite = ~((actual - actual).is_nan()) & ~((expected - expected).is_nan())
    val magnitude = expected.abs()
    val scale = (&magnitude > 1.0).select(&magnitude, 1.0)
    val within = (actual - expected).abs() <= scale * tolerance
    equal | (finite & within)
}

@test
func is_close_measures_by_magnitude() {
    assert(is_close(0.1, 0.10005, 0.001))
    assert(is_close(1000.0, 1000.5, 0.001))
    assert(!is_close(0.001, 0.002, 0.0001))
}

@test
func is_close_treats_infinity_and_nan_by_identity() {
    val inf = 1.0 / 0.0
    val nan = inf - inf
    assert(is_close(inf, inf, 0.0))
    assert(!is_close(5.0, inf, 1.0))
    assert(!is_close(-inf, inf, 1.0))
    assert(!is_close(nan, nan, 1.0))
}
