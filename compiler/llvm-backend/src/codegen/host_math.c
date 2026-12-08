// Host elementwise math: `.exp()`, `.log()`, `.tanh()`, `.sin()`, `.cos()`, `.erf()` and
// `.pow(p)` on `f32` and `f64`, linked into a module that calls one.
//
// Every function is within one unit in the last place of the exact result over its whole
// domain, and computes the same bits on every host: it uses only IEEE 754 operations
// (add, multiply, divide, fused multiply-add, conversions) and integer arithmetic, never the
// platform's C library. The C source is compiled with `-ffp-contract=off`, so no multiply and
// add is fused unless written as `__builtin_fma`, and nothing reassociates.
//
// No function branches on its data. Special inputs and range limits are handled by computing
// the general result and selecting over it, so an elementwise loop over a tensor runs the
// function in SIMD lanes, and the scalar and the vector form give the same bits.
//
// An `f32` function computes in `f64` and rounds once at the end, the way glibc's and Arm's
// optimized-routines' scalar `expf`, `logf`, `powf` and `sinf` do: every `f32` input is
// exact in `f64`, a subnormal one included, and its result range is inside `f64`'s normal
// range. An `f64` function carries the error-sensitive steps in double-double arithmetic.
//
// The `f64` `log`, `sin`, `cos` and `erf` kernels are fdlibm's (Sun Microsystems, 1993,
// freely redistributable), as musl carries them; the `f32` `sin` and `cos` polynomials are
// FreeBSD's. Argument reduction for `sin` and `cos` is exact integer arithmetic on the bits
// of 2/pi, for every finite input.
//
// Regenerate host_math.ll with tools/regen_gpu_runtime.sh.

#include <stdint.h>

typedef unsigned __int128 u128;

#define INLINE static inline __attribute__((always_inline))

INLINE uint64_t bits64(double x) {
    uint64_t u;
    __builtin_memcpy(&u, &x, sizeof u);
    return u;
}

INLINE double from_bits64(uint64_t u) {
    double x;
    __builtin_memcpy(&x, &u, sizeof x);
    return x;
}

INLINE uint32_t bits32(float x) {
    uint32_t u;
    __builtin_memcpy(&u, &x, sizeof u);
    return u;
}

// Data selects without control flow: a `?:` on a value lets the compiler branch around the
// arm it does not take, and a branch keeps a loop from running in SIMD lanes.
INLINE double sel(int64_t c, double a, double b) {
    uint64_t mask = -(uint64_t)(c != 0);
    return from_bits64((bits64(a) & mask) | (bits64(b) & ~mask));
}

INLINE float self(int64_t c, float a, float b) {
    uint32_t mask = -(uint32_t)(c != 0);
    uint32_t u = (bits32(a) & mask) | (bits32(b) & ~mask);
    float r;
    __builtin_memcpy(&r, &u, sizeof r);
    return r;
}

INLINE int64_t seli(int64_t c, int64_t a, int64_t b) {
    int64_t mask = -(int64_t)(c != 0);
    return (a & mask) | (b & ~mask);
}

INLINE double fma64(double a, double b, double c) { return __builtin_fma(a, b, c); }

// a * b + c rounded twice. The `f32` functions take it over `fma64`: double precision has
// bits to spare for an `f32` result, and a CPU without a fused multiply-add (a
// `--target-cpu generic` build) runs it at full speed instead of through a software `fma`.
INLINE double mad(double a, double b, double c) { return a * b + c; }

INLINE double abs64(double x) { return from_bits64(bits64(x) & 0x7fffffffffffffffull); }

INLINE double copysign64(double magnitude, double sign) {
    return from_bits64((bits64(magnitude) & 0x7fffffffffffffffull) |
                       (bits64(sign) & 0x8000000000000000ull));
}

// 2^k for k in [-1022, 1023].
INLINE double pow2(int64_t k) { return from_bits64((uint64_t)(k + 1023) << 52); }

// Round to the nearest integer, ties to even, for |x| < 2^51, as a double; `*k` gets the
// integer. NaN gives NaN and an unspecified `*k`.
#define SHIFT 0x1.8p52
INLINE double round_int(double x, int64_t *k) {
    double shifted = x + SHIFT;
    *k = (int64_t)(bits64(shifted) - bits64(SHIFT));
    return shifted - SHIFT;
}

// a + b as a double-double: `*lo` is the rounding error, exactly.
INLINE double two_sum(double a, double b, double *lo) {
    double s = a + b;
    double bb = s - a;
    *lo = (a - (s - bb)) + (b - bb);
    return s;
}

// a + b with |a| >= |b| (or a == 0), exactly as a double-double.
INLINE double fast_two_sum(double a, double b, double *lo) {
    double s = a + b;
    *lo = b - (s - a);
    return s;
}

#define LN2_HI 0x1.62e42fee00000p-1 /* 32 bits: k * LN2_HI is exact for |k| < 2^21 */
#define LN2_LO 0x1.a39ef35793c76p-33
#define INV_LN2 0x1.71547652b82fep0

// ---------------------------------------------------------------------------------------
// exp

// e^r - 1 - r for |r| <= 0.35, over r^2: the Taylor series to r^13, below 2^-57 relative.
INLINE double expm1_tail(double r) {
    double q = 0x1.6124613a86d09p-33;
    q = fma64(q, r, 0x1.1eed8eff8d898p-29);
    q = fma64(q, r, 0x1.ae64567f544e4p-26);
    q = fma64(q, r, 0x1.27e4fb7789f5cp-22);
    q = fma64(q, r, 0x1.71de3a556c734p-19);
    q = fma64(q, r, 0x1.a01a01a01a01ap-16);
    q = fma64(q, r, 0x1.a01a01a01a01ap-13);
    q = fma64(q, r, 0x1.6c16c16c16c17p-10);
    q = fma64(q, r, 0x1.1111111111111p-7);
    q = fma64(q, r, 0x1.5555555555555p-5);
    q = fma64(q, r, 0x1.5555555555555p-3);
    q = fma64(q, r, 0x1.0p-1);
    return q;
}

// e^(hi + lo) for a double-double argument with |lo| <= 2^-40 |hi| or so. Overflows to
// infinity and underflows through the subnormals to zero; NaN gives NaN.
INLINE double exp_dd(double hi, double lo) {
    // Past these limits the result is infinity or zero; clamping keeps 2^k representable.
    // A NaN fails both compares and stays NaN.
    int over = hi > 710.0, under = hi < -746.0;
    hi = sel(over, 710.0, hi);
    hi = sel(under, -746.0, hi);
    lo = sel(over | under, 0.0, lo);
    int64_t k;
    double kd = round_int(hi * INV_LN2, &k);
    // hi - kd * LN2_HI is exact: the product is, and the two are within a factor of two.
    double r_hi = hi - kd * LN2_HI;
    double r_err = lo - kd * LN2_LO;
    double r_lo;
    double r = two_sum(r_hi, r_err, &r_lo);
    // e^(r + r_lo) = 1 + r + r^2 q(r) + r_lo (1 + r), with 1 + r kept exact.
    double one_lo;
    double one = two_sum(1.0, r, &one_lo);
    double tail = fma64(r * r, expm1_tail(r), fma64(r_lo, r, r_lo)) + one_lo;
    double y = one + tail;
    // 2^k in two halves, each a normal double: the first product is exact and the second
    // rounds once, into the subnormals when the result is there.
    k = seli(hi != hi, 0, k);
    int64_t k1 = k >> 1;
    return y * pow2(k1) * pow2(k - k1);
}

double __neuro_exp_f64(double x) { return exp_dd(x, 0.0); }

// e^x in double precision for |x| inside f32's range, to 2^-32 relative: enough for an `f32`
// result. Overflows past 89 and is zero below -104, as e^x in `f32` is.
INLINE double exp_short(double x) {
    x = sel(x > 89.0, 89.0, x);
    x = sel(x < -104.0, -104.0, x);
    int64_t k;
    double kd = round_int(x * INV_LN2, &k);
    double r = (x - kd * LN2_HI) - kd * LN2_LO;
    double p = 0x1.a01a01a01a01ap-16;
    p = mad(p, r, 0x1.a01a01a01a01ap-13);
    p = mad(p, r, 0x1.6c16c16c16c17p-10);
    p = mad(p, r, 0x1.1111111111111p-7);
    p = mad(p, r, 0x1.5555555555555p-5);
    p = mad(p, r, 0x1.5555555555555p-3);
    p = mad(p, r, 0x1.0p-1);
    p = mad(p, r, 1.0);
    p = mad(p, r, 1.0);
    k = seli(x != x, 0, k);
    return p * pow2(k);
}

float __neuro_exp_f32(float x) { return (float)exp_short(x); }

// ---------------------------------------------------------------------------------------
// log

// x = 2^k m with m in [sqrt(2)/2, sqrt(2)), for a positive normal double. Returns m - 1,
// which is exact.
INLINE double log_reduce(double x, int64_t *k) {
    uint64_t u = bits64(x) + (0x3ff0000000000000ull - 0x3fe6a09e00000000ull);
    *k = (int64_t)(u >> 52) - 0x3ff;
    u = (u & 0x000fffffffffffffull) + 0x3fe6a09e00000000ull;
    return from_bits64(u) - 1.0;
}

// IEEE 754 log for what the general formula does not cover.
INLINE double log_special(double x, double y) {
    y = sel(x == __builtin_inf(), x, y);
    y = sel(x == 0.0, -__builtin_inf(), y);
    y = sel(x < 0.0, __builtin_nan(""), y);
    return sel(x != x, x, y);
}

double __neuro_log_f64(double x) {
    // A subnormal is scaled into the normal range first.
    int subnormal = x < 0x1p-1022;
    double scaled = sel(subnormal, x * 0x1p54, x);
    int64_t k;
    double f = log_reduce(scaled, &k);
    k -= seli(subnormal, 54, 0);
    // fdlibm: log(1 + f) = f - f^2/2 + s (f^2/2 + R(s^2)) with s = f / (2 + f).
    double hfsq = 0.5 * f * f;
    double s = f / (2.0 + f);
    double z = s * s;
    double w = z * z;
    double t1 = w * (0x1.999999997fa04p-2 +
                     w * (0x1.c71c51d8e78afp-3 + w * 0x1.39a09d078c69fp-3));
    double t2 = z * (0x1.5555555555593p-1 +
                     w * (0x1.2492494229359p-2 +
                          w * (0x1.7466496cb03dep-3 + w * 0x1.2f112df3e5244p-3)));
    double dk = (double)k;
    double y = s * (hfsq + (t2 + t1)) + dk * LN2_LO - hfsq + f + dk * LN2_HI;
    return log_special(x, y);
}

// log(x) in double precision for an `f32` input, to about 2^-52 relative.
INLINE double log_wide(double x) {
    int64_t k;
    double f = log_reduce(x, &k);
    // log(1 + f) = 2 atanh(s), s = f / (2 + f), |s| <= 0.1716: the series to s^13.
    double s = f / (2.0 + f);
    double z = s * s;
    double p = 0x1.3b13b13b13b14p-3;
    p = mad(p, z, 0x1.745d1745d1746p-3);
    p = mad(p, z, 0x1.c71c71c71c71cp-3);
    p = mad(p, z, 0x1.2492492492492p-2);
    p = mad(p, z, 0x1.999999999999ap-2);
    p = mad(p, z, 0x1.5555555555555p-1);
    double logm = mad(s, z * p, 2.0 * s);
    return mad((double)k, 0x1.62e42fefa39efp-1, logm);
}

float __neuro_log_f32(float x) {
    // Every `f32`, a subnormal included, is a normal `f64`.
    return (float)log_special(x, log_wide(x));
}

// ---------------------------------------------------------------------------------------
// sin, cos

// The bits of 2/pi, most significant first, after two words of zeros: bit i of 2/pi (the
// 2^-i place) is bit 127 + i of the stream.
static const uint64_t TWO_OVER_PI[22] = {
    0x0000000000000000ull, 0x0000000000000000ull, 0xa2f9836e4e441529ull,
    0xfc2757d1f534ddc0ull, 0xdb6295993c439041ull, 0xfe5163abdebbc561ull,
    0xb7246e3a424dd2e0ull, 0x06492eea09d1921cull, 0xfe1deb1cb129a73eull,
    0xe88235f52ebb4484ull, 0xe99c7026b45f7e41ull, 0x3991d639835339f4ull,
    0x9c845f8bbdf9283bull, 0x1ff897ffde05980full, 0xef2f118b5a0a6d1full,
    0x6d367ecf27cb09b7ull, 0x4f463f669e5fea2dull, 0x7527bac7ebe5f17bull,
    0x3d0739f78a5292eaull, 0x6bfb5fb11f8d5d08ull, 0x56033046fc7b6babull,
    0xf0cfbc209af4361dull,
};

// 64 bits of the stream from bit `at`, which is at most 64 * 20.
INLINE uint64_t two_over_pi_word(int64_t at) {
    int64_t word = at >> 6;
    unsigned shift = (unsigned)(at & 63);
    // `>> 1 >> (63 - shift)` is `>> (64 - shift)`, and zero when `shift` is zero.
    return (TWO_OVER_PI[word] << shift) | ((TWO_OVER_PI[word + 1] >> 1) >> (63 - shift));
}

#define PIO2_HI 0x1.921fb54442d18p0
#define PIO2_LO 0x1.1a62633145c07p-54

// |x| = (n + f) pi / 2 with n an integer and |f| <= 1/2, for a finite |x| >= 2^-27. Returns
// n mod 4 and r = f pi / 2 as `*r_hi + *r_lo`.
//
// |x| = M 2^E with M a 53-bit integer. Bits of 2/pi above 2^(1-E) multiply M into multiples
// of 4, which change nothing mod 4, so the 192 bits from there on give |x| 2/pi mod 4 as the
// low 192 bits of M times them, over 2^190, to 2^-137. The smallest |f| any double reaches is
// above 2^-62, so f keeps over 100 significant bits.
INLINE int64_t reduce_pio2(double x, double *r_hi, double *r_lo) {
    uint64_t u = bits64(x);
    int64_t e = (int64_t)((u >> 52) & 0x7ff) - 1075;
    uint64_t m = (u & 0x000fffffffffffffull) | 0x0010000000000000ull;
    // Inputs below 2^-27 take another path; the clamp keeps their reads in the table.
    e = seli(e < -80, -80, e);
    int64_t at = 126 + e;
    uint64_t w0 = two_over_pi_word(at), w1 = two_over_pi_word(at + 64),
             w2 = two_over_pi_word(at + 128);
    u128 p2 = (u128)m * w2, p1 = (u128)m * w1;
    u128 mid = (p2 >> 64) + (uint64_t)p1;
    uint64_t l0 = (uint64_t)p2, l1 = (uint64_t)mid;
    uint64_t l2 = (uint64_t)(mid >> 64) + (uint64_t)(p1 >> 64) + m * w0;
    // n rounds the top two bits; the rest, times 4, is f as a signed 192-bit fraction.
    int64_t n = (int64_t)((l2 + (1ull << 61)) >> 62);
    uint64_t g2 = (l2 << 2) | (l1 >> 62), g1 = (l1 << 2) | (l0 >> 62), g0 = l0 << 2;
    int negative = (int64_t)g2 < 0;
    // |f|, as the one's complement: one unit in 2^-192 off, far below what is kept.
    uint64_t flip = -(uint64_t)negative;
    uint64_t a2 = g2 ^ flip, a1 = g1 ^ flip, a0 = g0 ^ flip;
    // Normalize so the top word's top bit is set: |f| >= 2^-62 keeps a2 nonzero.
    unsigned lz = (unsigned)__builtin_clzll(a2 | 1);
    uint64_t n2 = (a2 << lz) | ((a1 >> 1) >> (63 - lz));
    uint64_t n1 = (a1 << lz) | ((a0 >> 1) >> (63 - lz));
    double scale = pow2(-(int64_t)lz);
    double f_hi = (double)(n2 >> 11) * 0x1p-53 * scale;
    double f_lo = (double)(((n2 & 0x7ff) << 42) | (n1 >> 22)) * 0x1p-106 * scale;
    double hi = f_hi * PIO2_HI;
    double lo = fma64(f_hi, PIO2_HI, -hi) + fma64(f_hi, PIO2_LO, f_lo * PIO2_HI);
    hi = fast_two_sum(hi, lo, &lo);
    double sign = sel(negative != (x < 0.0), -1.0, 1.0);
    *r_hi = hi * sign;
    *r_lo = lo * sign;
    return seli(x < 0.0, -n, n);
}

// fdlibm's kernels on r = hi + lo, |r| <= pi/4.
INLINE double sin_kernel(double x, double y) {
    double z = x * x, w = z * z;
    double r = 0x1.111111110f8a6p-7 + z * (-0x1.a01a019c161d5p-13 + z * 0x1.71de357b1fe7dp-19) +
               z * w * (-0x1.ae5e68a2b9cebp-26 + z * 0x1.5d93a5acfd57cp-33);
    double v = z * x;
    return x - ((z * (0.5 * y - v * r) - y) - v * -0x1.5555555555549p-3);
}

INLINE double cos_kernel(double x, double y) {
    double z = x * x, w = z * z;
    double r = z * (0x1.555555555554cp-5 + z * (-0x1.6c16c16c15177p-10 + z * 0x1.a01a019cb159p-16)) +
               w * w * (-0x1.27e4f809c52adp-22 + z * (0x1.1ee9ebdb4b1c4p-29 + z * -0x1.8fae9be8838d4p-37));
    double hz = 0.5 * z;
    double v = 1.0 - hz;
    return v + (((1.0 - v) - hz) + (z * r - x * y));
}

// sin(x) when `cosine` is 0, cos(x) when it is 1: cos(x) is sin(x + pi/2), one quadrant on.
INLINE double sin_cos_f64(double x, int64_t cosine) {
    double hi, lo;
    int64_t n = reduce_pio2(x, &hi, &lo) + cosine;
    double s = sin_kernel(hi, lo), c = cos_kernel(hi, lo);
    double y = sel(n & 1, c, s);
    y = sel(n & 2, -y, y);
    // Below 2^-27, sin(x) rounds to x and cos(x) to 1.
    int tiny = abs64(x) < 0x1p-27;
    y = sel(tiny, cosine ? 1.0 : x, y);
    // An infinity or NaN gives NaN.
    return sel((bits64(x) & 0x7ff0000000000000ull) == 0x7ff0000000000000ull, x - x, y);
}

double __neuro_sin_f64(double x) { return sin_cos_f64(x, 0); }
double __neuro_cos_f64(double x) { return sin_cos_f64(x, 1); }

// For each `f32` biased exponent, the 87 bits of 2/pi from bit 1 - E on (E = exponent - 150,
// clamped to -126) as three 29-bit pieces, each a double scaled so that M times it, for a 24-bit
// M, is exact and the three products sum to |x| 2/pi mod 4 (the bits above the window add
// multiples of 4).
static const double TWO_OVER_PI_F32[256][3] = {
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0x1.0000000000000p-85},
    {0.0, 0.0, 0x1.0000000000000p-84},
    {0.0, 0.0, 0x1.4000000000000p-83},
    {0.0, 0.0, 0x1.4000000000000p-82},
    {0.0, 0.0, 0x1.4000000000000p-81},
    {0.0, 0.0, 0x1.4000000000000p-80},
    {0.0, 0.0, 0x1.4400000000000p-79},
    {0.0, 0.0, 0x1.4400000000000p-78},
    {0.0, 0.0, 0x1.4500000000000p-77},
    {0.0, 0.0, 0x1.4580000000000p-76},
    {0.0, 0.0, 0x1.45c0000000000p-75},
    {0.0, 0.0, 0x1.45e0000000000p-74},
    {0.0, 0.0, 0x1.45f0000000000p-73},
    {0.0, 0.0, 0x1.45f0000000000p-72},
    {0.0, 0.0, 0x1.45f0000000000p-71},
    {0.0, 0.0, 0x1.45f2000000000p-70},
    {0.0, 0.0, 0x1.45f3000000000p-69},
    {0.0, 0.0, 0x1.45f3000000000p-68},
    {0.0, 0.0, 0x1.45f3000000000p-67},
    {0.0, 0.0, 0x1.45f3000000000p-66},
    {0.0, 0.0, 0x1.45f3000000000p-65},
    {0.0, 0.0, 0x1.45f3000000000p-64},
    {0.0, 0.0, 0x1.45f3040000000p-63},
    {0.0, 0.0, 0x1.45f3060000000p-62},
    {0.0, 0.0, 0x1.45f3060000000p-61},
    {0.0, 0.0, 0x1.45f3068000000p-60},
    {0.0, 0.0, 0x1.45f306c000000p-59},
    {0.0, 0.0, 0x1.45f306c000000p-58},
    {0.0, 0.0, 0x1.45f306d000000p-57},
    {0.0, 0x1.0000000000000p-56, 0x1.17cc1b6000000p-58},
    {0.0, 0x1.0000000000000p-55, 0x1.17cc1b7000000p-57},
    {0.0, 0x1.4000000000000p-54, 0x1.7cc1b70000000p-60},
    {0.0, 0x1.4000000000000p-53, 0x1.7cc1b70000000p-59},
    {0.0, 0x1.4000000000000p-52, 0x1.7cc1b72000000p-58},
    {0.0, 0x1.4000000000000p-51, 0x1.7cc1b72000000p-57},
    {0.0, 0x1.4400000000000p-50, 0x1.f306dc8000000p-58},
    {0.0, 0x1.4400000000000p-49, 0x1.f306dc9000000p-57},
    {0.0, 0x1.4500000000000p-48, 0x1.e60db93000000p-57},
    {0.0, 0x1.4580000000000p-47, 0x1.cc1b727000000p-57},
    {0.0, 0x1.45c0000000000p-46, 0x1.9836e4e000000p-57},
    {0.0, 0x1.45e0000000000p-45, 0x1.306dc9c000000p-57},
    {0.0, 0x1.45f0000000000p-44, 0x1.836e4e4000000p-59},
    {0.0, 0x1.45f0000000000p-43, 0x1.836e4e4000000p-58},
    {0.0, 0x1.45f0000000000p-42, 0x1.836e4e4000000p-57},
    {0.0, 0x1.45f2000000000p-41, 0x1.06dc9c8000000p-57},
    {0.0, 0x1.45f3000000000p-40, 0x1.b727220000000p-62},
    {0.0, 0x1.45f3000000000p-39, 0x1.b727220000000p-61},
    {0.0, 0x1.45f3000000000p-38, 0x1.b727220000000p-60},
    {0.0, 0x1.45f3000000000p-37, 0x1.b727220000000p-59},
    {0.0, 0x1.45f3000000000p-36, 0x1.b727220000000p-58},
    {0.0, 0x1.45f3000000000p-35, 0x1.b727220000000p-57},
    {0.0, 0x1.45f3040000000p-34, 0x1.6e4e441000000p-57},
    {0.0, 0x1.45f3060000000p-33, 0x1.b939104000000p-58},
    {0.0, 0x1.45f3060000000p-32, 0x1.b939105000000p-57},
    {0.0, 0x1.45f3068000000p-31, 0x1.727220a000000p-57},
    {0.0, 0x1.45f306c000000p-30, 0x1.c9c882a000000p-58},
    {0.0, 0x1.45f306c000000p-29, 0x1.c9c882a000000p-57},
    {0.0, 0x1.45f306d000000p-28, 0x1.9391054000000p-57},
    {0x1.0000000000000p-27, 0x1.17cc1b6000000p-29, 0x1.27220a9000000p-57},
    {0x1.0000000000000p-26, 0x1.17cc1b7000000p-28, 0x1.3910548000000p-59},
    {0x1.4000000000000p-25, 0x1.7cc1b70000000p-31, 0x1.391054a000000p-58},
    {0x1.4000000000000p-24, 0x1.7cc1b70000000p-30, 0x1.391054a000000p-57},
    {0x1.4000000000000p-23, 0x1.7cc1b72000000p-29, 0x1.c882a50000000p-59},
    {0x1.4000000000000p-22, 0x1.7cc1b72000000p-28, 0x1.c882a52000000p-58},
    {0x1.4400000000000p-21, 0x1.f306dc8000000p-29, 0x1.c882a53000000p-57},
    {0x1.4400000000000p-20, 0x1.f306dc9000000p-28, 0x1.91054a7000000p-57},
    {0x1.4500000000000p-19, 0x1.e60db93000000p-28, 0x1.220a94f000000p-57},
    {0x1.4580000000000p-18, 0x1.cc1b727000000p-28, 0x1.1054a7c000000p-59},
    {0x1.45c0000000000p-17, 0x1.9836e4e000000p-28, 0x1.1054a7e000000p-58},
    {0x1.45e0000000000p-16, 0x1.306dc9c000000p-28, 0x1.1054a7f000000p-57},
    {0x1.45f0000000000p-15, 0x1.836e4e4000000p-30, 0x1.054a7f0000000p-60},
    {0x1.45f0000000000p-14, 0x1.836e4e4000000p-29, 0x1.054a7f0000000p-59},
    {0x1.45f0000000000p-13, 0x1.836e4e4000000p-28, 0x1.054a7f0000000p-58},
    {0x1.45f2000000000p-12, 0x1.06dc9c8000000p-28, 0x1.054a7f0000000p-57},
    {0x1.45f3000000000p-11, 0x1.b727220000000p-33, 0x1.529fc20000000p-62},
    {0x1.45f3000000000p-10, 0x1.b727220000000p-32, 0x1.529fc20000000p-61},
    {0x1.45f3000000000p-9, 0x1.b727220000000p-31, 0x1.529fc20000000p-60},
    {0x1.45f3000000000p-8, 0x1.b727220000000p-30, 0x1.529fc24000000p-59},
    {0x1.45f3000000000p-7, 0x1.b727220000000p-29, 0x1.529fc26000000p-58},
    {0x1.45f3000000000p-6, 0x1.b727220000000p-28, 0x1.529fc27000000p-57},
    {0x1.45f3040000000p-5, 0x1.6e4e441000000p-28, 0x1.4a7f09c000000p-58},
    {0x1.45f3060000000p-4, 0x1.b939104000000p-29, 0x1.4a7f09d000000p-57},
    {0x1.45f3060000000p-3, 0x1.b939105000000p-28, 0x1.29fc274000000p-58},
    {0x1.45f3068000000p-2, 0x1.727220a000000p-28, 0x1.29fc275000000p-57},
    {0x1.45f306c000000p-1, 0x1.c9c882a000000p-29, 0x1.4fe13a8000000p-59},
    {0x1.45f306c000000p+0, 0x1.c9c882a000000p-28, 0x1.4fe13aa000000p-58},
    {0x1.45f306d000000p+1, 0x1.9391054000000p-28, 0x1.4fe13ab000000p-57},
    {0x1.17cc1b6000000p+0, 0x1.27220a9000000p-28, 0x1.3f84eae000000p-58},
    {0x1.17cc1b7000000p+1, 0x1.3910548000000p-30, 0x1.3f84eaf000000p-57},
    {0x1.7cc1b70000000p-2, 0x1.391054a000000p-29, 0x1.fc2757c000000p-59},
    {0x1.7cc1b70000000p-1, 0x1.391054a000000p-28, 0x1.fc2757c000000p-58},
    {0x1.7cc1b72000000p+0, 0x1.c882a50000000p-30, 0x1.fc2757d000000p-57},
    {0x1.7cc1b72000000p+1, 0x1.c882a52000000p-29, 0x1.f84eafa000000p-57},
    {0x1.f306dc8000000p+0, 0x1.c882a53000000p-28, 0x1.f09d5f4000000p-57},
    {0x1.f306dc9000000p+1, 0x1.91054a7000000p-28, 0x1.e13abe8000000p-57},
    {0x1.e60db93000000p+1, 0x1.220a94f000000p-28, 0x1.c2757d1000000p-57},
    {0x1.cc1b727000000p+1, 0x1.1054a7c000000p-30, 0x1.84eafa3000000p-57},
    {0x1.9836e4e000000p+1, 0x1.1054a7e000000p-29, 0x1.09d5f47000000p-57},
    {0x1.306dc9c000000p+1, 0x1.1054a7f000000p-28, 0x1.3abe8f0000000p-61},
    {0x1.836e4e4000000p-1, 0x1.054a7f0000000p-31, 0x1.3abe8f8000000p-60},
    {0x1.836e4e4000000p+0, 0x1.054a7f0000000p-30, 0x1.3abe8f8000000p-59},
    {0x1.836e4e4000000p+1, 0x1.054a7f0000000p-29, 0x1.3abe8fa000000p-58},
    {0x1.06dc9c8000000p+1, 0x1.054a7f0000000p-28, 0x1.3abe8fa000000p-57},
    {0x1.b727220000000p-4, 0x1.529fc20000000p-33, 0x1.d5f47d4000000p-59},
    {0x1.b727220000000p-3, 0x1.529fc20000000p-32, 0x1.d5f47d4000000p-58},
    {0x1.b727220000000p-2, 0x1.529fc20000000p-31, 0x1.d5f47d4000000p-57},
    {0x1.b727220000000p-1, 0x1.529fc24000000p-30, 0x1.abe8fa9000000p-57},
    {0x1.b727220000000p+0, 0x1.529fc26000000p-29, 0x1.57d1f53000000p-57},
    {0x1.b727220000000p+1, 0x1.529fc27000000p-28, 0x1.5f47d4c000000p-58},
    {0x1.6e4e441000000p+1, 0x1.4a7f09c000000p-29, 0x1.5f47d4d000000p-57},
    {0x1.b939104000000p+0, 0x1.4a7f09d000000p-28, 0x1.7d1f534000000p-58},
    {0x1.b939105000000p+1, 0x1.29fc274000000p-29, 0x1.7d1f534000000p-57},
    {0x1.727220a000000p+1, 0x1.29fc275000000p-28, 0x1.f47d4d2000000p-58},
    {0x1.c9c882a000000p+0, 0x1.4fe13a8000000p-30, 0x1.f47d4d3000000p-57},
    {0x1.c9c882a000000p+1, 0x1.4fe13aa000000p-29, 0x1.e8fa9a6000000p-57},
    {0x1.9391054000000p+1, 0x1.4fe13ab000000p-28, 0x1.d1f534d000000p-57},
    {0x1.27220a9000000p+1, 0x1.3f84eae000000p-29, 0x1.a3ea69b000000p-57},
    {0x1.3910548000000p-1, 0x1.3f84eaf000000p-28, 0x1.47d4d37000000p-57},
    {0x1.391054a000000p+0, 0x1.fc2757c000000p-30, 0x1.1f534dc000000p-58},
    {0x1.391054a000000p+1, 0x1.fc2757c000000p-29, 0x1.1f534dd000000p-57},
    {0x1.c882a50000000p-1, 0x1.fc2757d000000p-28, 0x1.f534dd8000000p-60},
    {0x1.c882a52000000p+0, 0x1.f84eafa000000p-28, 0x1.f534ddc000000p-59},
    {0x1.c882a53000000p+1, 0x1.f09d5f4000000p-28, 0x1.f534ddc000000p-58},
    {0x1.91054a7000000p+1, 0x1.e13abe8000000p-28, 0x1.f534ddc000000p-57},
    {0x1.220a94f000000p+1, 0x1.c2757d1000000p-28, 0x1.ea69bb8000000p-57},
    {0x1.1054a7c000000p-1, 0x1.84eafa3000000p-28, 0x1.d4d3770000000p-57},
    {0x1.1054a7e000000p+0, 0x1.09d5f47000000p-28, 0x1.a9a6ee0000000p-57},
    {0x1.1054a7f000000p+1, 0x1.3abe8f0000000p-32, 0x1.534ddc0000000p-57},
    {0x1.054a7f0000000p-2, 0x1.3abe8f8000000p-31, 0x1.4d37702000000p-58},
    {0x1.054a7f0000000p-1, 0x1.3abe8f8000000p-30, 0x1.4d37703000000p-57},
    {0x1.054a7f0000000p+0, 0x1.3abe8fa000000p-29, 0x1.34ddc0c000000p-58},
    {0x1.054a7f0000000p+1, 0x1.3abe8fa000000p-28, 0x1.34ddc0d000000p-57},
    {0x1.529fc20000000p-4, 0x1.d5f47d4000000p-30, 0x1.a6ee06c000000p-59},
    {0x1.529fc20000000p-3, 0x1.d5f47d4000000p-29, 0x1.a6ee06c000000p-58},
    {0x1.529fc20000000p-2, 0x1.d5f47d4000000p-28, 0x1.a6ee06d000000p-57},
    {0x1.529fc24000000p-1, 0x1.abe8fa9000000p-28, 0x1.4ddc0db000000p-57},
    {0x1.529fc26000000p+0, 0x1.57d1f53000000p-28, 0x1.377036c000000p-58},
    {0x1.529fc27000000p+1, 0x1.5f47d4c000000p-29, 0x1.377036d000000p-57},
    {0x1.4a7f09c000000p+0, 0x1.5f47d4d000000p-28, 0x1.bb81b6c000000p-59},
    {0x1.4a7f09d000000p+1, 0x1.7d1f534000000p-29, 0x1.bb81b6c000000p-58},
    {0x1.29fc274000000p+0, 0x1.7d1f534000000p-28, 0x1.bb81b6c000000p-57},
    {0x1.29fc275000000p+1, 0x1.f47d4d2000000p-29, 0x1.77036d8000000p-57},
    {0x1.4fe13a8000000p-1, 0x1.f47d4d3000000p-28, 0x1.dc0db62000000p-58},
    {0x1.4fe13aa000000p+0, 0x1.e8fa9a6000000p-28, 0x1.dc0db62000000p-57},
    {0x1.4fe13ab000000p+1, 0x1.d1f534d000000p-28, 0x1.b81b6c5000000p-57},
    {0x1.3f84eae000000p+0, 0x1.a3ea69b000000p-28, 0x1.7036d8a000000p-57},
    {0x1.3f84eaf000000p+1, 0x1.47d4d37000000p-28, 0x1.c0db628000000p-58},
    {0x1.fc2757c000000p-1, 0x1.1f534dc000000p-29, 0x1.c0db629000000p-57},
    {0x1.fc2757c000000p+0, 0x1.1f534dd000000p-28, 0x1.81b6c52000000p-57},
    {0x1.fc2757d000000p+1, 0x1.f534dd8000000p-31, 0x1.036d8a5000000p-57},
    {0x1.f84eafa000000p+1, 0x1.f534ddc000000p-30, 0x1.b6c5280000000p-63},
    {0x1.f09d5f4000000p+1, 0x1.f534ddc000000p-29, 0x1.b6c52a0000000p-62},
    {0x1.e13abe8000000p+1, 0x1.f534ddc000000p-28, 0x1.b6c52b0000000p-61},
    {0x1.c2757d1000000p+1, 0x1.ea69bb8000000p-28, 0x1.b6c52b0000000p-60},
    {0x1.84eafa3000000p+1, 0x1.d4d3770000000p-28, 0x1.b6c52b0000000p-59},
    {0x1.09d5f47000000p+1, 0x1.a9a6ee0000000p-28, 0x1.b6c52b2000000p-58},
    {0x1.3abe8f0000000p-3, 0x1.534ddc0000000p-28, 0x1.b6c52b3000000p-57},
    {0x1.3abe8f8000000p-2, 0x1.4d37702000000p-29, 0x1.6d8a566000000p-57},
    {0x1.3abe8f8000000p-1, 0x1.4d37703000000p-28, 0x1.b629598000000p-58},
    {0x1.3abe8fa000000p+0, 0x1.34ddc0c000000p-29, 0x1.b629599000000p-57},
    {0x1.3abe8fa000000p+1, 0x1.34ddc0d000000p-28, 0x1.6c52b32000000p-57},
    {0x1.d5f47d4000000p-1, 0x1.a6ee06c000000p-30, 0x1.b14acc8000000p-58},
    {0x1.d5f47d4000000p+0, 0x1.a6ee06c000000p-29, 0x1.b14acc9000000p-57},
    {0x1.d5f47d4000000p+1, 0x1.a6ee06d000000p-28, 0x1.6295993000000p-57},
    {0x1.abe8fa9000000p+1, 0x1.4ddc0db000000p-28, 0x1.8a5664e000000p-58},
    {0x1.57d1f53000000p+1, 0x1.377036c000000p-29, 0x1.8a5664f000000p-57},
    {0x1.5f47d4c000000p+0, 0x1.377036d000000p-28, 0x1.14acc9e000000p-57},
    {0x1.5f47d4d000000p+1, 0x1.bb81b6c000000p-30, 0x1.4acc9e0000000p-60},
    {0x1.7d1f534000000p+0, 0x1.bb81b6c000000p-29, 0x1.4acc9e0000000p-59},
    {0x1.7d1f534000000p+1, 0x1.bb81b6c000000p-28, 0x1.4acc9e2000000p-58},
    {0x1.f47d4d2000000p+0, 0x1.77036d8000000p-28, 0x1.4acc9e2000000p-57},
    {0x1.f47d4d3000000p+1, 0x1.dc0db62000000p-29, 0x1.2b32788000000p-58},
    {0x1.e8fa9a6000000p+1, 0x1.dc0db62000000p-28, 0x1.2b32788000000p-57},
    {0x1.d1f534d000000p+1, 0x1.b81b6c5000000p-28, 0x1.5993c40000000p-59},
    {0x1.a3ea69b000000p+1, 0x1.7036d8a000000p-28, 0x1.5993c42000000p-58},
    {0x1.47d4d37000000p+1, 0x1.c0db628000000p-29, 0x1.5993c43000000p-57},
    {0x1.1f534dc000000p+0, 0x1.c0db629000000p-28, 0x1.664f10e000000p-58},
    {0x1.1f534dd000000p+1, 0x1.81b6c52000000p-28, 0x1.664f10e000000p-57},
    {0x1.f534dd8000000p-2, 0x1.036d8a5000000p-28, 0x1.993c438000000p-58},
    {0x1.f534ddc000000p-1, 0x1.b6c5280000000p-34, 0x1.993c439000000p-57},
    {0x1.f534ddc000000p+0, 0x1.b6c52a0000000p-33, 0x1.3278872000000p-57},
    {0x1.f534ddc000000p+1, 0x1.b6c52b0000000p-32, 0x1.93c4390000000p-59},
    {0x1.ea69bb8000000p+1, 0x1.b6c52b0000000p-31, 0x1.93c4390000000p-58},
    {0x1.d4d3770000000p+1, 0x1.b6c52b0000000p-30, 0x1.93c4390000000p-57},
    {0x1.a9a6ee0000000p+1, 0x1.b6c52b2000000p-29, 0x1.2788720000000p-57},
    {0x1.534ddc0000000p+1, 0x1.b6c52b3000000p-28, 0x1.3c43904000000p-59},
    {0x1.4d37702000000p+0, 0x1.6d8a566000000p-28, 0x1.3c43904000000p-58},
    {0x1.4d37703000000p+1, 0x1.b629598000000p-29, 0x1.3c43904000000p-57},
    {0x1.34ddc0c000000p+0, 0x1.b629599000000p-28, 0x1.e21c820000000p-59},
    {0x1.34ddc0d000000p+1, 0x1.6c52b32000000p-28, 0x1.e21c820000000p-58},
};

// The `f32` form of reduce_pio2: |x| = M 2^E with M a 24-bit integer. Every product with a
// table piece is exact, the first is taken mod 4 exactly, and the window's truncation leaves
// f off by 2^-61 at most, far below any float's |f| (the f32 tests run all of them).
INLINE int64_t reduce_pio2_f32(float x, double *r) {
    uint32_t u = bits32(x);
    uint32_t exponent = (u >> 23) & 0xff;
    double m = (double)(int32_t)((u & 0x7fffff) | 0x800000);
    const double *w = TWO_OVER_PI_F32[exponent];
    double t0 = m * w[0], t1 = m * w[1], t2 = m * w[2];
    int64_t k;
    t0 -= 4.0 * round_int(t0 * 0.25, &k);
    // n is the nearest integer to t0 + t1; f = (t0 - n) + t1 + t2 rounds relative to f itself.
    int64_t n;
    double nd = round_int(t0 + t1, &n);
    double f = ((t0 - nd) + t1) + t2;
    *r = sel(x < 0.0f, -f, f) * PIO2_HI;
    return seli(x < 0.0f, -n, n);
}

INLINE float sin_cos_f32(float x, int64_t cosine) {
    double r;
    int64_t n = reduce_pio2_f32(x, &r) + cosine;
    double z = r * r, w = z * z;
    // FreeBSD's __kernel_sindf and __kernel_cosdf, 2^-37 or better on |r| <= pi/4.
    double s = r + r * z * (-0x1.5555554cbac77p-3 + z * 0x1.11110896efbb2p-7) +
               r * z * w * (-0x1.a00f9e2cae774p-13 + z * 0x1.6cd878c3b46a7p-19);
    double c = 1.0 + z * -0x1.ffffffd0c5e81p-2 + w * 0x1.55553e1053a42p-5 +
               w * z * (-0x1.6c087e80f1e27p-10 + z * 0x1.99342e0ee5069p-16);
    double y = sel(n & 1, c, s);
    y = sel(n & 2, -y, y);
    // Below 2^-12, sin(x) rounds to x and cos(x) to 1.
    int tiny = __builtin_fabsf(x) < 0x1p-12f;
    float result = (float)y;
    result = self(tiny, cosine ? 1.0f : x, result);
    return self((bits32(x) & 0x7f800000) == 0x7f800000, x - x, result);
}

float __neuro_sin_f32(float x) { return sin_cos_f32(x, 0); }
float __neuro_cos_f32(float x) { return sin_cos_f32(x, 1); }

// ---------------------------------------------------------------------------------------
// tanh

double __neuro_tanh_f64(double x) {
    // tanh|x| = u / (u + 2) with u = e^(2|x|) - 1. Past 22 it rounds to 1.
    double a = abs64(x);
    a = sel(a > 22.0, 22.0, a);
    double t = 2.0 * a;
    int64_t k;
    double kd = round_int(t * INV_LN2, &k);
    double r_hi = t - kd * LN2_HI;
    double r_err = -kd * LN2_LO;
    double r_lo;
    double r = two_sum(r_hi, r_err, &r_lo);
    // e^r - 1 as a double-double.
    double em_lo;
    double em = fast_two_sum(r, fma64(r * r, expm1_tail(r), fma64(r_lo, r, r_lo)), &em_lo);
    // u = 2^k (e^r - 1) + (2^k - 1), every step a double-double.
    k = seli(a != a, 0, k);
    double scale = pow2(k);
    double a_lo;
    double a_hi = two_sum(scale, -1.0, &a_lo);
    double u_lo;
    double u = two_sum(em * scale, a_hi, &u_lo);
    u_lo += em_lo * scale + a_lo;
    u = fast_two_sum(u, u_lo, &u_lo);
    // u / (u + 2), with the quotient's remainder computed exactly.
    double d_lo;
    double d = two_sum(u, 2.0, &d_lo);
    d_lo += u_lo;
    double q = u / d;
    double rem = fma64(-q, d, u) + (u_lo - q * d_lo);
    double y = q + rem / d;
    return copysign64(y, x);
}

float __neuro_tanh_f32(float x) {
    double a = __builtin_fabsf(x);
    // Past 10, tanh rounds to 1 in `f32`.
    a = sel(a > 10.0, 10.0, a);
    double t = 2.0 * a;
    int64_t k;
    double kd = round_int(t * INV_LN2, &k);
    double r = (t - kd * LN2_HI) - kd * LN2_LO;
    // e^r - 1 to 2^-32 relative: the series to r^9.
    double q = 0x1.71de3a556c734p-19;
    q = mad(q, r, 0x1.a01a01a01a01ap-16);
    q = mad(q, r, 0x1.a01a01a01a01ap-13);
    q = mad(q, r, 0x1.6c16c16c16c17p-10);
    q = mad(q, r, 0x1.1111111111111p-7);
    q = mad(q, r, 0x1.5555555555555p-5);
    q = mad(q, r, 0x1.5555555555555p-3);
    q = mad(q, r, 0x1.0p-1);
    double em = mad(r * r, q, r);
    k = seli(a != a, 0, k);
    double scale = pow2(k);
    double u = mad(em, scale, scale - 1.0);
    float y = (float)(u / (u + 2.0));
    return __builtin_copysignf(y, x);
}

// ---------------------------------------------------------------------------------------
// erf

// fdlibm's erf. Below 1.25, erf(x) = A + B P(t) / Q(t), one rational in each of two ranges;
// from there to 6, 1 - erfc(x) with erfc(x) = e^(-x^2 - 0.5625 + R(1/x^2) / S(1/x^2)) / x;
// past 6 it rounds to 1. Both forms are computed and one selected.
double __neuro_erf_f64(double x) {
    double a = abs64(x);
    double sign = copysign64(1.0, x);
    // Below 0.84375 (or NaN): x + x P(x^2) / Q(x^2). Below 1.25: erx + P(|x| - 1) / Q(|x| - 1).
    int small = !(a >= 0.84375);
    double t = sel(small, x * x, a - 1.0);
#define PICK(s, b) sel(small, s, b)
    double p = PICK(0.0, -0x1.1bf380a96073fp-9);
    p = fma64(p, t, PICK(0.0, 0x1.22a36599795ebp-5));
    p = fma64(p, t, PICK(-0x1.8ead6120016acp-16, -0x1.c63983d3e28ecp-4));
    p = fma64(p, t, PICK(-0x1.7a291236668e4p-8, 0x1.45fca805120e4p-2));
    p = fma64(p, t, PICK(-0x1.d2a51dbd7194fp-6, -0x1.7d240fbb8c3f1p-2));
    p = fma64(p, t, PICK(-0x1.4cd7d691cb913p-2, 0x1.a8d00ad92b34dp-2));
    p = fma64(p, t, PICK(0x1.06eba8214db68p-3, -0x1.359b8bef77538p-9));
    double q = PICK(0.0, 0x1.88b545735151dp-7);
    q = fma64(q, t, PICK(-0x1.09c4342a26120p-18, 0x1.bedc26b51dd1cp-7));
    q = fma64(q, t, PICK(0x1.15dc9221c1a10p-13, 0x1.02660e763351fp-3));
    q = fma64(q, t, PICK(0x1.4d022c4d36b0fp-8, 0x1.2635cd99fe9a7p-4));
    q = fma64(q, t, PICK(0x1.0a54c5536cebap-4, 0x1.14af092eb6f33p-1));
    q = fma64(q, t, PICK(0x1.97779cddadc09p-2, 0x1.b3e6618eee323p-4));
    q = fma64(q, t, 1.0);
#undef PICK
    double ratio = p / q;
    double near = sel(small, fma64(x, ratio, x), sign * (0x1.b0ac160000000p-1 + ratio));
    // 1.25 to 6: R / S in 1/x^2, one coefficient set below 1/0.35 and one above.
    double b = sel(a > 6.0, 6.0, a);
    b = sel(b < 1.25, 1.25, b);
    double s = 1.0 / (b * b);
    int mid = b < 0x1.6db6dp1;
#define PICK(m, h) sel(mid, m, h)
    double rr = PICK(-0x1.3a0efc69ac25cp3, 0.0);
    rr = fma64(rr, s, PICK(-0x1.4526557e4d2f2p6, -0x1.e384e9bdc383fp8));
    rr = fma64(rr, s, PICK(-0x1.7135cebccabb2p7, -0x1.004616a2e5992p10));
    rr = fma64(rr, s, PICK(-0x1.44cb184282266p7, -0x1.3ec881375f228p9));
    rr = fma64(rr, s, PICK(-0x1.f300ae4cba38dp5, -0x1.4145d43c5ed98p7));
    rr = fma64(rr, s, PICK(-0x1.51e0441b0e726p3, -0x1.1c209555f995ap4));
    rr = fma64(rr, s, PICK(-0x1.63416e4ba7360p-1, -0x1.993ba70c285dep-1));
    rr = fma64(rr, s, PICK(-0x1.43412600d6435p-7, -0x1.4341239e86f4ap-7));
    double ss = PICK(-0x1.eeff2ee749a62p-5, 0.0);
    ss = fma64(ss, s, PICK(0x1.a47ef8e484a93p2, -0x1.670e242712d62p4));
    ss = fma64(ss, s, PICK(0x1.b28a3ee48ae2cp6, 0x1.da874e79fe763p8));
    ss = fma64(ss, s, PICK(0x1.ad02157700314p8, 0x1.3f219cedf3be6p11));
    ss = fma64(ss, s, PICK(0x1.42b1921ec2868p9, 0x1.8ffb7688c246ap11));
    ss = fma64(ss, s, PICK(0x1.b290dd58a1a71p8, 0x1.802eb189d5118p10));
    ss = fma64(ss, s, PICK(0x1.1350c526ae721p7, 0x1.45cae221b9f0ap8));
    ss = fma64(ss, s, PICK(0x1.3a6b9bd707687p4, 0x1.e568b261d5190p4));
    ss = fma64(ss, s, 1.0);
#undef PICK
    // z is b to 21 bits, so -z^2 - 0.5625 is exact.
    double z = from_bits64(bits64(b) & 0xffffffff00000000ull);
    double head = -z * z - 0.5625;
    double rest = (z - b) * (z + b) + rr / ss;
    double lo;
    double hi = two_sum(head, rest, &lo);
    double far = sign * (1.0 - exp_dd(hi, lo) / b);
    return sel(small | (a < 1.25), near, far);
}

// For an `f32` result two polynomials in double suffice, with no division and no exp: below 1,
// x P(x^2) with P near-minimax to 2^-34 relative; from 1 to 4, 1 - Q(|x| - 2.5) with Q
// near-minimax for erfc to 2^-35 absolute. Past 4, erf rounds to 1 in `f32`.
float __neuro_erf_f32(float x) {
    double xd = x, a = abs64(xd);
    double u = xd * xd;
    double p = -0x1.445f47d33d87bp-17;
    p = mad(p, u, 0x1.d887505de3ba6p-14);
    p = mad(p, u, -0x1.bccf664d7f763p-11);
    p = mad(p, u, 0x1.562a60ddba6e6p-8);
    p = mad(p, u, -0x1.b829c897922e5p-6);
    p = mad(p, u, 0x1.ce2f08fec14fdp-4);
    p = mad(p, u, -0x1.81274665754c3p-2);
    p = mad(p, u, 0x1.20dd7504045d6p+0);
    double t = sel(a > 4.0, 4.0, a) - 2.5;
    double q = 0x1.7a751c340b769p-27;
    q = mad(q, t, -0x1.1fbd734ead2c7p-25);
    q = mad(q, t, -0x1.07b6c72dcb40fp-23);
    q = mad(q, t, 0x1.6892c52095d11p-21);
    q = mad(q, t, -0x1.559a0d1eae7f6p-22);
    q = mad(q, t, -0x1.3d047d3b4ed88p-18);
    q = mad(q, t, 0x1.df151c07e1adbp-17);
    q = mad(q, t, -0x1.57ae6eeba2075p-18);
    q = mad(q, t, -0x1.4b3e6e48ea746p-14);
    q = mad(q, t, 0x1.06724f84127dfp-12);
    q = mad(q, t, -0x1.113d181feaf15p-12);
    q = mad(q, t, -0x1.1c6201e186122p-11);
    q = mad(q, t, 0x1.6ecce80d8bf59p-9);
    q = mad(q, t, -0x1.90e805ab7863cp-8);
    q = mad(q, t, 0x1.1a89c05ab00f7p-7);
    q = mad(q, t, -0x1.119da1be62fdep-7);
    q = mad(q, t, 0x1.64e3dc4ffbe16p-8);
    q = mad(q, t, -0x1.1d8316e7cadf4p-9);
    q = mad(q, t, 0x1.aab859b20ac9ep-12);
    // A NaN fails `a >= 1` and takes the first form.
    double y = sel(a >= 1.0, copysign64(1.0 - q, xd), xd * p);
    return (float)y;
}

// ---------------------------------------------------------------------------------------
// pow

// Whether y is an integer, and whether an odd one. Every double from 2^52 on is an integer.
INLINE void integer_parity(double y, int *integer, int *odd) {
    double ay = abs64(y);
    int big = ay >= 0x1p52;
    double shifted = ay + 0x1p52;
    *integer = big | (shifted - 0x1p52 == ay);
    uint64_t low = bits64(sel(big, ay, shifted));
    *odd = *integer & (ay < 0x1p53) & (int)(low & 1);
}

// IEEE 754 pow (C99 Annex F) for what the general |x|^y = e^(y log|x|) does not cover, with
// `g` that general result.
INLINE double pow_special(double x, double y, double g) {
    int integer, odd;
    integer_parity(y, &integer, &odd);
    double ax = abs64(x), ay = abs64(y);
    double inf = __builtin_inf();
    double base = g;
    base = sel(x == 0.0, sel(y < 0.0, inf, 0.0), base);
    base = sel(ax == inf, sel(y < 0.0, 0.0, inf), base);
    base = sel(ay == inf, sel(ax == 1.0, 1.0, sel((ax < 1.0) == (y < 0.0), inf, 0.0)), base);
    int negative = (bits64(x) >> 63) & odd;
    double result = sel(negative, -base, base);
    result = sel((x < 0.0) & (ax != inf) & !integer, __builtin_nan(""), result);
    result = sel((x != x) | (y != y), x + y, result);
    return sel((y == 0.0) | (x == 1.0), 1.0, result);
}

// 2/3 and 2/5 as double-doubles.
#define TWO_THIRDS_HI 0x1.5555555555555p-1
#define TWO_THIRDS_LO 0x1.5555555555555p-55
#define TWO_FIFTHS_HI 0x1.999999999999ap-2
#define TWO_FIFTHS_LO -0x1.999999999999ap-56

// log(ax) as a double-double, for a positive finite ax.
INLINE double log_dd(double ax, double *log_lo) {
    int subnormal = ax < 0x1p-1022;
    int64_t k;
    double f = log_reduce(sel(subnormal, ax * 0x1p54, ax), &k);
    k -= seli(subnormal, 54, 0);
    // log(1 + f) = 2 atanh(s) = 2s + 2s^3/3 + 2s^5/5 + s^7 P(s^2), s = f / (2 + f), as a
    // double-double accurate to about 2^-100: y log|x| needs 2^-64 for any y.
    double d_lo;
    double d = fast_two_sum(2.0, f, &d_lo);
    double s = f / d;
    double s_lo = (fma64(-s, d, f) - s * d_lo) / d;
    double z = s * s;
    double z_lo = fma64(s, s, -z) + 2.0 * s * s_lo;
    double c = z * s;
    double c_lo = fma64(z, s, -c) + (z_lo * s + z * s_lo);
    double t3 = c * TWO_THIRDS_HI;
    double t3_lo = fma64(c, TWO_THIRDS_HI, -t3) + (c_lo * TWO_THIRDS_HI + c * TWO_THIRDS_LO);
    double q = z * c;
    double q_lo = fma64(z, c, -q) + (z_lo * c + z * c_lo);
    double t5 = q * TWO_FIFTHS_HI;
    double t5_lo = fma64(q, TWO_FIFTHS_HI, -t5) + (q_lo * TWO_FIFTHS_HI + q * TWO_FIFTHS_LO);
    // The rest, from s^7 on, is small enough for double arithmetic at s + s_lo rounded.
    double sr = s + s_lo, zr = sr * sr;
    double p = 0x1.2f684bda12f68p-4;
    p = fma64(p, zr, 0x1.47ae147ae147bp-4);
    p = fma64(p, zr, 0x1.642c8590b2164p-4);
    p = fma64(p, zr, 0x1.8618618618618p-4);
    p = fma64(p, zr, 0x1.af286bca1af28p-4);
    p = fma64(p, zr, 0x1.e1e1e1e1e1e1ep-4);
    p = fma64(p, zr, 0x1.1111111111111p-3);
    p = fma64(p, zr, 0x1.3b13b13b13b14p-3);
    p = fma64(p, zr, 0x1.745d1745d1746p-3);
    p = fma64(p, zr, 0x1.c71c71c71c71cp-3);
    p = fma64(p, zr, 0x1.2492492492492p-2);
    double tail = zr * zr * zr * sr * p;
    // Summed smallest first, each rounding error carried exactly.
    double t57_lo;
    double t57 = fast_two_sum(t5, tail, &t57_lo);
    double odd_lo;
    double odd = fast_two_sum(t3, t57, &odd_lo);
    double lm_lo;
    double lm = two_sum(2.0 * s, odd, &lm_lo);
    lm_lo += 2.0 * s_lo + (t3_lo + (t5_lo + (odd_lo + t57_lo)));
    // + k log 2: k * LN2_HI is exact, and |log m| < log(2) / 2 cancels nothing.
    double dk = (double)k;
    double l_lo;
    double l = two_sum(dk * LN2_HI, lm, &l_lo);
    l_lo += lm_lo + dk * LN2_LO;
    return fast_two_sum(l, l_lo, log_lo);
}

double __neuro_pow_f64(double x, double y) {
    double l_lo;
    double l = log_dd(abs64(x), &l_lo);
    // y log|x| as a double-double; a product past exp's range is clamped there.
    double e = y * l;
    double e_lo = fma64(y, l, -e) + y * l_lo;
    e_lo = sel(abs64(e) > 0x1p10, 0.0, e_lo);
    return pow_special(x, y, exp_dd(e, e_lo));
}

float __neuro_pow_f32(float x, float y) {
    double xd = x, yd = y;
    // e^(y log|x|) in double: log to 2^-52, so the exponent is off by 2^-44 at most.
    double g = exp_short(yd * log_wide(abs64(xd)));
    return (float)pow_special(xd, yd, g);
}
