// `Rng`'s generator, Philox 4x32 with 10 rounds (Salmon, Moraes, Dror and Shaw, "Parallel
// random numbers: as easy as 1, 2, 3", SC 2011, the generator cuRAND and PyTorch's CUDA
// backend use), and the random tensor fills that draw from it.
//
// A draw is a pure function of the generator's key (its seed), stream and position, so it is
// emitted inline where it is used. A fill's loop computes element `i` from position
// `start + i` and carries no state between iterations, which is what lets the loop run in
// SIMD lanes and lets any number of threads compute one fill.

use inkwell::types::{BasicTypeEnum, FloatType};
use inkwell::values::{BasicValueEnum, FloatValue, IntValue};
use neuro_hir::{HirDistribution, HirExpr, HirMathOp};

use crate::codegen::context::CodegenContext;
use crate::errors::{CodegenError, CodegenResult};
use crate::types::Type;

/// Philox's round multipliers and the Weyl constants its key is bumped by between rounds,
/// as published.
const PHILOX_M0: u64 = 0xD251_1F53;
const PHILOX_M1: u64 = 0xCD9E_8D57;
const PHILOX_W0: u64 = 0x9E37_79B9;
const PHILOX_W1: u64 = 0xBB67_AE85;
const PHILOX_ROUNDS: usize = 10;

/// The fields of the prelude's `Rng`, in declaration order, each a `u64`. The prelude's
/// comment on the struct points back here.
const RNG_FIELDS: u32 = 3;
const RNG_KEY: u32 = 0;
const RNG_STREAM: u32 = 1;
const RNG_POSITION: u32 = 2;

/// A draw keeps the top 24 bits of a word for an `f32` and the top 53 of a pair for an
/// `f64`, a significand's worth, so the integer converts exactly and the scale by `2^-bits`
/// is exact too: every uniform lies on the grid `k * 2^-bits` of `[0, 1)`.
const F32_DRAW_BITS: u64 = 24;
const F64_DRAW_BITS: u64 = 53;

impl<'ctx> CodegenContext<'ctx> {
    /// The Philox block at `position` of `stream` under `key`: the counter is the position's
    /// two halves then the stream's, low half first, and the key the seed's two halves.
    fn philox_block(
        &self,
        key: IntValue<'ctx>,
        stream: IntValue<'ctx>,
        position: IntValue<'ctx>,
    ) -> CodegenResult<[IntValue<'ctx>; 4]> {
        let i32_type = self.context.i32_type();
        let (position_lo, position_hi) = self.split_word(position)?;
        let (stream_lo, stream_hi) = self.split_word(stream)?;
        let (mut key_lo, mut key_hi) = self.split_word(key)?;
        let mut counter = [position_lo, position_hi, stream_lo, stream_hi];
        for round in 0..PHILOX_ROUNDS {
            let (lo0, hi0) = self.mul_hi_lo(PHILOX_M0, counter[0])?;
            let (lo1, hi1) = self.mul_hi_lo(PHILOX_M1, counter[2])?;
            let b = &self.builder;
            let first = b.build_xor(
                b.build_xor(hi1, counter[1], "philox.x")?,
                key_lo,
                "philox.c0",
            )?;
            let third = b.build_xor(
                b.build_xor(hi0, counter[3], "philox.x")?,
                key_hi,
                "philox.c2",
            )?;
            counter = [first, lo1, third, lo0];
            if round + 1 < PHILOX_ROUNDS {
                key_lo =
                    b.build_int_add(key_lo, i32_type.const_int(PHILOX_W0, false), "philox.k0")?;
                key_hi =
                    b.build_int_add(key_hi, i32_type.const_int(PHILOX_W1, false), "philox.k1")?;
            }
        }
        Ok(counter)
    }

    /// A 64-bit word's low and high 32-bit halves.
    fn split_word(&self, word: IntValue<'ctx>) -> CodegenResult<(IntValue<'ctx>, IntValue<'ctx>)> {
        let i32_type = self.context.i32_type();
        let shift = self.context.i64_type().const_int(32, false);
        let low = self
            .builder
            .build_int_truncate(word, i32_type, "philox.lo")?;
        let high = self
            .builder
            .build_right_shift(word, shift, false, "philox.hi")?;
        let high = self
            .builder
            .build_int_truncate(high, i32_type, "philox.hi")?;
        Ok((low, high))
    }

    /// `multiplier * word` as a 64-bit product, split into its low and high halves.
    fn mul_hi_lo(
        &self,
        multiplier: u64,
        word: IntValue<'ctx>,
    ) -> CodegenResult<(IntValue<'ctx>, IntValue<'ctx>)> {
        let i64_type = self.context.i64_type();
        let wide = self
            .builder
            .build_int_z_extend(word, i64_type, "philox.wide")?;
        let product = self.builder.build_int_nuw_mul(
            wide,
            i64_type.const_int(multiplier, false),
            "philox.mul",
        )?;
        self.split_word(product)
    }

    /// Two 32-bit words as one `u64`, `low` in its low half.
    fn join_words(
        &self,
        low: IntValue<'ctx>,
        high: IntValue<'ctx>,
    ) -> CodegenResult<IntValue<'ctx>> {
        let i64_type = self.context.i64_type();
        let low = self
            .builder
            .build_int_z_extend(low, i64_type, "philox.join.lo")?;
        let high = self
            .builder
            .build_int_z_extend(high, i64_type, "philox.join.hi")?;
        let high = self.builder.build_left_shift(
            high,
            i64_type.const_int(32, false),
            "philox.join.shl",
        )?;
        Ok(self.builder.build_or(low, high, "philox.join")?)
    }

    /// `__philox(key, stream, position)`, the prelude's one way to draw: the block's first two
    /// words as a `u64`, the same bits an `f64` fill reads at that position.
    pub(crate) fn codegen_philox(
        &mut self,
        args: &[HirExpr],
    ) -> CodegenResult<BasicValueEnum<'ctx>> {
        let [key, stream, position] = args else {
            return Err(CodegenError::InternalError(
                "`__philox` takes a key, a stream and a position".to_string(),
            ));
        };
        let key = self.codegen_expr(key)?.into_int_value();
        let stream = self.codegen_expr(stream)?.into_int_value();
        let position = self.codegen_expr(position)?.into_int_value();
        let block = self.philox_block(key, stream, position)?;
        Ok(self.join_words(block[0], block[1])?.into())
    }

    /// Lower `random_normal(rng, mean, std)` or `random_uniform(rng, low, high)`: a counted loop
    /// that writes the draw at the generator's position plus `i` into slot `i`, then moves the
    /// position past the fill.
    ///
    /// `f16`, `bf16` and `f32` elements draw in `f32` and round once to the element type, as
    /// PyTorch's half fills do; `f64` draws in `f64`.
    #[expect(
        clippy::too_many_arguments,
        reason = "the node's five operands plus the type and source offset every tensor builder takes"
    )]
    pub(crate) fn codegen_tensor_random(
        &mut self,
        rng: &HirExpr,
        distribution: HirDistribution,
        first: &HirExpr,
        second: &HirExpr,
        dims: &[HirExpr],
        tensor_ty: &Type,
        offset: usize,
    ) -> CodegenResult<BasicValueEnum<'ctx>> {
        let element_ty = self.tensor_element(tensor_ty)?;
        let BasicTypeEnum::FloatType(element) = self.get_any_llvm_type(&element_ty)? else {
            return Err(CodegenError::InternalError(
                "a random fill draws into a floating-point tensor".to_string(),
            ));
        };
        let wide = element == self.context.f64_type();
        let compute = match wide {
            true => element,
            false => self.context.f32_type(),
        };

        let i64_type = self.context.i64_type();
        let state_ty = self
            .context
            .struct_type(&[i64_type.into(); RNG_FIELDS as usize], false);
        let state = self.codegen_expr(rng)?.into_pointer_value();
        let field = |ctx: &Self, index: u32, name: &str| {
            ctx.builder.build_struct_gep(state_ty, state, index, name)
        };
        let key_at = field(self, RNG_KEY, "rng.key.at")?;
        let stream_at = field(self, RNG_STREAM, "rng.stream.at")?;
        let position_at = field(self, RNG_POSITION, "rng.position.at")?;
        let key = self
            .builder
            .build_load(i64_type, key_at, "rng.key")?
            .into_int_value();
        let stream = self
            .builder
            .build_load(i64_type, stream_at, "rng.stream")?
            .into_int_value();
        let start = self
            .builder
            .build_load(i64_type, position_at, "rng.position")?
            .into_int_value();

        let first = self.codegen_expr(first)?.into_float_value();
        let first = self.widen(first, compute)?;
        let second = self.codegen_expr(second)?.into_float_value();
        let second = self.widen(second, compute)?;
        // A uniform fill is `low + (high - low) * u`; the width is taken once, outside the loop.
        let scale = match distribution {
            HirDistribution::Normal => second,
            HirDistribution::Uniform => {
                self.builder
                    .build_float_sub(second, first, "tensor.rand.width")?
            }
        };
        let dims = self.codegen_extent_values(dims)?;

        let (handle, count) =
            self.write_tensor_by_loop(tensor_ty, "tensor.rand", &dims, offset, |ctx, i| {
                let position = ctx
                    .builder
                    .build_int_add(start, i, "tensor.rand.position")?;
                let block = ctx.philox_block(key, stream, position)?;
                let draw = match distribution {
                    HirDistribution::Uniform => ctx.uniform_draw(&block[..2], 0, compute)?,
                    HirDistribution::Normal => ctx.normal_draw(&block, compute)?,
                };
                let scaled = ctx
                    .builder
                    .build_float_mul(scale, draw, "tensor.rand.scaled")?;
                let value = ctx
                    .builder
                    .build_float_add(first, scaled, "tensor.rand.value")?;
                let value = match compute == element {
                    true => value,
                    false => ctx
                        .builder
                        .build_float_trunc(value, element, "tensor.rand.narrow")?,
                };
                Ok(value.into())
            })?;
        let end = self
            .builder
            .build_int_add(start, count, "rng.position.next")?;
        self.builder.build_store(position_at, end)?;
        Ok(handle)
    }

    /// `value` extended to `ty`, or itself when it already has it.
    fn widen(
        &self,
        value: FloatValue<'ctx>,
        ty: FloatType<'ctx>,
    ) -> CodegenResult<FloatValue<'ctx>> {
        if value.get_type() == ty {
            return Ok(value);
        }
        Ok(self
            .builder
            .build_float_ext(value, ty, "tensor.rand.wide")?)
    }

    /// A uniform draw in `[0, 1)` of `ty` from `words`, one word for `f32` and the first two
    /// for `f64`, plus `bump` grid steps: a bump of one gives `(0, 1]`, the interval a
    /// logarithm can take.
    fn uniform_draw(
        &self,
        words: &[IntValue<'ctx>],
        bump: u64,
        ty: FloatType<'ctx>,
    ) -> CodegenResult<FloatValue<'ctx>> {
        let wide = ty == self.context.f64_type();
        let (bits, width) = match (wide, words) {
            (true, [low, high, ..]) => (self.join_words(*low, *high)?, F64_DRAW_BITS),
            (false, [word, ..]) => (*word, F32_DRAW_BITS),
            _ => {
                return Err(CodegenError::InternalError(
                    "a uniform draw has no word to read".to_string(),
                ));
            }
        };
        let word_ty = bits.get_type();
        let top = self.builder.build_right_shift(
            bits,
            word_ty.const_int(u64::from(word_ty.get_bit_width()) - width, false),
            false,
            "rng.top",
        )?;
        let top = self
            .builder
            .build_int_add(top, word_ty.const_int(bump, false), "rng.bumped")?;
        let float = self
            .builder
            .build_unsigned_int_to_float(top, ty, "rng.float")?;
        let unit = ty.const_float(f64::powi(2.0, -(width as i32)));
        Ok(self.builder.build_float_mul(float, unit, "rng.uniform")?)
    }

    /// A standard normal draw of `ty` from one block by the Box-Muller transform's cosine
    /// branch, `sqrt(-2 ln u1) * cos(2 pi u2)`: `u1` in `(0, 1]` from the first half of the
    /// block, `u2` in `[0, 1)` from the second. The logarithm and cosine are the host math
    /// library's, so the draw has the same bits on every host.
    fn normal_draw(
        &mut self,
        block: &[IntValue<'ctx>; 4],
        ty: FloatType<'ctx>,
    ) -> CodegenResult<FloatValue<'ctx>> {
        let wide = ty == self.context.f64_type();
        let (u1_words, u2_words) = match wide {
            true => (&block[..2], &block[2..]),
            false => (&block[..1], &block[1..2]),
        };
        let u1 = self.uniform_draw(u1_words, 1, ty)?;
        let u2 = self.uniform_draw(u2_words, 0, ty)?;
        let log = self.call_host_math(HirMathOp::Log, u1, &[])?;
        let squared = self
            .builder
            .build_float_mul(ty.const_float(-2.0), log, "rng.radius.sq")?;
        let radius = self.call_float_intrinsic("llvm.sqrt", &[squared])?;
        let angle =
            self.builder
                .build_float_mul(ty.const_float(std::f64::consts::TAU), u2, "rng.angle")?;
        let cosine = self.call_host_math(HirMathOp::Cos, angle, &[])?;
        Ok(self.builder.build_float_mul(radius, cosine, "rng.normal")?)
    }
}
