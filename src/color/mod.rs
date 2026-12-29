//!
//!
//! ## Alpha Blending with No Division Operations
//!
//! <https://arxiv.org/pdf/2202.02864> (Jerry R. Van Aken)
//!
//! Goal is to do `round(a * b / 255)` the most efficiently possible.
//!
//! First let's tackle `x/255`:
//!
//! `255` is `256 − 1`, so `1/255 = 1/(256 − 1) = (1/256) · 1/(1 − 1/256)`
//!
//! Expanding `1/(1 − r) = 1 + r + r² + …` with `r = 1/256` gives
//!
//! `x/255 = (x/256) · (1 + 1/256 + 1/256² + …) = (x + x/256 + x/65536 + …) / 256`
//!
//! Keeping only the first two terms:
//!
//! `x/255 ≈ (x + x/256) / 256 = (x + (x >> 8)) >> 8`
//!
//! Then the `+0x80`:
//!
//! 0x80 is 128, which is half of 256. Added before the shifts, it adds `128 * 257 / 65536 ≈ 0.502` to
//! the result, which turns the final floor into rounding to the nearest integer.
//!
//! It also makes the result exact, which the first two terms alone are not: without the `+0x80`,
//! `(x + (x >> 8)) >> 8` is one below `floor(x / 255)` for 1485 of the 65536 products `a * b`. The
//! dropped terms and the inner `>> 8` make the result slightly too small, by less than `1/256` each.
//! The `a * b / 255` values are multiples of `1/255`, so they are never exactly halfway between two
//! integers, and those small errors never move a value across a rounding boundary. Checking all
//! 65536 products confirms the result is exact.
//!
//! There is another trick that is possible:
//!
//! ```math
//! (x + x/256) / 256
//! <=> (x * 256 + x) / (256 * 256)
//! <=> x * 257 / 65536
//! <=> (x * 0x0101) >> 16
//! ```
//!
//! The final result is:
//!
//! ```math
//! x:u16 = (a:u8 * b:u8):u16 + 0x80
//! ((x:u16 + (x:u16 >> 8)) >> 8):u8 (shift + add + shift)
//! ```
//!
//! or
//!
//! ```math
//! x:u16 = (a:u8 * b:u8):u16 + 0x80
//! ((x:u16 * 0x0101):u32 >> 16):u8 (pmulhuw)
//! ```
//!
//! ## How to not have to half the pixels per loop
//!
//! There is another trick that <https://www.lgfae.com/posts/alpha-blend-with-simd/> didn't do:
//!
//! `a * b` needs 16 bits, so the blog post widens its pixels to u16 with `pmovzxbw` and does all
//! the math  on u16. A 128-bit register then holds 2 pixels, half of the 4 it could hold as u8.
//!
//! Only the multiply is done on u16. The pixels are loaded as a full register of bytes, then:
//!
//! - `unpack_within_blocks` widens it in two u16 registers, the low and high 8 bytes of each 128-bit
//!   block (`punpcklbw` + `punpckhbw` with zero).
//! - Both halves get `a * b + 0x80` and the `/ 255` (`pmullw`, `paddw`, `pmulhuw`).
//! - `pack_within_blocks` narrows both halves back in one register of bytes (`packuswb`).
//!
//! So each loop iteration does a full register of pixels: 4 with SSE, 8 with AVX2, 16 with AVX-512.
//! The other steps of the egui blend stay on bytes, on the full register.
//!
//! On AVX2 and AVX-512, a register is made of independent 128-bit blocks. `punpcklbw` and `punpckhbw`
//! widen the low and the high 8 bytes of *each block*, so the u16 registers hold the pixels out of
//! order. That doesn't matter for per-element math, as both operands are unpacked the same way.
//! `packuswb` also works per block and puts its first operand's 8 values before its second's.
//!
//! For example, in AVX2, with the bytes `a = [A0 … A31]` (blocks `A0 … A15` and `A16 … A31`):
//!
//! ```text
//! unpack_epi8_avx2(a):
//!   lo = [ A0,0, A1,0, … A7,0  | A16,0, A17,0, … A23,0 ]   (vpunpcklbw: bytes 0..8 of each block)
//!   hi = [ A8,0, A9,0, … A15,0 | A24,0, A25,0, … A31,0 ]   (vpunpckhbw: bytes 8..16 of each block)
//!      = as u16: lo = [ A0 … A7 | A16 … A23 ], hi = [ A8 … A15 | A24 … A31 ]
//!
//! packus_epi16_avx2(lo, hi) = [ A0 … A7, A8 … A15 | A16 … A23, A24 … A31 ] = a
//! ```
//!
//! So the pack undoes the unpack without any instruction crossing blocks. fearless_simd's `widen` gives
//! contiguous halves instead (`[A0 … A15]`, `[A16 … A31]`), which needs `vextracti128` to widen and a
//! `vpermq` after the pack to narrow, both slower cross-block shuffles.
//!
//! NEON registers are only 128 bits, so there are no blocks, and the widen and narrow come for free
//! with the arithmetic. `umull` multiplies the low 8 bytes of `a` and `b` into 8 u16 (`a * b` needs
//! 16 bits, so the multiply widens), and `umull2` does the same for the high 8 bytes: no unpack, no
//! zero register. `raddhn` adds two u16 registers, rounds, and keeps the high byte of each sum, which
//! writes 8 bytes to the low half of the result. `raddhn2` writes the high half, keeping the low one:
//!
//! ```text
//! with the bytes a = [ A0 … A15 ] and b = [ B0 … B15 ]:
//!   lo = umull(a, b)  = [ A0·B0 … A7·B7 ]                       (u16, low 8 bytes)
//!   hi = umull2(a, b) = [ A8·B8 … A15·B15 ]                     (u16, high 8 bytes)
//!   res = raddhn(lo, urshr(lo, 8))       = [ lo / 255 ]           (bytes 0..8, the rest zeroed)
//!   res = raddhn2(res, hi, urshr(hi, 8)) = [ lo / 255, hi / 255 ] (bytes 8..16 added)
//! ```
//!
//! So the 16 bytes stay in order, in 6 instructions where x86 needs 2 unpacks per operand, 2
//! `pmullw`, 2 `paddw`, 2 `pmulhuw` and a `packuswb`.
//!
//! ## Assembly, latency and throughput
//!
//! Both `/ 255` variants for one register of bytes, constants hoisted out of the loop. Latency is the
//! critical path in cycles. Throughput is in pixels per cycle (higher is better), when
//! independent blocks overlap as in the pixel loops. These numbers come from llvm-mca 21
//! scheduling models, simulated without a dependency between blocks, not measured on hardware.
//!
//! x86, full register (the u16 math covers all the bytes of a register): 2 unpacks to u16 per
//! operand (`pmovzxbw` + `punpckhbw` for SSE, in-lane `punpcklbw` + `punpckhbw` for AVX2 and
//! AVX-512), `2 × pmullw` and `2 × paddw 0x80`. Then shift + add + shift is `2 × psrlw 8`,
//! `2 × paddw`, `2 × psrlw 8`, `packuswb`, and `pmulhuw` is `2 × pmulhuw 0x0101`, `packuswb`.
//!
//! x86, half register (the u16 math covers half of them), as in the lgfae post: half a register of
//! bytes widened with one `pmovzxbw` per operand, the same math once, then the narrow: `packuswb`
//! with itself for SSE, `vextracti128` + `packuswb` for AVX2, `vpmovwb` for AVX-512.
//!
//! SSE and AVX2 on 2020 CPUs:
//!
//! | x86 `unorm_mult`          | register | pixels | instructions | latency Zen 3 | latency Ice Lake | throughput Zen 3 | throughput Ice Lake |
//! |---------------------------|----------|--------|--------------|---------------|------------------|------------------|---------------------|
//! | SSE shift + add + shift   | full     | 4      | 15           | 9             | 13               | 0.84             | 0.80                |
//! | SSE shift + add + shift   | half     | 2      | 8            | 9             | 13               | 0.80             | 0.73                |
//! | SSE `pmulhuw`             | full     | 4      | 11           | 9             | 15               | 1.33             | 1.09                |
//! | SSE `pmulhuw`             | half     | 2      | 6            | 9             | 15               | 1.20             | 0.99                |
//! | AVX2 shift + add + shift  | full     | 8      | 15           | 9             | 13               | 1.68             | 1.56                |
//! | AVX2 shift + add + shift  | half     | 4      | 9            | 16            | 18               | 0.89             | 1.00                |
//! | AVX2 `pmulhuw`            | full     | 8      | 11           | 9             | 15               | 2.75             | 2.18                |
//! | AVX2 `pmulhuw`            | half     | 4      | 7            | 16            | 20               | 1.12             | 1.00                |
//!
//! AVX-512 on 2024 CPUs, Zen 5 and the Granite Rapids Xeons. LLVM 21 has no model for either: it
//! uses the Zen 4 model for Zen 5 and the Sapphire Rapids one for Granite Rapids:
//!
//! | x86 `unorm_mult`            | register | pixels | instructions | latency Zen 5 | latency Granite Rapids | throughput Zen 5 | throughput Granite Rapids |
//! |-----------------------------|----------|--------|--------------|---------------|------------------------|------------------|---------------------------|
//! | AVX-512 shift + add + shift | full     | 16     | 15           | 10            | 13                     | 2.13             | 2.12                      |
//! | AVX-512 shift + add + shift | half     | 8      | 8            | 16            | 16                     | 2.14             | 1.69                      |
//! | AVX-512 `pmulhuw`           | full     | 16     | 11           | 10            | 15                     | 2.85             | 2.90                      |
//! | AVX-512 `pmulhuw`           | half     | 8      | 6            | 16            | 18                     | 2.49             | 1.80                      |
//!
//! The whole egui blend, `src + dst * (255 - src.a) / 255` with `pmulhuw`. With a full register, the
//! alpha shuffle (`pshufb`), the not (`pxor`) and the saturating add (`paddusb`) run on all the bytes
//! of the register. With a half register, they run on the widened u16, with a `paddw` before the
//! narrow:
//!
//! | x86 blend | register | pixels | instructions | latency Zen 3 / Zen 5 | latency Ice Lake / Granite Rapids | throughput Zen 3 / Zen 5 | throughput Ice Lake / Granite Rapids |
//! |-----------|----------|--------|--------------|-----------------------|-----------------------------------|--------------------------|--------------------------------------|
//! | SSE       | full     | 4      | 14           | 12                    | 18                                | 1.09                     | 0.84                                 |
//! | SSE       | half     | 2      | 9            | 12                    | 18                                | 0.87                     | 0.66                                 |
//! | AVX2      | full     | 8      | 14           | 12                    | 18                                | 2.12                     | 1.60                                 |
//! | AVX2      | half     | 4      | 10           | 19                    | 23                                | 0.89                     | 0.89                                 |
//! | AVX-512   | full     | 16     | 14           | 14                    | 18                                | 2.28                     | 2.10                                 |
//! | AVX-512   | half     | 8      | 9            | 20                    | 21                                | 1.75                     | 1.45                                 |
//!
//! With SSE, the full register gains little on `unorm_mult` alone (1.1×): the u16 math per pixel is the same,
//! it only shares one `packuswb` between 4 pixels instead of 2. It gains more on the blend (1.25×),
//! where the byte steps do 4 pixels at once instead of 2. With AVX2 and AVX-512, the widen
//! (`vpmovzxbw` from a smaller register) and the narrow (`vextracti128`, `vpmovwb`) cross the 128-bit
//! blocks: they are slower (3 to 5 cycles) and use a single port. So with a half register, AVX2 is barely
//! faster than SSE, and the full register is 1.8 to 2.5× faster with AVX2, 1.1 to 1.6× with AVX-512.
//!
//! `pmulhuw` doesn't shorten the latency: a 3-cycle multiply (5 on Intel) replaces three
//! 1-cycle operations. It saves 4 µops, which gives 1.3 to 1.6 times the throughput. The Ice Lake
//! and Sapphire Rapids models give `packuswb` a 3-cycle latency, though 1 is usually measured for
//! xmm. The Zen 4 model splits 512-bit operations in two 256-bit halves, so AVX-512 gains less than
//! 2× over AVX2. Zen 5 has full 512-bit units, so its real AVX-512 throughput should be higher than
//! these numbers. Granite Rapids runs 512-bit operations on ports 0 and 5 only.
//!
//! NEON has no unsigned 16-bit multiply-high, so the `pmulhuw` trick needs 4 widening
//! `umull` to u32, and `mov` + `uzp` to keep the high halves. Instead, `urshr` (`(x + 0x80) >> 8`)
//! and `raddhn` (`(x + r + 0x80) >> 8` narrowed to u8) do the shift + add + shift, with the
//! second `+0x80` and the narrowing folded in:
//!
//! | NEON                  | sequence                                                                  | instructions | latency N1 | latency A55 | latency M1 | throughput N1 | throughput A55 | throughput M1 |
//! |-----------------------|---------------------------------------------------------------------------|--------------|------------|-------------|------------|---------------|----------------|---------------|
//! | `urshr` + `raddhn`    | `umull`, `umull2`, `2 × urshr 8`, `raddhn`, `raddhn2`                     | 6            | 10         | 11          | 11         | 1.32          | 0.67           | 2.0           |
//! | emulated `pmulhuw`    | `2 × movi 0x80`, `umlal`, `umlal2`, `4 × umull`, `2 × mov`, `2 × uzp2`, `uzp1` | 13      | 14         | 20          | 14         | 0.61          | 0.33           | 0.92          |
//!
//! The Cortex-A55 is in-order: its throughput is the port limit, reached only when the compiler
//! interleaves independent blocks. The llvm-mca Apple M1 model is approximate.
//!
//! So x86 uses `pmulhuw` and NEON uses `urshr` + `raddhn`.

use crate::math::vec4::{Vec4, vec4};
use crate::raster::bary::AttributeStepper;
use fearless_simd::{
    Bytes, Simd, SimdBase, SimdFloat, SimdFrom, SimdInt, SimdInto, f32x4, i32x4, u8x16, u8x32,
    u8x64, u16x8, u16x16, u16x32, u32x4,
};

/// Rounded 0..1 floats to 0..255 bytes. NaN gives 0, like `NaN as u8`.
#[inline(always)]
pub fn vec4_to_u8x4_simd<S: Simd>(simd: S, v: &Vec4) -> [u8; 4] {
    vec4_255_to_u8x4_simd(simd, &(*v * 255.0))
}

/// Rounded 0..255 floats to 0..255 bytes. NaN gives 0, like `NaN as u8`.
#[inline(always)]
pub fn vec4_255_to_u8x4_simd<S: Simd>(simd: S, v: &Vec4) -> [u8; 4] {
    let v: f32x4<S> = <[f32; 4]>::from(v).simd_into(simd);
    // clamp to [0, 255], then +0.5 so truncation rounds to nearest
    let v = v.max(0.0).min(255.0) + 0.5;
    // i32, not u32: there is no f32 -> u32 instruction on x86, so u32 adds a branchy fallback for values >= 2^31.
    // Same result here since the values are in [0.5, 255.5].
    let i: i32x4<S> = v.to_int();
    let u: u32x4<S> = i.bitcast();
    // the masks in narrow are dropped by LLVM, both narrows become one pshufb on x86, xtn + uzp1 on NEON
    let w = simd.narrow_u32x4(u, u);
    let b = simd.narrow_u16x8(w, w);
    let a: [u8; 16] = b.into();
    [a[0], a[1], a[2], a[3]]
}

/// Per channel `a * b / 255`, rounded, like `reference::unorm_mult4x4`.
///
/// [`unorm_mult_u8x16`] on the low 4 bytes, LLVM drops the work on the others: 3 instructions shorter than the
/// hand-written intrinsics on x86 (one pmulhuw for the `/ 255`), one on NEON (umull, urshr, raddhn). That depends on
/// LLVM seeing through the u64 splat and the zero extension, so check the asm again if this is changed.
#[inline(always)]
pub fn unorm_mult4x4_simd<S: Simd>(simd: S, a: [u8; 4], b: [u8; 4]) -> [u8; 4] {
    // x86: a u64 splat instead of a u32 one: only the low 8 bytes are widened and its high 4 bytes are zero, so LLVM
    // drops the splat (a u32 splat leaves a pshufd, a [x, 0, 0, 0] array zeroes registers on NEON)
    #[cfg(not(target_arch = "aarch64"))]
    let load =
        |x: [u8; 4]| -> u8x16<S> { simd.splat_u64x2(u64::from(u32::from_le_bytes(x))).bitcast() };
    // NEON: a u32 splat, one dup. The u64 one needs zeroed high bytes, which LLVM builds byte by byte (umov + mov
    // for each one) when `x` comes from a vector, as `vec4_to_u8x4_simd` in the gradients
    #[cfg(target_arch = "aarch64")]
    let load = |x: [u8; 4]| -> u8x16<S> { simd.splat_u32x4(u32::from_le_bytes(x)).bitcast() };
    let r: [u8; 16] = unorm_mult_u8x16(simd, load(a), load(b)).into();
    [r[0], r[1], r[2], r[3]]
}

/// Draws `src` over `dst`, with `src` in premultiplied alpha, like `reference::egui_blend_u8`:
/// `src + dst * (255 - src.a) / 255` per channel, rounded and clamped to 255.
///
/// See <https://www.lgfae.com/posts/alpha-blend-with-simd/> for the SIMD approach.
///
/// [`unorm_mult_u8x16`] on the low 4 bytes, LLVM drops the work on the others: 2 instructions shorter than the
/// hand-written intrinsics on SSE4.2 and AVX2, as many on NEON. Check the asm again if this is changed, the loads were
/// picked by trying each one on the three.
#[inline(always)]
pub fn egui_blend_u8_simd<S: Simd>(simd: S, src: [u8; 4], dst: [u8; 4]) -> [u8; 4] {
    // same u64 splat trick as unorm_mult4x4_simd
    let dst: u8x16<S> = simd
        .splat_u64x2(u64::from(u32::from_le_bytes(dst)))
        .bitcast();
    // alpha from the array, not the vector: NEON would move it back out of the vector with umov. From the u32
    // (`!src >> 24`) saves 2 more on SSE4.2 but costs one on NEON
    let alpha_compl = simd.splat_u8x16(0xFF ^ src[3]);
    // [x, 0, 0, 0] for src on x86: a u32 or u64 splat costs a pshufd on SSE4.2 and a vpbroadcast on AVX2. A u32
    // splat on NEON, one dup instead of zeroing a register and inserting the lane
    #[cfg(not(target_arch = "aarch64"))]
    let src: u32x4<S> = [u32::from_le_bytes(src), 0, 0, 0].simd_into(simd);
    #[cfg(target_arch = "aarch64")]
    let src: u32x4<S> = simd.splat_u32x4(u32::from_le_bytes(src));

    // dst * alpha_compl / 255, then dst.saturating_add(src)
    let r: [u8; 16] = simd
        .saturating_add_u8x16(unorm_mult_u8x16(simd, dst, alpha_compl), src.bitcast())
        .into();
    [r[0], r[1], r[2], r[3]]
}

/// x86 instructions the portable fearless_simd API doesn't give: `pmulhuw`, and the byte unpacks and packs that stay
/// in 128-bit lanes on AVX2 and AVX-512 (fearless_simd's widen and narrow cross them, with vextracti128 and vpermq).
/// The 128-bit packuswb too: fearless_simd's `saturating_narrow_u16x8` clamps first, with 2 vpmovuswb on AVX-512.
#[cfg(target_arch = "x86_64")]
mod x86_kernels {
    use core::arch::x86_64::*;

    fearless_simd::kernel!(
        #[inline]
        pub(super) fn mulhi_epu16_sse2(sse2: Sse2, a: __m128i, b: __m128i) -> __m128i {
            _mm_mulhi_epu16(a, b)
        }
    );

    fearless_simd::kernel!(
        #[inline]
        pub(super) fn packus_epi16_sse2(sse2: Sse2, lo: __m128i, hi: __m128i) -> __m128i {
            _mm_packus_epi16(lo, hi)
        }
    );

    fearless_simd::kernel!(
        #[inline]
        pub(super) fn mulhi_epu16_avx2(avx2: Avx2, a: __m256i, b: __m256i) -> __m256i {
            _mm256_mulhi_epu16(a, b)
        }
    );

    fearless_simd::kernel!(
        #[inline]
        pub(super) fn unpack_epi8_avx2(avx2: Avx2, a: __m256i) -> (__m256i, __m256i) {
            let zero = _mm256_setzero_si256();
            (_mm256_unpacklo_epi8(a, zero), _mm256_unpackhi_epi8(a, zero))
        }
    );

    fearless_simd::kernel!(
        #[inline]
        pub(super) fn packus_epi16_avx2(avx2: Avx2, lo: __m256i, hi: __m256i) -> __m256i {
            _mm256_packus_epi16(lo, hi)
        }
    );

    fearless_simd::kernel!(
        #[inline]
        pub(super) fn mulhi_epu16_avx512(avx512: Avx512, a: __m512i, b: __m512i) -> __m512i {
            _mm512_mulhi_epu16(a, b)
        }
    );

    fearless_simd::kernel!(
        #[inline]
        pub(super) fn unpack_epi8_avx512(avx512: Avx512, a: __m512i) -> (__m512i, __m512i) {
            let zero = _mm512_setzero_si512();
            (_mm512_unpacklo_epi8(a, zero), _mm512_unpackhi_epi8(a, zero))
        }
    );

    fearless_simd::kernel!(
        #[inline]
        pub(super) fn packus_epi16_avx512(avx512: Avx512, lo: __m512i, hi: __m512i) -> __m512i {
            _mm512_packus_epi16(lo, hi)
        }
    );
}

/// The end of the 256 and 512-bit helpers, after their x86 kernel: they only run in the `LEN >= 8` and `LEN >= 16`
/// loops, on the Avx2 and Avx512 levels, which always take the kernel. A call LLVM can't prove dead fails the link,
/// instead of compiling a generic version that never runs. Panics instead without optimizations, which keep dead code.
///
/// Takes the helper's arguments, unused without the x86 kernel.
macro_rules! unreachable_fallback {
    ($($arg:expr),*) => {{
        let _ = ($($arg,)*);
        #[cfg(not(debug_assertions))]
        {
            unsafe extern "C" {
                /// Doesn't exist: a call left after the optimizations can't link
                fn egui_cpu_wide_simd_fallback_reached() -> !;
            }
            // SAFETY: never runs, LLVM removes the call or the link fails
            unsafe {
                egui_cpu_wide_simd_fallback_reached()
            }
        }
        #[cfg(debug_assertions)]
        unreachable!(
            "the generic fallback of a 256 or 512-bit SIMD helper, that only runs with its x86 kernel"
        )
    }};
}

/// `((x >> 8) + x) >> 8`, the rounded `/ 255` of `x = a * b + 0x80`. One pmulhuw on x86: `(x * 0x0101) >> 16` is the
/// same for every `x <= 255 * 255 + 0x80`.
#[inline(always)]
fn div255_u16x8<S: Simd>(simd: S, x: u16x8<S>) -> u16x8<S> {
    #[cfg(target_arch = "x86_64")]
    if let Some(sse2) = simd.level().as_sse2() {
        let e = simd.splat_u16x8(0x0101).into();
        return x86_kernels::mulhi_epu16_sse2(sse2, x.into(), e).simd_into(simd);
    }
    // used by the x86 kernel only
    let _ = simd;
    (x + (x >> 8)) >> 8
}

/// [`div255_u16x8`] for 16 lanes.
#[inline(always)]
fn div255_u16x16<S: Simd>(simd: S, x: u16x16<S>) -> u16x16<S> {
    #[cfg(target_arch = "x86_64")]
    if let Some(avx2) = simd.level().as_avx2() {
        let e = simd.splat_u16x16(0x0101).into();
        return x86_kernels::mulhi_epu16_avx2(avx2, x.into(), e).simd_into(simd);
    }
    unreachable_fallback!(simd, x)
}

/// [`div255_u16x8`] for 32 lanes.
#[inline(always)]
fn div255_u16x32<S: Simd>(simd: S, x: u16x32<S>) -> u16x32<S> {
    #[cfg(target_arch = "x86_64")]
    if let Some(avx512) = simd.level().as_avx512() {
        let e = simd.splat_u16x32(0x0101).into();
        return x86_kernels::mulhi_epu16_avx512(avx512, x.into(), e).simd_into(simd);
    }
    unreachable_fallback!(simd, x)
}

/// The bytes of each 128-bit block widened to u16, as (low 8 bytes, high 8 bytes) of each block.
/// [`pack_within_blocks_u16x8`] reverses it. With one block, it is `widen`.
#[inline(always)]
fn unpack_within_blocks_u8x16<S: Simd>(simd: S, x: u8x16<S>) -> (u16x8<S>, u16x8<S>) {
    simd.widen_u8x16(x)
}

/// [`unpack_within_blocks_u8x16`] for 2 blocks: vpunpcklbw, vpunpckhbw on AVX2, unlike `widen` which splits the whole
/// vector in halves.
#[inline(always)]
fn unpack_within_blocks_u8x32<S: Simd>(simd: S, x: u8x32<S>) -> (u16x16<S>, u16x16<S>) {
    #[cfg(target_arch = "x86_64")]
    if let Some(avx2) = simd.level().as_avx2() {
        let (lo, hi) = x86_kernels::unpack_epi8_avx2(avx2, x.into());
        return (lo.simd_into(simd), hi.simd_into(simd));
    }
    unreachable_fallback!(simd, x)
}

/// [`unpack_within_blocks_u8x16`] for 4 blocks.
#[inline(always)]
fn unpack_within_blocks_u8x64<S: Simd>(simd: S, x: u8x64<S>) -> (u16x32<S>, u16x32<S>) {
    #[cfg(target_arch = "x86_64")]
    if let Some(avx512) = simd.level().as_avx512() {
        let (lo, hi) = x86_kernels::unpack_epi8_avx512(avx512, x.into());
        return (lo.simd_into(simd), hi.simd_into(simd));
    }
    unreachable_fallback!(simd, x)
}

/// Saturating packs `lo` and `hi`, made by [`unpack_within_blocks_u8x16`], back to bytes. On x86, the lanes must be at
/// most `i16::MAX`, as packuswb saturates them as i16: one packuswb, where fearless_simd's `saturating_narrow` clamps
/// them first, and uses 2 vpmovuswb on AVX-512.
#[inline(always)]
fn pack_within_blocks_u16x8<S: Simd>(simd: S, lo: u16x8<S>, hi: u16x8<S>) -> u8x16<S> {
    #[cfg(target_arch = "x86_64")]
    if let Some(sse2) = simd.level().as_sse2() {
        return x86_kernels::packus_epi16_sse2(sse2, lo.into(), hi.into()).simd_into(simd);
    }
    simd.saturating_narrow_u16x8(lo, hi)
}

/// [`pack_within_blocks_u16x8`] for 2 blocks.
#[inline(always)]
fn pack_within_blocks_u16x16<S: Simd>(simd: S, lo: u16x16<S>, hi: u16x16<S>) -> u8x32<S> {
    #[cfg(target_arch = "x86_64")]
    if let Some(avx2) = simd.level().as_avx2() {
        return x86_kernels::packus_epi16_avx2(avx2, lo.into(), hi.into()).simd_into(simd);
    }
    unreachable_fallback!(simd, lo, hi)
}

/// [`pack_within_blocks_u16x8`] for 4 blocks.
#[inline(always)]
fn pack_within_blocks_u16x32<S: Simd>(simd: S, lo: u16x32<S>, hi: u16x32<S>) -> u8x64<S> {
    #[cfg(target_arch = "x86_64")]
    if let Some(avx512) = simd.level().as_avx512() {
        return x86_kernels::packus_epi16_avx512(avx512, lo.into(), hi.into()).simd_into(simd);
    }
    unreachable_fallback!(simd, lo, hi)
}

/// NEON instructions LLVM doesn't find from the portable code
#[cfg(target_arch = "aarch64")]
mod neon_kernels {
    use core::arch::aarch64::*;

    fearless_simd::kernel!(
        /// `a * b / 255` rounded, for each byte: 2 widening multiplies, then 2 shifts and 2 narrowing adds.
        ///
        /// With `x = a * b`, `vrshr(x, 8)` is `(x + 0x80) >> 8` and `vraddhn(x, r)` is `(x + r + 0x80) >> 8`
        /// narrowed to u8, so together `(x + ((x + 0x80) >> 8) + 0x80) >> 8`. That is the portable
        /// `((y >> 8) + y) >> 8` with `y = x + 0x80`, the exact rounded `/ 255` for `x <= 255 * 255`.
        /// No u16 overflow: at most `255 * 255 + 254 + 0x80`.
        #[inline]
        pub(super) fn unorm_mult_u8x16(neon: Neon, a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
            // x:u16 = a:u8 * b:u8, bytes 0..8 and 8..16
            let lo = vmull_u8(vget_low_u8(a), vget_low_u8(b));
            let hi = vmull_high_u8(a, b);
            // x_shr:u16 = (x:u16 + 0x80) >> 8 (Unsigned rounding shift right)
            let lo_shr = vrshrq_n_u16::<8>(lo);
            let hi_shr = vrshrq_n_u16::<8>(hi);
            // res_low:u8 = (x:u16 + x_shr:u16 + 0x80) >> 8 (Rounding Add returning High Narrow)
            // res_low:u8 || (x:u16 + x_shr:u16 + 0x80) >> 8 (Rounding Add returning High Narrow (high half))
            // The low half fills bytes 0..8 of the result and _high appends bytes 8..16
            let res_lo = vraddhn_u16(lo, lo_shr);
            vraddhn_high_u16(res_lo, hi, hi_shr)
        }
    );
}

/// `a * b / 255` rounded, for each byte.
#[inline(always)]
fn unorm_mult_u8x16<S: Simd>(simd: S, a: u8x16<S>, b: u8x16<S>) -> u8x16<S> {
    #[cfg(target_arch = "aarch64")]
    if let Some(neon) = simd.level().as_neon() {
        return neon_kernels::unorm_mult_u8x16(neon, a.into(), b.into()).simd_into(simd);
    }
    let (a_lo, a_hi) = unpack_within_blocks_u8x16(simd, a);
    let (b_lo, b_hi) = unpack_within_blocks_u8x16(simd, b);
    // Can't overflow: 255 * 255 + 0x80 fits in a u16
    let lo = div255_u16x8(simd, a_lo * b_lo + 0x0080);
    let hi = div255_u16x8(simd, a_hi * b_hi + 0x0080);
    pack_within_blocks_u16x8(simd, lo, hi)
}

/// [`unorm_mult_u8x16`] for 32 bytes.
#[inline(always)]
fn unorm_mult_u8x32<S: Simd>(simd: S, a: u8x32<S>, b: u8x32<S>) -> u8x32<S> {
    let (a_lo, a_hi) = unpack_within_blocks_u8x32(simd, a);
    let (b_lo, b_hi) = unpack_within_blocks_u8x32(simd, b);
    let lo = div255_u16x16(simd, a_lo * b_lo + 0x0080);
    let hi = div255_u16x16(simd, a_hi * b_hi + 0x0080);
    pack_within_blocks_u16x16(simd, lo, hi)
}

/// [`unorm_mult_u8x16`] for 64 bytes.
#[inline(always)]
fn unorm_mult_u8x64<S: Simd>(simd: S, a: u8x64<S>, b: u8x64<S>) -> u8x64<S> {
    let (a_lo, a_hi) = unpack_within_blocks_u8x64(simd, a);
    let (b_lo, b_hi) = unpack_within_blocks_u8x64(simd, b);
    let lo = div255_u16x32(simd, a_lo * b_lo + 0x0080);
    let hi = div255_u16x32(simd, a_hi * b_hi + 0x0080);
    pack_within_blocks_u16x32(simd, lo, hi)
}

/// The [`egui_blend_u8_slice_src_simd`] loop over vectors of `$px` pixels, evaluates to the dst pixels left. `$srcs`
/// iterates the src pixels by `[[u8; 4]; $px]`, each one is multiplied by `$mul` (an `Option<[u8; 4]>`) before being
/// drawn. `$splat_u32` is the splat of a `$u8s` seen as u32.
macro_rules! egui_blend_chunks {
    (
        $simd:ident, $srcs:expr, $mul:expr, $dst:expr, $px:literal, $u8s:ident, $splat_u32:ident, $swizzle:ident,
        $not:ident, $unorm_mult:ident
    ) => {{
        // the alpha of each pixel in its 4 bytes
        let alpha_idx: $u8s<S> = core::array::from_fn(|i| (i % 16) as u8 | 3).simd_into($simd);
        // [2, 1, 0, 3, 6, 5, 4, 7, …]: as [`swizzle_rgba_bgra`], that LLVM doesn't always make a shuffle of
        let bgra_idx: $u8s<S> =
            core::array::from_fn(|i| [2, 1, 0, 3][i % 4] + (i % 16 / 4 * 4) as u8).simd_into($simd);
        let mul: Option<$u8s<S>> = $mul.map(|mul| $simd.$splat_u32(u32::from_le_bytes(mul)).bitcast());
        let (dst_chunks, dst) = $dst.as_chunks_mut::<$px>();
        // dst first: zip pulls from its first iterator before the second, so `$srcs` (that can call a `tint_fn`) is
        // only pulled for an existing dst chunk
        for (dst, src) in dst_chunks.iter_mut().zip($srcs) {
            let src: [[u8; 4]; $px] = src;
            let src: [u8; $px * 4] = src.as_flattened().try_into().unwrap();
            let mut src: $u8s<S> = src.simd_into($simd);
            if SWIZZLE {
                src = $simd.$swizzle(src, bgra_idx);
            }
            if let Some(mul) = mul {
                src = $unorm_mult($simd, src, mul);
            }
            let dst: &mut [u8; $px * 4] = dst.as_flattened_mut().try_into().unwrap();
            let alpha_compl = $simd.$not($simd.$swizzle(src, alpha_idx));
            // the egui blend: dst * alpha_compl / 255, then dst.saturating_add(src)
            let res = $unorm_mult($simd, $u8s::<S>::simd_from($simd, *dst), alpha_compl).saturating_add(src);
            res.store_array(dst);
        }
        dst
    }};
}

/// Draws each `src[i]` over `dst[i]`, like `reference::egui_blend_u8_slice` and [`egui_blend_u8_simd`].
#[inline(always)]
pub fn egui_blend_u8_slice_simd<S: Simd>(simd: S, src: &[[u8; 4]], dst: &mut [[u8; 4]]) {
    // inlined with a constant None: no tinting left in the code
    assert_eq!(src.len(), dst.len());
    egui_blend_u8_slice_src_simd::<_, false>(simd, src, None, dst);
}

/// Draws each `src[i] * tint` (as unorm) over `dst[i]`, like `reference::egui_blend_u8_slice_tinted`, or
/// each `src[i]` without a tint.
#[inline(always)]
pub fn egui_blend_u8_slice_tinted_simd<S: Simd>(
    simd: S,
    src: &[[u8; 4]],
    tint: [u8; 4],
    dst: &mut [[u8; 4]],
) {
    assert_eq!(src.len(), dst.len());
    egui_blend_u8_slice_src_simd::<_, false>(simd, src, Some(tint), dst);
}

/// [`egui_blend_u8_slice_simd`], or [`egui_blend_u8_slice_tinted_simd`] with a tint, of the [`swizzle_rgba_bgra`] of each
/// `src[i]`. The tint isn't swizzled.
#[inline(always)]
pub fn egui_blend_u8_slice_swizzled_simd<S: Simd>(
    simd: S,
    src: &[[u8; 4]],
    tint: Option<[u8; 4]>,
    dst: &mut [[u8; 4]],
) {
    assert_eq!(src.len(), dst.len());
    // a constant Option in each branch, for the pixel loops not to test it
    match tint {
        Some(tint) => egui_blend_u8_slice_src_simd::<_, true>(simd, src, Some(tint), dst),
        None => egui_blend_u8_slice_src_simd::<_, true>(simd, src, None, dst),
    }
}

/// Draws `src * tint_fn()` (as unorm) over each `dst[i]`, calling `tint_fn` once per pixel in order, like
/// `reference::egui_blend_u8_slice_one_src_tinted_fn`. `src` is `None` for a white src: `unorm_mult(255, t) == t`.
///
/// Pass a constant `None` or `Some`, from a branch at the call site: with a runtime `Option`, LLVM tests it in the
/// pixel loops instead of unswitching them.
#[inline(always)]
pub fn egui_blend_u8_slice_one_src_tinted_fn_simd<S: Simd>(
    simd: S,
    src: Option<[u8; 4]>,
    vert_col_stepper: &mut AttributeStepper<Vec4>,
    dst: &mut [[u8; 4]],
) {
    egui_blend_u8_slice_src_simd::<_, false>(
        simd,
        TintFn {
            simd,
            vert_col_stepper,
        },
        src,
        dst,
    );
}

/// Where the src pixels of [`egui_blend_u8_slice_src_simd`] come from: a slice as long as dst, or a [`TintFn`].
trait SrcPixels {
    /// The next pixels by `N`, for the chunks of dst
    fn chunks<const N: usize>(&mut self) -> impl Iterator<Item = [[u8; 4]; N]>;

    /// The pixels left, one by one
    fn pixels(self) -> impl Iterator<Item = [u8; 4]>;
}

impl SrcPixels for &[[u8; 4]] {
    #[inline(always)]
    fn chunks<const N: usize>(&mut self) -> impl Iterator<Item = [[u8; 4]; N]> {
        let (chunks, rest) = self.as_chunks::<N>();
        *self = rest;
        chunks.iter().copied()
    }

    #[inline(always)]
    fn pixels(self) -> impl Iterator<Item = [u8; 4]> {
        self.iter().copied()
    }
}

struct TintFn<'a, S> {
    simd: S,
    vert_col_stepper: &'a mut AttributeStepper<Vec4>,
}

impl<'a, S: Simd> TintFn<'a, S> {
    #[inline(always)]
    fn next_pixel(&mut self) -> [u8; 4] {
        self.simd.vectorize(|| {
            let v = vec4_to_u8x4_simd(self.simd, &self.vert_col_stepper.attr);
            self.vert_col_stepper.col_step();
            v
        })
    }
}

impl<'a, S: Simd> Iterator for TintFn<'a, S> {
    type Item = [u8; 4];
    #[inline(always)]
    fn next(&mut self) -> Option<[u8; 4]> {
        Some(self.next_pixel())
    }
}

/// The src pixels from a `tint_fn`, called once per pixel in order.
impl<'a, S: Simd> SrcPixels for TintFn<'a, S> {
    #[inline(always)]
    fn chunks<const N: usize>(&mut self) -> impl Iterator<Item = [[u8; 4]; N]> {
        core::iter::repeat_with(|| core::array::from_fn(|_| self.next_pixel()))
    }

    #[inline(always)]
    fn pixels(self) -> impl Iterator<Item = [u8; 4]> {
        self
    }
}

/// Draws each `srcs` pixel, through [`swizzle_rgba_bgra`] if `SWIZZLE`, times `mul` (as unorm, when not `None`) over
/// `dst[i]`.
///
/// One vector at a time: 16 pixels on AVX-512, 8 on AVX2, 4 on SSE4.2 and NEON, then the smaller widths for the
/// rest, then one by one.
#[inline(always)]
fn egui_blend_u8_slice_src_simd<S: Simd, const SWIZZLE: bool>(
    simd: S,
    mut srcs: impl SrcPixels,
    mul: Option<[u8; 4]>,
    dst: &mut [[u8; 4]],
) {
    // Only with 512-bit vectors: elsewhere u8x64 is 2 or 4 vectors and the SSE4.2 body would run out of registers
    let dst = if <S::u32s as SimdBase<S>>::LEN >= 16 {
        egui_blend_chunks!(
            simd,
            srcs.chunks::<16>(),
            mul,
            dst,
            16,
            u8x64,
            splat_u32x16,
            swizzle_dyn_within_blocks_u8x64,
            not_u8x64,
            unorm_mult_u8x64
        )
    } else {
        dst
    };

    // Only with 256-bit vectors or wider: on SSE4.2 and NEON the 2x unroll takes as many instructions per pixel as
    // the 4 pixel loop, for more code
    let dst = if <S::u32s as SimdBase<S>>::LEN >= 8 {
        egui_blend_chunks!(
            simd,
            srcs.chunks::<8>(),
            mul,
            dst,
            8,
            u8x32,
            splat_u32x8,
            swizzle_dyn_within_blocks_u8x32,
            not_u8x32,
            unorm_mult_u8x32
        )
    } else {
        dst
    };

    let dst = egui_blend_chunks!(
        simd,
        srcs.chunks::<4>(),
        mul,
        dst,
        4,
        u8x16,
        splat_u32x4,
        swizzle_dyn_within_blocks_u8x16,
        not_u8x16,
        unorm_mult_u8x16
    );

    // dst first, as in egui_blend_chunks!
    for (dst, src) in dst.iter_mut().zip(srcs.pixels()) {
        let src = if SWIZZLE { swizzle_rgba_bgra(src) } else { src };
        let src = match mul {
            Some(mul) => unorm_mult4x4_simd(simd, src, mul),
            None => src,
        };
        *dst = egui_blend_u8_simd(simd, src, *dst);
    }
}

/// The [`egui_blend_u8_slice_one_src_simd`] loop over vectors of `$px` pixels, evaluates to the dst pixels left.
/// `$src` is the src pixel splat in a `$u8s`, `$alpha_compl` its `255 - a` splat in a `$u8s`.
macro_rules! egui_blend_one_src_chunks {
    (
        $simd:ident, $src:expr, $alpha_compl:expr, $dst:expr, $px:literal, $u8s:ident, $simd_eq:ident,
        $all_true:ident, $unorm_mult:ident
    ) => {{
        let src: $u8s<S> = $src;
        let (chunks, rest) = $dst.as_chunks_mut::<$px>();

        if src[3] == 0 {
            // Only need to saturating_add src to dst
            for dst in chunks {
                let dst: &mut [u8; $px * 4] = dst.as_flattened_mut().try_into().unwrap();
                let res = $u8s::<S>::simd_from($simd, *dst).saturating_add(src);
                res.store_array(dst);
            }
        } else {
            let alpha_compl: $u8s<S> = $alpha_compl;
            // Shapes are mostly filled over a uniform background (window fills and their shadows), where the dst
            // pixels are often the same as the previous ones: reuse their result. Blending over zeroed pixels gives
            // src.
            let mut last_dst = $u8s::<S>::splat($simd, 0);
            let mut last_res = src;
            for dst in chunks {
                let dst: &mut [u8; $px * 4] = dst.as_flattened_mut().try_into().unwrap();
                let dst_v = $u8s::<S>::simd_from($simd, *dst);
                if !$simd.$all_true($simd.$simd_eq(dst_v, last_dst)) {
                    // the egui blend: dst * alpha_compl / 255, then dst.saturating_add(src)
                    last_res = $unorm_mult($simd, dst_v, alpha_compl).saturating_add(src);
                    last_dst = dst_v;
                }
                last_res.store_array(dst);
            }
        }
        rest
    }};
}

/// Draws `src` over each `dst[i]`, like `reference::egui_blend_u8_slice_one_src` and [`egui_blend_u8_simd`].
///
/// One vector at a time: 16 pixels on AVX-512, 8 on AVX2, 4 on SSE4.2 and NEON, then the smaller widths for the
/// rest, then one by one.
#[inline(always)]
pub fn egui_blend_u8_slice_one_src_simd<S: Simd>(simd: S, src: [u8; 4], dst: &mut [[u8; 4]]) {
    let src32 = u32::from_le_bytes(src);
    let alpha_compl = 0xFF ^ src[3];

    let dst = if <S::u32s as SimdBase<S>>::LEN >= 16 {
        egui_blend_one_src_chunks!(
            simd,
            simd.splat_u32x16(src32).bitcast(),
            simd.splat_u8x64(alpha_compl),
            dst,
            16,
            u8x64,
            simd_eq_u8x64,
            all_true_mask8x64,
            unorm_mult_u8x64
        )
    } else {
        dst
    };
    let dst = if <S::u32s as SimdBase<S>>::LEN >= 8 {
        egui_blend_one_src_chunks!(
            simd,
            simd.splat_u32x8(src32).bitcast(),
            simd.splat_u8x32(alpha_compl),
            dst,
            8,
            u8x32,
            simd_eq_u8x32,
            all_true_mask8x32,
            unorm_mult_u8x32
        )
    } else {
        dst
    };
    let dst = egui_blend_one_src_chunks!(
        simd,
        simd.splat_u32x4(src32).bitcast(),
        simd.splat_u8x16(alpha_compl),
        dst,
        4,
        u8x16,
        simd_eq_u8x16,
        all_true_mask8x16,
        unorm_mult_u8x16
    );

    for dst in dst {
        *dst = egui_blend_u8_simd(simd, src, *dst);
    }
}

/// The scalar versions of the `_simd` functions, what they are tested against.
#[cfg(any(test, feature = "research"))]
pub mod research;

#[cfg(test)]
mod reference {
    use super::Vec4;

    /// Rounded 0..255 floats to bytes. Prefer [`vec4_255_to_u8x4_simd`] in hot code.
    #[inline(always)]
    pub(crate) fn vec4_255_to_u8x4(v: &Vec4) -> [u8; 4] {
        let v = v.clamp(Vec4::ZERO, Vec4::splat(255.0)) + 0.5;
        [v.x as u8, v.y as u8, v.z as u8, v.w as u8]
    }

    /// transforms 4 bytes RGBA into 8 bytes 0R0G0B0A
    #[inline(always)]
    pub(crate) fn as_color16(color: u32) -> u64 {
        let x = color as u64;
        let x = ((x & 0xFFFF0000) << 16) | (x & 0xFFFF);
        ((x & 0x0000FF000000FF00) << 8) | (x & 0x000000FF000000FF)
    }

    #[inline(always)]
    // Jerry R. Van Aken - Alpha Blending with No Division Operations https://arxiv.org/pdf/2202.02864
    // Input should be 0..255, is multiplied as if it were 0..1f
    pub(crate) fn unorm_mult(mut a: u32, b: u32) -> u32 {
        a *= b;
        a += 0x80;
        a += a >> 8;
        a >> 8
    }

    pub(crate) fn egui_blend_u8_slice(src: &[[u8; 4]], dst: &mut [[u8; 4]]) {
        for (pixel, src) in dst.iter_mut().zip(src) {
            *pixel = egui_blend_u8(*src, *pixel);
        }
    }
    /// dst[i] = blend(src * tint_fn(), dst[i]) // As unorm
    /// blend fn is (ONE, ONE_MINUS_SRC_ALPHA)
    pub(crate) fn egui_blend_u8_slice_one_src_tinted_fn(
        src: [u8; 4],
        mut tint_fn: impl FnMut() -> [u8; 4],
        dst: &mut [[u8; 4]],
    ) {
        for pixel in dst.iter_mut() {
            // unorm_mult(255, t) == t, and untextured shapes have a white src
            let src = if src == [255; 4] {
                tint_fn()
            } else {
                unorm_mult4x4(tint_fn(), src)
            };
            *pixel = egui_blend_u8(src, *pixel);
        }
    }

    /// dst[i] = blend(src[i] * tint, dst[i]) // As unorm
    /// blend fn is (ONE, ONE_MINUS_SRC_ALPHA)
    pub(crate) fn egui_blend_u8_slice_tinted(src: &[[u8; 4]], tint: [u8; 4], dst: &mut [[u8; 4]]) {
        for (pixel, tex_color) in dst.iter_mut().zip(src) {
            *pixel = egui_blend_u8(unorm_mult4x4(tint, *tex_color), *pixel);
        }
    }

    /// dst[i] = blend(src, dst[i])
    /// blend fn is (ONE, ONE_MINUS_SRC_ALPHA)
    pub(crate) fn egui_blend_u8_slice_one_src(src: [u8; 4], dst: &mut [[u8; 4]]) {
        for pixel in dst {
            *pixel = egui_blend_u8(src, *pixel);
        }
    }

    // https://www.lgfae.com/posts/alpha-blend-with-simd/
    /// blend fn is (ONE, ONE_MINUS_SRC_ALPHA)
    #[inline(always)]
    pub(crate) fn egui_blend_u8(src: [u8; 4], mut dst: [u8; 4]) -> [u8; 4] {
        let a = src[3];
        if a == 255 {
            return src;
        }
        if a != 0 {
            let alpha = a as u64;
            let alpha_compl = 0xFF ^ alpha;
            let dst64 = as_color16(u32::from_le_bytes(dst));

            let res16 = dst64 * alpha_compl + 0x0080008000800080;
            let res8 = res16 + ((res16 >> 8) & 0x00FF00FF00FF00FF);

            // transform the result back to 32 bytes
            let res = (res8 >> 8) & 0x00FF00FF00FF00FF;
            let res = (res | (res >> 8)) & 0x0000FFFF0000FFFF;
            let res = res | (res >> 16);
            dst = u32::to_le_bytes((res & 0x00000000FFFFFFFF) as u32);
        }

        [
            dst[0].saturating_add(src[0]),
            dst[1].saturating_add(src[1]),
            dst[2].saturating_add(src[2]),
            dst[3].saturating_add(src[3]),
        ]
    }

    #[inline(always)]
    pub(crate) fn unorm_mult4x4(a: [u8; 4], b: [u8; 4]) -> [u8; 4] {
        [
            unorm_mult(a[0] as u32, b[0] as u32) as u8,
            unorm_mult(a[1] as u32, b[1] as u32) as u8,
            unorm_mult(a[2] as u32, b[2] as u32) as u8,
            unorm_mult(a[3] as u32, b[3] as u32) as u8,
        ]
    }

    /// Rounded 0..1 floats to 0..255 bytes. Hot in gradients (once per pixel), where the 4 saturating `as u8` casts
    /// of the generic version are the main cost.
    #[inline(always)]
    pub(crate) fn vec4_to_u8x4(v: &Vec4) -> [u8; 4] {
        vec4_255_to_u8x4(&(*v * 255.0))
    }
}

#[inline(always)]
pub fn u8x4_to_vec4(v: &[u8; 4]) -> Vec4 {
    vec4(
        v[0] as f32 / 255.0,
        v[1] as f32 / 255.0,
        v[2] as f32 / 255.0,
        v[3] as f32 / 255.0,
    )
}

/// Bytes to 0..255 floats, without the divide of [`u8x4_to_vec4`].
#[inline(always)]
pub fn u8x4_to_vec4_255(v: &[u8; 4]) -> Vec4 {
    vec4(v[0] as f32, v[1] as f32, v[2] as f32, v[3] as f32)
}

#[inline(always)]
pub fn swizzle_rgba_bgra(a: [u8; 4]) -> [u8; 4] {
    // On a `u32`, for LLVM to vectorize the loops: it doesn't with the bytes one by one
    let rgba = u32::from_le_bytes(a);
    ((rgba & 0xff00_ff00) | (rgba.rotate_left(16) & 0x00ff_00ff)).to_le_bytes()
}

/// [`swizzle_rgba_bgra`] of each pixel.
#[inline(always)]
pub fn swizzle_rgba_bgra_slice_simd<S: Simd>(simd: S, pixels: &mut [[u8; 4]]) {
    simd.vectorize(
        #[inline(always)]
        || {
            for pixel in pixels {
                *pixel = swizzle_rgba_bgra(*pixel);
            }
        },
    );
}

/// Checks that the `_simd` functions give exactly the same results as [`reference`] on pseudo random data,
/// for every slice length up to 40 so that all the SIMD loop tails are covered.
#[cfg(test)]
fn assert_matches_generic<S: Simd>(simd: S) {
    use alloc::vec::Vec;

    fn pseudo_random_pixels(seed: &mut u32, n: usize) -> Vec<[u8; 4]> {
        (0..n)
            .map(|_| {
                *seed ^= *seed << 13;
                *seed ^= *seed >> 17;
                *seed ^= *seed << 5;
                let mut px = seed.to_le_bytes();
                // Mix in the alpha special cases
                match px[0] % 8 {
                    0 => px[3] = 0,
                    1 => px[3] = 255,
                    _ => (),
                }
                px
            })
            .collect()
    }

    // vec4_to_u8x4: special values, exact x.5 ties after * 255 and their neighbours, and random values
    let mut values = Vec::from([
        0.0,
        -0.0,
        1.0,
        0.5,
        -1.0,
        2.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MIN_POSITIVE,
        1.0 - f32::EPSILON,
    ]);
    for i in 0..=255 {
        let tie = (i as f32 + 0.5) / 255.0;
        values.extend([
            tie,
            f32::from_bits(tie.to_bits() - 1),
            f32::from_bits(tie.to_bits() + 1),
        ]);
        values.push(i as f32 / 255.0);
    }
    let mut seed = 0x1234_5678u32;
    for _ in 0..100_000 {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        values.push(seed as f32 / u32::MAX as f32 * 1.2 - 0.1);
    }
    for chunk in values.chunks(4).chain(values[1..].chunks(4)) {
        let get = |i: usize| chunk.get(i).copied().unwrap_or(0.25);
        let v = vec4(get(0), get(1), get(2), get(3));
        assert_eq!(
            vec4_to_u8x4_simd(simd, &v),
            reference::vec4_to_u8x4(&v),
            "vec4_to_u8x4 {v:?}"
        );
    }

    let mut seed = 0x1234_5678;
    for n in 0..40 {
        for k in 0..20 {
            let src = pseudo_random_pixels(&mut seed, n);
            let mut dst = pseudo_random_pixels(&mut seed, n);
            // Also uniform, zeroed and partly uniform dst, which SIMD versions may shortcut
            match k % 4 {
                1 => dst
                    .iter_mut()
                    .for_each(|p| *p = src.first().copied().unwrap_or_default()),
                2 => dst.iter_mut().for_each(|p| *p = [0; 4]),
                3 => dst
                    .iter_mut()
                    .skip(n / 3)
                    .take(n / 2)
                    .for_each(|p| *p = [7, 8, 9, 10]),
                _ => (),
            }
            // a gradient that goes a bit past 0..1, for the clamping
            let mut random = || {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed as f32 / u32::MAX as f32
            };
            let start = vec4(random(), random(), random(), random()) * 1.2 - Vec4::splat(0.1);
            let step = (vec4(random(), random(), random(), random()) - Vec4::splat(0.5)) * 0.1;
            let stepper = || crate::raster::bary::AttributeStepper {
                base: start,
                step_x: step,
                step_y: Vec4::ZERO,
                row: Vec4::ZERO,
                attr: start,
            };
            let mut swizzled = src.clone();
            swizzle_rgba_bgra_slice_simd(simd, &mut swizzled);
            let expected: Vec<_> = src.iter().map(|&[r, g, b, a]| [b, g, r, a]).collect();
            assert_eq!(swizzled, expected);

            let one = pseudo_random_pixels(&mut seed, 2);
            let [r, g, b, _] = one[0];
            for one_src in [one[0], [r, g, b, 0], [r, g, b, 255], [255; 4]] {
                let (mut a, mut b) = (dst.clone(), dst.clone());
                egui_blend_u8_slice_simd(simd, &src, &mut a);
                reference::egui_blend_u8_slice(&src, &mut b);
                assert_eq!(a, b, "egui_blend_u8_slice n={n}");

                let (mut a, mut b) = (dst.clone(), dst.clone());
                egui_blend_u8_slice_tinted_simd(simd, &src, one[1], &mut a);
                reference::egui_blend_u8_slice_tinted(&src, one[1], &mut b);
                assert_eq!(a, b, "egui_blend_u8_slice_tinted n={n}");

                for tint in [None, Some(one[1])] {
                    let (mut a, mut b) = (dst.clone(), dst.clone());
                    egui_blend_u8_slice_swizzled_simd(simd, &src, tint, &mut a);
                    reference::egui_blend_u8_slice_tinted(
                        &swizzled,
                        tint.unwrap_or([255; 4]),
                        &mut b,
                    );
                    assert_eq!(a, b, "egui_blend_u8_slice_swizzled n={n} {tint:?}");
                }

                let (mut a, mut b) = (dst.clone(), dst.clone());
                let (mut sa, mut sb) = (stepper(), stepper());
                egui_blend_u8_slice_one_src_tinted_fn_simd(
                    simd,
                    (one_src != [255; 4]).then_some(one_src),
                    &mut sa,
                    &mut a,
                );
                reference::egui_blend_u8_slice_one_src_tinted_fn(
                    one_src,
                    || {
                        let v = reference::vec4_to_u8x4(&sb.attr);
                        sb.col_step();
                        v
                    },
                    &mut b,
                );
                assert_eq!(a, b, "egui_blend_u8_slice_one_src_tinted_fn n={n}");
                // stepped once per pixel
                assert_eq!(
                    sa.attr, sb.attr,
                    "egui_blend_u8_slice_one_src_tinted_fn steps n={n}"
                );

                let (mut a, mut b) = (dst.clone(), dst.clone());
                egui_blend_u8_slice_one_src_simd(simd, one_src, &mut a);
                reference::egui_blend_u8_slice_one_src(one_src, &mut b);
                assert_eq!(a, b, "egui_blend_u8_slice_one_src n={n}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every level this CPU has, from the baseline to the best one
    #[test]
    fn simd_matches_reference() {
        let level = fearless_simd::Level::new();
        #[cfg(target_arch = "x86_64")]
        {
            if let Some(simd) = level.as_sse2() {
                simd.vectorize(|| assert_matches_generic(simd));
            }
            if let Some(simd) = level.as_sse4_2() {
                simd.vectorize(|| assert_matches_generic(simd));
            }
            if let Some(simd) = level.as_avx2() {
                simd.vectorize(|| assert_matches_generic(simd));
            }
            if let Some(simd) = level.as_avx512() {
                simd.vectorize(|| assert_matches_generic(simd));
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        fearless_simd::dispatch!(level, simd => assert_matches_generic(simd));
    }
}
