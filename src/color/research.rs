//! The kernels behind the tables of the [`super`] docs, kept to measure them again: checked by the tests, run by
//! `benches/research.rs`.
//!
//! Each kernel does one register of `unorm_mult` (`round(a * b / 255)` for each byte) or of the egui blend
//! (`src + dst * (255 - src.a) / 255`). They are [`fearless_simd::kernel!`]s, safe to call with the token of their
//! level, and the `_slice` loops run one over whole slices, its constants hoisted out of the loop.
//!
//! - `shift_add`: `/ 255` as `(x + (x >> 8)) >> 8`.
//! - `mulhi`: `/ 255` as `pmulhuw(x, 0x0101)`.
//! - `full`: a full register of bytes, unpacked to 2 registers of u16 (`punpcklbw` + `punpckhbw` within each
//!   128-bit block) and packed back (`packuswb`), so the u16 math covers all the pixels of the register.
//! - `half`: half a register of bytes, widened to one register of u16 (`pmovzxbw`) and narrowed back, as in
//!   <https://www.lgfae.com/posts/alpha-blend-with-simd/>: each register of u16 math covers half the pixels.
//! - `main`: the base, the hand-written kernels of the `main` branch (`color/sse41.rs`, `avx2.rs` and `neon.rs` at
//!   `c70e02d`, before the fearless_simd port): `egui_blend_u8_slice`, 2 pixels per loop with SSE4.1 and NEON, 4 with
//!   AVX2, and `unorm_mult4x4`, 1 pixel per call with SSE4.1 and NEON (AVX2 used the scalar one).
//!
//! To measure one with llvm-mca, build the bench (`cargo bench --features research --no-run`), take the inner loop
//! of its `_slice` from the binary (`objdump -d --no-show-raw-insn -C`, in `vectorize_*::<…_slice::{closure#0}>`), and run
//! `llvm-mca -mtriple=x86_64 -mcpu=znver3 -iterations=1000` on it.

use fearless_simd::{Simd, SimdBase, SimdInto};

/// `a` and `b` by `N` bytes, with the `N` bytes of `out` to write their result to
fn chunks<'a, const N: usize>(
    a: &'a [u8],
    b: &'a [u8],
    out: &'a mut [u8],
) -> impl Iterator<Item = ((&'a [u8; N], &'a [u8; N]), &'a mut [u8; N])> {
    a.as_chunks::<N>()
        .0
        .iter()
        .zip(b.as_chunks::<N>().0)
        .zip(out.as_chunks_mut::<N>().0)
}

/// A loop of `$kernel` over the whole registers of `a`, `b` and `out`, each `$vec` of `$level`. For the blend, `a`
/// is the src and `b` the dst.
macro_rules! slice_loop {
    ($(#[$doc:meta])* $name:ident, $level:ident, $vec:ident, $kernel:ident) => {
        $(#[$doc])*
        #[inline(never)]
        pub fn $name(simd: $level, a: &[u8], b: &[u8], out: &mut [u8]) {
            simd.vectorize(
                #[inline(always)]
                || {
                    for ((a, b), out) in chunks(a, b, out) {
                        let a: fearless_simd::$vec<$level> = (*a).simd_into(simd);
                        let b: fearless_simd::$vec<$level> = (*b).simd_into(simd);
                        let res: fearless_simd::$vec<$level> = $kernel(simd, a.into(), b.into()).simd_into(simd);
                        res.store_array(out);
                    }
                },
            )
        }
    };
}

/// [`slice_loop`] of a kernel that reads and writes the low `$bytes` bytes of a 16 bytes register
macro_rules! slice_loop_low {
    ($(#[$doc:meta])* $name:ident, $level:ident, $bytes:literal, $kernel:ident) => {
        $(#[$doc])*
        #[inline(never)]
        pub fn $name(simd: $level, a: &[u8], b: &[u8], out: &mut [u8]) {
            simd.vectorize(
                #[inline(always)]
                || {
                    let low = |x: &[u8; $bytes]| -> fearless_simd::u8x16<$level> {
                        let mut bytes = [0; 16];
                        bytes[..$bytes].copy_from_slice(x);
                        bytes.simd_into(simd)
                    };
                    for ((a, b), out) in chunks::<$bytes>(a, b, out) {
                        let res: fearless_simd::u8x16<$level> = $kernel(simd, low(a).into(), low(b).into()).simd_into(simd);
                        out.copy_from_slice(&<[u8; 16]>::from(res)[..$bytes]);
                    }
                },
            )
        }
    };
}

#[cfg(target_arch = "x86_64")]
pub mod x86 {
    use super::*;
    use core::arch::x86_64::*;
    use fearless_simd::{Avx2, Avx512, Sse4_2};

    fearless_simd::kernel!(
        /// Full register, SSE: 16 bytes (4 pixels), shift + add + shift
        #[inline(always)]
        pub fn sse_full_shift_add(sse4: Sse4_2, a: __m128i, b: __m128i) -> __m128i {
            let (z, r) = (_mm_setzero_si128(), _mm_set1_epi16(0x80));
            let lo = _mm_add_epi16(
                _mm_mullo_epi16(_mm_unpacklo_epi8(a, z), _mm_unpacklo_epi8(b, z)),
                r,
            );
            let hi = _mm_add_epi16(
                _mm_mullo_epi16(_mm_unpackhi_epi8(a, z), _mm_unpackhi_epi8(b, z)),
                r,
            );
            let lo = _mm_srli_epi16::<8>(_mm_add_epi16(lo, _mm_srli_epi16::<8>(lo)));
            let hi = _mm_srli_epi16::<8>(_mm_add_epi16(hi, _mm_srli_epi16::<8>(hi)));
            _mm_packus_epi16(lo, hi)
        }
    );

    fearless_simd::kernel!(
        /// Full register, SSE: 16 bytes (4 pixels), `pmulhuw`
        #[inline(always)]
        pub fn sse_full_mulhi(sse4: Sse4_2, a: __m128i, b: __m128i) -> __m128i {
            let (z, r, m) = (
                _mm_setzero_si128(),
                _mm_set1_epi16(0x80),
                _mm_set1_epi16(0x0101),
            );
            let lo = _mm_add_epi16(
                _mm_mullo_epi16(_mm_unpacklo_epi8(a, z), _mm_unpacklo_epi8(b, z)),
                r,
            );
            let hi = _mm_add_epi16(
                _mm_mullo_epi16(_mm_unpackhi_epi8(a, z), _mm_unpackhi_epi8(b, z)),
                r,
            );
            _mm_packus_epi16(_mm_mulhi_epu16(lo, m), _mm_mulhi_epu16(hi, m))
        }
    );

    fearless_simd::kernel!(
        /// Half register, SSE: the low 8 bytes (2 pixels), shift + add + shift. The result is in both halves.
        #[inline(always)]
        pub fn sse_half_shift_add(sse4: Sse4_2, a: __m128i, b: __m128i) -> __m128i {
            let r = _mm_set1_epi16(0x80);
            let x = _mm_add_epi16(
                _mm_mullo_epi16(_mm_cvtepu8_epi16(a), _mm_cvtepu8_epi16(b)),
                r,
            );
            let x = _mm_srli_epi16::<8>(_mm_add_epi16(x, _mm_srli_epi16::<8>(x)));
            _mm_packus_epi16(x, x)
        }
    );

    fearless_simd::kernel!(
        /// Half register, SSE: the low 8 bytes (2 pixels), `pmulhuw`. The result is in both halves.
        #[inline(always)]
        pub fn sse_half_mulhi(sse4: Sse4_2, a: __m128i, b: __m128i) -> __m128i {
            let (r, m) = (_mm_set1_epi16(0x80), _mm_set1_epi16(0x0101));
            let x = _mm_add_epi16(
                _mm_mullo_epi16(_mm_cvtepu8_epi16(a), _mm_cvtepu8_epi16(b)),
                r,
            );
            let x = _mm_mulhi_epu16(x, m);
            _mm_packus_epi16(x, x)
        }
    );

    fearless_simd::kernel!(
        /// Full register, AVX2: 32 bytes (8 pixels), shift + add + shift, in-lane unpack and pack
        #[inline(always)]
        pub fn avx2_full_shift_add(avx2: Avx2, a: __m256i, b: __m256i) -> __m256i {
            let (z, r) = (_mm256_setzero_si256(), _mm256_set1_epi16(0x80));
            let lo = _mm256_add_epi16(
                _mm256_mullo_epi16(_mm256_unpacklo_epi8(a, z), _mm256_unpacklo_epi8(b, z)),
                r,
            );
            let hi = _mm256_add_epi16(
                _mm256_mullo_epi16(_mm256_unpackhi_epi8(a, z), _mm256_unpackhi_epi8(b, z)),
                r,
            );
            let lo = _mm256_srli_epi16::<8>(_mm256_add_epi16(lo, _mm256_srli_epi16::<8>(lo)));
            let hi = _mm256_srli_epi16::<8>(_mm256_add_epi16(hi, _mm256_srli_epi16::<8>(hi)));
            _mm256_packus_epi16(lo, hi)
        }
    );

    fearless_simd::kernel!(
        /// Full register, AVX2: 32 bytes (8 pixels), `pmulhuw`
        #[inline(always)]
        pub fn avx2_full_mulhi(avx2: Avx2, a: __m256i, b: __m256i) -> __m256i {
            let (z, r, m) = (
                _mm256_setzero_si256(),
                _mm256_set1_epi16(0x80),
                _mm256_set1_epi16(0x0101),
            );
            let lo = _mm256_add_epi16(
                _mm256_mullo_epi16(_mm256_unpacklo_epi8(a, z), _mm256_unpacklo_epi8(b, z)),
                r,
            );
            let hi = _mm256_add_epi16(
                _mm256_mullo_epi16(_mm256_unpackhi_epi8(a, z), _mm256_unpackhi_epi8(b, z)),
                r,
            );
            _mm256_packus_epi16(_mm256_mulhi_epu16(lo, m), _mm256_mulhi_epu16(hi, m))
        }
    );

    fearless_simd::kernel!(
        /// Half register, AVX2: 16 bytes (4 pixels), shift + add + shift, cross-lane widen and narrow
        #[inline(always)]
        pub fn avx2_half_shift_add(avx2: Avx2, a: __m128i, b: __m128i) -> __m128i {
            let r = _mm256_set1_epi16(0x80);
            let x = _mm256_add_epi16(
                _mm256_mullo_epi16(_mm256_cvtepu8_epi16(a), _mm256_cvtepu8_epi16(b)),
                r,
            );
            let x = _mm256_srli_epi16::<8>(_mm256_add_epi16(x, _mm256_srli_epi16::<8>(x)));
            _mm_packus_epi16(_mm256_castsi256_si128(x), _mm256_extracti128_si256::<1>(x))
        }
    );

    fearless_simd::kernel!(
        /// Half register, AVX2: 16 bytes (4 pixels), `pmulhuw`, cross-lane widen and narrow
        #[inline(always)]
        pub fn avx2_half_mulhi(avx2: Avx2, a: __m128i, b: __m128i) -> __m128i {
            let (r, m) = (_mm256_set1_epi16(0x80), _mm256_set1_epi16(0x0101));
            let x = _mm256_add_epi16(
                _mm256_mullo_epi16(_mm256_cvtepu8_epi16(a), _mm256_cvtepu8_epi16(b)),
                r,
            );
            let x = _mm256_mulhi_epu16(x, m);
            _mm_packus_epi16(_mm256_castsi256_si128(x), _mm256_extracti128_si256::<1>(x))
        }
    );

    fearless_simd::kernel!(
        /// Full register, AVX-512: 64 bytes (16 pixels), shift + add + shift, in-lane unpack and pack
        #[inline(always)]
        pub fn avx512_full_shift_add(avx512: Avx512, a: __m512i, b: __m512i) -> __m512i {
            let (z, r) = (_mm512_setzero_si512(), _mm512_set1_epi16(0x80));
            let lo = _mm512_add_epi16(
                _mm512_mullo_epi16(_mm512_unpacklo_epi8(a, z), _mm512_unpacklo_epi8(b, z)),
                r,
            );
            let hi = _mm512_add_epi16(
                _mm512_mullo_epi16(_mm512_unpackhi_epi8(a, z), _mm512_unpackhi_epi8(b, z)),
                r,
            );
            let lo = _mm512_srli_epi16::<8>(_mm512_add_epi16(lo, _mm512_srli_epi16::<8>(lo)));
            let hi = _mm512_srli_epi16::<8>(_mm512_add_epi16(hi, _mm512_srli_epi16::<8>(hi)));
            _mm512_packus_epi16(lo, hi)
        }
    );

    fearless_simd::kernel!(
        /// Full register, AVX-512: 64 bytes (16 pixels), `pmulhuw`
        #[inline(always)]
        pub fn avx512_full_mulhi(avx512: Avx512, a: __m512i, b: __m512i) -> __m512i {
            let (z, r, m) = (
                _mm512_setzero_si512(),
                _mm512_set1_epi16(0x80),
                _mm512_set1_epi16(0x0101),
            );
            let lo = _mm512_add_epi16(
                _mm512_mullo_epi16(_mm512_unpacklo_epi8(a, z), _mm512_unpacklo_epi8(b, z)),
                r,
            );
            let hi = _mm512_add_epi16(
                _mm512_mullo_epi16(_mm512_unpackhi_epi8(a, z), _mm512_unpackhi_epi8(b, z)),
                r,
            );
            _mm512_packus_epi16(_mm512_mulhi_epu16(lo, m), _mm512_mulhi_epu16(hi, m))
        }
    );

    fearless_simd::kernel!(
        /// Half register, AVX-512: 32 bytes (8 pixels), shift + add + shift, narrowed with `vpmovwb`
        #[inline(always)]
        pub fn avx512_half_shift_add(avx512: Avx512, a: __m256i, b: __m256i) -> __m256i {
            let r = _mm512_set1_epi16(0x80);
            let x = _mm512_add_epi16(
                _mm512_mullo_epi16(_mm512_cvtepu8_epi16(a), _mm512_cvtepu8_epi16(b)),
                r,
            );
            let x = _mm512_srli_epi16::<8>(_mm512_add_epi16(x, _mm512_srli_epi16::<8>(x)));
            _mm512_cvtepi16_epi8(x)
        }
    );

    fearless_simd::kernel!(
        /// Half register, AVX-512: 32 bytes (8 pixels), `pmulhuw`, narrowed with `vpmovwb`
        #[inline(always)]
        pub fn avx512_half_mulhi(avx512: Avx512, a: __m256i, b: __m256i) -> __m256i {
            let (r, m) = (_mm512_set1_epi16(0x80), _mm512_set1_epi16(0x0101));
            let x = _mm512_add_epi16(
                _mm512_mullo_epi16(_mm512_cvtepu8_epi16(a), _mm512_cvtepu8_epi16(b)),
                r,
            );
            _mm512_cvtepi16_epi8(_mm512_mulhi_epu16(x, m))
        }
    );

    /// `pshufb` indices of the alpha of each pixel for 16 bytes, `i | 3`
    const ALPHA_IDX_U8: [u8; 16] = [3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15];
    /// `pshufb` indices of the alpha of each pixel for 8 u16, as `[alpha byte, zero]`
    const ALPHA_IDX_U16: [u8; 16] = [
        6, 0x80, 6, 0x80, 6, 0x80, 6, 0x80, 14, 0x80, 14, 0x80, 14, 0x80, 14, 0x80,
    ];

    /// `x` in a 128-bit register of `simd`
    #[inline(always)]
    fn bytes128<S: Simd>(simd: S, x: [u8; 16]) -> fearless_simd::u8x16<S> {
        x.simd_into(simd)
    }

    fearless_simd::kernel!(
        /// The egui blend on a full register, SSE: 16 bytes (4 pixels). The alpha shuffle, the not and the
        /// saturating add are on bytes.
        #[inline(always)]
        pub fn sse_blend_full(sse4: Sse4_2, src: __m128i, dst: __m128i) -> __m128i {
            let (z, r, m) = (
                _mm_setzero_si128(),
                _mm_set1_epi16(0x80),
                _mm_set1_epi16(0x0101),
            );
            let ac = _mm_xor_si128(
                _mm_shuffle_epi8(src, bytes128(sse4, ALPHA_IDX_U8).into()),
                _mm_set1_epi8(-1),
            );
            let lo = _mm_add_epi16(
                _mm_mullo_epi16(_mm_unpacklo_epi8(dst, z), _mm_unpacklo_epi8(ac, z)),
                r,
            );
            let hi = _mm_add_epi16(
                _mm_mullo_epi16(_mm_unpackhi_epi8(dst, z), _mm_unpackhi_epi8(ac, z)),
                r,
            );
            _mm_adds_epu8(
                _mm_packus_epi16(_mm_mulhi_epu16(lo, m), _mm_mulhi_epu16(hi, m)),
                src,
            )
        }
    );

    fearless_simd::kernel!(
        /// The egui blend on a half register, SSE: the low 8 bytes (2 pixels), everything on u16. The saturating
        /// add is the `packuswb`. The result is in both halves.
        #[inline(always)]
        pub fn sse_blend_half(sse4: Sse4_2, src: __m128i, dst: __m128i) -> __m128i {
            let (r, m) = (_mm_set1_epi16(0x80), _mm_set1_epi16(0x0101));
            let src = _mm_cvtepu8_epi16(src);
            let ac = _mm_xor_si128(
                _mm_shuffle_epi8(src, bytes128(sse4, ALPHA_IDX_U16).into()),
                _mm_set1_epi16(0x00ff),
            );
            let x = _mm_add_epi16(_mm_mullo_epi16(_mm_cvtepu8_epi16(dst), ac), r);
            let x = _mm_add_epi16(_mm_mulhi_epu16(x, m), src);
            _mm_packus_epi16(x, x)
        }
    );

    fearless_simd::kernel!(
        /// The egui blend on a full register, AVX2: 32 bytes (8 pixels)
        #[inline(always)]
        pub fn avx2_blend_full(avx2: Avx2, src: __m256i, dst: __m256i) -> __m256i {
            let (z, r, m) = (
                _mm256_setzero_si256(),
                _mm256_set1_epi16(0x80),
                _mm256_set1_epi16(0x0101),
            );
            let s = _mm256_broadcastsi128_si256(bytes128(avx2, ALPHA_IDX_U8).into());
            let ac = _mm256_xor_si256(_mm256_shuffle_epi8(src, s), _mm256_set1_epi8(-1));
            let lo = _mm256_add_epi16(
                _mm256_mullo_epi16(_mm256_unpacklo_epi8(dst, z), _mm256_unpacklo_epi8(ac, z)),
                r,
            );
            let hi = _mm256_add_epi16(
                _mm256_mullo_epi16(_mm256_unpackhi_epi8(dst, z), _mm256_unpackhi_epi8(ac, z)),
                r,
            );
            _mm256_adds_epu8(
                _mm256_packus_epi16(_mm256_mulhi_epu16(lo, m), _mm256_mulhi_epu16(hi, m)),
                src,
            )
        }
    );

    fearless_simd::kernel!(
        /// The egui blend on a half register, AVX2: 16 bytes (4 pixels), everything on u16
        #[inline(always)]
        pub fn avx2_blend_half(avx2: Avx2, src: __m128i, dst: __m128i) -> __m128i {
            let (r, m) = (_mm256_set1_epi16(0x80), _mm256_set1_epi16(0x0101));
            let s = _mm256_broadcastsi128_si256(bytes128(avx2, ALPHA_IDX_U16).into());
            let src = _mm256_cvtepu8_epi16(src);
            let ac = _mm256_xor_si256(_mm256_shuffle_epi8(src, s), _mm256_set1_epi16(0x00ff));
            let x = _mm256_add_epi16(_mm256_mullo_epi16(_mm256_cvtepu8_epi16(dst), ac), r);
            let x = _mm256_add_epi16(_mm256_mulhi_epu16(x, m), src);
            _mm_packus_epi16(_mm256_castsi256_si128(x), _mm256_extracti128_si256::<1>(x))
        }
    );

    fearless_simd::kernel!(
        /// The egui blend on a full register, AVX-512: 64 bytes (16 pixels)
        #[inline(always)]
        pub fn avx512_blend_full(avx512: Avx512, src: __m512i, dst: __m512i) -> __m512i {
            let (z, r, m) = (
                _mm512_setzero_si512(),
                _mm512_set1_epi16(0x80),
                _mm512_set1_epi16(0x0101),
            );
            let s = _mm512_broadcast_i32x4(bytes128(avx512, ALPHA_IDX_U8).into());
            let ac = _mm512_xor_si512(_mm512_shuffle_epi8(src, s), _mm512_set1_epi8(-1));
            let lo = _mm512_add_epi16(
                _mm512_mullo_epi16(_mm512_unpacklo_epi8(dst, z), _mm512_unpacklo_epi8(ac, z)),
                r,
            );
            let hi = _mm512_add_epi16(
                _mm512_mullo_epi16(_mm512_unpackhi_epi8(dst, z), _mm512_unpackhi_epi8(ac, z)),
                r,
            );
            _mm512_adds_epu8(
                _mm512_packus_epi16(_mm512_mulhi_epu16(lo, m), _mm512_mulhi_epu16(hi, m)),
                src,
            )
        }
    );

    fearless_simd::kernel!(
        /// The egui blend on a half register, AVX-512: 32 bytes (8 pixels), everything on u16, narrowed with the
        /// saturating `vpmovuswb` (2 µops on Intel, like `vpmovwb`)
        #[inline(always)]
        pub fn avx512_blend_half(avx512: Avx512, src: __m256i, dst: __m256i) -> __m256i {
            let (r, m) = (_mm512_set1_epi16(0x80), _mm512_set1_epi16(0x0101));
            let s = _mm512_broadcast_i32x4(bytes128(avx512, ALPHA_IDX_U16).into());
            let src = _mm512_cvtepu8_epi16(src);
            let ac = _mm512_xor_si512(_mm512_shuffle_epi8(src, s), _mm512_set1_epi16(0x00ff));
            let x = _mm512_add_epi16(_mm512_mullo_epi16(_mm512_cvtepu8_epi16(dst), ac), r);
            let x = _mm512_add_epi16(_mm512_mulhi_epu16(x, m), src);
            _mm512_cvtusepi16_epi8(x)
        }
    );

    fearless_simd::kernel!(
        /// Main, SSE4.1 `egui_blend_u8_slice`: the low 8 bytes (2 pixels) widened with `pmovzxbw`, the alpha
        /// broadcast with `pshuflw` + `pshufhw`, `255 - alpha` with `psubw`, `/ 255` with `pmulhuw`
        #[inline(always)]
        pub fn sse_blend_main(sse4: Sse4_2, src8: __m128i, dst8: __m128i) -> __m128i {
            let (ones, e1, e2) = (
                _mm_set1_epi16(0x00ff),
                _mm_set1_epi16(0x0080),
                _mm_set1_epi16(0x0101),
            );
            let (src16, dst16) = (_mm_cvtepu8_epi16(src8), _mm_cvtepu8_epi16(dst8));
            let a = _mm_shufflehi_epi16::<0b11111111>(_mm_shufflelo_epi16::<0b11111111>(src16));
            let alpha_compl = _mm_sub_epi16(ones, a);
            let res16 = _mm_mulhi_epu16(_mm_add_epi16(_mm_mullo_epi16(dst16, alpha_compl), e1), e2);
            _mm_adds_epu8(_mm_packus_epi16(res16, res16), src8)
        }
    );

    fearless_simd::kernel!(
        /// Main, SSE4.1 `unorm_mult4x4`: the low 4 bytes (1 pixel), shift + add + shift
        #[inline(always)]
        pub fn sse_unorm_mult_main(sse4: Sse4_2, a: __m128i, b: __m128i) -> __m128i {
            let e1 = _mm_set1_epi16(0x0080);
            let x = _mm_add_epi16(
                _mm_mullo_epi16(_mm_cvtepu8_epi16(a), _mm_cvtepu8_epi16(b)),
                e1,
            );
            let x = _mm_srli_epi16::<8>(_mm_add_epi16(x, _mm_srli_epi16::<8>(x)));
            _mm_packus_epi16(x, _mm_setzero_si128())
        }
    );

    fearless_simd::kernel!(
        /// Main, AVX2 `egui_blend_u8_slice`: 16 bytes (4 pixels) widened to a ymm with `vpmovzxbw`, the alpha
        /// broadcast with `vpshuflw` + `vpshufhw`, `255 - alpha` with `vpxor`, `/ 255` with `vpmulhuw`, narrowed with
        /// `vextracti128` + `vpackuswb`
        #[inline(always)]
        pub fn avx2_blend_main(avx2: Avx2, src8: __m128i, dst8: __m128i) -> __m128i {
            let (src16, dst16) = (_mm256_cvtepu8_epi16(src8), _mm256_cvtepu8_epi16(dst8));
            let a =
                _mm256_shufflehi_epi16::<0b11111111>(_mm256_shufflelo_epi16::<0b11111111>(src16));
            let alpha_compl = _mm256_xor_si256(_mm256_set1_epi16(0x00ff), a);
            let res16 = _mm256_add_epi16(
                _mm256_mullo_epi16(dst16, alpha_compl),
                _mm256_set1_epi16(128),
            );
            let res16 = _mm256_mulhi_epu16(res16, _mm256_set1_epi16(257));
            let res8 = _mm_packus_epi16(
                _mm256_castsi256_si128(res16),
                _mm256_extracti128_si256::<1>(res16),
            );
            _mm_adds_epu8(res8, src8)
        }
    );

    slice_loop!(sse_full_shift_add_slice, Sse4_2, u8x16, sse_full_shift_add);
    slice_loop!(sse_full_mulhi_slice, Sse4_2, u8x16, sse_full_mulhi);
    slice_loop_low!(sse_half_shift_add_slice, Sse4_2, 8, sse_half_shift_add);
    slice_loop_low!(sse_half_mulhi_slice, Sse4_2, 8, sse_half_mulhi);
    slice_loop!(sse_blend_full_slice, Sse4_2, u8x16, sse_blend_full);
    slice_loop_low!(sse_blend_half_slice, Sse4_2, 8, sse_blend_half);
    slice_loop_low!(sse_blend_main_slice, Sse4_2, 8, sse_blend_main);
    slice_loop_low!(sse_unorm_mult_main_slice, Sse4_2, 4, sse_unorm_mult_main);

    slice_loop!(avx2_full_shift_add_slice, Avx2, u8x32, avx2_full_shift_add);
    slice_loop!(avx2_full_mulhi_slice, Avx2, u8x32, avx2_full_mulhi);
    slice_loop!(avx2_half_shift_add_slice, Avx2, u8x16, avx2_half_shift_add);
    slice_loop!(avx2_half_mulhi_slice, Avx2, u8x16, avx2_half_mulhi);
    slice_loop!(avx2_blend_full_slice, Avx2, u8x32, avx2_blend_full);
    slice_loop!(avx2_blend_half_slice, Avx2, u8x16, avx2_blend_half);
    slice_loop!(avx2_blend_main_slice, Avx2, u8x16, avx2_blend_main);

    slice_loop!(
        avx512_full_shift_add_slice,
        Avx512,
        u8x64,
        avx512_full_shift_add
    );
    slice_loop!(avx512_full_mulhi_slice, Avx512, u8x64, avx512_full_mulhi);
    slice_loop!(
        avx512_half_shift_add_slice,
        Avx512,
        u8x32,
        avx512_half_shift_add
    );
    slice_loop!(avx512_half_mulhi_slice, Avx512, u8x32, avx512_half_mulhi);
    slice_loop!(avx512_blend_full_slice, Avx512, u8x64, avx512_blend_full);
    slice_loop!(avx512_blend_half_slice, Avx512, u8x32, avx512_blend_half);
}

#[cfg(target_arch = "aarch64")]
pub mod neon {
    use super::*;
    use core::arch::aarch64::*;
    use fearless_simd::Neon;

    fearless_simd::kernel!(
        /// 16 bytes (4 pixels), `urshr` + `raddhn`: the kernel the crate uses
        #[inline(always)]
        pub fn neon_shift_add(neon: Neon, a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
            let lo = vmull_u8(vget_low_u8(a), vget_low_u8(b));
            let hi = vmull_high_u8(a, b);
            let res = vraddhn_u16(lo, vrshrq_n_u16::<8>(lo));
            vraddhn_high_u16(res, hi, vrshrq_n_u16::<8>(hi))
        }
    );

    fearless_simd::kernel!(
        /// 16 bytes (4 pixels), `pmulhuw` emulated with widening `umull` to u32 and `uzp2` to keep the high halves
        #[inline(always)]
        pub fn neon_mulhi(neon: Neon, a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
            let (r, m) = (vdupq_n_u16(0x80), vdupq_n_u16(0x0101));
            let lo = vaddq_u16(vmull_u8(vget_low_u8(a), vget_low_u8(b)), r);
            let hi = vaddq_u16(vmull_high_u8(a, b), r);
            let mulhi = |x: uint16x8_t| {
                let l = vmull_u16(vget_low_u16(x), vget_low_u16(m));
                let h = vmull_high_u16(x, m);
                vuzp2q_u16(vreinterpretq_u16_u32(l), vreinterpretq_u16_u32(h))
            };
            vuzp1q_u8(
                vreinterpretq_u8_u16(mulhi(lo)),
                vreinterpretq_u8_u16(mulhi(hi)),
            )
        }
    );

    fearless_simd::kernel!(
        /// Main, NEON `egui_blend_u8_slice`: the low 8 bytes (2 pixels) widened with `vmovl`, the alpha broadcast with
        /// 2 lane `dup`s, `/ 255` with shift + add + shift, narrowed with `vqmovn`. The result is in both halves.
        #[inline(always)]
        pub fn neon_blend_main(neon: Neon, src: uint8x16_t, dst: uint8x16_t) -> uint8x16_t {
            let e1 = vdupq_n_u16(0x0080);
            let src8 = vget_low_u8(src);
            let (src16, dst16) = (vmovl_u8(src8), vmovl_u8(vget_low_u8(dst)));
            let a = vcombine_u16(
                vdup_n_u16(vgetq_lane_u16::<3>(src16)),
                vdup_n_u16(vgetq_lane_u16::<7>(src16)),
            );
            let alpha_compl = vsubq_u16(vdupq_n_u16(0x00ff), a);
            let res16 = vaddq_u16(vmulq_u16(dst16, alpha_compl), e1);
            let res16 = vshrq_n_u16::<8>(vaddq_u16(res16, vshrq_n_u16::<8>(res16)));
            let res8 = vqadd_u8(vqmovn_u16(res16), src8);
            vcombine_u8(res8, res8)
        }
    );

    fearless_simd::kernel!(
        /// Main, NEON `unorm_mult4x4`: the low 4 bytes (1 pixel), shift + add + shift
        #[inline(always)]
        pub fn neon_unorm_mult_main(neon: Neon, a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
            let e1 = vdupq_n_u16(0x0080);
            let x = vaddq_u16(
                vmulq_u16(vmovl_u8(vget_low_u8(a)), vmovl_u8(vget_low_u8(b))),
                e1,
            );
            let x = vshrq_n_u16::<8>(vaddq_u16(x, vshrq_n_u16::<8>(x)));
            let x8 = vqmovn_u16(x);
            vcombine_u8(x8, x8)
        }
    );

    slice_loop!(neon_shift_add_slice, Neon, u8x16, neon_shift_add);
    slice_loop!(neon_mulhi_slice, Neon, u8x16, neon_mulhi);
    slice_loop_low!(neon_blend_main_slice, Neon, 8, neon_blend_main);
    slice_loop_low!(neon_unorm_mult_main_slice, Neon, 4, neon_unorm_mult_main);
}

/// The crate's own blend, [`super::egui_blend_u8_slice_simd`], compiled for `simd`
#[cfg(feature = "research")]
pub fn crate_blend<S: Simd>(simd: S, src: &[[u8; 4]], dst: &mut [[u8; 4]]) {
    simd.vectorize(|| super::egui_blend_u8_slice_simd(simd, src, dst))
}

#[cfg(test)]
mod tests {
    use alloc::{vec, vec::Vec};

    /// The exact `round(a * b / 255)`, the ties can't happen as 255 is odd
    fn exact_unorm_mult(a: u8, b: u8) -> u8 {
        ((a as u32 * b as u32 * 2 + 255) / 510) as u8
    }

    /// `unorm_mult` against the exact result for all the 65536 `(a, b)` pairs
    fn check_unorm_mult(slice: impl Fn(&[u8], &[u8], &mut [u8])) {
        let a: Vec<u8> = (0..=255).flat_map(|a| [a; 256]).collect();
        let b: Vec<u8> = (0..256).flat_map(|_| 0..=255).collect();
        let mut out = vec![0; a.len()];
        slice(&a, &b, &mut out);
        let expected: Vec<u8> = a
            .iter()
            .zip(&b)
            .map(|(a, b)| exact_unorm_mult(*a, *b))
            .collect();
        assert_eq!(out, expected);
    }

    /// The blend against [`super::super::reference::egui_blend_u8`] on 4096 pseudo random pixels, with the alpha
    /// special cases mixed in
    fn check_blend(slice: impl Fn(&[u8], &[u8], &mut [u8])) {
        let mut seed = 0x1234_5678u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed.to_le_bytes()
        };
        let mut src = Vec::new();
        let mut dst = Vec::new();
        for _ in 0..4096 {
            let mut px = next();
            match px[0] % 8 {
                0 => px[3] = 0,
                1 => px[3] = 255,
                _ => (),
            }
            src.extend(px);
            dst.extend(next());
        }
        let mut out = vec![0; src.len()];
        slice(&src, &dst, &mut out);
        let expected: Vec<u8> = src
            .chunks(4)
            .zip(dst.chunks(4))
            .flat_map(|(s, d)| {
                super::super::reference::egui_blend_u8(s.try_into().unwrap(), d.try_into().unwrap())
            })
            .collect();
        assert_eq!(out, expected);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_kernels_are_exact() {
        use super::x86::*;
        let level = fearless_simd::Level::new();
        if let Some(simd) = level.as_sse4_2() {
            check_unorm_mult(|a, b, out| sse_full_shift_add_slice(simd, a, b, out));
            check_unorm_mult(|a, b, out| sse_full_mulhi_slice(simd, a, b, out));
            check_unorm_mult(|a, b, out| sse_half_shift_add_slice(simd, a, b, out));
            check_unorm_mult(|a, b, out| sse_half_mulhi_slice(simd, a, b, out));
            check_blend(|a, b, out| sse_blend_full_slice(simd, a, b, out));
            check_blend(|a, b, out| sse_blend_half_slice(simd, a, b, out));
            check_blend(|a, b, out| sse_blend_main_slice(simd, a, b, out));
            check_unorm_mult(|a, b, out| sse_unorm_mult_main_slice(simd, a, b, out));
        }
        if let Some(simd) = level.as_avx2() {
            check_unorm_mult(|a, b, out| avx2_full_shift_add_slice(simd, a, b, out));
            check_unorm_mult(|a, b, out| avx2_full_mulhi_slice(simd, a, b, out));
            check_unorm_mult(|a, b, out| avx2_half_shift_add_slice(simd, a, b, out));
            check_unorm_mult(|a, b, out| avx2_half_mulhi_slice(simd, a, b, out));
            check_blend(|a, b, out| avx2_blend_full_slice(simd, a, b, out));
            check_blend(|a, b, out| avx2_blend_half_slice(simd, a, b, out));
            check_blend(|a, b, out| avx2_blend_main_slice(simd, a, b, out));
        }
        if let Some(simd) = level.as_avx512() {
            check_unorm_mult(|a, b, out| avx512_full_shift_add_slice(simd, a, b, out));
            check_unorm_mult(|a, b, out| avx512_full_mulhi_slice(simd, a, b, out));
            check_unorm_mult(|a, b, out| avx512_half_shift_add_slice(simd, a, b, out));
            check_unorm_mult(|a, b, out| avx512_half_mulhi_slice(simd, a, b, out));
            check_blend(|a, b, out| avx512_blend_full_slice(simd, a, b, out));
            check_blend(|a, b, out| avx512_blend_half_slice(simd, a, b, out));
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_kernels_are_exact() {
        use super::neon::*;
        if let Some(simd) = fearless_simd::Level::new().as_neon() {
            check_unorm_mult(|a, b, out| neon_shift_add_slice(simd, a, b, out));
            check_unorm_mult(|a, b, out| neon_mulhi_slice(simd, a, b, out));
            check_unorm_mult(|a, b, out| neon_unorm_mult_main_slice(simd, a, b, out));
            check_blend(|a, b, out| neon_blend_main_slice(simd, a, b, out));
        }
    }
}
