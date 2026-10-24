#![allow(unsafe_code)]

use core::{arch::x86_64::*, ptr::read_unaligned};

use crate::{color::SelectedImpl, math::vec4::Vec4};

#[derive(Clone, Copy)]
pub struct Sse41Impl(());

impl Sse41Impl {
    /// `std::arch::is_x86_feature_detected!("sse4.1")` MUST be true
    pub const unsafe fn new() -> Self {
        Self(())
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    fn dispatch_sse41<R>(self, f: impl FnOnce(Self) -> R) -> R {
        f(self)
    }
}

impl SelectedImpl for Sse41Impl {
    #[inline]
    fn dispatch<R>(self, f: impl FnOnce(Self) -> R) -> R {
        unsafe { self.dispatch_sse41(f) }
    }

    #[inline]
    fn egui_blend_u8_slice(self, src: &[[u8; 4]], dst: &mut [[u8; 4]]) {
        unsafe { egui_blend_u8_slice(src, dst) }
    }

    #[inline]
    fn egui_blend_u8_slice_one_src_tinted_fn(
        self,
        src: [u8; 4],
        tint_fn: impl FnMut() -> [u8; 4],
        dst: &mut [[u8; 4]],
    ) {
        unsafe { egui_blend_u8_slice_one_src_tinted_fn(src, tint_fn, dst) }
    }

    #[inline]
    fn egui_blend_u8_slice_tinted(self, src: &[[u8; 4]], tint: [u8; 4], dst: &mut [[u8; 4]]) {
        unsafe { egui_blend_u8_slice_tinted(src, tint, dst) }
    }

    #[inline]
    fn egui_blend_u8_slice_one_src(self, src: [u8; 4], dst: &mut [[u8; 4]]) {
        unsafe { egui_blend_u8_slice_one_src(src, dst) }
    }

    #[inline(always)]
    fn egui_blend_u8(self, src: [u8; 4], dst: [u8; 4]) -> [u8; 4] {
        unsafe { egui_blend_u8(src, dst) }
    }

    #[inline(always)]
    fn unorm_mult4x4(self, a: [u8; 4], b: [u8; 4]) -> [u8; 4] {
        unsafe { unorm_mult4x4(a, b) }
    }

    /// Same result as the generic version for every input: maxps returns 0 for NaN, like `NaN as u8`, and
    /// truncation matches `as` for the clamped values.
    #[inline(always)]
    fn vec4_255_to_u8x4(self, v: &Vec4) -> [u8; 4] {
        // SAFETY: only SSE and SSE2, always enabled on x86_64. Not a #[target_feature] fn because those can't be
        // #[inline(always)], and this is hot.
        unsafe {
            let v = _mm_set_ps(v.w, v.z, v.y, v.x);
            let v = _mm_min_ps(_mm_max_ps(v, _mm_setzero_ps()), _mm_set1_ps(255.0));
            let v = _mm_add_ps(v, _mm_set1_ps(0.5));
            let v = _mm_cvttps_epi32(v);
            let v = _mm_packus_epi16(_mm_packs_epi32(v, v), v);
            _mm_cvtsi128_si32(v).to_le_bytes()
        }
    }
}

/// blend fn is (ONE, ONE_MINUS_SRC_ALPHA)
#[inline]
#[target_feature(enable = "sse4.1")]
fn egui_blend_u8(src: [u8; 4], dst: [u8; 4]) -> [u8; 4] {
    let alpha = src[3];

    let alpha_compl = _mm_set1_epi16(0xFFi16 ^ (alpha as i16));
    let e1 = _mm_set1_epi16(0x0080);
    let mut dst = _mm_cvtsi32_si128(i32::from_le_bytes(dst)); // Load dst into element a
    dst = _mm_cvtepu8_epi16(dst); // [0,0,0,0,0,0,0,rgba] -> [0,0,0,0,r,g,b,a]

    // dst * alpha_compl + 0x0080
    dst = _mm_add_epi16(_mm_mullo_epi16(dst, alpha_compl), e1);

    // ((x >> 8) + x) >> 8
    dst = _mm_add_epi16(dst, _mm_srli_epi16(dst, 8));
    dst = _mm_srli_epi16(dst, 8);

    // Pack to back to u8
    let dst = _mm_packus_epi16(dst, _mm_setzero_si128());

    let src = _mm_cvtsi32_si128(i32::from_le_bytes(src)); // Load src into element a
    let dst = _mm_adds_epu8(dst, src); // dst.saturating_add(src)

    i32::to_le_bytes(_mm_cvtsi128_si32(dst)) // Return first element of dst
}

// https://www.lgfae.com/posts/2025-09-01-AlphaBlendWithSIMD.html
/// blend fn is (ONE, ONE_MINUS_SRC_ALPHA)
#[target_feature(enable = "sse4.1")]
fn egui_blend_u8_slice_one_src(src: [u8; 4], dst: &mut [[u8; 4]]) {
    let n = dst.len();
    if n == 0 {
        return;
    }

    let a = src[3];

    let src32 = u32::from_le_bytes(src);
    let src64 = (src32 as u64) | ((src32 as u64) << 32);
    let src8 = _mm_set1_epi64x(src64 as i64);

    let alpha = src[3] as i32;
    let alpha_compl = 0xFF ^ alpha;

    let e1 = _mm_set1_epi16(0x0080);
    let e2 = _mm_set1_epi16(0x0101);

    // (255 - a) in all u16 lanes
    let simd_alpha_compl = _mm_set1_epi16(alpha_compl as i16);

    let mut i = 0;
    if a == 0 {
        // Only need to saturating_add src to dst. We can do 4 at a time in this case.
        while i + 3 < n {
            let p = unsafe { dst.as_mut_ptr().add(i) } as *mut __m128i;
            let d128 = unsafe { _mm_loadu_si128(p) };
            let out = _mm_adds_epu8(d128, src8);
            unsafe { _mm_storeu_si128(p, out) };
            i += 4;
        }
    } else {
        // Shapes are mostly filled over a uniform background (window fills and their shadows), where the 4 dst
        // pixels are often the same as the previous 4: reuse their result. Blending over zeroed pixels gives src.
        let mut last_dst8 = _mm_setzero_si128();
        let mut last_res8 = src8;
        while i + 3 < n {
            // Load four dst pixels
            let p = unsafe { dst.as_mut_ptr().add(i) }.cast::<__m128i>();
            let dst8 = unsafe { _mm_loadu_si128(p) };

            if _mm_movemask_epi8(_mm_cmpeq_epi8(dst8, last_dst8)) != 0xFFFF {
                let (dst_lo16, dst_hi16) = x8_unpack16(dst8);

                // dst * alpha_compl + 0x0080008000800080, then /255
                let res_lo16 = _mm_mulhi_epu16(
                    _mm_add_epi16(_mm_mullo_epi16(dst_lo16, simd_alpha_compl), e1),
                    e2,
                );
                let res_hi16 = _mm_mulhi_epu16(
                    _mm_add_epi16(_mm_mullo_epi16(dst_hi16, simd_alpha_compl), e1),
                    e2,
                );
                let res8 = _mm_packus_epi16(res_lo16, res_hi16);

                // dst.saturating_add(src)
                last_res8 = _mm_adds_epu8(res8, src8);
                last_dst8 = dst8;
            }

            unsafe { _mm_storeu_si128(p, last_res8) };
            i += 4;
        }
        while i + 1 < n {
            let dst = unsafe { dst.as_mut_ptr().add(i) }.cast::<u64>();
            // Load two dst pixels
            let d8 = _mm_cvtsi64_si128(unsafe { read_unaligned(dst) } as i64);
            // [0,0,0,0,rg,ba,rg,ba] -> [r,g,b,a,r,g,b,a]
            let dst16 = _mm_cvtepu8_epi16(d8);

            // dst * alpha_compl + 0x0080008000800080
            let res16 = _mm_add_epi16(_mm_mullo_epi16(dst16, simd_alpha_compl), e1);

            // This mulhi is equivalent to the ((x >> 8) + x) >> 8 operation. (can you see why?)
            let res16 = _mm_mulhi_epu16(res16, e2);
            let mut dst8 = _mm_packus_epi16(res16, res16); // Pack back to u8

            // dst.saturating_add(src)
            dst8 = _mm_adds_epu8(dst8, src8);

            let lo64 = _mm_cvtsi128_si64(dst8) as u64;
            unsafe { core::ptr::write_unaligned(dst, lo64) };
            i += 2;
        }
    }

    while i < n {
        dst[i] = egui_blend_u8(src, dst[i]);
        i += 1;
    }
}

// https://www.lgfae.com/posts/2025-09-01-AlphaBlendWithSIMD.html
/// dst[i] = blend(src[i], dst[i]) // As unorm
/// blend fn is (ONE, ONE_MINUS_SRC_ALPHA)
#[target_feature(enable = "sse4.1")]
fn egui_blend_u8_slice(src: &[[u8; 4]], dst: &mut [[u8; 4]]) {
    assert_eq!(src.len(), dst.len());

    let n = dst.len();
    if n == 0 {
        return;
    }

    let mut i = 0;
    while i + 3 < n {
        // Load four src and dst pixels
        let src_ptr = unsafe { src.as_ptr().add(i) }.cast::<__m128i>();
        let src8 = unsafe { _mm_loadu_si128(src_ptr) };
        let dst_ptr = unsafe { dst.as_mut_ptr().add(i) }.cast::<__m128i>();
        let dst8 = unsafe { _mm_loadu_si128(dst_ptr) };

        let (src_lo16, src_hi16) = x8_unpack16(src8);
        let dst8 = egui_blend_four_u16x4(src8, src_lo16, src_hi16, dst8);

        unsafe { _mm_storeu_si128(dst_ptr, dst8) };
        i += 4;
    }
    while i + 1 < n {
        // Load two src pixels
        let src = unsafe { src.as_ptr().add(i) }.cast::<u64>();
        let src8 = _mm_cvtsi64_si128(unsafe { read_unaligned(src) } as i64);
        // [0,0,0,0,rg,ba,rg,ba] -> [r,g,b,a,r,g,b,a]
        let src16 = _mm_cvtepu8_epi16(src8);

        // Load two dst pixels
        let dst = unsafe { dst.as_mut_ptr().add(i) }.cast::<u64>();
        let d8 = _mm_cvtsi64_si128(unsafe { read_unaligned(dst) } as i64);
        let dst16 = _mm_cvtepu8_epi16(d8);

        let dst8 = egui_blend_two_u16x4(src8, src16, dst16);

        let lo64 = _mm_cvtsi128_si64(dst8) as u64;
        unsafe { core::ptr::write_unaligned(dst, lo64) };
        i += 2;
    }

    if i < n {
        dst[i] = egui_blend_u8(src[i], dst[i]);
    }
}

// https://www.lgfae.com/posts/2025-09-01-AlphaBlendWithSIMD.html
/// dst[i] = blend(src[i] * vert, dst[i]) // As unorm
/// blend fn is (ONE, ONE_MINUS_SRC_ALPHA)
#[target_feature(enable = "sse4.1")]
fn egui_blend_u8_slice_tinted(src: &[[u8; 4]], tint: [u8; 4], dst: &mut [[u8; 4]]) {
    assert_eq!(src.len(), dst.len());
    let n = dst.len();
    if n == 0 {
        return;
    }

    let e1 = _mm_set1_epi16(0x0080);
    let e2 = _mm_set1_epi16(0x0101);

    let t32 = _mm_set1_epi32(i32::from_le_bytes(tint));
    let tint16 = _mm_cvtepu8_epi16(t32);

    let mut i = 0usize;
    while i + 3 < n {
        // Load four src and dst pixels
        let src_ptr = unsafe { src.as_ptr().add(i) }.cast::<__m128i>();
        let src8 = unsafe { _mm_loadu_si128(src_ptr) };
        let dst_ptr = unsafe { dst.as_mut_ptr().add(i) }.cast::<__m128i>();
        let dst8 = unsafe { _mm_loadu_si128(dst_ptr) };

        // src_tinted = (src16 * vert16 + 128) * 257 >> 16  (rounded /255)
        // tint16 holds two pixels, which matches each unpacked half
        let (src_lo16, src_hi16) = x8_unpack16(src8);
        let tinted_lo16 = _mm_mulhi_epu16(_mm_add_epi16(_mm_mullo_epi16(src_lo16, tint16), e1), e2);
        let tinted_hi16 = _mm_mulhi_epu16(_mm_add_epi16(_mm_mullo_epi16(src_hi16, tint16), e1), e2);
        let tinted8 = _mm_packus_epi16(tinted_lo16, tinted_hi16);

        let dst8 = egui_blend_four_u16x4(tinted8, tinted_lo16, tinted_hi16, dst8);

        unsafe { _mm_storeu_si128(dst_ptr, dst8) };
        i += 4;
    }
    while i + 1 < n {
        // Load two src pixels
        let src = unsafe { src.as_ptr().add(i) }.cast::<u64>();
        let src8 = _mm_cvtsi64_si128(unsafe { read_unaligned(src) } as i64);
        // [0,0,0,0,rg,ba,rg,ba] -> [r,g,b,a,r,g,b,a]
        let src16 = _mm_cvtepu8_epi16(src8);

        // Load two dst pixels
        let dst = unsafe { dst.as_mut_ptr().add(i) }.cast::<u64>();
        let dst8 = _mm_cvtsi64_si128(unsafe { read_unaligned(dst) } as i64);
        let dst16 = _mm_cvtepu8_epi16(dst8);

        // src_tinted = (src16 * vert16 + 128) * 257 >> 16  (rounded /255)
        let tint_mul = _mm_mullo_epi16(src16, tint16);
        let tint_rounded = _mm_add_epi16(tint_mul, e1);
        let src_tinted16 = _mm_mulhi_epu16(tint_rounded, e2);
        let src_tinted8 = _mm_packus_epi16(src_tinted16, src_tinted16);

        let dst8 = egui_blend_two_u16x4(src_tinted8, src_tinted16, dst16);

        let lo64 = _mm_cvtsi128_si64(dst8) as u64;
        unsafe { core::ptr::write_unaligned(dst, lo64) };
        i += 2;
    }

    // Tail: handle the last pixel (if any) in scalar
    if i < n {
        dst[i] = egui_blend_u8(unorm_mult4x4(src[i], tint), dst[i]);
    }
}

// https://www.lgfae.com/posts/2025-09-01-AlphaBlendWithSIMD.html
/// dst[i] = blend(src * tint_fn(), dst[i]) // As unorm
/// blend fn is (ONE, ONE_MINUS_SRC_ALPHA)
#[target_feature(enable = "sse4.1")]
fn egui_blend_u8_slice_one_src_tinted_fn(
    src: [u8; 4],
    mut tint_fn: impl FnMut() -> [u8; 4],
    dst: &mut [[u8; 4]],
) {
    let n = dst.len();
    if n == 0 {
        return;
    }

    let src32 = u32::from_le_bytes(src);
    let src64 = (src32 as u64) | ((src32 as u64) << 32);

    let e1 = _mm_set1_epi16(0x0080);
    let e2 = _mm_set1_epi16(0x0101);

    let mut i = 0usize;
    if n >= 4 {
        let src8x4 = _mm_set1_epi32(src32 as i32);
        let (src_lo16, src_hi16) = x8_unpack16(src8x4);
        while i + 3 < n {
            // Load four tint values
            let tint_a = i32::from_le_bytes(tint_fn());
            let tint_b = i32::from_le_bytes(tint_fn());
            let tint_c = i32::from_le_bytes(tint_fn());
            let tint_d = i32::from_le_bytes(tint_fn());
            let tint8 = _mm_set_epi32(tint_d, tint_c, tint_b, tint_a);
            let (tint_lo16, tint_hi16) = x8_unpack16(tint8);

            // Load four dst pixels
            let dst_ptr = unsafe { dst.as_mut_ptr().add(i) }.cast::<__m128i>();
            let dst8 = unsafe { _mm_loadu_si128(dst_ptr) };

            // src_tinted = (src16 * vert16 + 128) * 257 >> 16  (rounded /255)
            let tinted_lo16 =
                _mm_mulhi_epu16(_mm_add_epi16(_mm_mullo_epi16(src_lo16, tint_lo16), e1), e2);
            let tinted_hi16 =
                _mm_mulhi_epu16(_mm_add_epi16(_mm_mullo_epi16(src_hi16, tint_hi16), e1), e2);
            let tinted8 = _mm_packus_epi16(tinted_lo16, tinted_hi16);

            let dst8 = egui_blend_four_u16x4(tinted8, tinted_lo16, tinted_hi16, dst8);

            unsafe { _mm_storeu_si128(dst_ptr, dst8) };
            i += 4;
        }
    }
    while i + 1 < n {
        // Load two tint values
        let tint_a = u32::from_le_bytes(tint_fn()) as i64;
        let tint_b = u32::from_le_bytes(tint_fn()) as i64;
        let tint_simd = _mm_cvtsi64_si128((tint_b << 32) | tint_a);
        let tint16 = _mm_cvtepu8_epi16(tint_simd);

        let src8 = _mm_cvtsi64_si128(src64 as i64);
        // [0,0,0,0,rg,ba,rg,ba] -> [r,g,b,a,r,g,b,a]
        let src16 = _mm_cvtepu8_epi16(src8);

        // Load two dst pixels
        let dst = unsafe { dst.as_mut_ptr().add(i) }.cast::<u64>();
        let dst8 = _mm_cvtsi64_si128(unsafe { read_unaligned(dst) } as i64);
        let dst16 = _mm_cvtepu8_epi16(dst8);

        // src_tinted = (src16 * vert16 + 128) * 257 >> 16  (rounded /255)
        let tint_mul = _mm_mullo_epi16(src16, tint16);
        let tint_rounded = _mm_add_epi16(tint_mul, e1);
        let src_tinted16 = _mm_mulhi_epu16(tint_rounded, e2);
        let src_tinted8 = _mm_packus_epi16(src_tinted16, src_tinted16);

        let dst8 = egui_blend_two_u16x4(src_tinted8, src_tinted16, dst16);

        let lo64 = _mm_cvtsi128_si64(dst8) as u64;
        unsafe { core::ptr::write_unaligned(dst, lo64) };
        i += 2;
    }

    // Tail: handle the last pixel (if any) in scalar
    if i < n {
        // unorm_mult(255, t) == t, and untextured shapes have a white src
        let tinted = if src == [255; 4] {
            tint_fn()
        } else {
            unorm_mult4x4(src, tint_fn())
        };
        dst[i] = egui_blend_u8(tinted, dst[i]);
    }
}

#[inline]
#[target_feature(enable = "sse4.1")]
fn unorm_mult4x4(a: [u8; 4], b: [u8; 4]) -> [u8; 4] {
    let e1 = _mm_set1_epi16(0x0080);
    let a = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(i32::from_le_bytes(a)));
    let b = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(i32::from_le_bytes(b)));

    // a * b + 0x0080
    let mut dst = _mm_add_epi16(_mm_mullo_epi16(a, b), e1);

    // ((a >> 8) + a) >> 8
    dst = _mm_add_epi16(dst, _mm_srli_epi16(dst, 8));
    dst = _mm_srli_epi16(dst, 8);

    // Pack to back to u8
    let dst = _mm_packus_epi16(dst, _mm_setzero_si128());

    i32::to_le_bytes(_mm_cvtsi128_si32(dst)) // Return first element of dst
}

/// Blends 4 pixels.
/// src8 should have four 8 bit per channel rgba samples
/// src_lo16 / src_hi16 should be src8 unpacked with [`x8_unpack16`]
#[inline]
#[target_feature(enable = "sse4.1")]
fn egui_blend_four_u16x4(
    src8: __m128i,
    src_lo16: __m128i,
    src_hi16: __m128i,
    dst8: __m128i,
) -> __m128i {
    let ones = _mm_set1_epi16(0x00FF);
    let e1 = _mm_set1_epi16(0x0080);
    let e2 = _mm_set1_epi16(0x0101);
    let (dst_lo16, dst_hi16) = x8_unpack16(dst8);

    // simd_alpha_compl = 255 - A for each lane, per pixel
    let alpha_compl = |src16: __m128i| {
        let a_broadcast_lo = _mm_shufflelo_epi16(src16, 0b11111111);
        let a_broadcast = _mm_shufflehi_epi16(a_broadcast_lo, 0b11111111);
        _mm_sub_epi16(ones, a_broadcast)
    };

    // (dst * alpha_compl + 0x0080) / 255
    let res_lo16 = _mm_mulhi_epu16(
        _mm_add_epi16(_mm_mullo_epi16(dst_lo16, alpha_compl(src_lo16)), e1),
        e2,
    );
    let res_hi16 = _mm_mulhi_epu16(
        _mm_add_epi16(_mm_mullo_epi16(dst_hi16, alpha_compl(src_hi16)), e1),
        e2,
    );
    let dst8 = _mm_packus_epi16(res_lo16, res_hi16);

    // dst.saturating_add(src)
    _mm_adds_epu8(dst8, src8)
}

/// Zero extends four 8 bit per channel rgba samples to 16 bit, as (pixels 0,1), (pixels 2,3).
/// `_mm_packus_epi16(lo, hi)` packs them back.
#[inline]
#[target_feature(enable = "sse4.1")]
fn x8_unpack16(x: __m128i) -> (__m128i, __m128i) {
    let zero = _mm_setzero_si128();
    (_mm_unpacklo_epi8(x, zero), _mm_unpackhi_epi8(x, zero))
}

#[inline]
/// src8 should have two 8 bit per channel rgba samples stored in the low bits
/// src16 should have two 16 bit per channel rgba samples
/// dst16 should have two 16 bit per channel rgba samples
#[target_feature(enable = "sse4.1")]
fn egui_blend_two_u16x4(src8: __m128i, src16: __m128i, dst16: __m128i) -> __m128i {
    let ones = _mm_set1_epi16(0x00FF);
    let e1 = _mm_set1_epi16(0x0080);
    let e2 = _mm_set1_epi16(0x0101);

    // Broadcast alpha within each pixel's 4 lanes
    let a_broadcast_lo = _mm_shufflelo_epi16(src16, 0b11111111);
    let a_broadcast = _mm_shufflehi_epi16(a_broadcast_lo, 0b11111111);

    // simd_alpha_compl = 255 - A for each lane, per pixel
    let simd_alpha_compl = _mm_sub_epi16(ones, a_broadcast);

    // dst * alpha_compl + 0x0080008000800080
    let dst_term = _mm_mullo_epi16(dst16, simd_alpha_compl);
    let res16 = _mm_add_epi16(dst_term, e1);

    // This mulhi is equivalent to the ((x >> 8) + x) >> 8 operation. (can you see why?)
    let res16 = _mm_mulhi_epu16(res16, e2);
    let dst8 = _mm_packus_epi16(res16, res16);
    // Pack back to u8

    // dst.saturating_add(src)
    _mm_adds_epu8(dst8, src8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse41_matches_generic() {
        if std::arch::is_x86_feature_detected!("sse4.1") {
            crate::color::assert_matches_generic(unsafe { Sse41Impl::new() });
        }
    }
}
