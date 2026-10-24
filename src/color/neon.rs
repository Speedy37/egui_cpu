#![allow(unsafe_code)]

use core::arch::aarch64::*;

use crate::{color::SelectedImpl, math::vec4::Vec4};

#[derive(Clone, Copy)]
pub(crate) struct NeonImpl(());

impl NeonImpl {
    /// `std::arch::is_aarch64_feature_detected!("neon")` MUST be true
    pub(crate) const unsafe fn new() -> Self {
        Self(())
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn dispatch_neon<R>(self, f: impl FnOnce(Self) -> R) -> R {
        f(self)
    }
}

impl SelectedImpl for NeonImpl {
    #[inline]
    fn dispatch<R>(self, f: impl FnOnce(Self) -> R) -> R {
        unsafe { self.dispatch_neon(f) }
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

    #[inline]
    fn egui_blend_u8(self, src: [u8; 4], dst: [u8; 4]) -> [u8; 4] {
        unsafe { egui_blend_u8(src, dst) }
    }

    #[inline]
    fn unorm_mult4x4(self, a: [u8; 4], b: [u8; 4]) -> [u8; 4] {
        unsafe { unorm_mult4x4(a, b) }
    }

    /// Same result as the generic version for every input: maxnm returns 0 for NaN, like `NaN as u8`, and
    /// truncation matches `as` for the clamped values.
    #[inline(always)]
    fn vec4_255_to_u8x4(self, v: &Vec4) -> [u8; 4] {
        // SAFETY: only NEON, always enabled on aarch64. Not a #[target_feature] fn because those can't be
        // #[inline(always)], and this is hot.
        unsafe {
            let v = vsetq_lane_f32::<3>(
                v.w,
                vsetq_lane_f32::<2>(v.z, vsetq_lane_f32::<1>(v.y, vdupq_n_f32(v.x))),
            );
            let v = vminnmq_f32(vmaxnmq_f32(v, vdupq_n_f32(0.0)), vdupq_n_f32(255.0));
            let v = vaddq_f32(v, vdupq_n_f32(0.5));
            let v = vmovn_u16(vcombine_u16(vmovn_u32(vcvtq_u32_f32(v)), vdup_n_u16(0)));
            vget_lane_u32::<0>(vreinterpret_u32_u8(v)).to_le_bytes()
        }
    }
}

/// blend fn is (ONE, ONE_MINUS_SRC_ALPHA)
#[inline]
#[target_feature(enable = "neon")]
fn egui_blend_u8(src: [u8; 4], dst: [u8; 4]) -> [u8; 4] {
    let a = src[3];

    let alpha_compl = vdupq_n_u16((0xFFu16) ^ (a as u16));
    let e1 = vdupq_n_u16(0x0080);

    let dst8 = vreinterpret_u8_u32(vdup_n_u32(u32::from_le_bytes(dst)));
    let mut dst = vmovl_u8(dst8);

    // dst * alpha_compl + 0x0080
    dst = vaddq_u16(vmulq_u16(dst, alpha_compl), e1);

    // ((x >> 8) + x) >> 8
    dst = vaddq_u16(dst, vshrq_n_u16(dst, 8));
    dst = vshrq_n_u16(dst, 8);

    // Pack to back to u8
    let dst = vqmovn_u16(dst);

    let src32x2 = vdup_n_u32(u32::from_le_bytes(src));
    let src8 = vreinterpret_u8_u32(src32x2);

    // saturating add
    let out8 = vqadd_u8(dst, src8);

    let out32 = vget_lane_u32(vreinterpret_u32_u8(out8), 0);
    out32.to_le_bytes()
}

// https://www.lgfae.com/posts/2025-09-01-AlphaBlendWithSIMD.html
/// blend fn is (ONE, ONE_MINUS_SRC_ALPHA)
#[target_feature(enable = "neon")]
pub fn egui_blend_u8_slice_one_src(src: [u8; 4], dst: &mut [[u8; 4]]) {
    let n = dst.len();
    if n == 0 {
        return;
    }

    let a = src[3];

    let src32 = u32::from_le_bytes(src);

    let alpha = src[3] as i32;
    let alpha_compl = 0xFF ^ alpha;

    let e1 = vdupq_n_u16(0x0080);

    // (255 - a) in all u16 lanes
    let simd_alpha_compl = vdupq_n_u16(alpha_compl as u16);

    let mut i = 0;
    if a == 0 {
        let src8_q = vreinterpretq_u8_u32(vdupq_n_u32(src32));
        // Only need to saturating_add src to dst. We can do 4 at a time in this case.
        while i + 3 < n {
            let p = unsafe { dst.as_mut_ptr().add(i) } as *mut u8;
            let d128 = unsafe { vld1q_u8(p) };
            let out = vqaddq_u8(d128, src8_q);
            unsafe { vst1q_u8(p, out) };
            i += 4;
        }
    } else {
        let src8_q = vreinterpretq_u8_u32(vdupq_n_u32(src32));
        let alpha_compl8_q = vdupq_n_u8(alpha_compl as u8);
        // Shapes are mostly filled over a uniform background (window fills and their shadows), where the 4 dst
        // pixels are often the same as the previous 4: reuse their result. Blending over zeroed pixels gives src.
        let mut last_dst8 = vdupq_n_u8(0);
        let mut last_res8 = src8_q;
        while i + 3 < n {
            // Load four dst pixels
            let p = unsafe { dst.as_mut_ptr().add(i) } as *mut u8;
            let dst8 = unsafe { vld1q_u8(p) };

            if vminvq_u8(vceqq_u8(dst8, last_dst8)) != 0xFF {
                // dst * alpha_compl / 255, then dst.saturating_add(src)
                last_res8 = vqaddq_u8(unorm_mult_u8x16(dst8, alpha_compl8_q), src8_q);
                last_dst8 = dst8;
            }

            unsafe { vst1q_u8(p, last_res8) };
            i += 4;
        }

        let src8 = vreinterpret_u8_u32(vdup_n_u32(src32));
        while i + 1 < n {
            let dst_p = unsafe { dst.as_mut_ptr().add(i) } as *mut u8;
            // Load two dst pixels
            let d8 = unsafe { vld1_u8(dst_p) };
            // [0,0,0,0,rg,ba,rg,ba] -> [r,g,b,a,r,g,b,a]
            let dst16 = vmovl_u8(d8);

            // dst * alpha_compl + 0x0080008000800080
            let res16 = vaddq_u16(vmulq_u16(dst16, simd_alpha_compl), e1);

            // ((x >> 8) + x) >> 8
            let res16 = vshrq_n_u16(vaddq_u16(res16, vshrq_n_u16(res16, 8)), 8);
            let mut dst8 = vqmovn_u16(res16);

            // dst.saturating_add(src)
            dst8 = vqadd_u8(dst8, src8);

            unsafe { vst1_u8(dst_p, dst8) };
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
#[target_feature(enable = "neon")]
fn egui_blend_u8_slice(src: &[[u8; 4]], dst: &mut [[u8; 4]]) {
    assert_eq!(src.len(), dst.len());

    let n = dst.len();
    if n == 0 {
        return;
    }

    let mut i = 0;
    while i + 3 < n {
        // Load four src and dst pixels
        let src8 = unsafe { vld1q_u8(src.as_ptr().add(i) as *const u8) };
        let dst_p = unsafe { dst.as_mut_ptr().add(i) } as *mut u8;
        let dst8 = unsafe { vld1q_u8(dst_p) };

        unsafe { vst1q_u8(dst_p, egui_blend_four(src8, dst8)) };
        i += 4;
    }
    while i + 1 < n {
        let src_p = unsafe { src.as_ptr().add(i) } as *mut u8;
        // Load two src pixels
        let src8 = unsafe { vld1_u8(src_p) };
        // [0,0,0,0,rg,ba,rg,ba] -> [r,g,b,a,r,g,b,a]
        let src16 = vmovl_u8(src8);

        // Load two dst pixels
        let dst_p = unsafe { dst.as_mut_ptr().add(i) } as *mut u8;
        // Load two dst pixels
        let d8 = unsafe { vld1_u8(dst_p) };
        // [0,0,0,0,rg,ba,rg,ba] -> [r,g,b,a,r,g,b,a]
        let dst16 = vmovl_u8(d8);

        let dst8 = egui_blend_two_u16x4(src8, src16, dst16);

        unsafe { vst1_u8(dst_p, dst8) };
        i += 2;
    }

    if i < n {
        dst[i] = egui_blend_u8(src[i], dst[i]);
    }
}

// https://www.lgfae.com/posts/2025-09-01-AlphaBlendWithSIMD.html
/// dst[i] = blend(src[i] * vert, dst[i]) // As unorm
/// blend fn is (ONE, ONE_MINUS_SRC_ALPHA)
#[target_feature(enable = "neon")]
fn egui_blend_u8_slice_tinted(src: &[[u8; 4]], tint: [u8; 4], dst: &mut [[u8; 4]]) {
    assert_eq!(src.len(), dst.len());
    let n = dst.len();
    if n == 0 {
        return;
    }

    let e1 = vdupq_n_u16(0x0080);

    let tint32 = u32::from_le_bytes(tint);
    let tint8 = vreinterpret_u8_u32(vdup_n_u32(tint32));
    let tint16 = vmovl_u8(tint8);
    let tint8_q = vreinterpretq_u8_u32(vdupq_n_u32(tint32));

    let mut i = 0usize;
    while i + 3 < n {
        // Load four src and dst pixels
        let src8 = unsafe { vld1q_u8(src.as_ptr().add(i) as *const u8) };
        let dst_p = unsafe { dst.as_mut_ptr().add(i) } as *mut u8;
        let dst8 = unsafe { vld1q_u8(dst_p) };

        let src_tinted8 = unorm_mult_u8x16(src8, tint8_q);

        unsafe { vst1q_u8(dst_p, egui_blend_four(src_tinted8, dst8)) };
        i += 4;
    }
    while i + 1 < n {
        let src_p = unsafe { src.as_ptr().add(i) } as *mut u8;
        // Load two src pixels
        let src8 = unsafe { vld1_u8(src_p) };
        // [0,0,0,0,rg,ba,rg,ba] -> [r,g,b,a,r,g,b,a]
        let src16 = vmovl_u8(src8);

        // Load two dst pixels
        let dst_p = unsafe { dst.as_mut_ptr().add(i) } as *mut u8;
        let d8 = unsafe { vld1_u8(dst_p) };
        // [0,0,0,0,rg,ba,rg,ba] -> [r,g,b,a,r,g,b,a]
        let dst16 = vmovl_u8(d8);

        // src_tinted = (src16 * vert16 + 128) * 257 >> 16  (rounded /255)
        let mut t = vaddq_u16(vmulq_u16(src16, tint16), e1);
        t = vaddq_u16(t, vshrq_n_u16(t, 8));
        let src_tinted16 = vshrq_n_u16(t, 8);
        let src_tinted8 = vqmovn_u16(src_tinted16);

        let dst8 = egui_blend_two_u16x4(src_tinted8, src_tinted16, dst16);

        unsafe { vst1_u8(dst_p, dst8) };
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
#[target_feature(enable = "neon")]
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
    let src8 = vreinterpret_u8_u32(vdup_n_u32(src32));
    let src16 = vmovl_u8(src8);

    let e1 = vdupq_n_u16(0x0080);

    let src8_q = vreinterpretq_u8_u32(vdupq_n_u32(src32));

    let mut i = 0usize;
    while i + 3 < n {
        // Load four tint values
        let tints = [
            u32::from_le_bytes(tint_fn()),
            u32::from_le_bytes(tint_fn()),
            u32::from_le_bytes(tint_fn()),
            u32::from_le_bytes(tint_fn()),
        ];
        let tint8 = vreinterpretq_u8_u32(unsafe { vld1q_u32(tints.as_ptr()) });

        // Load four dst pixels
        let dst_p = unsafe { dst.as_mut_ptr().add(i) } as *mut u8;
        let dst8 = unsafe { vld1q_u8(dst_p) };

        let src_tinted8 = unorm_mult_u8x16(src8_q, tint8);

        unsafe { vst1q_u8(dst_p, egui_blend_four(src_tinted8, dst8)) };
        i += 4;
    }
    while i + 1 < n {
        // Load two tint values

        let mut t32x2 = vdup_n_u32(0);
        t32x2 = vset_lane_u32(u32::from_le_bytes(tint_fn()), t32x2, 0);
        t32x2 = vset_lane_u32(u32::from_le_bytes(tint_fn()), t32x2, 1);
        let tint8 = vreinterpret_u8_u32(t32x2);
        let tint16 = vmovl_u8(tint8);

        // Load two dst pixels
        let dst_p = unsafe { dst.as_mut_ptr().add(i) } as *mut u8;
        let d8 = unsafe { vld1_u8(dst_p) };
        // [0,0,0,0,rg,ba,rg,ba] -> [r,g,b,a,r,g,b,a]
        let dst16 = vmovl_u8(d8);

        // src_tinted = (src16 * vert16 + 128) * 257 >> 16  (rounded /255)
        let mut t = vaddq_u16(vmulq_u16(src16, tint16), e1);
        t = vaddq_u16(t, vshrq_n_u16(t, 8));
        let src_tinted16 = vshrq_n_u16(t, 8);
        let src_tinted8 = vqmovn_u16(src_tinted16);

        let dst8 = egui_blend_two_u16x4(src_tinted8, src_tinted16, dst16);

        unsafe { vst1_u8(dst_p, dst8) };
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
#[target_feature(enable = "neon")]
fn unorm_mult4x4(a: [u8; 4], b: [u8; 4]) -> [u8; 4] {
    let e1 = vdupq_n_u16(0x0080);
    let a = vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(u32::from_le_bytes(a))));
    let b = vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(u32::from_le_bytes(b))));

    // a * b + 0x0080
    let mut dst = vaddq_u16(vmulq_u16(a, b), e1);

    // ((a >> 8) + a) >> 8
    dst = vaddq_u16(dst, vshrq_n_u16(dst, 8));
    dst = vshrq_n_u16(dst, 8);

    // Pack to back to u8
    let dst = vqmovn_u16(dst);

    vget_lane_u32(vreinterpret_u32_u8(dst), 0).to_le_bytes() // Return first element of dst
}

/// Blends 4 pixels: src + dst * (255 - src.a) / 255
#[inline]
#[target_feature(enable = "neon")]
fn egui_blend_four(src8: uint8x16_t, dst8: uint8x16_t) -> uint8x16_t {
    // Broadcast alpha within each pixel's 4 lanes
    const ALPHA_IDX: [u8; 16] = [3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15];
    let alpha8 = vqtbl1q_u8(src8, unsafe { vld1q_u8(ALPHA_IDX.as_ptr()) });

    // 255 - A == !A
    let alpha_compl8 = vmvnq_u8(alpha8);

    // dst.saturating_add(src)
    vqaddq_u8(unorm_mult_u8x16(dst8, alpha_compl8), src8)
}

/// a * b / 255 for 16 lanes (rounded)
#[inline]
#[target_feature(enable = "neon")]
fn unorm_mult_u8x16(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
    let e1 = vdupq_n_u16(0x0080);

    // a * b + 0x0080, widening to u16
    let lo = vaddq_u16(vmull_u8(vget_low_u8(a), vget_low_u8(b)), e1);
    let hi = vaddq_u16(vmull_high_u8(a, b), e1);

    // ((x >> 8) + x) >> 8
    let lo = vshrq_n_u16(vaddq_u16(lo, vshrq_n_u16(lo, 8)), 8);
    let hi = vshrq_n_u16(vaddq_u16(hi, vshrq_n_u16(hi, 8)), 8);

    // Pack to back to u8
    vcombine_u8(vqmovn_u16(lo), vqmovn_u16(hi))
}

#[inline]
/// src8 should have two 8 bit per channel rgba samples stored in the low bits
/// src16 should have two 16 bit per channel rgba samples
/// dst16 should have two 16 bit per channel rgba samples
#[target_feature(enable = "neon")]
fn egui_blend_two_u16x4(src8: uint8x8_t, src16: uint16x8_t, dst16: uint16x8_t) -> uint8x8_t {
    let ones = vdupq_n_u16(0x00FF);
    let e1 = vdupq_n_u16(0x0080);

    // Broadcast alpha within each pixel's 4 lanes
    let a_lo4 = vdup_n_u16(vgetq_lane_u16(src16, 3));
    let a_hi4 = vdup_n_u16(vgetq_lane_u16(src16, 7));
    let a_broadcast = vcombine_u16(a_lo4, a_hi4);

    // simd_alpha_compl = 255 - A for each lane, per pixel
    let simd_alpha_compl = vsubq_u16(ones, a_broadcast);

    // dst * alpha_compl + 0x0080008000800080
    let dst_term = vmulq_u16(dst16, simd_alpha_compl);
    let res16 = vaddq_u16(dst_term, e1);

    // ((x >> 8) + x) >> 8
    let res16 = vaddq_u16(res16, vshrq_n_u16(res16, 8));
    let res16 = vshrq_n_u16(res16, 8);
    let dst8 = vqmovn_u16(res16);
    // Pack back to u8

    // dst.saturating_add(src)
    vqadd_u8(dst8, src8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neon_matches_generic() {
        if std::arch::is_aarch64_feature_detected!("neon") {
            crate::color::assert_matches_generic(unsafe { NeonImpl::new() });
        }
    }
}
