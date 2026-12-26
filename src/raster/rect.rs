use constify::constify;
use egui::{Vec2, vec2};
use fearless_simd::Simd;

use crate::{
    BufferMutRef, as_usize,
    color::{
        egui_blend_u8_simd, egui_blend_u8_slice_one_src_simd, egui_blend_u8_slice_simd,
        egui_blend_u8_slice_tinted_simd, unorm_mult4x4_simd,
    },
    egui_texture::EguiTexture,
    math::i64vec2::I64Vec2,
    render::DrawInfo,
};

#[constify]
pub fn draw_rect(
    simd: impl Simd,
    buffer: &mut BufferMutRef,
    texture: &EguiTexture,
    draw: &DrawInfo,
    #[constify] vert_col_vary: bool,
    #[constify] vert_uvs_vary: bool,
    #[constify] alpha_blend: bool,
) {
    simd.vectorize(|| {
        draw_rect_impl::<vert_col_vary, vert_uvs_vary, alpha_blend>(simd, buffer, texture, draw)
    })
}

#[inline]
#[allow(non_upper_case_globals)]
fn draw_rect_impl<const vert_col_vary: bool, const vert_uvs_vary: bool, const alpha_blend: bool>(
    simd: impl Simd,
    buffer: &mut BufferMutRef,
    texture: &EguiTexture,
    draw: &DrawInfo,
) {
    let const_tri_color_u8x4 = draw.const_tri_color_u8x4;
    let clip_bounds = &draw.clip_bounds;
    let tri_min = draw.tri_min;
    let tri_max = draw.tri_max;
    // The pixel centers in [min, max), the corners snapped to subpixels: as the triangles sample them
    const SUBPIX_BITS: u32 = 8;
    const SUBPIX: i64 = 1 << SUBPIX_BITS;
    let first_center = |v: Vec2| {
        (I64Vec2::from_vec2(v * SUBPIX as f32) - SUBPIX / 2 + (SUBPIX - 1)) >> SUBPIX_BITS
    };
    let min = first_center(tri_min).max(clip_bounds[0]);
    let max = first_center(tri_max).min(clip_bounds[1]);
    let (min_x, min_y, max_x, max_y) = (min.x, min.y, max.x, max.y);

    let sizex = max_x - min_x;
    let sizey = max_y - min_y;

    if sizex <= 0 || sizey <= 0 {
        return;
    }

    let min_x = min_x as u32;
    let min_y = min_y as u32;
    let max_x = max_x as u32;
    let max_y = max_y as u32;

    if !vert_uvs_vary && !vert_col_vary {
        for y in min_y..max_y {
            if alpha_blend {
                egui_blend_u8_slice_one_src_simd(
                    simd,
                    const_tri_color_u8x4,
                    buffer.get_mut_span(min_x, max_x, y),
                );
            } else {
                buffer
                    .get_mut_span(min_x, max_x, y)
                    .fill(const_tri_color_u8x4);
            }
        }
    } else {
        // TODO could another level of constify make this cleaner (const use_nearest_sampling?)
        let min_uv = vec2(
            draw.uv[0].x.min(draw.uv[1].x).min(draw.uv[2].x),
            draw.uv[0].y.min(draw.uv[1].y).min(draw.uv[2].y),
        );
        let max_uv = vec2(
            draw.uv[0].x.max(draw.uv[1].x).max(draw.uv[2].x),
            draw.uv[0].y.max(draw.uv[1].y).max(draw.uv[2].y),
        );

        let uv_step = (max_uv - min_uv) / (tri_max - tri_min);
        // At the center of a pixel: not stepped from the first one, the rounding errors would move the edges of the
        // texels with the clip rect
        let uv_at =
            |x: u32, y: u32| min_uv + uv_step * (vec2(x as f32 + 0.5, y as f32 + 0.5) - tri_min);

        let ts_min = uv_at(min_x, min_y) * texture.fsize;
        let ts_max = max_uv * texture.fsize;

        let use_nearest_sampling = {
            let ss_step = uv_step * texture.fsize;
            let dist_from_px_center = (ts_min - ts_min.floor() - vec2(0.5, 0.5)).abs();
            // Over the whole rect: a small error per pixel adds up to a shift of the last ones
            let steps_off_from_1px = (ss_step - Vec2::ONE).abs() * vec2(sizex as f32, sizey as f32);
            let eps = 0.01;
            let steps_are_1px = steps_off_from_1px.x < eps && steps_off_from_1px.y < eps;
            let start_on_texture_px_center =
                dist_from_px_center.x < eps && dist_from_px_center.y < eps;

            steps_are_1px && start_on_texture_px_center
        };

        let no_texture_wrap_or_overflow =
            (ts_max.x as usize) < texture.width && (ts_max.y as usize) < texture.height;

        if use_nearest_sampling && no_texture_wrap_or_overflow {
            // Can just directly blend the texture over the dst buffer, no need to sample with uv
            let min_uv = [ts_min.x as u32, ts_min.y as u32];
            // unorm_mult(t, 255) == t, and images are often drawn with a white tint
            let tint = draw.const_vert_color_u8x4;
            for (y, tex_row) in (min_y..max_y).zip(min_uv[1]..) {
                let tex_row_start = tex_row * texture.width as u32;
                let tex_start = tex_row_start + min_uv[0];
                let tex_end = tex_start + max_x - min_x;

                let dst = &mut buffer.get_mut_span(min_x, max_x, y);
                let src = &texture.data[as_usize(tex_start)..as_usize(tex_end)];

                if tint == [255; 4] {
                    egui_blend_u8_slice_simd(simd, src, dst);
                } else {
                    egui_blend_u8_slice_tinted_simd(simd, src, tint, dst);
                }
            }
        } else {
            // There's overflow or can't use nearest. So we need to do full sample.
            // TODO perf: there could be a situation where we could nearest sample but with wrapping/clipping.
            // We don't have a fast path for that and are falling back to the more general solution below.
            // This would be (use_nearest_sampling && !no_texture_wrap_or_overflow) which at least never occurs in the
            // demo as far as I can tell
            for y in min_y..max_y {
                let buf_y = y * buffer.stride;
                for x in min_x..max_x {
                    let tex_color = texture.sample_bilinear(simd, uv_at(x, y));
                    let pixel = &mut buffer.data[as_usize(x + buf_y)];
                    let src = unorm_mult4x4_simd(simd, draw.const_vert_color_u8x4, tex_color);
                    *pixel = egui_blend_u8_simd(simd, src, *pixel);
                }
            }
        }
    };
}
