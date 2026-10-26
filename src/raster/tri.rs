use constify::constify;
use fearless_simd::Simd;

use crate::{
    BufferMutRef,
    color::{
        egui_blend_u8_simd, egui_blend_u8_slice_one_src_simd,
        egui_blend_u8_slice_one_src_tinted_fn_simd, unorm_mult4x4_simd, vec4_to_u8x4_simd,
    },
    egui_texture::EguiTexture,
    raster::{bary::SingleStepper, span::SpanStepper},
    render::DrawInfo,
};

#[constify]
pub fn draw_tri<const SUBPIX_BITS: i32>(
    simd: impl Simd,
    buffer: &mut BufferMutRef,
    texture: &EguiTexture,
    draw: &DrawInfo,
    #[constify] vert_col_vary: bool,
    #[constify] vert_uvs_vary: bool,
    #[constify] alpha_blend: bool,
) {
    simd.vectorize(|| {
        draw_tri_impl::<SUBPIX_BITS, vert_col_vary, vert_uvs_vary, alpha_blend>(
            simd, buffer, texture, draw,
        )
    })
}

#[inline]
#[allow(non_upper_case_globals)]
fn draw_tri_impl<
    const SUBPIX_BITS: i32,
    const vert_col_vary: bool,
    const vert_uvs_vary: bool,
    const alpha_blend: bool,
>(
    simd: impl Simd,
    buffer: &mut BufferMutRef,
    texture: &EguiTexture,
    draw: &DrawInfo,
) {
    let Some((ss_min, ss_max, sp_inv_area, stepper)) =
        SingleStepper::from_ss_tri_backface_cull::<SUBPIX_BITS>(draw.clip_bounds, &draw.ss_tri)
    else {
        return;
    };

    let mut span_stepper = SpanStepper::new(&stepper);

    let mut vert_col_stepper = if vert_col_vary {
        stepper.attr(&draw.colors, sp_inv_area)
    } else {
        Default::default()
    };

    let mut vert_uv_stepper = if vert_uvs_vary {
        stepper.attr(&draw.uv, sp_inv_area)
    } else {
        Default::default()
    };

    let max_cols = ss_max.x - ss_min.x;

    for ss_y in ss_min.y..ss_max.y {
        if vert_col_vary {
            vert_col_stepper.row_start();
        }
        if vert_uvs_vary {
            vert_uv_stepper.row_start();
        }

        if let Some((start, end)) = span_stepper.row_span(max_cols) {
            if vert_col_vary {
                vert_col_stepper.attr += vert_col_stepper.step_x * start as f32;
            }
            if vert_uvs_vary {
                vert_uv_stepper.attr += vert_uv_stepper.step_x * start as f32;
            }
            let ss_start = (ss_min.x + start) as u32;
            let ss_end = (ss_min.x + end) as u32;

            if alpha_blend && !vert_uvs_vary {
                let dst = buffer.get_mut_span(ss_start, ss_end, ss_y as u32);
                if vert_col_vary {
                    if draw.const_tex_color_u8x4 == [255; 4] {
                        egui_blend_u8_slice_one_src_tinted_fn_simd(
                            simd,
                            None,
                            &mut vert_col_stepper,
                            dst,
                        )
                    } else {
                        egui_blend_u8_slice_one_src_tinted_fn_simd(
                            simd,
                            Some(draw.const_tex_color_u8x4),
                            &mut vert_col_stepper,
                            dst,
                        )
                    }
                } else {
                    egui_blend_u8_slice_one_src_simd(simd, draw.const_tri_color_u8x4, dst)
                }
            } else {
                for ss_x in ss_start..ss_end {
                    let src = if vert_uvs_vary || vert_col_vary {
                        let tex_color = if vert_uvs_vary {
                            texture.sample_bilinear(simd, vert_uv_stepper.attr)
                        } else {
                            draw.const_tex_color_u8x4
                        };
                        let vert_color = if vert_col_vary {
                            vec4_to_u8x4_simd(simd, &vert_col_stepper.attr)
                        } else {
                            draw.const_vert_color_u8x4
                        };
                        unorm_mult4x4_simd(simd, vert_color, tex_color)
                    } else {
                        draw.const_tri_color_u8x4
                    };
                    let pixel = buffer.get_mut(ss_x, ss_y as u32);
                    *pixel = if alpha_blend {
                        egui_blend_u8_simd(simd, src, *pixel)
                    } else {
                        src
                    };
                    if vert_col_vary {
                        vert_col_stepper.col_step();
                    }
                    if vert_uvs_vary {
                        vert_uv_stepper.col_step();
                    }
                }
            }
        };

        span_stepper.row_step();
        if vert_col_vary {
            vert_col_stepper.row_step();
        }
        if vert_uvs_vary {
            vert_uv_stepper.row_step();
        }
    }
}
