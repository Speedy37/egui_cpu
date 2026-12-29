use ahash::HashMap;
use egui::{Vec2, vec2};
use fearless_simd::{Level, Simd};

use crate::{
    BufferMutRef,
    color::{egui_blend_u8_simd, egui_blend_u8_slice_tinted_simd, unorm_mult4x4_simd},
    egui_texture::EguiTexture,
    job::TextItem,
};

/// Draws the glyphs of a [`TextItem`]: each one a rect of the font atlas tinted by its color, as egui's tessellation
/// gives them. The glyphs are on whole pixels, with as many pixels as texels: their rows are blended straight from
/// the atlas'. The others are sampled as the triangles would be.
pub fn draw_text(
    level: Level,
    textures: &HashMap<egui::TextureId, EguiTexture>,
    buffer: &mut BufferMutRef,
    clip_rect: &egui::Rect,
    text: &TextItem,
    offset: Vec2,
) {
    let Some(texture) = textures.get(&egui::TextureId::default()) else {
        return;
    };
    fearless_simd::dispatch!(level, simd => draw_text_simd(simd, texture, buffer, clip_rect, text, offset))
}

#[inline(always)]
fn draw_text_simd(
    simd: impl Simd,
    texture: &EguiTexture,
    buffer: &mut BufferMutRef,
    clip_rect: &egui::Rect,
    text: &TextItem,
    offset: Vec2,
) {
    simd.vectorize(
        #[inline(always)]
        || draw_text_impl(simd, texture, buffer, clip_rect, text, offset),
    )
}

/// `x` rounded, if it is within a hundredth of a whole number
#[inline(always)]
fn whole(x: f32) -> Option<i64> {
    let rounded = x.round();
    ((x - rounded).abs() < 0.01).then_some(rounded as i64)
}

#[inline(always)]
fn draw_text_impl(
    simd: impl Simd,
    texture: &EguiTexture,
    buffer: &mut BufferMutRef,
    clip_rect: &egui::Rect,
    text: &TextItem,
    offset: Vec2,
) {
    // Rounded as the mesh rasterizers round the clip rect
    let clip_min_x = ((clip_rect.min.x + 0.5) as i64).clamp(0, buffer.width as i64);
    let clip_min_y = ((clip_rect.min.y + 0.5) as i64).clamp(0, buffer.height as i64);
    let clip_max_x = ((clip_rect.max.x + 0.5) as i64).clamp(0, buffer.width as i64);
    let clip_max_y = ((clip_rect.max.y + 0.5) as i64).clamp(0, buffer.height as i64);
    let ppp = text.pixels_per_point;
    let texels = texture.texels();

    for row in &text.galley.rows {
        let mesh = &row.visuals.mesh;
        if mesh.is_empty() {
            continue;
        }
        let row_pos = text.pos + row.pos.to_vec2();
        let bounds = row.visuals.mesh_bounds.translate(row_pos.to_vec2());
        if bounds.max.y * ppp + offset.y <= clip_min_y as f32
            || bounds.min.y * ppp + offset.y >= clip_max_y as f32
        {
            continue;
        }

        for glyph in &row.glyphs {
            if glyph.uv_rect.is_nothing() {
                continue;
            }
            let first = glyph.first_vertex as usize;
            let (left_top, right_bottom) = (mesh.vertices[first], mesh.vertices[first + 3]);
            let color = text.glyph_color(left_top.color, glyph.is_color).to_array();
            if color == [0; 4] {
                continue;
            }

            // In pixels
            let min = (row_pos + left_top.pos.to_vec2()) * ppp + offset;
            let max = (row_pos + right_bottom.pos.to_vec2()) * ppp + offset;
            let (uv_min, uv_max) = (left_top.uv, right_bottom.uv);

            let whole_pixels = (|| {
                let (x0, y0, x1, y1) = (whole(min.x)?, whole(min.y)?, whole(max.x)?, whole(max.y)?);
                let (u0, v0) = (uv_min.x as i64, uv_min.y as i64);
                (x1 - x0 == uv_max.x as i64 - u0 && y1 - y0 == uv_max.y as i64 - v0)
                    .then_some((x0, y0, x1, y1, u0, v0))
            })();

            if let Some((x0, y0, x1, y1, u0, v0)) = whole_pixels {
                let (cx0, cx1) = (x0.max(clip_min_x), x1.min(clip_max_x));
                let (cy0, cy1) = (y0.max(clip_min_y), y1.min(clip_max_y));
                if cx0 >= cx1 || cy0 >= cy1 {
                    continue;
                }
                let u = (u0 + cx0 - x0) as usize;
                let width = (cx1 - cx0) as usize;
                if u + width > texture.width {
                    continue;
                }
                for y in cy0..cy1 {
                    let v = (v0 + y - y0) as usize;
                    let Some(src) =
                        texels.get(v * texture.width + u..v * texture.width + u + width)
                    else {
                        break;
                    };
                    let dst = buffer.get_mut_span(cx0 as u32, cx1 as u32, y as u32);
                    egui_blend_u8_slice_tinted_simd(simd, src, color, dst);
                }
                continue;
            }

            // Sampled at the pixel centers, as the triangles of the quad do
            let (cx0, cx1) = (
                ((min.x - 0.5).ceil() as i64).max(clip_min_x),
                ((max.x - 0.5).ceil() as i64).min(clip_max_x),
            );
            let (cy0, cy1) = (
                ((min.y - 0.5).ceil() as i64).max(clip_min_y),
                ((max.y - 0.5).ceil() as i64).min(clip_max_y),
            );
            let size = max - min;
            if size.x <= 0.0 || size.y <= 0.0 {
                continue;
            }
            let uv_scale = vec2(
                (uv_max.x - uv_min.x) / size.x / texture.fsize.x,
                (uv_max.y - uv_min.y) / size.y / texture.fsize.y,
            );
            let uv_min = vec2(uv_min.x / texture.fsize.x, uv_min.y / texture.fsize.y);
            for y in cy0..cy1 {
                let fy = y as f32 + 0.5 - min.y;
                for x in cx0..cx1 {
                    let fx = x as f32 + 0.5 - min.x;
                    let uv = uv_min + vec2(fx * uv_scale.x, fy * uv_scale.y);
                    let src = unorm_mult4x4_simd(simd, texture.sample_bilinear(simd, uv), color);
                    let dst = buffer.get_mut(x as u32, y as u32);
                    *dst = egui_blend_u8_simd(simd, src, *dst);
                }
            }
        }
    }
}
