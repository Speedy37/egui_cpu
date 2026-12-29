use crate::{
    BufferMutRef, EguiTexture,
    color::{u8x4_to_vec4, unorm_mult4x4_simd},
    job::{JobItem, PaintJob},
    math::{
        i64vec2::{I64Vec2, i64vec2},
        vec4::Vec4,
    },
    raster::{
        fan::{ConvexFan, draw_convex_fan},
        rect::draw_rect,
        rounded_box::draw_rounded_box,
        text::draw_text,
        tri::draw_tri,
    },
};
use ahash::HashMap;
use egui::{Pos2, Vec2, epaint::Vertex, vec2};
use fearless_simd::{Level, Simd};

/// Draws the items of a paint job in order.
#[allow(clippy::too_many_arguments)]
pub fn draw_paint_job(
    level: Level,
    textures: &HashMap<egui::TextureId, EguiTexture>,
    buffer: &mut BufferMutRef,
    clip_rect: &egui::Rect,
    job: &PaintJob,
    vert_offset: Vec2,
    allow_raster_opt: bool,
    convert_tris_to_rects: bool,
    #[cfg(all(feature = "raster_stats", not(feature = "rayon")))] stats: &crate::stats::RenderStats,
) {
    for item in &job.items {
        draw_item(
            level,
            textures,
            buffer,
            clip_rect,
            item,
            vert_offset,
            allow_raster_opt,
            convert_tris_to_rects,
            #[cfg(all(feature = "raster_stats", not(feature = "rayon")))]
            stats,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn draw_item(
    level: Level,
    textures: &HashMap<egui::TextureId, EguiTexture>,
    buffer: &mut BufferMutRef,
    clip_rect: &egui::Rect,
    item: &JobItem,
    vert_offset: Vec2,
    allow_raster_opt: bool,
    convert_tris_to_rects: bool,
    #[cfg(all(feature = "raster_stats", not(feature = "rayon")))] stats: &crate::stats::RenderStats,
) {
    match item {
        JobItem::Mesh(mesh) => draw_egui_mesh(
            level,
            textures,
            buffer,
            clip_rect,
            mesh,
            vert_offset,
            allow_raster_opt,
            convert_tris_to_rects,
            #[cfg(all(feature = "raster_stats", not(feature = "rayon")))]
            stats,
        ),
        JobItem::Box(shape) => draw_rounded_box(level, buffer, clip_rect, shape, vert_offset),
        JobItem::Text(text) => draw_text(level, textures, buffer, clip_rect, text, vert_offset),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn draw_egui_mesh(
    level: Level,
    textures: &HashMap<egui::TextureId, EguiTexture>,
    buffer: &mut BufferMutRef,
    clip_rect: &egui::Rect,
    mesh: &egui::Mesh,
    vert_offset: Vec2,
    allow_raster_opt: bool,
    convert_tris_to_rects: bool,
    #[cfg(all(feature = "raster_stats", not(feature = "rayon")))] stats: &crate::stats::RenderStats,
) {
    fearless_simd::dispatch!(level, simd => draw_egui_mesh_impl(
        simd,
        textures,
        buffer,
        clip_rect,
        mesh,
        vert_offset,
        allow_raster_opt,
        convert_tris_to_rects,
        #[cfg(all(feature = "raster_stats", not(feature = "rayon")))]
        stats,
    ))
}

#[allow(clippy::too_many_arguments)]
fn draw_egui_mesh_impl(
    simd: impl Simd,
    textures: &HashMap<egui::TextureId, EguiTexture>,
    buffer: &mut BufferMutRef,
    clip_rect: &egui::Rect,
    mesh: &egui::Mesh,
    vert_offset: Vec2,
    allow_raster_opt: bool,
    convert_tris_to_rects: bool,
    #[cfg(all(feature = "raster_stats", not(feature = "rayon")))] stats: &crate::stats::RenderStats,
) {
    if mesh.vertices.is_empty() || mesh.indices.is_empty() {
        return;
    }

    let Some(texture) = textures.get(&mesh.texture_id) else {
        return;
    };

    let indices = &mesh.indices;
    let vertices = &mesh.vertices;

    let clip_bounds = [
        i64vec2(
            ((clip_rect.min.x + 0.5) as i64).clamp(0, buffer.width as i64),
            ((clip_rect.min.y + 0.5) as i64).clamp(0, buffer.height as i64),
        ),
        i64vec2(
            ((clip_rect.max.x + 0.5) as i64).clamp(0, buffer.width as i64),
            ((clip_rect.max.y + 0.5) as i64).clamp(0, buffer.height as i64),
        ),
    ];

    if clip_bounds[1].x - clip_bounds[0].x <= 0 || clip_bounds[1].y - clip_bounds[0].y <= 0 {
        return;
    }

    let mut i = 0;
    // Get texture
    while i < indices.len() {
        if allow_raster_opt && let Some(fan) = ConvexFan::find(vertices, indices, i, vert_offset) {
            // Same color as the triangle path computes for a constant color and uv
            let v = vertices[indices[i] as usize];
            let tex_color = texture.sample_bilinear(simd, vec2(v.uv.x, v.uv.y));
            let color = unorm_mult4x4_simd(simd, v.color.to_array(), tex_color);
            let alpha_blend = color[3] != 255;
            draw_convex_fan(simd, buffer, clip_bounds, &fan, color, alpha_blend);
            i += 3 * fan.tri_count;
            continue;
        }

        let mut tri = [
            vertices[indices[i] as usize],
            vertices[indices[i + 1] as usize],
            vertices[indices[i + 2] as usize],
        ];
        tri[0].pos += vert_offset;
        tri[1].pos += vert_offset;
        tri[2].pos += vert_offset;

        let tri_min = vec2(
            tri[0].pos.x.min(tri[1].pos.x).min(tri[2].pos.x),
            tri[0].pos.y.min(tri[1].pos.y).min(tri[2].pos.y),
        );
        let tri_max = vec2(
            tri[0].pos.x.max(tri[1].pos.x).max(tri[2].pos.x),
            tri[0].pos.y.max(tri[1].pos.y).max(tri[2].pos.y),
        );

        let fsize = tri_max - tri_min;
        if fsize.x <= 0.0 || fsize.y <= 0.0 {
            i += 3;
            continue;
        }

        let color0_u8x4 = tri[0].color.to_array();
        let color1_u8x4 = tri[1].color.to_array();
        let color2_u8x4 = tri[2].color.to_array();

        let mut draw = DrawInfo::new(
            clip_bounds,
            [
                u8x4_to_vec4(&color0_u8x4),
                u8x4_to_vec4(&color1_u8x4),
                u8x4_to_vec4(&color2_u8x4),
            ],
            [
                tri[0].pos.to_vec2(),
                tri[1].pos.to_vec2(),
                tri[2].pos.to_vec2(),
            ],
            [
                vec2(tri[0].uv.x, tri[0].uv.y),
                vec2(tri[1].uv.x, tri[1].uv.y),
                vec2(tri[2].uv.x, tri[2].uv.y),
            ],
            tri_min,
            tri_max,
        );

        if !allow_raster_opt {
            draw_tri(simd, buffer, texture, &draw, true, true, true);
            i += 3;
            continue;
        }

        let vert_uvs_vary = !(draw.uv[0] == draw.uv[1] && draw.uv[0] == draw.uv[2]);
        let vert_col_vary = !(color0_u8x4 == color1_u8x4 && color0_u8x4 == color2_u8x4);
        let mut alpha_blend = true;

        if !vert_uvs_vary {
            draw.const_tex_color_u8x4 = texture.sample_bilinear(simd, draw.uv[0]);
        }

        if !vert_col_vary {
            draw.const_vert_color_u8x4 = color0_u8x4;
        }

        if !vert_uvs_vary && !vert_col_vary {
            // the same bytes as the float product of the colors over 255, rounded: checked for all the 65536 pairs
            draw.const_tri_color_u8x4 =
                unorm_mult4x4_simd(simd, draw.const_vert_color_u8x4, draw.const_tex_color_u8x4);
            if draw.const_tri_color_u8x4[3] == 255 {
                alpha_blend = false;
            }
        }

        if !vert_uvs_vary
            && vert_col_vary
            && draw.const_tex_color_u8x4[3] == 255
            && color0_u8x4[3] == 255
            && color1_u8x4[3] == 255
            && color2_u8x4[3] == 255
        {
            alpha_blend = false;
        }

        let find_rects = convert_tris_to_rects && !vert_col_vary && i + 6 <= indices.len();
        let mut found_rect = false;

        if find_rects {
            let mut tri2 = [
                vertices[indices[i + 3] as usize],
                vertices[indices[i + 4] as usize],
                vertices[indices[i + 5] as usize],
            ];
            tri2[0].pos += vert_offset;
            tri2[1].pos += vert_offset;
            tri2[2].pos += vert_offset;

            let same_color = tri2.iter().all(|v| v.color == tri[0].color);
            found_rect = same_color
                && tri_verts_match_corners(tri_min, tri_max, tri, tri2)
                && uvs_match_corners(tri_min, tri, tri2);

            if found_rect {
                let tri_area = egui_orient2df(&tri[0].pos, &tri[1].pos, &tri[2].pos).abs();
                let rect_area = (tri_max.x - tri_min.x) * (tri_max.y - tri_min.y);
                let areas_match = (tri_area - rect_area).abs() < 0.5;

                if areas_match {
                    if rect_area.abs() < 0.25 {
                        i += 6; // Skip both tris
                        continue; // early out of rects smaller than quarter px
                    }
                } else {
                    found_rect = false;
                }
            }
        }

        let rect = found_rect && !vert_col_vary; // vert_col_vary not supported by rect render

        #[cfg(all(feature = "raster_stats", not(feature = "rayon")))]
        let mut stats_start = stats.start_raster();
        if rect {
            draw_rect(
                simd,
                buffer,
                texture,
                &draw,
                vert_col_vary,
                vert_uvs_vary,
                alpha_blend,
            );

            #[cfg(all(feature = "raster_stats", not(feature = "rayon")))]
            stats_start.finish_rect(fsize, vert_uvs_vary, vert_col_vary, alpha_blend);
            i += 6;
        } else {
            draw_tri(
                simd,
                buffer,
                texture,
                &draw,
                vert_col_vary,
                vert_uvs_vary,
                alpha_blend,
            );

            #[cfg(all(feature = "raster_stats", not(feature = "rayon")))]
            stats_start.finish_tri(fsize, vert_uvs_vary, vert_col_vary, alpha_blend);
            i += 3;
        }
    }
}

pub struct DrawInfo {
    pub clip_bounds: [I64Vec2; 2],
    pub colors: [Vec4; 3],
    pub ss_tri: [Vec2; 3],
    pub uv: [Vec2; 3],
    pub tri_min: Vec2,
    pub tri_max: Vec2,
    pub const_tex_color_u8x4: [u8; 4],
    pub const_vert_color_u8x4: [u8; 4],
    pub const_tri_color_u8x4: [u8; 4],
}

impl DrawInfo {
    fn new(
        clip_bounds: [I64Vec2; 2],
        colors: [Vec4; 3],
        ss_tri: [Vec2; 3],
        uv: [Vec2; 3],
        tri_min: Vec2,
        tri_max: Vec2,
    ) -> Self {
        Self {
            clip_bounds,
            colors,
            ss_tri,
            uv,
            tri_min,
            tri_max,
            const_tex_color_u8x4: [255; 4],
            const_vert_color_u8x4: [255; 4],
            const_tri_color_u8x4: [255; 4],
        }
    }
}

#[inline(always)]
/// Returns twice the signed area of triangle abc
pub fn egui_orient2df(a: &Pos2, b: &Pos2, c: &Pos2) -> f32 {
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
}

fn tri_verts_match_corners(
    tri_min: Vec2,
    tri_max: Vec2,
    tri: [Vertex; 3],
    tri2: [Vertex; 3],
) -> bool {
    #[inline(always)]
    fn close(a: f32, b: f32) -> bool {
        //(a - b).abs() <= 0.1
        a == b
    }

    // https://github.com/emilk/imgui_software_renderer/blob/b5ae63a9e42eccf7db3bf64696761a53424c53dd/src/imgui_sw.cpp#L577
    (close(tri[0].pos.x, tri_min.x) || close(tri[0].pos.x, tri_max.x))
        && (close(tri[0].pos.y, tri_min.y) || close(tri[0].pos.y, tri_max.y))
        && (close(tri[1].pos.x, tri_min.x) || close(tri[1].pos.x, tri_max.x))
        && (close(tri[1].pos.y, tri_min.y) || close(tri[1].pos.y, tri_max.y))
        && (close(tri[2].pos.x, tri_min.x) || close(tri[2].pos.x, tri_max.x))
        && (close(tri[2].pos.y, tri_min.y) || close(tri[2].pos.y, tri_max.y))
        && (close(tri2[0].pos.x, tri_min.x) || close(tri2[0].pos.x, tri_max.x))
        && (close(tri2[0].pos.y, tri_min.y) || close(tri2[0].pos.y, tri_max.y))
        && (close(tri2[1].pos.x, tri_min.x) || close(tri2[1].pos.x, tri_max.x))
        && (close(tri2[1].pos.y, tri_min.y) || close(tri2[1].pos.y, tri_max.y))
        && (close(tri2[2].pos.x, tri_min.x) || close(tri2[2].pos.x, tri_max.x))
        && (close(tri2[2].pos.y, tri_min.y) || close(tri2[2].pos.y, tri_max.y))
}

/// Whether the texture is neither flipped nor rotated, given two triangles that match the corners of a rect: the draw
/// of a rect only takes the range of the uvs.
fn uvs_match_corners(tri_min: Vec2, tri: [Vertex; 3], tri2: [Vertex; 3]) -> bool {
    let uv_min = tri[0].uv.min(tri[1].uv).min(tri[2].uv);
    let uv_max = tri[0].uv.max(tri[1].uv).max(tri[2].uv);
    tri.iter().chain(&tri2).all(|v| {
        let x = if v.pos.x == tri_min.x {
            uv_min.x
        } else {
            uv_max.x
        };
        let y = if v.pos.y == tri_min.y {
            uv_min.y
        } else {
            uv_max.y
        };
        v.uv == egui::pos2(x, y)
    })
}

#[cfg(test)]
mod tests {
    use alloc::{sync::Arc, vec, vec::Vec};
    use egui::{Color32, ColorImage, Mesh, Rect, TextureId, TextureOptions, pos2};

    use super::*;
    use crate::ColorFieldOrder;

    /// Whole images, alone or not in their mesh, drawn as rects and as triangles, in RGBA and in BGRA
    #[test]
    fn images_are_not_unflipped_nor_red_and_blue_swapped() {
        const SIZE: usize = 8;
        let pixels = (0..SIZE * SIZE).map(|i| Color32::from_rgb(i as u8 * 3, 200 - i as u8, 70));
        let image = Arc::new(ColorImage::new([SIZE, SIZE], pixels.collect()));
        let level = Level::baseline();
        let options = TextureOptions::default();
        let [rgba, bgra] = [ColorFieldOrder::Rgba, ColorFieldOrder::Bgra].map(|order| {
            let texture = EguiTexture::new(level, order, options, &image, false, 0);
            HashMap::from_iter([(TextureId::default(), texture)])
        });

        let [a, b, c, d] = [[0, 0], [1, 0], [0, 1], [1, 1]];
        // As drawn, flipped in x, in y, in both, transposed, and rotated both ways
        let corners = [
            [a, b, c, d],
            [b, a, d, c],
            [c, d, a, b],
            [d, c, b, a],
            [a, c, b, d],
            [c, a, d, b],
            [b, d, a, c],
        ];
        // The tint is the same in both orders
        let tints = [Color32::WHITE, Color32::from_rgb(150, 220, 150)];
        for (scale, tint) in [(1, tints[0]), (1, tints[1]), (3, tints[0]), (3, tints[1])] {
            for uvs in corners {
                for quads in [1, 2] {
                    let size = SIZE * scale;
                    let (width, height) = (size * quads, size);
                    let mut mesh = Mesh::default();
                    for quad in 0..quads {
                        let min = pos2((quad * size) as f32, 0.0);
                        let rect = Rect::from_min_size(min, egui::Vec2::splat(size as f32));
                        let first = mesh.vertices.len();
                        mesh.add_rect_with_uv(rect, Rect::ZERO, tint);
                        for vertex in &mut mesh.vertices[first..] {
                            let right = usize::from(vertex.pos.x > min.x);
                            let bottom = usize::from(vertex.pos.y > min.y);
                            let [u, v] = uvs[right + 2 * bottom];
                            vertex.uv = pos2(u as f32, v as f32);
                        }
                    }
                    let draw = |textures, as_rects| -> Vec<[u8; 4]> {
                        let mut pixels = vec![[0; 4]; width * height];
                        draw_egui_mesh(
                            level,
                            textures,
                            &mut BufferMutRef::new(&mut pixels, width as u32, height as u32),
                            &Rect::EVERYTHING,
                            &mesh,
                            Vec2::ZERO,
                            as_rects,
                            as_rects,
                            #[cfg(all(feature = "raster_stats", not(feature = "rayon")))]
                            &Default::default(),
                        );
                        pixels
                    };
                    let (rects, triangles) = (draw(&rgba, true), draw(&rgba, false));
                    let max_diff = (rects.as_flattened().iter())
                        .zip(triangles.as_flattened())
                        .map(|(a, b)| a.abs_diff(*b))
                        .max();
                    assert!(max_diff <= Some(1), "{max_diff:?} {scale} {uvs:?} {quads}");
                    for (as_rects, expected) in [(true, rects), (false, triangles)] {
                        let expected: Vec<_> =
                            expected.iter().map(|&[r, g, b, a]| [b, g, r, a]).collect();
                        assert_eq!(draw(&bgra, as_rects), expected, "{scale} {uvs:?} {quads}");
                    }
                }
            }
        }
    }
}
