use alloc::vec::Vec;
use egui::{Vec2, epaint::Vertex};
use fearless_simd::Simd;

use crate::{
    BufferMutRef,
    color::egui_blend_u8_slice_one_src_simd,
    math::i64vec2::{I64Vec2, i64vec2},
    raster::{
        bary::{SingleStep, is_top_left, orient2d},
        span::EdgeSpan,
    },
};

/// A run of consecutive mesh triangles that share one pivot vertex, have a single color and uv, and together form a
/// convex polygon. This is how egui fills convex paths: shadows are fans of long thin wedges, which are far cheaper
/// to fill one row span at a time than one triangle at a time.
///
/// Drawing the fan gives exactly the pixels that drawing its triangles one by one would: the top-left rule decides
/// pixel centers lying on the inner edges and on the shared vertices the same way for any split of the polygon.
pub struct ConvexFan {
    /// Polygon in subpixel space, positively oriented, pivot first. The triangles are (pivot, poly[k], poly[k + 1]).
    poly: Vec<I64Vec2>,
    /// Number of mesh triangles in the fan
    pub tri_count: usize,
}

impl ConvexFan {
    /// Looks for a fan of at least 3 triangles starting at `indices[i]`.
    pub fn find<const SUBPIX_BITS: i32>(
        vertices: &[Vertex],
        indices: &[u32],
        i: usize,
        vert_offset: Vec2,
    ) -> Option<Self> {
        if i + 9 > indices.len() {
            return None;
        }
        let tri_at = |k: usize| [indices[k], indices[k + 1], indices[k + 2]];

        let t0 = tri_at(i);
        let first = vertices[t0[0] as usize];
        let same_paint = |v: u32| {
            let v = vertices[v as usize];
            v.color == first.color && v.uv == first.uv
        };
        // Cheap early out, this runs for every triangle (most often anti-aliasing feathering, where colors vary)
        if !same_paint(t0[1]) || !same_paint(t0[2]) {
            return None;
        }

        // The pivot is shared by every triangle of the fan
        let (t1, t2) = (tri_at(i + 3), tri_at(i + 6));
        let pivot = *t0.iter().find(|v| t1.contains(v) && t2.contains(v))?;
        // The two vertices of a fan triangle other than the pivot
        let rim = |t: [u32; 3]| -> Option<[u32; 2]> {
            let mut rim = t.into_iter().filter(|&v| v != pivot);
            let rim = [rim.next()?, rim.next()?];
            (rim[0] != rim[1] && rim.iter().all(|&v| same_paint(v))).then_some(rim)
        };

        // Chain the rim vertices: each triangle shares one rim vertex with the previous one
        let [a, b] = rim(t0)?;
        let next_rim = rim(t1)?;
        let mut chain = if next_rim.contains(&b) {
            Vec::from([a, b])
        } else {
            Vec::from([b, a])
        };
        let mut end = i + 3;
        while end + 3 <= indices.len() {
            let t = tri_at(end);
            if !t.contains(&pivot) {
                break;
            }
            let Some(r) = rim(t) else { break };
            let last = *chain.last().unwrap();
            let new = match r {
                [x, n] | [n, x] if x == last => n,
                _ => break,
            };
            if chain.contains(&new) {
                break;
            }
            chain.push(new);
            end += 3;
        }
        let tri_count = (end - i) / 3;
        if tri_count < 3 {
            return None;
        }

        // Same snapping as SingleStepper::from_ss_tri_backface_cull
        let fsubpix = (1i64 << SUBPIX_BITS) as f32;
        let sp = |v: u32| {
            I64Vec2::from_vec2((vertices[v as usize].pos + vert_offset).to_vec2() * fsubpix)
        };

        // Each triangle must be drawn by the triangle rasterizer (positive area in mesh order), and the polygon must be
        // convex for a single span per row.
        for k in (i..end).step_by(3) {
            let [p0, p1, p2] = tri_at(k).map(sp);
            if orient2d(&p0, &p1, &p2) <= 0 {
                return None;
            }
        }
        let mut poly: Vec<I64Vec2> = core::iter::once(pivot).chain(chain).map(sp).collect();
        if orient2d(&poly[0], &poly[1], &poly[2]) < 0 {
            poly[1..].reverse();
        }
        let n = poly.len();
        // No reflex vertex. Collinear vertices are fine: their two edges are on the same line, with the same bias.
        let turns_left =
            (0..n).all(|j| orient2d(&poly[j], &poly[(j + 1) % n], &poly[(j + 2) % n]) >= 0);
        // Turning left everywhere could still wind around more than once. Around a simple convex polygon, the edges'
        // x and y directions each change sign at most twice.
        let sign_changes = |axis: fn(I64Vec2) -> i64| {
            let signs: Vec<i64> = (0..n)
                .map(|j| axis(poly[(j + 1) % n] - poly[j]).signum())
                .filter(|&s| s != 0)
                .collect();
            (0..signs.len())
                .filter(|&j| signs[j] != signs[(j + 1) % signs.len()])
                .count()
        };
        if !turns_left || sign_changes(|v| v.x) > 2 || sign_changes(|v| v.y) > 2 {
            return None;
        }

        Some(Self { poly, tri_count })
    }
}

/// Fills the fan with a constant color.
pub fn draw_convex_fan<const SUBPIX_BITS: i32>(
    simd: impl Simd,
    buffer: &mut BufferMutRef,
    clip_bounds: [I64Vec2; 2],
    fan: &ConvexFan,
    color: [u8; 4],
    alpha_blend: bool,
) {
    // Not inlined in its caller: without this, it is compiled without the target features of `simd`, and its
    // fearless_simd operations become function calls
    simd.vectorize(|| {
        draw_convex_fan_impl::<SUBPIX_BITS>(simd, buffer, clip_bounds, fan, color, alpha_blend)
    })
}

#[inline]
fn draw_convex_fan_impl<const SUBPIX_BITS: i32>(
    simd: impl Simd,
    buffer: &mut BufferMutRef,
    clip_bounds: [I64Vec2; 2],
    fan: &ConvexFan,
    color: [u8; 4],
    alpha_blend: bool,
) {
    let subpix_bits = SUBPIX_BITS as u32;
    let subpix: i64 = 1 << subpix_bits;
    let subpix_half: i64 = subpix >> 1;
    let poly = &fan.poly;
    let n = poly.len();

    // Same bounds as SingleStepper::from_ss_tri_backface_cull
    let sp_min = poly.iter().fold(poly[0], |m, p| m.min(*p));
    let sp_max = poly.iter().fold(poly[0], |m, p| m.max(*p));
    let ss_min = ((sp_min - subpix_half) >> subpix_bits)
        .max(clip_bounds[0])
        .min(clip_bounds[1]);
    let ss_max = ((sp_max + subpix_half) >> subpix_bits)
        .max(clip_bounds[0])
        .min(clip_bounds[1]);
    if ss_max.x - ss_min.x <= 0 || ss_max.y - ss_min.y <= 0 {
        return;
    }
    let sp_min_p = ss_min * subpix + subpix_half;

    // Only the edges whose y extent includes a row's pixel centers can change which of them are inside: on a convex
    // polygon, a pixel center on the line of another edge would be on that edge too. So each row only needs the
    // 2 edges crossing it (up to 4 at a vertex), not all of them. (first row, last row, edge)
    let mut pending: Vec<(i64, i64, usize)> = (0..n)
        .filter_map(|j| {
            let (a, b) = (&poly[j], &poly[(j + 1) % n]);
            let first_row = (a.y.min(b.y) - subpix_half + subpix - 1) >> subpix_bits;
            let last_row = (a.y.max(b.y) - subpix_half) >> subpix_bits;
            let (first_row, last_row) = (first_row.max(ss_min.y), last_row.min(ss_max.y - 1));
            (first_row <= last_row).then_some((first_row, last_row, j))
        })
        .collect();
    // Popped from the end in row order
    pending.sort_unstable_by_key(|&(first_row, _, _)| core::cmp::Reverse(first_row));
    let mut active: Vec<(i64, EdgeSpan)> = Vec::with_capacity(4);

    let max_cols = ss_max.x - ss_min.x;
    for ss_y in ss_min.y..ss_max.y {
        active.retain(|&(last_row, _)| last_row >= ss_y);
        while let Some(&(first_row, last_row, j)) = pending.last()
            && first_row == ss_y
        {
            pending.pop();
            let (a, b) = (&poly[j], &poly[(j + 1) % n]);
            let bias = if is_top_left(a, b) { 0 } else { -1 };
            let row_p = i64vec2(sp_min_p.x, ss_y * subpix + subpix_half);
            active.push((
                last_row,
                EdgeSpan::from_step(&SingleStep::new(a, b, &row_p, subpix), bias),
            ));
        }

        let (mut start, mut end) = (0, max_cols);
        let inside = !active.is_empty()
            && active
                .iter()
                .all(|(_, edge)| edge.constrain(&mut start, &mut end));
        let span = (inside && start < end).then_some((start, end));
        if let Some((start, end)) = span {
            let dst = buffer.get_mut_span(
                (ss_min.x + start) as u32,
                (ss_min.x + end) as u32,
                ss_y as u32,
            );
            if alpha_blend {
                egui_blend_u8_slice_one_src_simd(simd, color, dst);
            } else {
                dst.fill(color);
            }
        }
        for (_, edge) in &mut active {
            edge.step();
        }
    }
}

#[cfg(test)]
mod tests {
    use ahash::HashMap;
    use alloc::vec;
    use egui::{Color32, Mesh, Pos2, Rect, TextureId, TextureOptions, pos2, vec2};

    use super::*;
    use crate::{ColorFieldOrder, egui_texture::EguiTexture, render::draw_egui_mesh};

    struct Rng(u32);
    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0
        }
        fn f(&mut self, max: f32) -> f32 {
            (self.next() as f32 / u32::MAX as f32) * max
        }
    }

    fn render<const SUBPIX_BITS: i32>(
        mesh: &Mesh,
        clip: Rect,
        offset: Vec2,
        background: &[[u8; 4]],
    ) -> Vec<[u8; 4]> {
        let (w, h) = (64, 48);
        let mut textures = HashMap::default();
        textures.insert(
            TextureId::default(),
            EguiTexture::new(
                ColorFieldOrder::Rgba,
                TextureOptions::default(),
                [1, 1],
                &[Color32::WHITE],
                0,
            ),
        );
        let mut data = background.to_vec();
        let mut buffer = BufferMutRef::new(&mut data, w, h);
        draw_egui_mesh::<SUBPIX_BITS>(
            fearless_simd::Level::baseline(),
            &textures,
            &mut buffer,
            &clip,
            mesh,
            offset,
            true,
            false,
            #[cfg(all(feature = "raster_stats", not(feature = "rayon")))]
            &Default::default(),
        );
        data
    }

    /// Drawing a fan as a polygon gives exactly the same pixels as drawing its triangles one by one.
    fn fans_match_triangles<const SUBPIX_BITS: i32>(min_fans_drawn: usize) {
        let mut rng = Rng(0x2545_F491);
        let mut fans_drawn = 0;
        for case in 0..4000 {
            // Convex polygon: points on an ellipse at sorted angles
            let n = 3 + rng.next() as usize % 30;
            let center = pos2(rng.f(64.0), rng.f(48.0));
            let radius = vec2(1.0 + rng.f(40.0), 1.0 + rng.f(30.0));
            let mut angles: Vec<f32> = (0..n).map(|_| rng.f(core::f32::consts::TAU)).collect();
            angles.sort_by(|a, b| a.partial_cmp(b).unwrap());

            // Snap to half pixels half of the time so that vertices fall on pixel centers
            let snap = |p: Pos2| {
                if case % 4 < 2 {
                    pos2((p.x * 2.0).round() / 2.0, (p.y * 2.0).round() / 2.0)
                } else {
                    p
                }
            };
            let points: Vec<Pos2> = angles
                .iter()
                .map(|a| snap(center + vec2(a.cos() * radius.x, a.sin() * radius.y)))
                .collect();

            let color = match case % 3 {
                0 => Color32::from_rgba_premultiplied(0, 0, 0, 90),
                1 => Color32::from_rgb(200, 100, 50),
                _ => Color32::from_rgba_premultiplied(40, 60, 80, 128),
            };
            let mut mesh = Mesh::default();
            for p in &points {
                mesh.colored_vertex(*p, color);
            }
            // Both index orders egui uses: pivot in the middle, or last
            let pivot = rng.next() % n as u32;
            for k in 1..n as u32 - 1 {
                let (a, b) = ((pivot + k) % n as u32, (pivot + k + 1) % n as u32);
                let mut tri = if case % 3 == 0 {
                    [a, pivot, b]
                } else {
                    [a, b, pivot]
                };
                // Make triangles front facing like prim_prepare_px_mesh does, except in a few cases: back facing
                // triangles are culled by both paths.
                let [p0, p1, p2] = tri.map(|v| mesh.vertices[v as usize].pos);
                if crate::render::egui_orient2df(&p0, &p1, &p2) < 0.0 && case % 8 != 0 {
                    tri.swap(1, 2);
                }
                mesh.add_triangle(tri[0], tri[1], tri[2]);
            }

            let clip = if case % 5 == 0 {
                Rect::from_min_max(
                    pos2(rng.f(30.0), rng.f(20.0)),
                    pos2(30.0 + rng.f(34.0), 20.0 + rng.f(28.0)),
                )
            } else {
                Rect::from_min_max(Pos2::ZERO, pos2(64.0, 48.0))
            };
            let offset = if case % 7 == 0 {
                vec2(rng.f(1.0), rng.f(1.0))
            } else {
                Vec2::ZERO
            };
            let background: Vec<[u8; 4]> = (0..64 * 48).map(|_| rng.next().to_le_bytes()).collect();

            let mut one_tri_meshes = Vec::new();
            for tri in mesh.indices.chunks(3) {
                let mut m = mesh.clone();
                m.indices = tri.to_vec();
                one_tri_meshes.push(m);
            }
            let by_fan = render::<SUBPIX_BITS>(&mesh, clip, offset, &background);
            let by_tris = one_tri_meshes.iter().fold(background.clone(), |bg, m| {
                render::<SUBPIX_BITS>(m, clip, offset, &bg)
            });
            assert!(
                by_fan == by_tris,
                "case {case}: {points:?} {:?}",
                mesh.indices
            );

            if ConvexFan::find::<SUBPIX_BITS>(&mesh.vertices, &mesh.indices, 0, offset).is_some() {
                fans_drawn += 1;
            }
        }
        assert!(
            fans_drawn > min_fans_drawn,
            "only {fans_drawn} fans were drawn as polygons"
        );
    }

    #[test]
    fn fans_match_triangles_subpix8() {
        fans_match_triangles::<8>(1800);
    }

    #[test]
    fn fans_match_triangles_subpix2() {
        // Snapping to quarter pixels makes many polygons not strictly convex
        fans_match_triangles::<2>(800);
    }

    #[test]
    fn non_convex_is_rejected() {
        let mut mesh = Mesh::default();
        for p in [
            pos2(0.0, 0.0),
            pos2(10.0, 0.0),
            pos2(5.0, 2.0),
            pos2(10.0, 10.0),
            pos2(0.0, 10.0),
        ] {
            mesh.colored_vertex(p, Color32::WHITE);
        }
        mesh.indices = vec![0, 1, 2, 0, 2, 3, 0, 3, 4];
        assert!(ConvexFan::find::<8>(&mesh.vertices, &mesh.indices, 0, Vec2::ZERO).is_none());
    }
}
