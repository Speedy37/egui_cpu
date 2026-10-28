use alloc::vec::Vec;
use egui::{Pos2, Rect, Vec2, epaint::CornerRadiusF32};
use fearless_simd::{Level, Simd};

use crate::{
    BufferMutRef,
    color::{egui_blend_u8_slice_one_src_simd, egui_blend_u8_slice_simd},
    job::BoxShape,
};

/// Draws a [`BoxShape`], with the coverage of each pixel by a box filter `feathering` wide: across a straight border,
/// the linear ramp of egui's feathering. In the corners, the ramp is across the distance to the rounded border.
///
/// As egui's tessellation, the stroke is a band whose inner ramp goes from the stroke color to the fill color, without
/// blending them: `stroke * (outer - inner) + fill * inner`, with the coverages of the outer and inner borders.
pub fn draw_rounded_box(
    level: Level,
    buffer: &mut BufferMutRef,
    clip_rect: &egui::Rect,
    shape: &BoxShape,
    offset: Vec2,
) {
    fearless_simd::dispatch!(level, simd => draw_rounded_box_simd(simd, buffer, clip_rect, shape, offset))
}

#[inline(always)]
fn draw_rounded_box_simd(
    simd: impl Simd,
    buffer: &mut BufferMutRef,
    clip_rect: &egui::Rect,
    shape: &BoxShape,
    offset: Vec2,
) {
    simd.vectorize(
        #[inline(always)]
        || draw_rounded_box_impl(simd, buffer, clip_rect, shape, offset),
    )
}

/// Coverage along one axis: the length of `[c - half, c + half]` inside `[min, max]`, over the filter width.
#[inline(always)]
fn axis_coverage(c: f32, min: f32, max: f32, half: f32) -> f32 {
    if half > 0.0 {
        (((c + half).min(max) - (c - half).max(min)) / (2.0 * half)).clamp(0.0, 1.0)
    } else {
        // The pixel centers in [min, max), as the triangles sample them
        (min <= c && c < max) as u8 as f32
    }
}

/// First and end pixels the box filter of the pixel centers reaches in `[min, max]`
#[inline(always)]
fn pixel_range(min: f32, max: f32, half: f32) -> (i64, i64) {
    if half > 0.0 {
        // Centers in (min - half, max + half)
        (
            (min - half - 0.5).floor() as i64 + 1,
            (max + half - 0.5).ceil() as i64,
        )
    } else {
        // Centers in [min, max)
        ((min - 0.5).ceil() as i64, (max - 0.5).ceil() as i64)
    }
}

/// A rounded rectangle, in the buffer
#[derive(Clone, Copy)]
struct RoundedRect {
    rect: Rect,
    cr: CornerRadiusF32,
    /// nw, ne, sw, se
    segments: [u8; 4],
    half: f32,
    /// The rows it covers, clipped
    y_range: (i64, i64),
}

/// A corner on a row
#[derive(Clone, Copy)]
struct Corner {
    /// 0 if none
    radius: f32,
    center: Pos2,
    /// The quarter circle's path segments, 0 for a circle
    segments: u8,
}

/// A [`RoundedRect`] on one row: the coverage of its pixels
#[derive(Clone, Copy)]
struct RowCoverage {
    cy: f32,
    cov_y: f32,
    /// The pixels it covers, `start == end` if none
    x_range: (i64, i64),
    /// The pixels whose coverage is `cov_y`: in the rect along x and out of the corners. `start == end` if none
    span: (i64, i64),
    /// The corners on each side of the row
    left: Corner,
    right: Corner,
}

impl RoundedRect {
    fn new(
        rect: Rect,
        cr: CornerRadiusF32,
        segments: [u8; 4],
        half: f32,
        clip_y: (i64, i64),
    ) -> Self {
        let (y_start, y_end) = pixel_range(rect.min.y, rect.max.y, half);
        Self {
            rect,
            cr,
            segments,
            half,
            y_range: (y_start.max(clip_y.0), y_end.min(clip_y.1)),
        }
    }

    #[inline(always)]
    fn row(&self, y: i64, clip_x: (i64, i64)) -> RowCoverage {
        let Self { rect, cr, half, .. } = *self;
        let cy = y as f32 + 0.5;
        let empty = RowCoverage {
            cy,
            cov_y: 0.0,
            x_range: (clip_x.0, clip_x.0),
            span: (clip_x.0, clip_x.0),
            left: Corner::NONE,
            right: Corner::NONE,
        };
        if y < self.y_range.0 || y >= self.y_range.1 {
            return empty;
        }
        let (x_start, x_end) = pixel_range(rect.min.x, rect.max.x, half);
        let x_range = (x_start.max(clip_x.0), x_end.min(clip_x.1));
        if x_range.0 >= x_range.1 {
            return empty;
        }

        // The corners this row crosses on each side
        let [nw, ne, sw, se] = self.segments;
        let row_corner =
            |(r_top, s_top): (f32, u8), (r_bottom, s_bottom): (f32, u8), x: f32, sign: f32| {
                let (radius, y, segments) = if cy < rect.min.y + r_top {
                    (r_top, rect.min.y + r_top, s_top)
                } else if cy > rect.max.y - r_bottom {
                    (r_bottom, rect.max.y - r_bottom, s_bottom)
                } else {
                    (0.0, cy, 0)
                };
                Corner {
                    radius,
                    center: Pos2::new(x + sign * radius, y),
                    segments,
                }
            };
        let left = row_corner((cr.nw, nw), (cr.sw, sw), rect.min.x, 1.0);
        let right = row_corner((cr.ne, ne), (cr.se, se), rect.max.x, -1.0);

        // Fully inside along x, [c - half, c + half] within [min.x, max.x], and out of the corners
        let (in_start, in_end) = if half > 0.0 {
            (
                (rect.min.x + half - 0.5).ceil() as i64,
                (rect.max.x - half - 0.5).floor() as i64 + 1,
            )
        } else {
            (x_start, x_end)
        };
        let span_start = in_start
            .max((left.center.x - 0.5).ceil() as i64)
            .max(x_range.0);
        let span_end = in_end
            .min((right.center.x - 0.5).floor() as i64 + 1)
            .min(x_range.1);
        let span = if span_start < span_end {
            (span_start, span_end)
        } else {
            (x_range.0, x_range.0)
        };

        RowCoverage {
            cy,
            cov_y: axis_coverage(cy, rect.min.y, rect.max.y, half),
            x_range,
            span,
            left,
            right,
        }
    }

    /// The coverage of the pixels from column `x`
    #[inline(always)]
    fn coverage(&self, row: &RowCoverage, x: i64, cov: &mut [f32]) {
        let Self { rect, half, .. } = *self;
        let cx0 = x as f32 + 0.5;
        for (i, cov) in cov.iter_mut().enumerate() {
            let cx = cx0 + i as f32;
            *cov = axis_coverage(cx, rect.min.x, rect.max.x, half) * row.cov_y;
        }
        for (corner, left) in [(row.left, true), (row.right, false)] {
            if corner.radius <= 0.0 {
                continue;
            }
            let dy = (row.cy - corner.center.y).abs();
            for (i, cov) in cov.iter_mut().enumerate() {
                let dx = cx0 + i as f32 - corner.center.x;
                if (dx < 0.0) != left || dx == 0.0 {
                    continue;
                }
                // Across the distance to the rounded border. Also the straight ramps, for the radii smaller than
                // the ramp.
                let dist = corner.distance(dx.abs(), dy);
                let radial = if half > 0.0 {
                    (0.5 - dist / (2.0 * half)).clamp(0.0, 1.0)
                } else {
                    (dist <= 0.0) as u8 as f32
                };
                *cov = cov.min(radial);
            }
        }
    }
}

impl Corner {
    const NONE: Self = Self {
        radius: 0.0,
        center: Pos2::ZERO,
        segments: 0,
    };

    /// The signed distance to the corner's border from `(dx, dy)` away from its center: to the polygon of its
    /// segments, inscribed in the circle.
    #[inline(always)]
    fn distance(&self, dx: f32, dy: f32) -> f32 {
        // cos and sin of half a segment's angle, `PI / 4 / segments`
        let (cos, sin) = match self.segments {
            2 => (0.923_879_5, 0.382_683_43),
            4 => (0.980_785_3, 0.195_090_32),
            8 => (0.995_184_7, 0.098_017_14),
            16 => (0.998_795_45, 0.049_067_67),
            32 => (0.999_698_8, 0.024_541_23),
            _ => return (dx * dx + dy * dy).sqrt() - self.radius,
        };
        // The distance to the farthest of the segments' lines, at the angles of their middles
        let (mut nx, mut ny) = (cos, sin);
        let (cos2, sin2) = (cos * cos - sin * sin, 2.0 * cos * sin);
        let mut dist = f32::MIN;
        for _ in 0..self.segments {
            dist = dist.max(dx * nx + dy * ny);
            (nx, ny) = (nx * cos2 - ny * sin2, nx * sin2 + ny * cos2);
        }
        dist - self.radius * cos
    }
}

/// `outer * (cov_outer - cov_inner) + inner * cov_inner` per channel, rounded
#[inline(always)]
fn mix(outer: [u8; 4], cov_outer: f32, inner: [u8; 4], cov_inner: f32) -> [u8; 4] {
    let a = (cov_outer - cov_inner).max(0.0);
    core::array::from_fn(|i| {
        (outer[i] as f32 * a + inner[i] as f32 * cov_inner + 0.5).min(255.0) as u8
    })
}

#[inline(always)]
fn draw_rounded_box_impl(
    simd: impl Simd,
    buffer: &mut BufferMutRef,
    clip_rect: &egui::Rect,
    shape: &BoxShape,
    offset: Vec2,
) {
    let half = 0.5 * shape.feathering;

    // Rounded as the mesh rasterizers round the clip rect
    let clip_x = (
        ((clip_rect.min.x + 0.5) as i64).clamp(0, buffer.width as i64),
        ((clip_rect.max.x + 0.5) as i64).clamp(0, buffer.width as i64),
    );
    let clip_y = (
        ((clip_rect.min.y + 0.5) as i64).clamp(0, buffer.height as i64),
        ((clip_rect.max.y + 0.5) as i64).clamp(0, buffer.height as i64),
    );

    // Without a stroke, the outer rect alone in the fill color
    let rect = shape.rect.translate(offset);
    let outer = RoundedRect::new(
        rect,
        shape.corner_radius,
        shape.corner_segments,
        half,
        clip_y,
    );
    let (inner, outer_color, inner_color) = if shape.stroke_width > 0.0 {
        let mut cr = shape.corner_radius;
        cr -= shape.stroke_width;
        let inner = RoundedRect::new(
            rect.shrink(shape.stroke_width),
            cr.at_least(0.0),
            shape.corner_segments,
            half,
            clip_y,
        );
        (Some(inner), shape.stroke.to_array(), shape.fill.to_array())
    } else {
        (None, shape.fill.to_array(), [0; 4])
    };

    // The pixels covered by a later opaque box, centers inside the hole
    let hole = shape.hole.translate(offset);
    let hole_x = (
        (hole.min.x - 0.5).ceil() as i64,
        (hole.max.x - 0.5).floor() as i64 + 1,
    );
    let hole_y = (
        (hole.min.y - 0.5).ceil() as i64,
        (hole.max.y - 0.5).floor() as i64 + 1,
    );

    // The segments of the current row, reused by the next rows while they are the same
    let mut segments: [(i64, i64, Option<[u8; 4]>); 9] = [(0, 0, None); 9];
    let mut segment_count = 0;
    let mut row_key = None;
    // The src of the pixels of the row whose coverage varies, from x_range.0
    let mut src: Vec<[u8; 4]> = Vec::new();
    let mut cov_outer: Vec<f32> = Vec::new();
    let mut cov_inner: Vec<f32> = Vec::new();
    for y in outer.y_range.0..outer.y_range.1 {
        let o = outer.row(y, clip_x);
        if o.x_range.0 >= o.x_range.1 {
            continue;
        }
        let i = inner.map(|inner| inner.row(y, clip_x));
        let (i_range, i_span, i_cov_y) =
            i.map_or(((0, 0), (0, 0), 0.0), |i| (i.x_range, i.span, i.cov_y));

        // Out of the corners, the rows with the same coverages along y have the same pixels
        let corners = o.left.radius > 0.0
            || o.right.radius > 0.0
            || i.is_some_and(|i| i.left.radius > 0.0 || i.right.radius > 0.0);
        let row_hole = if hole_y.0 <= y && y < hole_y.1 && hole_x.0 < hole_x.1 {
            hole_x
        } else {
            (o.x_range.0, o.x_range.0)
        };
        let key = (
            o.cov_y, o.x_range, o.span, i_cov_y, i_range, i_span, row_hole,
        );
        if corners || row_key != Some(key) {
            row_key = (!corners).then_some(key);
            segment_count = 0;

            // Split the row at the ranges and spans of both rects: each segment either has a constant coverage, or
            // is computed per pixel
            let mut points = [
                o.x_range.0,
                o.x_range.1,
                o.span.0,
                o.span.1,
                i_range.0,
                i_range.1,
                i_span.0,
                i_span.1,
                row_hole.0,
                row_hole.1,
            ];
            for p in &mut points {
                *p = (*p).clamp(o.x_range.0, o.x_range.1);
            }
            points.sort_unstable();
            for w in points.windows(2) {
                let (a, b) = (w[0], w[1]);
                if a >= b {
                    continue;
                }
                let within = |range: (i64, i64)| range.0 <= a && b <= range.1;
                let outside =
                    |range: (i64, i64)| b <= range.0 || range.1 <= a || range.0 == range.1;
                if within(row_hole) {
                    continue;
                }
                let inner_cov = if outside(i_range) {
                    Some(0.0)
                } else if within(i_span) {
                    Some(i_cov_y)
                } else {
                    None
                };
                if let (true, Some(inner_cov)) = (within(o.span), inner_cov) {
                    let src = mix(outer_color, o.cov_y, inner_color, inner_cov);
                    if src != [0; 4] {
                        segments[segment_count] = (a, b, Some(src));
                        segment_count += 1;
                    }
                    continue;
                }

                // Per pixel
                let width = (o.x_range.1 - o.x_range.0) as usize;
                if src.len() < width {
                    src.resize(width, [0; 4]);
                    cov_outer.resize(width, 0.0);
                    cov_inner.resize(width, 0.0);
                }
                let range = (a - o.x_range.0) as usize..(b - o.x_range.0) as usize;
                let (cov_outer, cov_inner, src) = (
                    &mut cov_outer[range.clone()],
                    &mut cov_inner[range.clone()],
                    &mut src[range],
                );
                outer.coverage(&o, a, cov_outer);
                match (&inner, &i) {
                    (Some(inner), Some(i)) if !outside(i_range) => inner.coverage(i, a, cov_inner),
                    _ => cov_inner.fill(0.0),
                }
                for ((src, cov_outer), cov_inner) in
                    src.iter_mut().zip(&*cov_outer).zip(&*cov_inner)
                {
                    *src = mix(outer_color, *cov_outer, inner_color, *cov_inner);
                }
                segments[segment_count] = (a, b, None);
                segment_count += 1;
            }
        }

        for &(a, b, constant) in &segments[..segment_count] {
            let dst = buffer.get_mut_span(a as u32, b as u32, y as u32);
            match constant {
                Some(src) if src[3] == 255 => dst.fill(src),
                Some(src) => egui_blend_u8_slice_one_src_simd(simd, src, dst),
                None => {
                    let start = (a - o.x_range.0) as usize;
                    egui_blend_u8_slice_simd(simd, &src[start..start + dst.len()], dst);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use egui::{Color32, Rect, epaint::CornerRadiusF32, pos2};

    use super::*;

    /// The coverage summed over the pixels of a box drawn alone: in alpha of a white fill, red of a stroke
    fn drawn_area(shape: BoxShape) -> (f32, f32) {
        let size = 64;
        let mut data = vec![[0u8; 4]; size * size];
        let mut buffer = BufferMutRef::new(&mut data, size as u32, size as u32);
        let clip = Rect::from_min_max(pos2(0.0, 0.0), pos2(size as f32, size as f32));
        draw_rounded_box(Level::new(), &mut buffer, &clip, &shape, Vec2::ZERO);
        let sum = |c: usize| data.iter().map(|p| p[c] as f32 / 255.0).sum();
        (sum(3), sum(0))
    }

    fn filled(rect: Rect, corner_radius: f32, feathering: f32) -> BoxShape {
        BoxShape {
            rect,
            corner_radius: CornerRadiusF32::same(corner_radius),
            corner_segments: [0; 4],
            stroke_width: 0.0,
            feathering,
            fill: Color32::WHITE,
            stroke: Color32::TRANSPARENT,
            hole: Rect::NOTHING,
        }
    }

    fn rounded_area(rect: Rect, r: f32) -> f32 {
        rect.area() - (4.0 - core::f32::consts::PI) * r * r
    }

    #[test]
    fn coverage_sums_to_the_area() {
        let rects = [
            [10.0, 10.0, 30.0, 20.0],
            [10.3, 10.7, 30.2, 20.6],
            [5.75, 8.25, 50.6, 9.1],
            [20.4, 3.0, 20.9, 40.5],
        ];
        for [x0, y0, x1, y1] in rects {
            let rect = Rect::from_min_max(pos2(x0, y0), pos2(x1, y1));
            // Summed at the pixel centers, the ramps keep the area for whole pixel widths
            for feathering in [1.0, 2.0, 6.0] {
                let (area, _) = drawn_area(filled(rect, 0.0, feathering));
                // Each pixel is rounded to a 255th
                let tolerance =
                    0.5 / 255.0 * 4.0 * (rect.width() + rect.height() + 4.0 * feathering);
                assert!(
                    (area - rect.area()).abs() <= tolerance,
                    "{rect:?} feathering {feathering}: {area} != {}",
                    rect.area()
                );
            }
        }
    }

    #[test]
    fn rounded_coverage_sums_to_the_area() {
        let rect = Rect::from_min_max(pos2(10.3, 10.7), pos2(50.2, 40.6));
        for r in [2.0, 6.5, 14.95] {
            let expected = rounded_area(rect, r);
            let (area, _) = drawn_area(filled(rect, r, 1.0));
            assert!(
                (area - expected).abs() < 0.5,
                "radius {r}: {area} != {expected}"
            );
        }
    }

    #[test]
    fn polygon_corners_sum_to_the_polygon_area() {
        let rect = Rect::from_min_max(pos2(10.3, 10.7), pos2(50.2, 40.6));
        for (r, segments) in [(2.0f32, 2u8), (4.5, 4), (6.5, 8), (14.95, 16)] {
            // The corner square minus the quarter polygon's triangles
            let angle = core::f32::consts::FRAC_PI_2 / segments as f32;
            let quarter = segments as f32 * 0.5 * r * r * angle.sin();
            let expected = rect.area() - 4.0 * (r * r - quarter);
            let mut shape = filled(rect, r, 1.0);
            shape.corner_segments = [segments; 4];
            let (area, _) = drawn_area(shape);
            assert!(
                (area - expected).abs() < 0.5,
                "radius {r}: {area} != {expected}"
            );
        }
    }

    #[test]
    fn without_feathering_the_pixel_centers_inside() {
        let rect = Rect::from_min_max(pos2(10.3, 10.7), pos2(30.5, 20.6));
        // Columns 10..30 (centers 10.5 to 29.5), rows 11..21 (centers 11.5 to 20.5)
        assert_eq!(drawn_area(filled(rect, 0.0, 0.0)).0, 20.0 * 10.0);
    }

    #[test]
    fn stroke_coverage_sums_to_the_band_area() {
        let rect = Rect::from_min_max(pos2(10.3, 10.7), pos2(50.2, 40.6));
        for (r, width) in [(0.0f32, 1.0f32), (0.0, 3.5), (8.0, 2.0), (14.95, 1.0)] {
            let inner_r = (r - width).max(0.0);
            let band = rounded_area(rect, r) - rounded_area(rect.shrink(width), inner_r);
            let stroked = |fill| BoxShape {
                rect,
                corner_radius: CornerRadiusF32::same(r),
                corner_segments: [0; 4],
                stroke_width: width,
                feathering: 1.0,
                fill,
                stroke: Color32::RED,
                hole: Rect::NOTHING,
            };
            let (alpha, red) = drawn_area(stroked(Color32::TRANSPARENT));
            assert!((alpha - band).abs() < 0.5, "{r} {width}: {alpha} != {band}");
            assert_eq!(alpha, red);
            // The fill continues the stroke without a seam: the coverage of the outer border
            let (alpha, red) = drawn_area(stroked(Color32::WHITE));
            let outer = rounded_area(rect, r);
            assert!(
                (alpha - outer).abs() < 0.5,
                "{r} {width}: {alpha} != {outer}"
            );
            assert!((red - outer).abs() < 0.5, "{r} {width}: {red} != {outer}");
        }
    }
}
