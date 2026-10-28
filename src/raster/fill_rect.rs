use core::ops::Range;

use alloc::vec::Vec;
use egui::{Pos2, Vec2, pos2};
use fearless_simd::{Level, Simd};

use crate::{
    BufferMutRef,
    color::{egui_blend_u8_slice_one_src_simd, egui_blend_u8_slice_simd},
    job::FillRect,
};

/// Draws a [`FillRect`], with the coverage of each pixel by a box filter `feathering` wide: across a straight border,
/// the linear ramp of egui's feathering. In the corners, the ramp is across the distance to the rounded border.
pub fn draw_fill_rect(
    level: Level,
    buffer: &mut BufferMutRef,
    clip_rect: &egui::Rect,
    fill: &FillRect,
    offset: Vec2,
) {
    fearless_simd::dispatch!(level, simd => draw_fill_rect_simd(simd, buffer, clip_rect, fill, offset))
}

#[inline(always)]
fn draw_fill_rect_simd(
    simd: impl Simd,
    buffer: &mut BufferMutRef,
    clip_rect: &egui::Rect,
    fill: &FillRect,
    offset: Vec2,
) {
    simd.vectorize(
        #[inline(always)]
        || draw_fill_rect_impl(simd, buffer, clip_rect, fill, offset),
    )
}

/// Coverage along one axis: the length of `[c - half, c + half]` inside `[min, max]`, over the filter width.
#[inline(always)]
fn axis_coverage(c: f32, min: f32, max: f32, half: f32) -> f32 {
    if half > 0.0 {
        (((c + half).min(max) - (c - half).max(min)) / (2.0 * half)).clamp(0.0, 1.0)
    } else {
        // The pixels are within the range of the row or column
        1.0
    }
}

/// `color * cov` per channel, rounded
#[inline(always)]
fn scale(color: [u8; 4], cov: f32) -> [u8; 4] {
    color.map(|c| (c as f32 * cov + 0.5) as u8)
}

/// First and end pixels whose center is in `(min, max)`
#[inline(always)]
fn pixel_range(min: f32, max: f32) -> (i64, i64) {
    ((min - 0.5).floor() as i64 + 1, (max - 0.5).ceil() as i64)
}

#[inline(always)]
fn draw_fill_rect_impl(
    simd: impl Simd,
    buffer: &mut BufferMutRef,
    clip_rect: &egui::Rect,
    fill: &FillRect,
    offset: Vec2,
) {
    let rect = fill.rect.translate(offset);
    let half = 0.5 * fill.feathering;
    let color = fill.color.to_array();
    let cr = fill.corner_radius;

    // Rounded as the mesh rasterizers round the clip rect
    let clip_min_x = ((clip_rect.min.x + 0.5) as i64).clamp(0, buffer.width as i64);
    let clip_min_y = ((clip_rect.min.y + 0.5) as i64).clamp(0, buffer.height as i64);
    let clip_max_x = ((clip_rect.max.x + 0.5) as i64).clamp(0, buffer.width as i64);
    let clip_max_y = ((clip_rect.max.y + 0.5) as i64).clamp(0, buffer.height as i64);

    // Without feathering, the pixels whose center is in [min, max), as the triangles sample them
    let (x_start, x_end) = if half > 0.0 {
        pixel_range(rect.min.x - half, rect.max.x + half)
    } else {
        (
            (rect.min.x - 0.5).ceil() as i64,
            (rect.max.x - 0.5).ceil() as i64,
        )
    };
    let (y_start, y_end) = if half > 0.0 {
        pixel_range(rect.min.y - half, rect.max.y + half)
    } else {
        (
            (rect.min.y - 0.5).ceil() as i64,
            (rect.max.y - 0.5).ceil() as i64,
        )
    };
    let x_start = x_start.max(clip_min_x);
    let x_end = x_end.min(clip_max_x);
    let y_start = y_start.max(clip_min_y);
    let y_end = y_end.min(clip_max_y);
    if x_start >= x_end || y_start >= y_end {
        return;
    }

    // The columns fully inside along x: [c - half, c + half] within [min.x, max.x]
    let in_x_start = ((rect.min.x + half - 0.5).ceil() as i64).max(x_start);
    let in_x_end = ((rect.max.x - half - 0.5).floor() as i64 + 1).min(x_end);

    let ramp = Ramp {
        cov_x: (x_start..x_end)
            .map(|x| axis_coverage(x as f32 + 0.5, rect.min.x, rect.max.x, half))
            .collect(),
        x_start,
        half,
        color,
    };

    for y in y_start..y_end {
        let cy = y as f32 + 0.5;
        let cov_y = axis_coverage(cy, rect.min.y, rect.max.y, half);

        // The radius and center row of the corners this row crosses on each side, 0 if none
        let row_corner = |r_top: f32, r_bottom: f32| {
            if cy < rect.min.y + r_top {
                (r_top, rect.min.y + r_top)
            } else if cy > rect.max.y - r_bottom {
                (r_bottom, rect.max.y - r_bottom)
            } else {
                (0.0, cy)
            }
        };
        let (r_left, corner_y_left) = row_corner(cr.nw, cr.sw);
        let (r_right, corner_y_right) = row_corner(cr.ne, cr.se);
        let corner_x_left = rect.min.x + r_left;
        let corner_x_right = rect.max.x - r_right;

        // The pixels with the row's coverage: fully inside along x and out of the corners
        let span_start = in_x_start.max((corner_x_left - 0.5).ceil() as i64);
        let span_end = in_x_end.min((corner_x_right - 0.5).floor() as i64 + 1);
        let (span_start, span_end) = if span_start < span_end {
            (span_start, span_end)
        } else {
            (x_end, x_end)
        };

        // Columns from x_start
        let (span_start, span_end) = (
            (span_start - x_start) as usize,
            (span_end - x_start) as usize,
        );
        let width = (x_end - x_start) as usize;
        let corner_left = (r_left > 0.0).then_some((r_left, pos2(corner_x_left, corner_y_left)));
        let corner_right =
            (r_right > 0.0).then_some((r_right, pos2(corner_x_right, corner_y_right)));
        if span_start < span_end {
            ramp.blend(simd, buffer, y, 0..span_start, cov_y, corner_left);
            ramp.blend(simd, buffer, y, span_end..width, cov_y, corner_right);
        } else {
            // A corner on each side may cover the same pixels, the min of both
            let corners = [corner_left, corner_right];
            match corners {
                [None, None] => ramp.blend(simd, buffer, y, 0..width, cov_y, None),
                [Some(corner), None] | [None, Some(corner)] => {
                    ramp.blend(simd, buffer, y, 0..width, cov_y, Some(corner))
                }
                [Some(left), Some(right)] => {
                    // Split at the center: the rounded rect clamps the radii to half the size
                    let mid = ((rect.center().x - 0.5).ceil() as i64 - x_start)
                        .clamp(0, width as i64) as usize;
                    ramp.blend(simd, buffer, y, 0..mid, cov_y, Some(left));
                    ramp.blend(simd, buffer, y, mid..width, cov_y, Some(right));
                }
            }
            continue;
        }

        {
            let src = scale(color, cov_y);
            let x = x_start as u32;
            let span = buffer.get_mut_span(x + span_start as u32, x + span_end as u32, y as u32);
            if src[3] == 255 {
                span.fill(src);
            } else if src != [0; 4] {
                egui_blend_u8_slice_one_src_simd(simd, src, span);
            }
        }
    }
}

/// The pixels of a row out of its span, whose coverage varies along x
struct Ramp {
    /// The coverage along x of each column from `x_start`
    cov_x: Vec<f32>,
    x_start: i64,
    half: f32,
    color: [u8; 4],
}

impl Ramp {
    /// Draws the pixels of `range` (columns from `x_start`) with their coverage, `corner` the radius and center of
    /// the corner they are in.
    #[inline(always)]
    fn blend(
        &self,
        simd: impl Simd,
        buffer: &mut BufferMutRef,
        y: i64,
        range: Range<usize>,
        cov_y: f32,
        corner: Option<(f32, Pos2)>,
    ) {
        // In chunks, for the coverage in stack arrays
        const CHUNK: usize = 64;
        let mut start = range.start;
        while start < range.end {
            let end = range.end.min(start + CHUNK);
            let mut cov = [0f32; CHUNK];
            let cov = &mut cov[..end - start];
            for (cov, cov_x) in cov.iter_mut().zip(&self.cov_x[start..end]) {
                *cov = cov_x * cov_y;
            }
            if let Some((r, corner)) = corner {
                self.corner_coverage(cov, start, y as f32 + 0.5, r, corner);
            }
            // `color * cov` rounded once, as the GPU interpolates the premultiplied color
            let mut src = [[0u8; 4]; CHUNK];
            let src = &mut src[..end - start];
            for (src, cov) in src.iter_mut().zip(&*cov) {
                *src = scale(self.color, *cov);
            }
            let x = (self.x_start + start as i64) as u32;
            let dst = buffer.get_mut_span(x, x + (end - start) as u32, y as u32);
            egui_blend_u8_slice_simd(simd, src, dst);
            start = end;
        }
    }

    /// The coverage of the pixels from column `start` in a corner square of radius `r`: within the ramp across the
    /// distance to the rounded border. Also the straight ramps, for the radii smaller than the ramp.
    #[inline(always)]
    fn corner_coverage(&self, cov: &mut [f32], start: usize, cy: f32, r: f32, corner: Pos2) {
        let dy = cy - corner.y;
        let x = (self.x_start + start as i64) as f32 + 0.5 - corner.x;
        for (i, cov) in cov.iter_mut().enumerate() {
            let dx = x + i as f32;
            let dist = (dx * dx + dy * dy).sqrt() - r;
            let radial = if self.half > 0.0 {
                (0.5 - dist / (2.0 * self.half)).clamp(0.0, 1.0)
            } else {
                (dist <= 0.0) as u8 as f32
            };
            *cov = cov.min(radial);
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use egui::{Color32, Rect, epaint::CornerRadiusF32, pos2};

    use super::*;

    /// The coverage summed over the pixels of a white rect drawn alone
    fn drawn_area(rect: Rect, corner_radius: f32, feathering: f32) -> f32 {
        let size = 64;
        let mut data = vec![[0u8; 4]; size * size];
        let mut buffer = BufferMutRef::new(&mut data, size as u32, size as u32);
        let fill = FillRect {
            rect,
            corner_radius: CornerRadiusF32::same(corner_radius),
            feathering,
            color: Color32::WHITE,
        };
        let clip = Rect::from_min_max(pos2(0.0, 0.0), pos2(size as f32, size as f32));
        draw_fill_rect(Level::new(), &mut buffer, &clip, &fill, Vec2::ZERO);
        data.iter().map(|p| p[3] as f32 / 255.0).sum()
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
                let area = drawn_area(rect, 0.0, feathering);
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
            let expected = rect.area() - (4.0 - core::f32::consts::PI) * r * r;
            let area = drawn_area(rect, r, 1.0);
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
        assert_eq!(drawn_area(rect, 0.0, 0.0), 20.0 * 10.0);
    }
}
