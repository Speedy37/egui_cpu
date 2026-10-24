use crate::raster::bary::{SingleStep, SingleStepper};

/// Tracks, for each row of a triangle (or convex polygon), the span of pixels inside it.
///
/// Each edge's crossing point with the current row is kept as an exact quotient and remainder, and updated with an
/// add per row instead of a division per row. Long thin triangles (anti-aliasing feathering, shadows) only cover a
/// pixel or two per row, so per row divisions used to cost more than the pixels themselves.
pub struct SpanStepper {
    edges: [EdgeSpan; 3],
}

#[derive(Clone, Copy)]
enum EdgeKind {
    /// step.x > 0: the edge bounds the span start. The span starts at ceil(-w / step.x)
    Start,
    /// step.x < 0: the edge bounds the span end. The span ends at floor(w / -step.x) + 1
    End,
    /// step.x == 0: the whole row is either inside (w >= 0) or outside this edge
    Flat,
}

/// `num = q * den + r` with `0 <= r < den`, where `num` is `-w` for [`EdgeKind::Start`] and `w` otherwise.
#[derive(Clone, Copy)]
pub struct EdgeSpan {
    kind: EdgeKind,
    q: i64,
    r: i64,
    den: i64,
    /// Per row change of `num`, split the same way
    dq: i64,
    dr: i64,
}

impl EdgeSpan {
    fn new(kind: EdgeKind, num: i64, den: i64, row_delta: i64) -> Self {
        Self {
            kind,
            q: num.div_euclid(den),
            r: num.rem_euclid(den),
            den,
            dq: row_delta.div_euclid(den),
            dr: row_delta.rem_euclid(den),
        }
    }

    /// `step` is the edge at the start of the first row, `bias` its top-left rule bias.
    pub fn from_step(step: &SingleStep, bias: i8) -> Self {
        // Weight at the start of the first row, as set by SingleStepper::row_start()
        let w = step.row + bias as i64;
        match step.step.x {
            sx if sx > 0 => EdgeSpan::new(EdgeKind::Start, -w, sx, -step.step.y),
            sx if sx < 0 => EdgeSpan::new(EdgeKind::End, w, -sx, step.step.y),
            _ => EdgeSpan::new(EdgeKind::Flat, w, 1, step.step.y),
        }
    }

    /// Narrows the current row's span to this edge's side. Returns false if the whole row is outside.
    #[inline(always)]
    pub fn constrain(&self, start: &mut i64, end: &mut i64) -> bool {
        match self.kind {
            EdgeKind::Start => *start = (*start).max(self.q + (self.r != 0) as i64),
            EdgeKind::End => *end = (*end).min(self.q + 1),
            EdgeKind::Flat => return self.q >= 0,
        }
        true
    }

    /// Take one step along y to the next row.
    #[inline(always)]
    pub fn step(&mut self) {
        self.q += self.dq;
        self.r += self.dr;
        if self.r >= self.den {
            self.r -= self.den;
            self.q += 1;
        }
    }
}

impl SpanStepper {
    /// Must be created before any `stepper.row_step()`.
    pub fn new(stepper: &SingleStepper) -> Self {
        let edges =
            core::array::from_fn(|i| EdgeSpan::from_step(&stepper.step[i], stepper.bias[i]));
        Self { edges }
    }

    /// Returns Some((start, end)) for the current row in the triangle. The end points are defined within the aabb of
    /// the triangle so add ss_min.x to each to get the screen space coordinate. Returns None if there is no span
    /// intersecting this row.
    #[inline(always)]
    pub fn row_span(&self, max_cols: i64) -> Option<(i64, i64)> {
        let mut start = 0;
        let mut end = max_cols;
        for edge in &self.edges {
            if !edge.constrain(&mut start, &mut end) {
                return None;
            }
        }

        if start >= end {
            return None;
        }
        Some((start, end))
    }

    /// Take one step along y to the next row.
    #[inline(always)]
    pub fn row_step(&mut self) {
        for edge in &mut self.edges {
            edge.step();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::i64vec2::i64vec2;
    use egui::vec2;

    /// The span found by testing every pixel of the row, as raster_tri does.
    /// Only moves `sp_weight`, which the next `row_start()` resets.
    fn brute_force_span(stepper: &mut SingleStepper, max_cols: i64) -> Option<(i64, i64)> {
        let mut span: Option<(i64, i64)> = None;
        for x in 0..max_cols {
            if stepper.inside_tri_pos_area() {
                span = Some((span.map_or(x, |s| s.0), x + 1));
            }
            stepper.col_step();
        }
        span
    }

    fn check_against_brute_force<const SUBPIX_BITS: i32>() {
        let mut seed = 0x9E37_79B9u32;
        let mut rand = |max: f32| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed as f32 / u32::MAX as f32) * max
        };

        // Clipped on every side, so that the first row isn't always the triangle's top
        let bounds = [i64vec2(10, 10), i64vec2(190, 190)];
        let mut tested = 0;
        for i in 0..20_000 {
            // Mix of large, small and long thin triangles, plus axis aligned edges
            let scale = [200.0, 20.0, 3.0][i % 3];
            let base = vec2(rand(180.0), rand(180.0));
            let mut tri = [
                base,
                base + vec2(rand(scale), rand(scale)),
                base + vec2(rand(scale), rand(scale)),
            ];
            if i % 5 == 0 {
                tri[1].y = tri[0].y;
            }
            if i % 7 == 0 {
                tri[2].x = tri[1].x;
            }
            if i % 4 == 0 {
                // Vertices on pixel centers and half pixels, where edges pass exactly through pixel centers
                for v in &mut tri {
                    *v = (*v * 2.0).round() / 2.0;
                }
            }
            for tri in [tri, [tri[0], tri[2], tri[1]]] {
                let Some((ss_min, ss_max, _, mut stepper)) =
                    SingleStepper::from_ss_tri_backface_cull::<SUBPIX_BITS>(bounds, &tri)
                else {
                    continue;
                };
                tested += 1;
                let max_cols = ss_max.x - ss_min.x;
                let mut span_stepper = SpanStepper::new(&stepper);
                for y in ss_min.y..ss_max.y {
                    stepper.row_start();
                    assert_eq!(
                        span_stepper.row_span(max_cols),
                        brute_force_span(&mut stepper, max_cols),
                        "tri {tri:?} row {y}"
                    );
                    stepper.row_step();
                    span_stepper.row_step();
                }
            }
        }
        assert!(tested > 10_000);
    }

    #[test]
    fn span_stepper_matches_brute_force_subpix8() {
        check_against_brute_force::<8>();
    }

    #[test]
    fn span_stepper_matches_brute_force_subpix2() {
        check_against_brute_force::<2>();
    }
}
