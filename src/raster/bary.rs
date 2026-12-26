use core::ops::{Add, AddAssign, Mul, Sub};

use egui::Vec2;

use crate::math::i64vec2::{I64Vec2, i64vec2};

// https://fgiesen.wordpress.com/2013/02/17/optimizing-sw-occlusion-culling-index/
// https://jtsorlinis.github.io/rendering-tutorial/
// https://www.cs.cornell.edu/courses/cs4620/2011fa/lectures/16rasterizationWeb.pdf

/// ss for screen space (unit is screen pixel)
/// sp for subpixel space (unit fraction of screen pixel)
/// Here for reference for raster without using span.
#[allow(unused)]
pub fn raster_tri<const SUBPIX_BITS: i32>(
    ss_bounds: [I64Vec2; 2],
    ss_tri: &[Vec2; 3],
    // ss_x, ss_y
    mut raster: impl FnMut(i64, i64),
) {
    let Some((ss_min, ss_max, _sp_inv_area, mut stepper)) =
        SingleStepper::from_ss_tri_backface_cull::<SUBPIX_BITS>(ss_bounds, ss_tri)
    else {
        return;
    };

    for ss_y in ss_min.y..ss_max.y {
        stepper.row_start();
        for ss_x in ss_min.x..ss_max.x {
            if stepper.inside_tri_pos_area() {
                raster(ss_x, ss_y);
            }
            stepper.col_step();
        }
        stepper.row_step();
    }
}

/// The edges of a triangle (positive `orient2d`, y down) whose pixel centers are inside it, as GPUs draw them: the
/// left ones go up, the top one goes right.
#[inline(always)]
pub fn is_top_left(a: &I64Vec2, b: &I64Vec2) -> bool {
    let dy = b.y - a.y;
    (dy < 0) || (dy == 0 && (b.x - a.x) > 0)
}

pub struct SingleStepper {
    /// Edge subpixel barycentric steps. (edges are: 12, 20, 01)
    pub step: [SingleStep; 3],
    /// Edge subpixel space barycentric weights. Divide by subpixel area for barycentric factors.
    pub sp_weight: [i64; 3],
    /// Edge subpixel bias for watertightness. These are applied on SingleStepper::row_start(). If you're using
    /// something else you'll need to apply them to sp_weight.
    pub bias: [i8; 3],
}

impl SingleStepper {
    /// For the given subpixel resolution, calculate the screen space bounds, subpixel inverse area, and subpixel Stepper.
    /// returns: ss_min, ss_max, sp_inv_area, stepper
    pub fn from_ss_tri_backface_cull<const SUBPIX_BITS: i32>(
        ss_bounds: [I64Vec2; 2],
        ss_tri: &[Vec2; 3],
    ) -> Option<(I64Vec2, I64Vec2, f32, SingleStepper)> {
        let subpix_bits = SUBPIX_BITS as u32;
        let subpix: i64 = 1 << subpix_bits;
        let subpix_half: i64 = subpix >> 1;
        let fsubpix = subpix as f32;

        let sp0 = I64Vec2::from_vec2(ss_tri[0] * fsubpix);
        let sp1 = I64Vec2::from_vec2(ss_tri[1] * fsubpix);
        let sp2 = I64Vec2::from_vec2(ss_tri[2] * fsubpix);

        let sp_area = orient2d(&sp0, &sp1, &sp2);

        if sp_area <= 0 {
            return None;
        }

        let sp_min = sp0.min(sp1).min(sp2);
        let sp_max = sp0.max(sp1).max(sp2);

        let ss_min = ((sp_min - subpix_half) >> subpix_bits)
            .max(ss_bounds[0])
            .min(ss_bounds[1]);
        let ss_max = ((sp_max + subpix_half) >> subpix_bits)
            .max(ss_bounds[0])
            .min(ss_bounds[1]);

        let sp_min_p = ss_min * subpix + subpix_half;
        let ss_size = ss_max - ss_min;

        if ss_size.x <= 0 || ss_size.y <= 0 {
            return None;
        }

        let sp_inv_area = 1.0 / (sp_area as f32);

        let stepper = SingleStepper::new(&sp0, &sp1, &sp2, &sp_min_p, subpix);

        Some((ss_min, ss_max, sp_inv_area, stepper))
    }

    pub fn new(
        sp0: &I64Vec2,
        sp1: &I64Vec2,
        sp2: &I64Vec2,
        sp_min_p: &I64Vec2,
        subpix: i64,
    ) -> Self {
        SingleStepper {
            step: [
                SingleStep::new(sp1, sp2, sp_min_p, subpix),
                SingleStep::new(sp2, sp0, sp_min_p, subpix),
                SingleStep::new(sp0, sp1, sp_min_p, subpix),
            ],
            sp_weight: [0; 3],
            bias: [
                if is_top_left(sp1, sp2) { 0 } else { -1 },
                if is_top_left(sp2, sp0) { 0 } else { -1 },
                if is_top_left(sp0, sp1) { 0 } else { -1 },
            ],
        }
    }

    #[inline(always)]
    /// Check if the current step of the stepper is inside the triangle.
    pub fn inside_tri_pos_area(&self) -> bool {
        // None w are negative
        let m =
            (self.sp_weight[0] as u64) | (self.sp_weight[1] as u64) | (self.sp_weight[2] as u64);
        (m & 0x8000_0000_0000_0000) == 0
    }

    #[inline(always)]
    /// Take one step along y to the next row.
    pub fn row_step(&mut self) {
        self.step[0].row += self.step[0].step.y;
        self.step[1].row += self.step[1].step.y;
        self.step[2].row += self.step[2].step.y;
    }

    #[inline(always)]
    /// Take one step along x to the next column.
    pub fn col_step(&mut self) {
        self.sp_weight[0] += self.step[0].step.x;
        self.sp_weight[1] += self.step[1].step.x;
        self.sp_weight[2] += self.step[2].step.x;
    }

    #[inline(always)]
    /// Initialize weights to the start of the current row and apply the bias.
    pub fn row_start(&mut self) {
        self.sp_weight[0] = self.step[0].row + self.bias[0] as i64;
        self.sp_weight[1] = self.step[1].row + self.bias[1] as i64;
        self.sp_weight[2] = self.step[2].row + self.bias[2] as i64;
    }

    /// Interpolates an attribute from the exact weights of each pixel, unlike [`Self::attr`]: the same at a pixel
    /// whatever the clip rect and the pixels drawn before. Before any step, as [`Self::attr`].
    #[inline(always)]
    pub fn exact_attr<T>(&self, attr: &[T; 3], sp_inv_area: f32) -> ExactAttribute<T>
    where
        T: Copy + Add<Output = T> + Sub<Output = T> + Mul<f32, Output = T>,
    {
        ExactAttribute {
            base: attr[2],
            rel: [attr[0] - attr[2], attr[1] - attr[2]],
            sp_inv_area,
            row: [self.step[0].row, self.step[1].row],
            step: [self.step[0].step, self.step[1].step],
        }
    }

    /// Generate stepper for float attribute (like vertex UVs or vertex colors)
    /// Depends on SingleStepper's initial state. Make sure to run before using SingleStepper::row_step() or
    /// SingleStepper::col_step()
    pub fn attr<T>(&self, attr: &[T; 3], sp_inv_area: f32) -> AttributeStepper<T>
    where
        T: Copy + Add<Output = T> + Sub<Output = T> + AddAssign + Mul<f32, Output = T>,
    {
        // Interpolate relative to attr[2]: the stepped values stay small, which keeps the f32 error low.
        let rel0 = attr[0] - attr[2];
        let rel1 = attr[1] - attr[2];
        let interp = |sp_w0: i64, sp_w1: i64| {
            rel0 * (sp_w0 as f32 * sp_inv_area) + rel1 * (sp_w1 as f32 * sp_inv_area)
        };

        // Weights are linear so the steps can be interpolated directly
        let rel_tl = interp(self.step[0].row, self.step[1].row);
        let step_x = interp(self.step[0].step.x, self.step[1].step.x);
        let step_y = interp(self.step[0].step.y, self.step[1].step.y);

        AttributeStepper {
            base: attr[2],
            step_x,
            step_y,
            row: rel_tl,
            attr: attr[2] + rel_tl,
        }
    }
}

pub struct SingleStep {
    pub step: I64Vec2,
    pub row: i64,
}

impl SingleStep {
    #[inline(always)]
    pub fn new(sp0: &I64Vec2, sp1: &I64Vec2, sp_min_p: &I64Vec2, subpix: i64) -> Self {
        let a = sp0.y - sp1.y;
        let b = sp1.x - sp0.x;
        let c = (sp0.x) * (sp1.y) - (sp0.y) * (sp1.x);

        Self {
            step: i64vec2(a * subpix, b * subpix),
            row: a * sp_min_p.x + b * sp_min_p.y + c,
        }
    }
}

#[inline(always)]
/// Returns twice the signed area of triangle abc
pub fn orient2d(a: &I64Vec2, b: &I64Vec2, c: &I64Vec2) -> i64 {
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
}

#[derive(Default)]
pub struct AttributeStepper<T>
where
    T: Copy + Add<Output = T> + Sub<Output = T> + AddAssign + Mul<f32, Output = T>,
{
    /// Attribute value that `row` is relative to
    pub base: T,
    pub step_x: T,
    pub step_y: T,
    /// Row start, relative to `base` so that stepping rows doesn't accumulate much error
    pub row: T,
    pub attr: T,
}

impl<T> AttributeStepper<T>
where
    T: Copy + Add<Output = T> + Sub<Output = T> + AddAssign + Mul<f32, Output = T>,
{
    #[inline(always)]
    pub fn row_step(&mut self) {
        self.row += self.step_y;
    }

    #[inline(always)]
    pub fn col_step(&mut self) {
        self.attr += self.step_x;
    }

    #[inline(always)]
    pub fn row_start(&mut self) {
        self.attr = self.base + self.row;
    }
}

/// See [`SingleStepper::exact_attr`]
pub struct ExactAttribute<T> {
    base: T,
    rel: [T; 2],
    sp_inv_area: f32,
    /// The weights of the first pixel
    row: [i64; 2],
    step: [I64Vec2; 2],
}

impl<T> ExactAttribute<T>
where
    T: Copy + Add<Output = T> + Mul<f32, Output = T>,
{
    /// The attribute of the pixels of a row, from `x` columns and `y` rows after the first pixel. The weights are
    /// integers: stepping them doesn't round.
    #[inline(always)]
    pub fn row(&self, x: i64, y: i64) -> impl Iterator<Item = T> {
        let mut weights: [i64; 2] =
            core::array::from_fn(|i| self.row[i] + self.step[i].x * x + self.step[i].y * y);
        core::iter::repeat_with(move || {
            let [w0, w1] = weights.map(|w| w as f32 * self.sp_inv_area);
            weights[0] += self.step[0].x;
            weights[1] += self.step[1].x;
            self.base + (self.rel[0] * w0 + self.rel[1] * w1)
        })
    }
}
