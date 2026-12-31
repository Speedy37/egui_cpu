use alloc::sync::Arc;
use egui::{ColorImage, TextureFilter, TextureOptions, Vec2, vec2};
use fearless_simd::{Level, Simd};

use crate::{
    ColorFieldOrder,
    color::{
        swizzle_rgba_bgra, swizzle_rgba_bgra_slice_simd, u8x4_to_vec4_255, vec4_255_to_u8x4_simd,
    },
};

fn swizzle_slice(level: Level, pixels: &mut [[u8; 4]]) {
    fearless_simd::dispatch!(level, simd => swizzle_rgba_bgra_slice_simd(simd, pixels));
}

pub struct EguiTexture {
    image: Arc<ColorImage>,
    /// The red and blue of the pixels are to swap when drawing
    pub swizzle: bool,
    /// The image is a copy of the one of egui, with its red and blue swapped
    swizzled: bool,
    // Common case: The default egui texture has the top-left corner pixel fully white.
    // https://github.com/emilk/egui/blob/c97c065a575ec6e657bb42872890a00d0fb391c1/crates/epaint/src/lib.rs#L92
    pub uv_zero_val: [u8; 4],
    /// width - 1
    pub width_extent: i32,
    /// height - 1
    pub height_extent: i32,
    pub width: usize,
    #[allow(dead_code)]
    pub height: usize,
    pub fsize: Vec2,
    pub options: TextureOptions,
    /// Changes with its contents, never the one of another texture
    pub version: u64,
}

impl EguiTexture {
    /// Shares the image, swizzled when it is drawn if the output is BGRA. Except the font atlas in BGRA, a swizzled copy:
    /// text is the most of what is drawn, and egui keeps no reference to the atlas it gives.
    pub fn new(
        level: Level,
        field_order: ColorFieldOrder,
        options: TextureOptions,
        image: &Arc<ColorImage>,
        is_font_atlas: bool,
        version: u64,
    ) -> EguiTexture {
        let size = image.resolution();
        let bgra = matches!(field_order, ColorFieldOrder::Bgra);
        let swizzled = bgra && is_font_atlas;
        let mut image = image.clone();
        if swizzled {
            let pixels = Arc::make_mut(&mut image).as_raw_mut().as_chunks_mut().0;
            swizzle_slice(level, pixels);
        }
        EguiTexture {
            uv_zero_val: image.pixels()[0].to_array(),
            image,
            swizzle: bgra && !is_font_atlas,
            swizzled,
            width_extent: size[0] as i32 - 1,
            height_extent: size[1] as i32 - 1,
            width: size[0],
            height: size[1],
            fsize: vec2(size[0] as f32, size[1] as f32),
            options,
            version,
        }
    }

    /// Replaces the pixels from `pos` on. If the image is shared, it is copied first.
    pub fn update(&mut self, level: Level, [x, y]: [usize; 2], part: &ColorImage) {
        let image = Arc::make_mut(&mut self.image);
        let pixels = image.as_raw_mut().as_chunks_mut().0;
        let width = part.width().max(1);
        let rows = part.as_raw().as_chunks().0.chunks_exact(width);
        for (row, src) in rows.enumerate() {
            let start = x + (y + row) * self.width;
            let dst = &mut pixels[start..start + width];
            dst.copy_from_slice(src);
            if self.swizzled {
                swizzle_slice(level, dst);
            }
        }
        self.uv_zero_val = pixels[0];
    }

    /// The pixels, row by row, to swizzle if `self.swizzle`
    pub fn texels(&self) -> &[[u8; 4]] {
        self.image.as_raw().as_chunks().0
    }

    #[inline(always)]
    fn texel(&self, x: usize, y: usize) -> [u8; 4] {
        self.image.pixels()[x + y * self.width].to_array()
    }

    /// A pixel in the order of the output
    #[inline(always)]
    fn output(&self, pixel: [u8; 4]) -> [u8; 4] {
        if self.swizzle {
            swizzle_rgba_bgra(pixel)
        } else {
            pixel
        }
    }

    #[allow(dead_code)]
    pub fn sample_nearest(&self, uv: Vec2) -> [u8; 4] {
        let ss_x = ((uv.x * self.fsize.x) as i32).max(0).min(self.width_extent);
        let ss_y = ((uv.y * self.fsize.y) as i32)
            .max(0)
            .min(self.height_extent);
        self.output(self.texel(ss_x as usize, ss_y as usize))
    }

    /// In the order of the output
    #[inline(always)]
    pub fn sample_bilinear(&self, simd: impl Simd, uv: Vec2) -> [u8; 4] {
        self.output(self.sample_bilinear_texel(simd, uv))
    }

    pub fn is_nearest(&self) -> bool {
        self.options.magnification == TextureFilter::Nearest
    }

    /// The two columns of texels to mix at `u`, and the weight of the second one
    #[inline(always)]
    pub fn texels_x(&self, u: f32) -> (usize, usize, f32) {
        self.texels_1d(u, self.fsize.x, self.width_extent)
    }

    /// The two rows of texels to mix at `v`, and the weight of the second one
    #[inline(always)]
    pub fn texels_y(&self, v: f32) -> (usize, usize, f32) {
        self.texels_1d(v, self.fsize.y, self.height_extent)
    }

    #[inline(always)]
    fn texels_1d(&self, uv: f32, size: f32, extent: i32) -> (usize, usize, f32) {
        let uv = match self.options.wrap_mode {
            egui::TextureWrapMode::ClampToEdge => uv,
            egui::TextureWrapMode::Repeat => uv.fract(),
            egui::TextureWrapMode::MirroredRepeat => ((uv * 0.5 + 0.5).fract() - 0.5) * 2.0,
        };
        let clamp = |i: i32| i.max(0).min(extent) as usize;
        if self.is_nearest() {
            // The texel containing uv, as a GPU samples it: not the bilinear sample origin, half a texel before
            let i = clamp((uv * size).floor() as i32);
            return (i, i, 0.0);
        }
        let s = uv * size - 0.5;
        let i = s.floor() as i32;
        (clamp(i), clamp(i.saturating_add(1)), s - i as f32)
    }

    /// In the order of [`Self::texels`]
    #[inline(always)]
    fn sample_bilinear_texel(&self, simd: impl Simd, uv: Vec2) -> [u8; 4] {
        if uv == Vec2::ZERO {
            return self.uv_zero_val;
        }

        let (x0, x1, fx) = self.texels_x(uv.x);
        let (y0, y1, fy) = self.texels_y(uv.y);
        let c00 = self.texel(x0, y0);
        if fx == 0.0 && fy == 0.0 {
            // if these are 0 the px at 0,0 will have full influence. Equivalent to nearest sampling.
            return c00;
        }
        let c10 = self.texel(x1, y0);
        let c01 = self.texel(x0, y1);
        let c11 = self.texel(x1, y1);

        let v00 = u8x4_to_vec4_255(&c00);
        let v10 = u8x4_to_vec4_255(&c10);
        let v01 = u8x4_to_vec4_255(&c01);
        let v11 = u8x4_to_vec4_255(&c11);

        let w00 = (1.0 - fx) * (1.0 - fy);
        let w10 = fx * (1.0 - fy);
        let w01 = (1.0 - fx) * fy;
        let w11 = fx * fy;

        // The weights sum to 1, so this stays in 0..255
        vec4_255_to_u8x4_simd(simd, &(v00 * w00 + v01 * w01 + v10 * w10 + v11 * w11))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::Color32;

    #[test]
    fn image_is_shared_and_never_modified() {
        let level = Level::baseline();
        let [red, blue, green] = [Color32::RED, Color32::BLUE, Color32::GREEN];
        for (order, is_font_atlas) in [
            (ColorFieldOrder::Rgba, false),
            (ColorFieldOrder::Rgba, true),
            (ColorFieldOrder::Bgra, false),
            (ColorFieldOrder::Bgra, true),
        ] {
            let image = Arc::new(ColorImage::filled([3, 2], red));
            let options = TextureOptions::NEAREST;
            let mut texture = EguiTexture::new(level, order, options, &image, is_font_atlas, 0);
            let bgra = matches!(order, ColorFieldOrder::Bgra);
            assert_eq!(
                Arc::ptr_eq(&texture.image, &image),
                !(bgra && is_font_atlas)
            );

            texture.update(level, [0, 1], &ColorImage::filled([2, 1], blue));
            texture.update(level, [0, 0], &ColorImage::filled([1, 1], green));
            texture.update(level, [0, 0], &ColorImage::filled([0, 0], green));
            let expected = [green, red, red, blue, blue, red].map(|color| {
                let [r, g, b, a] = color.to_array();
                if bgra { [b, g, r, a] } else { [r, g, b, a] }
            });
            let texels = texture.texels().iter().map(|texel| texture.output(*texel));
            assert!(texels.eq(expected));
            fearless_simd::dispatch!(level, simd => {
                assert_eq!(texture.sample_bilinear(simd, Vec2::ZERO), expected[0]);
                assert_eq!(texture.sample_bilinear(simd, vec2(0.5, 0.75)), expected[4]);
            });
            assert!(image.pixels().iter().all(|p| *p == red));
        }
    }
}
