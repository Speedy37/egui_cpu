use alloc::sync::Arc;
use egui::{ColorImage, TextureFilter, TextureOptions, Vec2, vec2};
use fearless_simd::{Level, Simd};

use crate::{
    ColorFieldOrder,
    color::{swizzle_rgba_bgra_slice_simd, u8x4_to_vec4_255, vec4_255_to_u8x4_simd},
};

/// From the order of egui to `field_order`
fn convert(level: Level, field_order: ColorFieldOrder, pixels: &mut [[u8; 4]]) {
    if matches!(field_order, ColorFieldOrder::Bgra) {
        fearless_simd::dispatch!(level, simd => swizzle_rgba_bgra_slice_simd(simd, pixels));
    }
}

pub struct EguiTexture {
    /// In the order of the output, whatever `ColorImage` says: the one of egui if it is the same
    image: Arc<ColorImage>,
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
    /// Shares the image if it already is in the `field_order`.
    pub fn new(
        level: Level,
        field_order: ColorFieldOrder,
        options: TextureOptions,
        image: &Arc<ColorImage>,
        version: u64,
    ) -> EguiTexture {
        let size = image.resolution();
        let image = match field_order {
            ColorFieldOrder::Rgba => image.clone(),
            ColorFieldOrder::Bgra => {
                let mut image = ColorImage::clone(image);
                convert(level, field_order, image.as_raw_mut().as_chunks_mut().0);
                Arc::new(image)
            }
        };
        EguiTexture {
            uv_zero_val: image.pixels()[0].to_array(),
            image,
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
    pub fn update(
        &mut self,
        level: Level,
        field_order: ColorFieldOrder,
        [x, y]: [usize; 2],
        part: &ColorImage,
    ) {
        let image = Arc::make_mut(&mut self.image);
        let pixels = image.as_raw_mut().as_chunks_mut().0;
        let width = part.width().max(1);
        let rows = part.as_raw().as_chunks().0.chunks_exact(width);
        for (row, src) in rows.enumerate() {
            let start = x + (y + row) * self.width;
            let dst = &mut pixels[start..start + width];
            dst.copy_from_slice(src);
            convert(level, field_order, dst);
        }
        self.uv_zero_val = pixels[0];
    }

    /// The pixels, row by row
    pub fn texels(&self) -> &[[u8; 4]] {
        self.image.as_raw().as_chunks().0
    }

    #[inline(always)]
    fn texel(&self, x: i32, y: i32) -> [u8; 4] {
        self.image.pixels()[x as usize + y as usize * self.width].to_array()
    }

    #[allow(dead_code)]
    pub fn sample_nearest(&self, uv: Vec2) -> [u8; 4] {
        let ss_x = ((uv.x * self.fsize.x) as i32).max(0).min(self.width_extent);
        let ss_y = ((uv.y * self.fsize.y) as i32)
            .max(0)
            .min(self.height_extent);
        self.texel(ss_x, ss_y)
    }

    #[inline(always)]
    pub fn sample_bilinear(&self, simd: impl Simd, uv: Vec2) -> [u8; 4] {
        if uv == Vec2::ZERO {
            return self.uv_zero_val;
        }

        let w = self.fsize.x;
        let h = self.fsize.y;

        #[inline(always)]
        fn mirror(v: f32) -> f32 {
            ((v * 0.5 + 0.5).fract() - 0.5) * 2.0
        }

        let uv = match self.options.wrap_mode {
            egui::TextureWrapMode::ClampToEdge => uv,
            egui::TextureWrapMode::Repeat => vec2(uv.x.fract(), uv.y.fract()),
            egui::TextureWrapMode::MirroredRepeat => vec2(mirror(uv.x), mirror(uv.y)),
        };

        if self.options.magnification == TextureFilter::Nearest {
            // The texel containing uv, as a GPU samples it: not the bilinear sample origin, half a texel before
            let x = ((uv.x * w).floor() as i32).max(0).min(self.width_extent);
            let y = ((uv.y * h).floor() as i32).max(0).min(self.height_extent);
            return self.texel(x, y);
        }

        let sx = uv.x * w - 0.5;
        let sy = uv.y * h - 0.5;

        let x0 = sx.floor() as i32;
        let y0 = sy.floor() as i32;
        let x1 = x0 + 1;
        let y1 = y0 + 1;

        let fx = sx - x0 as f32;
        let fy = sy - y0 as f32;

        let x0c = x0.max(0).min(self.width_extent);
        let y0c = y0.max(0).min(self.height_extent);
        let x1c = x1.max(0).min(self.width_extent);
        let y1c = y1.max(0).min(self.height_extent);

        let c00 = self.texel(x0c, y0c);

        if fx == 0.0 && fy == 0.0 {
            // if these are 0 the px at 0,0 will have full influence. Equivalent to nearest sampling.
            return c00;
        }

        let c10 = self.texel(x1c, y0c);
        let c01 = self.texel(x0c, y1c);
        let c11 = self.texel(x1c, y1c);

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
    use crate::color::swizzle_rgba_bgra;
    use egui::Color32;

    #[test]
    fn image_is_shared_in_its_own_order_and_never_modified() {
        let level = Level::baseline();
        let [red, blue, green] = [Color32::RED, Color32::BLUE, Color32::GREEN];
        for order in [ColorFieldOrder::Rgba, ColorFieldOrder::Bgra] {
            let image = Arc::new(ColorImage::filled([3, 2], red));
            let mut texture = EguiTexture::new(level, order, TextureOptions::NEAREST, &image, 0);
            let shared = matches!(order, ColorFieldOrder::Rgba);
            assert_eq!(Arc::ptr_eq(&texture.image, &image), shared);

            texture.update(level, order, [0, 1], &ColorImage::filled([2, 1], blue));
            texture.update(level, order, [0, 0], &ColorImage::filled([1, 1], green));
            texture.update(level, order, [0, 0], &ColorImage::filled([0, 0], green));
            let expected = [green, red, red, blue, blue, red].map(|c| {
                if shared {
                    c.to_array()
                } else {
                    swizzle_rgba_bgra(c.to_array())
                }
            });
            assert_eq!(texture.texels(), expected);
            assert_eq!(texture.uv_zero_val, expected[0]);
            assert!(image.pixels().iter().all(|p| *p == red));
        }
    }
}
