use egui::Vec2;
use fearless_simd::Simd;

use crate::{
    BufferMutRef, as_usize,
    color::{
        egui_blend_u8_slice_simd, egui_blend_u8_slice_swizzled_simd,
        egui_blend_u8_slice_tinted_simd,
    },
    egui_texture::EguiTexture,
};

/// Drawn by columns of this width, for the buffers to be on the stack. Narrower ones are slower when shrinking large
/// images, clearing the buffers of wider ones when drawing icons.
const WIDTH: usize = 256;

/// Draws the scaled texture over `min..max`, neither rotated nor flipped, `uv_at` a pixel only depends on its `x` for the
/// u, and its `y` for the v.
///
/// As [`EguiTexture::sample_bilinear`] of each pixel, within a level per channel, as the weights are rounded: to 8 bits
/// in x, as most GPUs do. The pixels of a column share the same texels and weights in x, and those of a row in y. So a
/// row of the texture is scaled in x once for all the pixels between it and the next ones, then two of these are mixed.
#[inline(always)]
pub fn draw_scaled(
    simd: impl Simd,
    buffer: &mut BufferMutRef,
    texture: &EguiTexture,
    [min_x, min_y]: [u32; 2],
    [max_x, max_y]: [u32; 2],
    uv_at: impl Fn(u32, u32) -> Vec2,
    tint: [u8; 4],
) {
    let texels = texture.texels();
    let row = |y: usize| &texels[y * texture.width..][..texture.width];
    let nearest = texture.is_nearest();

    let mut columns = [[0; 2]; WIDTH];
    let mut weights = [[0; 4]; WIDTH];
    let mut unscaled = [[[0; 4]; WIDTH]; 2];
    let mut scaled = [[[0; 4]; WIDTH]; 2];
    let mut pixels = [[0; 4]; WIDTH];

    for start_x in (min_x..max_x).step_by(WIDTH) {
        let end_x = max_x.min(start_x + WIDTH as u32);
        let len = as_usize(end_x - start_x);
        let (columns, weights) = (&mut columns[..len], &mut weights[..len]);
        let pixels = &mut pixels[..len];

        for ((column, weight), x) in columns.iter_mut().zip(&mut *weights).zip(start_x..) {
            let (x0, x1, fx) = texture.texels_x(uv_at(x, min_y).x);
            *column = [x0, x1];
            // More than 1 for a u too large for an i32
            *weight = [(fx.min(1.0) * 256.0 + 0.5) as u16; 4];
        }

        // The rows of the texture in `scaled`
        let mut scaled_rows = [usize::MAX; 2];
        for y in min_y..max_y {
            let (y0, y1, fy) = texture.texels_y(uv_at(min_x, y).y);
            if nearest {
                let row = row(y0);
                for (pixel, [x, _]) in pixels.iter_mut().zip(&*columns) {
                    *pixel = row[*x];
                }
            } else {
                if scaled_rows[0] != y0 && scaled_rows[1] == y0 {
                    scaled.swap(0, 1);
                    scaled_rows.swap(0, 1);
                }
                for (i, y) in [y0, y1].into_iter().enumerate() {
                    if scaled_rows[i] != y {
                        scale_row(
                            row(y),
                            columns,
                            weights,
                            &mut unscaled,
                            &mut scaled[i][..len],
                        );
                        scaled_rows[i] = y;
                    }
                }
                mix_rows(&scaled[0][..len], &scaled[1][..len], fy, pixels);
            }
            let dst = buffer.get_mut_span(start_x, end_x, y);
            blend_texels(simd, texture, pixels, tint, dst);
        }
    }
}

/// Mixes the two texels of each column, `* 256`
#[inline(always)]
fn scale_row(
    row: &[[u8; 4]],
    columns: &[[usize; 2]],
    weights: &[[u16; 4]],
    [left, right]: &mut [[[u8; 4]; WIDTH]; 2],
    scaled: &mut [[u16; 4]],
) {
    // Read first, for LLVM to vectorize the math
    for ((left, right), [x0, x1]) in left.iter_mut().zip(&mut *right).zip(columns) {
        *left = row[*x0];
        *right = row[*x1];
    }
    let texels = left.as_flattened().iter().zip(right.as_flattened());
    let scaled = scaled.as_flattened_mut().iter_mut();
    for ((scaled, weight), (left, right)) in scaled.zip(weights.as_flattened()).zip(texels) {
        // At most 255 * 256
        *scaled = u16::from(*left) * (256 - weight) + u16::from(*right) * weight;
    }
}

/// Mixes two rows of [`scale_row`]
#[inline(always)]
fn mix_rows(top: &[[u16; 4]], bottom: &[[u16; 4]], fy: f32, pixels: &mut [[u8; 4]]) {
    // Their sum isn't 65536, that a u16 can't hold: this takes about a hundredth of a level, lost when rounding
    let bottom_weight = (fy * 65535.0 + 0.5) as u16;
    let top_weight = u16::MAX - bottom_weight;
    // A pmulhuw on x86
    let mul_high = |a: u16, b: u16| ((u32::from(a) * u32::from(b)) >> 16) as u16;
    let rows = top.as_flattened().iter().zip(bottom.as_flattened());
    for (pixel, (top, bottom)) in pixels.as_flattened_mut().iter_mut().zip(rows) {
        let sum = mul_high(*top, top_weight) + mul_high(*bottom, bottom_weight);
        *pixel = ((sum + 128) >> 8) as u8;
    }
}

/// Draws a row of texels of the texture, in its order
#[inline(always)]
pub fn blend_texels(
    simd: impl Simd,
    texture: &EguiTexture,
    texels: &[[u8; 4]],
    tint: [u8; 4],
    dst: &mut [[u8; 4]],
) {
    // unorm_mult(t, 255) == t, and images are often drawn with a white tint
    let tint = (tint != [255; 4]).then_some(tint);
    match tint {
        _ if texture.swizzle => egui_blend_u8_slice_swizzled_simd(simd, texels, tint, dst),
        Some(tint) => egui_blend_u8_slice_tinted_simd(simd, texels, tint, dst),
        None => egui_blend_u8_slice_simd(simd, texels, dst),
    }
}

#[cfg(test)]
mod tests {
    use alloc::{sync::Arc, vec, vec::Vec};
    use egui::{Color32, ColorImage, TextureFilter, TextureOptions, TextureWrapMode, vec2};

    use super::*;
    use crate::ColorFieldOrder;

    #[test]
    fn scaled_as_each_pixel_sampled() {
        let mut seed = 0x1234_5678_u32;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let level = crate::simd_level();
        for i in 0..400 {
            let size = [random() as usize % 40 + 1, random() as usize % 40 + 1];
            let uniform = i % 8 == 0;
            let color = Color32::from_rgba_premultiplied(255, 1, 128, 255);
            let pixels = (0..size[0] * size[1]).map(|_| {
                let [r, g, b, _] = random().to_le_bytes();
                if uniform {
                    color
                } else {
                    Color32::from_rgb(r, g, b)
                }
            });
            let image = Arc::new(ColorImage::new(size, pixels.collect()));
            let filter = [TextureFilter::Linear, TextureFilter::Nearest][i / 2 % 2];
            let options = TextureOptions {
                magnification: filter,
                minification: filter,
                wrap_mode: [
                    TextureWrapMode::ClampToEdge,
                    TextureWrapMode::Repeat,
                    TextureWrapMode::MirroredRepeat,
                ][i % 3],
                ..Default::default()
            };
            let order = [ColorFieldOrder::Rgba, ColorFieldOrder::Bgra][i / 4 % 2];
            let texture = EguiTexture::new(level, order, options, &image, false, 0);

            let (width, height) = (random() % 600 + 1, random() % 40 + 1);
            let mut float = || random() as f32 / u32::MAX as f32;
            let uv_min = vec2(float() - 0.5, float() - 0.5);
            let uv_step = vec2(float() * 2.0 / width as f32, float() * 2.0 / height as f32);
            let uv_at = |x: u32, y: u32| uv_min + uv_step * vec2(x as f32 + 0.5, y as f32 + 0.5);

            let mut drawn = vec![[0; 4]; as_usize(width * height)];
            let mut sampled = Vec::new();
            fearless_simd::dispatch!(level, simd => {
                let mut buffer = BufferMutRef::new(&mut drawn, width, height);
                draw_scaled(simd, &mut buffer, &texture, [0, 0], [width, height], uv_at, [255; 4]);
                for y in 0..height {
                    sampled.extend((0..width).map(|x| texture.sample_bilinear(simd, uv_at(x, y))));
                }
            });
            let max_diff = (drawn.as_flattened().iter())
                .zip(sampled.as_flattened())
                .map(|(a, b)| a.abs_diff(*b))
                .max();
            let exact = uniform || filter == TextureFilter::Nearest;
            let allowed = Some(u8::from(!exact));
            assert!(
                max_diff <= allowed,
                "{max_diff:?} {i} {size:?} {width}x{height}"
            );
        }
    }

    #[test]
    fn uvs_out_of_range() {
        let level = crate::simd_level();
        let options = TextureOptions::default();
        let image = Arc::new(ColorImage::filled([4, 4], Color32::RED));
        let texture = EguiTexture::new(level, ColorFieldOrder::Rgba, options, &image, false, 0);
        for uv in [1e20, -1e20, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            let mut drawn = [[0; 4]; 4];
            let mut buffer = BufferMutRef::new(&mut drawn, 2, 2);
            let uv_at = |_, _| Vec2::splat(uv);
            fearless_simd::dispatch!(level, simd => {
                draw_scaled(simd, &mut buffer, &texture, [0, 0], [2, 2], uv_at, [255; 4]);
            });
            assert_eq!(drawn, [Color32::RED.to_array(); 4], "{uv}");
        }
    }
}
