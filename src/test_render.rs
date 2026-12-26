use alloc::{string::String, vec, vec::Vec};
use egui::TexturesDelta;
use egui_kittest::TestRenderer;
use image::ImageBuffer;

use crate::{BufferMutRef, BufferState, DirtyRect, Renderer, as_usize};

/// How [`CpuTestRenderer`] calls the renderer and which buffer it draws in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TestRenderMode {
    /// With [`BufferState::Unknown`].
    Copy,
    /// With [`BufferState::Blend`].
    Blend,
    /// With [`BufferState::LastFrame`], in the same buffer.
    SingleBuffer,
    /// [`Renderer::prepare`] and [`Renderer::draw`] in three buffers used in turn, as a swap
    /// chain does: their rows are padded, they start with garbage and are brought up to date with the damage of the
    /// frames they missed.
    SwapChain,
}

/// The padding of the rows in [`TestRenderMode::SwapChain`].
const SWAP_CHAIN_PADDING: u32 = 7;
const SWAP_CHAIN_BUFFERS: usize = 3;

/// Draws the snapshots of [`egui_kittest`] with a [`Renderer`].
pub struct CpuTestRenderer {
    mode: TestRenderMode,
    /// Only the first one without a swap chain.
    buffers: [Vec<[u8; 4]>; SWAP_CHAIN_BUFFERS],
    counter: usize,
    /// The damage of the last frames, most recent last, for [`TestRenderMode::SwapChain`].
    damages: Vec<Vec<DirtyRect>>,
    renderer: Renderer,
}

impl CpuTestRenderer {
    /// The images are RGBA: `renderer` must use [`ColorFieldOrder::Rgba`](crate::ColorFieldOrder::Rgba).
    pub fn new(mode: TestRenderMode, renderer: Renderer) -> Self {
        Self {
            mode,
            buffers: Default::default(),
            counter: 0,
            damages: Vec::new(),
            renderer,
        }
    }
}

impl TestRenderer for CpuTestRenderer {
    fn handle_delta(&mut self, delta: &mut TexturesDelta) {
        self.renderer.apply_textures(delta);
        delta.clear();
    }

    fn render(
        &mut self,
        ctx: &egui::Context,
        output: &egui::FullOutput,
    ) -> Result<image::RgbaImage, String> {
        let width = (ctx.content_rect().width() * output.pixels_per_point).round() as u32;
        let height = (ctx.content_rect().height() * output.pixels_per_point).round() as u32;
        let len = crate::as_usize(width * height);
        let buffer_state = match self.mode {
            TestRenderMode::Copy => BufferState::Unknown,
            TestRenderMode::Blend => BufferState::Blend,
            TestRenderMode::SingleBuffer => BufferState::LastFrame,
            TestRenderMode::SwapChain => {
                return Ok(self.render_swap_chain(ctx, output, width, height));
            }
        };

        let buffer = &mut self.buffers[0];
        if buffer.len() != len || buffer_state == BufferState::Blend {
            *buffer = vec![[0; 4]; len];
        }
        let mut buffer_ref = BufferMutRef::new(buffer, width, height);
        self.renderer
            .render(&mut buffer_ref, buffer_state, ctx, &mut to_draw(output));

        Ok(ImageBuffer::<image::Rgba<u8>, Vec<_>>::from_raw(
            width,
            height,
            buffer.iter().flatten().cloned().collect::<Vec<_>>(),
        )
        .unwrap())
    }
}

/// Without the textures, already applied by `handle_delta`.
fn to_draw(output: &egui::FullOutput) -> egui::FullOutput {
    egui::FullOutput {
        shapes: output.shapes.clone(),
        pixels_per_point: output.pixels_per_point,
        ..Default::default()
    }
}

impl CpuTestRenderer {
    fn render_swap_chain(
        &mut self,
        ctx: &egui::Context,
        output: &egui::FullOutput,
        width: u32,
        height: u32,
    ) -> image::RgbaImage {
        let stride = width + SWAP_CHAIN_PADDING;
        let len = as_usize((height - 1) * stride + width);
        let index = self.counter % SWAP_CHAIN_BUFFERS;
        let buffer = &mut self.buffers[index];
        let resized = buffer.len() != len;
        if resized {
            // Not zeroed: every pixel must be drawn.
            *buffer = vec![[0x5a, 0xa5, 0x3c, 0xc3]; len];
            self.damages.clear();
        }
        self.counter += 1;
        let damage = self
            .renderer
            .prepare([width, height], ctx, &mut to_draw(output));
        // The frames since this buffer was last shown, before this one.
        let count = SWAP_CHAIN_BUFFERS - 1;
        let missed = if resized || self.damages.len() < count {
            vec![DirtyRect {
                min_x: 0,
                min_y: 0,
                max_x: width,
                max_y: height,
            }]
        } else {
            self.damages[self.damages.len() - count..].concat()
        };
        self.damages.push(damage);
        self.renderer.draw(
            &mut BufferMutRef::with_stride(buffer, width, height, stride),
            missed,
        );

        let pixels = (0..height)
            .flat_map(|y| {
                let start = as_usize(y * stride);
                buffer[start..start + as_usize(width)]
                    .iter()
                    .flatten()
                    .copied()
            })
            .collect::<Vec<_>>();
        ImageBuffer::<image::Rgba<u8>, Vec<_>>::from_raw(width, height, pixels).unwrap()
    }
}
