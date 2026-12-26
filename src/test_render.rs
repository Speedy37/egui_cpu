use alloc::{string::String, vec, vec::Vec};
use egui::TexturesDelta;
use egui_kittest::TestRenderer;
use image::ImageBuffer;

use crate::{BufferMutRef, BufferState, DirtyRect, EguiSoftwareRender, as_usize};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EguiSoftwareTestRenderMode {
    /// With [`BufferState::Unknown`].
    Copy,
    /// With [`BufferState::Blend`].
    Blend,
    /// With [`BufferState::LastFrame`], in the same buffer.
    SingleBuffer,
    /// [`EguiSoftwareRender::prepare`] and [`EguiSoftwareRender::draw`] in three buffers used in turn, as a swap
    /// chain does: their rows are padded, they start with garbage and are brought up to date with the damage of the
    /// frames they missed.
    SwapChain,
}

/// The padding of the rows in [`EguiSoftwareTestRenderMode::SwapChain`].
const SWAP_CHAIN_PADDING: u32 = 7;
const SWAP_CHAIN_BUFFERS: usize = 3;

pub struct EguiSoftwareTestRender {
    mode: EguiSoftwareTestRenderMode,
    /// Only the first one without a swap chain.
    buffers: [Vec<[u8; 4]>; SWAP_CHAIN_BUFFERS],
    counter: usize,
    /// The damage of the last frames, most recent last, for [`EguiSoftwareTestRenderMode::SwapChain`].
    damages: Vec<DirtyRect>,
    renderer: EguiSoftwareRender,
}

impl EguiSoftwareTestRender {
    pub fn new(mode: EguiSoftwareTestRenderMode, renderer: EguiSoftwareRender) -> Self {
        Self {
            mode,
            buffers: Default::default(),
            counter: 0,
            damages: Vec::new(),
            renderer,
        }
    }
}

impl TestRenderer for EguiSoftwareTestRender {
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
            EguiSoftwareTestRenderMode::Copy => BufferState::Unknown,
            EguiSoftwareTestRenderMode::Blend => BufferState::Blend,
            EguiSoftwareTestRenderMode::SingleBuffer => BufferState::LastFrame,
            EguiSoftwareTestRenderMode::SwapChain => {
                return Ok(self.render_swap_chain(ctx, output, width, height));
            }
        };

        let buffer = &mut self.buffers[0];
        if buffer.len() != len || buffer_state == BufferState::Blend {
            *buffer = vec![[0; 4]; len];
        }
        let mut buffer_ref = BufferMutRef::new(buffer, width, height);
        self.renderer.render(
            &mut buffer_ref,
            buffer_state,
            ctx,
            output.shapes.clone(),
            // Already applied by handle_delta
            &mut TexturesDelta::default(),
            output.pixels_per_point,
        );

        Ok(ImageBuffer::<image::Rgba<u8>, Vec<_>>::from_raw(
            width,
            height,
            buffer.iter().flatten().cloned().collect::<Vec<_>>(),
        )
        .unwrap())
    }
}

impl EguiSoftwareTestRender {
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
        let damage = self.renderer.prepare(
            width,
            height,
            ctx,
            output.shapes.clone(),
            // Already applied by handle_delta
            &mut TexturesDelta::default(),
            output.pixels_per_point,
        );
        // The frames since this buffer was last shown, before this one.
        let count = SWAP_CHAIN_BUFFERS - 1;
        let missed = if resized || self.damages.len() < count {
            DirtyRect {
                min_x: 0,
                min_y: 0,
                max_x: width,
                max_y: height,
            }
        } else {
            self.damages[self.damages.len() - count..]
                .iter()
                .copied()
                .filter(|d| !d.is_empty())
                .reduce(|a, b| a.union(b))
                .unwrap_or(DirtyRect::new_empty())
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
