use alloc::{string::String, vec, vec::Vec};
use egui::TexturesDelta;
use egui_kittest::TestRenderer;
use image::ImageBuffer;

use crate::{BufferMutRef, BufferState, BufferStates, DirtyRect, EguiSoftwareRender, as_usize};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EguiSoftwareTestRenderMode {
    AlwaysBlit,
    AlwaysBlend,
    SimpleBuffering,
    DoubleBuffering,
    TripleBuffeing,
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
    buffer_states: BufferStates,
    buffer1: Vec<[u8; 4]>,
    buffer2: Vec<[u8; 4]>,
    buffer3: Vec<[u8; 4]>,
    counter: usize,
    /// The damage of the last frames, most recent last, for [`EguiSoftwareTestRenderMode::SwapChain`].
    damages: Vec<DirtyRect>,
    renderer: EguiSoftwareRender,
}

impl EguiSoftwareTestRender {
    pub fn new(mode: EguiSoftwareTestRenderMode, renderer: EguiSoftwareRender) -> Self {
        Self {
            mode,
            buffer_states: BufferStates::new(),
            buffer1: Vec::new(),
            buffer2: Vec::new(),
            buffer3: Vec::new(),
            counter: 0,
            damages: Vec::new(),
            renderer,
        }
    }
}

impl TestRenderer for EguiSoftwareTestRender {
    fn handle_delta(&mut self, delta: &mut TexturesDelta) {
        self.renderer.inner.set_textures(delta);
        self.renderer.inner.free_textures(&delta.free);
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
        if self.mode == EguiSoftwareTestRenderMode::SwapChain {
            return Ok(self.render_swap_chain(ctx, output, width, height));
        }
        let age = match self.mode {
            EguiSoftwareTestRenderMode::SimpleBuffering if self.counter >= 1 => 1,
            EguiSoftwareTestRenderMode::DoubleBuffering if self.counter >= 2 => 2,
            EguiSoftwareTestRenderMode::TripleBuffeing if self.counter >= 3 => 3,
            _ => 0,
        };
        let buffer_state = match self.mode {
            EguiSoftwareTestRenderMode::AlwaysBlit => BufferState::AlwaysBlit,
            EguiSoftwareTestRenderMode::AlwaysBlend => BufferState::AlwaysBlend,
            _ => self.buffer_states.next(age, len),
        };

        let buffer = match buffer_state {
            BufferState::AlwaysBlit
            | BufferState::AlwaysBlend
            | BufferState::Buffer1Zeroed
            | BufferState::Buffer1Incremental => &mut self.buffer1,
            BufferState::Buffer2Zeroed | BufferState::Buffer2Incremental => &mut self.buffer2,
            BufferState::Buffer3Zeroed | BufferState::Buffer3Incremental => &mut self.buffer3,
        };
        if buffer.len() != len {
            assert!(buffer_state.is_new_zeroed());
            *buffer = vec![[0u8; 4]; len];
        } else if buffer_state.is_new_zeroed() {
            buffer.fill(Default::default());
        }
        let mut buffer_ref = BufferMutRef::new(buffer, width, height);
        self.counter += 1;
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
        let buffer = match index {
            0 => &mut self.buffer1,
            1 => &mut self.buffer2,
            _ => &mut self.buffer3,
        };
        let resized = buffer.len() != len;
        if resized {
            // Not zeroed: every pixel must be drawn.
            *buffer = vec![[0x5a, 0xa5, 0x3c, 0xc3]; len];
            self.damages.clear();
        }
        let buffer_state = if self.counter == 0 || resized {
            BufferState::Buffer1Zeroed
        } else {
            BufferState::Buffer1Incremental
        };
        self.counter += 1;
        let damage = self.renderer.prepare(
            width,
            height,
            buffer_state,
            ctx,
            output.shapes.clone(),
            // Already applied by handle_delta
            &mut TexturesDelta::default(),
            output.pixels_per_point,
        );
        let full = DirtyRect {
            min_x: 0,
            min_y: 0,
            max_x: width,
            max_y: height,
        };
        // The frames this buffer missed since it was last shown.
        let missed = SWAP_CHAIN_BUFFERS - 1;
        let redraw = if resized || self.damages.len() < missed {
            full
        } else {
            self.damages[self.damages.len() - missed..]
                .iter()
                .filter(|d| !d.is_empty())
                .fold(damage, |redraw, d| {
                    if redraw.is_empty() {
                        *d
                    } else {
                        redraw.union(*d)
                    }
                })
        };
        self.damages.push(damage);
        self.renderer.draw(
            &mut BufferMutRef::with_stride(buffer, width, height, stride),
            redraw,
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
