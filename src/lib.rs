//! CPU software render backend for egui
//!
//! ## Basic example usage:
//! ```rust
//!use egui_software_backend::{BufferMutRef, BufferState, ColorFieldOrder, EguiSoftwareRender};
//!let buffer = &mut vec![[0u8; 4]; 512 * 512];
//!let mut buffer_ref = BufferMutRef::new(buffer, 512, 512);
//!let ctx = egui::Context::default();
//!let mut demo = egui_demo_lib::DemoWindows::default();
//!let mut sw_render = EguiSoftwareRender::new(ColorFieldOrder::Bgra);
//!
//!let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
//!    demo.ui(ui);
//!});
//!
//!sw_render.render(
//!    &mut buffer_ref,
//!    BufferState::AlwaysBlit,
//!    &ctx,
//!    out.shapes,
//!    &mut out.textures_delta,
//!    out.pixels_per_point,
//!);
//!```
//!
//! ## Usage with optional winit backend:
//! ```rust
//!#[cfg(all(feature = "std", feature = "winit"))]
//!mod example {
//!    use egui::vec2;
//!    use egui_software_backend::{SoftwareBackend, SoftwareBackendAppConfiguration};
//!
//!    struct EguiApp {}
//!
//!    impl EguiApp {
//!        fn new(context: egui::Context) -> Self {
//!            egui_extras::install_image_loaders(&context);
//!            EguiApp {}
//!        }
//!    }
//!
//!    impl egui_software_backend::App for EguiApp {
//!        fn update(&mut self, ctx: &egui::Context, _backend: &mut SoftwareBackend) {
//!            ctx.root_ui(|ui| {
//!                ui.label("Hello World!");
//!            });
//!        }
//!    }
//!
//!    fn main() {
//!        let settings = SoftwareBackendAppConfiguration::new()
//!            .inner_size(Some(vec2(500.0, 300.0)))
//!            .title(Some("Simple example".to_string()));
//!
//!        egui_software_backend::run_app_with_software_backend(settings, EguiApp::new)
//!            //Can fail if winit fails to create the window
//!            .expect("Failed to run app")
//!    }
//!}
//!```
//!
//! Performance will be very poor without compiler optimizations. Run in release or use (Cargo.toml):
//!```toml
//!# Enable high optimizations for dependencies
//![profile.dev.package."*"]
//!opt-level = 3
//!```
//!

#![allow(clippy::needless_doctest_main)]
#![no_std]
extern crate alloc;

#[cfg(feature = "std")]
extern crate std;

use core::ops::Range;
#[cfg(feature = "raster_stats")]
use std::sync::Arc;

use alloc::{borrow::Cow, vec::Vec};

use ahash::HashMap;
use egui::Vec2;

#[cfg(feature = "raster_stats")]
use crate::stats::RenderStats;
use fearless_simd::Level;

use crate::{
    color::{egui_blend_u8_slice_simd, swizzle_rgba_bgra},
    egui_texture::EguiTexture,
    hash::Hash64,
    job::{JobItem, PaintJob},
    render::draw_paint_job,
};

pub(crate) mod color;
pub(crate) mod dirty_rect;
pub(crate) mod egui_texture;
pub(crate) mod hash;
pub(crate) mod job;
pub(crate) mod math;
pub(crate) mod raster;
pub(crate) mod render;
#[cfg(feature = "raster_stats")]
pub mod stats;
#[cfg(feature = "test_render")]
pub mod test_render;
mod tiles;
#[cfg(feature = "vello_cpu")]
mod vello;

#[cfg(feature = "winit")]
mod winit;

#[cfg(feature = "research")]
pub use color::research;
pub use dirty_rect::DirtyRect;

#[cfg(feature = "winit")]
pub use winit::{
    App, SoftwareBackend, SoftwareBackendAppConfiguration, run_app_with_software_backend,
};

const TILE_SIZE: u32 = 64;

#[derive(Copy, Clone, Default)]
pub enum ColorFieldOrder {
    #[default]
    Rgba,
    Bgra,
}

/// Caching mode for the renderer
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SoftwareRenderCaching {
    /// Redraw the tiles whose content changed
    ///
    /// This is the default mode.
    ///
    /// # Algorithm
    /// * Hash the shapes, in the tiles they touch
    /// * Merge the tiles whose hash changed in rects
    /// * Render the shapes intersecting each rect
    Tiles,
    /// No cache, always redraw the whole frame (slow, for testing mostly)
    Direct,
    /// Experimental: no cache, the whole frame rasterized by [`vello_cpu`] at every frame.
    ///
    /// The shapes are vello paths, anti-aliased by vello instead of egui's feathering. The texts and meshes are
    /// tessellated by egui without feathering, each quad or triangle filled with its texture and the mean of its
    /// vertex colors. [`BufferState::AlwaysBlend`] clears the buffer instead of blending over it.
    #[cfg(feature = "vello_cpu")]
    VelloCpu,
}

struct EguiSoftwareRenderInner {
    textures: HashMap<egui::TextureId, EguiTexture>,
    /// The last [`EguiTexture::version`] given
    last_texture_version: u64,
    output_field_order: ColorFieldOrder,
    convert_tris_to_rects: bool,
    allow_raster_opt: bool,

    caching: SoftwareRenderCaching,
    simd_level: Level,
    #[cfg(feature = "raster_stats")]
    stats: Arc<RenderStats>,
}

/// Manage single, double and triple buffering buffer states
pub struct BufferStates {
    /// last frame
    frame_1: (BufferState, usize),
    /// last frame before that (for backends using double buffering).
    frame_2: (BufferState, usize),
    /// last frame before before that (for backends using triple buffering).
    frame_3: (BufferState, usize),
}

impl Default for BufferStates {
    fn default() -> Self {
        Self::new()
    }
}

impl BufferStates {
    pub const fn new() -> Self {
        Self {
            frame_1: (BufferState::Buffer1Zeroed, 0),
            frame_2: (BufferState::Buffer2Zeroed, 0),
            frame_3: (BufferState::Buffer3Zeroed, 0),
        }
    }

    /// Get the next buffer state
    ///
    /// * `age` is the number of frames ago this buffer was last presented (up to 3).
    ///   So if the value is 1, it is the same as the last frame,
    ///   and if it is 2, it is the same as the frame before that (for backends using double buffering),
    ///   and if it is 3, it is the same as the frame before before that (for backends using triple buffering),
    ///   If the value is 0, it is a new buffer.
    ///
    /// * `len` is the buffer size, if it differs the content will be marked as zeroed
    ///
    /// It's your responsability to ensure the provided buffer to `render` is zeroed if this returns
    /// a zeroed variant!
    pub fn next(&mut self, age: u8, buffer_len: usize) -> BufferState {
        if cfg!(any(target_os = "macos", target_os = "android")) {
            return BufferState::AlwaysBlit;
        }
        if age == 1 {
            // will present last frame
        } else if age == 2 {
            // will present last frame before that
            // promote last frame before that to presenting one
            core::mem::swap(&mut self.frame_1, &mut self.frame_2);
        } else {
            // will present last frame before before that
            // promote last frame before before that to presenting one
            core::mem::swap(&mut self.frame_1, &mut self.frame_3);
            // promote last frame before that to last frame
            core::mem::swap(&mut self.frame_2, &mut self.frame_3);
        }
        let (ret, len_1) = self.frame_1;
        self.frame_1 = (ret.to_incremental(), buffer_len);
        if age == 0 || buffer_len != len_1 {
            ret.to_new_zeroed()
        } else {
            ret
        }
    }
}

/// Decribe the state of the provided buffer before rendering
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferState {
    /// The provided buffer will always be a new buffer with unspecified contents.
    /// The rendered will do single buffering internally and __blit__ (ie. memcpy) the cached content
    /// to the provided buffer.
    AlwaysBlit,

    /// The provided buffer will always be a new buffer with unspecified contents.
    /// The rendered will do single buffering internally and __blend__ the cached content
    /// to the provided buffer.
    AlwaysBlend,

    /// A new Buffer identified as #1, filled with zeroes
    Buffer1Zeroed,
    /// Buffer identified as #1 that can be updated with changes since last render
    Buffer1Incremental,

    /// A new Buffer identified as #1, filled with zeroes
    Buffer2Zeroed,
    /// Buffer identified as #1 that can be updated with changes since last render
    Buffer2Incremental,

    /// A new Buffer identified as #1, filled with zeroes
    Buffer3Zeroed,
    /// Buffer identified as #1 that can be updated with changes since last render
    Buffer3Incremental,
}

impl BufferState {
    #[inline]
    pub const fn is_new_zeroed(self) -> bool {
        match self {
            BufferState::AlwaysBlit
            | BufferState::AlwaysBlend
            | BufferState::Buffer1Zeroed
            | BufferState::Buffer2Zeroed
            | BufferState::Buffer3Zeroed => true,
            BufferState::Buffer1Incremental
            | BufferState::Buffer2Incremental
            | BufferState::Buffer3Incremental => false,
        }
    }

    pub fn to_incremental(self) -> Self {
        match self {
            Self::AlwaysBlit => Self::AlwaysBlit,
            Self::AlwaysBlend => Self::AlwaysBlend,
            Self::Buffer1Zeroed | Self::Buffer1Incremental => Self::Buffer1Incremental,
            Self::Buffer2Zeroed | Self::Buffer2Incremental => Self::Buffer2Incremental,
            Self::Buffer3Zeroed | Self::Buffer3Incremental => Self::Buffer3Incremental,
        }
    }

    pub fn to_new_zeroed(self) -> Self {
        match self {
            Self::AlwaysBlit => Self::AlwaysBlit,
            Self::AlwaysBlend => Self::AlwaysBlend,
            Self::Buffer1Zeroed | Self::Buffer1Incremental => Self::Buffer1Zeroed,
            Self::Buffer2Zeroed | Self::Buffer2Incremental => Self::Buffer2Zeroed,
            Self::Buffer3Zeroed | Self::Buffer3Incremental => Self::Buffer3Zeroed,
        }
    }
}

/// Software render backend for egui.
pub struct EguiSoftwareRender {
    /// State of [`SoftwareRenderCaching::Tiles`]
    tiles: tiles::TileRender,
    /// Internal single buffering for [`BufferState::AlwaysBlit`] or [`BufferState::AlwaysBlend`]
    canvas: Vec<[u8; 4]>,
    /// The size of `canvas`, `None` when it isn't the last frame drawn: the next one redraws all of it.
    canvas_size: Option<[u32; 2]>,
    /// The paint jobs of [`SoftwareRenderCaching::Direct`], between `prepare` and `draw`.
    direct_jobs: Vec<PaintJob>,
    prepared: Option<Prepared>,
    #[cfg(feature = "vello_cpu")]
    vello: Option<vello::VelloRender>,
    /// The frame of [`SoftwareRenderCaching::VelloCpu`], between `prepare` and `draw`.
    #[cfg(feature = "vello_cpu")]
    vello_frame: Option<(egui::Context, Vec<egui::epaint::ClippedShape>)>,
    inner: EguiSoftwareRenderInner,
}

impl EguiSoftwareRender {
    /// # Arguments
    /// * `output_field_order` - egui textures and vertex colors will be swizzled before rendering to match the desired
    ///   output buffer order.
    pub fn new(output_field_order: ColorFieldOrder) -> Self {
        EguiSoftwareRender {
            tiles: Default::default(),
            canvas: Vec::new(),
            canvas_size: None,
            direct_jobs: Vec::new(),
            prepared: None,
            #[cfg(feature = "vello_cpu")]
            vello: None,
            #[cfg(feature = "vello_cpu")]
            vello_frame: None,
            inner: EguiSoftwareRenderInner {
                textures: Default::default(),
                last_texture_version: 0,
                output_field_order,
                convert_tris_to_rects: true,
                allow_raster_opt: true,
                caching: SoftwareRenderCaching::Tiles,
                simd_level: simd_level(),
                #[cfg(feature = "raster_stats")]
                stats: Default::default(),
            },
        }
    }

    /// If true: attempts to optimize by converting suitable triangle pairs into rectangles for faster rendering.
    ///   Things *should* look the same with this set to `true` while rendering faster.
    pub fn with_convert_tris_to_rects(mut self, set: bool) -> Self {
        self.inner.convert_tris_to_rects = set;
        self
    }

    /// If false: Rasterize everything with triangles, always calculate vertex colors, uvs, use bilinear
    ///   everywhere, etc... Things *should* look the same with this set to `true` while rendering faster.
    pub fn with_allow_raster_opt(mut self, set: bool) -> Self {
        self.inner.allow_raster_opt = set;
        self
    }

    /// What is kept from a frame to the next, to draw only what changed. Default is [`SoftwareRenderCaching::Tiles`].
    pub fn with_caching(mut self, set: SoftwareRenderCaching) -> Self {
        self.inner.caching = set;
        self
    }

    #[cfg(feature = "raster_stats")]
    pub(crate) fn stats(&self) -> Arc<RenderStats> {
        self.inner.stats.clone()
    }

    #[cfg(feature = "raster_stats")]
    pub fn display_stats(&self, ui: &mut egui::Ui) {
        self.inner.stats.render(ui);
    }

    /// Get the caching mode of the renderer
    pub fn caching(&self) -> SoftwareRenderCaching {
        self.inner.caching
    }

    /// Change the caching mode of the renderer
    pub fn set_caching(&mut self, caching: SoftwareRenderCaching) {
        if self.inner.caching == caching {
            return;
        }
        self.inner.caching = caching;
        self.clear_cache();
    }

    /// Clear cache and reclaim memory
    ///
    /// This will cause the next render to redraw everything
    pub fn clear_cache(&mut self) {
        self.tiles = Default::default();
        self.canvas = Vec::new();
        self.canvas_size = None;
    }

    /// Renders the given paint jobs to buffer_ref. Alternatively, when using caching
    /// EguiSoftwareRender::render_to_canvas() and subsequently EguiSoftwareRender::blit_canvas_to_buffer() can be run
    /// separately so that the primary rendering in render_to_canvas() can happen without a lock on the frame buffer.
    ///
    ///
    /// # Arguments
    /// * `buffer_ref` - Buffer to render into.
    /// * `buffer_state` - Tell the render whats the current content of `buffer_ref`
    /// * `ctx` - The context that painted `shapes`, for its tessellation options and font atlas.
    /// * `shapes` - The shapes painted by egui, `FullOutput::shapes`.
    /// * `textures_delta` - The change in egui textures since last frame. Cleared once applied, as egui requires
    ///   before dropping it.
    /// * `pixels_per_point` - The number of physical pixels for each logical point.
    ///
    /// # Returns
    /// The smallest rect containing all updated pixels
    ///
    /// # Panics
    /// * `buffer_ref` width or height non positive
    /// * `pixels_per_point` non positive
    /// * `buffer_ref` width or height must match `cached_size()` if `!redraw_everything_this_frame`
    pub fn render(
        &mut self,
        buffer_ref: &mut BufferMutRef,
        buffer_state: BufferState,
        ctx: &egui::Context,
        shapes: Vec<egui::epaint::ClippedShape>,
        textures_delta: &mut egui::TexturesDelta,
        pixels_per_point: f32,
    ) -> DirtyRect {
        #[cfg(feature = "vello_cpu")]
        if self.inner.caching == SoftwareRenderCaching::VelloCpu {
            let (width, height) = (buffer_ref.width, buffer_ref.height);
            let damage = self.prepare(
                width,
                height,
                BufferState::Buffer1Zeroed,
                ctx,
                shapes,
                textures_delta,
                pixels_per_point,
            );
            self.draw_impl(buffer_ref, damage, false);
            return damage;
        }
        let paint_jobs = self.inner.tessellate(ctx, shapes, pixels_per_point);
        let dirty_rect = self.render_impl(
            buffer_ref,
            buffer_state,
            paint_jobs,
            textures_delta,
            pixels_per_point,
        );
        textures_delta.clear();
        dirty_rect
    }

    fn render_impl(
        &mut self,
        buffer_ref: &mut BufferMutRef,
        buffer_state: BufferState,
        paint_jobs: Vec<PaintJob>,
        textures_delta: &egui::TexturesDelta,
        pixels_per_point: f32,
    ) -> DirtyRect {
        let use_internal_buffer = matches!(
            buffer_state,
            BufferState::AlwaysBlend | BufferState::AlwaysBlit
        );
        // Taken: the canvas isn't the last frame anymore if this one is drawn in `buffer_ref`
        let canvas_size = self.canvas_size.take();
        // The state of the buffer drawn in: the internal canvas keeps the last frame
        let mut render_state = buffer_state;
        let mut internal_canvas = use_internal_buffer.then(|| {
            let size = [buffer_ref.width, buffer_ref.height];
            let mut canvas = core::mem::take(&mut self.canvas);
            //^ take the canvas so we can satisfy borrow checker without another struct
            if canvas_size == Some(size) {
                render_state = BufferState::Buffer1Incremental;
            } else {
                render_state = BufferState::Buffer1Zeroed;
                canvas.clear();
                canvas.resize(as_usize(size[0] * size[1]), [0; 4]);
                // ^ data is now cleared in a single memset call
            }
            canvas
        });
        let render_data = match &mut internal_canvas {
            Some(canvas) => canvas,
            None => &mut *buffer_ref.data,
        };
        let render_buffer = &mut BufferMutRef {
            data: render_data,
            // The internal canvas has no padding.
            stride: if use_internal_buffer {
                buffer_ref.width
            } else {
                buffer_ref.stride
            },
            ..*buffer_ref
        };

        let mut dirty_rect = self.prepare_impl(
            render_buffer.width,
            render_buffer.height,
            render_state,
            paint_jobs,
            textures_delta,
            pixels_per_point,
        );
        self.draw_impl(render_buffer, dirty_rect, render_state.is_new_zeroed());

        if let Some(canvas) = internal_canvas {
            let width = as_usize(buffer_ref.width);
            let stride = as_usize(buffer_ref.stride);
            for (y, src) in canvas.chunks_exact(width).enumerate() {
                let dst = &mut buffer_ref.data[y * stride..y * stride + width];
                match buffer_state {
                    BufferState::AlwaysBlit => {
                        // memcpy
                        dst.copy_from_slice(src);
                    }
                    BufferState::AlwaysBlend => {
                        fearless_simd::dispatch!(self.inner.simd_level, simd => egui_blend_u8_slice_simd(
                            simd, src, dst
                        ));
                    }
                    _ => unreachable!(),
                }
            }

            self.canvas = canvas;
            //^ give the canvas back
            self.canvas_size = Some([buffer_ref.width, buffer_ref.height]);
            // All of `buffer_ref` is written, not only what changed in the canvas
            dirty_rect = DirtyRect {
                min_x: 0,
                min_y: 0,
                max_x: buffer_ref.width,
                max_y: buffer_ref.height,
            };
        }

        dirty_rect
    }

    /// The first half of [`EguiSoftwareRender::render`], for a buffer that can only be obtained once its damage is
    /// known: it updates the cache, and returns the rect of the pixels that changed since the previous frame.
    ///
    /// [`EguiSoftwareRender::draw`] then draws the frame.
    ///
    /// # Arguments
    /// * `width`, `height` - The size of the buffer that will be drawn.
    /// * `buffer_state` - A `Buffer*` state: a `Buffer*Zeroed` one redraws everything, after a resize for example.
    /// * see [`EguiSoftwareRender::render`] for the others.
    ///
    /// # Panics
    /// * `buffer_state` is [`BufferState::AlwaysBlit`] or [`BufferState::AlwaysBlend`]
    /// * `width`, `height` or `pixels_per_point` non positive
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        width: u32,
        height: u32,
        buffer_state: BufferState,
        ctx: &egui::Context,
        shapes: Vec<egui::epaint::ClippedShape>,
        textures_delta: &mut egui::TexturesDelta,
        pixels_per_point: f32,
    ) -> DirtyRect {
        assert!(
            !matches!(
                buffer_state,
                BufferState::AlwaysBlit | BufferState::AlwaysBlend
            ),
            "prepare draws in the given buffer, without the internal one"
        );
        self.canvas_size = None;
        #[cfg(feature = "vello_cpu")]
        if self.inner.caching == SoftwareRenderCaching::VelloCpu {
            let order = self.inner.output_field_order;
            self.vello
                .get_or_insert_with(|| vello::VelloRender::new(order))
                .set_textures(textures_delta);
            self.vello_frame = Some((ctx.clone(), shapes));
            let damage = self.prepare_impl(
                width,
                height,
                buffer_state,
                Vec::new(),
                textures_delta,
                pixels_per_point,
            );
            textures_delta.clear();
            return damage;
        }
        let paint_jobs = self.inner.tessellate(ctx, shapes, pixels_per_point);
        let dirty_rect = self.prepare_impl(
            width,
            height,
            buffer_state,
            paint_jobs,
            textures_delta,
            pixels_per_point,
        );
        textures_delta.clear();
        dirty_rect
    }

    /// The second half of [`EguiSoftwareRender::render`]: clears and draws the pixels of `redraw` in `buffer_ref`, the
    /// pixels outside of it being those of the previous frame.
    ///
    /// `redraw` contains the rect returned by [`EguiSoftwareRender::prepare`], and is larger for a buffer that missed
    /// the changes of the frames before (a swap chain buffer older than the last frame).
    ///
    /// # Panics
    /// * [`EguiSoftwareRender::prepare`] was not called before
    /// * `buffer_ref` is not of the size given to [`EguiSoftwareRender::prepare`]
    pub fn draw(&mut self, buffer_ref: &mut BufferMutRef, redraw: DirtyRect) {
        let prepared = self.prepared.as_ref().expect("prepare before draw");
        let canvas = prepared.canvas;
        let redraw = redraw
            .intersection(canvas)
            .unwrap_or(DirtyRect::new_empty());
        // The others redraw everything.
        if self.inner.caching == SoftwareRenderCaching::Tiles && redraw != prepared.damage {
            self.tiles.extend_dirty(redraw);
        }
        self.draw_impl(buffer_ref, redraw, false);
    }

    fn prepare_impl(
        &mut self,
        width: u32,
        height: u32,
        buffer_state: BufferState,
        paint_jobs: Vec<PaintJob>,
        textures_delta: &egui::TexturesDelta,
        pixels_per_point: f32,
    ) -> DirtyRect {
        #[cfg(feature = "raster_stats")]
        {
            self.inner.stats = Default::default();
        }
        // A frame prepared but not drawn, having no damage.
        if let Some(prepared) = self.prepared.take() {
            self.free_textures(&prepared.freed_textures);
        }
        assert!(width > 0);
        assert!(height > 0);
        assert!(pixels_per_point > 0.0);

        let canvas = DirtyRect {
            min_x: 0,
            min_y: 0,
            max_x: width,
            max_y: height,
        };
        // TODO: need to deal with user textures. Either make the fields of EguiUserTextures pub or need to come up with a replacement.
        #[cfg(feature = "vello_cpu")]
        let vello = self.inner.caching == SoftwareRenderCaching::VelloCpu;
        #[cfg(not(feature = "vello_cpu"))]
        let vello = false;
        // vello keeps its own textures.
        if !vello {
            self.inner.set_textures(textures_delta);
        }

        let damage = match self.inner.caching {
            // Its textures are set by `prepare`, it draws everything.
            #[cfg(feature = "vello_cpu")]
            SoftwareRenderCaching::VelloCpu => canvas,
            SoftwareRenderCaching::Direct => {
                self.direct_jobs = paint_jobs;
                canvas
            }
            SoftwareRenderCaching::Tiles => self.tiles.prepare(
                &self.inner,
                canvas,
                buffer_state.index(),
                buffer_state.is_new_zeroed(),
                paint_jobs,
                pixels_per_point,
            ),
        };

        self.prepared = Some(Prepared {
            canvas,
            damage,
            freed_textures: textures_delta.free.iter().copied().collect(),
            pixels_per_point,
        });
        damage
    }

    fn draw_impl(&mut self, buffer_ref: &mut BufferMutRef, redraw: DirtyRect, is_new_zeroed: bool) {
        let prepared = self.prepared.take().expect("prepare before draw");
        assert_eq!(
            (buffer_ref.width, buffer_ref.height),
            (prepared.canvas.max_x, prepared.canvas.max_y),
            "the buffer is of the prepared size"
        );
        if !redraw.is_empty() {
            match self.inner.caching {
                #[cfg(feature = "vello_cpu")]
                SoftwareRenderCaching::VelloCpu => {
                    let (ctx, shapes) = self.vello_frame.take().expect("prepared");
                    self.vello.as_mut().expect("prepared").draw(
                        buffer_ref,
                        &ctx,
                        shapes,
                        prepared.pixels_per_point,
                    );
                }
                SoftwareRenderCaching::Direct => self.inner.render_direct(
                    buffer_ref,
                    is_new_zeroed,
                    core::mem::take(&mut self.direct_jobs),
                    prepared.pixels_per_point,
                ),
                SoftwareRenderCaching::Tiles => {
                    #[cfg(feature = "raster_stats")]
                    let start = std::time::Instant::now();

                    self.tiles
                        .draw(&self.inner, buffer_ref, prepared.canvas, is_new_zeroed);

                    #[cfg(feature = "raster_stats")]
                    self.inner.stats.draw_tiles.mark(start);
                }
            }
        }
        self.direct_jobs.clear();
        self.free_textures(&prepared.freed_textures);
    }

    /// Set and free textures outside of a frame, as [`egui_kittest`] gives them.
    #[cfg(feature = "test_render")]
    pub(crate) fn apply_textures(&mut self, delta: &egui::TexturesDelta) {
        self.inner.set_textures(delta);
        #[cfg(feature = "vello_cpu")]
        {
            let order = self.inner.output_field_order;
            self.vello
                .get_or_insert_with(|| vello::VelloRender::new(order))
                .set_textures(delta);
        }
        self.free_textures(&delta.free.iter().copied().collect::<Vec<_>>());
    }

    fn free_textures(&mut self, freed: &[egui::TextureId]) {
        self.inner.free_textures(freed);
        #[cfg(feature = "vello_cpu")]
        if let Some(vello) = &mut self.vello {
            vello.free_textures(freed);
        }
    }
}

/// What [`EguiSoftwareRender::prepare`] leaves for [`EguiSoftwareRender::draw`].
struct Prepared {
    /// The whole buffer.
    canvas: DirtyRect,
    /// The pixels that changed since the previous frame.
    damage: DirtyRect,
    /// Freed once the frame is drawn, as its shapes may still use them.
    freed_textures: Vec<egui::TextureId>,
    pixels_per_point: f32,
}

impl EguiSoftwareRenderInner {
    fn free_textures<'a>(&mut self, freed: impl IntoIterator<Item = &'a egui::TextureId>) {
        for free in freed {
            self.textures.remove(free);
        }
    }

    /// Turns the shapes into paint jobs, tessellating those that aren't rasterized natively with the context's
    /// tessellation options.
    fn tessellate(
        &self,
        ctx: &egui::Context,
        shapes: Vec<egui::epaint::ClippedShape>,
        pixels_per_point: f32,
    ) -> Vec<PaintJob> {
        #[cfg(feature = "raster_stats")]
        let start = std::time::Instant::now();

        let options = ctx.tessellation_options(|options| *options);
        let font_tex_size = ctx.fonts(|fonts| fonts.font_image_resolution());
        let paint_jobs = job::shapes_to_jobs(pixels_per_point, options, font_tex_size, shapes);

        #[cfg(feature = "raster_stats")]
        {
            self.stats.tessellate.mark(start);
        }
        paint_jobs
    }

    /// Render directly into buffer without cache. This is much slower and mainly intended for testing.
    fn render_direct(
        &mut self,
        direct_draw_buffer: &mut BufferMutRef,
        is_new_zeroed: bool,
        paint_jobs: Vec<PaintJob>,
        pixels_per_point: f32,
    ) {
        #[cfg(feature = "raster_stats")]
        let start = std::time::Instant::now();

        if !is_new_zeroed {
            direct_draw_buffer.data.fill(Default::default()); // CLEAR
        }

        for paint_job in paint_jobs {
            let (clip_rect, mesh_min, mesh_max, px_mesh) =
                match self.prim_prepare_px_mesh(pixels_per_point, paint_job) {
                    Some(x) => x,
                    None => continue,
                };

            let mesh_size = mesh_max - mesh_min;
            if mesh_size.x > 8192.0 || mesh_size.y > 8192.0 {
                // TODO it occasionally tries to make giant buffers in the first couple frames initially for some reason.
                continue;
            }

            let render_in_low_precision = mesh_size.x > 4096.0 || mesh_size.y > 4096.0;
            if render_in_low_precision {
                draw_paint_job::<2>(
                    self.simd_level,
                    &self.textures,
                    direct_draw_buffer,
                    &clip_rect,
                    &px_mesh,
                    Vec2::ZERO,
                    self.allow_raster_opt,
                    self.convert_tris_to_rects,
                    #[cfg(all(feature = "raster_stats", not(feature = "rayon")))]
                    &mut self.stats,
                );
            } else {
                draw_paint_job::<8>(
                    self.simd_level,
                    &self.textures,
                    direct_draw_buffer,
                    &clip_rect,
                    &px_mesh,
                    Vec2::ZERO,
                    self.allow_raster_opt,
                    self.convert_tris_to_rects,
                    #[cfg(all(feature = "raster_stats", not(feature = "rayon")))]
                    &mut self.stats,
                );
            }
        }
        #[cfg(feature = "raster_stats")]
        {
            self.stats.render_direct.mark(start);
        }
    }

    /// What the pixels of an item in pixels depend on, starting with its kind and its length.
    fn hash_item(&self, hasher: &mut Hash64, item: &JobItem) {
        match item {
            JobItem::Mesh(mesh) => {
                hasher.hash(0, mesh.indices.len() as u32);
                let (kind, id) = match mesh.texture_id {
                    egui::TextureId::Managed(id) => (0, id),
                    egui::TextureId::User(id) => (1, id),
                };
                hasher.hash_u64(kind);
                hasher.hash_u64(id);
                hasher.hash_u64(self.texture_version(mesh.texture_id));
                for ind in &mesh.indices {
                    let v = mesh.vertices[*ind as usize];

                    // Tried to do this to avoid full redraws when moving a window but it was resulting in some
                    // meshes to be matches incorrectly in the ui gradient portion of the egui color test:
                    //let pos = v.pos - cropped_min;
                    hasher.hash(v.pos.x.to_bits(), v.pos.y.to_bits());
                    hasher.hash(v.uv.x.to_bits(), v.uv.y.to_bits());
                    hasher.hash(u32::from_le_bytes(v.color.to_array()), 0);
                }
            }
            JobItem::Box(shape) => {
                hasher.hash(1, u32::from_le_bytes(shape.corner_segments));
                let cr = shape.corner_radius;
                for [a, b] in [
                    [shape.rect.min.x, shape.rect.min.y],
                    [shape.rect.max.x, shape.rect.max.y],
                    [cr.nw, cr.ne],
                    [cr.sw, cr.se],
                    [shape.stroke_width, shape.feathering],
                    [shape.hole.min.x, shape.hole.min.y],
                    [shape.hole.max.x, shape.hole.max.y],
                ] {
                    hasher.hash(a.to_bits(), b.to_bits());
                }
                hasher.hash(
                    u32::from_le_bytes(shape.fill.to_array()),
                    u32::from_le_bytes(shape.stroke.to_array()),
                );
            }
            JobItem::Text(text) => {
                hasher.hash(2, text.galley.rows.len() as u32);
                hasher.hash(text.pixels_per_point.to_bits(), 0);
                hasher.hash_u64(self.texture_version(egui::TextureId::default()));
                // The glyphs as they are drawn: their rects, atlas rects and colors
                for row in &text.galley.rows {
                    let row_pos = text.pos + row.pos.to_vec2();
                    hasher.hash(row_pos.x.to_bits(), row_pos.y.to_bits());
                    hasher.hash(row.glyphs.len() as u32, 0);
                    let mesh = &row.visuals.mesh;
                    for glyph in &row.glyphs {
                        if glyph.uv_rect.is_nothing() {
                            continue;
                        }
                        let first = glyph.first_vertex as usize;
                        let (left_top, right_bottom) =
                            (mesh.vertices[first], mesh.vertices[first + 3]);
                        let color = text.glyph_color(left_top.color, glyph.is_color);
                        hasher.hash(left_top.pos.x.to_bits(), left_top.pos.y.to_bits());
                        hasher.hash(right_bottom.pos.x.to_bits(), right_bottom.pos.y.to_bits());
                        hasher.hash(left_top.uv.x.to_bits(), left_top.uv.y.to_bits());
                        hasher.hash(u32::from_le_bytes(color.to_array()), 0);
                    }
                }
            }
        }
    }

    fn prim_prepare_px_mesh(
        &self,
        pixels_per_point: f32,
        mut job: PaintJob,
    ) -> Option<(egui::Rect, Vec2, Vec2, PaintJob)> {
        job.items.retain(|item| match item {
            JobItem::Mesh(mesh) => !mesh.vertices.is_empty() && !mesh.indices.is_empty(),
            JobItem::Box(_) | JobItem::Text(_) => true,
        });
        if job.items.is_empty() {
            return None;
        }
        // Rasterizers round the clip rect to whole pixels, which matches the GPU scissor rect of egui_wgpu
        job.scale_to_pixels(pixels_per_point, self.output_field_order);

        let mut mesh_min = egui::Vec2::splat(f32::MAX);
        let mut mesh_max = egui::Vec2::splat(-f32::MAX);
        for item in &mut job.items {
            if let Some((min, max)) = item.prepare() {
                mesh_min = mesh_min.min(min);
                mesh_max = mesh_max.max(max);
            }
        }

        Some((job.clip_rect, mesh_min, mesh_max, job))
    }

    /// Hashed with the texture's id to see its new contents, 0 for a missing one
    fn texture_version(&self, id: egui::TextureId) -> u64 {
        self.textures.get(&id).map_or(0, |texture| texture.version)
    }

    fn set_textures(&mut self, textures_delta: &egui::TexturesDelta) {
        #[cfg(feature = "raster_stats")]
        let start = std::time::Instant::now();

        // A texture's deltas, in the order to apply them
        for (id, deltas) in &textures_delta.set {
            for delta in deltas {
                self.last_texture_version += 1;
                let version = self.last_texture_version;
                if delta.options.magnification != delta.options.minification {
                    // Would need helper lanes to impl?
                    #[cfg(feature = "log")]
                    log::warn!(
                        "TextureOptions magnification and minification not matching is unsupported."
                    );
                }
                let pixels = match &delta.image {
                    egui::ImageData::Color(image) => {
                        assert_eq!(image.width() * image.height(), image.pixels().len());
                        Cow::Borrowed(image.pixels())
                    }
                };
                let size = delta.image.resolution();
                if let Some(pos) = delta.pos {
                    if let Some(texture) = self.textures.get_mut(id) {
                        // New glyphs are added to the font atlas beside those already drawn, which stay valid
                        if *id != egui::TextureId::default() {
                            texture.version = version;
                        }
                        for y in 0..size[1] {
                            for x in 0..size[0] {
                                let src_pos = x + y * size[0];
                                let dest_pos = (x + pos[0]) + (y + pos[1]) * texture.width;
                                texture.data[dest_pos] = match self.output_field_order {
                                    ColorFieldOrder::Rgba => pixels[src_pos].to_array(),
                                    ColorFieldOrder::Bgra => {
                                        swizzle_rgba_bgra(pixels[src_pos].to_array())
                                    }
                                };
                            }
                        }
                    }
                } else {
                    let new_texture = EguiTexture::new(
                        self.output_field_order,
                        delta.options,
                        size,
                        &pixels,
                        version,
                    );

                    self.textures.insert(*id, new_texture);
                }
            }
        }

        #[cfg(feature = "raster_stats")]
        {
            self.stats.set_textures.mark(start);
        }
    }
}

/// The best SIMD level of this CPU, or the baseline one without the `std` runtime detection.
fn simd_level() -> Level {
    #[cfg(feature = "std")]
    return Level::new();
    #[cfg(not(feature = "std"))]
    Level::baseline()
}

impl BufferState {
    /// 0 for the buffer #1
    const fn index(self) -> usize {
        match self {
            BufferState::AlwaysBlit | BufferState::AlwaysBlend => 0,
            BufferState::Buffer1Zeroed | BufferState::Buffer1Incremental => 0,
            BufferState::Buffer2Zeroed | BufferState::Buffer2Incremental => 1,
            BufferState::Buffer3Zeroed | BufferState::Buffer3Incremental => 2,
        }
    }
}

/// A mutable reference to a slice of image buffer data and corresponding image extents.
#[derive(Debug)]
pub struct BufferMutRef<'a> {
    pub data: &'a mut [[u8; 4]],
    pub width: u32,
    pub height: u32,
    /// The distance between two rows, in pixels, at least `width`.
    pub stride: u32,
    pub width_extent: u32,
    pub height_extent: u32,
}

impl<'a> BufferMutRef<'a> {
    pub fn new(data: &'a mut [[u8; 4]], width: u32, height: u32) -> Self {
        Self::with_stride(data, width, height, width)
    }

    /// A buffer whose rows are `stride` pixels apart, the last one possibly ending at `width`.
    pub fn with_stride(data: &'a mut [[u8; 4]], width: u32, height: u32, stride: u32) -> Self {
        assert!(width > 0);
        assert!(height > 0);
        assert!(stride >= width);
        assert!(data.len() >= as_usize((height - 1) * stride + width));
        BufferMutRef {
            data,
            width,
            height,
            stride,
            width_extent: width - 1,
            height_extent: height - 1,
        }
    }

    #[inline(always)]
    pub fn get_range(&self, start: u32, end: u32, y: u32) -> Range<usize> {
        let row_start = y * self.stride;
        let start = as_usize(row_start + start);
        let end = as_usize(row_start + end);
        start..end
    }

    #[inline(always)]
    pub fn get_span(&self, start: u32, end: u32, y: u32) -> &[[u8; 4]] {
        let range = self.get_range(start, end, y);
        &self.data[range]
    }

    #[inline(always)]
    pub fn get_mut_span(&mut self, start: u32, end: u32, y: u32) -> &mut [[u8; 4]] {
        let range = self.get_range(start, end, y);
        &mut self.data[range]
    }

    #[inline(always)]
    pub fn get_mut_clamped(&mut self, x: u32, y: u32) -> &mut [u8; 4] {
        let x = x.min(self.width_extent);
        let y = y.min(self.height_extent);
        &mut self.data[as_usize(x + y * self.stride)]
    }

    #[inline(always)]
    pub fn get_mut(&mut self, x: u32, y: u32) -> &mut [u8; 4] {
        &mut self.data[as_usize(x + y * self.stride)]
    }

    #[inline]
    pub fn clear_rect(&mut self, rect: DirtyRect) {
        for y in rect.min_y..rect.max_y {
            let row_start = y * self.stride;
            let start = row_start + rect.min_x;
            let end = row_start + rect.max_x;
            self.data[as_usize(start)..as_usize(end)].fill([0; 4]);
        }
    }
}

/// Lossless cast to usize
/// Prevent compilation on < 32bits platforms
#[cfg(any(target_pointer_width = "32", target_pointer_width = "64"))]
#[inline(always)]
fn as_usize(v: u32) -> usize {
    v as usize
}

#[allow(dead_code)]
fn draw_rect_border_f32(
    buffer_ref: &mut BufferMutRef,
    rect: egui::Rect,
    border_size: f32,
    color: [u8; 4],
) {
    // Convert float to integer pixel coordinates
    let x0 = rect.min.x.floor().max(0.0) as u32;
    let y0 = rect.min.y.floor().max(0.0) as u32;
    let x1 = (rect.max.x.ceil() as u32).min(buffer_ref.width);
    let y1 = (rect.max.y.ceil() as u32).min(buffer_ref.height);
    let border = border_size.ceil().max(0.0) as u32;

    // Helper closure: set pixel if inside buffer
    let mut set_pixel = |px: u32, py: u32| {
        let idx = as_usize(py * buffer_ref.stride + px);
        buffer_ref.data[idx] = color;
    };

    // Top & bottom borders
    for dy in 0..border {
        for px in x0..x1 {
            set_pixel(px, y0 + dy); // top
            set_pixel(px, y1.saturating_sub(1) - dy); // bottom
        }
    }

    // Left & right borders
    for py in border..(y1.saturating_sub(y0).saturating_sub(border)) {
        for dx in 0..border {
            set_pixel(x0 + dx, y0 + py); // left
            set_pixel(x1.saturating_sub(1) - dx, y0 + py); // right
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::{format, vec};
    use egui::vec2;

    /// Windows minimizes a window to an empty one, drawn as a single pixel, while egui keeps the layout of the size
    /// before: the same primitives, in fewer tiles.
    #[test]
    fn same_primitives_in_a_smaller_canvas_and_back() {
        const SIZE: (u32, u32) = (640, 400);
        fn frame(
            renderer: &mut EguiSoftwareRender,
            (width, height): (u32, u32),
            color: egui::Color32,
        ) -> Vec<[u8; 4]> {
            let rect =
                |x0, y0, x1, y1| egui::Rect::from_min_max(egui::pos2(x0, y0), egui::pos2(x1, y1));
            // The background covers the single pixel. Clips of their own: not merged in a single primitive.
            let shapes = [
                (rect(0.0, 0.0, 640.0, 400.0), egui::Color32::GRAY),
                (rect(10.0, 10.0, 100.0, 30.0), color),
                (rect(500.0, 300.0, 630.0, 390.0), color),
            ]
            .map(|(rect, color)| egui::epaint::ClippedShape {
                clip_rect: rect,
                shape: egui::Shape::rect_filled(rect, 0.0, color),
                transform_after_tessellation: Default::default(),
            });
            let mut pixels = vec![[0; 4]; as_usize(width * height)];
            renderer.render(
                &mut BufferMutRef::new(&mut pixels, width, height),
                BufferState::Buffer1Zeroed,
                &egui::Context::default(),
                shapes.into(),
                &mut Default::default(),
                1.0,
            );
            pixels
        }
        let new = || EguiSoftwareRender::new(ColorFieldOrder::Rgba);
        for caching in [SoftwareRenderCaching::Tiles, SoftwareRenderCaching::Direct] {
            let (red, blue) = (egui::Color32::RED, egui::Color32::BLUE);
            let mut renderer = new().with_caching(caching);
            let shown = frame(&mut renderer, SIZE, red);
            assert_eq!(shown[as_usize(350 * SIZE.0 + 600)], red.to_array());
            frame(&mut renderer, (1, 1), red);
            assert!(frame(&mut renderer, SIZE, red) == shown);
            // Changed while minimized
            frame(&mut renderer, (1, 1), blue);
            let expected = frame(&mut new().with_caching(caching), SIZE, blue);
            assert!(frame(&mut renderer, SIZE, blue) == expected);
        }
    }

    /// Each frame drawn with the cache of the frames before it is the one a new renderer draws.
    fn assert_cached_frames_match_full_renders(
        name: &str,
        mut frames: [(Vec<egui::epaint::ClippedShape>, egui::TexturesDelta); 3],
    ) {
        const SIZE: u32 = 256;
        let ctx = egui::Context::default();
        let mut failures = Vec::new();
        for caching in [SoftwareRenderCaching::Tiles, SoftwareRenderCaching::Direct] {
            for always_blit in [false, true] {
                let new = || EguiSoftwareRender::new(ColorFieldOrder::Rgba).with_caching(caching);
                let mut renderer = new();
                let mut pixels = vec![[0; 4]; as_usize(SIZE * SIZE)];
                let mut all_textures = egui::TexturesDelta::default();
                for (i, (shapes, textures)) in frames.iter().enumerate() {
                    all_textures.append(textures.clone());
                    let state = match (always_blit, i) {
                        (true, _) => BufferState::AlwaysBlit,
                        (false, 0) => BufferState::Buffer1Zeroed,
                        (false, _) => BufferState::Buffer1Incremental,
                    };
                    renderer.render(
                        &mut BufferMutRef::new(&mut pixels, SIZE, SIZE),
                        state,
                        &ctx,
                        shapes.clone(),
                        &mut textures.clone(),
                        1.0,
                    );
                    let mut expected = vec![[0; 4]; as_usize(SIZE * SIZE)];
                    new().render(
                        &mut BufferMutRef::new(&mut expected, SIZE, SIZE),
                        BufferState::Buffer1Zeroed,
                        &ctx,
                        shapes.clone(),
                        &mut all_textures.clone(),
                        1.0,
                    );
                    let differ = pixels.iter().zip(&expected).filter(|(a, b)| a != b).count();
                    if differ != 0 {
                        failures.push(format!(
                            "{name}, {caching:?}, {state:?}, frame {i}: {differ} pixels"
                        ));
                    }
                }
                all_textures.clear();
            }
        }
        // As egui requires before dropping them
        for (_, textures) in &mut frames {
            textures.clear();
        }
        assert!(failures.is_empty(), "{failures:#?}");
    }

    fn square(x: f32, y: f32, size: f32) -> egui::Rect {
        egui::Rect::from_min_size(egui::pos2(x, y), egui::Vec2::splat(size))
    }

    fn clipped(clip_rect: egui::Rect, shape: egui::Shape) -> egui::epaint::ClippedShape {
        egui::epaint::ClippedShape {
            clip_rect,
            shape,
            transform_after_tessellation: Default::default(),
        }
    }

    #[test]
    fn cache_sees_moved_squares() {
        let canvas = square(0.0, 0.0, 256.0);
        let frames = |step: egui::Vec2| {
            [0.0, 1.0, 2.0].map(|i| {
                let rect = square(10.0, 10.0, 40.0).translate(step * i);
                let shape = egui::Shape::rect_filled(rect, 0.0, egui::Color32::RED);
                (vec![clipped(canvas, shape)], Default::default())
            })
        };
        assert_cached_frames_match_full_renders("horizontal", frames(vec2(20.0, 0.0)));
        // x and y stay equal
        assert_cached_frames_match_full_renders("diagonal", frames(vec2(20.0, 20.0)));
    }

    #[test]
    fn cache_sees_moved_clip_rect() {
        let frames = [10.0, 50.0, 130.0].map(|x| {
            let shape = egui::Shape::rect_filled(square(0.0, 0.0, 256.0), 0.0, egui::Color32::RED);
            (
                vec![clipped(square(x, 20.0, 40.0), shape)],
                Default::default(),
            )
        });
        assert_cached_frames_match_full_renders("clip", frames);
    }

    #[test]
    fn cache_sees_removed_shapes() {
        let canvas = square(0.0, 0.0, 256.0);
        let shape = |x| {
            let color = egui::Color32::from_rgba_unmultiplied(255, 0, 0, 128);
            clipped(
                square(x, 10.0, 40.0),
                egui::Shape::rect_filled(canvas, 0.0, color),
            )
        };
        let frames = [
            (vec![shape(10.0), shape(100.0)], Default::default()),
            (vec![shape(10.0)], Default::default()),
            (vec![], Default::default()),
        ];
        assert_cached_frames_match_full_renders("removed", frames);
    }

    #[test]
    fn cache_sees_texture_updates() {
        let id = egui::TextureId::Managed(7);
        let canvas = square(0.0, 0.0, 256.0);
        let image = |size, color| egui::ColorImage::filled([size, size], color);
        let full =
            |color| egui::epaint::ImageDelta::full(image(8, color), egui::TextureOptions::NEAREST);
        let partial = |color| {
            egui::epaint::ImageDelta::partial(
                [2, 2],
                image(4, color),
                egui::TextureOptions::NEAREST,
            )
        };
        let frames = [
            full(egui::Color32::RED),
            full(egui::Color32::GREEN),
            partial(egui::Color32::BLUE),
        ]
        .map(|delta| {
            let uv = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
            let shape = egui::Shape::image(id, square(20.0, 30.0, 64.0), uv, egui::Color32::WHITE);
            let mut textures = egui::TexturesDelta::default();
            textures.set.entry(id).or_default().push(delta);
            (vec![clipped(canvas, shape)], textures)
        });
        assert_cached_frames_match_full_renders("texture", frames);
    }

    /// The internal canvas of `AlwaysBlit` isn't reused after a frame drawn elsewhere, a resize to as many pixels, or
    /// a cleared cache.
    #[test]
    fn always_blit_redraws_a_stale_canvas() {
        let canvas = square(0.0, 0.0, 256.0);
        let ctx = egui::Context::default();
        for caching in [SoftwareRenderCaching::Tiles, SoftwareRenderCaching::Direct] {
            let draw = |renderer: &mut EguiSoftwareRender, state, (width, height), x| {
                let shape =
                    egui::Shape::rect_filled(square(x, 10.0, 20.0), 0.0, egui::Color32::RED);
                let mut pixels = vec![[0; 4]; as_usize(width * height)];
                renderer.render(
                    &mut BufferMutRef::new(&mut pixels, width, height),
                    state,
                    &ctx,
                    vec![clipped(canvas, shape)],
                    &mut Default::default(),
                    1.0,
                );
                pixels
            };
            let new = || EguiSoftwareRender::new(ColorFieldOrder::Rgba).with_caching(caching);
            let expected = |size, x| draw(&mut new(), BufferState::Buffer1Zeroed, size, x);
            let blit = BufferState::AlwaysBlit;

            let mut renderer = new();
            draw(&mut renderer, blit, (128, 64), 10.0);
            draw(&mut renderer, BufferState::Buffer1Zeroed, (128, 64), 80.0);
            assert!(draw(&mut renderer, blit, (128, 64), 80.0) == expected((128, 64), 80.0));
            assert!(draw(&mut renderer, blit, (64, 128), 30.0) == expected((64, 128), 30.0));
            renderer.clear_cache();
            assert!(draw(&mut renderer, blit, (64, 128), 5.0) == expected((64, 128), 5.0));
        }
    }

    /// The top-left rule of GPUs: a pixel whose center is on the left or top edge of a triangle is drawn, not one on
    /// its right or bottom edge.
    #[test]
    fn pixel_centers_on_the_edges_follow_the_top_left_rule() {
        use egui::{Color32, Mesh, pos2};
        const SIZE: u32 = 16;
        let canvas = square(0.0, 0.0, SIZE as f32);
        let rect = egui::Rect::from_min_max(pos2(2.5, 3.5), pos2(9.5, 7.5));
        let color = Color32::from_rgba_premultiplied(100, 50, 20, 128);

        let mut quad = Mesh::default();
        quad.add_colored_rect(rect, color);
        // The rects are only looked for before other triangles
        let mut quad_and_more = quad.clone();
        quad_and_more.add_colored_rect(square(12.0, 12.0, 2.0), Color32::TRANSPARENT);
        // The colors vary: an egui fade
        let mut gradient = quad.clone();
        gradient.vertices[0].color = Color32::from_rgba_premultiplied(90, 40, 10, 120);
        // 3 triangles or more around a vertex
        let mut fan = Mesh::default();
        for pos in [
            rect.left_top(),
            rect.right_top(),
            rect.right_center(),
            rect.right_bottom(),
            rect.left_bottom(),
        ] {
            fan.colored_vertex(pos, color);
        }
        for i in 1..4 {
            fan.add_triangle(0, i, i + 1);
        }

        for (name, mesh) in [
            ("quad", quad),
            ("quad and more", quad_and_more),
            ("gradient", gradient),
            ("fan", fan),
        ] {
            for raster_opt in [false, true] {
                for to_rects in [false, true] {
                    let mut pixels = vec![[0; 4]; as_usize(SIZE * SIZE)];
                    EguiSoftwareRender::new(ColorFieldOrder::Rgba)
                        .with_caching(SoftwareRenderCaching::Direct)
                        .with_allow_raster_opt(raster_opt)
                        .with_convert_tris_to_rects(to_rects)
                        .render(
                            &mut BufferMutRef::new(&mut pixels, SIZE, SIZE),
                            BufferState::Buffer1Zeroed,
                            &egui::Context::default(),
                            vec![clipped(canvas, mesh.clone().into())],
                            &mut white_font_atlas(),
                            1.0,
                        );
                    for y in 0..SIZE {
                        for x in 0..SIZE {
                            let drawn = pixels[as_usize(x + y * SIZE)] != [0; 4];
                            let inside = (2..9).contains(&x) && (3..7).contains(&y);
                            assert_eq!(
                                drawn, inside,
                                "{name}, raster_opt {raster_opt}, to_rects {to_rects}: {x}, {y}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// One white texel, for the meshes without a texture
    fn white_font_atlas() -> egui::TexturesDelta {
        let mut textures = egui::TexturesDelta::default();
        textures
            .set
            .entry(egui::TextureId::default())
            .or_default()
            .push(egui::epaint::ImageDelta::full(
                egui::ColorImage::filled([1, 1], egui::Color32::WHITE),
                egui::TextureOptions::LINEAR,
            ));
        textures
    }

    #[test]
    fn cache_sees_reordered_shapes() {
        let (a, b) = (square(10.0, 10.0, 60.0), square(40.0, 40.0, 60.0));
        let shape = |rect, color| clipped(rect, egui::Shape::rect_filled(rect, 0.0, color));
        let (red, blue) = (
            || shape(a, egui::Color32::RED),
            || shape(b, egui::Color32::BLUE),
        );
        let frames = [
            (vec![red(), blue()], Default::default()),
            (vec![blue(), red()], Default::default()),
            (vec![red(), blue()], Default::default()),
        ];
        assert_cached_frames_match_full_renders("reordered", frames);
    }

    /// Not merged in a single primitive by the clip rect of the shape between them.
    #[test]
    fn cache_draws_the_same_shape_twice() {
        let shape = |rect, color| clipped(rect, egui::Shape::rect_filled(rect, 0.0, color));
        let translucent = || {
            shape(
                square(10.0, 10.0, 60.0),
                egui::Color32::from_rgba_premultiplied(100, 0, 0, 128),
            )
        };
        let other = shape(square(100.0, 100.0, 20.0), egui::Color32::BLUE);
        for caching in [SoftwareRenderCaching::Tiles, SoftwareRenderCaching::Direct] {
            let mut pixels = vec![[0; 4]; 128 * 128];
            EguiSoftwareRender::new(ColorFieldOrder::Rgba)
                .with_caching(caching)
                .render(
                    &mut BufferMutRef::new(&mut pixels, 128, 128),
                    BufferState::Buffer1Zeroed,
                    &egui::Context::default(),
                    vec![translucent(), other.clone(), translucent()],
                    &mut Default::default(),
                    1.0,
                );
            assert_eq!(pixels[30 + 30 * 128], [150, 0, 0, 192], "{caching:?}");
        }
    }

    #[test]
    fn ages_up_to_1() {
        let mut ages = BufferStates::new();
        if cfg!(any(target_os = "macos", target_os = "android")) {
            assert_eq!(ages.next(0, 10), BufferState::AlwaysBlit);
            return;
        }
        assert_eq!(ages.next(0, 10), BufferState::Buffer3Zeroed);
        assert_eq!(ages.next(1, 10), BufferState::Buffer3Incremental);
        assert_eq!(ages.next(1, 10), BufferState::Buffer3Incremental);
        assert_eq!(ages.next(0, 10), BufferState::Buffer2Zeroed);
        assert_eq!(ages.next(1, 10), BufferState::Buffer2Incremental);
        assert_eq!(ages.next(1, 10), BufferState::Buffer2Incremental);
        assert_eq!(ages.next(0, 10), BufferState::Buffer1Zeroed);
        assert_eq!(ages.next(1, 10), BufferState::Buffer1Incremental);
        assert_eq!(ages.next(1, 10), BufferState::Buffer1Incremental);
        assert_eq!(ages.next(0, 10), BufferState::Buffer3Zeroed);
        assert_eq!(ages.next(1, 10), BufferState::Buffer3Incremental);
        assert_eq!(ages.next(1, 10), BufferState::Buffer3Incremental);
    }

    #[test]
    fn ages_up_to_2() {
        let mut ages = BufferStates::new();
        if cfg!(any(target_os = "macos", target_os = "android")) {
            assert_eq!(ages.next(0, 10), BufferState::AlwaysBlit);
            return;
        }
        assert_eq!(ages.next(0, 10), BufferState::Buffer3Zeroed);
        assert_eq!(ages.next(0, 10), BufferState::Buffer2Zeroed);
        assert_eq!(ages.next(2, 10), BufferState::Buffer3Incremental);
        assert_eq!(ages.next(2, 10), BufferState::Buffer2Incremental);
        assert_eq!(ages.next(2, 10), BufferState::Buffer3Incremental);
        assert_eq!(ages.next(2, 10), BufferState::Buffer2Incremental);
        assert_eq!(ages.next(2, 10), BufferState::Buffer3Incremental);
        assert_eq!(ages.next(2, 10), BufferState::Buffer2Incremental);

        assert_eq!(ages.next(0, 10), BufferState::Buffer1Zeroed);
        assert_eq!(ages.next(0, 10), BufferState::Buffer3Zeroed);
        assert_eq!(ages.next(2, 10), BufferState::Buffer1Incremental);
        assert_eq!(ages.next(2, 10), BufferState::Buffer3Incremental);
        assert_eq!(ages.next(2, 10), BufferState::Buffer1Incremental);
        assert_eq!(ages.next(2, 10), BufferState::Buffer3Incremental);
        assert_eq!(ages.next(2, 10), BufferState::Buffer1Incremental);
        assert_eq!(ages.next(2, 10), BufferState::Buffer3Incremental);

        assert_eq!(ages.next(0, 10), BufferState::Buffer2Zeroed);
        assert_eq!(ages.next(0, 10), BufferState::Buffer1Zeroed);
        assert_eq!(ages.next(2, 10), BufferState::Buffer2Incremental);
        assert_eq!(ages.next(2, 10), BufferState::Buffer1Incremental);
        assert_eq!(ages.next(2, 10), BufferState::Buffer2Incremental);
        assert_eq!(ages.next(2, 10), BufferState::Buffer1Incremental);
        assert_eq!(ages.next(2, 10), BufferState::Buffer2Incremental);
        assert_eq!(ages.next(2, 10), BufferState::Buffer1Incremental);
    }

    #[test]
    fn ages_up_to_3() {
        let mut ages = BufferStates::new();
        if cfg!(any(target_os = "macos", target_os = "android")) {
            assert_eq!(ages.next(0, 10), BufferState::AlwaysBlit);
            return;
        }
        assert_eq!(ages.next(0, 10), BufferState::Buffer3Zeroed);
        assert_eq!(ages.next(0, 10), BufferState::Buffer2Zeroed);
        assert_eq!(ages.next(0, 10), BufferState::Buffer1Zeroed);
        assert_eq!(ages.next(3, 10), BufferState::Buffer3Incremental);
        assert_eq!(ages.next(3, 10), BufferState::Buffer2Incremental);
        assert_eq!(ages.next(3, 10), BufferState::Buffer1Incremental);
        assert_eq!(ages.next(3, 10), BufferState::Buffer3Incremental);
        assert_eq!(ages.next(3, 10), BufferState::Buffer2Incremental);
        assert_eq!(ages.next(3, 10), BufferState::Buffer1Incremental);
        assert_eq!(ages.next(3, 10), BufferState::Buffer3Incremental);
        assert_eq!(ages.next(3, 10), BufferState::Buffer2Incremental);
        assert_eq!(ages.next(3, 10), BufferState::Buffer1Incremental);

        assert_eq!(ages.next(0, 10), BufferState::Buffer3Zeroed);
        assert_eq!(ages.next(0, 10), BufferState::Buffer2Zeroed);
        assert_eq!(ages.next(0, 10), BufferState::Buffer1Zeroed);
        assert_eq!(ages.next(3, 10), BufferState::Buffer3Incremental);
        assert_eq!(ages.next(3, 10), BufferState::Buffer2Incremental);
        assert_eq!(ages.next(3, 10), BufferState::Buffer1Incremental);
        assert_eq!(ages.next(3, 10), BufferState::Buffer3Incremental);
        assert_eq!(ages.next(3, 10), BufferState::Buffer2Incremental);
        assert_eq!(ages.next(3, 10), BufferState::Buffer1Incremental);
        assert_eq!(ages.next(3, 10), BufferState::Buffer3Incremental);
        assert_eq!(ages.next(3, 10), BufferState::Buffer2Incremental);
        assert_eq!(ages.next(3, 10), BufferState::Buffer1Incremental);
    }
}
