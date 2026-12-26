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

use core::ops::{Deref, DerefMut, Range};
#[cfg(feature = "raster_stats")]
use std::sync::Arc;

use alloc::{borrow::Cow, vec, vec::Vec};

use ahash::{HashMap, HashSet};
use egui::{Vec2, vec2};
#[cfg(feature = "rayon")]
use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};

#[cfg(feature = "raster_stats")]
use crate::stats::RenderStats;
use fearless_simd::Level;

use crate::{
    color::{egui_blend_u8_slice_simd, swizzle_rgba_bgra},
    dirty_rect::ComputeTiledDirtyRects,
    egui_texture::EguiTexture,
    hash::Hash64,
    job::{JobItem, PaintJob},
    render::{draw_paint_job, egui_orient2df},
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
    /// Cache primitives renders, update the dirty tiles
    ///
    /// This is the default mode and often the fastest mode, but it cost the most memory
    ///
    /// # Algorithm
    /// * Prepare Mesh from primitives
    /// * Hash prepared meshes for changes
    /// * Render non already cached meshes to cache
    /// * Mark dirty tiles
    /// * Reclaim unused cached meshes renders
    /// * Render dirty tiles by blending cache renders
    BlendTiled,
    /// Cache primitives meshes, redraw primitives intersecting a set of changed bboxes
    ///
    /// Primitives are rendered clipped per intersection with a non overlapping set
    /// of changed tiled bounding boxes.
    ///
    /// # Algorithm
    /// * Prepare Mesh from primitives
    /// * Hash prepared meshes for changes
    /// * Accumulate dirty primitives bounding boxes
    /// * Reclaim unused cached meshes
    /// * Generate non overlaping set of tiled bounding boxes
    /// * Render primitives intersecting tiled bounding boxes.
    MeshTiled,
    /// Cache primitives meshes, redraw primitives in the smallest changed bbox
    ///
    /// Primitives are rendered clipped to the union of changed bounding boxes.
    ///
    /// # Algorithm
    /// * Prepare Mesh from primitives
    /// * Hash prepared meshes for changes
    /// * Reclaim unused cached meshes
    /// * Render primitives intersecting dirty rect
    Mesh,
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
    /// Tiles grid size (cols, rows)
    tiles_dim: [u32; 2],
    /// dirty tiles for [`SoftwareRenderCaching::BlendTiled`]
    dirty_tiles: Vec<u8>,
    /// dirty rects for [`SoftwareRenderCaching::MeshTiled`]
    dirty_rects: ComputeTiledDirtyRects,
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
    /// Cache for [`SoftwareRenderCaching::BlendTiled`]
    tiledcached_primitives: HashMap<u64, TiledCachedPrimitive>,
    /// Cache for [`SoftwareRenderCaching::MeshTiled`] or [`SoftwareRenderCaching::Mesh`]
    dirtycached_primitives: HashMap<u64, MeshCachedPrimitive>,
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
            tiledcached_primitives: Default::default(),
            dirtycached_primitives: Default::default(),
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
                tiles_dim: Default::default(),
                dirty_tiles: Default::default(),
                dirty_rects: Default::default(),
                output_field_order,
                convert_tris_to_rects: true,
                allow_raster_opt: true,
                caching: SoftwareRenderCaching::BlendTiled,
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

    /// If true: rasterized ClippedPrimitives are cached and rendered to an intermediate tiled canvas. That canvas is
    /// then rendered over the frame buffer. If false ClippedPrimitives are rendered directly to the frame buffer.
    /// Rendering without caching is much slower and primarily intended for testing.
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
        self.tiledcached_primitives = Default::default();
        self.dirtycached_primitives = Default::default();
        self.canvas = Vec::new();
        self.canvas_size = None;
        self.inner.dirty_tiles = Default::default();
        self.inner.dirty_rects = Default::default();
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
        let damage = prepared.damage;
        let redraw = redraw
            .intersection(canvas)
            .unwrap_or(DirtyRect::new_empty());
        // A zeroed buffer state redraws all the primitives, but only marks the tiles that hold some: the others must
        // still be cleared.
        if redraw != damage || prepared.buffer_state.is_new_zeroed() {
            self.inner.extend_dirty(canvas, damage, redraw);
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
            SoftwareRenderCaching::MeshTiled | SoftwareRenderCaching::Mesh => {
                self.inner.prepare_tiled(
                    &mut self.dirtycached_primitives,
                    canvas,
                    buffer_state,
                    paint_jobs,
                    pixels_per_point,
                    |_self, prim, _cropped_min, _cropped_max, clip_rect, px_mesh| {
                        MeshCachedPrimitive {
                            inner: prim,
                            px_mesh,
                            clip_rect,
                        }
                    },
                    EguiSoftwareRenderInner::update_dirty_rects,
                )
            }
            SoftwareRenderCaching::BlendTiled => {
                // The cached primitives list the tiles they occupy among those of the canvas they were rendered for.
                let [tiles_x, tiles_y] = [width, height].map(|size| size.div_ceil(TILE_SIZE));
                if self.inner.tiles_dim != [tiles_x, tiles_y] {
                    for prim in self.tiledcached_primitives.values_mut() {
                        prim.update_occupied_tiles(tiles_x, tiles_y);
                    }
                }
                self.inner.prepare_tiled(
                    &mut self.tiledcached_primitives,
                    canvas,
                    buffer_state,
                    paint_jobs,
                    pixels_per_point,
                    EguiSoftwareRenderInner::render_prim,
                    EguiSoftwareRenderInner::update_dirty_tiles,
                )
            }
        };

        self.prepared = Some(Prepared {
            buffer_state,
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
        let flag = prepared.buffer_state.as_flag();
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
                SoftwareRenderCaching::MeshTiled | SoftwareRenderCaching::Mesh => {
                    self.inner.draw_tiled(
                        &self.dirtycached_primitives,
                        buffer_ref,
                        flag,
                        redraw,
                        is_new_zeroed,
                        EguiSoftwareRenderInner::render_from_meshcache,
                    );
                }
                SoftwareRenderCaching::BlendTiled => self.inner.draw_tiled(
                    &self.tiledcached_primitives,
                    buffer_ref,
                    flag,
                    redraw,
                    is_new_zeroed,
                    EguiSoftwareRenderInner::render_from_tiledcache,
                ),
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
    buffer_state: BufferState,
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

    /// Update the cache with the paint jobs, and return the rect of the pixels that changed since the previous frame.
    #[allow(clippy::too_many_arguments)]
    fn prepare_tiled<P, F, U>(
        &mut self,
        cached_primitives: &mut HashMap<u64, P>,
        canvas_rect: DirtyRect,
        buffer_state: BufferState,
        paint_jobs: Vec<PaintJob>,
        pixels_per_point: f32,
        f_render_prims_to_cache: F,
        f_update_dirty_tiles: U,
    ) -> DirtyRect
    where
        P: DerefMut<Target = CacheReuse> + Sync + Send,
        F: Fn(&Self, CacheReuse, Vec2, Vec2, egui::Rect, PaintJob) -> P + Sync + Send,
        U: Fn(&mut Self, BufferStateFlag, DirtyRect, &HashMap<u64, P>),
    {
        let buffer_state_flag = buffer_state.as_flag();
        let redraw_everything_this_frame = buffer_state.is_new_zeroed();
        if redraw_everything_this_frame {
            for prim in cached_primitives.values_mut() {
                prim.seen_this_or_last_frame = prim.seen_this_frame.unmarked(buffer_state_flag);
                prim.seen_this_frame.unmark(buffer_state_flag);
            }
        } else {
            for prim in cached_primitives.values_mut() {
                prim.seen_this_or_last_frame = prim.seen_this_frame;
                prim.seen_this_frame.unmark(buffer_state_flag);
            }
        }

        self.tiles_dim = [
            canvas_rect.max_x.div_ceil(TILE_SIZE),
            canvas_rect.max_y.div_ceil(TILE_SIZE),
        ];

        self.render_prims_to_cache(
            cached_primitives,
            buffer_state_flag,
            paint_jobs,
            pixels_per_point,
            f_render_prims_to_cache,
        );

        let mut dirty_rect =
            self.update_dirty_rect(buffer_state_flag, canvas_rect, cached_primitives);

        if !dirty_rect.is_empty() {
            f_update_dirty_tiles(self, buffer_state_flag, canvas_rect, cached_primitives);
        }

        // clear_unused_cached_prims
        cached_primitives.retain(|_hash, prim| !prim.seen_this_frame.all_false());

        if redraw_everything_this_frame {
            dirty_rect = canvas_rect;
        }
        dirty_rect
    }

    /// Draw the primitives seen this frame in `dirty_rect`.
    fn draw_tiled<P, R>(
        &self,
        cached_primitives: &HashMap<u64, P>,
        buffer_ref: &mut BufferMutRef,
        buffer_state_flag: BufferStateFlag,
        dirty_rect: DirtyRect,
        is_new_zeroed: bool,
        f_render: R,
    ) where
        P: Deref<Target = CacheReuse>,
        R: Fn(&Self, &[&P], &mut BufferMutRef, DirtyRect, bool),
    {
        let mut sorted_prim_cache = cached_primitives
            .values()
            .filter(|c| c.seen_this_frame.is_true(buffer_state_flag))
            .collect::<Vec<_>>();
        sorted_prim_cache.sort_unstable_by_key(|prim| prim.z_order(buffer_state_flag));
        f_render(
            self,
            &sorted_prim_cache,
            buffer_ref,
            dirty_rect,
            is_new_zeroed,
        );
    }

    /// Mark all of `redraw` dirty, beyond the `damage` of the primitives that changed.
    fn extend_dirty(&mut self, canvas_rect: DirtyRect, damage: DirtyRect, redraw: DirtyRect) {
        match self.caching {
            SoftwareRenderCaching::BlendTiled => {
                let [tiles_x, tiles_y] = self.tiles_dim;
                self.dirty_tiles.resize(as_usize(tiles_x * tiles_y), 0);
                if damage.is_empty() {
                    // Not updated by `prepare_tiled`.
                    self.dirty_tiles.fill(0);
                }
                if redraw.is_empty() {
                    return;
                }
                for tile_y in
                    redraw.min_y / TILE_SIZE..redraw.max_y.div_ceil(TILE_SIZE).min(tiles_y)
                {
                    for tile_x in
                        redraw.min_x / TILE_SIZE..redraw.max_x.div_ceil(TILE_SIZE).min(tiles_x)
                    {
                        self.dirty_tiles[as_usize(tile_x + tile_y * tiles_x)] |=
                            Self::DIRTY_TILE_MASK;
                    }
                }
            }
            SoftwareRenderCaching::MeshTiled => {
                self.dirty_rects
                    .set_bboxes(canvas_rect, core::iter::once(redraw));
            }
            // They redraw the rect they are given.
            SoftwareRenderCaching::Mesh | SoftwareRenderCaching::Direct => {}
            #[cfg(feature = "vello_cpu")]
            SoftwareRenderCaching::VelloCpu => {}
        }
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

    fn render_prim(
        &self,
        prim: CacheReuse,
        cropped_min: Vec2,
        cropped_max: Vec2,
        _clip_rect: egui::Rect,
        px_mesh: PaintJob,
    ) -> TiledCachedPrimitive {
        let (width, height) = (prim.rect.width(), prim.rect.height());
        let mut prim = TiledCachedPrimitive {
            inner: prim,
            buffer: vec![[0u8; 4]; as_usize(width * height)],
            occupied_tiles: Vec::with_capacity(64),
        };
        let mut buffer_ref = BufferMutRef {
            data: &mut prim.buffer,
            width,
            height,
            stride: width,
            width_extent: width - 1,
            height_extent: height - 1,
        };

        let offset = -vec2(cropped_min.x.floor(), cropped_min.y.floor());
        // Translate the clip rect by the same offset as the mesh to keep sub-pixel alignment.
        let clip_rect = egui::Rect {
            min: (cropped_min + offset).to_pos2(),
            max: (cropped_max + offset).to_pos2(),
        };

        let render_in_low_precision = width > 4096 || height > 4096;
        if render_in_low_precision {
            // Seems to not be an issue in direct draw? Seems like a bug.
            draw_paint_job::<2>(
                self.simd_level,
                &self.textures,
                &mut buffer_ref,
                &clip_rect,
                &px_mesh,
                offset,
                self.allow_raster_opt,
                self.convert_tris_to_rects,
                #[cfg(all(feature = "raster_stats", not(feature = "rayon")))]
                &self.stats,
            );
        } else {
            draw_paint_job::<8>(
                self.simd_level,
                &self.textures,
                &mut buffer_ref,
                &clip_rect,
                &px_mesh,
                offset,
                self.allow_raster_opt,
                self.convert_tris_to_rects,
                #[cfg(all(feature = "raster_stats", not(feature = "rayon")))]
                &self.stats,
            );
        }
        prim.update_occupied_tiles(self.tiles_dim[0], self.tiles_dim[1]);
        prim
    }

    /// Scale a paint job to pixels and hash it: None if there is nothing to draw.
    fn hash_prim(&self, pixels_per_point: f32, paint_job: PaintJob) -> Option<HashedPrimitive> {
        let (clip_rect, mesh_min, mesh_max, px_mesh) =
            self.prim_prepare_px_mesh(pixels_per_point, paint_job)?;

        let cropped_min = mesh_min.max(clip_rect.min.to_vec2());
        let cropped_max = mesh_max.min(clip_rect.max.to_vec2());

        let hash = {
            let mut hasher = Hash64::new();

            // Where the clip rect cuts it
            hasher.hash(cropped_min.x.to_bits(), cropped_min.y.to_bits());
            hasher.hash(cropped_max.x.to_bits(), cropped_max.y.to_bits());
            // Each item starts with its kind and its length
            for item in &px_mesh.items {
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
                                hasher.hash(
                                    right_bottom.pos.x.to_bits(),
                                    right_bottom.pos.y.to_bits(),
                                );
                                hasher.hash(left_top.uv.x.to_bits(), left_top.uv.y.to_bits());
                                hasher.hash(u32::from_le_bytes(color.to_array()), 0);
                            }
                        }
                    }
                }
            }
            hasher.finalize()
        };

        Some(HashedPrimitive {
            hash,
            clip_rect,
            cropped_min,
            cropped_max,
            px_mesh,
        })
    }

    fn prim_prepare_update<F, P>(
        &self,
        cached_primitives: &HashMap<u64, P>,
        buffer_state_flag: BufferStateFlag,
        hashed: HashedPrimitive,
        f: F,
    ) -> CacheUpdate<P>
    where
        F: Fn(&Self, CacheReuse, Vec2, Vec2, egui::Rect, PaintJob) -> P + Sync + Send,
        P: DerefMut<Target = CacheReuse> + Sync + Send,
    {
        let HashedPrimitive {
            hash,
            clip_rect,
            cropped_min,
            cropped_max,
            px_mesh,
        } = hashed;

        // Snap to whole pixels: start at floor(min) and end where the rasterizer clip rounds max to (+0.5).
        let rect = DirtyRect {
            min_x: cropped_min.x as u32,
            min_y: cropped_min.y as u32,
            max_x: (cropped_max.x + 0.5) as u32,
            max_y: (cropped_max.y + 0.5) as u32,
        };
        let width = rect.max_x.saturating_sub(rect.min_x);
        let height = rect.max_y.saturating_sub(rect.min_y);

        if let Some(cached) = cached_primitives.get(&hash) {
            let prim = CacheReuse {
                z_orders: cached.z_orders,
                rect,
                seen_this_frame: cached.seen_this_frame.marked(buffer_state_flag),
                seen_this_or_last_frame: cached.seen_this_or_last_frame.marked(buffer_state_flag),
                rendered_this_frame: {
                    if cached.seen_this_or_last_frame.is_true(buffer_state_flag) {
                        cached.rendered_this_frame.unmarked(buffer_state_flag)
                    } else {
                        cached.rendered_this_frame.marked(buffer_state_flag)
                    }
                },
            };
            CacheUpdate::CacheReuse(hash, prim)
        } else {
            if width > 8192 || height > 8192 {
                // TODO it occasionally tries to make giant buffers in the first couple frames initially for some reason.
                return CacheUpdate::None;
            }

            if width == 0 || height == 0 {
                return CacheUpdate::None;
            }

            let prim = CacheReuse {
                z_orders: [0; 3],
                rect,
                seen_this_frame: BufferFlags::new().marked(buffer_state_flag),
                seen_this_or_last_frame: BufferFlags::new().marked(buffer_state_flag),
                rendered_this_frame: BufferFlags::new().marked(buffer_state_flag),
            };
            CacheUpdate::New(
                hash,
                f(self, prim, cropped_min, cropped_max, clip_rect, px_mesh),
            )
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
            match item {
                JobItem::Mesh(px_mesh) => {
                    for v in &px_mesh.vertices {
                        mesh_min = mesh_min.min(v.pos.to_vec2());
                        mesh_max = mesh_max.max(v.pos.to_vec2());
                    }

                    // Make all the tris face forward (ccw) to simplify rasterization.
                    // TODO perf: could store the area so it's not recomputed later.
                    for i in (0..px_mesh.indices.len()).step_by(3) {
                        let i0 = px_mesh.indices[i] as usize;
                        let i1 = px_mesh.indices[i + 1] as usize;
                        let i2 = px_mesh.indices[i + 2] as usize;
                        let v0 = px_mesh.vertices[i0];
                        let v1 = px_mesh.vertices[i1];
                        let v2 = px_mesh.vertices[i2];
                        let area = egui_orient2df(&v0.pos, &v1.pos, &v2.pos);
                        if area < 0.0 {
                            px_mesh.indices.swap(i + 1, i + 2);
                        }
                    }
                }
                JobItem::Box(shape) => {
                    let bounds = shape.bounds();
                    mesh_min = mesh_min.min(bounds.min.to_vec2());
                    mesh_max = mesh_max.max(bounds.max.to_vec2());
                }
                JobItem::Text(text) => {
                    let bounds = text.bounds();
                    mesh_min = mesh_min.min(bounds.min.to_vec2());
                    mesh_max = mesh_max.max(bounds.max.to_vec2());
                }
            }
        }

        Some((job.clip_rect, mesh_min, mesh_max, job))
    }

    fn render_prims_to_cache<F, P>(
        &self,
        cached_primitives: &mut HashMap<u64, P>,
        buffer_state_flag: BufferStateFlag,
        paint_jobs: Vec<PaintJob>,
        pixels_per_point: f32,
        f: F,
    ) where
        F: Fn(&Self, CacheReuse, Vec2, Vec2, egui::Rect, PaintJob) -> P + Sync + Send,
        P: DerefMut<Target = CacheReuse> + Sync + Send,
    {
        #[cfg(feature = "raster_stats")]
        let start = std::time::Instant::now();

        let hash = |paint_job: PaintJob| self.hash_prim(pixels_per_point, paint_job);
        let prepare = |hashed: HashedPrimitive| {
            self.prim_prepare_update(cached_primitives, buffer_state_flag, hashed, &f)
        };
        // The same primitive several times in the frame, other ones between: each one has its place in the cache
        let unique = |mut prims: Vec<HashedPrimitive>| {
            let mut hashes = HashSet::with_capacity_and_hasher(prims.len(), Default::default());
            for prim in &mut prims {
                while !hashes.insert(prim.hash) {
                    let mut hasher = Hash64::new();
                    hasher.hash_u64(prim.hash);
                    prim.hash = hasher.finalize();
                }
            }
            prims
        };

        // Render paint jobs in parallel. The mesh caches only hash and scale them: too little work to share, waking
        // the threads costs more.
        #[cfg(feature = "rayon")]
        let updates: Vec<CacheUpdate<P>> = if self.caching == SoftwareRenderCaching::BlendTiled {
            let hashed: Vec<_> = paint_jobs.into_par_iter().filter_map(hash).collect();
            unique(hashed).into_par_iter().map(prepare).collect()
        } else {
            let hashed = paint_jobs.into_iter().filter_map(hash).collect();
            unique(hashed).into_iter().map(prepare).collect()
        };

        #[cfg(not(feature = "rayon"))]
        let updates: Vec<CacheUpdate<P>> = {
            let hashed = paint_jobs.into_iter().filter_map(hash).collect();
            unique(hashed).into_iter().map(prepare).collect()
        };

        // The place in the last frame of this buffer of the topmost primitive so far. One that was below it is now
        // above: it changed, even if its pixels didn't.
        let mut top = 0;
        for (z_order, update) in updates.into_iter().enumerate() {
            let z_order = z_order as u32;
            match update {
                CacheUpdate::CacheReuse(hash, mut cache_reuse) => {
                    let last_z_order = cache_reuse.z_order_mut(buffer_state_flag);
                    let last = core::mem::replace(last_z_order, z_order);
                    // Otherwise it wasn't in that frame, and is already drawn
                    if !cache_reuse.rendered_this_frame.is_true(buffer_state_flag) {
                        if last < top {
                            cache_reuse.rendered_this_frame =
                                cache_reuse.rendered_this_frame.marked(buffer_state_flag);
                        } else {
                            top = last;
                        }
                    }
                    let cached_primitive = cached_primitives.get_mut(&hash).expect("existing hash");
                    *cached_primitive.deref_mut() = cache_reuse;
                }
                CacheUpdate::New(hash, mut prim) => {
                    *prim.z_order_mut(buffer_state_flag) = z_order;
                    cached_primitives.insert(hash, prim);
                }
                CacheUpdate::None => (),
            }
        }

        #[cfg(feature = "raster_stats")]
        {
            self.stats.render_prims_to_cache.mark(start);
        }
    }

    fn render_from_meshcache(
        &self,
        sorted_prim_cache: &[&MeshCachedPrimitive],
        direct_draw_buffer: &mut BufferMutRef,
        dirty_rect: DirtyRect,
        is_new_zeroed: bool,
    ) {
        #[cfg(feature = "raster_stats")]
        let start = std::time::Instant::now();

        if !is_new_zeroed {
            match self.caching {
                SoftwareRenderCaching::MeshTiled => {
                    for &dirty_rect in self.dirty_rects.iter() {
                        direct_draw_buffer.clear_rect(dirty_rect)
                    }
                }
                SoftwareRenderCaching::Mesh => direct_draw_buffer.clear_rect(dirty_rect),
                _ => unreachable!(),
            }
        }

        let mut render_from_meshcache_prim = |prim: &MeshCachedPrimitive, dirty_rect: DirtyRect| {
            let clip_rect = prim.clip_rect.intersect(dirty_rect.to_egui_rect());
            let (width, height) = (prim.rect.width(), prim.rect.height());
            let render_in_low_precision = width > 4096 || height > 4096;
            if render_in_low_precision {
                draw_paint_job::<2>(
                    self.simd_level,
                    &self.textures,
                    direct_draw_buffer,
                    &clip_rect,
                    &prim.px_mesh,
                    Vec2::ZERO,
                    self.allow_raster_opt,
                    self.convert_tris_to_rects,
                    #[cfg(all(feature = "raster_stats", not(feature = "rayon")))]
                    &self.stats,
                );
            } else {
                draw_paint_job::<8>(
                    self.simd_level,
                    &self.textures,
                    direct_draw_buffer,
                    &clip_rect,
                    &prim.px_mesh,
                    Vec2::ZERO,
                    self.allow_raster_opt,
                    self.convert_tris_to_rects,
                    #[cfg(all(feature = "raster_stats", not(feature = "rayon")))]
                    &self.stats,
                );
            }
        };

        match self.caching {
            SoftwareRenderCaching::MeshTiled => {
                for &prim in sorted_prim_cache {
                    for dirty_rect in self.dirty_rects.intersections(prim.rect) {
                        render_from_meshcache_prim(prim, dirty_rect);
                    }
                }
            }
            SoftwareRenderCaching::Mesh => {
                for &prim in sorted_prim_cache {
                    render_from_meshcache_prim(prim, dirty_rect);
                }
            }
            _ => unreachable!(),
        }

        #[cfg(feature = "raster_stats")]
        {
            self.stats.render_from_meshcache.mark(start);
        }
    }

    fn render_from_tiledcache(
        &self,
        sorted_prim_cache: &[&TiledCachedPrimitive],
        canvas: &mut BufferMutRef,
        _dirty_rect: DirtyRect,
        is_new_zeroed: bool,
    ) {
        let simd_level = self.simd_level;
        #[cfg(feature = "raster_stats")]
        let start = std::time::Instant::now();

        #[cfg(feature = "rayon")]
        {
            use rayon::{
                iter::{IndexedParallelIterator, ParallelIterator},
                slice::ParallelSliceMut,
            };
            // composite rows of tiles in parallel

            let full_height = canvas.height;

            let width = canvas.width;
            let stride = canvas.stride;
            let px_per_row_of_tiles = as_usize(stride * TILE_SIZE);

            canvas
                .data
                .par_chunks_mut(px_per_row_of_tiles)
                .enumerate()
                .for_each(|(tile_row, tile_height_row)| {
                    // Might be less than TILE_SIZE, the last row possibly ending at `width`
                    let height = (tile_height_row.len() as u32).div_ceil(stride);
                    let canvas_tile_row =
                        &mut BufferMutRef::with_stride(tile_height_row, width, height, stride);

                    let dirty_tile_row_start = tile_row * as_usize(self.tiles_dim[0]);
                    let dirty_tile_row_end = dirty_tile_row_start + as_usize(self.tiles_dim[0]);

                    let tile_row = tile_row as u32;
                    self.dirty_tiles
                        .iter()
                        .enumerate()
                        .skip(dirty_tile_row_start)
                        .take(dirty_tile_row_end)
                        .filter(|(_, mask)| **mask & Self::DIRTY_TILE_MASK != 0)
                        .map(|(idx, _)| idx)
                        .for_each(|tile_idx| {
                            let tile_idx = tile_idx as u32;
                            let tile_y = tile_idx / self.tiles_dim[0];

                            if tile_y != tile_row {
                                return;
                            }
                            let canvas_row_offset = tile_row * TILE_SIZE;

                            let tile_x = tile_idx % self.tiles_dim[0];

                            update_canvas_tile(
                                simd_level,
                                sorted_prim_cache,
                                canvas_tile_row,
                                tile_x,
                                tile_y,
                                full_height,
                                canvas_row_offset,
                                is_new_zeroed,
                            );
                        });
                });
        }

        #[cfg(not(feature = "rayon"))]
        {
            for tile_idx in self
                .dirty_tiles
                .iter()
                .enumerate()
                .filter(|(_, mask)| **mask & Self::DIRTY_TILE_MASK != 0)
                .map(|(idx, _)| idx)
            {
                let tile_idx = tile_idx as u32;
                let tile_x = tile_idx % self.tiles_dim[0];
                let tile_y = tile_idx / self.tiles_dim[0];
                let full_height = canvas.height;
                update_canvas_tile(
                    simd_level,
                    sorted_prim_cache,
                    canvas,
                    tile_x,
                    tile_y,
                    full_height,
                    0,
                    is_new_zeroed,
                );
            }
        }

        #[cfg(feature = "raster_stats")]
        {
            self.stats.render_from_tiledcache.mark(start);
        }
    }

    const DIRTY_TILE_MASK: u8 = 0b00000001;
    const OCCUPIED_TILE_MASK: u8 = 0b000000010;
    fn update_dirty_tiles(
        &mut self,
        buffer_state_flag: BufferStateFlag,
        _canvas_rect: DirtyRect,
        cached_primitives: &HashMap<u64, TiledCachedPrimitive>,
    ) {
        #[cfg(feature = "raster_stats")]
        let start = std::time::Instant::now();

        self.dirty_tiles
            .resize(as_usize(self.tiles_dim[0] * self.tiles_dim[1]), 0);
        self.dirty_tiles.fill(0);
        for prim in cached_primitives
            .values()
            .filter(|prim| prim.seen_this_or_last_frame.is_true(buffer_state_flag))
        {
            for tile in &prim.occupied_tiles {
                let mask = &mut self.dirty_tiles
                    [tile[0] as usize + tile[1] as usize * self.tiles_dim[0] as usize];
                if !prim.inner.seen_this_frame.is_true(buffer_state_flag)
                    || prim.inner.rendered_this_frame.is_true(buffer_state_flag)
                {
                    *mask |= Self::DIRTY_TILE_MASK;
                }
                *mask |= Self::OCCUPIED_TILE_MASK;
            }
        }

        #[cfg(feature = "raster_stats")]
        {
            self.stats.update_dirty_tiles.mark(start);
        }
    }

    /// Compute a non overlapping set of tiled dirty rect from changed primitives rects
    /// that are within `canvas_rect` bounds
    fn update_dirty_rects(
        &mut self,
        buffer_state_flag: BufferStateFlag,
        canvas_rect: DirtyRect,
        cached_primitives: &HashMap<u64, MeshCachedPrimitive>,
    ) {
        #[cfg(feature = "raster_stats")]
        let start = std::time::Instant::now();
        if self.caching == SoftwareRenderCaching::MeshTiled {
            self.dirty_rects.set_bboxes(
                canvas_rect,
                cached_primitives
                    .values()
                    .filter(|prim| prim.changed_this_frame(buffer_state_flag))
                    .map(|prim| prim.rect),
            );
        }

        #[cfg(feature = "raster_stats")]
        {
            self.stats.update_dirty_rects.mark(start);
        }
    }

    /// Compute the dirty rect from changed primitives rects
    ///
    /// Returns a dirty rect that is within `canvas_rect` bounds
    fn update_dirty_rect<P>(
        &mut self,
        buffer_state_flag: BufferStateFlag,
        canvas_rect: DirtyRect,
        cached_primitives: &HashMap<u64, P>,
    ) -> DirtyRect
    where
        P: Deref<Target = CacheReuse>,
    {
        #[cfg(feature = "raster_stats")]
        let start = std::time::Instant::now();

        let mut dirty_rect = DirtyRect::new_empty();
        for prim in cached_primitives
            .values()
            .filter(|prim| prim.changed_this_frame(buffer_state_flag))
        {
            if let Some(prim_rect) = prim.rect.intersection(canvas_rect) {
                if dirty_rect.is_empty() {
                    dirty_rect = prim_rect;
                } else {
                    dirty_rect = dirty_rect.union(prim_rect)
                }
            }
        }

        #[cfg(feature = "raster_stats")]
        {
            self.stats.update_dirty_rect.mark(start);
        }
        dirty_rect
    }

    /// Hashed with the texture's id for the cache to see its new contents, 0 for a missing one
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
                        // New glyphs are added to the font atlas beside those already drawn, whose cache stays valid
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

#[allow(clippy::too_many_arguments)]
fn update_canvas_tile(
    simd_level: Level,
    sorted_prim_cache: &[&TiledCachedPrimitive],
    canvas: &mut BufferMutRef,
    tile_x: u32,
    tile_y: u32,
    full_height: u32,
    canvas_row_offset: u32,
    is_new_zeroed: bool,
) {
    let tile_x_start = tile_x * TILE_SIZE;
    let tile_y_start = tile_y * TILE_SIZE;
    let tile_x_end = (tile_x_start + TILE_SIZE).min(canvas.width);
    let tile_y_end = (tile_y_start + TILE_SIZE).min(full_height);

    // clear tile
    if !is_new_zeroed {
        canvas.clear_rect(DirtyRect {
            min_x: tile_x_start,
            min_y: (tile_y_start - canvas_row_offset),
            max_x: tile_x_end,
            max_y: (tile_y_end - canvas_row_offset),
        });
    }

    let tile_n = [tile_x as u16, tile_y as u16];
    // redraw cached prims on tile
    for prim in sorted_prim_cache {
        if !prim.occupied_tiles.contains(&tile_n) {
            continue;
        }

        let mut min_x = prim.inner.rect.min_x;
        let mut min_y = prim.inner.rect.min_y;
        let mut max_x = prim.inner.rect.max_x;
        let mut max_y = prim.inner.rect.max_y;

        min_x = min_x.max(tile_x_start).min(canvas.width);
        min_y = min_y
            .max(tile_y_start)
            .min(canvas.height + canvas_row_offset);
        max_x = max_x.min(tile_x_end).min(canvas.width);
        max_y = max_y.min(tile_y_end).min(canvas.height + canvas_row_offset);

        let prim_buf = prim.get_buffer_ref();

        if max_x <= min_x || max_y <= min_y {
            continue;
        }
        let prim_x_min = (min_x - prim.inner.rect.min_x).min(prim_buf.width);
        let prim_x_max = (max_x - prim.inner.rect.min_x).min(prim_buf.width);

        let get_ranges = |y: u32| -> (Range<usize>, Range<usize>) {
            let canvas_row_start = (y - canvas_row_offset).min(canvas.height) * canvas.stride;
            let canvas_start = canvas_row_start + min_x;
            let canvas_end = canvas_row_start + max_x;

            let prim_y = (y - prim.inner.rect.min_y).min(prim_buf.height);
            let prim_row_start = prim_y * prim_buf.width;
            let prim_start = prim_row_start + prim_x_min;
            let prim_end = prim_row_start + prim_x_max;

            (
                as_usize(canvas_start)..as_usize(canvas_end),
                as_usize(prim_start)..as_usize(prim_end),
            )
        };

        fearless_simd::dispatch!(simd_level, simd => {
            for y in min_y..max_y {
                let (canvas_slice, prim_slice) = get_ranges(y);
                let src_row = &prim_buf.data[prim_slice];
                let dst_row = &mut canvas.data[canvas_slice];
                egui_blend_u8_slice_simd(simd, src_row, dst_row);
            }
        });
    }
}

/// A paint job in pixels, with its key in the cache.
struct HashedPrimitive {
    hash: u64,
    clip_rect: egui::Rect,
    /// The bounds of what it draws in its clip rect
    cropped_min: Vec2,
    cropped_max: Vec2,
    px_mesh: PaintJob,
}

enum CacheUpdate<P> {
    CacheReuse(u64, CacheReuse),
    New(u64, P),
    None,
}

#[derive(Debug, Clone, Copy)]
struct BufferFlags {
    flags: u8, // up to Buffer #8
}

#[derive(Debug, Clone, Copy)]
struct BufferStateFlag {
    flag: u8,
}

impl BufferStateFlag {
    /// 0 for the buffer #1
    const fn index(self) -> usize {
        self.flag.trailing_zeros() as usize
    }
}

impl BufferState {
    #[inline(always)]
    const fn as_flag(self) -> BufferStateFlag {
        BufferStateFlag {
            flag: match self {
                BufferState::AlwaysBlit | BufferState::AlwaysBlend => 1,
                BufferState::Buffer1Zeroed | BufferState::Buffer1Incremental => 1,
                BufferState::Buffer2Zeroed | BufferState::Buffer2Incremental => 2,
                BufferState::Buffer3Zeroed | BufferState::Buffer3Incremental => 4,
            },
        }
    }
}

impl BufferFlags {
    #[inline(always)]
    const fn new() -> Self {
        Self { flags: 0 }
    }

    #[inline(always)]
    const fn all_false(&self) -> bool {
        self.flags == 0
    }

    #[inline(always)]
    const fn is_true(&self, buffer_state: BufferStateFlag) -> bool {
        self.flags & buffer_state.flag != 0
    }

    #[inline(always)]
    const fn unmark(&mut self, buffer_state: BufferStateFlag) {
        self.flags &= !buffer_state.flag;
    }

    #[inline(always)]
    const fn marked(self, buffer_state: BufferStateFlag) -> Self {
        Self {
            flags: self.flags | buffer_state.flag,
        }
    }
    #[inline(always)]
    const fn unmarked(self, buffer_state: BufferStateFlag) -> Self {
        Self {
            flags: self.flags & !buffer_state.flag,
        }
    }
}

/// Common fields to both cached rendering modes
struct CacheReuse {
    /// The place among the primitives of the last frame of each buffer
    z_orders: [u32; 3],
    rect: DirtyRect,
    seen_this_or_last_frame: BufferFlags,
    seen_this_frame: BufferFlags,
    rendered_this_frame: BufferFlags,
}

impl CacheReuse {
    const fn z_order(&self, buffer_state_flag: BufferStateFlag) -> u32 {
        self.z_orders[buffer_state_flag.index()]
    }

    const fn z_order_mut(&mut self, buffer_state_flag: BufferStateFlag) -> &mut u32 {
        &mut self.z_orders[buffer_state_flag.index()]
    }

    const fn changed_this_frame(&self, buffer_state_flag: BufferStateFlag) -> bool {
        self.seen_this_or_last_frame.is_true(buffer_state_flag)
            && (!self.seen_this_frame.is_true(buffer_state_flag)
                || self.rendered_this_frame.is_true(buffer_state_flag))
    }
}

/// A region of cached mesh data that corresponds to a ClippedPrimitive.
struct MeshCachedPrimitive {
    inner: CacheReuse,
    px_mesh: PaintJob,
    clip_rect: egui::Rect,
}

impl Deref for MeshCachedPrimitive {
    type Target = CacheReuse;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl DerefMut for MeshCachedPrimitive {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}
/// A region of cached rendered image data that corresponds to a ClippedPrimitive.
struct TiledCachedPrimitive {
    inner: CacheReuse,
    buffer: Vec<[u8; 4]>,
    occupied_tiles: Vec<[u16; 2]>,
}
impl Deref for TiledCachedPrimitive {
    type Target = CacheReuse;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl DerefMut for TiledCachedPrimitive {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

impl TiledCachedPrimitive {
    fn get_buffer_ref(&self) -> BufferRef<'_> {
        BufferRef {
            data: &self.buffer,
            width: self.inner.rect.width(),
            height: self.inner.rect.height(),
            width_extent: self.inner.rect.width() - 1,
            height_extent: self.inner.rect.height() - 1,
        }
    }
    fn update_occupied_tiles(&mut self, tiles_wide: u32, tiles_tall: u32) {
        // list which tiles contain a pixel with that isn't fully transparent (also containing not color info)
        self.occupied_tiles.clear();
        let width = self.inner.rect.width();
        let max_x = self.inner.rect.max_x;
        let max_y = self.inner.rect.max_y;
        let first_tile_x = (self.inner.rect.min_x / TILE_SIZE).min(tiles_wide);
        let first_tile_y = (self.inner.rect.min_y / TILE_SIZE).min(tiles_tall);
        let last_tile_x = max_x.div_ceil(TILE_SIZE).min(tiles_wide);
        let last_tile_y = max_y.div_ceil(TILE_SIZE).min(tiles_tall);

        for tile_y in first_tile_y..last_tile_y {
            let mut px_start_y = (tile_y * TILE_SIZE).max(self.inner.rect.min_y);
            let mut px_end_y = (px_start_y + TILE_SIZE).min(max_y);
            px_start_y -= self.inner.rect.min_y;
            px_end_y -= self.inner.rect.min_y;
            for tile_x in first_tile_x..last_tile_x {
                let mut px_start_x = (tile_x * TILE_SIZE).max(self.inner.rect.min_x);
                let mut px_end_x = (px_start_x + TILE_SIZE).min(max_x);
                px_start_x -= self.inner.rect.min_x;
                px_end_x -= self.inner.rect.min_x;

                'px_outer: for y in px_start_y..px_end_y {
                    for x in px_start_x..px_end_x {
                        // Purposefully panicing when out of bounds. If it's out of bounds then the math is wrong and
                        // the tile is not being calculated correctly.
                        let offset = as_usize(x + y * width);
                        if u32::from_le_bytes(self.buffer[offset]) > 0 {
                            self.occupied_tiles.push([tile_x as u16, tile_y as u16]);
                            break 'px_outer;
                        }
                    }
                }
            }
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

/// A reference to a slice of image buffer data and corresponding image extents.
#[derive(Debug)]
pub struct BufferRef<'a> {
    pub data: &'a [[u8; 4]],
    pub width: u32,
    pub height: u32,
    pub width_extent: u32,
    pub height_extent: u32,
}

/// Lossless cast to usize
/// Prevent compilation on < 32bits platforms
#[cfg(any(target_pointer_width = "32", target_pointer_width = "64"))]
#[inline(always)]
fn as_usize(v: u32) -> usize {
    v as usize
}

impl<'a> BufferRef<'a> {
    #[inline(always)]
    pub fn get_ref_clamped(&self, x: u32, y: u32) -> &[u8; 4] {
        let x = x.min(self.width_extent);
        let y = y.min(self.height_extent);
        &self.data[as_usize(x + y * self.width)]
    }

    #[inline(always)]
    pub fn get_ref(&self, x: u32, y: u32) -> &[u8; 4] {
        &self.data[as_usize(x + y * self.width)]
    }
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
    use alloc::format;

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
        for caching in [
            SoftwareRenderCaching::BlendTiled,
            SoftwareRenderCaching::MeshTiled,
            SoftwareRenderCaching::Mesh,
            SoftwareRenderCaching::Direct,
        ] {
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
        for caching in [
            SoftwareRenderCaching::BlendTiled,
            SoftwareRenderCaching::MeshTiled,
            SoftwareRenderCaching::Mesh,
            SoftwareRenderCaching::Direct,
        ] {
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
        for caching in [
            SoftwareRenderCaching::BlendTiled,
            SoftwareRenderCaching::MeshTiled,
            SoftwareRenderCaching::Mesh,
            SoftwareRenderCaching::Direct,
        ] {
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
        for caching in [
            SoftwareRenderCaching::BlendTiled,
            SoftwareRenderCaching::MeshTiled,
            SoftwareRenderCaching::Mesh,
            SoftwareRenderCaching::Direct,
        ] {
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
