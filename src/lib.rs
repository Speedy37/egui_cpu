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
//!    BufferState::Unknown,
//!    &ctx,
//!    &mut out,
//!);
//!```
//!
//! ## Usage with optional winit backend:
//! ```rust
//!#[cfg(all(feature = "std", feature = "winit"))]
//!mod example {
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
//!        let settings = SoftwareBackendAppConfiguration::new().viewport_builder(
//!            egui::ViewportBuilder::default()
//!                .with_inner_size([500.0, 300.0])
//!                .with_title("Simple example"),
//!        );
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

/// What the buffer given to [`EguiSoftwareRender::render`] contains.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferState {
    /// Anything, such as a new buffer: the frame is drawn in an internal buffer, updated from a frame to the next,
    /// and copied over all the pixels.
    Unknown,

    /// A background to blend the frame over: it is drawn in an internal buffer, updated from a frame to the next.
    Blend,

    /// What the last frame left in it, drawn with this state too: only the changes are drawn, without a copy.
    ///
    /// It can contain anything when there is no such frame: for the first one, or after a resize,
    /// [`EguiSoftwareRender::clear_cache`] or a frame drawn with another state, all the pixels are drawn.
    ///
    /// For the buffers of a swap chain, older than the last frame, see [`EguiSoftwareRender::prepare`].
    LastFrame,
}

/// Software render backend for egui.
pub struct EguiSoftwareRender {
    /// State of [`SoftwareRenderCaching::Tiles`]
    tiles: tiles::TileRender,
    /// The last frame drawn with [`BufferState::Unknown`] or [`BufferState::Blend`]
    canvas: Vec<[u8; 4]>,
    /// The size of `canvas`, `None` when the last frame was drawn elsewhere: the next one redraws all of it.
    canvas_size: Option<[u32; 2]>,
    /// The paint jobs of [`SoftwareRenderCaching::Direct`], between `prepare` and `draw`.
    direct_jobs: Vec<PaintJob>,
    prepared: Option<Prepared>,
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

    /// Draws a frame in `buffer_ref`.
    ///
    /// # Arguments
    /// * `buffer_ref` - Buffer to render into.
    /// * `buffer_state` - What `buffer_ref` contains.
    /// * `ctx` - The context that ran the frame, for its tessellation options and font atlas.
    /// * `output` - What it returned. The `shapes` and `textures_delta` are taken, the rest is left as is.
    ///
    /// # Returns
    /// The smallest rect containing all updated pixels
    ///
    /// # Panics
    /// * `buffer_ref` width or height non positive
    /// * `output.pixels_per_point` non positive
    pub fn render(
        &mut self,
        buffer_ref: &mut BufferMutRef,
        buffer_state: BufferState,
        ctx: &egui::Context,
        output: &mut egui::FullOutput,
    ) -> DirtyRect {
        let pixels_per_point = output.pixels_per_point;
        let shapes = core::mem::take(&mut output.shapes);
        let paint_jobs = self.inner.tessellate(ctx, shapes, pixels_per_point);
        let dirty_rect = self.render_impl(
            buffer_ref,
            buffer_state,
            paint_jobs,
            &output.textures_delta,
            pixels_per_point,
        );
        output.textures_delta.clear();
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
        let use_internal_buffer = buffer_state != BufferState::LastFrame;
        // Taken: the canvas isn't the last frame anymore if this one is drawn in `buffer_ref`
        let canvas_size = self.canvas_size.take();
        // The last frame isn't in the buffer drawn in
        let mut redraw_all = canvas_size.is_some();
        let mut internal_canvas = use_internal_buffer.then(|| {
            let size = [buffer_ref.width, buffer_ref.height];
            let mut canvas = core::mem::take(&mut self.canvas);
            //^ take the canvas so we can satisfy borrow checker without another struct
            redraw_all = canvas_size != Some(size);
            if redraw_all {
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
            redraw_all,
            paint_jobs,
            textures_delta,
            pixels_per_point,
        );
        self.draw_impl(render_buffer, use_internal_buffer && redraw_all);

        if let Some(canvas) = internal_canvas {
            let width = as_usize(buffer_ref.width);
            let stride = as_usize(buffer_ref.stride);
            for (y, src) in canvas.chunks_exact(width).enumerate() {
                let dst = &mut buffer_ref.data[y * stride..y * stride + width];
                match buffer_state {
                    BufferState::Unknown => {
                        // memcpy
                        dst.copy_from_slice(src);
                    }
                    BufferState::Blend => {
                        fearless_simd::dispatch!(self.inner.simd_level, simd => egui_blend_u8_slice_simd(
                            simd, src, dst
                        ));
                    }
                    BufferState::LastFrame => unreachable!(),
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
    /// known: it updates the cache, and returns the rect of the pixels that changed since the previous frame. All of
    /// them for the first one, or after a resize, [`EguiSoftwareRender::clear_cache`] (to call when the buffers are
    /// lost) or a frame whose changes were not drawn.
    ///
    /// [`EguiSoftwareRender::draw`] then draws the frame.
    ///
    /// # Arguments
    /// * `size` - The width and height of the buffer that will be drawn.
    /// * see [`EguiSoftwareRender::render`] for the others.
    ///
    /// # Panics
    /// * `size` or `output.pixels_per_point` non positive
    pub fn prepare(
        &mut self,
        [width, height]: [u32; 2],
        ctx: &egui::Context,
        output: &mut egui::FullOutput,
    ) -> DirtyRect {
        // The last frame isn't in the buffers of the caller
        let redraw_all = self.canvas_size.take().is_some();
        let pixels_per_point = output.pixels_per_point;
        let shapes = core::mem::take(&mut output.shapes);
        let paint_jobs = self.inner.tessellate(ctx, shapes, pixels_per_point);
        let dirty_rect = self.prepare_impl(
            width,
            height,
            redraw_all,
            paint_jobs,
            &output.textures_delta,
            pixels_per_point,
        );
        output.textures_delta.clear();
        dirty_rect
    }

    /// The second half of [`EguiSoftwareRender::render`]: draws the changes of the frame in `buffer_ref`, and all the
    /// pixels of `missed`.
    ///
    /// `missed` contains the pixels of `buffer_ref` that are not those of the previous frame: none
    /// ([`DirtyRect::new_empty`]) for the buffer of the previous frame, the changes of the frames since the last one
    /// drawn in it for an older buffer of a swap chain, and all of them for a new buffer.
    ///
    /// # Panics
    /// * [`EguiSoftwareRender::prepare`] was not called before
    /// * `buffer_ref` is not of the size given to [`EguiSoftwareRender::prepare`]
    pub fn draw(&mut self, buffer_ref: &mut BufferMutRef, missed: DirtyRect) {
        let canvas = self.prepared.as_ref().expect("prepare before draw").canvas;
        // Direct draws everything.
        if self.inner.caching == SoftwareRenderCaching::Tiles
            && let Some(missed) = missed.intersection(canvas)
        {
            self.tiles.extend_dirty(missed);
        }
        self.draw_impl(buffer_ref, false);
    }

    fn prepare_impl(
        &mut self,
        width: u32,
        height: u32,
        mut redraw_all: bool,
        paint_jobs: Vec<PaintJob>,
        textures_delta: &egui::TexturesDelta,
        pixels_per_point: f32,
    ) -> DirtyRect {
        #[cfg(feature = "raster_stats")]
        {
            self.inner.stats = Default::default();
        }
        // A frame prepared but not drawn. Its changes, if any, are missing from the buffers.
        if let Some(prepared) = self.prepared.take() {
            redraw_all |= !prepared.damage.is_empty();
            self.inner.free_textures(&prepared.freed_textures);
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
        self.inner.set_textures(textures_delta);

        let damage = match self.inner.caching {
            SoftwareRenderCaching::Direct => {
                self.direct_jobs = paint_jobs;
                canvas
            }
            SoftwareRenderCaching::Tiles => self.tiles.prepare(
                &self.inner,
                canvas,
                redraw_all,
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

    fn draw_impl(&mut self, buffer_ref: &mut BufferMutRef, is_new_zeroed: bool) {
        let prepared = self.prepared.take().expect("prepare before draw");
        assert_eq!(
            (buffer_ref.width, buffer_ref.height),
            (prepared.canvas.max_x, prepared.canvas.max_y),
            "the buffer is of the prepared size"
        );
        match self.inner.caching {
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
        self.direct_jobs.clear();
        self.inner.free_textures(&prepared.freed_textures);
    }

    /// Set and free textures outside of a frame, as [`egui_kittest`] gives them.
    #[cfg(feature = "test_render")]
    pub(crate) fn apply_textures(&mut self, delta: &egui::TexturesDelta) {
        self.inner.set_textures(delta);
        self.inner.free_textures(&delta.free);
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
                BufferState::LastFrame,
                &egui::Context::default(),
                &mut egui::FullOutput {
                    shapes: shapes.into(),
                    pixels_per_point: 1.0,
                    ..Default::default()
                },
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
            for state in [BufferState::LastFrame, BufferState::Unknown] {
                let new = || EguiSoftwareRender::new(ColorFieldOrder::Rgba).with_caching(caching);
                let mut renderer = new();
                let mut pixels = vec![[0; 4]; as_usize(SIZE * SIZE)];
                let mut all_textures = egui::TexturesDelta::default();
                for (i, (shapes, textures)) in frames.iter().enumerate() {
                    all_textures.append(textures.clone());
                    renderer.render(
                        &mut BufferMutRef::new(&mut pixels, SIZE, SIZE),
                        state,
                        &ctx,
                        &mut egui::FullOutput {
                            shapes: shapes.clone(),
                            textures_delta: textures.clone(),
                            pixels_per_point: 1.0,
                            ..Default::default()
                        },
                    );
                    let mut expected = vec![[0; 4]; as_usize(SIZE * SIZE)];
                    new().render(
                        &mut BufferMutRef::new(&mut expected, SIZE, SIZE),
                        BufferState::LastFrame,
                        &ctx,
                        &mut egui::FullOutput {
                            shapes: shapes.clone(),
                            textures_delta: all_textures.clone(),
                            pixels_per_point: 1.0,
                            ..Default::default()
                        },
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

    /// The internal canvas isn't reused after a frame drawn elsewhere, a resize to as many pixels, or
    /// a cleared cache.
    #[test]
    fn a_stale_canvas_is_redrawn() {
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
                    &mut egui::FullOutput {
                        shapes: vec![clipped(canvas, shape)],
                        pixels_per_point: 1.0,
                        ..Default::default()
                    },
                );
                pixels
            };
            let new = || EguiSoftwareRender::new(ColorFieldOrder::Rgba).with_caching(caching);
            let expected = |size, x| draw(&mut new(), BufferState::LastFrame, size, x);
            let blit = BufferState::Unknown;

            let mut renderer = new();
            draw(&mut renderer, blit, (128, 64), 10.0);
            draw(&mut renderer, BufferState::LastFrame, (128, 64), 80.0);
            assert!(draw(&mut renderer, blit, (128, 64), 80.0) == expected((128, 64), 80.0));
            assert!(draw(&mut renderer, blit, (64, 128), 30.0) == expected((64, 128), 30.0));
            renderer.clear_cache();
            assert!(draw(&mut renderer, blit, (64, 128), 5.0) == expected((64, 128), 5.0));
        }
    }

    /// A swap chain of two buffers: what one missed is drawn even between the changes of the frame, inside their bounds.
    #[test]
    fn missed_pixels_between_the_changes_are_drawn() {
        const SIZE: u32 = 320;
        let canvas = square(0.0, 0.0, SIZE as f32);
        let ctx = egui::Context::default();
        let (red, blue) = (egui::Color32::RED, egui::Color32::BLUE);
        // The colors of the center and of two corners
        let frames = [(red, red), (blue, red), (blue, blue)];
        for caching in [SoftwareRenderCaching::Tiles, SoftwareRenderCaching::Direct] {
            let mut renderer = EguiSoftwareRender::new(ColorFieldOrder::Rgba).with_caching(caching);
            let mut buffers = [(); 2].map(|()| vec![[9; 4]; as_usize(SIZE * SIZE)]);
            let mut last_damage = DirtyRect::new_empty();
            for (i, (center, corners)) in frames.into_iter().enumerate() {
                let shapes =
                    [(150.0, center), (10.0, corners), (290.0, corners)].map(|(x, color)| {
                        let rect = square(x, x, 20.0);
                        clipped(canvas, egui::Shape::rect_filled(rect, 0.0, color))
                    });
                let damage = renderer.prepare(
                    [SIZE, SIZE],
                    &ctx,
                    &mut egui::FullOutput {
                        shapes: shapes.into(),
                        pixels_per_point: 1.0,
                        ..Default::default()
                    },
                );
                let missed = if i < 2 {
                    DirtyRect {
                        min_x: 0,
                        min_y: 0,
                        max_x: SIZE,
                        max_y: SIZE,
                    }
                } else {
                    last_damage
                };
                let pixels = &mut buffers[i % 2];
                renderer.draw(&mut BufferMutRef::new(pixels, SIZE, SIZE), missed);
                last_damage = damage;
                let at = |x: u32| pixels[as_usize(x + x * SIZE)];
                assert_eq!(at(160), center.to_array(), "{caching:?}, frame {i}");
                assert_eq!(at(20), corners.to_array(), "{caching:?}, frame {i}");
                assert_eq!(at(300), corners.to_array(), "{caching:?}, frame {i}");
                assert_eq!(at(100), [0; 4], "{caching:?}, frame {i}");
            }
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
                            BufferState::LastFrame,
                            &egui::Context::default(),
                            &mut egui::FullOutput {
                                shapes: vec![clipped(canvas, mesh.clone().into())],
                                textures_delta: white_font_atlas(),
                                pixels_per_point: 1.0,
                                ..Default::default()
                            },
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
                    BufferState::LastFrame,
                    &egui::Context::default(),
                    &mut egui::FullOutput {
                        shapes: vec![translucent(), other.clone(), translucent()],
                        pixels_per_point: 1.0,
                        ..Default::default()
                    },
                );
            assert_eq!(pixels[30 + 30 * 128], [150, 0, 0, 192], "{caching:?}");
        }
    }
}
