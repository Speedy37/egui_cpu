//! [`Caching::Tiles`](crate::Caching::Tiles): only the tiles whose content changed are
//! drawn again.
//!
//! The items of the paint jobs are the commands of the frame. The hash of a tile is the one of the commands touching
//! it, in paint order: whatever moved, appeared, left or was reordered changes it, without following the commands from
//! a frame to the next. The changed tiles are merged in rects, each one drawn as a small canvas of its own.

use alloc::vec::Vec;

use egui::Vec2;

use crate::{
    BufferMutRef, DirtyRect, RendererInner, TILE_SIZE, as_usize,
    hash::Hash64,
    job::{JobItem, PaintJob},
    render::draw_item,
};

/// Fewer dirty tiles than this are drawn without threads. Always with them in debug builds, for the tests to cover them.
#[cfg(feature = "rayon")]
const MIN_PARALLEL_TILES: usize = if cfg!(debug_assertions) { 1 } else { 16 };

/// The most threads drawing at the same time, the calling one included. Waking each one takes time every frame, about
/// 50 µs on WSL: with more of them, small changes get slower.
#[cfg(feature = "rayon")]
const MAX_JOBS: usize = 4;

struct Command {
    clip_rect: egui::Rect,
    /// The pixels it can touch
    rect: DirtyRect,
    hash: u64,
    item: JobItem,
}

impl Command {
    /// The tiles whose pixels are all replaced by an opaque box: their min x and y, and their end.
    fn covered_tiles(&self, canvas: DirtyRect) -> Option<[u32; 4]> {
        let JobItem::Box(shape) = &self.item else {
            return None;
        };
        let opaque = shape.opaque_rect()?;
        // The pixels whose center is in it. Those of `rect` are clipped.
        let min = |rect: u32, opaque: f32| rect.max((opaque - 0.5).ceil() as u32);
        let max = |rect: u32, opaque: f32| rect.min((opaque + 0.5).floor() as u32);
        let first_tile = |min: u32| min.div_ceil(TILE_SIZE);
        // The last tiles possibly end at the canvas.
        let end_tile = |max: u32, canvas: u32| {
            if max == canvas {
                max.div_ceil(TILE_SIZE)
            } else {
                max / TILE_SIZE
            }
        };
        let min_x = first_tile(min(self.rect.min_x, opaque.min.x));
        let min_y = first_tile(min(self.rect.min_y, opaque.min.y));
        let max_x = end_tile(max(self.rect.max_x, opaque.max.x), canvas.max_x);
        let max_y = end_tile(max(self.rect.max_y, opaque.max.y), canvas.max_y);
        (min_x < max_x && min_y < max_y).then_some([min_x, min_y, max_x, max_y])
    }
}

#[derive(Default)]
pub(crate) struct TileRender {
    commands: Vec<Command>,
    /// The size of the last frame, in pixels
    size: [u32; 2],
    /// The hash of each of its tiles, row by row
    hashes: Vec<u64>,
    /// Those of the frame before
    last_hashes: Vec<u64>,
    /// The tiles to draw, row by row
    dirty: Vec<bool>,
    /// The tiles entirely under an opaque box: what they contained doesn't matter.
    covered: Vec<bool>,
    tiles_wide: u32,
}

impl TileRender {
    /// Takes the commands of the frame, and returns the rects of the tiles that changed since the last frame: all of
    /// them with `redraw_all`.
    pub fn prepare(
        &mut self,
        inner: &RendererInner,
        canvas: DirtyRect,
        redraw_all: bool,
        paint_jobs: Vec<PaintJob>,
        pixels_per_point: f32,
    ) -> Vec<DirtyRect> {
        #[cfg(feature = "raster_stats")]
        let start = std::time::Instant::now();

        self.tiles_wide = canvas.max_x.div_ceil(TILE_SIZE);
        let tiles_tall = canvas.max_y.div_ceil(TILE_SIZE);
        core::mem::swap(&mut self.hashes, &mut self.last_hashes);
        self.hashes.clear();
        self.hashes
            .resize(as_usize(self.tiles_wide * tiles_tall), 0);

        self.commands.clear();
        let prepare = |mut job: PaintJob| {
            job.scale_to_pixels(pixels_per_point, inner.output_field_order);
            let clip_rect = job.clip_rect;
            let prepare_item = move |mut item: JobItem| {
                let (min, max) = item.prepare()?;
                let rect = DirtyRect::touched(min, max, &clip_rect).intersection(canvas)?;
                if rect.min_x >= rect.max_x || rect.min_y >= rect.max_y {
                    return None;
                }
                let mut hasher = Hash64::new();
                hasher.hash(rect.min_x, rect.min_y);
                hasher.hash(rect.max_x, rect.max_y);
                inner.hash_item(&mut hasher, &item);
                Some(Command {
                    clip_rect,
                    rect,
                    hash: hasher.finalize(),
                    item,
                })
            };
            job.items.into_iter().filter_map(prepare_item)
        };
        // Not in parallel: it takes less time than waking the threads.
        self.commands
            .extend(paint_jobs.into_iter().flat_map(prepare));

        for Command { rect, hash, .. } in &self.commands {
            for tile_y in rect.min_y / TILE_SIZE..rect.max_y.div_ceil(TILE_SIZE) {
                let row = tile_y * self.tiles_wide;
                let tiles = as_usize(row + rect.min_x / TILE_SIZE)
                    ..as_usize(row + rect.max_x.div_ceil(TILE_SIZE));
                for tile in &mut self.hashes[tiles] {
                    *tile = Hash64::resume(*tile, *hash);
                }
            }
        }

        self.covered.clear();
        self.covered.resize(self.hashes.len(), false);
        for command in &self.commands {
            let Some([min_x, min_y, max_x, max_y]) = command.covered_tiles(canvas) else {
                continue;
            };
            for tile_y in min_y..max_y {
                let row = tile_y * self.tiles_wide;
                self.covered[as_usize(row + min_x)..as_usize(row + max_x)].fill(true);
            }
        }

        let size = [canvas.max_x, canvas.max_y];
        self.dirty.clear();
        if redraw_all || self.size != size {
            self.dirty.resize(self.hashes.len(), true);
        } else {
            let changed = self
                .hashes
                .iter()
                .zip(&self.last_hashes)
                .map(|(a, b)| a != b);
            self.dirty.extend(changed);
        }
        self.size = size;

        let damage = self.dirty_rects(canvas);

        #[cfg(feature = "raster_stats")]
        inner.stats.prepare_tiles.mark(start);
        damage
    }

    /// Draw all the tiles of `redraw` too.
    pub fn extend_dirty(&mut self, redraw: DirtyRect) {
        if redraw.is_empty() {
            return;
        }
        for tile_y in redraw.min_y / TILE_SIZE..redraw.max_y.div_ceil(TILE_SIZE) {
            let row = tile_y * self.tiles_wide;
            self.dirty[as_usize(row + redraw.min_x / TILE_SIZE)
                ..as_usize(row + redraw.max_x.div_ceil(TILE_SIZE))]
                .fill(true);
        }
    }

    /// The runs of tiles of a row for which `filter` is true, given their index.
    fn runs(
        &self,
        canvas: DirtyRect,
        tile_y: u32,
        filter: impl Fn(usize) -> bool,
    ) -> impl Iterator<Item = DirtyRect> {
        let row = tile_y * self.tiles_wide;
        let mut tile_x = 0;
        core::iter::from_fn(move || {
            let matches = |tile_x: &u32| filter(as_usize(row + tile_x));
            let start = (tile_x..self.tiles_wide).find(matches)?;
            tile_x = (start..self.tiles_wide)
                .find(|tile_x| !matches(tile_x))
                .unwrap_or(self.tiles_wide);
            Some(DirtyRect {
                min_x: start * TILE_SIZE,
                min_y: tile_y * TILE_SIZE,
                max_x: (tile_x * TILE_SIZE).min(canvas.max_x),
                max_y: ((tile_y + 1) * TILE_SIZE).min(canvas.max_y),
            })
        })
    }

    /// The dirty tiles, as rects that don't overlap: the runs of each row, merged with the same one of the row above.
    fn dirty_rects(&self, canvas: DirtyRect) -> Vec<DirtyRect> {
        let mut rects: Vec<DirtyRect> = Vec::new();
        // Those that end at the row above
        let mut above = 0..0;
        for tile_y in 0..canvas.max_y.div_ceil(TILE_SIZE) {
            let row_start = rects.len();
            rects.extend(self.runs(canvas, tile_y, |tile| self.dirty[tile]));
            let same_runs = rects[above.clone()]
                .iter()
                .map(|r| (r.min_x, r.max_x))
                .eq(rects[row_start..].iter().map(|r| (r.min_x, r.max_x)));
            if same_runs {
                let max_y = ((tile_y + 1) * TILE_SIZE).min(canvas.max_y);
                rects.truncate(row_start);
                for rect in &mut rects[above.clone()] {
                    rect.max_y = max_y;
                }
            } else {
                above = row_start..rects.len();
            }
        }
        rects
    }

    /// Draws the dirty tiles, a row at a time for its pixels to stay in the cache of the CPU from an item to the next.
    pub fn draw(
        &self,
        inner: &RendererInner,
        buffer: &mut BufferMutRef,
        canvas: DirtyRect,
        is_new_zeroed: bool,
    ) {
        let (width, stride) = (buffer.width, buffer.stride);
        let rows = buffer
            .data
            .chunks_mut(as_usize(stride * TILE_SIZE))
            .zip(self.dirty.chunks_exact(as_usize(self.tiles_wide)))
            .zip(0u32..)
            // Only those with something to draw
            .filter(|((_, dirty), _)| dirty.contains(&true))
            .map(|((data, _), tile_y)| (data, tile_y));
        let draw_row = |(data, tile_y): (&mut [[u8; 4]], u32)| {
            let height = TILE_SIZE.min(canvas.max_y - tile_y * TILE_SIZE);
            let buffer = &mut BufferMutRef::with_stride(data, width, height, stride);
            if !is_new_zeroed {
                let to_clear = |tile: usize| self.dirty[tile] && !self.covered[tile];
                for rect in self.runs(canvas, tile_y, to_clear) {
                    buffer.clear_rect(DirtyRect {
                        min_y: 0,
                        max_y: rect.max_y - rect.min_y,
                        ..rect
                    });
                }
            }
            for rect in self.runs(canvas, tile_y, |tile| self.dirty[tile]) {
                self.draw_rect(inner, buffer, rect);
            }
        };

        #[cfg(feature = "rayon")]
        {
            let dirty_tiles = self.dirty.iter().filter(|dirty| **dirty).count();
            if dirty_tiles >= MIN_PARALLEL_TILES {
                let rows: Vec<_> = rows.collect();
                // A few jobs taking the rows in turns, to not wake all the threads
                let jobs = MAX_JOBS.min(rows.len());
                let rows = egui::mutex::Mutex::new(rows.into_iter());
                let work = || {
                    loop {
                        let row = rows.lock().next();
                        let Some(row) = row else { break };
                        draw_row(row);
                    }
                };
                rayon::in_place_scope(|scope| {
                    for _ in 1..jobs {
                        scope.spawn(|_| work());
                    }
                    work();
                });
                return;
            }
        }
        rows.for_each(draw_row);
    }

    /// Draws a rect of the canvas in a buffer starting at its first row.
    fn draw_rect(&self, inner: &RendererInner, buffer: &mut BufferMutRef, dirty: DirtyRect) {
        let offset = Vec2::new(0.0, -(dirty.min_y as f32));
        for command in &self.commands {
            if !command.rect.intersects(dirty) {
                continue;
            }
            let clip_rect = command
                .clip_rect
                .intersect(dirty.to_egui_rect())
                .translate(offset);
            draw_item(
                inner.simd_level,
                &inner.textures,
                buffer,
                &clip_rect,
                &command.item,
                offset,
                inner.allow_raster_opt,
                inner.convert_tris_to_rects,
                #[cfg(all(feature = "raster_stats", not(feature = "rayon")))]
                &inner.stats,
            );
        }
    }
}
