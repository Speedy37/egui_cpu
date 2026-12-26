//! [`SoftwareRenderCaching::Tiles`](crate::SoftwareRenderCaching::Tiles): only the tiles whose content changed are
//! drawn again.
//!
//! The items of the paint jobs are the commands of the frame. The hash of a tile is the one of the commands touching
//! it, in paint order: whatever moved, appeared, left or was reordered changes it, without following the commands from
//! a frame to the next. The changed tiles are merged in rects, each one drawn as a small canvas of its own.

use alloc::vec::Vec;

use egui::Vec2;

use crate::{
    BufferMutRef, DirtyRect, EguiSoftwareRenderInner, TILE_SIZE, as_usize,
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

/// The tiles of the last frame drawn in a buffer.
#[derive(Default)]
struct BufferTiles {
    /// The size of the buffer, in pixels
    size: [u32; 2],
    hashes: Vec<u64>,
}

#[derive(Default)]
pub(crate) struct TileRender {
    commands: Vec<Command>,
    buffers: [BufferTiles; 3],
    /// Those of the frame being prepared
    hashes: Vec<u64>,
    /// The tiles to draw, row by row
    dirty: Vec<bool>,
    tiles_wide: u32,
}

impl TileRender {
    /// Takes the commands of the frame, and returns the bounds of the tiles that changed since the last frame of this
    /// buffer: all of them for a zeroed one.
    pub fn prepare(
        &mut self,
        inner: &EguiSoftwareRenderInner,
        canvas: DirtyRect,
        buffer_index: usize,
        is_new_zeroed: bool,
        paint_jobs: Vec<PaintJob>,
        pixels_per_point: f32,
    ) -> DirtyRect {
        #[cfg(feature = "raster_stats")]
        let start = std::time::Instant::now();

        self.tiles_wide = canvas.max_x.div_ceil(TILE_SIZE);
        let tiles_tall = canvas.max_y.div_ceil(TILE_SIZE);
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

        let buffer = &mut self.buffers[buffer_index];
        let size = [canvas.max_x, canvas.max_y];
        self.dirty.clear();
        if is_new_zeroed || buffer.size != size {
            self.dirty.resize(self.hashes.len(), true);
        } else {
            let changed = self.hashes.iter().zip(&buffer.hashes).map(|(a, b)| a != b);
            self.dirty.extend(changed);
        }
        buffer.size = size;
        buffer.hashes.clone_from(&self.hashes);

        let damage = self
            .dirty_rects(canvas)
            .into_iter()
            .reduce(|a, b| a.union(b))
            .unwrap_or(DirtyRect::new_empty());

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

    /// The dirty tiles, as rects that don't overlap: the runs of each row, merged with the same one of the row above.
    fn dirty_rects(&self, canvas: DirtyRect) -> Vec<DirtyRect> {
        let mut rects: Vec<DirtyRect> = Vec::new();
        // Those that end at the row above
        let mut above = 0..0;
        for (tile_y, row) in (0..).zip(self.dirty.chunks_exact(as_usize(self.tiles_wide))) {
            let min_y = tile_y * TILE_SIZE;
            let max_y = (min_y + TILE_SIZE).min(canvas.max_y);
            let row_start = rects.len();
            let mut tile_x = 0;
            for run in row.chunk_by(|a, b| a == b) {
                let min_x = tile_x * TILE_SIZE;
                tile_x += run.len() as u32;
                if !run[0] {
                    continue;
                }
                rects.push(DirtyRect {
                    min_x,
                    min_y,
                    max_x: (tile_x * TILE_SIZE).min(canvas.max_x),
                    max_y,
                });
            }
            let same_runs = rects[above.clone()]
                .iter()
                .map(|r| (r.min_x, r.max_x))
                .eq(rects[row_start..].iter().map(|r| (r.min_x, r.max_x)));
            if same_runs {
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

    pub fn draw(
        &self,
        inner: &EguiSoftwareRenderInner,
        buffer: &mut BufferMutRef,
        canvas: DirtyRect,
        is_new_zeroed: bool,
    ) {
        let rects = self.dirty_rects(canvas);
        #[cfg(feature = "rayon")]
        {
            let dirty_tiles = self.dirty.iter().filter(|dirty| **dirty).count();
            if dirty_tiles >= MIN_PARALLEL_TILES {
                let (width, stride) = (buffer.width, buffer.stride);
                // Only the bands with something to draw
                let bands: Vec<_> = buffer
                    .data
                    .chunks_mut(as_usize(stride * TILE_SIZE))
                    .zip(0u32..)
                    .filter_map(|(data, band)| {
                        let min_y = band * TILE_SIZE;
                        // The last row possibly ends at `width`
                        let height = (data.len() as u32).div_ceil(stride);
                        let rect = DirtyRect {
                            min_x: 0,
                            min_y,
                            max_x: width,
                            max_y: (min_y + height).min(canvas.max_y),
                        };
                        (rect.min_y < rect.max_y && rects.iter().any(|r| r.intersects(rect)))
                            .then_some((data, height, rect))
                    })
                    .collect();
                let draw_band = |(data, height, band): (&mut [[u8; 4]], u32, DirtyRect)| {
                    let buffer = &mut BufferMutRef::with_stride(data, width, height, stride);
                    for rect in &rects {
                        if rect.intersects(band)
                            && let Some(rect) = rect.intersection(band)
                        {
                            self.draw_rect(inner, buffer, band.min_y, rect, is_new_zeroed);
                        }
                    }
                };
                // A few jobs taking the bands in turns, to not wake all the threads
                let jobs = MAX_JOBS.min(bands.len());
                let bands = egui::mutex::Mutex::new(bands.into_iter());
                let work = || {
                    loop {
                        let band = bands.lock().next();
                        let Some(band) = band else { break };
                        draw_band(band);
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
        for rect in rects {
            self.draw_rect(inner, buffer, 0, rect, is_new_zeroed);
        }
    }

    /// Draws a rect of the canvas in a buffer starting at its row `min_y`.
    fn draw_rect(
        &self,
        inner: &EguiSoftwareRenderInner,
        buffer: &mut BufferMutRef,
        min_y: u32,
        dirty: DirtyRect,
        is_new_zeroed: bool,
    ) {
        let offset = Vec2::new(0.0, -(min_y as f32));
        if !is_new_zeroed {
            buffer.clear_rect(DirtyRect {
                min_y: dirty.min_y - min_y,
                max_y: dirty.max_y - min_y,
                ..dirty
            });
        }
        for command in &self.commands {
            if !command.rect.intersects(dirty) {
                continue;
            }
            let clip_rect = command
                .clip_rect
                .intersect(dirty.to_egui_rect())
                .translate(offset);
            let low_precision = command.rect.width() > 4096 || command.rect.height() > 4096;
            let draw = if low_precision {
                draw_item::<2>
            } else {
                draw_item::<8>
            };
            draw(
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
