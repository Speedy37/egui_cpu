//! Random frames, each one a few edits after the last: what the caches draw is what a full redraw draws.

use egui::{
    Color32, ColorImage, Context, FontId, Mesh, Pos2, RawInput, Rect, Shape, Stroke, StrokeKind,
    TextureHandle, TextureOptions, TexturesDelta, Vec2,
    epaint::{ClippedShape, Shadow},
    pos2, vec2,
};
use egui_software_backend::{
    BufferMutRef, BufferState, ColorFieldOrder, DirtyRect, EguiSoftwareRender,
    SoftwareRenderCaching,
};

const SEEDS: u32 = 150;
const FRAMES: usize = 25;

/// xorshift32
struct Rng(u32);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        self.next() as usize % n
    }

    fn one_in(&mut self, n: usize) -> bool {
        self.below(n) == 0
    }

    /// Often a whole number, else a multiple of 1/4: edges on pixel centers too
    fn coord(&mut self, min: i32, max: i32) -> f32 {
        let whole = (min + self.below((max - min) as usize) as i32) as f32;
        if self.one_in(3) {
            whole + 0.25 * self.below(4) as f32
        } else {
            whole
        }
    }

    fn color(&mut self) -> Color32 {
        let alpha = [255, 255, 128, 40][self.below(4)];
        let [r, g, b, _] = self.next().to_le_bytes();
        Color32::from_rgba_unmultiplied(r, g, b, alpha)
    }
}

#[derive(Clone, Debug)]
enum Kind {
    Rect { radius: u8, stroke: f32 },
    Circle,
    Line,
    Shadow { blur: u8 },
    Text(&'static str),
    Image(usize),
    Gradient(Color32),
}

#[derive(Clone, Debug)]
struct Item {
    kind: Kind,
    pos: Pos2,
    size: Vec2,
    color: Color32,
    clip: Rect,
}

impl Item {
    fn random(rng: &mut Rng) -> Self {
        let kind = match rng.below(7) {
            0 => Kind::Rect {
                radius: rng.below(10) as u8,
                stroke: rng.below(3) as f32,
            },
            1 => Kind::Circle,
            2 => Kind::Line,
            3 => Kind::Shadow {
                blur: rng.below(20) as u8,
            },
            4 => Kind::Text(["Hello", "egui", "A longer text\non two lines"][rng.below(3)]),
            5 => Kind::Image(rng.below(2)),
            _ => Kind::Gradient(rng.color()),
        };
        Self {
            kind,
            pos: random_pos(rng),
            size: vec2(rng.coord(1, 90), rng.coord(1, 90)),
            color: rng.color(),
            clip: random_clip(rng),
        }
    }

    fn shape(&self, ctx: &Context, textures: &[TextureHandle]) -> ClippedShape {
        let rect = Rect::from_min_size(self.pos, self.size);
        let shape = match &self.kind {
            Kind::Rect { radius, stroke } => Shape::Rect(egui::epaint::RectShape::new(
                rect,
                *radius,
                self.color,
                Stroke::new(*stroke, Color32::from_black_alpha(100)),
                StrokeKind::Inside,
            )),
            Kind::Circle => Shape::circle_filled(rect.center(), 0.5 * self.size.x, self.color),
            Kind::Line => Shape::line_segment([rect.min, rect.max], Stroke::new(1.5, self.color)),
            Kind::Shadow { blur } => Shadow {
                offset: [2, 4],
                blur: *blur,
                spread: 1,
                color: self.color,
            }
            .as_shape(rect, 4)
            .into(),
            Kind::Text(text) => ctx.fonts_mut(|fonts| {
                Shape::text(
                    fonts,
                    self.pos,
                    egui::Align2::LEFT_TOP,
                    text,
                    FontId::proportional(8.0 + 0.2 * self.size.y),
                    self.color,
                )
            }),
            Kind::Image(texture) => Shape::image(
                textures[*texture].id(),
                rect,
                Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0)),
                self.color,
            ),
            Kind::Gradient(end) => {
                let mut mesh = Mesh::default();
                mesh.add_colored_rect(rect, self.color);
                mesh.vertices[2].color = *end;
                mesh.vertices[3].color = *end;
                mesh.into()
            }
        };
        ClippedShape {
            clip_rect: self.clip,
            shape,
            transform_after_tessellation: Default::default(),
        }
    }
}

/// Partly out of the canvas too
fn random_pos(rng: &mut Rng) -> Pos2 {
    pos2(rng.coord(-40, 200), rng.coord(-40, 180))
}

fn random_clip(rng: &mut Rng) -> Rect {
    if rng.one_in(3) {
        Rect::from_min_size(Pos2::ZERO, vec2(200.0, 200.0))
    } else {
        Rect::from_min_size(random_pos(rng), vec2(rng.coord(1, 150), rng.coord(1, 150)))
    }
}

fn random_image(rng: &mut Rng, size: usize) -> ColorImage {
    let (a, b) = (rng.color(), rng.color());
    let pixels = (0..size * size)
        .map(|i| {
            if (i % size + i / size).is_multiple_of(2) {
                a
            } else {
                b
            }
        })
        .collect();
    ColorImage::new([size, size], pixels)
}

/// A random change of the scene
fn edit(rng: &mut Rng, items: &mut Vec<Item>, textures: &mut [TextureHandle]) -> String {
    if items.is_empty() || (items.len() < 12 && rng.one_in(5)) {
        let at = rng.below(items.len() + 1);
        items.insert(at, Item::random(rng));
        return format!("insert {at}");
    }
    let i = rng.below(items.len());
    match rng.below(9) {
        0 => {
            items.remove(i);
            format!("remove {i}")
        }
        1 | 2 => {
            let to = rng.below(items.len());
            let item = items.remove(i);
            items.insert(to, item);
            format!("reorder {i} to {to}")
        }
        3 => {
            let to = rng.below(items.len() + 1);
            let item = items[i].clone();
            items.insert(to, item);
            format!("duplicate {i} at {to}")
        }
        4 => {
            // The diagonal keeps x - y
            let step = rng.coord(-30, 30);
            items[i].pos += Vec2::splat(step);
            format!("move {i} by {step} along the diagonal")
        }
        5 => {
            items[i].pos = random_pos(rng);
            format!("move {i}")
        }
        6 => {
            items[i].clip = random_clip(rng);
            format!("clip {i}")
        }
        7 => {
            items[i].color = rng.color();
            format!("color {i}")
        }
        _ => {
            let t = rng.below(textures.len());
            if rng.one_in(2) {
                textures[t].set(random_image(rng, 8), TextureOptions::NEAREST);
                format!("set texture {t}")
            } else {
                let image = random_image(rng, 4);
                textures[t].set_partial([2, 1], image, TextureOptions::NEAREST);
                format!("set texture {t} partially")
            }
        }
    }
}

/// A buffer of a swap chain.
struct Buffer {
    pixels: Vec<[u8; 4]>,
    /// What changed since the last frame drawn in it, before the current one.
    missed: DirtyRect,
}

fn union(a: DirtyRect, b: DirtyRect) -> DirtyRect {
    match (a.is_empty(), b.is_empty()) {
        (true, _) => b,
        (_, true) => a,
        _ => a.union(b),
    }
}

/// How a frame is drawn.
#[derive(Clone, Copy, Debug)]
enum Way {
    /// In a new buffer, with this state
    New(BufferState),
    /// In the buffer of the frame before, with [`BufferState::LastFrame`]
    Again,
    /// In this buffer of the swap chain, with `prepare` and `draw`
    SwapChain(usize),
    /// Prepared, but without a buffer to draw it in
    Skipped,
}

/// Whether all the frames are drawn with [`BufferState::Unknown`], or each one in a random way.
fn fuzz(caching: SoftwareRenderCaching, always_copy: bool, seed: u32) {
    // Spread the small seeds, never 0
    let rng = &mut Rng(seed.wrapping_mul(0x9e37_79b9) | 1);
    let pixels_per_point = [1.0, 1.0, 1.25, 1.5][rng.below(4)];
    let ctx = Context::default();
    ctx.set_pixels_per_point(pixels_per_point);
    let new = |caching| EguiSoftwareRender::new(ColorFieldOrder::Rgba).with_caching(caching);
    let mut renderer = new(caching);
    // Its cache is cleared before each frame
    let mut full = new(caching);
    let mut direct = new(SoftwareRenderCaching::Direct);

    let mut size = (200, 160);
    // Starting with garbage: every pixel must be drawn.
    let new_buffers = |(width, height): (u32, u32)| {
        [[1, 2, 3, 4], [90, 80, 70, 60], [255; 4]].map(|garbage| Buffer {
            pixels: vec![garbage; (width * height) as usize],
            missed: DirtyRect {
                min_x: 0,
                min_y: 0,
                max_x: width,
                max_y: height,
            },
        })
    };
    let mut buffers = new_buffers(size);
    let mut last = 0;
    let mut items = Vec::new();
    let mut textures = Vec::new();
    let mut history = Vec::new();

    for frame in 0..FRAMES {
        ctx.begin_pass(RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(200.0, 160.0))),
            ..Default::default()
        });
        let mut edits = Vec::new();
        if frame == 0 {
            textures = (0..2)
                .map(|i| {
                    let image = random_image(rng, 8);
                    ctx.load_texture(format!("{i}"), image, TextureOptions::NEAREST)
                })
                .collect();
            items = (0..4 + rng.below(6)).map(|_| Item::random(rng)).collect();
        } else {
            // None: an unchanged frame
            for _ in 0..rng.below(4) {
                edits.push(edit(rng, &mut items, &mut textures));
            }
            if rng.one_in(12) {
                size = (1 + rng.below(200) as u32, 1 + rng.below(160) as u32);
                buffers = new_buffers(size);
                edits.push(format!("resize to {size:?}"));
            }
        }
        let shapes: Vec<_> = items.iter().map(|i| i.shape(&ctx, &textures)).collect();
        let mut output = ctx.end_pass();
        let mut delta = core::mem::take(&mut output.textures_delta);

        let (width, height) = size;
        let zeroed = || vec![[0; 4]; (width * height) as usize];
        let reference = |renderer: &mut EguiSoftwareRender, delta: &TexturesDelta| {
            let mut pixels = zeroed();
            renderer.clear_cache();
            renderer.render(
                &mut BufferMutRef::new(&mut pixels, width, height),
                BufferState::LastFrame,
                &ctx,
                &mut egui::FullOutput {
                    shapes: shapes.clone(),
                    textures_delta: delta.clone(),
                    pixels_per_point,
                    ..Default::default()
                },
            );
            pixels
        };
        let expected = reference(&mut full, &delta);
        let expected_direct = reference(&mut direct, &delta);

        let way = match rng.below(12) {
            _ if always_copy => Way::New(BufferState::Unknown),
            0 => Way::New(BufferState::Unknown),
            1 => Way::New(BufferState::Blend),
            2 => Way::Skipped,
            3..=6 => Way::Again,
            _ => Way::SwapChain(rng.below(3)),
        };
        history.push(format!("frame {frame}, {way:?}: {edits:?}"));
        let mut render = |pixels: &mut Vec<[u8; 4]>, state| {
            renderer.render(
                &mut BufferMutRef::new(pixels, width, height),
                state,
                &ctx,
                &mut egui::FullOutput {
                    shapes: shapes.clone(),
                    textures_delta: core::mem::take(&mut delta),
                    pixels_per_point,
                    ..Default::default()
                },
            )
        };
        let mut new_pixels = zeroed();
        let damage = match way {
            Way::New(state) => {
                if state == BufferState::Unknown {
                    new_pixels.fill([9; 4]);
                }
                render(&mut new_pixels, state)
            }
            Way::Again => render(&mut buffers[last].pixels, BufferState::LastFrame),
            Way::SwapChain(_) | Way::Skipped => renderer.prepare(
                [width, height],
                &ctx,
                &mut egui::FullOutput {
                    shapes: shapes.clone(),
                    textures_delta: core::mem::take(&mut delta),
                    pixels_per_point,
                    ..Default::default()
                },
            ),
        };
        if let Way::Skipped = way {
            continue;
        }
        if let Way::SwapChain(index) = way {
            let buffer = &mut buffers[index];
            renderer.draw(
                &mut BufferMutRef::new(&mut buffer.pixels, width, height),
                buffer.missed,
            );
            last = index;
        }
        for buffer in &mut buffers {
            buffer.missed = union(buffer.missed, damage);
        }
        let pixels = if let Way::New(_) = way {
            &new_pixels
        } else {
            buffers[last].missed = DirtyRect::new_empty();
            &buffers[last].pixels
        };

        // Rounding errors only: the interpolation of the colors starts at the redrawn pixels, 1 level for each of the
        // primitives on a pixel.
        let differs =
            |(a, b): (&[u8; 4], &[u8; 4])| a.iter().zip(b).any(|(a, b)| a.abs_diff(*b) > 3);
        for (name, expected) in [("a full redraw", &expected), ("Direct", &expected_direct)] {
            let count = pixels.iter().zip(expected).filter(|p| differs(*p)).count();
            if let Some(at) = pixels.iter().zip(expected).position(differs) {
                panic!(
                    "seed {seed}, {caching:?}: {count} pixels differ from {name}, the first at {}, {}: {:?} instead \
                     of {:?}\n{}\n{items:#?}",
                    at % width as usize,
                    at / width as usize,
                    pixels[at],
                    expected[at],
                    history.join("\n"),
                );
            }
        }
    }
}

fn fuzz_all(caching: SoftwareRenderCaching) {
    for seed in 0..SEEDS {
        fuzz(caching, seed % 4 == 0, seed);
    }
}

#[test]
fn tiles_match_full_redraws() {
    fuzz_all(SoftwareRenderCaching::Tiles);
}

#[test]
fn direct_matches_full_redraws() {
    fuzz_all(SoftwareRenderCaching::Direct);
}

/// The mode changed while running: each one has the textures set, and updated, while the others were used.
#[test]
fn switching_modes_keeps_the_textures() {
    const MODES: &[SoftwareRenderCaching] =
        &[SoftwareRenderCaching::Tiles, SoftwareRenderCaching::Direct];
    const SIZE: [u32; 2] = [200, 60];

    let ctx = Context::default();
    let renderer = |mode| EguiSoftwareRender::new(ColorFieldOrder::Bgra).with_caching(mode);
    let mut switched = renderer(MODES[0]);
    let mut fixed: Vec<_> = MODES.iter().map(|&mode| renderer(mode)).collect();
    let draw = |renderer: &mut EguiSoftwareRender, output: &egui::FullOutput| {
        let mut pixels = vec![[0; 4]; (SIZE[0] * SIZE[1]) as usize];
        renderer.render(
            &mut BufferMutRef::new(&mut pixels, SIZE[0], SIZE[1]),
            BufferState::Unknown,
            &ctx,
            &mut egui::FullOutput {
                shapes: output.shapes.clone(),
                textures_delta: output.textures_delta.clone(),
                pixels_per_point: 1.0,
                ..Default::default()
            },
        );
        pixels
    };

    // New glyphs at every frame: the font atlas is updated.
    for (frame, text) in ["abc", "defg", "hijk", "lmno", "pqrs", "tuvw", "xyz"]
        .into_iter()
        .enumerate()
    {
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(200.0, 60.0))),
            ..Default::default()
        };
        let mut output = ctx.run_ui(input, |ui| {
            ui.heading(text);
        });
        let mode = frame % MODES.len();
        switched.set_caching(MODES[mode]);
        let got = draw(&mut switched, &output);
        assert!(got.iter().any(|p| *p != got[0]), "{text} is drawn");
        for (i, renderer) in fixed.iter_mut().enumerate() {
            let expected = draw(renderer, &output);
            assert!(
                i != mode || got == expected,
                "frame {frame}: {:?} after another mode",
                MODES[mode]
            );
        }
        output.textures_delta.clear();
    }
}
