//! Draws the screenshot of the README without a window, and prints the time and the memory it takes, in 4K too:
//!
//! `cargo run --release --example screenshot -- demo.png`, with `--features rayon` for several threads.

use egui::{Context, FullOutput, Id, Pos2, RawInput, Rect, Shape, TexturesDelta, pos2, vec2};
use egui_cpu::{BufferMutRef, BufferState, ColorFieldOrder, Renderer};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
    time::Instant,
};

/// In points
const SIZE: egui::Vec2 = vec2(1536.0, 864.0);

/// Where the list of windows starts
const LIST_X: f32 = SIZE.x - 170.0;

/// The windows of the egui demo to show, from the back to the front, and where.
const WINDOWS: &[(&str, Pos2)] = &[
    ("↕️ Scrolling", pos2(330.0, 520.0)),
    ("⌨️ Code Example", pos2(340.0, 36.0)),
    ("About egui", pos2(16.0, 36.0)),
    ("Tessellation Test", pos2(905.0, 40.0)),
    ("↔️ Sliders", pos2(36.0, 84.0)),
    ("🗄️ Widget Gallery", pos2(530.0, 70.0)),
    ("✨ Misc Demos", pos2(700.0, 420.0)),
    ("♫ Dancing Strings", pos2(300.0, 590.0)),
];

struct Demo {
    ctx: Context,
    demo: egui_demo_lib::DemoWindows,
    /// Those of all the frames, as only the last one is drawn
    textures: TexturesDelta,
    frames: u32,
    size: egui::Vec2,
}

impl Demo {
    fn new(pixels_per_point: f32) -> Self {
        let ctx = Context::default();
        egui_extras::install_image_loaders(&ctx);
        ctx.set_pixels_per_point(pixels_per_point);
        // The color emojis, before the monochrome ones
        let mut fonts = egui::FontDefinitions::default();
        let emojis = include_bytes!("../tests/fonts/Twemoji.Mozilla.ttf");
        let emojis = egui::FontData::from_static(emojis);
        fonts.font_data.insert("twemoji".to_owned(), emojis.into());
        for family in fonts.families.values_mut() {
            family.insert(1.min(family.len()), "twemoji".to_owned());
        }
        ctx.set_fonts(fonts);
        Self {
            ctx,
            demo: Default::default(),
            textures: Default::default(),
            frames: 0,
            // Higher until the windows are open, to show all of their list
            size: vec2(SIZE.x, 2.0 * SIZE.y),
        }
    }

    fn run(&mut self, events: Vec<egui::Event>) -> Vec<egui::epaint::ClippedShape> {
        self.frames += 1;
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, self.size)),
            time: Some(f64::from(self.frames) / 60.0),
            events,
            ..Default::default()
        };
        let output = self.ctx.run_ui(input, |ui| {
            let background = ui.visuals().panel_fill;
            ui.painter().rect_filled(ui.max_rect(), 0.0, background);
            self.demo.ui(ui);
        });
        self.textures.append(output.textures_delta);
        output.shapes
    }

    /// Clicks the text of the list of windows.
    fn click(&mut self, name: &str) {
        let shapes = self.run(vec![]);
        let pos = shapes
            .iter()
            .find_map(|shape| match &shape.shape {
                // Not the title of the window
                Shape::Text(text) if text.galley.text() == name && text.pos.x > LIST_X => {
                    Some(text.visual_bounding_rect().center())
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("no {name} in the list"));
        let button = |pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: Default::default(),
        };
        self.run(vec![egui::Event::PointerMoved(pos), button(true)]);
        self.run(vec![button(false), egui::Event::PointerGone]);
    }
}

/// Counts the allocated bytes.
struct Counter;

static ALLOCATED: AtomicUsize = AtomicUsize::new(0);
/// The most at the same time, since the start of the last [`measure_peak`]
static PEAK: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static COUNTER: Counter = Counter;

// SAFETY: only forwards to the system allocator.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let allocated = ALLOCATED.fetch_add(layout.size(), Relaxed) + layout.size();
        PEAK.fetch_max(allocated, Relaxed);
        // SAFETY: the caller respects the contract, which is the same.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        ALLOCATED.fetch_sub(layout.size(), Relaxed);
        // SAFETY: the caller respects the contract, which is the same.
        unsafe { System.dealloc(ptr, layout) }
    }
}

/// The most that `run` allocates at the same time, in bytes
fn measure_peak(run: impl FnOnce()) -> usize {
    let before = ALLOCATED.load(Relaxed);
    PEAK.store(before, Relaxed);
    run();
    PEAK.load(Relaxed) - before
}

const RUNS: usize = 200;

/// The median time of a run, in milliseconds
fn time<T>(inputs: Vec<T>, mut run: impl FnMut(T)) -> f64 {
    let mut times: Vec<_> = inputs
        .into_iter()
        .map(|input| {
            let start = Instant::now();
            run(input);
            start.elapsed()
        })
        .collect();
    times.sort();
    times[times.len() / 2].as_secs_f64() * 1e3
}

/// Draws the scene and prints the times, returns the pixels.
fn draw(width: u32, height: u32) -> Vec<[u8; 4]> {
    let pixels_per_point = width as f32 / SIZE.x;
    let mut demo = Demo::new(pixels_per_point);
    demo.run(vec![]);
    // Those open by default
    for name in ["About egui", "⌨️ Code Example", "🗄️ Widget Gallery"] {
        demo.click(name);
    }
    for (name, pos) in WINDOWS {
        demo.click(name);
        let id = Id::unique(Some(std::borrow::Cow::Borrowed(*name)));
        let mut area = egui::AreaState::load(&demo.ctx, id).expect("an open window");
        area.set_left_top_pos(*pos);
        let layer = egui::LayerId::new(egui::Order::Middle, id);
        demo.ctx.memory_mut(|memory| {
            memory.areas_mut().set_state(layer, area);
        });
        demo.ctx.move_to_top(layer);
    }
    demo.size = SIZE;
    // The end of the animations
    for _ in 0..60 {
        demo.run(vec![]);
    }
    // Only the strings move from one to the other.
    let frames = [demo.run(vec![]), demo.run(vec![])];

    let mut renderer = Renderer::new(ColorFieldOrder::Rgba);
    let mut pixels = vec![[0; 4]; (width * height) as usize];
    let mut textures = core::mem::take(&mut demo.textures);
    let mut render = |renderer: &mut Renderer, shapes: Vec<_>| {
        renderer.render(
            &mut BufferMutRef::new(&mut pixels, width, height),
            BufferState::LastFrame,
            &demo.ctx,
            &mut FullOutput {
                shapes,
                textures_delta: core::mem::take(&mut textures),
                pixels_per_point,
                ..Default::default()
            },
        );
    };
    render(&mut renderer, frames[0].clone());

    // Cloned before, for it not to be timed
    let copies: Vec<_> = frames[1..].iter().cycle().take(RUNS).cloned().collect();
    let all = time(copies, |shapes| {
        renderer.clear_cache();
        render(&mut renderer, shapes);
    });
    let copies: Vec<_> = frames.iter().cycle().take(RUNS).cloned().collect();
    let changes = time(copies, |shapes| render(&mut renderer, shapes));

    // The most the renderer has at the same time: what a frame adds to what is kept from the one before. The given
    // shapes are already allocated.
    let shapes = frames[0].clone();
    let added = measure_peak(|| render(&mut renderer, shapes));
    // The frame of the screenshot
    render(&mut renderer, frames[1].clone());
    let allocated = ALLOCATED.load(Relaxed);
    drop(renderer);
    let kept = allocated - ALLOCATED.load(Relaxed);

    let mb = |bytes: usize| bytes as f64 / 1e6;
    println!("{width}x{height}");
    println!("  everything drawn: {all:.2} ms");
    println!("  only the strings: {changes:.2} ms");
    println!("  memory of the renderer: {:.1} MB", mb(kept + added));
    println!(
        "  and of the image: {:.1} MB",
        mb(size_of_val(pixels.as_slice()))
    );
    pixels
}

fn main() {
    let (width, height) = (1920, 1080);
    let pixels = draw(width, height);
    draw(2 * width, 2 * height);

    if let Some(path) = std::env::args().nth(1) {
        let color = image::ColorType::Rgba8;
        image::save_buffer(&path, pixels.as_flattened(), width, height, color)
            .expect("the image can be written");
        println!("saved {path}");
    }
}
