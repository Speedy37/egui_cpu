//! An app that draws a simple image, and runs the commands of its standard input.

use egui::{
    Align2, Color32, Context, Rect, Vec2, ViewportBuilder, ViewportCommand, WindowLevel, pos2, vec2,
};
use egui_cpu::{Backend, Config};
use std::sync::{Arc, Mutex};

/// The size of the window, in pixels.
pub const SIZE: [u32; 2] = [320, 200];

/// The size of the squares in the corners.
const CORNER: u32 = 20;
const CORNERS: [(Align2, [u8; 4]); 4] = [
    (Align2::LEFT_TOP, [255, 0, 0, 255]),
    (Align2::RIGHT_TOP, [0, 255, 0, 255]),
    (Align2::LEFT_BOTTOM, [255, 255, 0, 255]),
    (Align2::RIGHT_BOTTOM, [255, 255, 255, 255]),
];

/// What the app draws: a color, and a square in each corner.
#[derive(Clone, Copy)]
pub struct Look {
    pub color: [u8; 4],
}

impl Look {
    pub fn pixel(self, x: u32, y: u32) -> [u8; 4] {
        let [width, height] = SIZE;
        let corner = match (
            x < CORNER,
            x >= width - CORNER,
            y < CORNER,
            y >= height - CORNER,
        ) {
            (true, _, true, _) => 0,
            (_, true, true, _) => 1,
            (true, _, _, true) => 2,
            (_, true, _, true) => 3,
            _ => return self.color,
        };
        CORNERS[corner].1
    }
}

struct App {
    look: Arc<Mutex<Look>>,
    /// Without the squares
    plain: bool,
    /// Whether the commands are read
    started: bool,
}

impl egui_cpu::App for App {
    fn update(&mut self, ctx: &Context, _: &mut Backend) {
        // The commands and the image are in pixels.
        ctx.set_pixels_per_point(1.0);
        // It is for the next frame.
        if ctx.pixels_per_point() == 1.0 && !self.started {
            self.started = true;
            let (ctx, look) = (ctx.clone(), self.look.clone());
            std::thread::spawn(move || {
                for line in std::io::stdin().lines() {
                    run_command(&ctx, &look, &line.unwrap());
                }
            });
        }
        let color = |[r, g, b, a]: [u8; 4]| Color32::from_rgba_unmultiplied(r, g, b, a);
        ctx.root_ui(|ui| {
            let rect = Rect::from_min_size(pos2(0.0, 0.0), vec2(SIZE[0] as f32, SIZE[1] as f32));
            let painter = ui.ctx().layer_painter(egui::LayerId::background());
            painter.rect_filled(rect, 0.0, color(self.look.lock().unwrap().color));
            if !self.plain {
                for (align, corner) in CORNERS {
                    let size = vec2(CORNER as f32, CORNER as f32);
                    painter.rect_filled(
                        align.align_size_within_rect(size, rect),
                        0.0,
                        color(corner),
                    );
                }
            }
        });
    }
}

/// `x y r g b a`, then `hidden`, `transparent` or `plain`.
pub fn run(args: &[String]) {
    let numbers: Vec<i32> = args.iter().map_while(|arg| arg.parse().ok()).collect();
    let option = |name: &str| args.iter().any(|arg| arg == name);
    let &[x, y, ref color @ ..] = numbers.as_slice() else {
        panic!("no position");
    };
    let look = Arc::new(Mutex::new(Look {
        color: parse_color(color),
    }));
    let plain = option("plain");
    let builder = ViewportBuilder::default()
        .with_title("egui_cpu window test")
        .with_inner_size([SIZE[0] as f32, SIZE[1] as f32])
        .with_position([x as f32, y as f32])
        .with_decorations(false)
        .with_window_level(WindowLevel::AlwaysOnTop)
        .with_visible(!option("hidden"))
        .with_transparent(option("transparent"));
    egui_cpu::run_app(Config::new().viewport_builder(builder), |_| App {
        look: look.clone(),
        plain,
        started: false,
    })
    .unwrap();
}

fn parse_color(color: &[i32]) -> [u8; 4] {
    let color: [i32; 4] = color.try_into().expect("a color");
    color.map(|v| v as u8)
}

fn run_command(ctx: &Context, look: &Mutex<Look>, line: &str) {
    let (name, args) = line.split_once(' ').unwrap_or((line, ""));
    let args: Vec<i32> = args
        .split_whitespace()
        .map(|arg| arg.parse().unwrap())
        .collect();
    match (name, args.as_slice()) {
        ("color", color) => {
            look.lock().unwrap().color = parse_color(color);
            ctx.request_repaint();
        }
        ("position", &[x, y]) => {
            // That of what the app draws: Windows keeps a pixel above it.
            let border = ctx.input(|i| {
                let viewport = i.viewport();
                match (viewport.inner_rect, viewport.outer_rect) {
                    (Some(inner), Some(outer)) => inner.min - outer.min,
                    _ => Vec2::ZERO,
                }
            });
            let position = pos2(x as f32, y as f32) - border;
            ctx.send_viewport_cmd(ViewportCommand::OuterPosition(position));
        }
        ("visible", &[visible]) => ctx.send_viewport_cmd(ViewportCommand::Visible(visible != 0)),
        ("close", []) => ctx.send_viewport_cmd(ViewportCommand::Close),
        _ => panic!("unknown command {line}"),
    }
}
