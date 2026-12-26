use argh::{FromArgValue, FromArgs};
use egui_demo_lib::ColorTest;
use egui_software_backend::{
    BufferMutRef, BufferState, ColorFieldOrder, DirtyRect, EguiSoftwareRender,
    SoftwareRenderCaching,
};
use pixel_surface::{Alpha, Rect, Surface};
use std::rc::Rc;
use std::time::{Duration, Instant};
use winit::event::{Event, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::Window;

use crate::winit_app::WinitApp;

#[path = "../examples/utils/winit_app.rs"]
mod winit_app;

#[derive(FromArgValue)]
enum CachingArg {
    Tiles,
    Direct,
    #[cfg(feature = "vello_cpu")]
    VelloCpu,
}

#[derive(FromArgs)]
/// `bevy` example
struct Args {
    /// disable raster optimizations. Rasterize everything with triangles, always calculate vertex colors, uvs, use
    /// bilinear everywhere, etc... Things should look the same with this set to true while rendering faster.
    #[argh(switch)]
    no_opt: bool,

    /// disable attempts to optimize by converting suitable triangle pairs into rectangles for faster rendering.
    /// Things should look the same with this set to true while rendering faster.
    #[argh(switch)]
    no_rect: bool,

    /// select the caching mode it starts with, defaults to Tiles
    #[argh(option)]
    caching: Option<CachingArg>,
}

/// The modes to choose from while it runs.
const MODES: &[SoftwareRenderCaching] = &[
    SoftwareRenderCaching::Tiles,
    SoftwareRenderCaching::Direct,
    #[cfg(feature = "vello_cpu")]
    SoftwareRenderCaching::VelloCpu,
];

/// The window to change the mode and see what it costs.
struct Controls {
    caching: SoftwareRenderCaching,
    continuous: bool,
    /// Of the frames since the last update of `text`: the time to draw them, in seconds, and the part of the window
    /// that changed
    frames: Vec<(f32, f32)>,
    text: String,
    updated_at: Instant,
}

impl Controls {
    fn ui(&mut self, ctx: &egui::Context) {
        egui::Window::new("Renderer")
            .default_pos([20.0, 60.0])
            .resizable(false)
            .show(ctx, |ui| {
                for &mode in MODES {
                    ui.radio_value(&mut self.caching, mode, format!("{mode:?}"));
                }
                ui.checkbox(&mut self.continuous, "Redraw continuously");
                ui.label(&self.text);
            });
    }

    /// Updates the text a few times per second, to be readable and to not measure mostly itself.
    fn add_frame(&mut self, secs: f32, changed: f32) {
        self.frames.push((secs, changed));
        if self.updated_at.elapsed() < Duration::from_millis(250) {
            return;
        }
        let count = self.frames.len() as f32;
        let (secs, changed) = self
            .frames
            .drain(..)
            .fold((0.0, 0.0), |sum, frame| (sum.0 + frame.0, sum.1 + frame.1));
        self.text = format!(
            "Draw {:.2} ms, {:.0}% changed",
            1000.0 * secs / count,
            100.0 * changed / count
        );
        self.updated_at = Instant::now();
    }
}

struct AppState {
    surface: Surface<Rc<Window>>,
    /// The size of the last frame, which redraws everything when it changes.
    size: Option<(u32, u32)>,
    egui_ctx: egui::Context,
    egui_winit: egui_winit::State,
}

fn main() {
    let args: Args = argh::from_env();

    let mut egui_demo = egui_demo_lib::DemoWindows::default();
    let mut egui_color_test = ColorTest::default();
    let caching = match args.caching {
        Some(CachingArg::Tiles) | None => SoftwareRenderCaching::Tiles,
        Some(CachingArg::Direct) => SoftwareRenderCaching::Direct,
        #[cfg(feature = "vello_cpu")]
        Some(CachingArg::VelloCpu) => SoftwareRenderCaching::VelloCpu,
    };
    let color_order = if cfg!(target_os = "android") {
        ColorFieldOrder::Rgba
    } else {
        ColorFieldOrder::Bgra
    };
    let mut egui_software_render = EguiSoftwareRender::new(color_order)
        .with_allow_raster_opt(!args.no_opt)
        .with_convert_tris_to_rects(!args.no_rect)
        .with_caching(caching);

    let event_loop: EventLoop<()> = EventLoop::new().unwrap();

    let mut controls = Controls {
        caching,
        continuous: false,
        frames: Vec::new(),
        text: String::new(),
        updated_at: Instant::now(),
    };

    let mut app = WinitApp::new(
        |elwt: &ActiveEventLoop| {
            let window = elwt.create_window(
                Window::default_attributes()
                    .with_inner_size(winit::dpi::LogicalSize::new(1600.0, 900.0))
                    .with_title("egui software backend"),
            );
            Rc::new(window.unwrap())
        },
        |_elwt, window: &mut Rc<Window>| {
            let surface = Surface::new(window.clone(), Alpha::Opaque).unwrap();
            let egui_ctx = egui::Context::default();
            let egui_winit = egui_winit::State::new(
                egui_ctx.clone(),
                egui::ViewportId::ROOT,
                &window,
                Some(window.scale_factor() as f32),
                None,
                None,
            );

            AppState {
                surface,
                size: None,
                egui_ctx,
                egui_winit,
            }
        },
        |window: &mut Rc<Window>,
         app: Option<&mut AppState>,
         event: Event<()>,
         elwt: &ActiveEventLoop| {
            elwt.set_control_flow(ControlFlow::Wait);
            let Some(app) = app else {
                return;
            };

            egui_extras::install_image_loaders(&app.egui_ctx);

            let Event::WindowEvent {
                window_id,
                event: window_event,
            } = event
            else {
                return;
            };

            if window_id != window.id() {
                return;
            }

            let response = app.egui_winit.on_window_event(window, &window_event);

            if response.repaint {
                // Redraw when egui says it's needed (e.g., mouse move, key press):
                window.request_redraw();
            }

            match window_event {
                WindowEvent::RedrawRequested => {
                    let (width, height) = {
                        let size = window.inner_size();
                        (size.width.max(1), size.height.max(1))
                    };
                    app.surface.resize(width, height).unwrap();

                    let raw_input = app.egui_winit.take_egui_input(window);

                    let mut full_output = app.egui_ctx.run_ui(raw_input, |ui| {
                        egui_demo.ui(ui);
                        let ctx = &ui.ctx().clone();

                        egui::Window::new("Color Test").show(ctx, |ui| {
                            egui::ScrollArea::both().auto_shrink(false).show(ui, |ui| {
                                egui_color_test.ui(ui);
                            });
                        });

                        controls.ui(ctx);

                        #[cfg(feature = "raster_stats")]
                        egui::Window::new("Stats").show(ctx, |ui| {
                            egui_software_render.display_stats(ui);
                        });
                    });

                    if controls.caching != egui_software_render.caching() {
                        egui_software_render.set_caching(controls.caching);
                        controls.frames.clear();
                    }

                    let buffer_state = if app.size == Some((width, height)) {
                        BufferState::Buffer1Incremental
                    } else {
                        app.size = Some((width, height));
                        BufferState::Buffer1Zeroed
                    };
                    // First: without any damage there is no need for a buffer.
                    let start = Instant::now();
                    let damage = egui_software_render.prepare(
                        width,
                        height,
                        buffer_state,
                        &app.egui_ctx,
                        full_output.shapes,
                        &mut full_output.textures_delta,
                        full_output.pixels_per_point,
                    );
                    let mut draw_time = start.elapsed();
                    let changed = damage.width() as f32 * damage.height() as f32
                        / (width as f32 * height as f32);
                    if !damage.is_empty() {
                        let damage =
                            Rect::new(damage.min_x, damage.min_y, damage.width(), damage.height());
                        let Some(mut frame) = app.surface.begin().unwrap() else {
                            // No buffer to draw in for now, but the renderer counts this frame as drawn: start again
                            // from an empty one.
                            app.surface.invalidate();
                            app.size = None;
                            window.request_redraw();
                            return;
                        };
                        let redraw = frame.redraw(damage).bounds();
                        let stride = frame.stride();
                        let start = Instant::now();
                        egui_software_render.draw(
                            &mut BufferMutRef::with_stride(
                                zerocopy::transmute_mut!(frame.pixels_mut()),
                                width,
                                height,
                                stride,
                            ),
                            DirtyRect {
                                min_x: redraw.x,
                                min_y: redraw.y,
                                max_x: redraw.right(),
                                max_y: redraw.bottom(),
                            },
                        );
                        draw_time += start.elapsed();
                        frame.present(damage).unwrap();
                    }

                    controls.add_frame(draw_time.as_secs_f32(), changed);

                    // At once for an animation. The later repaints wait for the next event.
                    let animated = full_output
                        .viewport_output
                        .values()
                        .any(|viewport| viewport.repaint_delay.is_zero());
                    if controls.continuous || animated {
                        window.request_redraw();
                    }
                }

                WindowEvent::CloseRequested => {
                    elwt.exit();
                }
                _ => {}
            }
        },
    );

    event_loop.run_app(&mut app).unwrap();
}
