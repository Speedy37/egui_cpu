// Note: Not all platforms support every feature. Ideally the winit software backend has feature parity here with
// eframe. Test against eframe with USE_EFRAME=true env var.

use eframe::Frame;
use egui::viewport::{IMEPurpose, ResizeDirection, WindowLevel};
use egui::{
    ColorImage, Context, CursorGrab, IconData, SystemTheme, TextureHandle, UserAttentionType, Vec2,
    ViewportCommand, pos2, vec2,
};
use egui_software_backend::{SoftwareBackend, SoftwareBackendAppConfiguration};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread;
use std::time::Duration;

/// Sends `cmd` to the viewport of `ctx` after `secs` seconds, from a named thread.
fn send_viewport_cmd_after(ctx: &Context, secs: u64, cmd: ViewportCommand) {
    let ctx = ctx.clone();
    thread::Builder::new()
        .name("delayed viewport command".to_owned())
        .spawn(move || {
            thread::sleep(Duration::from_secs(secs));
            ctx.send_viewport_cmd(cmd);
        })
        .expect("failed to spawn the delayed viewport command thread");
}

struct EguiApp {
    screenshot: Option<TextureHandle>,
    screenshots: (Sender<Arc<ColorImage>>, Receiver<Arc<ColorImage>>),
    title_box: String,
    paste_box: String,
    enable_paste_action: bool,
    cancel_close: bool,
    closes_cancelled: u32,
}

impl EguiApp {
    fn new(context: Context) -> Self {
        egui_extras::install_image_loaders(&context);
        EguiApp {
            screenshot: None,
            screenshots: channel(),
            title_box: String::new(),
            paste_box: String::new(),
            enable_paste_action: false,
            cancel_close: false,
            closes_cancelled: 0,
        }
    }

    /// The commands without any state, each sent by a button.
    fn more_commands(ui: &mut egui::Ui) {
        let ctx = &ui.ctx().clone();
        let icon = IconData {
            rgba: [255, 0, 0, 255].repeat(32 * 32),
            width: 32,
            height: 32,
        };
        for (name, cmd) in [
            ("Icon(red)", ViewportCommand::Icon(Some(Arc::new(icon)))),
            ("Icon(None)", ViewportCommand::Icon(None)),
        ] {
            if ui.button(name).clicked() {
                ctx.send_viewport_cmd(cmd);
            }
        }

        let buttons = |close, minimized, maximize| ViewportCommand::EnableButtons {
            close,
            minimized,
            maximize,
        };
        for cmd in [
            ViewportCommand::OuterPosition(pos2(100.0, 100.0)),
            // The limits only show on a resizable window.
            ViewportCommand::MinInnerSize(vec2(400.0, 250.0)),
            ViewportCommand::MinInnerSize(Vec2::ZERO),
            ViewportCommand::MaxInnerSize(vec2(600.0, 600.0)),
            ViewportCommand::MaxInnerSize(Vec2::INFINITY),
            ViewportCommand::ResizeIncrements(Some(vec2(50.0, 50.0))),
            ViewportCommand::ResizeIncrements(None),
            buttons(false, true, true),
            buttons(true, false, false),
            buttons(true, true, true),
            ViewportCommand::WindowLevel(WindowLevel::AlwaysOnTop),
            ViewportCommand::WindowLevel(WindowLevel::AlwaysOnBottom),
            ViewportCommand::WindowLevel(WindowLevel::Normal),
            ViewportCommand::Transparent(true),
            ViewportCommand::Transparent(false),
            // The window is missing from screen captures.
            ViewportCommand::ContentProtected(true),
            ViewportCommand::ContentProtected(false),
            ViewportCommand::CursorPosition(pos2(20.0, 20.0)),
            ViewportCommand::IMEAllowed(true),
            ViewportCommand::IMEAllowed(false),
            ViewportCommand::IMEPurpose(IMEPurpose::Password),
            ViewportCommand::IMEPurpose(IMEPurpose::Normal),
            ViewportCommand::IMERect(egui::Rect::from_min_size(
                pos2(100.0, 100.0),
                vec2(100.0, 20.0),
            )),
            ViewportCommand::RequestUserAttention(UserAttentionType::Reset),
            // Without effect here: the app always runs.
            ViewportCommand::RequestPaintWhileHidden,
        ] {
            if ui.button(format!("{cmd:?}")).clicked() {
                ctx.send_viewport_cmd(cmd);
            }
        }

        // To focus another window before
        for attention in [
            UserAttentionType::Critical,
            UserAttentionType::Informational,
        ] {
            let cmd = ViewportCommand::RequestUserAttention(attention);
            if ui.button(format!("{cmd:?} 3s delay")).clicked() {
                send_viewport_cmd_after(ctx, 3, cmd);
            }
        }

        // Those would be hard to undo by hand
        for (cmd, undo) in [
            (
                ViewportCommand::CursorVisible(false),
                ViewportCommand::CursorVisible(true),
            ),
            (
                ViewportCommand::MousePassthrough(true),
                ViewportCommand::MousePassthrough(false),
            ),
        ] {
            if ui
                .button(format!("{cmd:?} -> Wait 5s -> {undo:?}"))
                .clicked()
            {
                ctx.send_viewport_cmd(cmd);
                send_viewport_cmd_after(ctx, 5, undo);
            }
        }

        let resize = egui::Button::new("BeginResize(SouthEast) (Drag me)");
        if ui.add(resize.sense(egui::Sense::drag())).drag_started() {
            ctx.send_viewport_cmd(ViewportCommand::BeginResize(ResizeDirection::SouthEast));
        }
    }

    fn screenshot(&mut self, ui: &mut egui::Ui) {
        let ctx = &ui.ctx().clone();
        let screenshot = || {
            let (sender, repaint) = (self.screenshots.0.clone(), ctx.clone());
            ViewportCommand::Screenshot(egui::ScreenshotCallback::new(move |image| {
                sender.send(image).ok();
                repaint.request_repaint();
            }))
        };
        if ui.button("Screenshot").clicked() {
            ctx.send_viewport_cmd(screenshot());
        }
        if ui
            .button("Visible(false) -> Wait 2s -> Screenshot -> Wait 3s -> Visible(true)")
            .clicked()
        {
            ctx.send_viewport_cmd(ViewportCommand::Visible(false));
            send_viewport_cmd_after(ctx, 2, screenshot());
            send_viewport_cmd_after(ctx, 5, ViewportCommand::Visible(true));
        }
        if let Ok(image) = self.screenshots.1.try_recv() {
            self.screenshot = Some(ctx.load_texture("screenshot", image, Default::default()));
        }
        if let Some(texture) = &self.screenshot {
            ui.label(format!("{:?}", texture.resolution()));
            ui.add(egui::Image::new(texture).max_width(300.0));
        }
    }

    fn update(&mut self, ui: &mut egui::Ui) {
        let ctx = &ui.ctx().clone();
        if self.cancel_close && ctx.input(|i| i.viewport().close_requested()) {
            self.closes_cancelled += 1;
            ctx.send_viewport_cmd(ViewportCommand::CancelClose);
        }
        egui::CentralPanel::default().show(ui, |ui| {
            egui::scroll_area::ScrollArea::both().show(ui, |ui| {
                if ui
                    .button("Visible(false) -> Wait 5s -> Visible(true)")
                    .clicked()
                {
                    ctx.send_viewport_cmd(ViewportCommand::Visible(false));
                    send_viewport_cmd_after(ctx, 5, ViewportCommand::Visible(true));
                }

                if ui.button("Visible(false) + Close").clicked() {
                    ctx.send_viewport_cmd(ViewportCommand::Visible(false));
                    ctx.send_viewport_cmd(ViewportCommand::Close);
                }

                if ui.button("Close").clicked() {
                    ctx.send_viewport_cmd(ViewportCommand::Close);
                }

                ui.checkbox(
                    &mut self.cancel_close,
                    "CancelClose, also for the close button",
                );
                ui.label(format!("Cancelled: {}", self.closes_cancelled));

                ui.collapsing("ViewportInfo", |ui| {
                    ui.input(|i| i.viewport().clone()).ui(ui);
                });
                ui.add(
                    egui::Slider::from_get_set(0.5..=2.0, |zoom| {
                        if let Some(zoom) = zoom {
                            ctx.set_zoom_factor(zoom as f32);
                        }
                        ctx.zoom_factor().into()
                    })
                    .step_by(0.25)
                    .text("Zoom, for InnerSize"),
                );

                if ui.button("Fullscreen(true)").clicked() {
                    ctx.send_viewport_cmd(ViewportCommand::Fullscreen(true));
                }
                if ui.button("Fullscreen(false)").clicked() {
                    ctx.send_viewport_cmd(ViewportCommand::Fullscreen(false));
                }

                if ui
                    .button("Visible(false) -> Fullscreen(true) -> Wait 5s -> Visible(true)")
                    .clicked()
                {
                    ctx.send_viewport_cmd(ViewportCommand::Visible(false));
                    ctx.send_viewport_cmd(ViewportCommand::Fullscreen(true));
                    send_viewport_cmd_after(ctx, 5, ViewportCommand::Visible(true));
                }

                // Fullscreen on that monitor, Fullscreen(false) to leave it.
                for index in 0..2 {
                    if ui.button(format!("SetMonitor({index})")).clicked() {
                        ctx.send_viewport_cmd(ViewportCommand::SetMonitor(index));
                    }
                    if ui
                        .button(format!(
                            "Visible(false) -> SetMonitor({index}) -> Wait 5s -> Visible(true)"
                        ))
                        .clicked()
                    {
                        ctx.send_viewport_cmd(ViewportCommand::Visible(false));
                        ctx.send_viewport_cmd(ViewportCommand::SetMonitor(index));
                        send_viewport_cmd_after(ctx, 5, ViewportCommand::Visible(true));
                    }
                }

                if ui.button("Resizable(false)").clicked() {
                    ctx.send_viewport_cmd(ViewportCommand::Resizable(false));
                }

                if ui.button("Resizable(true)").clicked() {
                    ctx.send_viewport_cmd(ViewportCommand::Resizable(true));
                }

                if ui.button("InnerSize(800,800)").clicked() {
                    ctx.send_viewport_cmd(ViewportCommand::InnerSize(vec2(800f32, 800f32)));
                }

                if ui.button("InnerSize(700,100)").clicked() {
                    ctx.send_viewport_cmd(ViewportCommand::InnerSize(vec2(700f32, 100f32)));
                }

                ui.separator();
                ui.text_edit_singleline(&mut self.title_box);
                if ui.button("SetTitle").clicked() {
                    ctx.send_viewport_cmd(ViewportCommand::Title(self.title_box.clone()));
                }
                ui.separator();
                ui.text_edit_multiline(&mut self.paste_box);
                if ui
                    .button("Enable/Disable the 3 hover buttons below")
                    .clicked()
                {
                    self.enable_paste_action = !self.enable_paste_action;
                }

                ui.add_enabled_ui(self.enable_paste_action, |ui| {
                    if ui.button("Copy (On Hover)").hovered() {
                        self.enable_paste_action = false;
                        ctx.send_viewport_cmd(ViewportCommand::RequestCopy);
                    }
                    if ui.button("Paste (On Hover)").hovered() {
                        self.enable_paste_action = false;
                        ctx.send_viewport_cmd(ViewportCommand::RequestPaste);
                    }
                    if ui.button("Cut (On Hover)").hovered() {
                        self.enable_paste_action = false;
                        ctx.send_viewport_cmd(ViewportCommand::RequestCut);
                    }
                });

                ui.separator();

                if ui.button("Decorations(false)").clicked() {
                    ctx.send_viewport_cmd(ViewportCommand::Decorations(false));
                }

                if ui.button("Decorations(true)").clicked() {
                    ctx.send_viewport_cmd(ViewportCommand::Decorations(true));
                }

                if ui.button("CursorGrab(None)").clicked() {
                    ctx.send_viewport_cmd(ViewportCommand::CursorGrab(CursorGrab::None));
                }

                if ui.button("CursorGrab(Confined)").clicked() {
                    ctx.send_viewport_cmd(ViewportCommand::CursorGrab(CursorGrab::Confined));
                }

                if ui.button("CursorGrab(Locked)").clicked() {
                    ctx.send_viewport_cmd(ViewportCommand::CursorGrab(CursorGrab::Locked));
                }

                if ui.button("Minimized(true)").clicked() {
                    ctx.send_viewport_cmd(ViewportCommand::Minimized(true));
                }
                if ui.button("Minimized(false)").clicked() {
                    ctx.send_viewport_cmd(ViewportCommand::Minimized(false));
                }
                if ui.button("Minimized(true) 3s delay").clicked() {
                    send_viewport_cmd_after(ctx, 3, ViewportCommand::Minimized(true));
                }
                if ui.button("Minimized(false) 3s delay").clicked() {
                    send_viewport_cmd_after(ctx, 3, ViewportCommand::Minimized(false));
                }

                if ui.button("Maximized(true)").clicked() {
                    ctx.send_viewport_cmd(ViewportCommand::Maximized(true));
                }
                if ui.button("Maximized(false)").clicked() {
                    ctx.send_viewport_cmd(ViewportCommand::Maximized(false));
                }
                if ui.button("Maximized(true) 3s delay").clicked() {
                    send_viewport_cmd_after(ctx, 3, ViewportCommand::Maximized(true));
                }
                if ui.button("Maximized(false) 3s delay").clicked() {
                    send_viewport_cmd_after(ctx, 3, ViewportCommand::Maximized(false));
                }

                if ui.button("SetTheme(Dark)").clicked() {
                    ctx.send_viewport_cmd(ViewportCommand::SetTheme(SystemTheme::Dark));
                }
                if ui.button("SetTheme(Light)").clicked() {
                    ctx.send_viewport_cmd(ViewportCommand::SetTheme(SystemTheme::Light));
                }
                if ui.button("SetTheme(SystemDefault)").clicked() {
                    ctx.send_viewport_cmd(ViewportCommand::SetTheme(SystemTheme::SystemDefault));
                }
                if ui
                    .add(egui::Button::new("StartDrag (Drag me)").sense(egui::Sense::drag()))
                    .drag_started()
                {
                    ctx.send_viewport_cmd(ViewportCommand::StartDrag);
                }
                if ui.button("Focus 3s delay").clicked() {
                    send_viewport_cmd_after(ctx, 3, ViewportCommand::Focus);
                }

                ui.separator();
                Self::more_commands(ui);
                ui.separator();
                self.screenshot(ui);
            });
        });
    }
}

impl eframe::App for EguiApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut Frame) {
        EguiApp::update(self, ui);
    }
}

impl egui_software_backend::App for EguiApp {
    fn update(&mut self, ctx: &Context, _backend: &mut SoftwareBackend) {
        ctx.root_ui(|ui| EguiApp::update(self, ui));
    }

    fn on_exit(&mut self, _ctx: &Context) {
        eprintln!("ON_EXIT");
    }
}

fn main() {
    let settings = SoftwareBackendAppConfiguration::new().viewport_builder(
        egui::ViewportBuilder::default()
            .with_inner_size([500.0, 300.0])
            .with_title("Viewport Command Tester")
            .with_resizable(false),
    );

    if std::env::var("USE_EFRAME").unwrap_or_default() == "true" {
        eprintln!("WILL RUN USING EFRAME");
        //eframe for reference.
        let mut native_options = eframe::NativeOptions {
            run_and_return: true,
            ..Default::default()
        };
        native_options.viewport.resizable = Some(false);
        native_options.viewport.title = Some("Viewport Command Tester".to_string());
        native_options.viewport.inner_size = Some(Vec2::new(300f32, 300f32));
        eframe::run_native(
            "Viewport Command Tester",
            native_options,
            Box::new(|cc| Ok(Box::new(EguiApp::new(cc.egui_ctx.clone())))),
        )
        .expect("Failed to run app");
    } else {
        eprintln!("WILL RUN USING SWR");

        egui_software_backend::run_app_with_software_backend(settings, EguiApp::new)
            //Can fail if winit fails to create the window
            .expect("Failed to run app");
    }

    eprintln!("EVENT LOOP EXIT WITHOUT ERROR. WAITING 5s");
    thread::sleep(Duration::from_secs(5));
    eprintln!("EXITING NOW");
    std::process::exit(0);
}
