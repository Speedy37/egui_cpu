// Note: Not all platforms support every feature. Ideally the winit software backend has feature parity here with
// eframe. Test against eframe with USE_EFRAME=true env var.

use eframe::Frame;
use egui::{Context, CursorGrab, SystemTheme, Vec2, ViewportCommand, vec2};
use egui_software_backend::{SoftwareBackend, SoftwareBackendAppConfiguration};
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

#[derive(Default)]
struct EguiApp {
    title_box: String,
    paste_box: String,
    enable_paste_action: bool,
    cancel_close: bool,
    closes_cancelled: u32,
}

impl EguiApp {
    fn new(context: Context) -> Self {
        egui_extras::install_image_loaders(&context);
        EguiApp::default()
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
