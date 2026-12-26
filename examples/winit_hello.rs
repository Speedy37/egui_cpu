use egui_cpu::{Backend, Config};

struct EguiApp {}

impl EguiApp {
    fn new(context: egui::Context) -> Self {
        egui_extras::install_image_loaders(&context);
        EguiApp {}
    }
}

impl egui_cpu::App for EguiApp {
    fn update(&mut self, ctx: &egui::Context, backend: &mut Backend) {
        ctx.root_ui(|ui| {
            let last_frame_time = backend.last_frame_time().unwrap_or_default();

            ui.label("Hello World!");
            ui.label(format!("Frame Time {}ns", last_frame_time.as_nanos()));
            ui.label(format!("Frame Time {}ms", last_frame_time.as_millis()));
        });
    }
}

fn main() {
    let settings = Config::new().viewport_builder(
        egui::ViewportBuilder::default()
            .with_inner_size([500.0, 300.0])
            .with_title("Simple example")
            .with_resizable(false),
    );

    egui_cpu::run_app(settings, EguiApp::new)
        //Can fail if winit fails to create the window
        .expect("Failed to run app");
}
