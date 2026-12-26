# CPU software render backend for [egui](https://github.com/emilk/egui)

![demo](demo.png)

```rs
let ctx = egui::Context::default();
let mut demo = egui_demo_lib::DemoWindows::default();
let mut sw_render = EguiSoftwareRender::new(ColorFieldOrder::Bgra);

let mut out = ctx.run_ui(raw_input, |ui| {
    demo.ui(ui);
});

sw_render.render(
    buffer,
    BufferState::Unknown,
    &ctx,
    &mut out,
);
```

## winit quickstart
```rust
use egui_software_backend::{SoftwareBackend, SoftwareBackendAppConfiguration};

struct EguiApp {}

impl EguiApp {
    fn new(context: egui::Context) -> Self {
        egui_extras::install_image_loaders(&context);
        EguiApp {}
    }
}

impl egui_software_backend::App for EguiApp {
    fn update(&mut self, ctx: &egui::Context, _backend: &mut SoftwareBackend) {
        ctx.root_ui(|ui| {
            ui.label("Hello World!");
        });
    }
}

fn main() {
    let settings = SoftwareBackendAppConfiguration::new().viewport_builder(
        egui::ViewportBuilder::default()
            .with_inner_size([500.0, 300.0])
            .with_title("Simple example")
            .with_resizable(false),
    );

    egui_software_backend::run_app_with_software_backend(settings, EguiApp::new)
        //Can fail if winit fails to create the window
        .expect("Failed to run app")
}
```

[egui_backend_selector](https://github.com/AlexanderSchuetz97/egui_backend_selector) can be used in conjunction with this crate to automatically fallback to using this software renderer at runtime. 

## Other examples
- `examples/winit_raw.rs`: the renderer in your own winit event loop, with `pixel_surface`
