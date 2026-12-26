# egui_cpu

A CPU renderer for [egui](https://github.com/emilk/egui), with an optional winit backend.

This is a fork of [egui_software_backend](https://github.com/DGriffin91/egui_software_backend) by
[DGriffin91](https://github.com/DGriffin91), with contributions from
[Alexander Schütz](https://github.com/AlexanderSchuetz97). Thanks to them for the original renderer and winit backend!

![demo](demo.png)

```rs
let ctx = egui::Context::default();
let mut demo = egui_demo_lib::DemoWindows::default();
let mut renderer = Renderer::new(ColorFieldOrder::Bgra);

let mut out = ctx.run_ui(raw_input, |ui| {
    demo.ui(ui);
});

renderer.render(
    buffer,
    BufferState::Unknown,
    &ctx,
    &mut out,
);
```

## winit quickstart
```rust
use egui_cpu::{Backend, Config};

struct EguiApp {}

impl EguiApp {
    fn new(context: egui::Context) -> Self {
        egui_extras::install_image_loaders(&context);
        EguiApp {}
    }
}

impl egui_cpu::App for EguiApp {
    fn update(&mut self, ctx: &egui::Context, _backend: &mut Backend) {
        ctx.root_ui(|ui| {
            ui.label("Hello World!");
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
        .expect("Failed to run app")
}
```

## Other examples
- `examples/winit_raw.rs`: the renderer in your own winit event loop, with `pixel_surface`
