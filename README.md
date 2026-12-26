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

## Examples

`pixel_surface` isn't on crates.io yet: clone it next to this repository first.

```sh
git clone https://github.com/Speedy37/pixel_surface
git clone https://github.com/Speedy37/egui_cpu
cd egui_cpu
cargo run --release --example winit_hello
```

| Example | What it shows |
|---|---|
| [`winit_hello`](examples/winit_hello.rs) | The smallest app: the quickstart above, with the time of the last frame |
| [`winit`](examples/winit.rs) | The egui demo and its color test, with the average frame time in the title |
| [`winit_raw`](examples/winit_raw.rs) | `Renderer` in your own winit event loop, drawing only what changed in a `pixel_surface`. A window switches the caching mode and shows how long the frames take |
| [`winit_viewport_test`](examples/winit_viewport_test.rs) | A button for each `ViewportCommand`, to test them on your platform |

Some have options:

- `winit`: add `--features raster_stats` for a window with detailed timings.
- `winit_raw`: `--caching direct` redraws everything for each frame, `--no-opt` and `--no-rect` disable optimizations.
  See them all with `cargo run --release --example winit_raw -- --help`.
- `winit_viewport_test`: set the environment variable `USE_EFRAME=true` to compare with eframe.

Add `--features rayon` to any of them to draw with several threads.
