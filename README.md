# egui_cpu

A CPU renderer for [egui](https://github.com/emilk/egui), with an optional winit backend.

This is a fork of [egui_software_backend](https://github.com/DGriffin91/egui_software_backend) by
[DGriffin91](https://github.com/DGriffin91), with contributions from
[Alexander Schütz](https://github.com/AlexanderSchuetz97). Thanks to them for the original renderer and winit backend!

![The egui demo with many windows, drawn by egui_cpu](demo.png)

What it takes to draw this frame on an AMD Ryzen 9 5950X, in 1080p as above, and in 4K with everything twice as large:

| | 1080p, 1 thread | 1080p, `rayon` | 4K, 1 thread | 4K, `rayon` |
|---|---|---|---|---|
| Everything, as after a resize | 3.4 ms | 1.4 ms | 10.6 ms | 3.7 ms |
| Only what changed: the dancing strings | 0.7 ms | 0.6 ms | 0.9 ms | 0.7 ms |
| Memory of the renderer | 1.7 MB | 1.7 MB | 2.8 MB | 2.8 MB |

- `rayon` uses up to 4 threads.
- The times are those of `Renderer::render`: neither the layout by egui nor showing the image in a window are included.
- The memory is mostly the font atlas of egui, copied. Its images are copied too, unless you draw in RGBA, the order of
  egui: then they are shared with it.
- The buffer drawn in is not included: 8.3 MB in 1080p, 33.2 MB in 4K. The renderer keeps a second one if yours doesn't
  have the last frame (`BufferState::Unknown` and `Blend`).

Measure it on your computer with `cargo run --release --example screenshot`, adding `--features rayon` for the threads.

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

```sh
cargo add egui_cpu egui
cargo add egui_extras --features all_loaders
```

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
    fn ui(&mut self, ui: &mut egui::Ui, _backend: &mut Backend) {
        ui.label("Hello World!");
    }
}

fn main() {
    let settings = Config::new().with_viewport_builder(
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

## Features

| Feature | Default | What it adds |
|---|---|---|
| `std` | yes | Detects the best SIMD instructions of the CPU at runtime |
| `winit` | yes | `run_app`, to show an app in a window |
| `clipboard` | yes | With `winit`: copy and paste with other apps |
| `links` | yes | With `winit`: opens links in the browser |
| `rayon` | no | Draws with several threads |
| `log` | no | Logs some errors with the `log` crate |
| `raster_stats` | no | Detailed timings |

`clipboard` and `links` add about 40 dependencies. To do without them:

```toml
egui_cpu = { version = "0.1", default-features = false, features = ["std", "winit"] }
```

## Examples

```sh
git clone https://github.com/Speedy37/egui_cpu
cd egui_cpu
cargo run --release --example winit_hello
```

| Example | What it shows |
|---|---|
| [`winit_hello`](examples/winit_hello.rs) | The smallest app: the quickstart above, with the time of the last frame |
| [`winit`](examples/winit.rs) | The egui demo and its color test, with the average frame time in the title |
| [`winit_raw`](examples/winit_raw.rs) | `Renderer` in your own winit event loop, drawing only what changed in a [`pixel_surface`](https://crates.io/crates/pixel_surface). A window switches the caching mode and shows how long the frames take |
| [`screenshot`](examples/screenshot.rs) | The image above, drawn without a window, and its timings. Give it a path to save it |
| [`winit_viewport_test`](examples/winit_viewport_test.rs) | A button for each `ViewportCommand`, to test them on your platform |

Some have options:

- `winit`: add `--features raster_stats` for a window with detailed timings.
- `winit_raw`: `--caching direct` redraws everything for each frame, `--no-opt` and `--no-rect` disable optimizations.
  See them all with `cargo run --release --example winit_raw -- --help`.
- `winit_viewport_test`: set the environment variable `USE_EFRAME=true` to compare with eframe.

Add `--features rayon` to any of them to draw with several threads.
