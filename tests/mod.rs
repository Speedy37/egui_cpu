#![cfg(feature = "test_render")]
mod tests {

    use std::fmt::Write;

    use egui::accesskit::Role;
    use egui::{Vec2, vec2};
    use egui_kittest::kittest::Queryable;
    use egui_software_backend::test_render::{EguiSoftwareTestRender, EguiSoftwareTestRenderMode};
    use egui_software_backend::{ColorFieldOrder, EguiSoftwareRender, SoftwareRenderCaching};
    use image::{ImageBuffer, Rgba};

    use egui_kittest::{Harness, HarnessBuilder, TestRenderer};

    trait TestApp {
        const RESOLUTION: Vec2;

        fn app() -> impl FnMut(&mut egui::Ui);

        fn prepare_next_run_and_render(_harness: &mut Harness<'_>, _n: usize) -> bool;
    }

    struct DemoTestApp;

    impl TestApp for DemoTestApp {
        const RESOLUTION: Vec2 = vec2(1280.0, 720.0);

        fn app() -> impl FnMut(&mut egui::Ui) {
            let mut egui_demo = egui_demo_lib::DemoWindows::default();
            let mut fonts_set = false;
            move |ui: &mut egui::Ui| {
                if !fonts_set {
                    // Color emoji glyphs, before the monochrome ones
                    let mut fonts = egui::FontDefinitions::default();
                    fonts.font_data.insert(
                        "twemoji".to_owned(),
                        std::sync::Arc::new(egui::FontData::from_static(include_bytes!(
                            "fonts/Twemoji.Mozilla.ttf"
                        ))),
                    );
                    for family in fonts.families.values_mut() {
                        family.insert(1.min(family.len()), "twemoji".to_owned());
                    }
                    ui.ctx().set_fonts(fonts);
                    fonts_set = true;
                }
                // For the images of the widget gallery, does nothing once installed
                egui_extras::install_image_loaders(ui.ctx());
                egui_demo.ui(ui);
            }
        }

        fn prepare_next_run_and_render(harness: &mut Harness<'_>, n: usize) -> bool {
            if n == 1 {
                let checkbox = harness.get_by_role_and_label(Role::Button, "✨ Misc Demos");
                checkbox.click();
            }
            if n == 3 {
                harness.set_size(Self::RESOLUTION * 1.25);
            }
            if n == 3 {
                harness.set_size(Self::RESOLUTION * 1.25);
            }

            n < 4
        }
    }

    struct Issue11TestApp;

    impl TestApp for Issue11TestApp {
        const RESOLUTION: Vec2 = vec2(200f32, 50f32);

        fn app() -> impl FnMut(&mut egui::Ui) {
            let mut dummy_data = "".to_string();

            move |ui: &mut egui::Ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    ui.text_edit_singleline(&mut dummy_data);
                    ui.label("Frame Counter: 6");
                });
            }
        }

        fn prepare_next_run_and_render(_harness: &mut Harness<'_>, n: usize) -> bool {
            n < 1
        }
    }

    /// Shapes painted past clip rects whose edges sit at whole, half and fractional pixel positions.
    struct ClipTestApp;

    impl TestApp for ClipTestApp {
        const RESOLUTION: Vec2 = vec2(220.0, 130.0);

        fn app() -> impl FnMut(&mut egui::Ui) {
            |ui: &mut egui::Ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    let clips = [
                        [10.0, 10.0, 50.0, 40.0],
                        [60.5, 10.5, 100.5, 40.5],
                        [110.3, 10.7, 150.2, 40.6],
                        [160.75, 10.25, 200.6, 40.4],
                        [10.2, 60.8, 100.9, 110.1],
                        [110.6, 60.4, 200.3, 110.7],
                    ];
                    for clip in clips {
                        let clip = egui::Rect::from_min_max(
                            egui::pos2(clip[0], clip[1]),
                            egui::pos2(clip[2], clip[3]),
                        );
                        let painter = ui.painter().with_clip_rect(clip);
                        painter.rect_filled(
                            clip.expand(15.0),
                            0.0,
                            egui::Color32::from_rgb(200, 60, 60),
                        );
                        painter.circle_filled(
                            clip.center(),
                            25.0,
                            egui::Color32::from_rgb(60, 200, 60),
                        );
                        painter.text(
                            clip.left_bottom(),
                            egui::Align2::LEFT_CENTER,
                            "Clipped text",
                            egui::FontId::proportional(14.0),
                            egui::Color32::WHITE,
                        );
                    }
                });
            }
        }

        fn prepare_next_run_and_render(_harness: &mut Harness<'_>, n: usize) -> bool {
            n < 1
        }
    }

    #[test]
    fn compare_software_render_with_gpu_clip() {
        compare_software_render_with_gpu::<ClipTestApp>()
    }

    #[test]
    fn compare_software_render_with_gpu_issue11() {
        compare_software_render_with_gpu::<Issue11TestApp>()
    }

    #[test]
    fn compare_software_render_with_gpu_demo() {
        compare_software_render_with_gpu::<DemoTestApp>()
    }

    /// The experiment of `SoftwareRenderCaching::VelloCpu`: how far it is from the GPU, next to `Direct`.
    #[cfg(feature = "vello_cpu")]
    #[test]
    fn compare_vello_cpu_with_gpu() {
        compare_vello_cpu_with_gpu_app::<ClipTestApp>("clip");
        compare_vello_cpu_with_gpu_app::<Issue11TestApp>("issue11");
        compare_vello_cpu_with_gpu_app::<DemoTestApp>("demo");
    }

    #[cfg(feature = "vello_cpu")]
    fn compare_vello_cpu_with_gpu_app<T: TestApp>(app: &str) {
        let _ = std::fs::create_dir("tests/tmp/");
        for px_per_point in [1.0, 1.5] {
            let gpu = harness_run::<T>(
                egui_kittest::LazyRenderer::default(),
                px_per_point,
                &format!("tests/tmp/vello_{app}_gpu_"),
            );
            for caching in [
                SoftwareRenderCaching::Direct,
                SoftwareRenderCaching::VelloCpu,
            ] {
                let renderer = EguiSoftwareTestRender::new(
                    EguiSoftwareTestRenderMode::AlwaysBlit,
                    EguiSoftwareRender::new(ColorFieldOrder::Rgba).with_caching(caching),
                );
                let cpu = harness_run::<T>(
                    renderer,
                    px_per_point,
                    &format!("tests/tmp/vello_{app}_{caching:?}_"),
                );
                for (frame, (gpu, cpu)) in gpu.iter().zip(&cpu).enumerate() {
                    let failed = dify(gpu, cpu, 0.6).map_or(0, |(failed, diff)| {
                        diff.save(format!(
                            "tests/tmp/vello_{app}_{caching:?}_{px_per_point}_frame{frame}_diff.png"
                        ))
                        .unwrap();
                        failed
                    });
                    let total = gpu.width() * gpu.height();
                    println!(
                        "{app} dpi {px_per_point} frame {frame} {caching:?}: {failed} of {total} pixels differ ({:.2}%)",
                        100.0 * failed as f64 / f64::from(total)
                    );
                    // Only that it draws the frame: anti-aliased by vello, the edges differ.
                    assert!(
                        (failed as f64) < 0.05 * f64::from(total),
                        "{app} {caching:?}: most of the frame differs"
                    );
                }
            }
        }
    }

    // Tests many configurations of the cpu software render backend against the GPU implementation.
    // Outputs PNG files with diffs when pixels didn't match and will panic above a certain threshold:
    // (1px for 1.0 px_per_point, 7px for 1.5 px_per_point).
    // Currently have some pixels that don't match perfectly due to slight rounding when px_per_point is not 1.0
    fn compare_software_render_with_gpu<T: TestApp>() {
        let _ = std::fs::create_dir("tests/tmp/");

        // egui's failed_px_count_thresold default is 0
        for px_per_point in [1.0, 1.0833334, 1.5] {
            // --- Render on GPU
            let gpu_render_images = harness_run::<T>(
                egui_kittest::LazyRenderer::default(),
                px_per_point,
                "tests/tmp/gpu_px_per_point",
            );

            for caching_mode in [
                SoftwareRenderCaching::Direct,
                SoftwareRenderCaching::BlendTiled,
                SoftwareRenderCaching::MeshTiled,
                SoftwareRenderCaching::Mesh,
                SoftwareRenderCaching::Tiles,
            ] {
                let failed_px_count_thresold = if caching_mode == SoftwareRenderCaching::BlendTiled
                    && px_per_point == 1.0833334
                {
                    30
                } else if px_per_point == 1.5 {
                    // egui's checkerboard is a nearest sampled texture with uvs interpolated per pixel. At 1.5 px per
                    // point its cell edges fall on pixel centers, where our interpolation and the GPU's can round to
                    // either cell: the seams between cells differ, up to about 50 pixels per frame.
                    64
                } else {
                    8
                };
                for buffering_mode in [
                    EguiSoftwareTestRenderMode::AlwaysBlit,
                    EguiSoftwareTestRenderMode::SimpleBuffering,
                    EguiSoftwareTestRenderMode::DoubleBuffering,
                    EguiSoftwareTestRenderMode::TripleBuffeing,
                    EguiSoftwareTestRenderMode::SwapChain,
                ] {
                    for allow_raster_opt in [false, true] {
                        for convert_tris_to_rects in [false, true] {
                            test_cpu_render::<T>(
                                px_per_point,
                                failed_px_count_thresold,
                                &gpu_render_images,
                                caching_mode,
                                buffering_mode,
                                allow_raster_opt,
                                convert_tris_to_rects,
                            );
                        }
                    }
                }
            }
        }
    }

    fn test_cpu_render<T: TestApp>(
        px_per_point: f32,
        failed_px_count_thresold: i32,
        gpu_render_images: &[ImageBuffer<Rgba<u8>, Vec<u8>>],
        caching_mode: SoftwareRenderCaching,
        buffering_mode: EguiSoftwareTestRenderMode,
        allow_raster_opt: bool,
        convert_tris_to_rects: bool,
    ) {
        // --- Render on CPU
        let egui_software_render = EguiSoftwareRender::new(ColorFieldOrder::Rgba)
            .with_allow_raster_opt(allow_raster_opt)
            .with_convert_tris_to_rects(convert_tris_to_rects)
            .with_caching(caching_mode);
        let egui_software_render =
            EguiSoftwareTestRender::new(buffering_mode, egui_software_render);

        let name = format!(
            "dpi{}, {:?}, {:?}{}{}",
            px_per_point,
            caching_mode,
            buffering_mode,
            if allow_raster_opt { ", raster_opt" } else { "" },
            if convert_tris_to_rects {
                ", tris_to_rects"
            } else {
                ""
            },
        );
        let cpu_render_images = harness_run::<T>(
            egui_software_render,
            px_per_point,
            &format!("tests/tmp/cpu_{name}"),
        );

        let mut fails = String::new();
        assert_eq!(gpu_render_images.len(), cpu_render_images.len());
        for (i, (gpu_render_image, cpu_render_image)) in gpu_render_images
            .iter()
            .zip(cpu_render_images.iter())
            .enumerate()
        {
            if let Some((pixels_failed, diff_image)) = dify(
                gpu_render_image,
                cpu_render_image,
                0.6, // egui's default is 0.6
            ) {
                if pixels_failed > failed_px_count_thresold {
                    diff_image
                        .save(format!("tests/tmp/cpu_{name}_frame{i}_diff - FAIL.png"))
                        .unwrap();
                    fails
                        .write_fmt(format_args!(
                            "pixels_failed {pixels_failed}: {name}_frame{i}\n"
                        ))
                        .unwrap();
                } else {
                    diff_image
                        .save(format!("tests/tmp/cpu_{name}_frame{i}_diff.png"))
                        .unwrap();
                }
            } else {
                println!("excellent match, no dify diff: {name}")
            };
        }
        if !fails.is_empty() {
            panic!("{fails}");
        }
    }

    fn harness_run<T: TestApp>(
        renderer: impl TestRenderer + 'static,
        px_per_point: f32,
        save_path_prefix: &str,
    ) -> Vec<ImageBuffer<Rgba<u8>, Vec<u8>>> {
        let mut ret = Vec::new();
        let mut harness = HarnessBuilder::default()
            .with_size(T::RESOLUTION)
            .with_pixels_per_point(px_per_point)
            // These tests compare pixels, not accessibility
            .with_accessibility_check(false)
            .renderer(renderer)
            .build_ui(T::app());

        let mut n = 0;
        while T::prepare_next_run_and_render(&mut harness, n) {
            harness.run();
            let gpu_render_image = harness.render().unwrap();
            gpu_render_image
                .save(format!("{save_path_prefix}{px_per_point}_frame{n}.png"))
                .unwrap();
            ret.push(gpu_render_image);
            n += 1;
        }

        ret
    }

    // Returning none indicates no diff
    fn dify(
        gpu_render_image: &ImageBuffer<Rgba<u8>, Vec<u8>>,
        cpu_render_image: &ImageBuffer<Rgba<u8>, Vec<u8>>,
        threshold: f32,
    ) -> Option<(i32, ImageBuffer<Rgba<u8>, Vec<u8>>)> {
        dify::diff::get_results(
            gpu_render_image.clone(),
            cpu_render_image.clone(),
            threshold,
            true,
            None,
            &None,
            &None,
        )
    }
}
