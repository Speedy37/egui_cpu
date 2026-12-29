//! Sends viewport commands to apps in real windows, and compares what the screen shows to what they draw.
//!
//! Only runs when `EGUI_CPU_WINDOW_TEST` tells on what, as it needs a display that nothing else uses: `x11` without
//! a window manager, as the test is one, nor a compositor (Xvfb), `wayland` (Weston with its kiosk shell and `--debug`, for the
//! screenshots), or `native` on other platforms. `scripts/window-tests.sh` starts the servers. On macOS nothing is
//! compared, as capturing the screen needs a permission.
//!
//! The apps are other processes, running this same program: `run_app` only returns once the window is closed.

mod app;
mod capture;
#[cfg(target_os = "linux")]
mod window_manager;

use app::{Look, SIZE};
use std::{
    io::Write as _,
    process::{Child, Command, Stdio},
    thread,
    time::{Duration, Instant},
};

const TIMEOUT: Duration = Duration::from_secs(8);

const BLUE: [u8; 4] = [20, 40, 120, 255];
const GREEN: [u8; 4] = [20, 120, 40, 255];
const GREY: [u8; 4] = [90, 90, 90, 255];

/// An app of `app::run`, killed when dropped.
struct App {
    process: Child,
    position: [i32; 2],
    color: [u8; 4],
}

impl App {
    /// `options` are those of `app::run`.
    fn start(position: [i32; 2], color: [u8; 4], options: &[&str]) -> Self {
        let process = Command::new(std::env::current_exe().unwrap())
            .arg("app")
            .args(position.map(|v| v.to_string()))
            .args(color.map(|v| v.to_string()))
            .args(options)
            .stdin(Stdio::piped())
            .spawn()
            .unwrap();
        let mut app = Self {
            process,
            position,
            color,
        };
        // The one of a new window is in points, of the scale of the screen.
        app.move_to(position);
        app
    }

    fn send(&mut self, command: &str) {
        let stdin = self.process.stdin.as_mut().unwrap();
        writeln!(stdin, "{command}").unwrap();
    }

    fn set_color(&mut self, color: [u8; 4]) {
        self.color = color;
        let [r, g, b, a] = color;
        self.send(&format!("color {r} {g} {b} {a}"));
    }

    fn move_to(&mut self, position: [i32; 2]) {
        self.position = position;
        let [x, y] = position;
        self.send(&format!("position {x} {y}"));
    }

    /// Waits for the screen to show the window over the `behind` color.
    fn expect_shown(&mut self, step: &str, behind: [u8; 4]) {
        let look = Look { color: self.color };
        let expected: Vec<_> = (0..SIZE[1])
            .flat_map(|y| (0..SIZE[0]).map(move |x| look.pixel(x, y)))
            .map(|color| over(color, behind))
            .collect();
        let start = Instant::now();
        loop {
            let Some(shown) = capture::capture(self.position, SIZE) else {
                println!("{step}: not compared");
                return;
            };
            let Some(wrong) = first_difference(&shown, &expected) else {
                println!("{step}: ok");
                return;
            };
            let status = self.process.try_wait().unwrap();
            if start.elapsed() > TIMEOUT || status.is_some() {
                save(step, "shown", &shown);
                save(step, "expected", &expected);
                let [x, y] = wrong;
                let i = (y * SIZE[0] + x) as usize;
                panic!(
                    "{step}: {:?} instead of {:?} at {x},{y}, exit status {status:?}",
                    shown[i], expected[i]
                );
            }
            thread::sleep(Duration::from_millis(50));
        }
    }

    /// Waits for the end of the process.
    fn expect_exit(mut self, step: &str) {
        let start = Instant::now();
        loop {
            if let Some(status) = self.process.try_wait().unwrap() {
                assert!(status.success(), "{step}: {status}");
                println!("{step}: ok");
                return;
            }
            assert!(start.elapsed() < TIMEOUT, "{step}: still running");
            thread::sleep(Duration::from_millis(20));
        }
    }
}

impl Drop for App {
    fn drop(&mut self) {
        let _ = self.process.kill();
        let _ = self.process.wait();
    }
}

/// The unmultiplied `color` blended over an opaque one.
fn over([r, g, b, a]: [u8; 4], behind: [u8; 4]) -> [u8; 3] {
    let blend = |color: u8, behind: u8| {
        let [color, behind, a] = [color, behind, a].map(u32::from);
        ((color * a + behind * (255 - a) + 127) / 255) as u8
    };
    [
        blend(r, behind[0]),
        blend(g, behind[1]),
        blend(b, behind[2]),
    ]
}

/// Skips the edges of the window, where Windows draws a border: up to 3 pixels on Windows Server, seen through a
/// transparent window.
fn first_difference(shown: &[[u8; 3]], expected: &[[u8; 3]]) -> Option<[u32; 2]> {
    const EDGE: u32 = 3;
    let [width, height] = SIZE;
    (EDGE..height - EDGE)
        .flat_map(|y| (EDGE..width - EDGE).map(move |x| [x, y]))
        .find(|[x, y]| {
            let i = (y * width + x) as usize;
            let [shown, expected] = [shown[i], expected[i]];
            // The compositor may round otherwise.
            (0..3).any(|c| shown[c].abs_diff(expected[c]) > 2)
        })
}

/// Keeps an image of a failure in `tests/tmp`, that the CI uploads.
fn save(step: &str, kind: &str, pixels: &[[u8; 3]]) {
    let dir = "tests/tmp";
    std::fs::create_dir_all(dir).unwrap();
    let path = format!("{dir}/window {step} - {kind}.png");
    let [width, height] = SIZE;
    let color = image::ColorType::Rgb8;
    image::save_buffer(path, pixels.as_flattened(), width, height, color).unwrap();
}

/// Lets the app and the display server handle the last command, when nothing tells that they did.
fn settle() {
    thread::sleep(Duration::from_millis(400));
}

fn hide_and_show() {
    let mut app = App::start([60, 40], BLUE, &[]);
    app.expect_shown("start", BLUE);
    app.send("visible 0");
    settle();
    app.set_color(GREEN);
    settle();
    app.send("visible 1");
    app.expect_shown("shown again", GREEN);
}

fn start_hidden() {
    let mut app = App::start([60, 40], BLUE, &["hidden"]);
    settle();
    app.send("visible 1");
    app.expect_shown("start hidden then shown", BLUE);
}

/// Nothing hides a window there: it must go on.
fn hide_on_wayland() {
    let mut app = App::start([0, 0], BLUE, &[]);
    app.expect_shown("start before hiding", BLUE);
    app.send("visible 0");
    settle();
    app.set_color(GREEN);
    app.expect_shown("changed after hiding", GREEN);
}

fn uncover() {
    let mut below = App::start([60, 40], BLUE, &[]);
    below.expect_shown("start below", BLUE);
    let mut above = App::start([80, 60], GREEN, &[]);
    above.expect_shown("start above", GREEN);
    // A part of the other window is uncovered at each step.
    for i in 1..=4 {
        above.move_to([80 + i * 60, 60 + i * 50]);
        above.expect_shown(&format!("move above {i}"), GREEN);
    }
    below.expect_shown("uncovered", BLUE);
}

fn transparent() {
    let mut behind = App::start([60, 40], GREY, &["plain"]);
    settle();
    let mut app = App::start([60, 40], [20, 40, 220, 128], &["transparent"]);
    app.expect_shown("transparent", GREY);
    // Else it could be behind.
    behind.send("color 200 100 40 255");
    app.expect_shown("transparent over another color", [200, 100, 40, 255]);
}

fn close() {
    let mut app = App::start([60, 40], BLUE, &[]);
    settle();
    app.send("close");
    app.expect_exit("close");

    let mut app = App::start([60, 40], BLUE, &[]);
    settle();
    app.send("visible 0");
    settle();
    app.send("close");
    app.expect_exit("close hidden");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|arg| arg == "app") {
        app::run(&args[1..]);
        return;
    }
    let Ok(platform) = std::env::var("EGUI_CPU_WINDOW_TEST") else {
        println!("window test skipped: EGUI_CPU_WINDOW_TEST is not set");
        return;
    };
    let tests: &[(&str, fn())] = match platform.as_str() {
        "x11" => &[
            ("hide_and_show", hide_and_show),
            ("start_hidden", start_hidden),
            ("uncover", uncover),
            ("close", close),
        ],
        "wayland" => &[
            ("hide_on_wayland", hide_on_wayland),
            ("start_hidden", start_hidden),
            ("close", close),
        ],
        "native" if cfg!(windows) => &[
            ("hide_and_show", hide_and_show),
            ("start_hidden", start_hidden),
            ("uncover", uncover),
            ("transparent", transparent),
            ("close", close),
        ],
        "native" => &[("close", close)],
        _ => panic!("unknown platform {platform}"),
    };
    #[cfg(target_os = "linux")]
    if platform == "x11" {
        window_manager::start();
    }
    // One at a time, as they share the screen, and all of them even when one fails.
    let failed: Vec<_> = tests
        .iter()
        .filter(|(name, test)| {
            println!("== {name}");
            std::panic::catch_unwind(test).is_err()
        })
        .map(|(name, _)| *name)
        .collect();
    assert!(failed.is_empty(), "failed: {failed:?}");
}
