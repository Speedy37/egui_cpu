#[cfg(feature = "raster_stats")]
use crate::stats::RenderStats;
use crate::{BufferMutRef, Caching, ColorFieldOrder, DirtyRect, Renderer};
use egui::{
    Color32, ColorImage, Context, ScreenshotCallback, ViewportBuilder, ViewportCommand,
    ViewportEvent, ViewportId, ViewportInfo,
};
use egui_winit::ActionRequested;
use std::boxed::Box;
use std::error::Error;
use std::fmt::{Display, Formatter};
use std::mem;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};
use std::vec;
use std::vec::Vec;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};
use winit::window::{CursorGrabMode, Fullscreen, Window, WindowId};

/// Errors that can occur when running an app with winit.
#[derive(Debug)]
pub enum AppError {
    /// The pixel buffer of the window, managed by [`pixel_surface`], failed.
    Surface {
        /// What went wrong
        error: pixel_surface::Error,
        /// The function that failed
        function: &'static str,
    },

    /// Some event loop error has occurred.
    EventLoop(Box<dyn Error>),

    /// The event loop has errored in addition to an error from the software renderer
    SuppressedEventLoop {
        /// The error of the event loop
        event_loop_error: Box<dyn Error>,
        /// The error that stopped the app
        suppressed: Box<AppError>,
    },

    /// Error when calling winit create_window
    CreateWindowOs(Box<dyn Error>),
}

impl Display for AppError {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        match self {
            AppError::Surface { function, .. } => {
                f.write_str("error calling ")?;
                f.write_str(function)
            }
            AppError::EventLoop(_) => f.write_str("winit event loop has errored"),
            AppError::SuppressedEventLoop { .. } => {
                f.write_str("software renderer and winit event loop have both errored")
            }
            AppError::CreateWindowOs(_) => f.write_str("os error calling winit::create_window"),
        }
    }
}

impl Error for AppError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            AppError::SuppressedEventLoop { suppressed, .. } => Some(suppressed as &dyn Error),
            AppError::Surface { error, .. } => Some(error),
            _ => None,
        }
    }
}

impl AppError {
    fn surface(function: &'static str) -> impl FnOnce(pixel_surface::Error) -> AppError {
        move |error| Self::Surface { error, function }
    }
}

// Doing what clippy suggests would make it impossible for the compiler to optimize the layout of this enum, causing
// state machine transitions to be more expensive!
#[allow(clippy::large_enum_variant)]
/// Winit App State machine, that handles all states of our application.
enum WinitAppStateMachine<EguiApp: App, EguiAppFactory: FnMut(Context) -> EguiApp> {
    /// The app has died, either without or with some sort of error.
    Dead(Option<AppError>),

    /// The app is configured, but the window has not been created yet.
    /// Transitions into WindowInitialized (resume).
    Configured(ConfiguredAppState<EguiApp, EguiAppFactory>),

    /// The window has been initialized.
    /// Transitions into Dead (error) or Running (resume).
    WindowInitialized(WindowInitializedAppState<EguiApp, EguiAppFactory>),

    /// The app is running.
    /// Transitions into Dead (quit/error) or WindowInitialized (suspend)
    Running(RunningEguiAppState<EguiApp, EguiAppFactory>),
}

struct ConfiguredAppState<EguiApp: App, EguiAppFactory: FnMut(Context) -> EguiApp> {
    /////////// DANGER ZONE DO NOT CHANGE THE ORDER OF THOSE FIELDS ////////////////////
    // WAYLAND BUG: The wayland clipboard blows up with a segmentation fault if
    // If the fields are dropped in the wrong order. Other platforms are not affected by drop order.
    // Fields of a struct are dropped in declaration order. https://doc.rust-lang.org/reference/destructors.html
    egui_context: Context,
    /////////////////// END OF DANGER ZONE//////////////////////////////////////
    config: Config,
    renderer: Renderer,
    egui_app_factory: EguiAppFactory,
}

struct WindowInitializedAppState<EguiApp: App, EguiAppFactory: FnMut(Context) -> EguiApp> {
    /////////// DANGER ZONE DO NOT CHANGE THE ORDER OF THOSE FIELDS ////////////////////
    // WAYLAND BUG: The wayland clipboard blows up with a segmentation fault if
    // If the fields are dropped in the wrong order. Other platforms are not affected by drop order.
    // Fields of a struct are dropped in declaration order. https://doc.rust-lang.org/reference/destructors.html
    egui_context: Context,
    window: Rc<Window>,
    /////////////////// END OF DANGER ZONE//////////////////////////////////////
    config: Config,
    renderer: Renderer,
    egui_app_factory: EguiAppFactory,
}

struct RunningEguiAppState<EguiApp: App, EguiAppFactory: FnMut(Context) -> EguiApp> {
    /////////// DANGER ZONE DO NOT CHANGE THE ORDER OF THOSE FIELDS ////////////////////
    // WAYLAND BUG: The wayland clipboard blows up with a segmentation fault if
    // If the fields are dropped in the wrong order. Other platforms are not affected by drop order.
    // Fields of a struct are dropped in declaration order. https://doc.rust-lang.org/reference/destructors.html
    egui_context: Context,
    surface: pixel_surface::Surface<Rc<Window>>,
    egui_winit: egui_winit::State,
    window: Rc<Window>,
    /////////////////// END OF DANGER ZONE//////////////////////////////////////
    config: Config,
    last_frame_time: Option<Duration>,
    renderer: Renderer,
    egui_app_factory: EguiAppFactory,
    egui_app: EguiApp,
    /// What the app is told about the window
    viewport_info: ViewportInfo,
    visible: bool,
    /// The fullscreen mode to restore once the window is visible again: it leaves it to be hidden.
    hidden_fullscreen: Option<Fullscreen>,
    /// Whether the next `RedrawRequested` was asked for.
    redraw_requested: bool,
    /// Whether the window lost the pixels it was showing: the next drawn frame shows them all.
    pixels_lost: bool,
    /// When to show all the pixels again, after the window was shown, see [`SHOWN_DELAY`].
    show_all_at: Option<Instant>,
    /// Whether the alpha of the window is ignored
    opaque: bool,
    /// To complete with the next frame
    screenshots: Vec<ScreenshotCallback>,
    /// When to redraw if nothing does before.
    repaint_at: Option<Instant>,
    last_frame_end: Instant,
}

impl<EguiApp: App, EguiAppFactory: FnMut(Context) -> EguiApp> Default
    for WinitAppStateMachine<EguiApp, EguiAppFactory>
{
    fn default() -> Self {
        Self::Dead(None)
    }
}

impl<EguiApp: App, EguiAppFactory: FnMut(Context) -> EguiApp>
    ConfiguredAppState<EguiApp, EguiAppFactory>
{
    pub(crate) fn create_window(
        mut self,
        elwt: &ActiveEventLoop,
    ) -> Result<WindowInitializedAppState<EguiApp, EguiAppFactory>, AppError> {
        // !BUG IN WAYLAND!
        // If resizable is false during window creation you can never make the window resizable again.
        // We always force None before we call into egui_winit and set it on the window object later.
        let resizable = self
            .config
            .viewport_builder
            .resizable
            .take()
            .unwrap_or(true);

        let builder = &self.config.viewport_builder;
        let attributes = egui_winit::apply_monitor_to_window_attributes(
            egui_winit::create_winit_window_attributes(&self.egui_context, builder.clone()),
            builder,
            elwt,
        );
        // Without it, a transparent window is blended over an opaque one.
        #[cfg(windows)]
        let attributes =
            winit::platform::windows::WindowAttributesExtWindows::with_no_redirection_bitmap(
                attributes,
                builder.transparent.unwrap_or(false),
            );
        let window = elwt.create_window(attributes).inspect(|window| {
            egui_winit::apply_viewport_builder_to_window(&self.egui_context, window, builder);
        });

        self.config.viewport_builder.resizable = Some(resizable);

        let window = window
            .map_err(|ose| AppError::CreateWindowOs(Box::new(ose)))
            .map(Rc::new)?;

        window.set_resizable(resizable);

        Ok(WindowInitializedAppState {
            config: self.config,
            renderer: self.renderer,
            egui_context: self.egui_context,
            egui_app_factory: self.egui_app_factory,
            window,
        })
    }
}

impl<EguiApp: App, EguiAppFactory: FnMut(Context) -> EguiApp>
    WindowInitializedAppState<EguiApp, EguiAppFactory>
{
    pub(crate) fn create_surface(
        mut self,
    ) -> Result<RunningEguiAppState<EguiApp, EguiAppFactory>, AppError> {
        let mut alpha = if self.config.viewport_builder.transparent.unwrap_or(false) {
            pixel_surface::Alpha::Premultiplied
        } else {
            pixel_surface::Alpha::Opaque
        };
        let surface = match pixel_surface::Surface::new(self.window.clone(), alpha) {
            // The window can't be transparent, a X11 one without a 32 bits visual for example.
            Err(pixel_surface::Error::UnsupportedAlpha) => {
                alpha = pixel_surface::Alpha::Opaque;
                pixel_surface::Surface::new(self.window.clone(), alpha)
            }
            surface => surface,
        }
        .map_err(AppError::surface("pixel_surface::Surface::new"))?;
        debug_assert_eq!(
            surface.format(),
            NATIVE_FORMAT.1,
            "the renderer writes the native format"
        );

        let egui_winit = egui_winit::State::new(
            self.egui_context.clone(),
            egui::ViewportId::ROOT,
            &self.window,
            Some(self.window.scale_factor() as f32),
            None,
            None,
        );

        let egui_app = (self.egui_app_factory)(self.egui_context.clone());
        let visible = self.config.viewport_builder.visible.unwrap_or(true);
        let hidden_fullscreen = if visible {
            None
        } else {
            self.window.fullscreen()
        };
        let mut viewport_info = ViewportInfo::default();
        egui_winit::update_viewport_info(
            &mut viewport_info,
            &self.egui_context,
            &self.window,
            true,
        );

        Ok(RunningEguiAppState {
            config: self.config,
            renderer: self.renderer,
            egui_context: self.egui_context,
            egui_app_factory: self.egui_app_factory,
            window: self.window,
            surface,
            opaque: alpha == pixel_surface::Alpha::Opaque,
            screenshots: Vec::new(),
            egui_winit,
            egui_app,
            viewport_info,
            visible,
            hidden_fullscreen,
            redraw_requested: false,
            pixels_lost: false,
            show_all_at: X11_OR_WAYLAND.then(|| Instant::now() + SHOWN_DELAY),
            // Nothing else asks for the first frame of a hidden window.
            repaint_at: Some(Instant::now()),
            last_frame_end: Instant::now(),
            last_frame_time: None,
        })
    }
}

impl<EguiApp: App, EguiAppFactory: FnMut(Context) -> EguiApp>
    WinitAppStateMachine<EguiApp, EguiAppFactory>
{
    /// Create a new application.
    pub(crate) fn new(
        config: Config,
        renderer: Renderer,
        egui_app_factory: EguiAppFactory,
        egui_context: Context,
    ) -> Self {
        Self::Configured(ConfiguredAppState {
            config,
            renderer,
            egui_context,
            egui_app_factory,
        })
    }
}

enum UserEvent {
    RequestRepaint {
        /// What to repaint.
        viewport_id: egui::ViewportId,

        /// When to repaint.
        when: Instant,

        /// What the cumulative pass number was when the repaint was _requested_.
        cumulative_pass_nr: u64,
    },
}

impl<EguiApp: App, InitSurface: FnMut(Context) -> EguiApp> ApplicationHandler<UserEvent>
    for WinitAppStateMachine<EguiApp, InitSurface>
{
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if el.exiting() {
            return;
        }

        match mem::take(self) {
            Self::Configured(state) => match state.create_window(el) {
                Ok(ss) => {
                    *self = Self::WindowInitialized(ss);
                    self.resumed(el);
                }
                Err(e) => {
                    *self = Self::Dead(Some(e));
                    el.exit();
                }
            },
            Self::WindowInitialized(state) => match state.create_surface() {
                Ok(ss) => {
                    *self = Self::Running(ss);
                }
                Err(e) => {
                    *self = Self::Dead(Some(e));
                    el.exit();
                }
            },
            Self::Running(state) => {
                *self = Self::Running(state);
                self.suspended(el);
                self.resumed(el);
            }
            Self::Dead(err) => {
                *self = Self::Dead(err);
                el.exit();
            }
        }
    }

    fn user_event(&mut self, event_loop: &ActiveEventLoop, event: UserEvent) {
        if event_loop.exiting() {
            return;
        }
        if let Self::Running(state) = self {
            match event {
                UserEvent::RequestRepaint {
                    viewport_id,
                    when,
                    cumulative_pass_nr,
                } => {
                    let current_pass_nr = state.egui_context.cumulative_pass_nr_for(viewport_id);
                    if current_pass_nr == cumulative_pass_nr
                        || current_pass_nr == cumulative_pass_nr + 1
                    {
                        // `about_to_wait` follows
                        state.repaint_before(when);
                    }
                }
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        if event_loop.exiting() {
            return;
        }

        match self {
            Self::Configured(_) | Self::WindowInitialized(_) => {
                event_loop.set_control_flow(ControlFlow::Wait);
            }
            Self::Running(state) => {
                if let Err(e) = state.handle_event(window_id, event, event_loop) {
                    *self = Self::Dead(Some(e));
                    event_loop.exit();
                }
            }
            Self::Dead(_) => {
                event_loop.exit();
            }
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if event_loop.exiting() {
            return;
        }

        match self {
            Self::Configured(_) | Self::WindowInitialized(_) => {
                event_loop.set_control_flow(ControlFlow::Wait);
            }
            Self::Running(state) => {
                if let Err(e) = state.about_to_wait(event_loop) {
                    *self = Self::Dead(Some(e));
                    exit_now(event_loop);
                }
            }
            Self::Dead(_) => {
                event_loop.exit();
            }
        }
    }

    fn suspended(&mut self, event_loop: &ActiveEventLoop) {
        if event_loop.exiting() {
            return;
        }

        match mem::take(self) {
            Self::Dead(e) => {
                *self = Self::Dead(e);
                event_loop.exit();
            }
            Self::Configured(state) => {
                *self = Self::Configured(state);
            }
            Self::WindowInitialized(window) => {
                *self = Self::WindowInitialized(window);
            }
            Self::Running(state) => {
                *self = Self::WindowInitialized(state.suspend());
            }
        }
    }
}

impl<EguiApp: App, EguiAppFactory: FnMut(Context) -> EguiApp>
    RunningEguiAppState<EguiApp, EguiAppFactory>
{
    pub(crate) fn suspend(mut self) -> WindowInitializedAppState<EguiApp, EguiAppFactory> {
        // The next surface starts without the last frame.
        self.renderer.clear_cache();
        WindowInitializedAppState {
            config: self.config,
            renderer: self.renderer,
            egui_context: self.egui_context,
            egui_app_factory: self.egui_app_factory,
            window: self.window,
        }
    }
    /// Asks for a frame at `when`, or before.
    fn repaint_before(&mut self, when: Instant) {
        self.repaint_at = Some(self.repaint_at.map_or(when, |at| at.min(when)));
    }

    fn request_redraw(&mut self) {
        self.redraw_requested = true;
        self.window.request_redraw();
    }

    /// Whether the window is not on screen: such a window may never get a `RedrawRequested`, on Windows for example.
    fn is_hidden(&self) -> bool {
        !self.visible || self.window.is_minimized() == Some(true)
    }

    /// Runs the frame that is due, or waits for the next one.
    fn about_to_wait(&mut self, elwt: &ActiveEventLoop) -> Result<(), AppError> {
        elwt.set_control_flow(ControlFlow::Wait);

        let is_due = |at: Option<Instant>| at.is_some_and(|at| at <= Instant::now());

        if is_due(self.repaint_at) && self.is_hidden() {
            // Nothing else limits the frame rate of a hidden window.
            let earliest = self.last_frame_end + HIDDEN_FRAME_DELAY;
            if earliest <= Instant::now() {
                self.run_frame(elwt)?;
            } else {
                self.repaint_at = Some(earliest);
            }
        } else if is_due(self.repaint_at) {
            self.repaint_at = None;
            self.request_redraw();
        }

        if let Some(at) = self.repaint_at {
            elwt.set_control_flow(ControlFlow::WaitUntil(at));
        }
        Ok(())
    }

    fn handle_event(
        &mut self,
        window_id: WindowId,
        event: WindowEvent,
        elwt: &ActiveEventLoop,
    ) -> Result<(), AppError> {
        elwt.set_control_flow(ControlFlow::Wait);

        if window_id != self.window.id() {
            return Ok(());
        }

        match event {
            WindowEvent::RedrawRequested => {
                // X11 without a compositor asks for a redraw when it lost the pixels that were covered.
                if X11_OR_WAYLAND && !self.redraw_requested {
                    self.pixels_lost = true;
                }
                self.redraw_requested = false;
                self.run_frame(elwt)
            }
            WindowEvent::CloseRequested => {
                // The app can cancel it in this frame.
                self.viewport_info.events.push(ViewportEvent::Close);
                self.run_frame(elwt)
            }
            _ => {
                if let WindowEvent::Occluded(occluded) = event {
                    self.viewport_info.occluded = Some(occluded);
                    if !occluded {
                        // X11 loses what is drawn between `set_visible` and this event.
                        self.pixels_lost = true;
                        self.repaint_before(Instant::now());
                    }
                }

                let response = self.egui_winit.on_window_event(&self.window, &event);
                if response.repaint {
                    // Redraw when egui says it's necessary (e.g., mouse move, key press):
                    self.request_redraw();
                    // `about_to_wait` runs the frame of a hidden window
                    self.repaint_before(Instant::now());
                }
                Ok(())
            }
        }
    }

    /// Runs the app and draws what changed, or exits if the window was asked to close.
    fn run_frame(&mut self, elwt: &ActiveEventLoop) -> Result<(), AppError> {
        let start = Instant::now();

        // This frame asks again if it needs another one.
        self.repaint_at = None;

        if let Some(at) = self.show_all_at {
            if at <= start {
                self.show_all_at = None;
                self.pixels_lost = true;
            } else {
                self.repaint_before(at);
            }
        }

        let size = self.window.inner_size();
        let (width, height) = (size.width.max(1), size.height.max(1));

        self.surface
            .resize(width, height)
            .map_err(AppError::surface("pixel_surface::Surface::resize"))?;

        egui_winit::update_viewport_info(
            &mut self.viewport_info,
            &self.egui_context,
            &self.window,
            false,
        );
        if !self.visible {
            self.viewport_info.fullscreen = Some(self.hidden_fullscreen.is_some());
        }
        let viewport_info = self.viewport_info.take();
        let close_requested = viewport_info.close_requested();

        let mut raw_input = self.egui_winit.take_egui_input(&self.window);
        raw_input.viewports.insert(ViewportId::ROOT, viewport_info);

        // Those asked for by the previous frames, this one asking for the next one.
        let screenshots = mem::take(&mut self.screenshots);

        let mut full_output = self.egui_context.run_ui(raw_input, |ui| {
            self.egui_app.ui(
                ui,
                &mut Backend {
                    last_frame_time: self.last_frame_time,
                    #[cfg(feature = "raster_stats")]
                    stats: self.renderer.stats(),
                },
            );
        });

        // Taken from the output: egui and its plugins send some after the app.
        let commands = full_output
            .viewport_output
            .get_mut(&ViewportId::ROOT)
            .map(|output| mem::take(&mut output.commands))
            .unwrap_or_default();

        if close_requested && !commands.contains(&ViewportCommand::CancelClose) {
            // Nothing will draw them.
            full_output.textures_delta.clear();
            self.egui_app.on_exit(&self.egui_context);
            self.window.set_visible(false); //I wish eframe did this.
            exit_now(elwt);
            return Ok(());
        }

        //Makes the clipboard work.
        self.egui_winit
            .handle_platform_output(&self.window, mem::take(&mut full_output.platform_output));

        self.process_commands(commands);

        // The damage of the frame, first: without any there is no need for a buffer.
        let mut damage =
            self.renderer
                .prepare([width, height], &self.egui_context, &mut full_output);

        let show_all = self.pixels_lost && !self.is_hidden();
        if show_all {
            self.surface.invalidate();
        }
        if show_all || !screenshots.is_empty() {
            // Even without any change there must be a buffer to show or to read, with all its pixels.
            damage = vec![DirtyRect {
                min_x: 0,
                min_y: 0,
                max_x: width,
                max_y: height,
            }];
        } else if !damage.is_empty() && self.is_hidden() {
            // Nobody sees it: the next frame that is drawn redraws everything.
            damage.clear();
        }

        if !damage.is_empty() {
            self.draw(damage, [width, height], screenshots, show_all)?;
        }

        self.last_frame_end = Instant::now();
        self.last_frame_time = Some(self.last_frame_end - start);
        Ok(())
    }

    /// Draws and shows the prepared frame, then completes the `screenshots` with it.
    fn draw(
        &mut self,
        damage: Vec<DirtyRect>,
        [width, height]: [u32; 2],
        screenshots: Vec<ScreenshotCallback>,
        show_all: bool,
    ) -> Result<(), AppError> {
        let damage: pixel_surface::Region = damage
            .into_iter()
            .map(|r| pixel_surface::Rect::new(r.min_x, r.min_y, r.width(), r.height()))
            .collect();
        let Some(mut frame) = self
            .surface
            .begin()
            .map_err(AppError::surface("pixel_surface::Surface::begin"))?
        else {
            // There is no buffer to draw in, for a hidden window for example: draw another frame later.
            self.screenshots.splice(0..0, screenshots);
            self.repaint_before(Instant::now() + RETRY_DELAY);
            return Ok(());
        };
        // What changed since this buffer was last shown, before this frame.
        let missed = frame.missed().into_iter().map(|r| DirtyRect {
            min_x: r.x,
            min_y: r.y,
            max_x: r.right(),
            max_y: r.bottom(),
        });
        let stride = frame.stride();
        self.renderer.draw(
            &mut BufferMutRef::with_stride(
                zerocopy::transmute_mut!(frame.pixels_mut()),
                width,
                height,
                stride,
            ),
            missed,
        );

        let image = (!screenshots.is_empty()).then(|| {
            let size = [width as usize, height as usize];
            Arc::new(screenshot(
                frame.pixels(),
                size,
                stride as usize,
                self.opaque,
            ))
        });

        #[cfg(feature = "raster_stats")]
        let present_start = std::time::Instant::now();
        frame
            .present(damage)
            .map_err(AppError::surface("pixel_surface::Frame::present"))?;
        if show_all {
            self.pixels_lost = false;
        }
        #[cfg(feature = "raster_stats")]
        {
            self.renderer.stats().winit_present.mark(present_start);
        }

        if let Some(image) = image {
            for callback in screenshots {
                callback.complete(image.clone());
            }
        }
        Ok(())
    }

    fn process_commands(&mut self, commands: Vec<ViewportCommand>) {
        let mut actions = Vec::new();
        for command in commands {
            match command {
                ViewportCommand::Visible(visible) => self.set_visible(visible),
                ViewportCommand::Fullscreen(fullscreen) if !self.visible => {
                    self.hidden_fullscreen = fullscreen.then_some(Fullscreen::Borderless(None));
                }
                ViewportCommand::SetMonitor(index) if !self.visible => {
                    if let Some(monitor) = self.window.available_monitors().nth(index) {
                        self.hidden_fullscreen = Some(Fullscreen::Borderless(Some(monitor)));
                    }
                }
                command => egui_winit::process_viewport_commands(
                    &self.egui_context,
                    &mut self.viewport_info,
                    [command],
                    &self.window,
                    &mut actions,
                ),
            }
        }

        // The next frame gets their events, and those of the window as `Close`.
        let mut repaint = !self.viewport_info.events.is_empty();
        for action in actions {
            repaint = true;
            let event = match action {
                ActionRequested::Screenshot(callback) => {
                    self.screenshots.push(callback);
                    None
                }
                ActionRequested::Cut => Some(egui::Event::Cut),
                ActionRequested::Copy => Some(egui::Event::Copy),
                ActionRequested::Paste => self.paste_event(),
                // The app always runs, and nobody sees what a hidden window would draw.
                ActionRequested::PaintWhileHidden => None,
            };
            self.egui_winit.egui_input_mut().events.extend(event);
        }
        if repaint {
            self.repaint_before(Instant::now());
        }
    }

    /// The content of the clipboard: its text, else its image.
    fn paste_event(&mut self) -> Option<egui::Event> {
        if let Some(text) = self.egui_winit.clipboard_text() {
            let text = text.replace("\r\n", "\n");
            (!text.is_empty()).then_some(egui::Event::Paste(text))
        } else {
            let image = self.egui_winit.clipboard_image()?;
            Some(egui::Event::PasteImage(Arc::new(image)))
        }
    }

    fn set_visible(&mut self, visible: bool) {
        if visible == self.visible {
            return;
        }
        if !visible && !can_hide(&self.window) {
            // It would stay on screen without being updated.
            return;
        }
        self.visible = visible;
        if visible {
            self.window.set_visible(true);
            self.window.set_fullscreen(self.hidden_fullscreen.take());
            self.pixels_lost = true;
            self.show_all_at = X11_OR_WAYLAND.then(|| Instant::now() + SHOWN_DELAY);
        } else {
            // Needed because otherwise fullscreen mode never works again.
            self.hidden_fullscreen = self.window.fullscreen();
            self.window.set_fullscreen(None);

            // Needed because otherwise cursor grab needs to be manually set to none before it
            // can be enabled again
            _ = self.window.set_cursor_grab(CursorGrabMode::None);

            self.window.set_visible(false);
        }
    }
}

/// This struct contains statistics as well as possible interactions with the software renderer.
///
/// # Example
/// ```rust
///  use egui_cpu::{App, Backend};
///
/// struct MyApp {
///
/// }
///
/// impl App for MyApp {
///     fn ui(&mut self, ui: &mut egui::Ui, backend: &mut Backend) {
///         ui.label(format!(
///             "Frame Time {}ms",
///             backend.last_frame_time().unwrap_or_default().as_millis()
///         ));
///     }
/// }
/// ```
pub struct Backend {
    last_frame_time: Option<Duration>,

    #[cfg(feature = "raster_stats")]
    stats: Arc<RenderStats>,
}

impl Backend {
    /// Returns the rendering duration of the last frame if this information is available.
    /// Returns none otherwise.
    pub fn last_frame_time(&self) -> Option<Duration> {
        self.last_frame_time
    }

    /// Show the detailed timings of the last frame, see [`Renderer::display_stats`].
    #[cfg(feature = "raster_stats")]
    pub fn display_stats(&self, ui: &mut egui::Ui) {
        self.stats.render(ui);
    }
}

/// Implement this trait to write apps using the optional winit backend similarly to eframe's App.
pub trait App {
    /// Called for each frame, to show the UI.
    ///
    /// `ui` covers the whole window, without margin nor background: use [`egui::CentralPanel`] to have them.
    /// Its [`Context`] is `ui.ctx()`, that can be cloned, to call [`Context::request_repaint`] from another thread
    /// for example.
    ///
    /// When the window is asked to close, by the user or by [`ViewportCommand::Close`], one more frame runs with
    /// [`ViewportInfo::close_requested`] set (`ui.input(|i| i.viewport().close_requested())`).
    /// Send [`ViewportCommand::CancelClose`] in that frame to keep the window open.
    ///
    /// It is also called while the window is hidden or minimized, at most 10 times per second.
    fn ui(&mut self, ui: &mut egui::Ui, backend: &mut Backend);

    /// Called once, when the window closes, after its last frame.
    fn on_exit(&mut self, _ctx: &Context) {}
}

/// The configuration of the window and of the renderer.
#[derive(Debug, Clone)]
pub struct Config {
    /// The underlying egui viewport builder that is used to create the window with winit.
    pub viewport_builder: ViewportBuilder,

    /// Define the caching mode of the renderer
    ///
    /// Default is [`Caching::Tiles`]!
    pub caching: Caching,
}

impl Config {
    /// The default configuration: a window of 320x200 points.
    pub fn new() -> Self {
        Self {
            // CGA
            viewport_builder: ViewportBuilder::default().with_inner_size([320.0, 200.0]),
            caching: Caching::Tiles,
        }
    }

    /// The window to create: its title, size, icon, etc.
    pub fn viewport_builder(mut self, viewport_builder: ViewportBuilder) -> Self {
        self.viewport_builder = viewport_builder;
        self
    }

    /// Define the caching mode of the renderer
    ///
    /// Default is [`Caching::Tiles`]!
    pub const fn caching(mut self, caching: Caching) -> Self {
        self.caching = caching;
        self
    }
}

impl Default for Config {
    fn default() -> Self {
        Self::new()
    }
}

/// How long to wait after a frame without any buffer to draw it in.
const RETRY_DELAY: Duration = Duration::from_millis(100);

/// How long after a window is shown to draw all its pixels again.
///
/// X11 loses those drawn before it is really on screen, and some window managers, like that of Cinnamon, don't tell when
/// it is.
const SHOWN_DELAY: Duration = Duration::from_millis(200);

/// Whether the platform is one of X11 or Wayland.
const X11_OR_WAYLAND: bool = cfg!(all(
    unix,
    not(any(target_vendor = "apple", target_os = "android"))
));

/// The least time between two frames of a hidden window.
const HIDDEN_FRAME_DELAY: Duration = Duration::from_millis(100);

/// The pixel format of the window buffers, the renderer writing it without conversion.
#[cfg(not(target_os = "android"))]
const NATIVE_FORMAT: (ColorFieldOrder, pixel_surface::Format) =
    (ColorFieldOrder::Bgra, pixel_surface::Format::Bgra8);
#[cfg(target_os = "android")]
const NATIVE_FORMAT: (ColorFieldOrder, pixel_surface::Format) =
    (ColorFieldOrder::Rgba, pixel_surface::Format::Rgba8);

/// Whether winit can hide the window: its `set_visible` does nothing on Wayland and Android.
fn can_hide(window: &Window) -> bool {
    !matches!(
        window.window_handle().map(|handle| handle.as_raw()),
        Ok(RawWindowHandle::Wayland(_) | RawWindowHandle::AndroidNdk(_))
    )
}

/// Exits, even from `about_to_wait`: Windows would first wait for the next event there, that may never come.
fn exit_now(elwt: &ActiveEventLoop) {
    elwt.set_control_flow(ControlFlow::Poll);
    elwt.exit();
}

/// Copies the pixels of a window buffer, in the native format and `stride` pixels from a row to the next.
fn screenshot(
    pixels: &[u32],
    [width, height]: [usize; 2],
    stride: usize,
    opaque: bool,
) -> ColorImage {
    let color = |pixel: &u32| {
        let [r, g, b, a] = match (NATIVE_FORMAT.0, pixel.to_ne_bytes()) {
            (ColorFieldOrder::Rgba, rgba) => rgba,
            (ColorFieldOrder::Bgra, [b, g, r, a]) => [r, g, b, a],
        };
        // The alpha of an opaque window is ignored when it is shown.
        Color32::from_rgba_premultiplied(r, g, b, if opaque { 255 } else { a })
    };
    let pixels = pixels
        .chunks(stride)
        .take(height)
        .flat_map(|row| row[..width].iter().map(color))
        .collect();
    ColorImage::new([width, height], pixels)
}

/// Starts the app.
pub fn run_app<T: App>(
    settings: Config,
    egui_app_factory: impl FnMut(Context) -> T,
) -> Result<(), AppError> {
    let renderer = Renderer::new(NATIVE_FORMAT.0).with_caching(settings.caching);

    let event_loop: EventLoop<UserEvent> = EventLoop::with_user_event()
        .build()
        .map_err(|e| AppError::EventLoop(Box::new(e)))?;

    let egui_ctx = Context::default();

    let event_loop_proxy = event_loop.create_proxy();
    egui_ctx.set_request_repaint_callback(move |info| {
        let when = Instant::now() + info.delay;
        let cumulative_pass_nr = info.current_cumulative_pass_nr;
        event_loop_proxy
            .send_event(UserEvent::RequestRepaint {
                viewport_id: info.viewport_id,
                when,
                cumulative_pass_nr,
            })
            .ok();
    });

    let mut app = WinitAppStateMachine::new(settings.clone(), renderer, egui_app_factory, egui_ctx);

    if let Err(event_loop_error) = event_loop.run_app(&mut app) {
        if let WinitAppStateMachine::Dead(Some(app_err)) = app {
            return Err(AppError::SuppressedEventLoop {
                event_loop_error: Box::new(event_loop_error),
                suppressed: Box::new(app_err),
            });
        }

        return Err(AppError::EventLoop(Box::new(event_loop_error)));
    }

    if let WinitAppStateMachine::Dead(Some(app_err)) = app {
        return Err(app_err);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn screenshot_skips_the_padding_and_reads_the_native_format() {
        let native = |[r, g, b, a]: [u8; 4]| {
            u32::from_ne_bytes(match NATIVE_FORMAT.0 {
                ColorFieldOrder::Rgba => [r, g, b, a],
                ColorFieldOrder::Bgra => [b, g, r, a],
            })
        };
        let colors = [[1, 2, 3, 4], [10, 20, 30, 255], [0; 4], [5, 6, 7, 8]];
        let [a, b, c, d] = colors.map(native);
        // The last row ends without padding
        let pixels = [a, b, u32::MAX, c, d];

        for opaque in [false, true] {
            let image = screenshot(&pixels, [2, 2], 3, opaque);
            assert_eq!(image.resolution(), [2, 2]);
            let expected = colors.map(|[r, g, b, a]| {
                Color32::from_rgba_premultiplied(r, g, b, if opaque { 255 } else { a })
            });
            assert_eq!(image.pixels(), expected);
        }
    }
}
