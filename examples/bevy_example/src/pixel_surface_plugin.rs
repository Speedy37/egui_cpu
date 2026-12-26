use bevy::{
    ecs::system::SystemState,
    prelude::*,
    window::{PrimaryWindow, RawHandleWrapper, ThreadLockedRawWindowHandleWrapper, WindowResized},
    winit::WINIT_WINDOWS,
};

use egui_software_backend::BufferMutRef;
use pixel_surface::{Alpha, Region, Surface};

pub struct PixelSurfacePlugin;

impl Plugin for PixelSurfacePlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(PreUpdate, resize)
            .add_systems(Startup, startup);
    }
}

pub fn resize(
    mut events: MessageReader<WindowResized>,
    mut windows: Query<(Entity, &mut Window), With<PrimaryWindow>>,
    mut surface: NonSendMut<FrameSurface>,
) {
    if events.is_empty() {
        return;
    }
    events.clear();

    let Ok((_bevy_window_entity, bevy_window)) = windows.single_mut() else {
        return;
    };

    let width = bevy_window.physical_width().max(1);
    let height = bevy_window.physical_height().max(1);

    surface.width = width;
    surface.height = height;
    surface.surface.resize(width, height).unwrap();
}

pub struct FrameSurface {
    pub surface: Surface<ThreadLockedRawWindowHandleWrapper>,
    pub width: u32,
    pub height: u32,
}

impl FrameSurface {
    /// Fill a buffer with `clear_color`, let `draw` render over it, and show it.
    pub fn frame(&mut self, clear_color: Color, draw: impl FnOnce(&mut BufferMutRef<'_>)) {
        let clear = rgba_to_u32(clear_color.to_srgba().to_vec4(), self.surface.format());
        let Some(mut frame) = self.surface.begin().unwrap() else {
            return; // No buffer to draw in for now
        };
        let (width, height, stride) = (frame.width(), frame.height(), frame.stride());
        let pixels = frame.pixels_mut();
        for y in 0..height as usize {
            let start = y * stride as usize;
            pixels[start..start + width as usize].fill(clear);
        }
        draw(&mut BufferMutRef::with_stride(
            zerocopy::transmute_mut!(pixels),
            width,
            height,
            stride,
        ));
        frame.present(Region::ALL).unwrap();
    }
}

#[allow(clippy::type_complexity)]
pub fn startup(world: &mut World, params: &mut SystemState<Query<Entity, With<PrimaryWindow>>>) {
    WINIT_WINDOWS.with_borrow(|winit_windows| {
        let primary_window = params.get_mut(world);

        let primary_window = primary_window
            .single()
            .expect("Expected PrimaryWindow entity");

        let window = winit_windows
            .get_window(primary_window)
            .expect("Expected winit window matching PrimaryWindow entity");
        let handle = RawHandleWrapper::new(window).unwrap();

        // SAFETY: `FrameSurface` is `!Send`, `!Sync` and threrefore only accessed on the main thread.
        let raw_window = unsafe { handle.get_handle() };
        let mut surface = Surface::new(raw_window, Alpha::Opaque).unwrap();

        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);
        surface.resize(width, height).unwrap();

        world.insert_non_send_resource(FrameSurface {
            surface,
            width,
            height,
        });
    });
}

#[inline(always)]
pub fn rgba_to_u32(v: Vec4, format: pixel_surface::Format) -> u32 {
    let [r, g, b, a] = v
        .to_array()
        .map(|c| (c.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
    match format {
        pixel_surface::Format::Bgra8 => u32::from_le_bytes([b, g, r, a]),
        pixel_surface::Format::Rgba8 => u32::from_le_bytes([r, g, b, a]),
    }
}
