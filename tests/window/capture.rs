//! What the screen shows.

/// The RGB pixels of a part of the screen, `None` where it can't be captured.
#[cfg(not(any(windows, target_os = "linux")))]
pub fn capture(_position: [i32; 2], _size: [u32; 2]) -> Option<Vec<[u8; 3]>> {
    None
}

#[cfg(target_os = "linux")]
pub fn capture(position: [i32; 2], size: [u32; 2]) -> Option<Vec<[u8; 3]>> {
    Some(if std::env::var_os("WAYLAND_DISPLAY").is_some() {
        weston(size)
    } else {
        x11(position, size)
    })
}

#[cfg(target_os = "linux")]
fn x11([x, y]: [i32; 2], [width, height]: [u32; 2]) -> Vec<[u8; 3]> {
    use x11rb::{
        connection::Connection as _,
        protocol::xproto::{ConnectionExt as _, ImageFormat},
    };

    let (conn, screen) = x11rb::connect(None).unwrap();
    let root = conn.setup().roots[screen].root;
    let [x, y] = [x, y].map(|v| v as i16);
    let [width, height] = [width, height].map(|v| v as u16);
    let image = conn
        .get_image(ImageFormat::Z_PIXMAP, root, x, y, width, height, u32::MAX)
        .unwrap()
        .reply()
        .unwrap();
    let (pixels, _) = image.data.as_chunks::<4>();
    pixels.iter().map(|&[b, g, r, _]| [r, g, b]).collect()
}

/// The kiosk shell stretches the window to the whole output: its position is ignored.
#[cfg(target_os = "linux")]
fn weston([width, height]: [u32; 2]) -> Vec<[u8; 3]> {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("screenshot-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let status = std::process::Command::new("weston-screenshooter")
        .current_dir(&dir)
        .env("XDG_PICTURES_DIR", &dir)
        .status()
        .expect("needs weston-screenshooter");
    assert!(status.success(), "weston-screenshooter: {status}");
    let file = std::fs::read_dir(&dir).unwrap().next().unwrap().unwrap();
    let screen = image::open(file.path()).unwrap().into_rgb8();
    std::fs::remove_dir_all(&dir).unwrap();
    let window = image::imageops::crop_imm(&screen, 0, 0, width, height).to_image();
    window.pixels().map(|pixel| pixel.0).collect()
}

/// Read from the screen, so composed by DWM: the DC of the window lacks what `Windows.UI.Composition` shows.
#[cfg(windows)]
pub fn capture([x, y]: [i32; 2], [width, height]: [u32; 2]) -> Option<Vec<[u8; 3]>> {
    use std::ptr::null_mut;
    use windows_sys::Win32::Graphics::Gdi::{
        BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BitBlt, CreateCompatibleBitmap, CreateCompatibleDC,
        DIB_RGB_COLORS, DeleteDC, DeleteObject, GetDC, GetDIBits, ReleaseDC, SRCCOPY, SelectObject,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::SetProcessDPIAware;

    let (w, h) = (width as i32, height as i32);
    let mut info = BITMAPINFO {
        bmiHeader: BITMAPINFOHEADER {
            biSize: size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: w,
            biHeight: -h, // top row first
            biPlanes: 1,
            biBitCount: 32,
            biCompression: BI_RGB,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut pixels = vec![[0_u8; 4]; width as usize * height as usize];
    // SAFETY: `pixels` holds `height` rows of `width` 32 bits pixels, and the bitmap is no longer selected when read.
    let (copied, rows) = unsafe {
        // In pixels, whatever the scale of the screen is.
        SetProcessDPIAware();
        let screen = GetDC(null_mut());
        let dc = CreateCompatibleDC(screen);
        let bitmap = CreateCompatibleBitmap(screen, w, h);
        let default_bitmap = SelectObject(dc, bitmap);
        let copied = BitBlt(dc, 0, 0, w, h, screen, x, y, SRCCOPY);
        SelectObject(dc, default_bitmap);
        let data = pixels.as_mut_ptr().cast();
        let rows = GetDIBits(dc, bitmap, 0, height, data, &mut info, DIB_RGB_COLORS);
        DeleteObject(bitmap);
        DeleteDC(dc);
        ReleaseDC(null_mut(), screen);
        (copied, rows)
    };
    assert_ne!(copied, 0, "BitBlt from the screen");
    assert_eq!(rows, h, "GetDIBits");
    Some(pixels.iter().map(|&[b, g, r, _]| [r, g, b]).collect())
}
