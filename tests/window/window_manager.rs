//! A minimal X11 window manager. Real ones take some time to show a window: what is drawn before is lost.

use std::{thread, time::Duration};
use x11rb::{
    connection::Connection as _,
    protocol::{
        Event,
        xproto::{ChangeWindowAttributesAux, ConfigureWindowAux, ConnectionExt as _, EventMask},
    },
};

const DELAY: Duration = Duration::from_millis(100);

/// Manages the windows until the end of the process.
pub fn start() {
    let (conn, screen) = x11rb::connect(None).unwrap();
    let root = conn.setup().roots[screen].root;
    let redirect = ChangeWindowAttributesAux::new().event_mask(EventMask::SUBSTRUCTURE_REDIRECT);
    conn.change_window_attributes(root, &redirect)
        .unwrap()
        .check()
        .expect("there is another window manager");
    thread::spawn(move || {
        loop {
            match conn.wait_for_event().unwrap() {
                Event::MapRequest(event) => {
                    thread::sleep(DELAY);
                    conn.map_window(event.window).unwrap();
                }
                Event::ConfigureRequest(event) => {
                    let changes = ConfigureWindowAux::from_configure_request(&event);
                    conn.configure_window(event.window, &changes).unwrap();
                }
                // The window of a request may be gone
                _ => {}
            }
            conn.flush().unwrap();
        }
    });
}
