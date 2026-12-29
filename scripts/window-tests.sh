#!/bin/sh
# Runs tests/window on a display server of its own, without showing anything:
#   scripts/window-tests.sh [x11] [wayland]
# Needs xvfb and weston; both of them run by default.
set -eu
cd "$(dirname "$0")/.."

dir=$(mktemp -d)
server=
stop() {
    if [ -n "$server" ]; then
        kill "$server" 2>/dev/null || true
        wait "$server" 2>/dev/null || true
        server=
    fi
}
trap 'stop; rm -rf "$dir"' EXIT
trap 'exit 1' INT TERM

# Wait for the file $1 to exist and not be empty, or be a socket.
wait_for() {
    for _ in $(seq 100); do
        if [ -s "$1" ] || [ -S "$1" ]; then return; fi
        kill -0 "$server" 2>/dev/null || break
        sleep 0.1
    done
    echo "the display server did not start" >&2
    fail
}

fail() {
    echo "the log of the display server:" >&2
    cat "$dir/log" >&2
    exit 1
}

x11() {
    : >"$dir/display"
    Xvfb -displayfd 3 -screen 0 800x600x24 -nolisten tcp 3>"$dir/display" >"$dir/log" 2>&1 &
    server=$!
    wait_for "$dir/display"
    env -u WAYLAND_DISPLAY -u WAYLAND_SOCKET DISPLAY=":$(cat "$dir/display")" \
        EGUI_CPU_WINDOW_TEST=x11 timeout 120 cargo test --test window || fail
    stop
}

wayland() {
    XDG_RUNTIME_DIR="$dir" weston --no-config --backend=headless --renderer=pixman \
        --shell=kiosk-shell.so --width=640 --height=480 --idle-time=0 --socket=egui-cpu --debug \
        >"$dir/log" 2>&1 &
    server=$!
    wait_for "$dir/egui-cpu"
    env -u DISPLAY -u WAYLAND_SOCKET XDG_RUNTIME_DIR="$dir" WAYLAND_DISPLAY=egui-cpu \
        EGUI_CPU_WINDOW_TEST=wayland timeout 120 cargo test --test window || fail
    stop
}

cargo test --no-run --test window
[ $# -gt 0 ] || set -- x11 wayland
for name in "$@"; do
    echo "== $name"
    case $name in
        x11) x11 ;;
        wayland) wayland ;;
        *) echo "unknown display server $name" >&2; exit 2 ;;
    esac
done
