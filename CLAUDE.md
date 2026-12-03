# CLAUDE.md

## Commands

```bash
cargo build
cargo run --release                         # device menu
cargo run --release /dev/cu.usbserial-...   # serial device, skip the menu
```

## Architecture

One file: `src/main.rs`, a Bevy 0.18 app. Stage history is in the comment at the top.

- Input comes from `spaceball-rs` (path dependency `../spaceball-rs`, feature `hid`). The device runs on a background thread (`start_input_thread`) and writes `PlayerState` through `Arc<Mutex<_>>`.
- `AppState::DeviceSelect` shows the device menu (`spawn_device_menu`, `poll_device_scan`, `device_menu_input`, `rebuild_device_menu`). `spaceball_rs::list_devices()` runs on a thread because serial probes take seconds.
- `AppState::Playing` runs the gameplay systems.
- `GilrsPlugin` is disabled: the game reads the Orbotron through `spaceball-rs`, and gilrs logs a warning every frame for it.
