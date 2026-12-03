# asteroids3d

A 3D Asteroids game in Bevy, played with a six-degrees-of-freedom controller
through [spaceball-rs](../spaceball-rs).

## Controllers

At start the game scans for controllers and shows a menu:

- Spaceball 1003/2003/3003 on a USB-serial port
- SpaceOrb 360 on a USB-serial port
- SpaceOrb 360 through an Orbotron 9001 USB adapter (USB HID)
- "Play without a device" (static camera)

Select with Up/Down + Enter, the number keys or the mouse. Press R to scan again.

## Run

`spaceball-rs` must be in the directory next to this one.

```sh
cargo run --release
cargo run --release /dev/cu.usbserial-0001   # serial device, no menu
```

## Controls

- Move the ball to fly; twist and tilt it to turn.
- Any controller button fires. (Through an Orbotron, A and B alone do nothing: the adapter uses them as shift keys for C–F.)

The stage history of the game is in the comment at the top of `src/main.rs`.
