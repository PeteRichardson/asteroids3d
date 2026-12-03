//! asteroids3d
//!
//! Usage:  cargo run --release [/dev/cu.usbserial-...]
//!
//! With no argument the game starts on a device menu that lists every 6DOF
//! device found: a Spaceball or SpaceOrb on a serial port, or a SpaceOrb
//! through an Orbotron 9001 USB adapter. Select with Up/Down + Enter, the
//! number keys or the mouse; R scans again. With a serial port argument the
//! menu is skipped.
//!
//! ── Stage 1 ─────────────────────────────────────────────────────────────────
//! Window + static 3-D scene.  A perspective camera and 20 rocky spheres.
//!
//! ── Stage 2 ─────────────────────────────────────────────────────────────────
//! POV camera driven by Spaceball 6-DOF input.
//!
//! The camera is the player: ball translation events move it along its own
//! local axes; ball rotation events rotate it in its own local frame (intrinsic
//! yaw-pitch-roll).  Pick button resets to the origin.
//!
//! Spaceball is optional — the scene renders with a static camera if no device
//! is available.
//!
//! ── Stage 3 ─────────────────────────────────────────────────────────────────
//! Asteroid field.
//!
//! Placeholder spheres become proper Asteroid entities carrying a radius field
//! (needed for collision in Stage 6).  Spawning is extracted into
//! spawn_asteroid_field so later stages can refill the field as the player
//! moves.  A HUD overlay shows the live asteroid count.
//!
//! ── Stage 4 ─────────────────────────────────────────────────────────────────
//! Asteroid visual character.
//!
//! Each asteroid gets a unique procedurally-generated lumpy mesh: a sphere with
//! vertices randomly perturbed along their radial direction.  Flat normals give
//! the surface a faceted, rock-like appearance.
//!
//! ── Stage 5 ─────────────────────────────────────────────────────────────────
//! Asteroid drift.
//!
//! Each asteroid moves with a constant linear velocity and spins on a random
//! axis.  When an asteroid drifts farther than ASTEROID_RESPAWN_DIST from the
//! player it is despawned and a fresh one is spawned nearby, keeping the field
//! always populated around the player.
//!
//! ── Stage 6 ─────────────────────────────────────────────────────────────────
//! Asteroid collisions.
//!
//! When two asteroid spheres overlap, both are destroyed and each independently
//! splits into two fragments that fly apart along the collision normal.
//! Fragments below ASTEROID_MIN_RADIUS simply vanish.
//! A refill_asteroids system tops up the field after any net loss.
//!
//! ── Stage 7 ─────────────────────────────────────────────────────────────────
//! Shooting.
//!
//! Spaceball button 1 fires a glowing bullet from the camera position along
//! its forward axis.  Bullets travel at BULLET_SPEED, expire after
//! BULLET_LIFETIME seconds, and split any asteroid they hit (same fragment
//! rules as Stage 6).  A score counter increments by one per hit asteroid
//! and is shown in the HUD below the asteroid count.
//!
//! ── Stage 8 ─────────────────────────────────────────────────────────────────
//! Wave system.
//!
//! The field is no longer infinite.  The player must destroy every asteroid
//! (including all fragments) to clear a wave.  After a WAVE_CLEAR_PAUSE
//! second pause a new wave begins with WAVE_INCREMENT extra asteroids.
//! Asteroids that drift out of range simply vanish — they are not replaced.
//!
//! ── Stage 9 ─────────────────────────────────────────────────────────────────
//! Wormhole gravity.
//!
//! A wormhole at the origin exerts gravitational attraction on all asteroids
//! (a = GRAVITY / r²).  A small per-second velocity damping (ORBIT_DAMPING)
//! causes orbits to slowly spiral inward.  Asteroids spawned with a tangential
//! velocity slightly below circular orbital speed follow unique spiralling
//! paths.  Asteroids that reach the wormhole are ingested, costing the player
//! one shield.  Losing all shields ends the game.  A glowing sphere marks the
//! wormhole; the player is repelled from its immediate vicinity.
//!
//! ── Stage 10 ────────────────────────────────────────────────────────────────
//! Device menu.
//!
//! Moved out of spaceball-rs into its own crate. The game starts in the
//! DeviceSelect state: a background thread scans for devices with
//! spaceball_rs::list_devices and the menu shows the result. Selecting an
//! entry opens it, starts the input thread and enters the Playing state.
//! Gameplay systems run only in Playing.  Any controller button now fires:
//! through an Orbotron, SpaceOrb buttons A and B send nothing when pressed alone.
//! ────────────────────────────────────────────────────────────────────────────

use std::sync::{Arc, Mutex};
use std::time::Instant;

use bevy::mesh::VertexAttributeValues;
use bevy::prelude::*;
use bevy::window::WindowResolution;
use rand::{Rng, RngExt, SeedableRng, rngs::Xoshiro256PlusPlus};
use spaceball_rs::{DeviceEvent, DeviceInfo, InputMode, SixDofDevice, list_devices, probe, process};

/// Starting number of asteroids for wave 1.
const INITIAL_WAVE_SIZE: usize = 5;
/// Additional asteroids added per wave.
const WAVE_INCREMENT: usize = 2;
/// Seconds to pause between a wave clearing and the next wave spawning.
const WAVE_CLEAR_PAUSE: f32 = 3.0;
/// Asteroids are spawned in a shell at this distance range from the player.
const ASTEROID_MIN_DIST: f32 = 20.0;
const ASTEROID_MAX_DIST: f32 = 80.0;
/// Number of background stars.
const STAR_COUNT: usize = 600;
/// Safety despawn distance from origin; catches fragments that escape gravity.
const ASTEROID_DESPAWN_DIST: f32 = 300.0;
/// Gravitational acceleration constant: asteroid a = GRAVITY / r² toward origin.
const GRAVITY: f32 = 800.0;
/// Fractional velocity loss per second; causes orbits to slowly spiral inward.
const ORBIT_DAMPING: f32 = 0.003;
/// Asteroids inside this radius of the origin are ingested by the wormhole.
const WORMHOLE_RADIUS: f32 = 4.0;
/// Player position is clamped to at least this distance from the wormhole.
const PLAYER_DANGER_RADIUS: f32 = 10.0;
/// Starting number of shields; each asteroid ingested by the wormhole costs one.
const INITIAL_SHIELDS: u32 = 5;
/// Asteroids at or above this radius are "large" and split into medium fragments.
const LARGE_RADIUS: f32 = 3.0;
/// Fixed radius of the medium fragments spawned when a large asteroid splits.
const MEDIUM_RADIUS: f32 = 1.5;
/// Speed added to each fragment along the collision normal on breakup (u/s).
const FRAGMENT_SPEED: f32 = 3.0;
/// Bullet travel speed (world units/sec).
const BULLET_SPEED: f32 = 80.0;
/// Bullet despawn time (seconds).
const BULLET_LIFETIME: f32 = 3.0;
/// Bullet collision radius (world units) — triggers the blast on contact.
const BULLET_RADIUS: f32 = 0.3;
/// Blast radius: all asteroids within this distance are split when a bullet
/// detonates (i.e. makes first contact with any asteroid).
const BLAST_RADIUS: f32 = 5.0;

// ── Components ───────────────────────────────────────────────────────────────

/// Marker + data for asteroid entities.
#[derive(Component)]
#[allow(dead_code)]
struct Asteroid {
    /// World-space collision radius (= Transform scale, since base mesh r = 1).
    radius: f32,
    /// Constant linear velocity in world space (units/sec).
    velocity: Vec3,
    /// Angular velocity as an axis-angle vector in world space (radians/sec).
    angular_velocity: Vec3,
}

/// Marker for the HUD text node that displays the asteroid count.
#[derive(Component)]
struct AsteroidCountText;

/// Bullet fired by the player.
#[derive(Component)]
struct Bullet {
    velocity: Vec3,
    /// Remaining lifetime in seconds; entity is despawned when this reaches 0.
    lifetime: f32,
}

/// Marker for the HUD text node that displays the score.
#[derive(Component)]
struct ScoreText;

/// Marker for the HUD text node that displays the current wave number.
#[derive(Component)]
struct WaveText;

/// Marker for the centered "Wave N Clear!" overlay (hidden during a wave).
#[derive(Component)]
struct WaveClearText;

/// Marker for the wormhole entity at the origin.
#[derive(Component)]
struct Wormhole;

/// Marker for the shields HUD text node.
#[derive(Component)]
struct ShieldsText;

/// Material handle kept alive so despawned asteroids can be respawned cheaply.
#[derive(Resource)]
struct AsteroidAssets {
    mat: Handle<StandardMaterial>,
}

/// Running total of asteroids destroyed by the player.
#[derive(Resource, Default)]
struct Score(u32);

/// Bullet mesh and material handles shared across all bullet entities.
#[derive(Resource)]
struct BulletAssets {
    mesh: Handle<Mesh>,
    mat: Handle<StandardMaterial>,
}

/// Tracks the current wave number and the countdown between waves.
#[derive(Resource)]
struct WaveState {
    wave: u32,
    /// Seconds remaining until the next wave spawns; 0.0 while a wave is active.
    clear_timer: f32,
    /// Set when all shields are gone; no new waves spawn after this point.
    game_over: bool,
}

impl Default for WaveState {
    fn default() -> Self {
        WaveState {
            wave: 1,
            clear_timer: 0.0,
            game_over: false,
        }
    }
}

/// Remaining shields — each asteroid ingested by the wormhole costs one.
#[derive(Resource)]
struct Shields(u32);

// ── Shared player state ──────────────────────────────────────────────────────

struct PlayerState {
    position: Vec3,
    orientation: Quat,
    /// Set by the background thread on a rising edge of button 1.
    /// Cleared by fire_bullets after spawning a bullet.
    fire_pressed: bool,
}

impl Default for PlayerState {
    fn default() -> Self {
        PlayerState {
            position: Vec3::new(0.0, 0.0, 50.0),
            orientation: Quat::IDENTITY,
            fire_pressed: false,
        }
    }
}

#[derive(Resource)]
struct Player(Arc<Mutex<PlayerState>>);

// ── App state and device menu ────────────────────────────────────────────────

#[derive(States, Default, Debug, Clone, PartialEq, Eq, Hash)]
enum AppState {
    /// Device menu shown over the scene; gameplay is paused.
    #[default]
    DeviceSelect,
    Playing,
}

/// Menu data. A scan runs on a background thread and puts its result in
/// `scan_result`; `poll_device_scan` moves it into `devices`.
#[derive(Resource, Default)]
struct DeviceMenu {
    devices: Vec<DeviceInfo>,
    selected: usize,
    scanning: bool,
    scan_result: Arc<Mutex<Option<Vec<DeviceInfo>>>>,
    /// Error from the last open attempt, shown under the list.
    message: Option<String>,
    /// Set when the entries must be built again.
    dirty: bool,
}

impl DeviceMenu {
    /// Entries: every device found, then "Play without a device".
    fn entry_count(&self) -> usize {
        self.devices.len() + 1
    }

    fn start_scan(&mut self) {
        self.scanning = true;
        self.message = None;
        self.dirty = true;
        let slot = Arc::clone(&self.scan_result);
        std::thread::spawn(move || {
            let found = list_devices();
            *slot.lock().unwrap() = Some(found);
        });
    }
}

/// Root node of the menu overlay.
#[derive(Component)]
struct MenuRoot;

/// Node that holds the entry list; its children are built again when the menu changes.
#[derive(Component)]
struct MenuList;

/// One selectable menu entry; the value is its index.
#[derive(Component)]
struct MenuEntry(usize);

// ── Entry point ──────────────────────────────────────────────────────────────

fn main() {
    let player_state = Arc::new(Mutex::new(PlayerState::default()));

    // A serial port argument skips the menu (the old command-line behaviour).
    let start_state = match std::env::args().nth(1) {
        Some(path) => {
            match probe(&path) {
                Ok(device) => {
                    eprintln!("{} connected on {path}", device.device_id());
                    start_input_thread(device, Arc::clone(&player_state));
                }
                Err(e) => eprintln!("No 6DOF device on {path} ({e}); camera is static"),
            }
            AppState::Playing
        }
        None => AppState::DeviceSelect,
    };

    App::new()
        .add_plugins(
            DefaultPlugins
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: "Asteroids 3D".into(),
                        resolution: WindowResolution::new(1280u32, 720u32),
                        ..default()
                    }),
                    ..default()
                })
                // Input comes from spaceball-rs. Without this, gilrs also
                // opens the Orbotron joystick and logs a warning every frame.
                .disable::<bevy::gilrs::GilrsPlugin>(),
        )
        .insert_state(start_state)
        .insert_resource(ClearColor(Color::BLACK))
        .insert_resource(Player(player_state))
        .insert_resource(Score::default())
        .insert_resource(WaveState::default())
        .insert_resource(Shields(INITIAL_SHIELDS))
        .init_resource::<DeviceMenu>()
        .add_systems(Startup, setup)
        .add_systems(OnEnter(AppState::DeviceSelect), spawn_device_menu)
        .add_systems(
            Update,
            (poll_device_scan, device_menu_input, rebuild_device_menu)
                .chain()
                .run_if(in_state(AppState::DeviceSelect)),
        )
        .add_systems(Update, (update_camera, update_hud))
        .add_systems(
            Update,
            (
                apply_player_repulsion,
                drift_asteroids,
                asteroid_collisions,
                fire_bullets,
                update_bullets,
                bullet_hits,
                update_score_hud,
                check_wave_clear,
                update_wave_hud,
                update_shields_hud,
            )
                .run_if(in_state(AppState::Playing)),
        )
        .run();
}

/// Read events from `device` on a background thread and apply them to the
/// shared player state. The thread ends when the device stream ends.
fn start_input_thread(mut device: Box<dyn SixDofDevice>, state_bg: Arc<Mutex<PlayerState>>) {
    std::thread::spawn(move || {
        let mode = InputMode::camera_control_default();
        let mut last = Instant::now();
        let mut prev_fire = false;
        for event in device.events() {
            match event {
                Ok(DeviceEvent::Motion(m)) => {
                    let dt = last.elapsed().as_secs_f32();
                    last = Instant::now();
                    let scaled = process(&m, &mode);
                    let mut s = state_bg.lock().unwrap();
                    // Move along the camera's own local axes.
                    // translation[2] is negated so that pushing the ball moves you
                    // forward (toward asteroids) and pulling backs away.
                    let world_move = s.orientation.mul_vec3(Vec3::new(
                        scaled.translation[0] * dt,
                        scaled.translation[1] * dt,
                        -scaled.translation[2] * dt,
                    ));
                    s.position += world_move;
                    // Rotate in the camera's local frame (intrinsic
                    // yaw → pitch → roll keeps the horizon intuitive).
                    let delta = Quat::from_euler(
                        EulerRot::YXZ,
                        scaled.rotation[1] * dt,
                        scaled.rotation[0] * dt,
                        scaled.rotation[2] * dt,
                    );
                    s.orientation = (s.orientation * delta).normalize();
                }
                Ok(DeviceEvent::Button(k)) => {
                    // Any button fires. On an Orbotron, A and B alone send
                    // nothing (they shift C–F), so "button 1" cannot fire there.
                    let fire_now = k.any_pressed();
                    if fire_now && !prev_fire {
                        state_bg.lock().unwrap().fire_pressed = true;
                    }
                    prev_fire = fire_now;
                }
                _ => {}
            }
        }
        eprintln!("6DOF device stream ended");
    });
}

fn spawn_device_menu(mut commands: Commands, mut menu: ResMut<DeviceMenu>) {
    commands
        .spawn((
            Node {
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                flex_direction: FlexDirection::Column,
                align_items: AlignItems::Center,
                justify_content: JustifyContent::Center,
                row_gap: Val::Px(16.0),
                position_type: PositionType::Absolute,
                ..default()
            },
            BackgroundColor(Color::srgba(0.0, 0.0, 0.05, 0.85)),
            GlobalZIndex(10),
            MenuRoot,
            DespawnOnExit(AppState::DeviceSelect),
        ))
        .with_children(|root| {
            root.spawn((
                Text::new("ASTEROIDS 3D"),
                TextFont { font_size: 48.0, ..default() },
                TextColor(Color::srgb(1.0, 0.85, 0.2)),
            ));
            root.spawn((
                Text::new("Select a controller"),
                TextFont { font_size: 22.0, ..default() },
                TextColor(Color::WHITE),
            ));
            root.spawn((
                Node {
                    flex_direction: FlexDirection::Column,
                    align_items: AlignItems::Stretch,
                    row_gap: Val::Px(6.0),
                    min_width: Val::Px(520.0),
                    ..default()
                },
                MenuList,
            ));
            root.spawn((
                Text::new("Up/Down + Enter, 1-9 or click to select    R: scan again"),
                TextFont { font_size: 14.0, ..default() },
                TextColor(Color::srgb(0.6, 0.6, 0.7)),
            ));
        });
    menu.start_scan();
}

/// Move a finished scan result into the menu.
fn poll_device_scan(mut menu: ResMut<DeviceMenu>) {
    if !menu.scanning {
        return;
    }
    let found = menu.scan_result.lock().unwrap().take();
    if let Some(found) = found {
        menu.devices = found;
        menu.selected = 0;
        menu.scanning = false;
        menu.dirty = true;
    }
}

fn device_menu_input(
    keys: Res<ButtonInput<KeyCode>>,
    entries: Query<(&Interaction, &MenuEntry), Changed<Interaction>>,
    mut menu: ResMut<DeviceMenu>,
    player: Res<Player>,
    mut next_state: ResMut<NextState<AppState>>,
) {
    if keys.just_pressed(KeyCode::KeyR) && !menu.scanning {
        menu.start_scan();
        return;
    }
    if menu.scanning {
        return;
    }
    let count = menu.entry_count();
    let mut choose: Option<usize> = None;

    if keys.just_pressed(KeyCode::ArrowDown) {
        menu.selected = (menu.selected + 1) % count;
        menu.dirty = true;
    }
    if keys.just_pressed(KeyCode::ArrowUp) {
        menu.selected = (menu.selected + count - 1) % count;
        menu.dirty = true;
    }
    if keys.just_pressed(KeyCode::Enter) || keys.just_pressed(KeyCode::NumpadEnter) {
        choose = Some(menu.selected);
    }
    const DIGITS: [KeyCode; 9] = [
        KeyCode::Digit1, KeyCode::Digit2, KeyCode::Digit3,
        KeyCode::Digit4, KeyCode::Digit5, KeyCode::Digit6,
        KeyCode::Digit7, KeyCode::Digit8, KeyCode::Digit9,
    ];
    for (i, key) in DIGITS.iter().enumerate() {
        if i < count && keys.just_pressed(*key) {
            choose = Some(i);
        }
    }
    for (interaction, entry) in &entries {
        match interaction {
            Interaction::Pressed => choose = Some(entry.0),
            Interaction::Hovered if menu.selected != entry.0 => {
                menu.selected = entry.0;
                menu.dirty = true;
            }
            _ => {}
        }
    }

    let Some(index) = choose else { return };
    menu.selected = index;
    menu.dirty = true;
    if index == menu.devices.len() {
        // "Play without a device".
        next_state.set(AppState::Playing);
        return;
    }
    let info = menu.devices[index].clone();
    match info.open() {
        Ok(device) => {
            eprintln!("Using {}", info.label());
            start_input_thread(device, Arc::clone(&player.0));
            next_state.set(AppState::Playing);
        }
        Err(e) => menu.message = Some(format!("Cannot open {}: {e}", info.label())),
    }
}

/// Build the entry list again after a scan, a selection change or an error.
fn rebuild_device_menu(
    mut commands: Commands,
    mut menu: ResMut<DeviceMenu>,
    list: Query<Entity, With<MenuList>>,
) {
    if !menu.dirty {
        return;
    }
    let Ok(list) = list.single() else { return };
    menu.dirty = false;
    commands.entity(list).despawn_related::<Children>();

    let line = |text: String, color: Color| {
        (Text::new(text), TextFont { font_size: 20.0, ..default() }, TextColor(color))
    };
    commands.entity(list).with_children(|list| {
        if menu.scanning {
            list.spawn(line("Scanning for devices...".into(), Color::srgb(0.7, 0.7, 0.8)));
            return;
        }
        if menu.devices.is_empty() {
            list.spawn(line("No 6DOF device found.".into(), Color::srgb(1.0, 0.5, 0.4)));
        }
        let labels = menu
            .devices
            .iter()
            .map(DeviceInfo::label)
            .chain(std::iter::once("Play without a device".to_string()));
        for (i, label) in labels.enumerate() {
            let selected = i == menu.selected;
            list.spawn((
                Button,
                Node {
                    padding: UiRect::axes(Val::Px(14.0), Val::Px(8.0)),
                    border: UiRect::all(Val::Px(2.0)),
                    ..default()
                },
                BorderColor::all(if selected { Color::srgb(1.0, 0.85, 0.2) } else { Color::NONE }),
                BackgroundColor(if selected {
                    Color::srgba(1.0, 1.0, 1.0, 0.12)
                } else {
                    Color::srgba(1.0, 1.0, 1.0, 0.04)
                }),
                MenuEntry(i),
            ))
            .with_child(line(format!("{}.  {label}", i + 1), Color::WHITE));
        }
        if let Some(msg) = &menu.message {
            list.spawn(line(msg.clone(), Color::srgb(1.0, 0.5, 0.4)));
        }
    });
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    // ── Camera ───────────────────────────────────────────────────────────────
    // Transform is overwritten every frame by update_camera; spawn at origin
    // facing -Z (Bevy's default camera forward direction).
    commands.spawn((Camera3d::default(), Transform::default()));

    // ── Lights ───────────────────────────────────────────────────────────────
    commands.spawn(AmbientLight {
        affects_lightmapped_meshes: true,
        color: Color::WHITE,
        brightness: 120.0,
    });
    commands.spawn((
        DirectionalLight {
            illuminance: 8_000.0,
            shadows_enabled: true,
            ..default()
        },
        Transform::from_rotation(Quat::from_euler(EulerRot::XYZ, -0.5, 0.5, 0.0)),
    ));
    // ── Wormhole ────────────────────────────────────────────────────────────────
    let wormhole_mat = materials.add(StandardMaterial {
        emissive: LinearRgba::new(1.0, 0.1, 8.0, 1.0), // deep purple glow
        ..default()
    });
    commands.spawn((
        Mesh3d(meshes.add(Sphere::new(WORMHOLE_RADIUS))),
        MeshMaterial3d(wormhole_mat),
        Transform::default(),
        Wormhole,
    ));
    commands.spawn((
        PointLight {
            color: Color::srgb(0.5, 0.1, 1.0),
            intensity: 100_000.0,
            range: 150.0,
            ..default()
        },
        Transform::default(),
    ));
    // ── Star field ─────────────────────────────────────────────────────────────
    // Stars are tiny emissive spheres placed very far away so they appear fixed.
    let star_mesh = meshes.add(Sphere::new(1.0));
    let star_mat = materials.add(StandardMaterial {
        emissive: LinearRgba::new(4.0, 4.2, 5.0, 1.0), // cool blue-white glow
        ..default()
    });
    let mut star_rng = Xoshiro256PlusPlus::seed_from_u64(7);
    for _ in 0..STAR_COUNT {
        let dir = loop {
            let v = Vec3::new(
                star_rng.random_range(-1.0_f32..1.0),
                star_rng.random_range(-1.0_f32..1.0),
                star_rng.random_range(-1.0_f32..1.0),
            );
            if v.length_squared() > 1e-4 {
                break v.normalize();
            }
        };
        let dist = star_rng.random_range(1_000.0_f32..3_000.0_f32);
        let size = star_rng.random_range(0.4_f32..1.2_f32);
        commands.spawn((
            Mesh3d(star_mesh.clone()),
            MeshMaterial3d(star_mat.clone()),
            Transform::from_translation(dir * dist).with_scale(Vec3::splat(size)),
        ));
    }

    // ── Asteroid field ────────────────────────────────────────────────────────
    let rock_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.50, 0.45, 0.40),
        perceptual_roughness: 0.9,
        ..default()
    });
    commands.insert_resource(AsteroidAssets {
        mat: rock_mat.clone(),
    });
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    spawn_asteroid_field(
        &mut commands,
        &mut meshes,
        &rock_mat,
        &mut rng,
        Vec3::ZERO,
        INITIAL_WAVE_SIZE,
    );

    // ── HUD ───────────────────────────────────────────────────────────────────
    commands.spawn((
        Text::new(format!("Asteroids: {INITIAL_WAVE_SIZE}")),
        TextFont {
            font_size: 18.0,
            ..default()
        },
        TextColor(Color::WHITE),
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(12.0),
            left: Val::Px(12.0),
            ..default()
        },
        AsteroidCountText,
    ));

    // ── Bullet assets ─────────────────────────────────────────────────────────
    let bullet_mesh = meshes.add(Sphere::new(1.0));
    let bullet_mat = materials.add(StandardMaterial {
        emissive: LinearRgba::new(8.0, 5.0, 0.5, 1.0), // hot orange glow
        ..default()
    });
    commands.insert_resource(BulletAssets {
        mesh: bullet_mesh,
        mat: bullet_mat,
    });

    // ── Score HUD ─────────────────────────────────────────────────────────────
    commands.spawn((
        Text::new("Score: 0"),
        TextFont {
            font_size: 18.0,
            ..default()
        },
        TextColor(Color::WHITE),
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(36.0),
            left: Val::Px(12.0),
            ..default()
        },
        ScoreText,
    ));
    // ── Wave HUD ─────────────────────────────────────────────────────────────
    commands.spawn((
        Text::new("Wave: 1"),
        TextFont {
            font_size: 18.0,
            ..default()
        },
        TextColor(Color::WHITE),
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(60.0),
            left: Val::Px(12.0),
            ..default()
        },
        WaveText,
    ));

    // ── Shields HUD ───────────────────────────────────────────────────────────
    commands.spawn((
        Text::new(format!("Shields: {INITIAL_SHIELDS}")),
        TextFont {
            font_size: 18.0,
            ..default()
        },
        TextColor(Color::srgb(0.3, 0.8, 1.0)),
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(84.0),
            left: Val::Px(12.0),
            ..default()
        },
        ShieldsText,
    ));

    // ── Wave-clear overlay (hidden while a wave is active) ────────────────────
    commands
        .spawn(Node {
            width: Val::Percent(100.0),
            height: Val::Percent(100.0),
            align_items: AlignItems::Center,
            justify_content: JustifyContent::Center,
            position_type: PositionType::Absolute,
            ..default()
        })
        .with_children(|parent| {
            parent.spawn((
                Text::new(""),
                TextFont {
                    font_size: 40.0,
                    ..default()
                },
                TextColor(Color::srgb(1.0, 0.85, 0.2)),
                Node::default(),
                Visibility::Hidden,
                WaveClearText,
            ));
        });
    // ── Crosshair ─────────────────────────────────────────────────────────────
    // Full-screen transparent flex container centers the zero-size anchor node.
    // The two bars are absolutely offset from that anchor so they cross at the
    // exact screen centre.
    commands
        .spawn(Node {
            width: Val::Percent(100.0),
            height: Val::Percent(100.0),
            align_items: AlignItems::Center,
            justify_content: JustifyContent::Center,
            position_type: PositionType::Absolute,
            ..default()
        })
        .with_children(|parent| {
            parent
                .spawn(Node {
                    width: Val::Px(0.0),
                    height: Val::Px(0.0),
                    ..default()
                })
                .with_children(|center| {
                    // Horizontal bar: 20 px wide, 2 px tall
                    center.spawn((
                        Node {
                            width: Val::Px(20.0),
                            height: Val::Px(2.0),
                            position_type: PositionType::Absolute,
                            left: Val::Px(-10.0),
                            top: Val::Px(-1.0),
                            ..default()
                        },
                        BackgroundColor(Color::srgba(1.0, 1.0, 1.0, 0.8)),
                    ));
                    // Vertical bar: 2 px wide, 20 px tall
                    center.spawn((
                        Node {
                            width: Val::Px(2.0),
                            height: Val::Px(20.0),
                            position_type: PositionType::Absolute,
                            left: Val::Px(-1.0),
                            top: Val::Px(-10.0),
                            ..default()
                        },
                        BackgroundColor(Color::srgba(1.0, 1.0, 1.0, 0.8)),
                    ));
                });
        });
}

// ── Systems ──────────────────────────────────────────────────────────────────

fn update_camera(player: Res<Player>, mut query: Query<&mut Transform, With<Camera3d>>) {
    let state = player.0.lock().unwrap();
    if let Ok(mut transform) = query.single_mut() {
        transform.translation = state.position;
        transform.rotation = state.orientation;
    }
}

fn spawn_asteroid_field(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    mat: &Handle<StandardMaterial>,
    rng: &mut impl Rng,
    center: Vec3,
    count: usize,
) {
    for _ in 0..count {
        let dir = loop {
            let v = Vec3::new(
                rng.random_range(-1.0_f32..1.0),
                rng.random_range(-1.0_f32..1.0),
                rng.random_range(-1.0_f32..1.0),
            );
            if v.length_squared() > 1e-4 {
                break v.normalize();
            }
        };
        let dist = rng.random_range(ASTEROID_MIN_DIST..ASTEROID_MAX_DIST);
        let scale = rng.random_range(LARGE_RADIUS..6.0_f32);
        let rock_mesh = make_rock_mesh(meshes, rng);
        // Tangential orbital velocity: perpendicular to the radial direction at a
        // random fraction of circular orbital speed so the asteroid orbits rather
        // than falling straight into the wormhole.
        let v_orb = (GRAVITY / dist).sqrt();
        let orbital_fraction = rng.random_range(0.60_f32..0.90_f32);
        let up = if dir.dot(Vec3::Y).abs() < 0.9 {
            Vec3::Y
        } else {
            Vec3::X
        };
        let tangent = dir.cross(up).normalize();
        let bitangent = dir.cross(tangent);
        let angle = rng.random_range(0.0_f32..std::f32::consts::TAU);
        let velocity = (tangent * angle.cos() + bitangent * angle.sin()) * v_orb * orbital_fraction;
        let angular_velocity = Vec3::new(
            rng.random_range(-0.3_f32..0.3),
            rng.random_range(-0.3_f32..0.3),
            rng.random_range(-0.3_f32..0.3),
        );

        commands.spawn((
            Mesh3d(rock_mesh),
            MeshMaterial3d(mat.clone()),
            Transform::from_translation(center + dir * dist).with_scale(Vec3::splat(scale)),
            Asteroid {
                radius: scale,
                velocity,
                angular_velocity,
            },
        ));
    }
}

/// Build a unique lumpy rock mesh by randomly perturbing sphere vertices.
///
/// Each vertex is scaled along its radial direction by an independent random
/// factor (0.75–1.25), then flat normals are computed for a faceted look.
fn make_rock_mesh(meshes: &mut Assets<Mesh>, rng: &mut impl Rng) -> Handle<Mesh> {
    let mut mesh: Mesh = Sphere::new(1.0).into();

    if let Some(VertexAttributeValues::Float32x3(positions)) =
        mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION)
    {
        for pos in positions.iter_mut() {
            let factor = rng.random_range(0.85_f32..1.15_f32);
            pos[0] *= factor;
            pos[1] *= factor;
            pos[2] *= factor;
        }
    }

    // Flat normals require each triangle to have its own vertex copies.
    mesh.duplicate_vertices();
    mesh.compute_flat_normals();

    meshes.add(mesh)
}

fn update_hud(
    asteroids: Query<(), With<Asteroid>>,
    mut text_query: Query<&mut Text, With<AsteroidCountText>>,
) {
    let count = asteroids.iter().count();
    if let Ok(mut t) = text_query.single_mut() {
        *t = Text::new(format!("Asteroids: {count}"));
    }
}

fn drift_asteroids(
    mut commands: Commands,
    time: Res<Time>,
    mut shields: ResMut<Shields>,
    mut query: Query<(Entity, &mut Transform, &mut Asteroid)>,
) {
    let dt = time.delta_secs();
    for (entity, mut transform, mut asteroid) in &mut query {
        // Gravitational pull toward the wormhole at the origin.
        let pos = transform.translation;
        let r_sq = pos.length_squared();
        let r = r_sq.sqrt();
        if r > 0.01 {
            // a = -pos.normalize() * GRAVITY / r²  =  -pos * GRAVITY / r³
            asteroid.velocity += -pos * (GRAVITY / (r * r_sq)) * dt;
        }
        // Tidal damping slowly decays orbits into inward spirals.
        asteroid.velocity *= 1.0 - ORBIT_DAMPING * dt;
        // Translate and spin.
        transform.translation += asteroid.velocity * dt;
        let spin = Quat::from_scaled_axis(asteroid.angular_velocity * dt);
        transform.rotation = (transform.rotation * spin).normalize();
        // Ingest if inside the wormhole.
        if transform.translation.length() < WORMHOLE_RADIUS {
            commands.entity(entity).despawn();
            shields.0 = shields.0.saturating_sub(1);
        } else if transform.translation.length() > ASTEROID_DESPAWN_DIST {
            // Safety net for any fragment whose velocity exceeds escape speed.
            commands.entity(entity).despawn();
        }
    }
}

fn asteroid_collisions(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    assets: Res<AsteroidAssets>,
    query: Query<(Entity, &Transform, &Asteroid)>,
) {
    // Snapshot all data upfront to enable pair iteration without borrow conflicts.
    let asteroids: Vec<(Entity, Vec3, f32, Vec3, Vec3)> = query
        .iter()
        .map(|(e, t, a)| (e, t.translation, a.radius, a.velocity, a.angular_velocity))
        .collect();

    let mut handled: Vec<Entity> = Vec::new();

    for i in 0..asteroids.len() {
        for j in (i + 1)..asteroids.len() {
            let (e_a, pos_a, r_a, vel_a, ang_a) = asteroids[i];
            let (e_b, pos_b, r_b, vel_b, ang_b) = asteroids[j];

            if handled.contains(&e_a) || handled.contains(&e_b) {
                continue;
            }
            if pos_a.distance(pos_b) >= r_a + r_b {
                continue;
            }

            // Both asteroids are destroyed; each independently tries to split.
            commands.entity(e_a).despawn();
            commands.entity(e_b).despawn();
            handled.push(e_a);
            handled.push(e_b);

            // Normal from A toward B — used to orient the fragment spread.
            let delta = pos_b - pos_a;
            let normal = if delta.length_squared() > 1e-8 {
                delta.normalize()
            } else {
                Vec3::X
            };

            let mut rng = rand::rng();

            // Large asteroids split into two medium fragments; medium asteroids vanish.
            for &(pos, r, vel, ang) in &[(pos_a, r_a, vel_a, ang_a), (pos_b, r_b, vel_b, ang_b)] {
                if r < LARGE_RADIUS {
                    continue; // medium — no fragments
                }
                for &sign in &[-1.0_f32, 1.0_f32] {
                    let rock_mesh = make_rock_mesh(&mut meshes, &mut rng);
                    commands.spawn((
                        Mesh3d(rock_mesh),
                        MeshMaterial3d(assets.mat.clone()),
                        Transform::from_translation(pos + normal * sign * MEDIUM_RADIUS * 1.5)
                            .with_scale(Vec3::splat(MEDIUM_RADIUS)),
                        Asteroid {
                            radius: MEDIUM_RADIUS,
                            velocity: vel + normal * sign * FRAGMENT_SPEED,
                            angular_velocity: ang * 1.5,
                        },
                    ));
                }
            }
        }
    }
}

/// Spawn a bullet from the player's position when button 1 is pressed.
fn fire_bullets(player: Res<Player>, assets: Res<BulletAssets>, mut commands: Commands) {
    let mut state = player.0.lock().unwrap();
    if !state.fire_pressed {
        return;
    }
    state.fire_pressed = false;
    let pos = state.position;
    let forward = state.orientation.mul_vec3(-Vec3::Z);
    commands.spawn((
        Mesh3d(assets.mesh.clone()),
        MeshMaterial3d(assets.mat.clone()),
        Transform::from_translation(pos + forward * 1.0).with_scale(Vec3::splat(BULLET_RADIUS)),
        Bullet {
            velocity: forward * BULLET_SPEED,
            lifetime: BULLET_LIFETIME,
        },
    ));
}

/// Advance bullets and despawn any that have expired.
fn update_bullets(
    mut commands: Commands,
    time: Res<Time>,
    mut query: Query<(Entity, &mut Transform, &mut Bullet)>,
) {
    let dt = time.delta_secs();
    for (entity, mut transform, mut bullet) in query.iter_mut() {
        transform.translation += bullet.velocity * dt;
        bullet.lifetime -= dt;
        if bullet.lifetime <= 0.0 {
            commands.entity(entity).despawn();
        }
    }
}

/// Test each live bullet against every asteroid.
///
/// A bullet detonates on first contact with any asteroid and damages every
/// asteroid within BLAST_RADIUS of the impact point — a proximity blast that
/// makes it possible to clear clusters and hit small fragments without perfect
/// aim.  Snapshots asteroid data upfront so multiple bullets in the same
/// frame don't double-despawn the same entity.
fn bullet_hits(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    assets: Res<AsteroidAssets>,
    mut score: ResMut<Score>,
    bullets: Query<(Entity, &Transform), With<Bullet>>,
    asteroids: Query<(Entity, &Transform, &Asteroid)>,
) {
    // Snapshot so we can iterate safely across multiple bullet detonations.
    let asteroid_data: Vec<(Entity, Vec3, f32, Vec3, Vec3)> = asteroids
        .iter()
        .map(|(e, t, a)| (e, t.translation, a.radius, a.velocity, a.angular_velocity))
        .collect();

    let mut asteroids_hit: Vec<Entity> = Vec::new();

    for (b_entity, b_transform) in bullets.iter() {
        let b_pos = b_transform.translation;

        // Does this bullet touch any asteroid? (trigger condition)
        let triggered = asteroid_data
            .iter()
            .any(|&(_, pos, r, _, _)| b_pos.distance(pos) < BULLET_RADIUS + r);
        if !triggered {
            continue;
        }

        // Detonate: consume the bullet, then damage everything in BLAST_RADIUS.
        commands.entity(b_entity).despawn();
        let mut rng = rand::rng();

        for &(a_entity, a_pos, a_r, a_vel, a_ang) in &asteroid_data {
            if asteroids_hit.contains(&a_entity) {
                continue;
            }
            if b_pos.distance(a_pos) >= BLAST_RADIUS {
                continue;
            }

            commands.entity(a_entity).despawn();
            asteroids_hit.push(a_entity);
            score.0 += 1;

            // Large asteroids split into two medium fragments; medium asteroids vanish.
            if a_r >= LARGE_RADIUS {
                let delta = a_pos - b_pos;
                let normal = if delta.length_squared() > 1e-8 {
                    delta.normalize()
                } else {
                    Vec3::Y
                };
                for &sign in &[-1.0_f32, 1.0_f32] {
                    let rock_mesh = make_rock_mesh(&mut meshes, &mut rng);
                    commands.spawn((
                        Mesh3d(rock_mesh),
                        MeshMaterial3d(assets.mat.clone()),
                        Transform::from_translation(a_pos + normal * sign * MEDIUM_RADIUS * 1.5)
                            .with_scale(Vec3::splat(MEDIUM_RADIUS)),
                        Asteroid {
                            radius: MEDIUM_RADIUS,
                            velocity: a_vel + normal * sign * FRAGMENT_SPEED,
                            angular_velocity: a_ang * 1.5,
                        },
                    ));
                }
            }
        }
    }
}

/// Keep the score HUD in sync with the Score resource.
fn update_score_hud(score: Res<Score>, mut query: Query<&mut Text, With<ScoreText>>) {
    if !score.is_changed() {
        return;
    }
    if let Ok(mut t) = query.single_mut() {
        *t = Text::new(format!("Score: {}", score.0));
    }
}

/// Returns the number of asteroids to spawn for the given wave number.
fn wave_asteroid_count(wave: u32) -> usize {
    INITIAL_WAVE_SIZE + (wave as usize - 1) * WAVE_INCREMENT
}

/// Detect wave-clear, run the inter-wave countdown, and spawn the next wave.
fn check_wave_clear(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    assets: Res<AsteroidAssets>,
    time: Res<Time>,
    mut wave: ResMut<WaveState>,
    shields: Res<Shields>,
    asteroids: Query<(), With<Asteroid>>,
    mut clear_msg: Query<(&mut Text, &mut Visibility), With<WaveClearText>>,
) {
    // When all shields are gone the game is over — stop spawning waves.
    if shields.0 == 0 {
        if !wave.game_over {
            wave.game_over = true;
            if let Ok((mut t, mut vis)) = clear_msg.single_mut() {
                *t = Text::new("GAME OVER");
                *vis = Visibility::Inherited;
            }
        }
        return;
    }

    if wave.clear_timer > 0.0 {
        // Counting down between waves.
        wave.clear_timer -= time.delta_secs();
        if wave.clear_timer <= 0.0 {
            wave.clear_timer = 0.0;
            wave.wave += 1;
            if let Ok((_, mut vis)) = clear_msg.single_mut() {
                *vis = Visibility::Hidden;
            }
            // New waves always spawn around the wormhole.
            let count = wave_asteroid_count(wave.wave);
            let mut rng = rand::rng();
            spawn_asteroid_field(
                &mut commands,
                &mut meshes,
                &assets.mat,
                &mut rng,
                Vec3::ZERO,
                count,
            );
        }
    } else if asteroids.iter().count() == 0 {
        // Wave cleared — start the inter-wave countdown.
        wave.clear_timer = WAVE_CLEAR_PAUSE;
        if let Ok((mut t, mut vis)) = clear_msg.single_mut() {
            *t = Text::new(format!("Wave {} Clear!", wave.wave));
            *vis = Visibility::Inherited;
        }
    }
}

/// Keep the wave HUD label in sync with the current wave number.
fn update_wave_hud(wave: Res<WaveState>, mut query: Query<&mut Text, With<WaveText>>) {
    if !wave.is_changed() {
        return;
    }
    if let Ok(mut t) = query.single_mut() {
        *t = Text::new(format!("Wave: {}", wave.wave));
    }
}

/// Push the player back to at least PLAYER_DANGER_RADIUS from the wormhole.
fn apply_player_repulsion(player: Res<Player>) {
    let mut state = player.0.lock().unwrap();
    let pos = state.position;
    let r_sq = pos.length_squared();
    let limit = PLAYER_DANGER_RADIUS;
    if r_sq < limit * limit {
        state.position = if r_sq > 0.001 {
            pos.normalize() * limit
        } else {
            Vec3::Z * limit
        };
    }
}

/// Keep the shields HUD in sync with the Shields resource.
fn update_shields_hud(shields: Res<Shields>, mut query: Query<&mut Text, With<ShieldsText>>) {
    if !shields.is_changed() {
        return;
    }
    if let Ok(mut t) = query.single_mut() {
        *t = Text::new(format!("Shields: {}", shields.0));
    }
}
