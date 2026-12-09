//! Distance haze and scattered light, as picture-only content.
//!
//! Two layers, both off unless the content asks: a room's `atmosphere` (keyed by the trigger's name) and the camera
//! content's `picture.scatter` for the rest of the map. A room's `shafts` put a fog volume in the trigger, the
//! scatter puts one volume, soft at its edge, around the world camera, and Bevy's volumetric fog lights either
//! with the lights that opted in (`LightDef.volumetric`), in their colours. Leaving a room for the map and back is
//! a cross-fade of the volumes' densities over `picture.scatter.blend_s`.

use bevy::prelude::*;
use serde::{Deserialize, Serialize};
use shards_content::{ContentAppExt, ContentDef, Refs};

use super::HazeTuning;
#[cfg(feature = "render")]
use crate::controller::MotionState;
#[cfg(feature = "render")]
use crate::physics::{Collider, PhysicsWorld, Volume, VolumeKind};
#[cfg(feature = "render")]
use shards_core::LocalPlayer;
#[cfg(feature = "render")]
use shards_settings::AirQuality;

/// Atmosphere for a room trigger. The definition id is the trigger's name.
///
/// ```ron
/// {
///     "in_piers": (haze: (color: "#53606c", start: 5.0, end: 65.0)),
///     "in_pit": (haze: (color: "#4a5159", start: 5.0, end: 55.0), shafts: Some((density: 0.035, steps: 32, light_intensity: 16.0))),
/// }
/// ```
///
/// Without `shafts` the room keeps the map-wide `picture.scatter` (if any) with its own haze; `shafts` replace it
/// inside the trigger, and `shafts: Some((density: 0.0))` leaves no scattered light there.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct AtmosphereDef {
    /// Distance haze shown while the player is in this trigger.
    pub haze: HazeTuning,
    /// A bounded-cost volumetric fog volume for shadowed light shafts.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shafts: Option<ShaftsTuning>,
}

impl ContentDef for AtmosphereDef {
    const KIND: &'static str = "atmosphere";
    const SIMULATION: bool = false;

    fn validate(&self, _id: &str, refs: &mut Refs) {
        for problem in self.problems() {
            refs.error(problem);
        }
    }
}

impl AtmosphereDef {
    /// Problems with the definition, named by field.
    pub fn problems(&self) -> Vec<String> {
        let mut out = self.haze.problems("haze");
        if let Some(shafts) = &self.shafts {
            if !(shafts.density.is_finite() && (0.0..=1.0).contains(&shafts.density)) {
                out.push(format!(
                    "shafts.density: from 0 to 1, not {}",
                    shafts.density
                ));
            }
            if !(8..=64).contains(&shafts.steps) {
                out.push(format!("shafts.steps: from 8 to 64, not {}", shafts.steps));
            }
            if !shafts.light_intensity.is_finite() || shafts.light_intensity < 0.0 {
                out.push(format!(
                    "shafts.light_intensity: must be finite and nonnegative, not {}",
                    shafts.light_intensity
                ));
            }
            if let Some(color) = &shafts.color
                && let Err(why) = shards_content::color::parse_color(color)
            {
                out.push(format!("shafts.color: {why}"));
            }
            if !(shafts.ambient.is_finite() && (0.0..=1.0).contains(&shafts.ambient)) {
                out.push(format!("shafts.ambient: from 0 to 1, not {}", shafts.ambient));
            }
        }
        out
    }
}

/// Volumetric fog settings for a room's shaft volume.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct ShaftsTuning {
    /// Fog density, from none to the strongest allowed by this content kind.
    pub density: f32,
    /// Ray-marching samples per pixel; capped at 64 to keep the picture cost bounded.
    pub steps: u32,
    /// Multiplier for light scattered by the fog, not for surface lighting (default 1).
    pub light_intensity: f32,
    /// A tint multiplied into each light's own colour, in sRGB hex; `None` (the default) is the room's haze colour.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color: Option<String>,
    /// Uniform in-scatter inside the room, from 0 to 1 (default 0.1, Bevy's own); 0 leaves the colour to the lights.
    pub ambient: f32,
}

impl Default for ShaftsTuning {
    fn default() -> Self {
        Self {
            density: 0.035,
            steps: 32,
            light_intensity: 1.0,
            color: None,
            ambient: 0.1,
        }
    }
}

#[cfg(feature = "render")]
pub(super) fn plugin(app: &mut App) {
    app.init_resource::<AtmosphereClock>()
        .add_systems(
            Update,
            (tick_atmosphere_clock, apply_atmosphere, update_fog_volumes)
                .chain()
                .run_if(ai_core::display::drawn),
        )
        .add_systems(
            PostUpdate,
            follow_world_camera
                .after(bevy::transform::TransformSystems::Propagate)
                .run_if(ai_core::display::drawn),
        );
}

pub(crate) fn register(app: &mut App) {
    app.add_content::<AtmosphereDef>();
}

/// The seconds the picture's clock moved since the last drawn frame (the simulation's, so a pause freezes a blend);
/// infinite at the first one, so the picture starts where it should be.
#[cfg(feature = "render")]
#[derive(Resource, Default)]
struct AtmosphereClock {
    last: Option<f64>,
    dt: f32,
}

#[cfg(feature = "render")]
fn tick_atmosphere_clock(fixed: Option<Res<Time<Fixed>>>, mut clock: ResMut<AtmosphereClock>) {
    let now = fixed.map(|fixed| super::picture_clock(&fixed));
    clock.dt = match (now, clock.last) {
        (Some(now), Some(last)) => (now - last).max(0.0) as f32,
        _ => f32::INFINITY,
    };
    clock.last = now;
}

/// How far a weight moves in a frame that took `dt`, so that it crosses 0 to 1 in `blend_s`; all of it for no blend.
#[cfg(feature = "render")]
fn weight_step(dt: f32, blend_s: f32) -> f32 {
    if blend_s > 0.0 { (dt / blend_s).clamp(0.0, 1.0) } else { 1.0 }
}

#[cfg(feature = "render")]
fn approach(weight: f32, target: f32, step: f32) -> f32 {
    if target > weight { (weight + step).min(target) } else { (weight - step).max(target) }
}

/// The share of the way a value that eases toward its target covers in a frame of `dt`: about 98% in `blend_s`.
#[cfg(feature = "render")]
fn ease_share(dt: f32, blend_s: f32) -> f32 {
    if blend_s > 0.0 { 1.0 - bevy::math::ops::exp(-4.0 * dt / blend_s) } else { 1.0 }
}

#[cfg(feature = "render")]
#[derive(Component, Default)]
struct AtmosphereSet {
    distance_fog: Option<Option<bevy::pbr::DistanceFog>>,
    volumetric_fog: Option<Option<bevy::light::VolumetricFog>>,
}

/// A room's fog volume. `weight` is the share of its density drawn: it rises while the player is in the room and
/// falls after, so a room and the map-wide scatter cross-fade.
#[cfg(feature = "render")]
#[derive(Component)]
struct RoomFogVolume {
    owner: Entity,
    weight: f32,
}

/// The map-wide scatter's volume, around the world camera.
#[cfg(feature = "render")]
#[derive(Component)]
struct ScatterFogVolume {
    weight: f32,
}

#[cfg(feature = "render")]
type WorldCameras<'w, 's> = Query<
    'w,
    's,
    (&'static GlobalTransform, &'static Camera),
    (
        With<Camera3d>,
        Or<(
            With<super::ThirdPersonCamera>,
            With<super::FirstPersonCamera>,
        )>,
    ),
>;

/// Where the map-wide scatter is centred: the first world camera that draws.
#[cfg(feature = "render")]
fn scatter_centre(cameras: &WorldCameras) -> Option<Vec3> {
    cameras
        .iter()
        .find(|(_, camera)| camera.is_active)
        .map(|(global, _)| global.translation())
}

#[cfg(feature = "render")]
type AtmosphereCameras<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static GlobalTransform,
        Option<&'static bevy::pbr::DistanceFog>,
        Option<&'static bevy::light::VolumetricFog>,
        Option<&'static AtmosphereSet>,
    ),
    (
        With<Camera3d>,
        Or<(
            With<super::ThirdPersonCamera>,
            With<super::FirstPersonCamera>,
        )>,
    ),
>;

#[cfg(feature = "render")]
fn atmosphere<'a>(db: &'a shards_content::ContentDb, id: &str) -> Option<&'a AtmosphereDef> {
    let def = db.peek::<AtmosphereDef>(id)?;
    def.problems().is_empty().then_some(def)
}

#[cfg(feature = "render")]
fn active_from_entities(
    db: &shards_content::ContentDb,
    volumes: &Query<&Volume>,
    state: &MotionState,
) -> Option<(Entity, String)> {
    state
        .volumes
        .iter()
        .filter_map(|entity| Some((*entity, volumes.get(*entity).ok()?)))
        .filter_map(|(entity, volume)| match &volume.kind {
            VolumeKind::Trigger { name } if atmosphere(db, name).is_some() => {
                Some((entity, name.clone()))
            }
            _ => None,
        })
        .next_back()
}

#[cfg(feature = "render")]
fn active_at_camera(
    db: &shards_content::ContentDb,
    world: &PhysicsWorld,
    at: Vec3,
) -> Option<(Entity, String)> {
    world
        .volumes_at(at, None)
        .into_iter()
        .filter_map(|(entity, kind)| match kind {
            VolumeKind::Trigger { name } if atmosphere(db, &name).is_some() => Some((entity, name)),
            _ => None,
        })
        .next_back()
}

#[cfg(feature = "render")]
fn same_distance_fog(a: &bevy::pbr::DistanceFog, b: &bevy::pbr::DistanceFog) -> bool {
    use bevy::pbr::FogFalloff;
    a.color == b.color
        && a.directional_light_color == b.directional_light_color
        && a.directional_light_exponent == b.directional_light_exponent
        && matches!(
            (&a.falloff, &b.falloff),
            (FogFalloff::Linear { start: a_start, end: a_end }, FogFalloff::Linear { start: b_start, end: b_end })
                if a_start == b_start && a_end == b_end
        )
}

#[cfg(feature = "render")]
fn same_volumetric_fog(a: &bevy::light::VolumetricFog, b: &bevy::light::VolumetricFog) -> bool {
    a.ambient_color == b.ambient_color
        && a.ambient_intensity == b.ambient_intensity
        && a.jitter == b.jitter
        && a.step_count == b.step_count
}

/// The haze `have` moved `share` of the way to `want`; `want` itself once it is close. Falloffs that are not linear
/// (not ours) are not eased.
#[cfg(feature = "render")]
fn eased_fog(have: &bevy::pbr::DistanceFog, want: &bevy::pbr::DistanceFog, share: f32) -> bevy::pbr::DistanceFog {
    use bevy::color::Mix;
    use bevy::pbr::FogFalloff::Linear;
    let (Linear { start: from_start, end: from_end }, Linear { start, end }) = (&have.falloff, &want.falloff) else {
        return want.clone();
    };
    let (from, to) = (have.color.to_linear(), want.color.to_linear());
    let far = [
        from.red - to.red,
        from.green - to.green,
        from.blue - to.blue,
        from_start - start,
        from_end - end,
    ]
    .iter()
    .any(|gap| gap.abs() > 1e-3);
    if !far {
        return want.clone();
    }
    bevy::pbr::DistanceFog {
        color: Color::LinearRgba(from.mix(&to, share)),
        falloff: Linear { start: from_start + (start - from_start) * share, end: from_end + (end - from_end) * share },
        ..want.clone()
    }
}

/// The camera's volumetric fog `have` moved `share` of the way to `want` in its uniform in-scatter; the rest of it
/// switches at once.
#[cfg(feature = "render")]
fn eased_volumetric(have: &bevy::light::VolumetricFog, want: bevy::light::VolumetricFog, share: f32) -> bevy::light::VolumetricFog {
    let gap = want.ambient_intensity - have.ambient_intensity;
    bevy::light::VolumetricFog {
        ambient_intensity: if gap.abs() > 1e-3 { have.ambient_intensity + gap * share } else { want.ambient_intensity },
        ..want
    }
}

#[cfg(feature = "render")]
#[allow(clippy::too_many_arguments, reason = "Bevy system inputs for room and camera fog state")]
fn apply_atmosphere(
    tuning: Res<crate::camera::CameraTuning>,
    clock: Option<Res<AtmosphereClock>>,
    db: Option<Res<shards_content::ContentDb>>,
    settings: Option<Res<shards_settings::GraphicsSettings>>,
    players: Query<&MotionState, With<LocalPlayer>>,
    volumes: Query<&Volume>,
    world: Option<Res<PhysicsWorld>>,
    cameras: AtmosphereCameras,
    mut commands: Commands,
) {
    let player = players.iter().next();
    let scatter = scatter_of(&tuning);
    let air = air_quality(settings.as_deref());
    let share = ease_share(clock.map_or(f32::INFINITY, |clock| clock.dt), scatter.map_or(0.0, |scatter| scatter.blend_s));
    for (entity, transform, distance_fog, volumetric_fog, current) in &cameras {
        let room = db.as_deref().and_then(|db| {
            let active = match player {
                Some(state) => active_from_entities(db, &volumes, state),
                None => world
                    .as_deref()
                    .and_then(|world| active_at_camera(db, world, transform.translation())),
            };
            active
                .as_ref()
                .and_then(|(_, id)| atmosphere(db, id))
        });
        // A haze or a volumetric fog this system already put on the camera is what it eases from.
        let haze = room
            .map(|def| &def.haze)
            .or(tuning.picture.haze.as_ref())
            .map(HazeTuning::bevy)
            .map(|want| match distance_fog {
                Some(have) if current.is_some_and(|set| set.distance_fog.is_some()) && share < 1.0 => eased_fog(have, &want, share),
                _ => want,
            });
        let shafts = match (room.and_then(|def| def.shafts.as_ref()), scatter) {
            _ if air == AirQuality::Off => None,
            (Some(settings), _) => Some(bevy::light::VolumetricFog {
                step_count: air_steps(air, settings.steps),
                ambient_intensity: settings.ambient,
                ..default()
            }),
            (None, Some(scatter)) => Some(bevy::light::VolumetricFog {
                step_count: air_steps(air, scatter.steps),
                ambient_intensity: scatter.ambient,
                ambient_color: scatter.bevy_color(),
                ..default()
            }),
            (None, None) => None,
        }
        .map(|want| match volumetric_fog {
            Some(have) if current.is_some_and(|set| set.volumetric_fog.is_some()) && share < 1.0 => eased_volumetric(have, want, share),
            _ => want,
        });
        let mut set = current.map_or_else(AtmosphereSet::default, |set| AtmosphereSet {
            distance_fog: set.distance_fog.clone(),
            volumetric_fog: set.volumetric_fog,
        });
        let mut camera = commands.entity(entity);
        match (haze, set.distance_fog.as_ref()) {
            (Some(want), None) => {
                set.distance_fog = Some(distance_fog.cloned());
                if distance_fog.is_none_or(|have| !same_distance_fog(have, &want)) {
                    camera.insert(want);
                }
            }
            (Some(want), Some(_)) => {
                if distance_fog.is_none_or(|have| !same_distance_fog(have, &want)) {
                    camera.insert(want);
                }
            }
            (None, Some(_)) => match set.distance_fog.take().expect("checked above") {
                Some(own) => {
                    camera.insert(own);
                }
                None => {
                    camera.remove::<bevy::pbr::DistanceFog>();
                }
            },
            (None, None) => {}
        }
        match (shafts, set.volumetric_fog) {
            (Some(want), None) => {
                set.volumetric_fog = Some(volumetric_fog.copied());
                if volumetric_fog.is_none_or(|have| !same_volumetric_fog(have, &want)) {
                    camera.insert(want);
                }
            }
            (Some(want), Some(_)) => {
                if volumetric_fog.is_none_or(|have| !same_volumetric_fog(have, &want)) {
                    camera.insert(want);
                }
            }
            // Off is no volumetric fog at all, the camera's own too: kept aside until the air is back.
            (None, saved) if air == AirQuality::Off => {
                if let Some(have) = volumetric_fog {
                    if saved.is_none() {
                        set.volumetric_fog = Some(Some(*have));
                    }
                    camera.remove::<bevy::light::VolumetricFog>();
                }
            }
            (None, Some(_)) => match set.volumetric_fog.take().expect("checked above") {
                Some(own) => {
                    camera.insert(own);
                }
                None => {
                    camera.remove::<bevy::light::VolumetricFog>();
                }
            },
            (None, None) => {}
        }
        if set.distance_fog.is_some() || set.volumetric_fog.is_some() {
            camera.insert(set);
        } else if current.is_some() {
            camera.remove::<AtmosphereSet>();
        }
    }
}

/// The soft-edged density the map-wide volume is drawn with: 1 in the middle, easing to 0 at the box's faces, so
/// the scatter fades out at the edge of the volume with no seam. The end texels are 0, and Bevy draws nothing
/// beyond the texture.
#[cfg(feature = "render")]
fn soft_edge_density() -> Image {
    use bevy::asset::RenderAssetUsages;
    use bevy::image::ImageSampler;
    use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
    const N: usize = 16;
    // Texel centres sit at ±(1 - 1/N) at the ends, which are made to read as the edge, 1.
    let reach = 1.0 - 1.0 / N as f32;
    let mut texels = Vec::with_capacity(N * N * N);
    for z in 0..N {
        for y in 0..N {
            for x in 0..N {
                let at = |i: usize| ((i as f32 + 0.5) / N as f32 * 2.0 - 1.0) / reach;
                let distance = Vec3::new(at(x), at(y), at(z)).length().min(1.0);
                let fade = 1.0 - distance;
                // smoothstep from the middle half outward, so the profile is flat inside and eased at the rim.
                let eased = (fade / 0.5).clamp(0.0, 1.0);
                texels.push((eased * eased * (3.0 - 2.0 * eased) * 255.0).round() as u8);
            }
        }
    }
    let mut image = Image::new(
        Extent3d { width: N as u32, height: N as u32, depth_or_array_layers: N as u32 },
        TextureDimension::D3,
        texels,
        TextureFormat::R8Unorm,
        RenderAssetUsages::RENDER_WORLD,
    );
    image.sampler = ImageSampler::linear();
    image
}

#[cfg(feature = "render")]
type ScatterVolumes<'w, 's> =
    Query<'w, 's, (&'static mut Transform, &'static mut GlobalTransform), (With<ScatterFogVolume>, Without<Camera3d>)>;

/// `PostUpdate`, once the transforms are propagated: the map-wide volume stands at the pose the camera draws this
/// frame. The camera is placed after `Update`, so `update_fog_volumes` saw last frame's pose and a cut would leave
/// the volume behind for a frame. The volume has no parent, so its two transforms are set together.
#[cfg(feature = "render")]
fn follow_world_camera(cameras: WorldCameras, mut volumes: ScatterVolumes) {
    let Some(at) = scatter_centre(&cameras) else {
        return;
    };
    for (mut transform, mut global) in &mut volumes {
        if transform.translation != at {
            transform.translation = at;
        }
        if global.translation() != at {
            *global = GlobalTransform::from(*transform);
        }
    }
}

#[cfg(feature = "render")]
fn scatter_of(tuning: &crate::camera::CameraTuning) -> Option<&super::ScatterTuning> {
    tuning.picture.scatter.as_ref().filter(|scatter| scatter.problems("scatter").is_empty())
}

/// The player's `graphics.air`; `high` (the content as written) in a game without the settings.
#[cfg(feature = "render")]
fn air_quality(settings: Option<&shards_settings::GraphicsSettings>) -> AirQuality {
    settings.map_or(AirQuality::High, shards_settings::GraphicsSettings::air_quality)
}

/// The samples per ray the camera's volumetric fog takes for content that asks for `steps`: half under `low`, and
/// never fewer than the 8 the content may ask for.
#[cfg(feature = "render")]
fn air_steps(air: AirQuality, steps: u32) -> u32 {
    match air {
        AirQuality::Low => (steps / 2).max(8).min(steps),
        AirQuality::Off | AirQuality::High => steps,
    }
}

#[cfg(feature = "render")]
#[allow(clippy::too_many_arguments, reason = "Bevy system inputs for room and camera fog state")]
fn update_fog_volumes(
    tuning: Res<crate::camera::CameraTuning>,
    clock: Option<Res<AtmosphereClock>>,
    db: Option<Res<shards_content::ContentDb>>,
    settings: Option<Res<shards_settings::GraphicsSettings>>,
    players: Query<&MotionState, With<LocalPlayer>>,
    volumes: Query<&Volume>,
    physics: Option<Res<PhysicsWorld>>,
    cameras: WorldCameras,
    rooms: Query<(Entity, &Volume, &Collider, &GlobalTransform)>,
    mut existing: Query<
        (Entity, &mut RoomFogVolume, &mut Transform, &mut bevy::light::FogVolume),
        Without<ScatterFogVolume>,
    >,
    mut map_wide: Query<
        (Entity, &mut ScatterFogVolume, &mut Transform, &mut bevy::light::FogVolume),
        Without<RoomFogVolume>,
    >,
    images: Option<ResMut<Assets<Image>>>,
    mut soft_edge: Local<Option<Handle<Image>>>,
    mut commands: Commands,
) {
    let scatter = scatter_of(&tuning);
    let step = weight_step(
        clock.map_or(f32::INFINITY, |clock| clock.dt),
        scatter.map_or(0.0, |scatter| scatter.blend_s),
    );
    let db = db.as_deref();
    let camera_at = scatter_centre(&cameras);
    let active = db.and_then(|db| match players.iter().next() {
        Some(state) => active_from_entities(db, &volumes, state),
        None => camera_at.and_then(|at| {
            physics
                .as_deref()
                .and_then(|world| active_at_camera(db, world, at))
        }),
    });
    // Every room with a volume to draw, the active one or not: the ones the player left fade out. Under
    // `graphics.air = "off"` there are none, and the map-wide one goes too.
    let air_off = air_quality(settings.as_deref()) == AirQuality::Off;
    let mut wanted = std::collections::BTreeMap::new();
    for (owner, volume, collider, global) in rooms.iter().filter(|_| !air_off) {
        let VolumeKind::Trigger { name } = &volume.kind else {
            continue;
        };
        let Some((def, shafts)) = db
            .and_then(|db| atmosphere(db, name))
            .and_then(|def| def.shafts.as_ref().map(|shafts| (def, shafts)))
        else {
            continue;
        };
        if shafts.density <= 0.0 || !matches!(collider.shape, crate::physics::Shape::Cuboid { .. }) {
            continue;
        }
        let transform = Transform {
            translation: global.translation() + global.rotation() * collider.offset,
            rotation: global.rotation(),
            scale: collider.shape.half_extents() * 2.0,
        };
        let color = shafts
            .color
            .as_deref()
            .map_or_else(|| def.haze.bevy_color(), super::picture::srgb);
        // By entity: two triggers may share a name, and only the one the player is in is the room.
        let is_active = active.as_ref().is_some_and(|(entity, _)| *entity == owner);
        wanted.insert(owner, (is_active, transform, color, shafts));
    }
    // The active room's own scatter takes the place of the map-wide one, or switches it off (a density of 0).
    let room_covers = active
        .as_ref()
        .and_then(|(_, id)| db.and_then(|db| atmosphere(db, id)))
        .and_then(|def| def.shafts.as_ref())
        .is_some_and(|shafts| shafts.density <= 0.0 || wanted.values().any(|room| room.0));
    for (entity, mut room, mut transform, mut fog) in &mut existing {
        let Some(&(is_active, want_transform, want_color, shafts)) = wanted.get(&room.owner) else {
            commands.entity(entity).despawn();
            continue;
        };
        wanted.remove(&room.owner);
        let weight = approach(room.weight, if is_active { 1.0 } else { 0.0 }, step);
        if weight <= 0.0 {
            commands.entity(entity).despawn();
            continue;
        }
        if room.weight != weight {
            room.weight = weight;
        }
        if *transform != want_transform {
            *transform = want_transform;
        }
        if fog.fog_color != want_color {
            fog.fog_color = want_color;
        }
        let density = shafts.density * weight;
        if fog.density_factor != density {
            fog.density_factor = density;
        }
        if fog.light_intensity != shafts.light_intensity {
            fog.light_intensity = shafts.light_intensity;
        }
    }
    for (owner, (is_active, transform, color, shafts)) in wanted {
        if !is_active {
            continue;
        }
        commands.spawn((
            Name::new("room fog volume"),
            RoomFogVolume { owner, weight: step },
            transform,
            bevy::light::FogVolume {
                fog_color: color,
                density_factor: shafts.density * step,
                light_intensity: shafts.light_intensity,
                ..default()
            },
        ));
    }

    // The map-wide scatter: one volume around the world camera, there while a camera is.
    let want = scatter.zip(camera_at).filter(|_| !air_off);
    let target = if room_covers { 0.0 } else { 1.0 };
    let mut have = false;
    for (entity, mut volume, mut transform, mut fog) in &mut map_wide {
        let Some((scatter, at)) = want.filter(|_| !have) else {
            commands.entity(entity).despawn();
            continue;
        };
        let weight = approach(volume.weight, target, step);
        if weight <= 0.0 {
            commands.entity(entity).despawn();
            continue;
        }
        have = true;
        if volume.weight != weight {
            volume.weight = weight;
        }
        let want_transform = Transform { translation: at, scale: Vec3::splat(scatter.radius * 2.0), ..default() };
        if *transform != want_transform {
            *transform = want_transform;
        }
        let color = scatter.bevy_color();
        if fog.fog_color != color {
            fog.fog_color = color;
        }
        let density = scatter.density * weight;
        if fog.density_factor != density {
            fog.density_factor = density;
        }
        if fog.light_intensity != scatter.light_intensity {
            fog.light_intensity = scatter.light_intensity;
        }
    }
    let Some((scatter, at)) = want.filter(|_| !have && target > 0.0) else {
        return;
    };
    // Bevy draws nothing outside its density texture, so it is the soft edge; no image store (a game without
    // Bevy's renderer) leaves a hard one.
    let density_texture = images.map(|mut images| soft_edge.get_or_insert_with(|| images.add(soft_edge_density())).clone());
    commands.spawn((
        Name::new("scatter fog volume"),
        ScatterFogVolume { weight: step },
        Transform { translation: at, scale: Vec3::splat(scatter.radius * 2.0), ..default() },
        bevy::light::FogVolume {
            fog_color: scatter.bevy_color(),
            density_factor: scatter.density * step,
            light_intensity: scatter.light_intensity,
            density_texture,
            ..default()
        },
    ));
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "render")]
    use shards_content::{db::Source, ContentKinds};

    #[test]
    fn atmosphere_defaults_and_bad_values_are_validated() {
        assert_eq!(
            ron::to_string(&AtmosphereDef::default()).unwrap(),
            "(haze:(color:\"#708090\",start:10.0,end:100.0))"
        );
        let bad = AtmosphereDef {
            haze: HazeTuning {
                color: "red".into(),
                start: f32::NAN,
                end: 2.0,
            },
            shafts: Some(ShaftsTuning {
                density: 2.0,
                steps: 128,
                ..default()
            }),
        };
        let problems = bad.problems().join("\n");
        for field in [
            "haze.color:",
            "haze.start:",
            "haze.end:",
            "shafts.density:",
            "shafts.steps:",
        ] {
            assert!(problems.contains(field), "{field} missing from {problems}");
        }
        let read: AtmosphereDef = ron::from_str("(haze: (color: \"#53606c\", start: 5.0, end: 65.0), shafts: Some((density: 0.035, steps: 32)))").unwrap();
        assert!(read.problems().is_empty());
        assert_eq!(read.shafts.unwrap().light_intensity, 1.0);
    }

    #[test]
    fn shaft_light_intensity_accepts_only_finite_nonnegative_values() {
        let problems = |light_intensity| {
            AtmosphereDef {
                shafts: Some(ShaftsTuning {
                    light_intensity,
                    ..default()
                }),
                ..default()
            }
            .problems()
        };
        assert!(problems(0.0).is_empty());
        assert!(problems(64.0).is_empty());
        for value in [-1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(
                problems(value)
                    .iter()
                    .any(|e| e.starts_with("shafts.light_intensity:")),
                "{value}"
            );
        }
    }

    #[cfg(feature = "render")]
    #[test]
    fn room_atmosphere_overrides_picture_haze_and_restores_camera_components() {
        use crate::camera::{CameraTuning, FirstPersonCamera};
        use bevy::light::{FogVolume, VolumetricFog};
        use bevy::pbr::DistanceFog;

        let mut kinds = ContentKinds::default();
        kinds.register::<AtmosphereDef>();
        let room_content = |gain: f32| {
            let source = Source {
                path: "assets/content/light/lower_sumps.atmosphere.ron".into(),
                text: format!(
                    r##"{{
                        "in_pit": (haze: (color: "#4a5159", start: 5.0, end: 55.0), shafts: Some((density: 0.035, steps: 32, light_intensity: {gain:?}))),
                        "in_piers": (haze: (color: "#53606c", start: 5.0, end: 65.0)),
                    }}"##
                ),
            };
            shards_content::ContentDb::build(&kinds, &[source])
        };
        let mut app = App::new();
        app.init_resource::<CameraTuning>()
            .insert_resource(room_content(16.0))
            .add_systems(Update, (apply_atmosphere, update_fog_volumes));

        let pit = app
            .world_mut()
            .spawn((
                Volume {
                    kind: VolumeKind::Trigger {
                        name: "in_pit".into(),
                    },
                },
                Collider::new(crate::physics::Shape::Cuboid {
                    half: Vec3::splat(2.0),
                }),
                GlobalTransform::IDENTITY,
            ))
            .id();
        let piers = app
            .world_mut()
            .spawn((
                Volume {
                    kind: VolumeKind::Trigger {
                        name: "in_piers".into(),
                    },
                },
                Collider::new(crate::physics::Shape::Cuboid {
                    half: Vec3::splat(3.0),
                }),
                GlobalTransform::IDENTITY,
            ))
            .id();
        let player = app
            .world_mut()
            .spawn((
                LocalPlayer,
                MotionState {
                    volumes: vec![pit],
                    ..default()
                },
            ))
            .id();
        let own_haze = HazeTuning {
            color: "#102030".into(),
            start: 2.0,
            end: 20.0,
        }
        .bevy();
        let own_volumetric = VolumetricFog {
            step_count: 12,
            ..default()
        };
        let camera = app
            .world_mut()
            .spawn((
                Camera3d::default(),
                FirstPersonCamera::default(),
                GlobalTransform::IDENTITY,
                own_haze.clone(),
                own_volumetric,
            ))
            .id();
        let spectator = app
            .world_mut()
            .spawn((
                Camera3d::default(),
                GlobalTransform::IDENTITY,
                own_haze.clone(),
            ))
            .id();
        let ui_camera = app
            .world_mut()
            .spawn((Camera::default(), own_haze.clone()))
            .id();

        app.world_mut().resource_mut::<CameraTuning>().picture.haze = Some(HazeTuning {
            color: "#293949".into(),
            start: 12.0,
            end: 80.0,
        });
        app.update();

        let world = app.world();
        assert!(same_distance_fog(
            world.get::<DistanceFog>(camera).unwrap(),
            &HazeTuning {
                color: "#4a5159".into(),
                start: 5.0,
                end: 55.0,
            }
            .bevy()
        ));
        assert_eq!(world.get::<VolumetricFog>(camera).unwrap().step_count, 32);
        assert!(same_distance_fog(
            world.get::<DistanceFog>(spectator).unwrap(),
            &own_haze
        ));
        assert!(same_distance_fog(
            world.get::<DistanceFog>(ui_camera).unwrap(),
            &own_haze
        ));
        let (volume, fog) = app
            .world_mut()
            .query::<(Entity, &FogVolume)>()
            .single(app.world())
            .unwrap();
        assert_eq!(fog.light_intensity, 16.0);
        app.insert_resource(room_content(64.0));
        app.update();
        let fog = app.world().get::<FogVolume>(volume).unwrap();
        assert_eq!(fog.light_intensity, 64.0);
        assert_eq!(fog.density_factor, 0.035);

        app.world_mut()
            .get_mut::<MotionState>(player)
            .unwrap()
            .volumes = vec![piers];
        app.update();
        assert!(same_distance_fog(
            app.world().get::<DistanceFog>(camera).unwrap(),
            &HazeTuning {
                color: "#53606c".into(),
                start: 5.0,
                end: 65.0,
            }
            .bevy()
        ));
        assert_eq!(
            app.world().get::<VolumetricFog>(camera).unwrap().step_count,
            12,
            "camera's volumetric fog is restored outside the shaft room"
        );
        assert_eq!(
            app.world_mut()
                .query::<&FogVolume>()
                .iter(app.world())
                .count(),
            0,
            "inactive room volumes must not be extracted"
        );

        app.world_mut()
            .get_mut::<MotionState>(player)
            .unwrap()
            .volumes
            .clear();
        app.world_mut().resource_mut::<CameraTuning>().picture.haze = None;
        app.update();
        assert!(
            same_distance_fog(app.world().get::<DistanceFog>(camera).unwrap(), &own_haze),
            "camera's haze is restored"
        );
        assert_eq!(
            app.world().get::<VolumetricFog>(camera).unwrap().step_count,
            12,
            "camera's volumetric fog is restored"
        );
        assert!(
            app.world()
                .get::<DistanceFog>(spectator)
                .is_some_and(|fog| same_distance_fog(fog, &own_haze))
        );
        assert!(app.world().get::<Camera>(ui_camera).is_some());
    }

    #[test]
    fn scatter_and_shaft_colours_and_ambient_are_validated() {
        let problems = |shafts: ShaftsTuning| AtmosphereDef { shafts: Some(shafts), ..default() }.problems().join("\n");
        assert!(problems(ShaftsTuning { color: Some("#ffaa44".into()), ambient: 0.0, ..default() }).is_empty());
        let bad = problems(ShaftsTuning { color: Some("amber".into()), ambient: 2.0, ..default() });
        for field in ["shafts.color:", "shafts.ambient:"] {
            assert!(bad.contains(field), "{field} missing from {bad}");
        }
        let read: AtmosphereDef = ron::from_str("(shafts: Some((density: 0.02)))").unwrap();
        let shafts = read.shafts.unwrap();
        assert_eq!((shafts.color, shafts.ambient), (None, 0.1), "a shaft room written before the colour reads as before");
    }

    #[cfg(feature = "render")]
    mod map_wide {
        use super::*;
        use crate::camera::{CameraTuning, FirstPersonCamera, ScatterTuning};
        use bevy::light::{FogVolume, VolumetricFog};
        use bevy::pbr::{DistanceFog, FogFalloff};
        use std::time::Duration;

        struct Stand {
            app: App,
            player: Entity,
            pit: Entity,
            piers: Entity,
            dust: Entity,
            camera: Entity,
        }

        fn room(app: &mut App, name: &str, half: f32) -> Entity {
            app.world_mut()
                .spawn((
                    Volume { kind: VolumeKind::Trigger { name: name.into() } },
                    Collider::new(crate::physics::Shape::Cuboid { half: Vec3::splat(half) }),
                    GlobalTransform::IDENTITY,
                ))
                .id()
        }

        /// A world camera and a player, three rooms (one with shafts of its own colour, one with none, one that
        /// turns the scatter off) and the picture's scatter blending over `blend_s`.
        fn stand(blend_s: f32) -> Stand {
            let mut kinds = ContentKinds::default();
            kinds.register::<AtmosphereDef>();
            let source = Source {
                path: "assets/content/light/rooms.atmosphere.ron".into(),
                text: r##"{
                    "in_pit": (haze: (color: "#ffffff", start: 5.0, end: 55.0), shafts: Some((density: 0.035, steps: 24, light_intensity: 16.0, color: Some("#ffaa44"), ambient: 0.0))),
                    "in_piers": (haze: (color: "#ffffff", start: 5.0, end: 65.0)),
                    "in_dust": (haze: (color: "#ffffff", start: 5.0, end: 65.0), shafts: Some((density: 0.0))),
                }"##
                .into(),
            };
            let mut app = App::new();
            app.init_resource::<CameraTuning>()
                .init_resource::<Time<Fixed>>()
                .init_resource::<AtmosphereClock>()
                .init_resource::<Assets<Image>>()
                .insert_resource(shards_content::ContentDb::build(&kinds, &[source]))
                .add_systems(Update, (tick_atmosphere_clock, apply_atmosphere, update_fog_volumes).chain());
            let pit = room(&mut app, "in_pit", 2.0);
            let piers = room(&mut app, "in_piers", 3.0);
            let dust = room(&mut app, "in_dust", 3.0);
            let player = app.world_mut().spawn((LocalPlayer, MotionState::default())).id();
            let camera = app
                .world_mut()
                .spawn((Camera3d::default(), FirstPersonCamera::default(), GlobalTransform::IDENTITY))
                .id();
            let mut tuning = app.world_mut().resource_mut::<CameraTuning>();
            tuning.picture.haze = Some(HazeTuning { color: "#000000".into(), start: 10.0, end: 100.0 });
            tuning.picture.scatter = Some(ScatterTuning { blend_s, radius: 20.0, ambient: 0.1, ..default() });
            Stand { app, player, pit, piers, dust, camera }
        }

        fn linear(stand: &Stand) -> (f32, f32, f32) {
            let haze = stand.app.world().get::<DistanceFog>(stand.camera).unwrap();
            let FogFalloff::Linear { start, end } = haze.falloff else { panic!("linear") };
            (haze.color.to_linear().red, start, end)
        }

        impl Stand {
            fn enter(&mut self, room: Option<Entity>) {
                self.app.world_mut().get_mut::<MotionState>(self.player).unwrap().volumes = room.into_iter().collect();
            }

            fn pass(&mut self, seconds: f32) {
                self.app.world_mut().resource_mut::<Time<Fixed>>().advance_by(Duration::from_secs_f32(seconds));
                self.app.update();
            }

            fn rooms(&mut self) -> Vec<(f32, f32)> {
                let mut rooms = self.app.world_mut().query::<(&RoomFogVolume, &FogVolume)>();
                rooms.iter(self.app.world()).map(|(room, fog)| (room.weight, fog.density_factor)).collect()
            }

            fn map_wide(&mut self) -> Vec<(f32, FogVolume, Transform)> {
                let mut volumes = self.app.world_mut().query::<(&ScatterFogVolume, &FogVolume, &Transform)>();
                volumes
                    .iter(self.app.world())
                    .map(|(volume, fog, transform)| (volume.weight, fog.clone(), *transform))
                    .collect()
            }
        }

        #[test]
        fn the_map_wide_scatter_is_off_until_the_picture_asks_for_it_and_follows_the_world_camera() {
            let mut stand = stand(0.0);
            stand.app.world_mut().resource_mut::<CameraTuning>().picture.scatter = None;
            stand.app.update();
            assert!(stand.map_wide().is_empty());
            assert!(stand.app.world().get::<VolumetricFog>(stand.camera).is_none());

            let scatter = ScatterTuning { radius: 20.0, blend_s: 0.0, color: "#336699".into(), ambient: 0.05, ..default() };
            stand.app.world_mut().resource_mut::<CameraTuning>().picture.scatter = Some(scatter.clone());
            stand.pass(0.1);
            let [(weight, fog, transform)] = &stand.map_wide()[..] else { panic!("one volume") };
            assert_eq!(*weight, 1.0);
            assert_eq!(transform.scale, Vec3::splat(40.0));
            assert_eq!((fog.density_factor, fog.light_intensity), (scatter.density, scatter.light_intensity));
            assert_eq!(fog.fog_color, scatter.bevy_color());
            assert!(fog.density_texture.is_some(), "the edge is soft");
            let camera_fog = stand.app.world().get::<VolumetricFog>(stand.camera).unwrap();
            assert_eq!((camera_fog.step_count, camera_fog.ambient_intensity), (32, 0.05));
            assert_eq!(camera_fog.ambient_color, scatter.bevy_color());

            stand.app.world_mut().entity_mut(stand.camera).insert(GlobalTransform::from_xyz(30.0, 2.0, -7.0));
            stand.pass(0.1);
            assert_eq!(stand.map_wide()[0].2.translation, Vec3::new(30.0, 2.0, -7.0));
            assert_eq!(stand.map_wide().len(), 1);

            // With no world camera there is nothing to follow.
            stand.app.world_mut().despawn(stand.camera);
            stand.pass(0.1);
            assert!(stand.map_wide().is_empty());
        }

        #[test]
        fn a_room_with_shafts_takes_over_from_the_map_wide_scatter_and_gives_it_back() {
            let mut stand = stand(2.0);
            stand.pass(0.1);
            assert_eq!(stand.map_wide()[0].0, 1.0, "the first frame starts where it should be");
            assert!(stand.rooms().is_empty());

            stand.enter(Some(stand.pit));
            stand.pass(1.0);
            let (room_weight, room_density) = stand.rooms()[0];
            assert!((room_weight - 0.5).abs() < 1e-4, "{room_weight}");
            assert!((room_density - 0.0175).abs() < 1e-4, "{room_density}");
            let [(weight, fog, _)] = &stand.map_wide()[..] else { panic!("still fading") };
            assert!((weight - 0.5).abs() < 1e-4 && (fog.density_factor - 0.01).abs() < 1e-4, "{weight} {}", fog.density_factor);
            let (room_fog, ambient) = (
                stand.app.world_mut().query::<&FogVolume>().iter(stand.app.world()).filter(|fog| fog.light_intensity == 16.0).count(),
                stand.app.world().get::<VolumetricFog>(stand.camera).unwrap().ambient_intensity,
            );
            assert_eq!(room_fog, 1);
            assert!(ambient > 0.0 && ambient < 0.1, "the camera's uniform in-scatter eases to the room's 0: {ambient}");

            stand.pass(1.0);
            assert_eq!(stand.rooms()[0].0, 1.0);
            assert!(stand.map_wide().is_empty(), "the room's shafts replace the scatter");
            let room_fog = stand.app.world_mut().query::<&FogVolume>().single(stand.app.world()).unwrap().clone();
            assert_eq!(room_fog.fog_color, crate::camera::picture::srgb("#ffaa44"), "the shafts' own colour, not the haze's");
            assert_eq!(stand.app.world().get::<VolumetricFog>(stand.camera).unwrap().step_count, 24);

            stand.enter(None);
            stand.pass(1.0);
            assert!((stand.rooms()[0].0 - 0.5).abs() < 1e-4, "the room fades out");
            assert!((stand.map_wide()[0].0 - 0.5).abs() < 1e-4, "and the scatter fades in");
            stand.pass(1.0);
            assert!(stand.rooms().is_empty());
            assert_eq!(stand.map_wide()[0].0, 1.0);
        }

        #[test]
        fn a_room_without_shafts_keeps_the_scatter_and_a_dust_free_room_turns_it_off() {
            let mut stand = stand(0.0);
            stand.enter(Some(stand.piers));
            stand.pass(0.1);
            assert!(stand.rooms().is_empty());
            assert_eq!(stand.map_wide().len(), 1, "a room that says nothing about shafts keeps the scatter");
            let haze = linear(&stand);
            assert_eq!((haze.1, haze.2), (5.0, 65.0), "with its own haze");

            stand.enter(Some(stand.dust));
            stand.pass(0.1);
            assert!(stand.rooms().is_empty() && stand.map_wide().is_empty(), "density 0 is no scatter here");

            stand.enter(None);
            stand.pass(0.1);
            assert_eq!(stand.map_wide().len(), 1);
        }

        #[test]
        fn the_haze_eases_between_rooms_when_the_scatter_blends() {
            let mut stand = stand(2.0);
            stand.pass(0.1);
            assert_eq!(linear(&stand), (0.0, 10.0, 100.0));
            stand.enter(Some(stand.piers));
            stand.pass(1.0);
            let (red, start, end) = linear(&stand);
            assert!(red > 0.1 && red < 0.99 && start < 10.0 && start > 5.0 && end < 100.0 && end > 65.0, "{red} {start} {end}");
            for _ in 0..4 {
                stand.pass(2.0);
            }
            let (red, start, end) = linear(&stand);
            assert!((red - 1.0).abs() < 1e-4 && (start, end) == (5.0, 65.0), "and arrives: {red} {start} {end}");
        }

        #[test]
        fn the_players_air_setting_halves_the_samples_or_leaves_only_the_haze_at_once() {
            let mut stand = stand(2.0);
            stand.pass(0.1);
            let steps = |stand: &Stand| stand.app.world().get::<VolumetricFog>(stand.camera).map(|fog| fog.step_count);
            assert_eq!(steps(&stand), Some(32), "no settings is the content as written");
            let set = |stand: &mut Stand, air: &str| {
                stand.app.insert_resource(shards_settings::GraphicsSettings { air: air.into(), ..default() });
            };

            set(&mut stand, "low");
            stand.pass(0.1);
            assert_eq!(steps(&stand), Some(16));
            stand.enter(Some(stand.pit));
            stand.pass(4.0);
            assert_eq!(steps(&stand), Some(12), "a room's shafts are halved too");

            set(&mut stand, "off");
            stand.pass(0.1);
            assert_eq!(steps(&stand), None, "no volumetric fog on the camera");
            assert!(stand.rooms().is_empty() && stand.map_wide().is_empty(), "and no volumes, without a fade");
            assert!((linear(&stand).1 - 5.0).abs() < 0.01, "the room's haze stays");

            set(&mut stand, "high");
            stand.pass(0.1);
            assert_eq!(steps(&stand), Some(24));
            assert_eq!(stand.rooms().len(), 1, "the room's volume comes back, fading in");
            assert_eq!(air_steps(AirQuality::Low, 8), 8, "never fewer than the content's least");
            assert_eq!(air_steps(AirQuality::Low, 12), 8);
        }

        #[test]
        fn off_takes_away_a_cameras_own_volumetric_fog_too_and_gives_it_back_with_the_air() {
            let own = VolumetricFog { step_count: 7, ambient_intensity: 0.3, ..default() };
            let steps = |stand: &Stand| stand.app.world().get::<VolumetricFog>(stand.camera).map(|fog| fog.step_count);
            let set = |stand: &mut Stand, air: &str| {
                stand.app.insert_resource(shards_settings::GraphicsSettings { air: air.into(), ..default() });
            };
            let scatter = |stand: &mut Stand, on: bool| {
                stand.app.world_mut().resource_mut::<CameraTuning>().picture.scatter =
                    on.then(|| ScatterTuning { radius: 20.0, ambient: 0.1, ..default() });
            };

            // Off from the start, with no fog of the content's put on yet.
            let mut stand = stand(0.0);
            stand.app.world_mut().entity_mut(stand.camera).insert(own);
            set(&mut stand, "off");
            stand.pass(0.1);
            assert_eq!(steps(&stand), None, "off from the start");
            set(&mut stand, "high");
            stand.pass(0.1);
            assert_eq!(steps(&stand), Some(32), "the content's scatter");
            scatter(&mut stand, false);
            stand.pass(0.1);
            assert_eq!(steps(&stand), Some(7), "and the camera's own when the content lets go");

            // Off after the content's fog was put on.
            scatter(&mut stand, true);
            stand.pass(0.1);
            assert_eq!(steps(&stand), Some(32));
            set(&mut stand, "off");
            stand.pass(0.1);
            assert_eq!(steps(&stand), None, "off over the content's fog");
            scatter(&mut stand, false);
            stand.pass(0.1);
            assert_eq!(steps(&stand), None, "still off when the content lets go");
            set(&mut stand, "high");
            stand.pass(0.1);
            assert_eq!(steps(&stand), Some(7), "the camera's own, kept all along");
        }

        #[test]
        fn a_scatter_with_bad_numbers_is_not_drawn() {
            let mut stand = stand(0.0);
            stand.app.world_mut().resource_mut::<CameraTuning>().picture.scatter =
                Some(ScatterTuning { density: 3.0, ..default() });
            stand.pass(0.1);
            assert!(stand.map_wide().is_empty());
            assert!(stand.app.world().get::<VolumetricFog>(stand.camera).is_none());
        }

        #[test]
        fn two_triggers_with_one_name_are_one_room_only_where_the_player_is() {
            let mut stand = stand(0.0);
            let twin = room(&mut stand.app, "in_pit", 2.0);
            stand.enter(Some(twin));
            stand.pass(0.1);
            let owners: Vec<_> = {
                let mut rooms = stand.app.world_mut().query::<&RoomFogVolume>();
                rooms.iter(stand.app.world()).map(|room| room.owner).collect()
            };
            assert_eq!(owners, [twin], "the other trigger of the same name draws nothing");
        }

        #[test]
        fn the_scatter_is_centred_on_a_world_camera_that_draws() {
            let mut stand = stand(0.0);
            stand.app.world_mut().get_mut::<Camera>(stand.camera).unwrap().is_active = false;
            stand.app.world_mut().spawn((
                Camera3d::default(),
                FirstPersonCamera::default(),
                GlobalTransform::from_xyz(50.0, 1.0, 0.0),
            ));
            stand.pass(0.1);
            assert_eq!(stand.map_wide()[0].2.translation, Vec3::new(50.0, 1.0, 0.0));
        }

        #[test]
        fn the_volume_is_placed_at_the_pose_the_camera_draws_after_the_transforms_are_propagated() {
            let mut app = App::new();
            app.add_systems(Update, follow_world_camera);
            app.world_mut().spawn((Camera3d::default(), FirstPersonCamera::default(), GlobalTransform::from_xyz(80.0, 3.0, -9.0)));
            let volume = app
                .world_mut()
                .spawn((ScatterFogVolume { weight: 1.0 }, Transform::from_scale(Vec3::splat(40.0)), GlobalTransform::default()))
                .id();
            app.update();
            let at = Vec3::new(80.0, 3.0, -9.0);
            assert_eq!(app.world().get::<Transform>(volume).unwrap().translation, at);
            assert_eq!(app.world().get::<GlobalTransform>(volume).unwrap().translation(), at);
            assert_eq!(app.world().get::<GlobalTransform>(volume).unwrap().scale(), Vec3::splat(40.0));
        }
    }
}
