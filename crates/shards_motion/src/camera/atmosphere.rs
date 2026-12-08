//! Distance haze and room-scoped volumetric light, as picture-only content.

use bevy::prelude::*;
use serde::{Deserialize, Serialize};
use shards_content::{ContentAppExt, ContentDef, Refs};

use super::HazeTuning;
use crate::controller::MotionState;
use crate::physics::{Collider, PhysicsWorld, Volume, VolumeKind};
use shards_core::LocalPlayer;

/// Atmosphere for a room trigger. The definition id is the trigger's name.
///
/// ```ron
/// {
///     "in_piers": (haze: (color: "#53606c", start: 5.0, end: 65.0)),
///     "in_pit": (haze: (color: "#4a5159", start: 5.0, end: 55.0), shafts: Some((density: 0.035, steps: 32, light_intensity: 16.0))),
/// }
/// ```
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
}

impl Default for ShaftsTuning {
    fn default() -> Self {
        Self {
            density: 0.035,
            steps: 32,
            light_intensity: 1.0,
        }
    }
}

#[cfg(feature = "render")]
pub(super) fn plugin(app: &mut App) {
    app.add_systems(
        Update,
        (apply_atmosphere, update_fog_volumes).run_if(ai_core::display::drawn),
    );
}

pub(crate) fn register(app: &mut App) {
    app.add_content::<AtmosphereDef>();
}

#[cfg(feature = "render")]
#[derive(Component, Default)]
struct AtmosphereSet {
    distance_fog: Option<Option<bevy::pbr::DistanceFog>>,
    volumetric_fog: Option<Option<bevy::light::VolumetricFog>>,
}

#[cfg(feature = "render")]
#[derive(Component)]
struct RoomFogVolume {
    owner: Entity,
}

#[cfg(feature = "render")]
type WorldCameras<'w, 's> = Query<
    'w,
    's,
    (Entity, &'static GlobalTransform),
    (
        With<Camera3d>,
        Or<(
            With<super::ThirdPersonCamera>,
            With<super::FirstPersonCamera>,
        )>,
    ),
>;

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
) -> Option<String> {
    state
        .volumes
        .iter()
        .filter_map(|entity| volumes.get(*entity).ok())
        .filter_map(|volume| match &volume.kind {
            VolumeKind::Trigger { name } if atmosphere(db, name).is_some() => {
                Some(name.clone())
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
) -> Option<String> {
    world
        .volumes_at(at, None)
        .into_iter()
        .filter_map(|(_, kind)| match kind {
            VolumeKind::Trigger { name } if atmosphere(db, &name).is_some() => Some(name),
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

#[cfg(feature = "render")]
fn apply_atmosphere(
    tuning: Res<crate::camera::CameraTuning>,
    db: Option<Res<shards_content::ContentDb>>,
    players: Query<&MotionState, With<LocalPlayer>>,
    volumes: Query<&Volume>,
    world: Option<Res<PhysicsWorld>>,
    cameras: AtmosphereCameras,
    mut commands: Commands,
) {
    let player = players.iter().next();
    for (entity, transform, distance_fog, volumetric_fog, current) in &cameras {
        let room = db.as_deref().and_then(|db| {
            let active = match player {
                Some(state) => active_from_entities(db, &volumes, state),
                None => world
                    .as_deref()
                    .and_then(|world| active_at_camera(db, world, transform.translation())),
            };
            active
                .as_deref()
                .and_then(|id| atmosphere(db, id))
        });
        let haze = room
            .map(|def| &def.haze)
            .or(tuning.picture.haze.as_ref())
            .map(HazeTuning::bevy);
        let shafts =
            room.and_then(|def| def.shafts.as_ref())
                .map(|settings| bevy::light::VolumetricFog {
                    step_count: settings.steps,
                    ..default()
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

#[cfg(feature = "render")]
#[allow(clippy::too_many_arguments, reason = "Bevy system inputs for room and camera fog state")]
fn update_fog_volumes(
    db: Option<Res<shards_content::ContentDb>>,
    players: Query<&MotionState, With<LocalPlayer>>,
    volumes: Query<&Volume>,
    physics: Option<Res<PhysicsWorld>>,
    cameras: WorldCameras,
    rooms: Query<(Entity, &Volume, &Collider, &GlobalTransform)>,
    mut existing: Query<(
        Entity,
        &RoomFogVolume,
        &mut Transform,
        &mut bevy::light::FogVolume,
    )>,
    mut commands: Commands,
) {
    let mut wanted = std::collections::BTreeMap::new();
    let Some(db) = db.as_deref() else {
        for (entity, ..) in &existing {
            commands.entity(entity).despawn();
        }
        return;
    };
    let active = match players.iter().next() {
        Some(state) => active_from_entities(db, &volumes, state),
        None => cameras.iter().next().and_then(|(_, camera)| {
            physics
                .as_deref()
                .and_then(|world| active_at_camera(db, world, camera.translation()))
        }),
    };
    for (owner, volume, collider, global) in &rooms {
        let VolumeKind::Trigger { name } = &volume.kind else {
            continue;
        };
        let Some(def) = atmosphere(db, name) else {
            continue;
        };
        let Some(shafts) = &def.shafts else { continue };
        if !matches!(collider.shape, crate::physics::Shape::Cuboid { .. })
            || active.as_deref() != Some(name.as_str())
        {
            continue;
        }
        let transform = Transform {
            translation: global.translation() + global.rotation() * collider.offset,
            rotation: global.rotation(),
            scale: collider.shape.half_extents() * 2.0,
        };
        let color = def.haze.bevy_color();
        wanted.insert(owner, (transform, color, shafts));
    }
    for (entity, room, mut transform, mut fog) in &mut existing {
        let Some((want_transform, want_color, shafts)) = wanted.remove(&room.owner) else {
            commands.entity(entity).despawn();
            continue;
        };
        if *transform != want_transform {
            *transform = want_transform;
        }
        if fog.fog_color != want_color {
            fog.fog_color = want_color;
        }
        if fog.density_factor != shafts.density {
            fog.density_factor = shafts.density;
        }
        if fog.light_intensity != shafts.light_intensity {
            fog.light_intensity = shafts.light_intensity;
        }
    }
    for (owner, (transform, color, shafts)) in wanted {
        commands.spawn((
            Name::new("room fog volume"),
            RoomFogVolume { owner },
            transform,
            bevy::light::FogVolume {
                fog_color: color,
                density_factor: shafts.density,
                light_intensity: shafts.light_intensity,
                ..default()
            },
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
}
