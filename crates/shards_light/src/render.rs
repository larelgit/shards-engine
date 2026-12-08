//! The pictures of the content lights (the `render` feature): each `ContentLight` gets a Bevy `PointLight` or
//! `SpotLight` on a child entity (`LightPicture`), without an `AiId`, driven every frame from
//! [`LightState`](crate::LightState): its colour, power (the flicker applied), range and whether the shadow budget
//! gives it a shadow. A game's own Bevy lights are not touched.
//!
//! The light is a child so that a `ContentLight` on a body (a lamp carried by a character) follows its drawn pose, and
//! so that the entity that carries `ContentLight` gets no component the headless game lacks.

use std::collections::BTreeMap;

use ai_core::display::drawn;
use bevy::light::cluster::GlobalClusterSettings;
use bevy::light::{PointLight, SpotLight, VolumetricLight};
use bevy::prelude::*;

use crate::def::LightKind;
use crate::{LightInfo, LightState};

/// The Bevy light of a content light, a child of the entity that carries the `ContentLight`.
#[derive(Component, Clone, Copy, Debug)]
pub struct LightPicture {
    /// The entity with the `ContentLight`.
    pub owner: Entity,
}

type LightPictures<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static LightPicture,
        Option<&'static mut PointLight>,
        Option<&'static mut SpotLight>,
        Has<VolumetricLight>,
    ),
>;

/// The room a view's list of Z slices starts with in Bevy's GPU light clustering.
const CLUSTER_Z_SLICES: usize = 8192;

pub(crate) fn plugin(app: &mut App) {
    app.add_systems(Startup, roomy_cluster_lists);
    app.add_systems(Update, drive_pictures.after(crate::update_state).run_if(drawn));
    // Without a GPU (a test, `--headless` with the feature on) there is no render world and nothing to clear.
    if let Some(render_app) = app.get_sub_app_mut(bevy::render::RenderApp) {
        render_app.add_systems(
            bevy::render::Render,
            drop_stale_shadow_views.in_set(bevy::render::RenderSystems::CreateViews).before(bevy::pbr::prepare_lights),
        );
    }
}

/// `Startup`: the list of Z slices of Bevy's GPU light clustering starts with room for a level's lamps coming into
/// view at once.
///
/// Bevy 0.20 starts each view's lists small (1024 Z slices, 65536 indices) and makes them bigger only after a frame
/// overflowed them: in that frame, and in the few it takes to read the count back from the GPU, some lights are
/// missing from some clusters (tiles of the screen go dark), and Bevy warns that "the scene lighting may have been
/// corrupted for a few frames". A level of a couple of hundred lamps overflows the Z slices the first time many of
/// them are in view together: a door opens on a hall, the lamps of rooms that came into sight are shown at once
/// (`shards_level::portals`). Starting that list bigger costs a hundred kilobytes of buffer a view, which nothing
/// writes, and takes those frames away. A game that set more keeps it; without GPU clustering there is nothing to
/// set.
///
/// The list of indices is left as Bevy starts it, on purpose. Bevy makes that buffer anew for every view every frame
/// at the size of its *capacity*: it fills that many zeroes and uploads them (`prepare_clusters_for_gpu_clustering`),
/// in the render schedule's one chain before the passes are encoded. At 262144 indices, where this once started it,
/// that was 0.7 to 0.9 ms of every frame on the render thread for a world camera and a view model's, in a game whose
/// fullest view held 37 thousand. A game whose views hold more than Bevy's 65536 sets its own
/// `initial_index_list_capacity`, and pays for it by the index.
fn roomy_cluster_lists(settings: Option<ResMut<GlobalClusterSettings>>) {
    let Some(mut settings) = settings else {
        return;
    };
    let Some(gpu) = settings.gpu_clustering else {
        return;
    };
    if gpu.initial_z_slice_list_capacity >= CLUSTER_Z_SLICES {
        return;
    }
    if let Some(gpu) = settings.gpu_clustering.as_mut() {
        gpu.initial_z_slice_list_capacity = CLUSTER_Z_SLICES;
    }
}

/// The render world, before Bevy prepares the lights: a point or spot light that is out of every view loses its
/// shadow views.
///
/// Bevy 0.20 takes a light that left the views out of the lights it draws (`extract_lights` removes its
/// `ExtractedPointLight`), but leaves its shadow views alive: `prepare_lights` despawns the views of a light whose
/// shadow went only among the lights it still draws. Each of those views is a root view: the whole `Core3d` schedule
/// runs for it every frame (about as long as for a view that draws a shadow), until the light is seen again. With a
/// shadow budget that follows the player, every shadowed lamp left behind kept its views (a point light six of them):
/// a walk through a level, or a teleport, drew many more views than the budget. Taking the component off despawns
/// the views (Bevy's own observer on its removal), and a light seen again gets a new one with its
/// `ExtractedPointLight`, which requires it. Every light's, a game's own Bevy lights included: the views are Bevy's.
#[allow(clippy::type_complexity, reason = "a Bevy query filter")]
fn drop_stale_shadow_views(
    mut commands: Commands,
    stale: Query<Entity, (With<bevy::pbr::PointAndSpotLightViewEntities>, Without<bevy::pbr::ExtractedPointLight>)>,
) {
    for light in &stale {
        commands.entity(light).remove::<bevy::pbr::PointAndSpotLightViewEntities>();
    }
}

/// The half angle of a spot's cone in radians, from the whole opening in degrees.
fn half(deg: f32) -> f32 {
    (deg * 0.5).to_radians()
}

fn colour(rgb: [f32; 3]) -> Color {
    Color::srgb(rgb[0], rgb[1], rgb[2])
}

fn point_of(light: &LightInfo) -> Option<PointLight> {
    let def = light.def.as_ref()?;
    Some(PointLight {
        color: colour(light.srgb),
        intensity: light.lumens,
        range: def.range,
        radius: def.radius,
        shadow_maps_enabled: light.casts,
        affects_lightmapped_mesh_diffuse: !def.baked,
        ..default()
    })
}

fn spot_of(light: &LightInfo) -> Option<SpotLight> {
    let def = light.def.as_ref()?;
    let LightKind::Spot { inner_deg, outer_deg } = def.kind else { return None };
    Some(SpotLight {
        color: colour(light.srgb),
        intensity: light.lumens,
        range: def.range,
        radius: def.radius,
        shadow_maps_enabled: light.casts,
        inner_angle: half(inner_deg),
        outer_angle: half(outer_deg),
        affects_lightmapped_mesh_diffuse: !def.baked,
        ..default()
    })
}

fn volumetric_enabled(light: &LightInfo) -> bool {
    light.casts
        && light
            .def
            .as_ref()
            .is_some_and(|def| def.volumetric && def.shadows)
}

/// Gives or takes the picture's `VolumetricLight` to match what the budget says.
fn sync_volumetric(commands: &mut Commands, picture: Entity, light: &LightInfo, has_volumetric: bool) {
    let wanted = volumetric_enabled(light);
    if wanted != has_volumetric {
        if wanted {
            commands.entity(picture).insert(VolumetricLight);
        } else {
            commands.entity(picture).remove::<VolumetricLight>();
        }
    }
}

/// Writes the named fields of `want` into `light`, each only where it differs, so that a steady light is never touched
/// (a write is what sets a component's change flag).
macro_rules! sync_fields {
    ($light:expr, $want:expr, [$($field:ident),+ $(,)?]) => {{
        let now = **$light;
        $(
            if now.$field != $want.$field {
                $light.$field = $want.$field;
            }
        )+
    }};
}

fn set_point(light: &mut Mut<PointLight>, want: &PointLight) {
    sync_fields!(light, want, [color, intensity, range, radius, shadow_maps_enabled, affects_lightmapped_mesh_diffuse]);
}

fn set_spot(light: &mut Mut<SpotLight>, want: &SpotLight) {
    sync_fields!(light, want, [color, intensity, range, radius, shadow_maps_enabled, inner_angle, outer_angle, affects_lightmapped_mesh_diffuse]);
}

/// `Update`, after the state: each content light has the Bevy light its definition and the budget say, and a
/// light whose definition is gone, whose kind changed or whose owner lost its `ContentLight` loses its picture.
fn drive_pictures(
    mut commands: Commands,
    state: Res<LightState>,
    mut pictures: LightPictures,
) {
    let wanted: BTreeMap<Entity, &LightInfo> = state.lights.iter().filter(|l| l.def.is_some()).map(|l| (l.entity, l)).collect();
    let mut covered: Vec<Entity> = Vec::new();
    for (picture, owner, point, spot, has_volumetric) in &mut pictures {
        let Some(light) = wanted.get(&owner.owner) else {
            commands.entity(picture).despawn();
            continue;
        };
        match (light.def.as_ref().map(|d| d.kind), point, spot) {
            (Some(LightKind::Point), Some(mut point), None) => {
                if let Some(want) = point_of(light) {
                    set_point(&mut point, &want);
                }
                sync_volumetric(&mut commands, picture, light, has_volumetric);
            }
            (Some(LightKind::Spot { .. }), None, Some(mut spot)) => {
                if let Some(want) = spot_of(light) {
                    set_spot(&mut spot, &want);
                }
                sync_volumetric(&mut commands, picture, light, has_volumetric);
            }
            // Another kind than the picture has: it is made again below.
            _ => {
                commands.entity(picture).despawn();
                continue;
            }
        }
        covered.push(owner.owner);
    }
    for (owner, light) in wanted {
        if covered.contains(&owner) {
            continue;
        }
        let mut child = commands.spawn((Name::new("light picture"), LightPicture { owner }, Transform::IDENTITY, ChildOf(owner)));
        match light.def.as_ref().map(|d| d.kind) {
            Some(LightKind::Point) => {
                child.insert(point_of(light).expect("a point light has a picture"));
                if volumetric_enabled(light) {
                    child.insert(VolumetricLight);
                }
            }
            Some(LightKind::Spot { .. }) => {
                child.insert(spot_of(light).expect("a spot light has a picture"));
                if volumetric_enabled(light) {
                    child.insert(VolumetricLight);
                }
            }
            None => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use bevy::pbr::{ExtractedPointLight, PointAndSpotLightViewEntities};

    use bevy::ecs::system::RunSystemOnce;

    use super::*;

    #[test]
    fn the_z_slices_start_with_room_the_indices_stay_and_a_game_that_set_more_keeps_it() {
        use bevy::light::cluster::GlobalClusterGpuSettings;
        let settings = |gpu: Option<(usize, usize)>| GlobalClusterSettings {
            supports_storage_buffers: true,
            clustered_decals_are_usable: true,
            gpu_clustering: gpu.map(|(z, indices)| GlobalClusterGpuSettings { initial_z_slice_list_capacity: z, initial_index_list_capacity: indices }),
            max_uniform_buffer_clusterable_objects: 204,
            view_cluster_bindings_max_indices: 16384,
        };
        let after = |gpu: Option<(usize, usize)>| {
            let mut world = World::new();
            world.insert_resource(settings(gpu));
            world.run_system_once(roomy_cluster_lists).unwrap();
            world.resource::<GlobalClusterSettings>().gpu_clustering.map(|g| (g.initial_z_slice_list_capacity, g.initial_index_list_capacity))
        };
        // Bevy's own start: the Z slices get room, and the indices, which cost a frame by their number, stay. A game
        // that asked for more of either keeps it; no GPU clustering on this machine.
        assert_eq!(after(Some((1024, 65536))), Some((CLUSTER_Z_SLICES, 65536)));
        assert_eq!(after(Some((1 << 20, 65536))), Some((1 << 20, 65536)));
        assert_eq!(after(Some((1024, 1 << 18))), Some((CLUSTER_Z_SLICES, 1 << 18)));
        assert_eq!(after(None), None);
        // And a game without Bevy's renderer has no such settings: the system does nothing.
        World::new().run_system_once(roomy_cluster_lists).unwrap();
    }

    fn extracted() -> ExtractedPointLight {
        ExtractedPointLight {
            color: LinearRgba::WHITE,
            intensity: 1.0,
            range: 10.0,
            radius: 0.0,
            transform: GlobalTransform::IDENTITY,
            shadow_maps_enabled: true,
            contact_shadows_enabled: false,
            shadow_depth_bias: 0.0,
            shadow_normal_bias: 0.0,
            shadow_map_near_z: 0.1,
            spot_light_angles: None,
            volumetric: false,
            soft_shadows_enabled: false,
            affects_lightmapped_mesh_diffuse: true,
        }
    }

    /// A light with shadow views, as `prepare_lights` leaves one: the views are entities named in its component.
    fn light_with_views(world: &mut World, views: usize, seen: bool) -> (Entity, Vec<Entity>) {
        let made: Vec<Entity> = (0..views).map(|_| world.spawn_empty().id()).collect();
        let mut of_light = PointAndSpotLightViewEntities::default();
        of_light.extend(made.iter().copied());
        let light = if seen { world.spawn((extracted(), of_light)).id() } else { world.spawn(of_light).id() };
        (light, made)
    }

    #[test]
    fn a_light_out_of_every_view_loses_its_shadow_views_and_a_light_in_view_keeps_them() {
        let mut world = World::new();
        // Bevy's own observer does the despawning; it is private, so the test has one that does the same.
        world.add_observer(|gone: On<Remove<PointAndSpotLightViewEntities>>, lights: Query<&PointAndSpotLightViewEntities>, mut commands: Commands| {
            if let Ok(views) = lights.get(gone.entity) {
                for view in views.iter().copied() {
                    commands.entity(view).despawn();
                }
            }
        });
        let (left_behind, its_views) = light_with_views(&mut world, 6, false);
        let (seen, seen_views) = light_with_views(&mut world, 1, true);
        world.run_system_once(drop_stale_shadow_views).unwrap();
        world.flush();
        assert!(world.get::<PointAndSpotLightViewEntities>(left_behind).is_none(), "the light left behind has no views");
        assert!(its_views.iter().all(|v| world.get_entity(*v).is_err()), "and its six views are gone");
        assert_eq!(world.get::<PointAndSpotLightViewEntities>(seen).map(|v| v.len()), Some(1), "the light in view keeps its view");
        assert!(world.get_entity(seen_views[0]).is_ok());
        // Seen again, the light gets the component back with its `ExtractedPointLight` (Bevy requires it).
        world.entity_mut(left_behind).insert(extracted());
        assert_eq!(world.get::<PointAndSpotLightViewEntities>(left_behind).map(|v| v.len()), Some(0));
    }

    #[test]
    fn a_volumetric_light_has_no_shaft_without_its_shadow_budget() {
        fn light(entity: Entity, casts: bool, kind: LightKind) -> LightInfo {
            let def = crate::def::LightDef { kind, shadows: true, volumetric: true, ..default() };
            LightInfo {
                entity,
                id: "shaft".into(),
                name: "shaft".into(),
                key: "shaft".into(),
                position: Vec3::ZERO,
                flicker: def.flicker.clone(),
                level: 1.0,
                step: None,
                lumens: def.intensity,
                srgb: [1.0; 3],
                wants_shadow: true,
                casts,
                distance: Some(0.0),
                def: Some(def),
            }
        }

        for kind in [LightKind::Spot { inner_deg: 20.0, outer_deg: 45.0 }, LightKind::Point] {
            let mut world = World::new();
            let owner = world.spawn_empty().id();
            world.insert_resource(LightState { lights: vec![light(owner, false, kind)], ..default() });
            world.run_system_once(drive_pictures).unwrap();
            world.flush();
            let picture = world.query::<(Entity, &LightPicture)>().iter(&world).next().unwrap().0;
            let shadow = |world: &World| match kind {
                LightKind::Point => world.get::<PointLight>(picture).unwrap().shadow_maps_enabled,
                LightKind::Spot { .. } => world.get::<SpotLight>(picture).unwrap().shadow_maps_enabled,
            };
            assert!(world.get::<VolumetricLight>(picture).is_none(), "{kind:?}: a shadowless light cannot make an unoccluded shaft");
            assert!(!shadow(&world));

            world.resource_mut::<LightState>().lights[0].casts = true;
            world.run_system_once(drive_pictures).unwrap();
            world.flush();
            assert!(world.get::<VolumetricLight>(picture).is_some(), "{kind:?}: the shaft appears with its shadow map");
            assert!(shadow(&world));

            world.resource_mut::<LightState>().lights[0].casts = false;
            world.run_system_once(drive_pictures).unwrap();
            world.flush();
            assert!(world.get::<VolumetricLight>(picture).is_none(), "{kind:?}: removing the budgeted shadow removes the shaft");
        }
    }
}
