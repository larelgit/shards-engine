//! Shadow maps kept between frames (the `render` feature): a point or spot light's shadow view is drawn again only
//! when what it shows changed.
//!
//! Bevy draws every shadow view every frame, and each one runs the whole `Core3d` schedule on the render thread
//! (about as long for a wall nothing moves in front of as for a fight) and a pass on the GPU. Most of a level's lamps
//! look at still geometry most of the time, so their maps of the frame before are still right. Here:
//!
//! - the main world gives every shadow view a **stamp** each frame ([`stamp_shadow_views`]): a hash of where the light
//!   stands and of every mesh Bevy found in the view (which entity, where, which mesh and which version of it, the
//!   pose of a skinned mesh's joints and the bind poses it is bound by, a morphed mesh's weights). The same stamp
//!   two frames running means the same picture;
//! - the render world keeps, per view, the stamp its map was last drawn with ([`keep_unchanged_shadow_maps`]). A view
//!   whose stamp is that one, whose map is the same layer of the same texture as the frame before, and which is not
//!   due for its refresh runs an empty schedule in place of `Core3d`: nothing clears the map, nothing draws into it,
//!   and the camera samples the one it has;
//! - a view that is drawn runs a schedule of its own too ([`ShadowMapDrawn`]): the five systems of `Core3d` that
//!   make a shadow map, and none of the rest. `Core3d` is the camera's whole pipeline, and Bevy's executor walks all
//!   of it for every shadow view to find those five. The map drawn is the same, bit for bit;
//! - a game can let a map that changes **slowly** wait for its turn ([`ShadowCache::set_hold`]; off unless a game
//!   asks): a view whose stamp changed, but in which nothing moved further than a step since its map was drawn (an
//!   idle body breathing under a lamp), is drawn one frame in so many, each view on a frame of its own, and keeps
//!   its map in between. That map is of a frame ago and less than the step wrong. A view in which anything moved
//!   further, came, left or changed its shape, or whose light moved, is drawn at once, as ever, and so is the
//!   change after it: a map waits only when its last draw was for a move alone. How far a mesh moved is measured,
//!   not assumed: by its bounds, and a skinned mesh's by how far from each joint the vertices that follow it are
//!   (`Casters::reaches`); a mesh that cannot be measured (no bounds, a skin without those boxes, morph weights)
//!   is one that moved too far.
//!
//! What a stamp cannot see is what only the GPU side knows: a material that changes what its mesh's shadow looks like
//! without the mesh moving (an alpha mask whose texture arrived late or was changed, a vertex shader that moves with
//! time). For the first, every kept map is drawn again once in [`REFRESH`] frames, each view on a frame of its own;
//! for the second, the mesh carries [`ShadowMoves`] and every view it is in is drawn every frame. While a render
//! pipeline is still being compiled nothing is kept: a mesh whose pipeline is not ready is left out of the pass.
//!
//! A directional light's cascades follow the camera and are always drawn, by the camera's own schedule. A shadow view
//! with occlusion culling keeps `Core3d` (its second pass needs the depth pyramid's systems).
//!
//! The `shadow_cache` tool says what was drawn and kept, and with `why=true` which mesh made a view's stamp change:
//! one animated body inside a lamp's range keeps that lamp's map drawn every frame.

use std::hash::{BuildHasher, Hash, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use ai_core::display::drawn;
use ai_core::tools::{register_tool, ToolKind};
use ai_core::{AiId, Call, Scope, ToolResult};
use bevy::asset::{AssetEventSystems, AssetId};
use bevy::camera::primitives::Aabb;
use bevy::camera::visibility::{CubemapVisibleEntities, NoCpuCulling, VisibilityRange, VisibleMeshEntities};
use bevy::camera::ShadowLodOrigin;
use bevy::core_pipeline::prepass::{DeferredPrepass, DepthPrepass, MotionVectorPrepass, NormalPrepass};
use bevy::core_pipeline::schedule::{Core3d, RootNonCameraView};
use bevy::ecs::entity::{EntityHashMap, EntityHashSet};
use bevy::ecs::schedule::{ScheduleBuildSettings, ScheduleLabel, SingleThreadedExecutor};
use bevy::light::{NotShadowCaster, PointLight, SimulationLightSystems, SpotLight};
use bevy::math::Affine3A;
use bevy::mesh::morph::{MeshMorphWeights, MorphWeights};
use bevy::mesh::skinning::{SkinnedMesh, SkinnedMeshInverseBindposes};
use bevy::pbr::{
    allocate_uniforms, early_gpu_preprocess, early_prepass_build_indirect_parameters, shared_shadow_pass, unpack_bins, LightEntity,
    PreprocessBindGroups, PreprocessPipelines, ShadowView, SkipGpuPreprocess, EARLY_SHADOW_PASS,
};
use bevy::platform::collections::HashMap;
use bevy::platform::hash::FixedHasher;
use bevy::prelude::*;
use bevy::render::render_resource::PipelineCache;
use bevy::render::occlusion_culling::OcclusionCulling;
use bevy::render::view::{ExtractedView, NoIndirectDrawing, RetainedViewEntity};
use bevy::render::{Extract, ExtractSchedule, Render, RenderApp, RenderSystems};
use schemars::JsonSchema;
use serde::Deserialize;

/// Frames between two draws of a shadow map nothing changed in (see the module's text). At 144 frames a second a
/// shadow the stamps missed is wrong for a fifth of a second at most.
pub const REFRESH: u32 = 30;

/// How far (metres) anything in a shadow view may have moved since its map was drawn for the map to wait for its
/// turn, for a game that has no reason for another step ([`ShadowCache::set_hold`]): half of the smallest depth bias
/// Bevy gives a light's shadow (0.02, a spot's), so that a body which came that much nearer its lamp is not in the
/// shadow of where it stood; across the light, the shadow's edge is where it was, a centimetre off at most.
pub const HOLD_STEP: f32 = 0.01;

/// A joint's reach ([`Casters::reaches`]) when it moves no vertex of the mesh: however the joint goes, nothing of the
/// mesh goes with it.
const NO_VERTEX: f32 = -1.0;

/// A mesh whose shadow moves while the mesh stands still (its material's vertex shader moves it, its alpha mask
/// changes): every shadow view it is in is drawn every frame.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct ShadowMoves;

/// The shadow map cache's switch and what it did, one handle for the main world (a game, the `shadow_cache` tool) and
/// the render world.
#[derive(Resource, Clone)]
pub struct ShadowCache(Arc<Shared>);

struct Shared {
    on: AtomicBool,
    /// A drawn view runs the shadow map's own schedule, not `Core3d`.
    lean: AtomicBool,
    /// Frames between two draws of an unchanged map; 0: never drawn again.
    refresh: AtomicU32,
    /// A map that changes slowly is drawn one frame in this many; 1: every frame.
    hold: AtomicU32,
    /// The furthest (metres, an `f32`'s bits) a held map's meshes may have moved since it was drawn.
    step: AtomicU32,
    /// The main world notes which meshes change the stamps (the tool's `why`).
    why: AtomicBool,
    drawn: Mutex<Drawn>,
}

/// What the render world did with the shadow views.
#[derive(Default)]
struct Drawn {
    /// The last frame's views.
    views: Vec<ViewDrawn>,
    /// Why nothing was kept in it, when nothing could be.
    distrust: Option<&'static str>,
    /// Since the tool last asked: frames, views in them, views drawn in them.
    since: (u64, u64, u64),
}

#[derive(Clone, Copy)]
struct ViewDrawn {
    /// The light, as the main world knows it, and the view's number in it.
    key: (Entity, u32),
    spot: bool,
    verdict: Verdict,
}

/// What became of a shadow view in a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Verdict {
    /// Its map of the frame before stands: nothing was drawn.
    Kept,
    /// Not there the frame before, or drawing somewhere else now.
    New,
    /// No stamp to go by (the cache is off, a mesh in it has [`ShadowMoves`], nothing is trusted this frame).
    Unstamped,
    /// What it shows changed.
    Changed,
    /// Unchanged, and drawn the second time before it is kept.
    Settling,
    /// Unchanged, and due for its refresh.
    Refresh,
    /// What it shows changed by less than the step and it is not the view's turn: its map of a frame ago stands,
    /// and nothing was drawn.
    Held,
}

impl Verdict {
    /// Whether the view is drawn this frame.
    fn draws(self) -> bool {
        !matches!(self, Verdict::Kept | Verdict::Held)
    }
}

impl Default for ShadowCache {
    fn default() -> Self {
        Self(Arc::new(Shared {
            on: AtomicBool::new(true),
            lean: AtomicBool::new(true),
            refresh: AtomicU32::new(REFRESH),
            hold: AtomicU32::new(1),
            step: AtomicU32::new(HOLD_STEP.to_bits()),
            why: AtomicBool::new(false),
            drawn: Mutex::default(),
        }))
    }
}

impl ShadowCache {
    /// Whether unchanged shadow maps are kept (on by default). Off, every view is drawn every frame, as Bevy does.
    pub fn on(&self) -> bool {
        self.0.on.load(Ordering::Relaxed)
    }

    pub fn set_on(&self, on: bool) {
        self.0.on.store(on, Ordering::Relaxed);
    }

    /// Whether a shadow view that is drawn runs only the systems that make a shadow map (on by default). Off, it
    /// runs the whole `Core3d` schedule, as Bevy has it: for a game that adds a system of its own to `Core3d` which
    /// draws into point or spot shadow maps.
    pub fn lean(&self) -> bool {
        self.0.lean.load(Ordering::Relaxed)
    }

    pub fn set_lean(&self, lean: bool) {
        self.0.lean.store(lean, Ordering::Relaxed);
    }

    /// Frames between two draws of an unchanged map ([`REFRESH`] by default); 0: it is never drawn again.
    pub fn refresh(&self) -> u32 {
        self.0.refresh.load(Ordering::Relaxed)
    }

    pub fn set_refresh(&self, frames: u32) {
        self.0.refresh.store(frames, Ordering::Relaxed);
    }

    /// How often a map that changes slowly is drawn, and what slowly is: one frame in so many (1, the default: every
    /// frame), while nothing in its view moved further than so many metres since the map was drawn.
    pub fn hold(&self) -> (u32, f32) {
        (self.0.hold.load(Ordering::Relaxed).max(1), f32::from_bits(self.0.step.load(Ordering::Relaxed)))
    }

    /// Lets the map of a view that changes slowly wait for its turn (see the module's text). `frames` 2 draws such a
    /// map every other frame, about half of the views on each; 1 draws every changed map every frame, as without
    /// this. `step` is how far (metres) a mesh in the view may have moved since the map was drawn: [`HOLD_STEP`]
    /// unless the game has a reason for another. The shadow of what moves that slowly is then a frame late, which is
    /// the price: a game turns this on where its frames are short.
    pub fn set_hold(&self, frames: u32, step: f32) {
        self.0.hold.store(frames.max(1), Ordering::Relaxed);
        self.0.step.store(step.max(0.0).to_bits(), Ordering::Relaxed);
    }

    /// The point and spot shadow views of the last frame drawn, and how many of them were drawn again.
    pub fn last_frame(&self) -> (usize, usize) {
        let drawn = self.0.drawn.lock().unwrap_or_else(|e| e.into_inner());
        (drawn.views.len(), drawn.views.iter().filter(|v| v.verdict.draws()).count())
    }
}

/// What every shadow view shows this frame, by the light's entity and the view's number in it (a point light's cube
/// face, 0 for a spot). A view that is not here is drawn. Written in the main world, copied to the render world.
#[derive(Resource, Clone, Default)]
struct ShadowStamps {
    /// Counts the frames the stamps were made in: stamps that were not made again are not trusted.
    made: u64,
    views: HashMap<(Entity, u32), ViewStamp>,
}

/// What a shadow view shows in a frame.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ViewStamp {
    /// The hash of where the light stands and of every mesh in the view.
    all: u64,
    /// The furthest (metres) a mesh in the view moved since the frame before, when moving is all that happened there.
    /// 0: nothing changed. Infinite: something else did (a mesh came, left or changed its shape, the light moved), or
    /// no game asked for maps to be held ([`ShadowCache::set_hold`]) and nothing was measured.
    step: f32,
}

/// A number for each mesh asset that changes when the asset does (added, loaded, modified), and the same for the bind
/// poses of the skins.
#[derive(Resource, Default)]
struct MeshVersions {
    next: u64,
    of: HashMap<AssetId<Mesh>, u64>,
    bind_poses: HashMap<AssetId<SkinnedMeshInverseBindposes>, u64>,
}

/// What changed the stamps, view by view, since the tool last asked (while its `why` is on).
#[derive(Resource, Default)]
struct ShadowWhy(Mutex<HashMap<(Entity, u32), Tally>>);

#[derive(Default, Clone)]
struct Tally {
    /// Frames the view was stamped in, and the ones in which something in it was not as in the frame before.
    frames: u32,
    changed: u32,
    /// Meshes in the view in the last frame.
    meshes: usize,
    /// The last change: the light itself moved; meshes that moved (or whose mesh, pose or weights changed), that came
    /// into the view and that left it, each a count and the first few.
    light: bool,
    moved: (usize, Vec<Entity>),
    came: (usize, Vec<Entity>),
    left: (usize, Vec<Entity>),
    /// A mesh with [`ShadowMoves`] in the view.
    moves: Option<Entity>,
}

/// The schedule a kept shadow view runs in place of `Core3d`: nothing.
#[derive(ScheduleLabel, Debug, Clone, PartialEq, Eq, Hash)]
struct ShadowMapKept;

/// The schedule a drawn point or spot shadow view runs in place of `Core3d`: what `Core3d` has for such a view, in
/// its order, and nothing else. These are `bevy_pbr`'s own systems (its `GpuMeshPreprocessPlugin` and `PbrPlugin` add
/// them to `Core3d`): on a new Bevy, read what those two add for a view with a `ShadowView` and keep this list the
/// same. The pass for occlusion culling's second look is not here; such a view keeps `Core3d`.
#[derive(ScheduleLabel, Debug, Clone, PartialEq, Eq, Hash)]
struct ShadowMapDrawn;

type AnyPrepass = Or<(With<DepthPrepass>, With<NormalPrepass>, With<MotionVectorPrepass>, With<DeferredPrepass>)>;

fn drawn_schedule() -> Schedule {
    let mut schedule = Schedule::new(ShadowMapDrawn);
    // A handful of systems that each wait for the one before: threads would only add the hand-over. As in `Core3d`,
    // what the systems recorded for the GPU is gathered once, at the end, in their order.
    schedule.set_executor(SingleThreadedExecutor::new());
    schedule.set_build_settings(ScheduleBuildSettings { auto_insert_apply_deferred: false, ..default() });
    schedule.add_systems(
        (
            // Where the GPU places the meshes (absent where Bevy builds the instance buffers on the CPU).
            (
                allocate_uniforms,
                unpack_bins,
                early_gpu_preprocess,
                early_prepass_build_indirect_parameters.run_if(any_match_filter::<(
                    With<PreprocessBindGroups>,
                    Without<SkipGpuPreprocess>,
                    Without<NoIndirectDrawing>,
                    Or<(AnyPrepass, With<ShadowView>)>,
                )>),
            )
                .chain()
                .run_if(resource_exists::<PreprocessPipelines>),
            shared_shadow_pass::<EARLY_SHADOW_PASS>,
        )
            .chain(),
    );
    schedule
}

pub(crate) fn plugin(app: &mut App) {
    let cache = ShadowCache::default();
    app.insert_resource(cache.clone())
        .init_resource::<ShadowStamps>()
        .init_resource::<MeshVersions>()
        .init_resource::<ShadowWhy>()
        .add_systems(
            PostUpdate,
            (count_mesh_changes, count_bind_pose_changes, stamp_shadow_views)
                .chain()
                .after(AssetEventSystems)
                .after(SimulationLightSystems::CheckLightVisibility)
                .run_if(drawn),
        );
    register_tool(app.world_mut(), "shadow_cache", Scope::Dev, ToolKind::Query, shadow_cache);
    // Without a GPU (a test, `--headless` with the feature on) there is no render world and nothing is drawn.
    if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
        render_app
            .insert_resource(cache)
            .init_resource::<ShadowStamps>()
            .init_schedule(ShadowMapKept)
            .add_schedule(drawn_schedule())
            .add_systems(ExtractSchedule, extract_stamps)
            .add_systems(Render, keep_unchanged_shadow_maps.in_set(RenderSystems::PrepareViews).after(bevy::pbr::prepare_lights));
    }
}

fn count_mesh_changes(mut events: MessageReader<AssetEvent<Mesh>>, mut versions: ResMut<MeshVersions>) {
    for event in events.read() {
        match *event {
            AssetEvent::Added { id } | AssetEvent::Modified { id } | AssetEvent::LoadedWithDependencies { id } => {
                versions.next += 1;
                let next = versions.next;
                versions.of.insert(id, next);
            }
            AssetEvent::Removed { id } | AssetEvent::Unused { id } => {
                versions.of.remove(&id);
            }
        }
    }
}

/// [`count_mesh_changes`] for the bind poses of the skins: other poses under the same handle are another shadow, and
/// other reaches ([`Casters::reaches`]). A world without that asset (nothing skinned is drawn in it) has no such
/// messages.
fn count_bind_pose_changes(
    events: Option<Res<Messages<AssetEvent<SkinnedMeshInverseBindposes>>>>,
    mut cursor: Local<bevy::ecs::message::MessageCursor<AssetEvent<SkinnedMeshInverseBindposes>>>,
    mut versions: ResMut<MeshVersions>,
) {
    let Some(events) = events else { return };
    for event in cursor.read(&events) {
        match *event {
            AssetEvent::Added { id } | AssetEvent::Modified { id } | AssetEvent::LoadedWithDependencies { id } => {
                versions.next += 1;
                let next = versions.next;
                versions.bind_poses.insert(id, next);
            }
            AssetEvent::Removed { id } | AssetEvent::Unused { id } => {
                versions.bind_poses.remove(&id);
            }
        }
    }
}

fn place(hasher: &mut impl Hasher, at: &GlobalTransform) {
    for value in at.affine().to_cols_array() {
        hasher.write_u32(value.to_bits());
    }
}

/// A range whose ends fade: how much of the mesh is drawn changes with the distance to the eye, not only whether.
fn fades(range: &VisibilityRange) -> bool {
    range.start_margin.start != range.start_margin.end || range.end_margin.start != range.end_margin.end
}

type Caster = (
    &'static GlobalTransform,
    &'static Mesh3d,
    Option<&'static SkinnedMesh>,
    Option<&'static MeshMorphWeights>,
    Option<&'static VisibilityRange>,
    Has<ShadowMoves>,
    Option<&'static Aabb>,
);

/// What the stamps read of the world.
#[derive(bevy::ecs::system::SystemParam)]
struct Casters<'w, 's> {
    meshes: Query<'w, 's, Caster>,
    places: Query<'w, 's, &'static GlobalTransform>,
    morphs: Query<'w, 's, &'static MorphWeights>,
    versions: Res<'w, MeshVersions>,
    /// The meshes and the skins' bind poses, for how far a joint reaches ([`Casters::reaches`]).
    mesh_assets: Option<Res<'w, Assets<Mesh>>>,
    bind_poses: Option<Res<'w, Assets<SkinnedMeshInverseBindposes>>>,
}

/// A mesh as the frame before left it, for how far it moved since.
struct Was {
    /// The frame it was last in a shadow view in.
    frame: u64,
    stamp: u64,
    /// What it was apart from where it stood ([`Casters::shape`]).
    shape: u64,
    at: Affine3A,
    /// Where each joint of a skinned mesh stood.
    joints: Vec<Affine3A>,
    /// How far each of those joints reaches ([`Casters::reaches`]), one for one; empty while that cannot be told.
    reach: Vec<f32>,
    /// The bind poses the reach was measured with, and their version.
    bind_poses: Option<(AssetId<SkinnedMeshInverseBindposes>, u64)>,
}

/// How far each mesh in the shadow views moved since the frame before, worked out for a mesh once a frame. Kept only
/// while maps are held ([`ShadowCache::set_hold`]).
#[derive(Default)]
struct Travel {
    frame: u64,
    was: EntityHashMap<Was>,
    now: EntityHashMap<f32>,
    /// A list of joints to fill, kept from mesh to mesh.
    spare: Vec<Affine3A>,
    /// A list of reaches to fill, the same.
    spare_reach: Vec<f32>,
}

/// The furthest a point within `reach` of a placement's origin (in the placement's own units) is from where it was
/// under another placement: the origin's move, and what the turn and the stretch do at that distance. Never less
/// than the truth (the turn is measured by its largest possible effect), and infinite when it cannot be told.
fn moved(was: &Affine3A, now: &Affine3A, reach: f32) -> f32 {
    let turn = now.matrix3 - was.matrix3;
    let turned = (turn.x_axis.length_squared() + turn.y_axis.length_squared() + turn.z_axis.length_squared()).sqrt();
    let step = (now.translation - was.translation).length() + if turned > 0.0 { turned * reach } else { 0.0 };
    if step.is_nan() {
        f32::INFINITY
    } else {
        step
    }
}

/// The furthest any vertex of a skinned mesh went: [`moved`] for each joint that moves a vertex of it, out to that
/// joint's reach. A vertex follows several joints by weights that sum to one, so it goes no further than the one of
/// them that takes it furthest.
fn joints_moved(was: &[Affine3A], now: &[Affine3A], reach: &[f32]) -> f32 {
    was.iter().zip(now).zip(reach).filter(|(_, reach)| **reach >= 0.0).map(|((was, now), reach)| moved(was, now, *reach)).fold(0.0, f32::max)
}

impl Casters<'_, '_> {
    /// One mesh entity as a view's stamp takes it, and how far it moved since the frame before
    /// ([`ViewStamp::step`]; infinite without `travel`, which is given only while maps are held). `None` when its
    /// shadow moves by itself ([`ShadowMoves`]). `eyes` is where the picture is looked at from, for a mesh that fades
    /// with the distance; `skins` remembers a skinned mesh's pose within the frame (several views see the same
    /// body).
    fn stamp(&self, entity: Entity, eyes: u64, skins: &mut EntityHashMap<u64>, travel: Option<&mut Travel>) -> Option<(u64, f32)> {
        let mut hasher = FixedHasher.build_hasher();
        hasher.write_u64(entity.to_bits());
        let Ok((at, mesh, skin, morph, range, moves, bounds)) = self.meshes.get(entity) else {
            // In the light's list without a place or a mesh: Bevy draws nothing for it.
            return Some((hasher.finish(), 0.0));
        };
        if moves {
            return None;
        }
        place(&mut hasher, at);
        if let Some(skin) = skin {
            let pose = *skins.entry(entity).or_insert_with(|| {
                let mut pose = FixedHasher.build_hasher();
                for &joint in &skin.joints {
                    if let Ok(at) = self.places.get(joint) {
                        place(&mut pose, at);
                    }
                }
                let (bound, version) = self.bound(skin);
                bound.hash(&mut pose);
                pose.write_u64(version);
                pose.finish()
            });
            hasher.write_u64(pose);
        }
        self.shape(&mut hasher, mesh, morph, range, eyes);
        let stamp = hasher.finish();
        let Some(travel) = travel else {
            return Some((stamp, f32::INFINITY));
        };
        if let Some(step) = travel.now.get(&entity) {
            return Some((stamp, *step));
        }
        let mut shape = FixedHasher.build_hasher();
        self.shape(&mut shape, mesh, morph, range, eyes);
        let step = self.step(entity, stamp, shape.finish(), at, mesh, skin, morph.is_some(), bounds, travel);
        travel.now.insert(entity, step);
        Some((stamp, step))
    }

    /// What a mesh is apart from where it stands: its mesh asset and the asset's version, its morph weights, and the
    /// eye for a mesh that fades with the distance.
    fn shape(&self, hasher: &mut impl Hasher, mesh: &Mesh3d, morph: Option<&MeshMorphWeights>, range: Option<&VisibilityRange>, eyes: u64) {
        let id = mesh.id();
        id.hash(hasher);
        hasher.write_u64(self.versions.of.get(&id).copied().unwrap_or(0));
        match morph {
            Some(MeshMorphWeights::Value { weights }) => weights.iter().for_each(|w| hasher.write_u32(w.to_bits())),
            Some(MeshMorphWeights::Reference(of)) => {
                if let Ok(weights) = self.morphs.get(*of) {
                    weights.weights().iter().for_each(|w| hasher.write_u32(w.to_bits()));
                }
            }
            None => {}
        }
        if range.is_some_and(fades) {
            hasher.write_u64(eyes);
        }
    }

    /// The bind poses a skin is bound by, and their version ([`MeshVersions`]).
    fn bound(&self, skin: &SkinnedMesh) -> (AssetId<SkinnedMeshInverseBindposes>, u64) {
        let id = skin.inverse_bindposes.id();
        (id, self.versions.bind_poses.get(&id).copied().unwrap_or(0))
    }

    /// How far from each joint of a skinned mesh, in the joint's own units, a vertex the joint moves can be: the far
    /// corner, seen from the joint, of the box Bevy keeps around the vertices skinned to it
    /// (`Mesh::skinned_mesh_bounds`, which a glTF's skinned mesh is loaded with), [`NO_VERTEX`] for a joint that moves
    /// none. One for each of the skin's joints, in their order. `false`, and `reach` empty, when it cannot be told:
    /// the mesh or the bind poses are not loaded (or not kept in the main world), the mesh has no such boxes, or
    /// (or none of them), or they name a joint the skin has not.
    fn reaches(&self, mesh: &Mesh3d, skin: &SkinnedMesh, reach: &mut Vec<f32>) -> bool {
        reach.clear();
        let (Some(meshes), Some(bind_poses)) = (&self.mesh_assets, &self.bind_poses) else {
            return false;
        };
        let (Some(mesh), Some(bind_poses)) = (meshes.get(mesh.id()), bind_poses.get(skin.inverse_bindposes.id())) else {
            return false;
        };
        let Some(boxes) = mesh.skinned_mesh_bounds().filter(|boxes| !boxes.aabbs.is_empty()) else {
            return false;
        };
        reach.resize(skin.joints.len(), NO_VERTEX);
        for (joint, around) in boxes.iter() {
            let joint = usize::from(joint.0);
            let (Some(slot), Some(joint_from_mesh)) = (reach.get_mut(joint), bind_poses.get(joint)) else {
                reach.clear();
                return false;
            };
            let joint_from_mesh = Affine3A::from_mat4(*joint_from_mesh);
            let mut far = 0.0_f32;
            for which in 0..8_u8 {
                let side = |bit: u8| if which & bit == 0 { -1.0 } else { 1.0 };
                let corner = around.center + around.half_size * Vec3::new(side(1), side(2), side(4));
                far = far.max(joint_from_mesh.transform_point3(corner).length());
            }
            if !far.is_finite() {
                reach.clear();
                return false;
            }
            *slot = far;
        }
        true
    }

    /// How far the mesh moved since the frame before: 0 when its stamp is the same; the furthest any point of it can
    /// have gone when only its place (or its joints' places) changed, by its bounds (or, a skinned mesh, by how far
    /// each joint reaches: [`Casters::reaches`]); infinite when it was not in a shadow view the frame before, when
    /// its shape changed, when it has no bounds (a skinned mesh: no reaches) to go by, or when it is `morphed` (has
    /// morph weights: its bounds and its joints' boxes are of its vertices before the morph moved them). Remembers
    /// the mesh as it is now for the next frame.
    #[allow(clippy::too_many_arguments, reason = "one mesh's row, as `stamp` read it")]
    fn step(
        &self,
        entity: Entity,
        stamp: u64,
        shape: u64,
        at: &GlobalTransform,
        mesh: &Mesh3d,
        skin: Option<&SkinnedMesh>,
        morphed: bool,
        bounds: Option<&Aabb>,
        travel: &mut Travel,
    ) -> f32 {
        let Travel { frame, was, spare, spare_reach, .. } = travel;
        if let Some(old) = was.get_mut(&entity).filter(|old| old.stamp == stamp) {
            old.frame = *frame;
            return 0.0;
        }
        let here = at.affine();
        spare.clear();
        if let Some(skin) = skin {
            spare.extend(skin.joints.iter().filter_map(|joint| self.places.get(*joint).ok()).map(GlobalTransform::affine));
        }
        let bind_poses = skin.map(|skin| self.bound(skin));
        // A skin whose every joint has a place: one reach for one joint, or the two lists do not go together.
        let whole = skin.filter(|skin| skin.joints.len() == spare.len());
        match was.get_mut(&entity) {
            Some(old) => {
                let same = old.shape == shape && old.joints.len() == spare.len() && old.bind_poses == bind_poses;
                // The reaches are measured once for a mesh and its skin, and asked for again while they could not
                // be told (a mesh that had not loaded).
                if let Some(skin) = whole.filter(|_| !same || old.reach.len() != spare.len()) {
                    self.reaches(mesh, skin, spare_reach);
                    std::mem::swap(&mut old.reach, spare_reach);
                } else if whole.is_none() {
                    old.reach.clear();
                }
                let step = if !same || morphed {
                    f32::INFINITY
                } else if skin.is_some() {
                    if whole.is_some() && !old.reach.is_empty() && old.reach.len() == spare.len() {
                        joints_moved(&old.joints, spare, &old.reach)
                    } else {
                        f32::INFINITY
                    }
                } else {
                    bounds.map_or(f32::INFINITY, |bounds| moved(&old.at, &here, (bounds.center.abs() + bounds.half_extents).length()))
                };
                (old.frame, old.stamp, old.shape, old.at, old.bind_poses) = (*frame, stamp, shape, here, bind_poses);
                std::mem::swap(&mut old.joints, spare);
                step
            }
            None => {
                let mut reach = Vec::new();
                if let Some(skin) = whole {
                    self.reaches(mesh, skin, &mut reach);
                }
                was.insert(entity, Was { frame: *frame, stamp, shape, at: here, joints: std::mem::take(spare), reach, bind_poses });
                f32::INFINITY
            }
        }
    }
}

/// A view as a frame stamped it, mesh by mesh (kept only while the tool's `why` is on).
struct Stamped {
    light: u64,
    meshes: Vec<(Entity, u64)>,
}

/// The most entities a [`Tally`] names of each sort.
const NAMED: usize = 4;

fn note(list: &mut (usize, Vec<Entity>), entity: Entity) {
    list.0 += 1;
    if list.1.len() < NAMED {
        list.1.push(entity);
    }
}

impl Tally {
    /// Counts a frame of the view, and writes down what is not as `before` had it.
    fn frame(&mut self, before: Option<&Stamped>, now: &Stamped, moves: Option<Entity>) {
        self.frames += 1;
        self.meshes = now.meshes.len();
        self.moves = moves;
        let Some(before) = before else { return };
        let (mut moved, mut came, mut left) = ((0, Vec::new()), (0, Vec::new()), (0, Vec::new()));
        let was: EntityHashMap<u64> = before.meshes.iter().copied().collect();
        let is: EntityHashSet = now.meshes.iter().map(|mesh| mesh.0).collect();
        for &(entity, stamp) in &now.meshes {
            match was.get(&entity) {
                Some(old) if *old != stamp => note(&mut moved, entity),
                Some(_) => {}
                None => note(&mut came, entity),
            }
        }
        for &(entity, _) in &before.meshes {
            if !is.contains(&entity) {
                note(&mut left, entity);
            }
        }
        let light = before.light != now.light;
        if light || moved.0 + came.0 + left.0 > 0 || moves.is_some() {
            self.changed += 1;
            (self.light, self.moved, self.came, self.left) = (light, moved, came, left);
        }
    }
}

/// `PostUpdate`, after Bevy found what each light's shadow sees: the stamp of every shadow view (see the module's
/// text). Only lights whose shadow is on; a light out of every view keeps the list of the last frame it was seen in,
/// and has no view to draw.
#[allow(clippy::too_many_arguments, clippy::type_complexity, reason = "Bevy queries")]
fn stamp_shadow_views(
    points: Query<(Entity, &PointLight, &GlobalTransform, &CubemapVisibleEntities)>,
    spots: Query<(Entity, &SpotLight, &GlobalTransform, &VisibleMeshEntities)>,
    casters: Casters,
    unculled: Query<Entity, (With<Mesh3d>, With<NoCpuCulling>, Without<NotShadowCaster>)>,
    eyes: Query<&GlobalTransform, Or<(With<Camera>, With<ShadowLodOrigin>)>>,
    cache: Res<ShadowCache>,
    why: Res<ShadowWhy>,
    mut stamps: ResMut<ShadowStamps>,
    mut skins: Local<EntityHashMap<u64>>,
    mut before: Local<HashMap<(Entity, u32), Stamped>>,
    mut travel: Local<Travel>,
    mut about: Local<[HashMap<(Entity, u32), [u64; 3]>; 2]>,
) {
    let stamps = &mut *stamps;
    let skins = &mut *skins;
    stamps.made += 1;
    stamps.views.clear();
    skins.clear();
    // How far the meshes moved is measured only for a game that holds maps: nothing else reads it.
    let holds = cache.hold().0 > 1;
    let travel = &mut *travel;
    travel.frame += 1;
    travel.now.clear();
    if !holds {
        travel.was.clear();
    }
    let frame = travel.frame;
    let mut measure = if holds { Some(&mut *travel) } else { None };
    // What each view was about the frame before and is now: its light, what every view holds, which meshes.
    let [about_before, about_now] = &mut *about;
    about_now.clear();
    let explain = cache.0.why.load(Ordering::Relaxed);
    let mut now: HashMap<(Entity, u32), Stamped> = HashMap::default();
    let eyes = {
        let mut hasher = FixedHasher.build_hasher();
        for at in &eyes {
            place(&mut hasher, at);
        }
        hasher.finish()
    };
    // Meshes Bevy culls on the GPU are in no light's list: they are in every view's stamp.
    let mut everywhere = FixedHasher.build_hasher();
    let mut moves_everywhere = None;
    for entity in &unculled {
        match casters.stamp(entity, eyes, skins, None) {
            Some((stamp, _)) => everywhere.write_u64(stamp),
            None => moves_everywhere = Some(entity),
        }
    }
    let everywhere = everywhere.finish();
    let mut tallies = explain.then(|| why.0.lock().unwrap_or_else(|e| e.into_inner()));
    let mut view = |key: (Entity, u32), light: u64, seen: &VisibleMeshEntities| {
        let mut hasher = FixedHasher.build_hasher();
        hasher.write_u64(light);
        hasher.write_u64(everywhere);
        hasher.write_usize(seen.entities.len());
        let mut moves = moves_everywhere;
        let mut meshes = Vec::with_capacity(if explain { seen.entities.len() } else { 0 });
        let mut step = 0.0_f32;
        let mut members = FixedHasher.build_hasher();
        for &entity in &seen.entities {
            match casters.stamp(entity, eyes, skins, measure.as_deref_mut()) {
                Some((stamp, moved)) => {
                    hasher.write_u64(stamp);
                    step = step.max(moved);
                    members.write_u64(entity.to_bits());
                    if explain {
                        meshes.push((entity, stamp));
                    }
                }
                None => moves = moves.or(Some(entity)),
            }
        }
        if moves.is_none() {
            // A held map may be behind by its meshes' moves and by nothing else: with another light, other meshes
            // in the view or a change in what every view holds, the frame before says nothing of this one.
            let what = [light, everywhere, members.finish()];
            let same = about_before.get(&key) == Some(&what);
            about_now.insert(key, what);
            let step = if holds && same { step } else { f32::INFINITY };
            stamps.views.insert(key, ViewStamp { all: hasher.finish(), step });
        }
        if let Some(tallies) = &mut tallies {
            let stamped = Stamped { light: light ^ everywhere, meshes };
            tallies.entry(key).or_default().frame(before.get(&key), &stamped, moves);
            now.insert(key, stamped);
        }
    };
    for (entity, light, at, seen) in &points {
        if !light.shadow_maps_enabled {
            continue;
        }
        // A point light's views look along the world's axes from where it stands: its turn changes nothing.
        let mut hasher = FixedHasher.build_hasher();
        for value in at.translation().to_array() {
            hasher.write_u32(value.to_bits());
        }
        hasher.write_u32(light.shadow_map_near_z.to_bits());
        let light = hasher.finish();
        for (face, seen) in seen.iter().enumerate() {
            view((entity, face as u32), light, seen);
        }
    }
    for (entity, light, at, seen) in &spots {
        if !light.shadow_maps_enabled {
            continue;
        }
        let mut hasher = FixedHasher.build_hasher();
        place(&mut hasher, at);
        hasher.write_u32(light.outer_angle.to_bits());
        hasher.write_u32(light.shadow_map_near_z.to_bits());
        view((entity, 0), hasher.finish(), seen);
    }
    if let Some(tallies) = &mut tallies {
        // A view that is gone has nothing to say.
        tallies.retain(|key, _| now.contains_key(key));
    }
    *before = now;
    std::mem::swap(about_before, about_now);
    // A mesh that was in no shadow view this frame is forgotten: back in one, it is new there.
    travel.was.retain(|_, was| was.frame == frame);
}

fn extract_stamps(from: Extract<Res<ShadowStamps>>, mut to: ResMut<ShadowStamps>) {
    to.made = from.made;
    to.views.clone_from(&from.views);
}

/// What the render world remembers of one shadow view.
struct Record {
    /// The frame it was last seen in.
    seen: u64,
    /// The texture and the layer of it the view draws into.
    target: u64,
    /// The stamp its map was last drawn with; `None`: not drawn yet, or not to be trusted.
    drawn: Option<u64>,
    /// How many frames running it was drawn with that stamp.
    times: u32,
    /// How many frames running its map was held, and how far its meshes moved in them: what the map is behind by.
    held: u32,
    drift: f32,
    /// Its last draw was asked for by nothing but a move, or was of a stamp drawn before: what the GPU side has of
    /// any other change can be a frame late, so only a map drawn so may wait.
    calm: bool,
}

/// The shadow views of the frames so far, by the view Bevy keeps between frames.
#[derive(Default)]
struct Kept {
    frame: u64,
    /// The stamps' count when they were last read: the same count again means the main world made none.
    made: u64,
    /// How many of this frame's views so far changed slowly enough to wait: each one's number among them says whose
    /// turn it is.
    slow: u32,
    views: HashMap<RetainedViewEntity, Record>,
}

impl Kept {
    /// The next frame begins.
    fn next_frame(&mut self) {
        self.frame += 1;
        self.slow = 0;
    }

    /// One view of this frame, which draws into `target` and shows what `stamp` says (`None`: not known): whether the
    /// map it drew before still stands ([`Verdict::Kept`]: nothing is drawn), or why it is drawn. A map stands when the
    /// view was there the frame before with the same target, was drawn with this stamp the last two times it was drawn
    /// (what the GPU side has of a change can come a frame after the change itself: a mesh still on its way to the
    /// GPU, a material that was not ready), and this is not the frame of its refresh (one frame in `refresh`, a
    /// different one for each view).
    ///
    /// `hold` is [`ShadowCache::hold`]: with more than one frame in it, a view that changed waits
    /// ([`Verdict::Held`]: nothing is drawn, its map is of an earlier frame) when all that changed since its map was
    /// drawn is that meshes moved, by no more than the step in all. Such views take turns: of the frame's, in the
    /// order they come, each is drawn one frame in `hold.0` (so about as many are drawn in every frame), and none
    /// waits longer than that. A map waits only after a draw that nothing but a move asked for (or a draw of the
    /// same stamp again): after a draw for anything else, a new view's first among them, the next change is drawn
    /// too, as an unchanged map is drawn a second time before it is kept.
    fn judge(&mut self, key: RetainedViewEntity, target: u64, stamp: Option<ViewStamp>, refresh: u32, hold: (u32, f32)) -> Verdict {
        let frame = self.frame;
        let first = !self.views.contains_key(&key);
        let record =
            self.views.entry(key).or_insert(Record { seen: 0, target, drawn: None, times: 0, held: 0, drift: 0.0, calm: false });
        // A view that was not there the frame before, or draws somewhere else now: what its map holds is not known.
        let new = first || record.seen + 1 != frame || record.target != target;
        if new {
            record.drawn = None;
            record.target = target;
        }
        record.seen = frame;
        let slot = key.main_entity.id().to_bits().wrapping_mul(7).wrapping_add(u64::from(key.subview_index));
        let due = refresh != 0 && frame.wrapping_add(slot).is_multiple_of(u64::from(refresh));
        let all = stamp.map(|stamp| stamp.all);
        // How far the meshes moved since the frame before, when that is all that happened: the map is of a picture
        // that is known, the stamp is another, and the step is known and is something (a stamp that changed with
        // nothing moved is not understood).
        let moved = stamp
            .filter(|now| record.drawn.is_some() && record.drawn != all && now.step > 0.0 && now.step.is_finite())
            .map(|now| now.step);
        let verdict = match stamp {
            _ if new => Verdict::New,
            None => Verdict::Unstamped,
            Some(_) if record.drawn != all => {
                // Slow: only a move, after a draw that only a move asked for, and with what moved while the map
                // waited still within the step.
                let slow = hold.0 > 1 && record.calm && moved.is_some_and(|step| record.drift + step <= hold.1);
                let mut turn = false;
                if slow {
                    turn = frame.wrapping_add(u64::from(self.slow)).is_multiple_of(u64::from(hold.0));
                    self.slow += 1;
                }
                if slow && !turn && record.held + 1 < hold.0 {
                    Verdict::Held
                } else {
                    Verdict::Changed
                }
            }
            Some(_) if record.times < 2 => Verdict::Settling,
            Some(_) if due => Verdict::Refresh,
            Some(_) => Verdict::Kept,
        };
        match verdict {
            Verdict::Held => {
                record.held += 1;
                record.drift += moved.unwrap_or(0.0);
            }
            // The map is of this very stamp: behind by nothing.
            Verdict::Kept => (record.held, record.drift) = (0, 0.0),
            _ => {
                record.times = if all.is_some() && record.drawn == all { record.times.saturating_add(1) } else { 1 };
                record.drawn = all;
                (record.held, record.drift) = (0, 0.0);
                record.calm = match verdict {
                    Verdict::Changed => moved.is_some(),
                    Verdict::Settling | Verdict::Refresh => true,
                    _ => false,
                };
            }
        }
        verdict
    }

    /// The views that were not in this frame are forgotten.
    fn forget_the_gone(&mut self) {
        let frame = self.frame;
        self.views.retain(|_, record| record.seen == frame);
    }
}

/// The texture a shadow view draws into and its layer there, as a number that is the same only for the same map.
/// A point light's layer is in the pass's name (the light's index and the face); a spot's is the light's index after
/// the directional cascades (`base`), so both are in.
fn target_of(shadow: &ShadowView, base: u32) -> u64 {
    let mut hasher = FixedHasher.build_hasher();
    shadow.depth_attachment.depth_stencil_views.attachment_view().texture().hash(&mut hasher);
    shadow.pass_name.hash(&mut hasher);
    hasher.write_u32(base);
    hasher.finish()
}

/// The render world, after Bevy made the frame's shadow views: a view whose map still stands runs nothing this frame.
fn keep_unchanged_shadow_maps(
    cache: Res<ShadowCache>,
    stamps: Res<ShadowStamps>,
    pipelines: Res<PipelineCache>,
    mut views: Query<(&ShadowView, &ExtractedView, &LightEntity, Has<OcclusionCulling>, &mut RootNonCameraView)>,
    mut kept: Local<Kept>,
    mut report: Local<Vec<ViewDrawn>>,
) {
    let kept = &mut *kept;
    kept.next_frame();
    // Nothing is kept while the cache is off, when the main world made no stamps since the last frame, or while a
    // pipeline compiles (its meshes are left out of the pass they would be in).
    let distrust = if !cache.on() {
        Some("the cache is off")
    } else if stamps.made == kept.made {
        Some("the main world made no stamps for this frame")
    } else if pipelines.waiting_pipelines().next().is_some() {
        Some("a render pipeline is being compiled")
    } else {
        None
    };
    kept.made = stamps.made;
    let (refresh, hold) = (cache.refresh(), cache.hold());
    // Spot maps are layers of the directional lights' texture, after the cascades: how many cascades there are is the
    // texture's layers less the spots.
    let spots = views.iter().filter(|(_, _, light, ..)| matches!(light, LightEntity::Spot { .. })).count() as u32;
    let (core, idle) = (Core3d.intern(), ShadowMapKept.intern());
    let lean = if cache.lean() { ShadowMapDrawn.intern() } else { core };
    report.clear();
    for (shadow, view, light, culls, mut root) in &mut views {
        let base = match light {
            // The cascades follow the camera.
            LightEntity::Directional { .. } => continue,
            LightEntity::Point { .. } => 0,
            LightEntity::Spot { .. } => {
                shadow.depth_attachment.depth_stencil_views.attachment_view().texture().depth_or_array_layers().saturating_sub(spots)
            }
        };
        let retained = view.retained_view_entity;
        let key = (retained.main_entity.id(), retained.subview_index);
        let stamp = stamps.views.get(&key).copied().filter(|_| distrust.is_none());
        let verdict = kept.judge(retained, target_of(shadow, base), stamp, refresh, hold);
        let want = match verdict {
            Verdict::Kept | Verdict::Held => idle,
            _ if culls => core,
            _ => lean,
        };
        if root.0 != want {
            root.0 = want;
        }
        report.push(ViewDrawn { key, spot: matches!(light, LightEntity::Spot { .. }), verdict });
    }
    kept.forget_the_gone();
    let mut drawn = cache.0.drawn.lock().unwrap_or_else(|e| e.into_inner());
    drawn.since.0 += 1;
    drawn.since.1 += report.len() as u64;
    drawn.since.2 += report.iter().filter(|v| v.verdict.draws()).count() as u64;
    drawn.distrust = distrust;
    drawn.views.clone_from(&report);
}

/// The shadow map cache: what it did, why a map was drawn again, and its switch.
#[derive(Deserialize, JsonSchema)]
pub struct ShadowCacheArgs {
    /// Keep unchanged shadow maps (`true`, the default) or draw every shadow view every frame (`false`). Omitted: only
    /// report.
    pub on: Option<bool>,
    /// Frames between two draws of an unchanged map (30 by default); 0: never drawn again. Omitted: unchanged.
    pub refresh: Option<u32>,
    /// A drawn view runs only the systems that make a shadow map (`true`, the default) or the whole `Core3d` schedule
    /// (`false`). Omitted: unchanged.
    pub lean: Option<bool>,
    /// `true`: from now on the game notes which meshes change each view's picture, and every call lists the views with
    /// what changed them since the call before. `false` stops it. Omitted: unchanged.
    pub why: Option<bool>,
    /// A map whose view changes slowly waits for its turn: it is drawn one frame in this many (2: every other frame)
    /// and stands in between, a frame late. 1 (the default): every changed map is drawn every frame. Omitted:
    /// unchanged.
    pub hold: Option<u32>,
    /// What slowly is, for `hold`: how far (metres) a mesh in the view may have moved since its map was drawn (0.01 by
    /// default). Omitted: unchanged.
    pub step: Option<f32>,
}

/// A point light's views, in Bevy's order.
const FACES: [&str; 6] = ["+x", "-x", "+y", "-y", "+z", "-z"];

/// An entity for a person to find: its own name or the nearest named parent's, and the nearest id.
fn who(world: &World, entity: Entity) -> String {
    let (mut name, mut id, mut at) = (None, None, Some(entity));
    while let Some(here) = at {
        let Ok(found) = world.get_entity(here) else { break };
        name = name.or_else(|| found.get::<Name>().map(|n| n.as_str().to_owned()));
        id = id.or_else(|| found.get::<AiId>().map(ToString::to_string));
        if name.is_some() && id.is_some() {
            break;
        }
        at = found.get::<ChildOf>().map(ChildOf::parent);
    }
    match (name, id) {
        (Some(name), Some(id)) => format!("`{name}` ({id})"),
        (Some(name), None) => format!("`{name}`"),
        (None, Some(id)) => format!("a mesh of {id}"),
        (None, None) => format!("{entity}"),
    }
}

fn some_of(world: &World, what: &str, list: &(usize, Vec<Entity>)) -> Option<String> {
    let (count, first) = list;
    if *count == 0 {
        return None;
    }
    let names: Vec<String> = first.iter().map(|e| who(world, *e)).collect();
    let more = if *count > first.len() { format!(" and {} more", count - first.len()) } else { String::new() };
    Some(format!("{count} {what}: {}{more}", names.join(", ")))
}

fn shadow_cache(In(call): In<Call<ShadowCacheArgs>>, world: &World) -> ToolResult {
    let cache = world.resource::<ShadowCache>();
    if let Some(on) = call.args.on {
        cache.set_on(on);
    }
    if let Some(refresh) = call.args.refresh {
        cache.set_refresh(refresh);
    }
    if let Some(lean) = call.args.lean {
        cache.set_lean(lean);
    }
    if call.args.hold.is_some() || call.args.step.is_some() {
        let (frames, step) = cache.hold();
        cache.set_hold(call.args.hold.unwrap_or(frames), call.args.step.unwrap_or(step));
    }
    if let Some(why) = call.args.why {
        cache.0.why.store(why, Ordering::Relaxed);
        if !why {
            world.resource::<ShadowWhy>().0.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }
    let explain = cache.0.why.load(Ordering::Relaxed);
    let (views, distrust, since) = {
        let mut drawn = cache.0.drawn.lock().unwrap_or_else(|e| e.into_inner());
        (drawn.views.clone(), drawn.distrust, std::mem::take(&mut drawn.since))
    };
    let refresh = match cache.refresh() {
        0 => "an unchanged map is never drawn again".to_owned(),
        frames => format!("an unchanged map is drawn again every {frames} frames"),
    };
    let count = |verdict: Verdict| views.iter().filter(|v| v.verdict == verdict).count();
    let (kept, held) = (count(Verdict::Kept), count(Verdict::Held));
    let mut out = format!(
        "shadow cache: {} · {} point and spot shadow views in the last frame, {} drawn, {kept} kept ({refresh})",
        if cache.on() { "on" } else { "off" },
        views.len(),
        views.len() - kept - held,
    );
    let (frames, step) = cache.hold();
    if frames > 1 {
        out += &format!(
            "\n  held: {held} wait for their turn (a map whose meshes moved less than {step} m since it was drawn is drawn one frame in {frames})"
        );
    }
    let reasons: Vec<String> = [
        (Verdict::Changed, "changed"),
        (Verdict::Settling, "drawn the second time after a change"),
        (Verdict::Refresh, "refreshed"),
        (Verdict::New, "new"),
        (Verdict::Unstamped, "without a stamp"),
    ]
    .into_iter()
    .filter_map(|(verdict, text)| Some(count(verdict)).filter(|n| *n > 0).map(|n| format!("{n} {text}")))
    .collect();
    if !reasons.is_empty() {
        out += &format!("\n  drawn: {}", reasons.join(", "));
    }
    if !cache.lean() {
        out += "\n  a drawn view runs the whole `Core3d` schedule (`lean=false`)";
    }
    if let Some(distrust) = distrust.filter(|_| cache.on()) {
        out += &format!("\n  nothing is kept: {distrust}");
    }
    let (frames, all, drawn) = since;
    if frames > 0 {
        out += &format!(
            "\n  since the last call: {frames} frames, {:.1} views a frame, {:.2} drawn a frame ({:.0} % kept)",
            all as f64 / frames as f64,
            drawn as f64 / frames as f64,
            if all > 0 { 100.0 * (all - drawn) as f64 / all as f64 } else { 0.0 },
        );
    }
    if !explain {
        out += "\n  `why=true` lists the views and what changes them";
        return Ok(out);
    }
    let tallies = std::mem::take(&mut *world.resource::<ShadowWhy>().0.lock().unwrap_or_else(|e| e.into_inner()));
    let mut lines: Vec<(String, String)> = views
        .iter()
        .map(|view| {
            let light = world.get::<crate::render::LightPicture>(view.key.0).map_or(view.key.0, |picture| picture.owner);
            let face = match view.spot {
                true => "spot".to_owned(),
                false => format!("point, face {}", FACES.get(view.key.1 as usize).copied().unwrap_or("?")),
            };
            let name = format!("{} ({face})", who(world, light));
            let now = match view.verdict {
                Verdict::Kept => "kept",
                Verdict::New => "drawn (new)",
                Verdict::Unstamped => "drawn (no stamp)",
                Verdict::Changed => "drawn (changed)",
                Verdict::Settling => "drawn (the second time after a change)",
                Verdict::Refresh => "drawn (its refresh)",
                Verdict::Held => "held (changes slowly: drawn on its turn)",
            };
            let told = match tallies.get(&view.key) {
                None => "nothing noted yet".to_owned(),
                Some(tally) => {
                    let mut parts = vec![format!("{} meshes, changed in {} of {} frames", tally.meshes, tally.changed, tally.frames)];
                    if let Some(entity) = tally.moves {
                        parts.push(format!("{} has `ShadowMoves`", who(world, entity)));
                    }
                    if tally.light {
                        parts.push("the light moved".to_owned());
                    }
                    parts.extend(some_of(world, "changed", &tally.moved));
                    parts.extend(some_of(world, "came in", &tally.came));
                    parts.extend(some_of(world, "left", &tally.left));
                    parts.join("; ")
                }
            };
            (name, format!("{now} · {told}"))
        })
        .collect();
    lines.sort();
    for (name, told) in lines {
        out += &format!("\n  {name}: {told}");
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use bevy::ecs::system::RunSystemOnce;
    use bevy::render::sync_world::MainEntity;

    use super::*;

    fn world() -> World {
        let mut world = World::new();
        world.init_resource::<ShadowStamps>();
        world.init_resource::<MeshVersions>();
        world.init_resource::<ShadowCache>();
        world.init_resource::<ShadowWhy>();
        world.init_resource::<Messages<AssetEvent<Mesh>>>();
        world.init_resource::<Assets<Mesh>>();
        world.init_resource::<Assets<SkinnedMeshInverseBindposes>>();
        world.init_resource::<Messages<AssetEvent<SkinnedMeshInverseBindposes>>>();
        world
    }

    fn mesh(world: &mut World, at: Vec3) -> Entity {
        world.spawn((GlobalTransform::from_translation(at), Mesh3d(Handle::default()))).id()
    }

    fn spot(world: &mut World, sees: &[Entity]) -> Entity {
        world.spawn((SpotLight { shadow_maps_enabled: true, ..default() }, GlobalTransform::IDENTITY, VisibleMeshEntities { entities: sees.to_vec() })).id()
    }

    fn stamp(world: &mut World, light: Entity, face: u32) -> Option<u64> {
        // The same system every time: it remembers the frame before.
        world.run_system_cached(stamp_shadow_views).unwrap();
        world.resource::<ShadowStamps>().views.get(&(light, face)).map(|stamp| stamp.all)
    }

    /// The view's stamp after one more frame, and how far the frame says its meshes moved.
    fn step(world: &mut World, light: Entity, face: u32) -> (u64, f32) {
        world.run_system_cached(stamp_shadow_views).unwrap();
        let stamp = world.resource::<ShadowStamps>().views[&(light, face)];
        (stamp.all, stamp.step)
    }

    fn bounded(world: &mut World, at: Vec3, half: f32) -> Entity {
        let entity = mesh(world, at);
        world.entity_mut(entity).insert(Aabb { center: Vec3A::ZERO, half_extents: Vec3A::splat(half) });
        entity
    }

    fn move_to(world: &mut World, entity: Entity, at: Vec3) {
        *world.get_mut::<GlobalTransform>(entity).unwrap() = GlobalTransform::from_translation(at);
    }

    #[test]
    fn a_views_stamp_changes_with_what_the_view_shows_and_with_nothing_else() {
        let mut world = world();
        let (seen, elsewhere) = (mesh(&mut world, Vec3::X), mesh(&mut world, Vec3::Y));
        let light = spot(&mut world, &[seen]);
        let first = stamp(&mut world, light, 0).expect("a light whose shadow is on has a stamp");
        assert_eq!(stamp(&mut world, light, 0), Some(first), "nothing moved: the same stamp");
        assert_eq!(world.resource::<ShadowStamps>().made, 2, "and the stamps were made again");

        move_to(&mut world, elsewhere, Vec3::Z);
        assert_eq!(stamp(&mut world, light, 0), Some(first), "a mesh the light does not see moved");

        move_to(&mut world, seen, Vec3::new(1.0, 0.0, 0.5));
        let moved = stamp(&mut world, light, 0).unwrap();
        assert_ne!(moved, first, "a mesh it sees moved");

        world.get_mut::<VisibleMeshEntities>(light).unwrap().entities.push(elsewhere);
        let more = stamp(&mut world, light, 0).unwrap();
        assert_ne!(more, moved, "it sees one mesh more");

        // The mesh asset changed under the same handle.
        let id = world.get::<Mesh3d>(seen).unwrap().id();
        world.write_message(AssetEvent::Modified { id });
        world.run_system_once(count_mesh_changes).unwrap();
        let cut = stamp(&mut world, light, 0).unwrap();
        assert_ne!(cut, more, "the mesh itself changed");

        move_to(&mut world, light, Vec3::new(0.0, 3.0, 0.0));
        assert_ne!(stamp(&mut world, light, 0).unwrap(), cut, "the light moved");

        world.get_mut::<SpotLight>(light).unwrap().shadow_maps_enabled = false;
        assert_eq!(stamp(&mut world, light, 0), None, "a light without a shadow has no view to stamp");
    }

    #[test]
    fn a_skinned_mesh_is_stamped_by_its_joints() {
        let mut world = world();
        let joint = world.spawn(GlobalTransform::IDENTITY).id();
        let body = mesh(&mut world, Vec3::X);
        world.entity_mut(body).insert(SkinnedMesh { inverse_bindposes: Handle::default(), joints: vec![joint] });
        let light = spot(&mut world, &[body]);
        let still = stamp(&mut world, light, 0).unwrap();
        assert_eq!(stamp(&mut world, light, 0), Some(still), "a body that holds its pose");
        move_to(&mut world, joint, Vec3::new(0.0, 0.1, 0.0));
        assert_ne!(stamp(&mut world, light, 0), Some(still), "a joint moved: the body's shadow did");
    }

    #[test]
    fn a_mesh_whose_shadow_moves_by_itself_leaves_its_views_without_a_stamp() {
        let mut world = world();
        let (flag, wall) = (mesh(&mut world, Vec3::X), mesh(&mut world, Vec3::Y));
        world.entity_mut(flag).insert(ShadowMoves);
        let (sees_it, sees_the_wall) = (spot(&mut world, &[flag, wall]), spot(&mut world, &[wall]));
        assert_eq!(stamp(&mut world, sees_it, 0), None, "drawn every frame");
        assert!(stamp(&mut world, sees_the_wall, 0).is_some(), "a view it is not in is stamped as ever");
    }

    #[test]
    fn a_point_light_has_a_stamp_for_each_face_and_its_turn_changes_none() {
        let mut world = world();
        let seen = mesh(&mut world, Vec3::X);
        let mut sees = CubemapVisibleEntities::default();
        sees.get_mut(2).entities.push(seen);
        let light = world.spawn((PointLight { shadow_maps_enabled: true, ..default() }, GlobalTransform::IDENTITY, sees)).id();
        let faces: Vec<u64> = (0..6).map(|face| stamp(&mut world, light, face).unwrap()).collect();
        assert_ne!(faces[2], faces[0], "the face that sees the mesh");
        *world.get_mut::<GlobalTransform>(light).unwrap() = GlobalTransform::from(Transform::from_rotation(Quat::from_rotation_y(1.0)));
        assert_eq!((0..6).map(|face| stamp(&mut world, light, face).unwrap()).collect::<Vec<_>>(), faces, "the cube looks along the world's axes");
        move_to(&mut world, seen, Vec3::new(2.0, 0.0, 0.0));
        let after: Vec<u64> = (0..6).map(|face| stamp(&mut world, light, face).unwrap()).collect();
        assert_ne!(after[2], faces[2]);
        assert_eq!(after[0], faces[0], "a face that does not see the mesh keeps its stamp");
    }

    #[test]
    fn a_mesh_that_fades_with_the_distance_is_stamped_with_the_eye() {
        let mut world = world();
        let (fading, cut) = (mesh(&mut world, Vec3::X), mesh(&mut world, Vec3::Y));
        world.entity_mut(fading).insert(VisibilityRange { start_margin: 0.0..0.0, end_margin: 20.0..30.0, use_aabb: false });
        world.entity_mut(cut).insert(VisibilityRange { start_margin: 0.0..0.0, end_margin: 30.0..30.0, use_aabb: false });
        let (sees_fading, sees_cut) = (spot(&mut world, &[fading]), spot(&mut world, &[cut]));
        let eye = world.spawn((Camera::default(), GlobalTransform::IDENTITY)).id();
        let (a, b) = (stamp(&mut world, sees_fading, 0).unwrap(), stamp(&mut world, sees_cut, 0).unwrap());
        move_to(&mut world, eye, Vec3::new(0.0, 0.0, 5.0));
        assert_ne!(stamp(&mut world, sees_fading, 0), Some(a), "how much of it is drawn follows the eye");
        assert_eq!(stamp(&mut world, sees_cut, 0), Some(b), "a range with hard ends is in the light's list or out of it");
    }

    fn view(light: u32, face: u32) -> RetainedViewEntity {
        RetainedViewEntity::new(MainEntity::from(Entity::from_raw_u32(light).unwrap()), None, face)
    }

    /// A frame with one view in it: whether its map was kept.
    fn frame(kept: &mut Kept, key: RetainedViewEntity, target: u64, stamp: Option<u64>, refresh: u32) -> bool {
        judged(kept, key, target, stamp, refresh) == Verdict::Kept
    }

    /// No map waits for a turn: every changed one is drawn, as a game that never asked has it.
    const NO_HOLD: (u32, f32) = (1, HOLD_STEP);

    /// A stamp of a frame in which nobody measured how far the meshes moved.
    fn unmeasured(all: u64) -> ViewStamp {
        ViewStamp { all, step: f32::INFINITY }
    }

    fn judged(kept: &mut Kept, key: RetainedViewEntity, target: u64, stamp: Option<u64>, refresh: u32) -> Verdict {
        kept.next_frame();
        let verdict = kept.judge(key, target, stamp.map(unmeasured), refresh, NO_HOLD);
        kept.forget_the_gone();
        verdict
    }

    /// A frame of several views, each with its stamp and how far its meshes moved, with maps held as `hold` says.
    fn held_frame(kept: &mut Kept, views: &[(RetainedViewEntity, u64, f32)], hold: (u32, f32)) -> Vec<Verdict> {
        kept.next_frame();
        let verdicts = views.iter().map(|&(key, all, step)| kept.judge(key, 1, Some(ViewStamp { all, step }), 0, hold)).collect();
        kept.forget_the_gone();
        verdicts
    }

    #[test]
    fn a_map_is_kept_after_two_draws_with_the_same_stamp_and_drawn_again_when_the_stamp_changes() {
        let (mut kept, key) = (Kept::default(), view(7, 0));
        assert!(!frame(&mut kept, key, 1, Some(10), 0), "a new view is drawn");
        assert!(!frame(&mut kept, key, 1, Some(10), 0), "and once more: the GPU side may be a frame behind the stamp");
        assert!(frame(&mut kept, key, 1, Some(10), 0), "then its map stands");
        assert!(frame(&mut kept, key, 1, Some(10), 0));
        assert!(!frame(&mut kept, key, 1, Some(11), 0), "something in it moved");
        assert!(!frame(&mut kept, key, 1, Some(11), 0));
        assert!(frame(&mut kept, key, 1, Some(11), 0), "and came to rest");
        assert!(!frame(&mut kept, key, 1, None, 0), "a view without a stamp is always drawn");
        assert!(!frame(&mut kept, key, 1, None, 0));
        assert!(!frame(&mut kept, key, 1, None, 0));
    }

    #[test]
    fn a_map_is_not_kept_across_another_target_or_a_frame_the_view_was_not_in() {
        let (mut kept, key, other) = (Kept::default(), view(7, 0), view(8, 0));
        for _ in 0..3 {
            frame(&mut kept, key, 1, Some(10), 0);
        }
        assert!(frame(&mut kept, key, 1, Some(10), 0));
        assert!(!frame(&mut kept, key, 2, Some(10), 0), "another layer or texture: nothing is known of what it holds");
        assert!(!frame(&mut kept, key, 2, Some(10), 0));
        assert!(frame(&mut kept, key, 2, Some(10), 0));
        // A frame without the view (its light left the picture), then it is back in the same place.
        assert!(!frame(&mut kept, other, 3, Some(1), 0));
        assert!(!kept.views.contains_key(&key), "a view that is gone is forgotten");
        assert!(!frame(&mut kept, key, 2, Some(10), 0), "another view may have drawn into its layer meanwhile");
    }

    #[test]
    fn an_unchanged_map_is_drawn_again_once_in_the_refresh_and_each_view_on_its_own_frame() {
        let refresh = 8;
        let mut kept = Kept::default();
        let keys = [view(7, 0), view(7, 1), view(8, 0)];
        let mut drawn_at: Vec<Vec<u64>> = vec![Vec::new(); keys.len()];
        for _ in 0..(3 + 4 * u64::from(refresh)) {
            kept.next_frame();
            for (index, key) in keys.iter().enumerate() {
                if kept.judge(*key, 1, Some(unmeasured(10)), refresh, NO_HOLD) == Verdict::Refresh {
                    drawn_at[index].push(kept.frame);
                }
            }
            kept.forget_the_gone();
        }
        for frames in &drawn_at {
            assert_eq!(frames.len(), 4, "once in every {refresh} frames: {frames:?}");
            assert!(frames.windows(2).all(|pair| pair[1] - pair[0] == u64::from(refresh)), "{frames:?}");
        }
        assert_ne!(drawn_at[0][0], drawn_at[1][0], "two faces of a light are not refreshed in the same frame");
        assert_ne!(drawn_at[0][0], drawn_at[2][0], "nor two lights");
    }

    #[test]
    fn a_drawn_map_says_why_it_was_drawn() {
        let (mut kept, key) = (Kept::default(), view(7, 0));
        assert_eq!(judged(&mut kept, key, 1, Some(10), 0), Verdict::New);
        assert_eq!(judged(&mut kept, key, 1, Some(10), 0), Verdict::Settling);
        assert_eq!(judged(&mut kept, key, 1, Some(10), 0), Verdict::Kept);
        assert_eq!(judged(&mut kept, key, 1, Some(11), 0), Verdict::Changed);
        assert_eq!(judged(&mut kept, key, 1, None, 0), Verdict::Unstamped);
        assert_eq!(judged(&mut kept, key, 2, Some(11), 0), Verdict::New, "another target");
    }

    #[test]
    fn maps_are_held_only_for_a_game_that_asks() {
        let cache = ShadowCache::default();
        assert_eq!(cache.hold(), (1, HOLD_STEP));
        cache.set_hold(2, 0.02);
        assert_eq!(cache.hold(), (2, 0.02));
        cache.set_hold(0, -1.0);
        assert_eq!(cache.hold(), (1, 0.0), "no frames is every frame, and a step is not less than none");
    }

    #[test]
    fn a_view_says_how_far_its_meshes_moved_while_maps_are_held_and_when_moving_is_all_that_happened() {
        let mut world = world();
        let (body, wall) = (bounded(&mut world, Vec3::X, 0.5), bounded(&mut world, Vec3::Y, 0.5));
        let light = spot(&mut world, &[body, wall]);
        step(&mut world, light, 0);
        move_to(&mut world, body, Vec3::new(1.004, 0.0, 0.0));
        assert_eq!(step(&mut world, light, 0).1, f32::INFINITY, "nobody holds maps: nothing is measured");

        world.resource::<ShadowCache>().set_hold(2, HOLD_STEP);
        assert_eq!(step(&mut world, light, 0).1, f32::INFINITY, "the first frame of it has no frame before");
        let (still, none) = step(&mut world, light, 0);
        assert_eq!(none, 0.0, "nothing moved");
        move_to(&mut world, body, Vec3::new(1.008, 0.0, 0.0));
        let (after, went) = step(&mut world, light, 0);
        assert_ne!(after, still);
        assert!((went - 0.004).abs() < 1e-5, "the body went 4 mm: {went}");

        // A turn where it stands moves its far corner: no less than the angle times how far the corner is.
        let turned = Transform::from_translation(Vec3::new(1.008, 0.0, 0.0)).with_rotation(Quat::from_rotation_y(0.01));
        *world.get_mut::<GlobalTransform>(body).unwrap() = GlobalTransform::from(turned);
        let swung = step(&mut world, light, 0).1;
        let corner = Vec3::splat(0.5).length();
        assert!((0.0099 * corner..0.02).contains(&swung), "{swung}");

        let bare = mesh(&mut world, Vec3::Z);
        world.get_mut::<VisibleMeshEntities>(light).unwrap().entities.push(bare);
        assert_eq!(step(&mut world, light, 0).1, f32::INFINITY, "another mesh in the view: the frame before says nothing of it");
        assert_eq!(step(&mut world, light, 0).1, 0.0);
        move_to(&mut world, bare, Vec3::new(0.0, 0.0, 1.001));
        assert_eq!(step(&mut world, light, 0).1, f32::INFINITY, "a mesh without bounds: how far its points went is not known");

        assert_eq!(step(&mut world, light, 0).1, 0.0);
        move_to(&mut world, light, Vec3::new(0.0, 3.0, 0.0));
        assert_eq!(step(&mut world, light, 0).1, f32::INFINITY, "the light moved");

        assert_eq!(step(&mut world, light, 0).1, 0.0);
        let id = world.get::<Mesh3d>(body).unwrap().id();
        world.write_message(AssetEvent::Modified { id });
        world.run_system_once(count_mesh_changes).unwrap();
        assert_eq!(step(&mut world, light, 0).1, f32::INFINITY, "the mesh itself changed");
    }

    /// A mesh of `points`, each a vertex (in the mesh's own space) and the one joint it follows, with the boxes Bevy
    /// keeps around each joint's vertices when `boxes`.
    fn skin_mesh(points: &[(Vec3, u16)], boxes: bool) -> Mesh {
        use bevy::mesh::{PrimitiveTopology, VertexAttributeValues};
        let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, bevy::asset::RenderAssetUsages::default());
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, points.iter().map(|(at, _)| at.to_array()).collect::<Vec<_>>());
        let follows = points.iter().map(|(_, joint)| [*joint, 0, 0, 0]).collect();
        mesh.insert_attribute(Mesh::ATTRIBUTE_JOINT_INDEX, VertexAttributeValues::Uint16x4(follows));
        mesh.insert_attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT, points.iter().map(|_| [1.0_f32, 0.0, 0.0, 0.0]).collect::<Vec<_>>());
        if boxes {
            mesh.generate_skinned_mesh_bounds().unwrap();
        }
        mesh
    }

    /// A joint standing at `rest`.
    fn joint(world: &mut World, rest: Transform) -> Entity {
        world.spawn(GlobalTransform::from(rest)).id()
    }

    /// A skinned body of `mesh` on `joints`, bound as the joints stand now.
    fn skinned(world: &mut World, mesh: Mesh, joints: &[Entity]) -> Entity {
        let poses: Vec<Mat4> = joints.iter().map(|joint| world.get::<GlobalTransform>(*joint).unwrap().to_matrix().inverse()).collect();
        let mesh = world.resource_mut::<Assets<Mesh>>().add(mesh);
        let inverse_bindposes = world.resource_mut::<Assets<SkinnedMeshInverseBindposes>>().add(SkinnedMeshInverseBindposes::from(poses));
        world.spawn((GlobalTransform::IDENTITY, Mesh3d(mesh), SkinnedMesh { inverse_bindposes, joints: joints.to_vec() })).id()
    }

    /// How far the last frame stamped says the view's meshes moved (`step` is one frame more).
    fn went(world: &World, light: Entity) -> f32 {
        world.resource::<ShadowStamps>().views[&(light, 0)].step
    }

    fn turn(world: &mut World, joint: Entity, rest: Transform, by: f32) {
        *world.get_mut::<GlobalTransform>(joint).unwrap() = GlobalTransform::from(rest.with_rotation(Quat::from_rotation_z(by)));
    }

    #[test]
    fn a_skinned_mesh_moved_as_far_as_its_joints_took_their_vertices() {
        let mut world = world();
        world.resource::<ShadowCache>().set_hold(2, HOLD_STEP);
        let (hip_rest, hand_rest) = (Transform::IDENTITY, Transform::from_translation(Vec3::Y));
        let (hip, hand, tail) = (joint(&mut world, hip_rest), joint(&mut world, hand_rest), joint(&mut world, Transform::from_translation(Vec3::Z)));
        // The hip's vertex is 20 cm from it, the hand's 10 cm; nothing follows the tail.
        let body = skinned(&mut world, skin_mesh(&[(Vec3::new(0.2, 0.0, 0.0), 0), (Vec3::new(0.0, 1.1, 0.0), 1)], true), &[hip, hand, tail]);
        let light = spot(&mut world, &[body]);
        step(&mut world, light, 0);
        let (held, none) = step(&mut world, light, 0);
        assert_eq!(none, 0.0, "a body that holds its pose");
        move_to(&mut world, hand, Vec3::new(0.0, 1.003, 0.0));
        let reached = step(&mut world, light, 0).1;
        assert!((reached - 0.003).abs() < 1e-5, "the hand went 3 mm: {reached}");

        // A joint that turns where it stands moves what follows it: no less than the angle times how far that is,
        // and (a turn's measure is the root of two of its angle) not twice as much.
        turn(&mut world, hip, hip_rest, 0.01);
        let turned = step(&mut world, light, 0).1;
        assert!((0.0099 * 0.2..0.02 * 0.2).contains(&turned), "{turned}");
        turn(&mut world, hand, hand_rest.with_translation(Vec3::new(0.0, 1.003, 0.0)), 0.01);
        let wrist = step(&mut world, light, 0).1;
        assert!((0.0099 * 0.1..0.02 * 0.1).contains(&wrist), "half the reach, half the way: {wrist}");

        // A joint nothing follows: the pose is another, and no vertex went anywhere.
        let before = step(&mut world, light, 0).0;
        move_to(&mut world, tail, Vec3::new(0.0, 0.0, 2.0));
        let (after, went) = step(&mut world, light, 0);
        assert_ne!(after, before);
        assert_ne!(after, held);
        assert_eq!(went, 0.0, "the tail moves no vertex");

        world.get_mut::<SkinnedMesh>(body).unwrap().joints.pop();
        assert_eq!(step(&mut world, light, 0).1, f32::INFINITY, "another set of joints: not the body the frame before had");
        assert_eq!(step(&mut world, light, 0).1, 0.0);
        // A joint that is nowhere is not in the pose (the stamp is the same); while there is one, which reach is
        // whose joint's is not known.
        world.entity_mut(tail).despawn();
        world.get_mut::<SkinnedMesh>(body).unwrap().joints.insert(0, tail);
        assert_eq!(step(&mut world, light, 0).1, 0.0);
        turn(&mut world, hip, hip_rest, 0.0101);
        assert_eq!(step(&mut world, light, 0).1, f32::INFINITY, "a joint that is nowhere");
    }

    #[test]
    fn a_skinned_mesh_reaches_as_far_as_its_own_vertices_whatever_its_size_and_its_rigs_units() {
        let mut world = world();
        world.resource::<ShadowCache>().set_hold(2, HOLD_STEP);
        // A body whose flesh hangs six metres from the joint that turns it, and the 20 cm one on a rig made in
        // centimetres: a joint a hundred times smaller, for which its vertex is 20 of its units away.
        let small_rest = Transform::from_scale(Vec3::splat(0.01));
        let (trunk, small) = (joint(&mut world, Transform::IDENTITY), joint(&mut world, small_rest));
        let big = skinned(&mut world, skin_mesh(&[(Vec3::new(6.0, 0.0, 0.0), 0), (Vec3::new(0.0, -1.0, 2.0), 0)], true), &[trunk]);
        let made_small = skinned(&mut world, skin_mesh(&[(Vec3::new(0.2, 0.0, 0.0), 0)], true), &[small]);
        let (on_big, on_small) = (spot(&mut world, &[big]), spot(&mut world, &[made_small]));
        step(&mut world, on_big, 0);
        step(&mut world, on_big, 0);

        turn(&mut world, trunk, Transform::IDENTITY, 0.001);
        let far = step(&mut world, on_big, 0).1;
        assert!((0.00099 * 6.0..0.002 * 6.0).contains(&far), "a thousandth of a turn six metres out: {far}");
        assert_eq!(went(&world, on_small), 0.0, "the other body stood");
        turn(&mut world, trunk, Transform::IDENTITY, 0.011);
        let swung = step(&mut world, on_big, 0).1;
        assert!(swung > 6.0 * HOLD_STEP, "a hundredth of a turn of it is six centimetres, not half of one: {swung}");

        turn(&mut world, small, small_rest, 0.01);
        let turned = step(&mut world, on_small, 0).1;
        assert!((0.0099 * 0.2..0.02 * 0.2).contains(&turned), "20 cm in the world, whatever the joint's units: {turned}");
    }

    #[test]
    fn a_skinned_mesh_whose_reach_cannot_be_told_is_not_measured() {
        let mut world = world();
        world.resource::<ShadowCache>().set_hold(2, HOLD_STEP);
        let hip = joint(&mut world, Transform::IDENTITY);
        let points = [(Vec3::new(0.2, 0.0, 0.0), 0)];

        // No boxes around its joints' vertices.
        let bare = skinned(&mut world, skin_mesh(&points, false), &[hip]);
        // A vertex that follows a joint the skin has not.
        let astray = skinned(&mut world, skin_mesh(&[(Vec3::X, 3)], true), &[hip]);
        // A mesh that has not loaded, and bind poses that have not.
        let unloaded = skinned(&mut world, skin_mesh(&points, true), &[hip]);
        let late = world.get::<Mesh3d>(unloaded).unwrap().id();
        let mesh = world.resource_mut::<Assets<Mesh>>().remove(late).unwrap();
        let unbound = skinned(&mut world, skin_mesh(&points, true), &[hip]);
        world.get_mut::<SkinnedMesh>(unbound).unwrap().inverse_bindposes = Handle::default();
        let lights = [bare, astray, unloaded, unbound].map(|body| spot(&mut world, &[body]));
        for light in lights {
            step(&mut world, light, 0);
            assert_eq!(step(&mut world, light, 0).1, 0.0);
        }
        turn(&mut world, hip, Transform::IDENTITY, 0.0001);
        step(&mut world, lights[0], 0);
        for (light, why) in lights.into_iter().zip(["no boxes", "a joint the skin has not", "no mesh", "no bind poses"]) {
            assert_eq!(went(&world, light), f32::INFINITY, "{why}: how far its vertices went is not known");
        }

        // The mesh loads: its reach is asked for again, and the next move is measured.
        world.resource_mut::<Assets<Mesh>>().insert(late, mesh).unwrap();
        turn(&mut world, hip, Transform::IDENTITY, 0.0101);
        let turned = step(&mut world, lights[2], 0).1;
        assert!((0.0099 * 0.2..0.02 * 0.2).contains(&turned), "{turned}");
        assert_eq!(went(&world, lights[0]), f32::INFINITY, "and a mesh without boxes still is not");

        // Other bind poses under the same handle: another shadow at once, and other reaches after it. The joint is
        // bound 20 cm further from its vertex, which is then 40 cm from it.
        let id = world.get::<SkinnedMesh>(unloaded).unwrap().inverse_bindposes.id();
        let further = SkinnedMeshInverseBindposes::from(vec![Mat4::from_translation(Vec3::new(0.2, 0.0, 0.0))]);
        world.resource_mut::<Assets<SkinnedMeshInverseBindposes>>().insert(id, further).unwrap();
        world.write_message(AssetEvent::Modified { id });
        world.run_system_once(count_bind_pose_changes).unwrap();
        let stamped = world.resource::<ShadowStamps>().views[&(lights[2], 0)].all;
        let (rebound, at_once) = step(&mut world, lights[2], 0);
        assert_ne!(rebound, stamped, "the same joints where they stood, bound by other poses");
        assert_eq!(at_once, f32::INFINITY);
        turn(&mut world, hip, Transform::IDENTITY, 0.0201);
        let turned = step(&mut world, lights[2], 0).1;
        assert!((0.0099 * 0.4..0.02 * 0.4).contains(&turned), "{turned}");

        // No assets in the world at all (a headless one that draws nothing): the same.
        world.remove_resource::<Assets<Mesh>>();
        turn(&mut world, hip, Transform::IDENTITY, 0.0301);
        world.get_mut::<SkinnedMesh>(unloaded).unwrap().joints.push(hip);
        step(&mut world, lights[2], 0);
        turn(&mut world, hip, Transform::IDENTITY, 0.0401);
        assert_eq!(step(&mut world, lights[2], 0).1, f32::INFINITY);
    }

    #[test]
    fn a_morphed_mesh_is_not_measured() {
        let mut world = world();
        world.resource::<ShadowCache>().set_hold(2, HOLD_STEP);
        // Its bounds, and the boxes around its joints' vertices, are of the vertices before the morph moved them.
        let hip = joint(&mut world, Transform::IDENTITY);
        let face = bounded(&mut world, Vec3::X, 0.5);
        let body = skinned(&mut world, skin_mesh(&[(Vec3::new(0.2, 0.0, 0.0), 0)], true), &[hip]);
        for entity in [face, body] {
            world.entity_mut(entity).insert(MeshMorphWeights::Value { weights: vec![0.5] });
        }
        let (on_face, on_body) = (spot(&mut world, &[face]), spot(&mut world, &[body]));
        step(&mut world, on_face, 0);
        assert_eq!(step(&mut world, on_face, 0).1, 0.0, "one that stands is as it was");
        assert_eq!(went(&world, on_body), 0.0);
        move_to(&mut world, face, Vec3::new(1.001, 0.0, 0.0));
        turn(&mut world, hip, Transform::IDENTITY, 0.0001);
        assert_eq!(step(&mut world, on_face, 0).1, f32::INFINITY, "a millimetre of a morphed mesh");
        assert_eq!(went(&world, on_body), f32::INFINITY, "and of a morphed body");
    }

    #[test]
    fn a_map_that_changes_slowly_waits_for_its_turn_and_one_that_changes_fast_does_not() {
        let hold = (2, 0.01);
        let (mut kept, slow, fast) = (Kept::default(), view(7, 0), view(8, 0));
        for _ in 0..3 {
            held_frame(&mut kept, &[(slow, 1, 0.0), (fast, 1, 0.0)], hold);
        }
        let frames: Vec<Vec<Verdict>> = (0..6).map(|n| held_frame(&mut kept, &[(slow, 2 + n, 0.002), (fast, 2 + n, 0.05)], hold)).collect();
        assert!(frames.iter().all(|frame| frame[1] == Verdict::Changed), "what went 5 cm in a frame is drawn in every frame: {frames:?}");
        let turns: Vec<Verdict> = frames.iter().map(|frame| frame[0]).collect();
        assert_eq!(turns.iter().filter(|verdict| **verdict == Verdict::Held).count(), 3, "{turns:?}");
        assert!(turns.windows(2).all(|pair| pair[0] != pair[1]), "drawn every other frame: {turns:?}");
        assert!(turns.iter().all(|verdict| matches!(verdict, Verdict::Held | Verdict::Changed)), "{turns:?}");
        // The same frames for a game that did not ask: all drawn.
        let unasked: Vec<Verdict> = (0..4).map(|n| held_frame(&mut kept, &[(slow, 50 + n, 0.002)], NO_HOLD)[0]).collect();
        assert!(unasked.iter().all(|verdict| verdict.draws()), "{unasked:?}");
    }

    #[test]
    fn slow_views_take_turns_so_that_as_many_are_drawn_in_every_frame() {
        let hold = (2, 0.01);
        let mut kept = Kept::default();
        let keys = [view(7, 0), view(7, 1), view(8, 0), view(9, 0)];
        let all = |stamp: u64, step: f32| keys.map(|key| (key, stamp, step));
        for _ in 0..3 {
            held_frame(&mut kept, &all(1, 0.0), hold);
        }
        let mut before = Vec::new();
        for n in 0..6 {
            let verdicts = held_frame(&mut kept, &all(2 + n, 0.001), hold);
            assert_eq!(verdicts.iter().filter(|verdict| **verdict == Verdict::Held).count(), 2, "frame {n}: {verdicts:?}");
            before = verdicts;
        }
        // One of them comes to rest: the others go on, and none waits two frames running.
        for n in 0..6 {
            let mut views = all(20 + n, 0.001);
            views[0] = (keys[0], 20, 0.0);
            let verdicts = held_frame(&mut kept, &views, hold);
            for (was, now) in before.iter().zip(&verdicts) {
                assert!(!(*was == Verdict::Held && *now == Verdict::Held), "frame {n}: {before:?} then {verdicts:?}");
            }
            before = verdicts;
        }
        assert_eq!(before[0], Verdict::Kept, "the one at rest has its map kept");
    }

    #[test]
    fn a_held_map_is_never_further_behind_than_the_step_and_never_held_on_what_is_not_understood() {
        // One frame in four, a centimetre: at 4 mm a frame the third frame of waiting would be 12 mm behind.
        let hold = (4, 0.01);
        let (mut kept, key) = (Kept::default(), view(7, 0));
        for _ in 0..3 {
            held_frame(&mut kept, &[(key, 1, 0.0)], hold);
        }
        let verdicts: Vec<Verdict> = (0..9).map(|n| held_frame(&mut kept, &[(key, 2 + n, 0.004)], hold)[0]).collect();
        use Verdict::{Changed, Held};
        assert_eq!(verdicts, [Changed, Held, Held, Changed, Changed, Held, Held, Changed, Changed]);
        // Not this view's turn in any of the next frames, and a small step would wait in each. A stamp that changed
        // with nothing moved, with more than a move, or with a move nobody could measure is drawn at once.
        assert_eq!(held_frame(&mut kept, &[(key, 100, 0.0)], hold)[0], Changed);
        assert_eq!(held_frame(&mut kept, &[(key, 101, f32::INFINITY)], hold)[0], Changed);
        assert_eq!(held_frame(&mut kept, &[(key, 102, f32::NAN)], hold)[0], Changed);
        // A map drawn without a stamp is of no known picture: the next change is drawn, however small.
        kept.next_frame();
        assert_eq!(kept.judge(key, 1, None, 0, hold), Verdict::Unstamped);
        kept.forget_the_gone();
        assert_eq!(held_frame(&mut kept, &[(key, 103, 0.001)], hold)[0], Changed);
        assert_eq!(held_frame(&mut kept, &[(key, 104, 0.001)], hold)[0], Changed, "and so is the one after that draw");
        assert_eq!(held_frame(&mut kept, &[(key, 105, 0.001)], hold)[0], Held, "from then on a small one waits");
    }

    #[test]
    fn a_map_waits_only_after_a_draw_that_nothing_but_a_move_asked_for() {
        // One frame in four: the view's turns are the frames 4 and 8, and none of the waits below is one.
        let hold = (4, 0.01);
        let (mut kept, key) = (Kept::default(), view(7, 0));
        let mut frame = |stamp: u64, step: f32| held_frame(&mut kept, &[(key, stamp, step)], hold)[0];
        // A view's first map can be of a mesh that had not reached the GPU: a body that moves a little in the next
        // frame is drawn in it all the same, as a body at rest would be (`Settling`).
        assert_eq!(frame(1, f32::INFINITY), Verdict::New);
        assert_eq!(frame(2, 0.001), Verdict::Changed, "the draw after a new view's first");
        assert_eq!(frame(3, 0.001), Verdict::Held);
        assert_eq!(frame(4, 0.001), Verdict::Changed, "its turn");
        // The same after a draw for more than a move (a mesh came into the view).
        assert_eq!(frame(5, f32::INFINITY), Verdict::Changed);
        assert_eq!(frame(6, 0.001), Verdict::Changed, "the draw after it");
        assert_eq!(frame(7, 0.001), Verdict::Held);
        // And after the body came to rest and its map was drawn twice and kept, the first small move waits.
        assert_eq!(frame(8, 0.001), Verdict::Changed, "its turn");
        assert_eq!(frame(8, 0.0), Verdict::Settling);
        assert_eq!(frame(8, 0.0), Verdict::Kept);
        assert_eq!(frame(9, 0.001), Verdict::Held);
    }

    #[test]
    fn the_why_names_the_mesh_that_changed_a_view() {
        let mut world = world();
        let (still, mover, late) = (mesh(&mut world, Vec3::X), mesh(&mut world, Vec3::Y), mesh(&mut world, Vec3::Z));
        let light = spot(&mut world, &[still, mover]);
        let tally = |world: &World| world.resource::<ShadowWhy>().0.lock().unwrap().get(&(light, 0)).cloned();
        stamp(&mut world, light, 0);
        assert!(tally(&world).is_none(), "nothing is noted until it is asked for");

        world.resource::<ShadowCache>().0.why.store(true, Ordering::Relaxed);
        stamp(&mut world, light, 0);
        stamp(&mut world, light, 0);
        let quiet = tally(&world).unwrap();
        assert_eq!((quiet.frames, quiet.changed, quiet.meshes), (2, 0, 2));

        move_to(&mut world, mover, Vec3::new(0.0, 2.0, 0.0));
        world.get_mut::<VisibleMeshEntities>(light).unwrap().entities.push(late);
        stamp(&mut world, light, 0);
        let told = tally(&world).unwrap();
        assert_eq!((told.frames, told.changed), (3, 1));
        assert_eq!(told.moved, (1, vec![mover]));
        assert_eq!(told.came, (1, vec![late]));
        assert_eq!(told.left.0, 0);
        assert!(!told.light);

        world.get_mut::<VisibleMeshEntities>(light).unwrap().entities.remove(0);
        move_to(&mut world, light, Vec3::new(0.0, 3.0, 0.0));
        stamp(&mut world, light, 0);
        let told = tally(&world).unwrap();
        assert_eq!((told.changed, told.left.clone(), told.moved.0, told.light), (2, (1, vec![still]), 0, true));
    }
}
