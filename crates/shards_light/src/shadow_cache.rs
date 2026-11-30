//! Shadow maps kept between frames (the `render` feature): a point or spot light's shadow view is drawn again only
//! when what it shows changed.
//!
//! Bevy draws every shadow view every frame, and each one runs the whole `Core3d` schedule on the render thread
//! (about as long for a wall nothing moves in front of as for a fight) and a pass on the GPU. Most of a level's lamps
//! look at still geometry most of the time, so their maps of the frame before are still right. Here:
//!
//! - the main world gives every shadow view a **stamp** each frame ([`stamp_shadow_views`]): a hash of where the light
//!   stands and of every mesh Bevy found in the view (which entity, where, which mesh and which version of it, the
//!   pose of a skinned mesh's joints, a morphed mesh's weights). The same stamp two frames running means the same
//!   picture;
//! - the render world keeps, per view, the stamp its map was last drawn with ([`keep_unchanged_shadow_maps`]). A view
//!   whose stamp is that one, whose map is the same layer of the same texture as the frame before, and which is not
//!   due for its refresh runs an empty schedule in place of `Core3d`: nothing clears the map, nothing draws into it,
//!   and the camera samples the one it has;
//! - a view that is drawn runs a schedule of its own too ([`ShadowMapDrawn`]): the five systems of `Core3d` that
//!   make a shadow map, and none of the rest. `Core3d` is the camera's whole pipeline, and Bevy's executor walks all
//!   of it for every shadow view to find those five. The map drawn is the same, bit for bit.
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
use bevy::camera::visibility::{CubemapVisibleEntities, NoCpuCulling, VisibilityRange, VisibleMeshEntities};
use bevy::camera::ShadowLodOrigin;
use bevy::core_pipeline::prepass::{DeferredPrepass, DepthPrepass, MotionVectorPrepass, NormalPrepass};
use bevy::core_pipeline::schedule::{Core3d, RootNonCameraView};
use bevy::ecs::entity::{EntityHashMap, EntityHashSet};
use bevy::ecs::schedule::{ScheduleBuildSettings, ScheduleLabel, SingleThreadedExecutor};
use bevy::light::{NotShadowCaster, PointLight, SimulationLightSystems, SpotLight};
use bevy::mesh::morph::{MeshMorphWeights, MorphWeights};
use bevy::mesh::skinning::SkinnedMesh;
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
}

impl Default for ShadowCache {
    fn default() -> Self {
        Self(Arc::new(Shared {
            on: AtomicBool::new(true),
            lean: AtomicBool::new(true),
            refresh: AtomicU32::new(REFRESH),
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

    /// The point and spot shadow views of the last frame drawn, and how many of them were drawn again.
    pub fn last_frame(&self) -> (usize, usize) {
        let drawn = self.0.drawn.lock().unwrap_or_else(|e| e.into_inner());
        (drawn.views.len(), drawn.views.iter().filter(|v| v.verdict != Verdict::Kept).count())
    }
}

/// What every shadow view shows this frame, by the light's entity and the view's number in it (a point light's cube
/// face, 0 for a spot). A view that is not here is drawn. Written in the main world, copied to the render world.
#[derive(Resource, Clone, Default)]
struct ShadowStamps {
    /// Counts the frames the stamps were made in: stamps that were not made again are not trusted.
    made: u64,
    views: HashMap<(Entity, u32), u64>,
}

/// A number for each mesh asset that changes when the asset does (added, loaded, modified).
#[derive(Resource, Default)]
struct MeshVersions {
    next: u64,
    of: HashMap<AssetId<Mesh>, u64>,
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
            (count_mesh_changes, stamp_shadow_views)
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
);

/// What the stamps read of the world.
#[derive(bevy::ecs::system::SystemParam)]
struct Casters<'w, 's> {
    meshes: Query<'w, 's, Caster>,
    places: Query<'w, 's, &'static GlobalTransform>,
    morphs: Query<'w, 's, &'static MorphWeights>,
    versions: Res<'w, MeshVersions>,
}

impl Casters<'_, '_> {
    /// One mesh entity as a view's stamp takes it; `None` when its shadow moves by itself ([`ShadowMoves`]).
    /// `eyes` is where the picture is looked at from, for a mesh that fades with the distance; `skins` remembers a
    /// skinned mesh's pose within the frame (several views see the same body).
    fn stamp(&self, entity: Entity, eyes: u64, skins: &mut EntityHashMap<u64>) -> Option<u64> {
        let mut hasher = FixedHasher.build_hasher();
        hasher.write_u64(entity.to_bits());
        let Ok((at, mesh, skin, morph, range, moves)) = self.meshes.get(entity) else {
            // In the light's list without a place or a mesh: Bevy draws nothing for it.
            return Some(hasher.finish());
        };
        if moves {
            return None;
        }
        place(&mut hasher, at);
        let id = mesh.id();
        id.hash(&mut hasher);
        hasher.write_u64(self.versions.of.get(&id).copied().unwrap_or(0));
        if let Some(skin) = skin {
            let pose = *skins.entry(entity).or_insert_with(|| {
                let mut pose = FixedHasher.build_hasher();
                for &joint in &skin.joints {
                    if let Ok(at) = self.places.get(joint) {
                        place(&mut pose, at);
                    }
                }
                pose.finish()
            });
            hasher.write_u64(pose);
        }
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
        Some(hasher.finish())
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
) {
    let stamps = &mut *stamps;
    let skins = &mut *skins;
    stamps.made += 1;
    stamps.views.clear();
    skins.clear();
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
        match casters.stamp(entity, eyes, skins) {
            Some(stamp) => everywhere.write_u64(stamp),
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
        for &entity in &seen.entities {
            match casters.stamp(entity, eyes, skins) {
                Some(stamp) => {
                    hasher.write_u64(stamp);
                    if explain {
                        meshes.push((entity, stamp));
                    }
                }
                None => moves = moves.or(Some(entity)),
            }
        }
        if moves.is_none() {
            stamps.views.insert(key, hasher.finish());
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
}

/// The shadow views of the frames so far, by the view Bevy keeps between frames.
#[derive(Default)]
struct Kept {
    frame: u64,
    /// The stamps' count when they were last read: the same count again means the main world made none.
    made: u64,
    views: HashMap<RetainedViewEntity, Record>,
}

impl Kept {
    /// One view of this frame, which draws into `target` and shows what `stamp` says (`None`: not known): whether the
    /// map it drew before still stands ([`Verdict::Kept`]: nothing is drawn), or why it is drawn. A map stands when the
    /// view was there the frame before with the same target, was drawn with this stamp the last two times it was drawn
    /// (what the GPU side has of a change can come a frame after the change itself: a mesh still on its way to the
    /// GPU, a material that was not ready), and this is not the frame of its refresh (one frame in `refresh`, a
    /// different one for each view).
    fn judge(&mut self, key: RetainedViewEntity, target: u64, stamp: Option<u64>, refresh: u32) -> Verdict {
        let frame = self.frame;
        let first = !self.views.contains_key(&key);
        let record = self.views.entry(key).or_insert(Record { seen: 0, target, drawn: None, times: 0 });
        // A view that was not there the frame before, or draws somewhere else now: what its map holds is not known.
        let new = first || record.seen + 1 != frame || record.target != target;
        if new {
            record.drawn = None;
            record.target = target;
        }
        record.seen = frame;
        let slot = key.main_entity.id().to_bits().wrapping_mul(7).wrapping_add(u64::from(key.subview_index));
        let due = refresh != 0 && frame.wrapping_add(slot).is_multiple_of(u64::from(refresh));
        let verdict = match stamp {
            _ if new => Verdict::New,
            None => Verdict::Unstamped,
            Some(_) if record.drawn != stamp => Verdict::Changed,
            Some(_) if record.times < 2 => Verdict::Settling,
            Some(_) if due => Verdict::Refresh,
            Some(_) => Verdict::Kept,
        };
        if verdict != Verdict::Kept {
            record.times = if stamp.is_some() && record.drawn == stamp { record.times.saturating_add(1) } else { 1 };
            record.drawn = stamp;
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
    kept.frame += 1;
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
    let refresh = cache.refresh();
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
        let verdict = kept.judge(retained, target_of(shadow, base), stamp, refresh);
        let want = match verdict {
            Verdict::Kept => idle,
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
    drawn.since.2 += report.iter().filter(|v| v.verdict != Verdict::Kept).count() as u64;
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
    let kept = count(Verdict::Kept);
    let mut out = format!(
        "shadow cache: {} · {} point and spot shadow views in the last frame, {} drawn, {kept} kept ({refresh})",
        if cache.on() { "on" } else { "off" },
        views.len(),
        views.len() - kept,
    );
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
        world.resource::<ShadowStamps>().views.get(&(light, face)).copied()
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

    fn judged(kept: &mut Kept, key: RetainedViewEntity, target: u64, stamp: Option<u64>, refresh: u32) -> Verdict {
        kept.frame += 1;
        let verdict = kept.judge(key, target, stamp, refresh);
        kept.forget_the_gone();
        verdict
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
            kept.frame += 1;
            for (index, key) in keys.iter().enumerate() {
                if kept.judge(*key, 1, Some(10), refresh) == Verdict::Refresh {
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
