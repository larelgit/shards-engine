//! Spawning a level: the gameplay nodes of a [`LevelAsset`] become entities.
//!
//! - **Top-level, world-space.** Physics reads `Transform`, not `GlobalTransform`, and
//!   transforms are not propagated inside fixed ticks, so every entity is spawned without a
//!   parent at `at` composed with the node's pose. Scale is baked into collider sizes; the
//!   entity's own scale is 1.
//! - **Deterministic.** Entities are spawned in the order of the file's `nodes` array, so
//!   `ColliderId`s are the same in every run, with a window or without.
//! - **Named.** Every node's entity is named `level:<place>/<node path>` ([`IdKey`]): the
//!   `AiId` it gets is made from that name, not counted, so a node added to one level (or one
//!   level placed before another) moves no other entity's id, and no randomness keyed by one.
//!   The place is the level's label, `label#2` for its second instance standing at once, or
//!   the name the caller gives ([`spawn_level_named`]: a region's tile).
//! - **All or nothing.** The whole file is read into plans first (components built,
//!   prefabs checked); when anything is wrong nothing is spawned and the error lists every
//!   problem with its node.
//! - **Visuals** (the `render` feature) hang under one separate root entity that carries no
//!   gameplay component, so a headless run and a windowed one have the same gameplay
//!   entities.

use ai_core::prelude::*;
use bevy::prelude::*;
use serde_json::Value;
use shards_content::{spawn_prefab_named, ContentDb};
use shards_light::ContentLight;
use shards_motion::camera::GradingVolume;
use shards_motion::{CharacterController, Collider, Mover, MoverPart, Shape, Usable, Volume};

use crate::asset::{Bounds, Fnv, LevelAsset};
use crate::library::level_asset;
use crate::marker::{LevelMarker, MarkerKind};
use crate::props::{analyze, mover_above, ColliderSpec, LevelProblem, MarkerSpec, NodePlan, ShapeSpec};

/// Where an entity came from: the level file's node. Every entity a level spawns has it;
/// query it to find (or despawn) a level's entities.
#[derive(Component, Reflect, Clone, Debug, PartialEq)]
#[reflect(Component)]
pub struct FromLevel {
    /// The level's content id when it was spawned by id, else its asset path.
    pub level: String,
    /// Which spawn of the level: one file can be spawned many times (tiles).
    pub instance: u32,
    /// The node's path in the file: `Props/Crate.003`.
    pub node: String,
    /// The node's index in the file.
    pub index: u32,
}

/// One spawn of a level.
#[derive(Clone, Debug)]
pub struct LevelInstance {
    pub id: u32,
    /// The level's content id, or its asset path.
    pub label: String,
    /// The place it is named by: its nodes' [`IdKey`]s are `level:<place>/<node path>`. The
    /// label, `<label>#2` (and on) while an instance of that label stands already, or the
    /// name the caller gave ([`spawn_level_named`]). Unique among the standing instances.
    pub place: String,
    /// The asset path of the file.
    pub path: String,
    /// Where it was placed.
    pub at: Transform,
    /// The visual scene's root entity (`render` feature).
    pub visual: Option<Entity>,
}

/// The levels spawned and still standing, in number order ([`LevelCounter`]: the order they were
/// spawned, also after a snapshot placed some again under their numbers).
#[derive(Resource, Default, Debug)]
pub struct LevelInstances {
    list: Vec<LevelInstance>,
}

impl LevelInstances {
    pub fn iter(&self) -> impl Iterator<Item = &LevelInstance> {
        self.list.iter()
    }

    pub fn get(&self, id: u32) -> Option<&LevelInstance> {
        self.list.iter().find(|i| i.id == id)
    }
}

/// The instance numbers handed out so far: they count up from 1 and are never reused.
/// Snapshot state (`add_snapshot_resource`): a load sets it to the snapshot's after the
/// region is built again, so a level placed after the load gets the number it got in the
/// session the snapshot was taken in, and no tile takes the number of a level an agent placed.
#[derive(Resource, Reflect, Default, Clone, Copy, Debug, PartialEq, Eq)]
#[reflect(Resource, Default)]
pub struct LevelCounter {
    last: u32,
}

impl LevelCounter {
    /// The number the next instance gets.
    pub fn peek_next(&self) -> u32 {
        self.last + 1
    }

    /// Makes `next` the number the next instance gets: a module that places files again as
    /// they were placed before (a region a snapshot puts back) gives them their numbers.
    pub fn restart_at(&mut self, next: u32) {
        self.last = next.saturating_sub(1);
    }

    fn next_id(&mut self) -> u32 {
        self.last += 1;
        self.last
    }
}

/// What [`spawn_level_as`] made.
#[derive(Clone, Debug)]
pub struct SpawnedLevel {
    pub instance: u32,
    /// The gameplay entities, in file node order.
    pub entities: Vec<Entity>,
    /// The visual scene's root, when the `render` feature loads one.
    pub visual: Option<Entity>,
}

/// Spawns `level` placed by `at`. Returns its gameplay entities in file node order; the
/// error lists every problem found in the file and spawns nothing.
pub fn spawn_level(world: &mut World, level: &LevelAsset, at: Transform) -> Result<Vec<Entity>, String> {
    let label = level.path.clone();
    spawn_level_as(world, level, at, &label).map(|spawned| spawned.entities)
}

/// [`spawn_level`] under `label` (the level's content id; `FromLevel::level`), returning
/// the instance number and the visual root too. Its place is the label, or `<label>#N` for
/// the lowest `N` from 2 free while instances of it stand ([`LevelInstance::place`]).
pub fn spawn_level_as(world: &mut World, level: &LevelAsset, at: Transform, label: &str) -> Result<SpawnedLevel, String> {
    let place = free_place(world, label);
    spawn_level_named(world, level, at, label, &place)
}

/// [`spawn_level_as`] at the place `place`: its nodes are named `level:<place>/<node path>`
/// ([`IdKey`]), so their ids are made from that. For a caller that places one file many times
/// and knows each placing by a name of its own (a region's tile by its cell). A place another
/// standing instance has is refused: two entities would ask for one id.
pub fn spawn_level_named(world: &mut World, level: &LevelAsset, at: Transform, label: &str, place: &str) -> Result<SpawnedLevel, String> {
    if let Some(other) = world.get_resource::<LevelInstances>().and_then(|i| i.list.iter().find(|i| i.place == place)) {
        return Err(format!("the place `{place}` is level instance {}'s (`{}`); name this one another way", other.id, other.label));
    }
    // It builds the simulation's world: what it reads is the simulation's ([`ai_core::SimScope`]).
    let _sim = ai_core::scope::open(world);
    let plans = prepare(world, level)?;
    let instance = world.get_resource_or_init::<LevelCounter>().next_id();
    place_level(world, level, &plans, at, label, place, instance)
}

/// The place an instance of `label` is named by: the label while none stands under it, else
/// `<label>#N` for the lowest `N` from 2 that none does.
fn free_place(world: &World, label: &str) -> String {
    let taken = |place: &str| world.get_resource::<LevelInstances>().is_some_and(|i| i.list.iter().any(|i| i.place == place));
    if !taken(label) {
        return label.to_owned();
    }
    (2..).map(|n| format!("{label}#{n}")).find(|place| !taken(place)).expect("a free number")
}

/// Despawns every entity of `instance` (and its visual root). Returns how many gameplay
/// entities went.
pub fn despawn_level(world: &mut World, instance: u32) -> usize {
    let gone = despawn_instance(world, instance);
    crate::placed::forget(world, instance);
    gone
}

/// [`despawn_level`] for one that is placed again right after (a reload): it stays placed.
fn despawn_instance(world: &mut World, instance: u32) -> usize {
    let mut found = world.query::<(Entity, &FromLevel)>();
    // In the file's node order, not the query's: the entities with an `AiId` leave tombstones in the order they go, and
    // a snapshot's twin (which spawned them in another table order) must bury them the same way.
    let mut doomed: Vec<(u32, Entity)> = found.iter(world).filter(|(_, from)| from.instance == instance).map(|(e, from)| (from.index, e)).collect();
    doomed.sort_unstable();
    let doomed: Vec<Entity> = doomed.into_iter().map(|(_, e)| e).collect();
    for entity in &doomed {
        world.despawn(*entity);
    }
    if let Some(mut instances) = world.get_resource_mut::<LevelInstances>()
        && let Some(position) = instances.list.iter().position(|i| i.id == instance)
    {
        let gone = instances.list.remove(position);
        if let Some(visual) = gone.visual {
            world.despawn(visual);
        }
    }
    doomed.len()
}

/// Spawns `instance` again from the file as it is now, where it was: the entities are
/// replaced (gameplay changes to them are lost), the instance keeps its number. A file
/// with problems leaves the instance as it was. Returns the number of entities.
pub fn reload_level(world: &mut World, instance: u32) -> Result<usize, String> {
    let Some(old) = world.resource::<LevelInstances>().get(instance).cloned() else {
        return Err(format!("no level instance {instance}"));
    };
    let level = level_asset(world, &old.path)?.clone();
    let plans = prepare(world, &level)?;
    // Before anything goes: a pose no node can be placed at is a problem of the file too.
    check_poses(&level, &plans, old.at)?;
    despawn_instance(world, instance);
    let first_collider = crate::placed::next_collider(world);
    let spawned = place_level(world, &level, &plans, old.at, &old.label, &old.place, instance)?;
    crate::placed::reloaded(world, instance, first_collider);
    Ok(spawned.entities.len())
}

/// `level `arena.gltf` has 2 problems:` and a line each.
pub(crate) fn describe_problems(level: &LevelAsset, problems: &[LevelProblem]) -> String {
    let what = if level.path.is_empty() { "the level".to_owned() } else { format!("level `{}`", level.path) };
    let count = if problems.len() == 1 { "1 problem".to_owned() } else { format!("{} problems", problems.len()) };
    let lines: Vec<String> = problems.iter().map(|p| format!("  {p}")).collect();
    format!("{what} has {count}:\n{}", lines.join("\n"))
}

/// Reads the whole file into plans, or says what is wrong with it.
fn prepare(world: &World, level: &LevelAsset) -> Result<Vec<NodePlan>, String> {
    let app_registry = world.resource::<AppTypeRegistry>().clone();
    let registry = app_registry.read();
    let (plans, problems) = analyze(level, &registry, world.get_resource::<ContentDb>());
    if problems.is_empty() { Ok(plans) } else { Err(describe_problems(level, &problems)) }
}

/// The scale, rotation and translation of a node's world matrix, or why it has no usable
/// pose (a zero scale, say: the rotation comes out as NaN).
fn node_pose(world_matrix: Mat4, path: &str) -> Result<(Vec3, Quat, Vec3), String> {
    let (scale, rotation, translation) = world_matrix.to_scale_rotation_translation();
    if translation.is_finite() && rotation.is_finite() && scale.is_finite() {
        Ok((scale, rotation, translation))
    } else {
        Err(format!("node `{path}`: its transform is not a valid pose"))
    }
}

/// Every node that will spawn has a usable pose; checked before a reload despawns the
/// level it replaces.
fn check_poses(level: &LevelAsset, plans: &[NodePlan], at: Transform) -> Result<(), String> {
    let at_matrix = at.to_matrix();
    for plan in plans.iter().filter(|p| p.spawns()) {
        let node = &level.nodes[plan.node];
        node_pose(at_matrix * node.world, &node.path)?;
    }
    Ok(())
}

fn place_level(
    world: &mut World,
    level: &LevelAsset,
    plans: &[NodePlan],
    at: Transform,
    label: &str,
    place: &str,
    instance: u32,
) -> Result<SpawnedLevel, String> {
    let at_matrix = at.to_matrix();
    let worlds: Vec<Mat4> = level.nodes.iter().map(|node| at_matrix * node.world).collect();
    let app_registry = world.resource::<AppTypeRegistry>().clone();
    let mut entities = Vec::new();
    let mut spawned = Vec::new();
    let names = node_names(level, plans, place);
    for (plan, name) in plans.iter().filter(|p| p.spawns()).zip(names) {
        match spawn_node(world, &app_registry, level, &worlds, plan, label, instance, name) {
            Ok(entity) => {
                entities.push(entity);
                spawned.push((plan.node, entity));
            }
            Err(why) => {
                for entity in entities {
                    world.despawn(entity);
                }
                return Err(why);
            }
        }
    }
    link_movers(world, level, plans, &spawned);
    let visual = crate::render::spawn_visual(world, &level.path, level.scene.unwrap_or(0), at, instance);
    let mut instances = world.get_resource_or_init::<LevelInstances>();
    let position = instances.list.partition_point(|i| i.id < instance);
    instances.list.insert(
        position,
        LevelInstance { id: instance, label: label.to_owned(), place: place.to_owned(), path: level.path.clone(), at, visual },
    );
    Ok(SpawnedLevel { instance, entities, visual })
}

/// The names ([`IdKey`]) of the nodes that spawn, in their order: `level:<place>/<node path>`.
/// A path the file has twice (glTF does not forbid it; Blender's names are unique) is
/// `<path>#2` the second time, and so on.
fn node_names(level: &LevelAsset, plans: &[NodePlan], place: &str) -> Vec<IdKey> {
    let mut seen: std::collections::BTreeMap<&str, u32> = std::collections::BTreeMap::new();
    plans
        .iter()
        .filter(|p| p.spawns())
        .map(|plan| {
            let path = level.nodes[plan.node].path.as_str();
            let count = seen.entry(path).or_insert(0);
            *count += 1;
            match *count {
                1 => IdKey(format!("level:{place}/{path}")),
                n => IdKey(format!("level:{place}/{path}#{n}")),
            }
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn spawn_node(
    world: &mut World,
    app_registry: &AppTypeRegistry,
    level: &LevelAsset,
    worlds: &[Mat4],
    plan: &NodePlan,
    label: &str,
    instance: u32,
    name: IdKey,
) -> Result<Entity, String> {
    let node = &level.nodes[plan.node];
    let (scale, rotation, translation) = node_pose(worlds[plan.node], &node.path)?;
    // Scale is in the collider's size; the entity itself is unscaled.
    let transform = Transform { translation, rotation, scale: Vec3::ONE };

    // Named before anything brings an `AiId`: the id is made from the name as it is assigned.
    let entity = match &plan.prefab {
        Some(prefab) => spawn_prefab_named(world, &prefab.id, transform, Some(&Value::Object(prefab.overrides.clone())), &name.0)
            .map_err(|why| format!("node `{}`: {why}", node.path))?,
        None => world.spawn(name).id(),
    };
    let link = plan.marker.as_ref().and_then(|m| m.link.as_ref()).and_then(|target| {
        let found = level.nodes.iter().position(|n| n.name == *target)?;
        Some(worlds[found].w_axis.truncate())
    });
    let mut e = world.entity_mut(entity);
    let display = plan.marker.as_ref().map_or_else(|| node.name.clone(), |m| m.name.clone());
    if !e.contains::<Name>() {
        e.insert(Name::new(display));
    }
    e.insert(FromLevel { level: label.to_owned(), instance, node: node.path.clone(), index: node.index as u32 });
    if let Some(marker) = &plan.marker {
        insert_marker(&mut e, marker, link);
    }
    if let Some(spec) = &plan.collider {
        e.insert(collider_from(spec, node.bounds, scale));
    }
    if let Some(kind) = &plan.volume {
        e.insert(Volume { kind: kind.clone() });
    }
    if let Some(def) = &plan.mover {
        e.insert(Mover { def: def.clone() });
    }
    if let Some(id) = &plan.light {
        e.insert(ContentLight::new(id.clone()));
    }
    if let Some(id) = &plan.grading {
        e.insert(GradingVolume { id: id.clone() });
    }
    // The file's own components come last: what an artist wrote beats what the engine
    // derived from the same node.
    {
        let registry = app_registry.read();
        for (type_id, value) in &plan.components {
            if let Some(component) = registry.get(*type_id).and_then(|reg| reg.data::<ReflectComponent>()) {
                component.insert(&mut e, value.as_partial_reflect(), &registry);
            }
        }
    }
    e.insert(transform);
    Ok(entity)
}

/// The nodes below a mover node move with it: each one spawned becomes the mover's part, posed in
/// the mover's frame as the file poses it (`MoverPart`, which gives it an `AiId`), in file order. A
/// character spawned there (a prefab with a controller) is not welded on: it stands on the mover and
/// is carried as any body is.
fn link_movers(world: &mut World, level: &LevelAsset, plans: &[NodePlan], spawned: &[(usize, Entity)]) {
    // Most levels have no mover: they do not walk every node's parents.
    if plans.iter().all(|p| p.mover.is_none()) {
        return;
    }
    for &(position, entity) in spawned {
        let Some(outer) = mover_above(level, plans, position) else { continue };
        let Some(&(_, mover)) = spawned.iter().find(|(p, _)| *p == outer) else { continue };
        if world.get::<CharacterController>(entity).is_some() {
            continue;
        }
        let (Some(id), Some(root), Some(tf)) =
            (world.get::<AiId>(mover).copied(), world.get::<Transform>(mover).copied(), world.get::<Transform>(entity).copied())
        else {
            continue;
        };
        let inverse = root.rotation.inverse();
        let offset = Transform { translation: inverse * (tf.translation - root.translation), rotation: (inverse * tf.rotation).normalize(), scale: Vec3::ONE };
        world.entity_mut(entity).insert(MoverPart { mover: id, offset });
    }
}

/// The marker, and how the AI sees it: landmarks as the compact LANDMARKS line, spawn
/// points, camps, interactables and triggers as entities of their kind; sockets and
/// navlinks are plumbing and stay out of `observe`.
fn insert_marker(e: &mut EntityWorldMut, spec: &MarkerSpec, to: Option<Vec3>) {
    e.insert(LevelMarker { kind: spec.kind.clone(), name: spec.name.clone(), to });
    match &spec.kind {
        MarkerKind::Landmark => {
            if !e.contains::<AiKind>() {
                e.insert(AiKind::new(spec.name.clone()));
            }
            e.insert(AiLandmark);
        }
        MarkerKind::SpawnPoint | MarkerKind::Camp | MarkerKind::Interactable | MarkerKind::Trigger => {
            if !e.contains::<AiKind>() {
                e.insert(AiKind::new(spec.kind.label()));
            }
            // What a character can use by looking at it (F5): its use area is the node's collider (`props`).
            if spec.kind == MarkerKind::Interactable {
                let using = &spec.using;
                e.insert(Usable { name: spec.name.clone(), prompt: using.prompt.clone(), hold_s: using.hold_s, use_range: using.use_range });
            }
        }
        MarkerKind::Socket | MarkerKind::NavLink | MarkerKind::Custom(_) => {}
    }
}

/// The collider for a node of world scale `scale`: dimensions the file gave or the mesh
/// bounds, times the scale; centered on `offset` or the middle of the bounds.
pub(crate) fn collider_from(spec: &ColliderSpec, bounds: Option<Bounds>, scale: Vec3) -> Collider {
    let size = scale.abs();
    // Radii follow the ground plane, heights the up axis, a sphere the biggest of them.
    let around = size.x.max(size.z);
    let half = bounds.map(|b| b.half());
    let radius_of = |radius: Option<f32>| radius.or(half.map(|h| h.x.max(h.z))).unwrap_or(0.5) * around;
    let height_of = |height: Option<f32>| height.or(half.map(|h| h.y * 2.0)).unwrap_or(1.0) * size.y;
    let shape = match spec.shape {
        ShapeSpec::Box { size: extents } => Shape::Cuboid { half: extents.map(|s| s * 0.5).or(half).unwrap_or(Vec3::splat(0.5)) * size },
        ShapeSpec::Sphere { radius } => Shape::Sphere { radius: radius.or(half.map(Vec3::max_element)).unwrap_or(0.5) * size.max_element() },
        ShapeSpec::Capsule { radius, height } => Shape::capsule(radius_of(radius), height_of(height)),
        ShapeSpec::Cylinder { radius, height } => Shape::Cylinder { half_height: height_of(height) * 0.5, radius: radius_of(radius) },
        ShapeSpec::Cone { radius, height } => Shape::Cone { half_height: height_of(height) * 0.5, radius: radius_of(radius) },
    };
    let center = spec.offset.or(bounds.map(|b| b.center())).unwrap_or(Vec3::ZERO);
    Collider { shape, offset: center * scale, layers: spec.layers }
}

/// Replay check `level`: [`level_hash`] while a level stands, nothing while none does. A game
/// without levels hashes as it did before it had this module, and the hash never remembers
/// levels that came and went (a snapshot taken before the first level loads exactly after one).
pub(crate) fn level_check(world: &World) -> Option<u64> {
    world.get_resource::<LevelInstances>().filter(|i| !i.list.is_empty()).map(|_| level_hash(world))
}

/// Which levels are placed where, and which version of each file (so a recording made
/// against another version of a file diverges at its first check). The snapshot check
/// `levels`, and the replay check `level` while a level stands ([`level_check`]).
pub(crate) fn level_hash(world: &World) -> u64 {
    let mut h = Fnv::new();
    let Some(instances) = world.get_resource::<LevelInstances>() else { return h.0 };
    let mut list: Vec<&LevelInstance> = instances.iter().collect();
    list.sort_by_key(|i| i.id);
    for instance in list {
        h.u64(instance.id as u64);
        h.bytes(instance.label.as_bytes());
        h.bytes(instance.path.as_bytes());
        for v in instance.at.translation.to_array().into_iter().chain(instance.at.rotation.to_array()) {
            h.u64(v.to_bits() as u64);
        }
        if let Ok(asset) = level_asset(world, &instance.path) {
            h.u64(asset.digest);
        }
    }
    h.0
}
