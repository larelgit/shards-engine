//! What a camera can see of the levels' rooms, so that what stands where it cannot see is not drawn. Picture only:
//! nothing here is simulation state, a snapshot or a replay, and a headless game has the content kind (so `content
//! check` reads it) and nothing else.
//!
//! **Where it is said.** The content kind `portals` (one definition per level, under the level's id, [`PortalsDef`])
//! names the level's **rooms**, each a few boxes in the level's own frame, and the **portals** between them:
//! every hole an eye passes from one room into another (a doorway, a window, a grate, a shaft, the open side of a
//! gallery), as a box that covers the hole. A portal is always open: a door that shuts in it changes nothing.
//!
//! **What is seen.** Each frame, for each 3D camera: the rooms the eye is in are seen; a room is seen through a
//! portal of a seen room when the portal is inside the part of the screen the eye sees that room through (the
//! whole screen at first, then the portals' own outlines, narrower with every room passed). A portal that
//! leads out of the rooms, when it is in view, shows everything; so does an eye that is in no room (a free camera
//! outside the level), and so does every eye while a body flies through the walls (`noclip`: a room's boxes hold its
//! walls and what is behind them, so an eye in a wall would still count as in the room). The walk only ever errs
//! toward seeing more.
//!
//! **What is left out** (the `render` feature):
//! - a mesh whose bounds touch only rooms that are not seen is taken out of that camera's list of visible meshes,
//!   after Bevy's own frustum culling. It stays in the lamps' shadow views, so every shadow is as it was;
//! - a content light whose range reaches only rooms that no camera sees is hidden: it lights nothing a camera
//!   draws, and it draws no shadow map;
//! - a baked reflection probe or irradiance volume whose box touches only such rooms is hidden, so the few probes
//!   a view can hold (Bevy takes the 8 nearest) are those of the rooms in sight.
//!
//! A mesh, a lamp or a probe that touches no room at all is never left out (so nothing is in a level without a
//! `portals` definition), and neither is a mesh that says its bounds are not to be trusted (`NoFrustumCulling`).
//! Agents use `portals` (what each camera sees and what was left out) and `portals_set`.

use std::collections::BTreeMap;

use ai_core::prelude::*;
use ai_core::tools::{register_tool, NoArgs, ToolKind};
use bevy::prelude::*;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use shards_content::db::closest;
use shards_content::{ContentDb, ContentDef, Refs};

use crate::def::LevelDef;

/// How near a room's box or a portal the eye is while it counts as inside it (m): a camera's near plane, a lean
/// and a step of interpolation fit in it.
pub const REACH: f32 = 0.5;

/// How far from a room a portal of it may be (m) before the content check calls it a mistake.
const TOUCH: f32 = 0.5;

/// Clip-space `w` under which a corner counts as behind the eye.
const BEHIND: f32 = 0.05;

/// What a portal's outline grows by on the screen (in NDC), against rounding.
const PAD: f32 = 0.02;

/// The walk gives up (and everything is seen) after this many room visits: portals that see each other in a ring.
const MAX_VISITS: usize = 4096;

/// A box in a level's own frame (the file's axes: +Y up).
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct RoomBox {
    pub lo: Vec3,
    pub hi: Vec3,
}

/// A hole between two rooms, or out of the rooms: a box that covers it (it may be flat, and bigger than the hole).
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Portal {
    /// The two rooms it joins, or one: the room it leads out of (to a part of the world that has no rooms: another
    /// level, the sky). Seeing through such a portal shows everything.
    pub between: Vec<String>,
    pub lo: Vec3,
    pub hi: Vec3,
}

/// The rooms of a level and the portals between them (`content/**/*.portals.ron`, kind `portals`), under the level's
/// id.
///
/// ```ron
/// {
///     "tunnels1": (
///         rooms: {
///             "hall": [(lo: (6.0, -8.0, -71.0), hi: (34.0, 7.0, -43.0))],
///             "passage": [(lo: (18.0, -2.0, -43.0), hi: (22.5, 1.5, -19.0))],
///         },
///         portals: [
///             (between: ["hall", "passage"], lo: (18.4, -2.0, -43.4), hi: (22.0, 1.0, -42.6)),
///             (between: ["passage"], lo: (18.4, -2.0, -19.4), hi: (22.0, 1.0, -18.6)),
///         ],
///     ),
/// }
/// ```
///
/// A room's boxes hold everything that is seen from inside it without looking through a portal: its walls, floor
/// and ceiling too, so neighbours' boxes overlap in the wall between them. Whatever touches a box of a room is drawn
/// while the room is seen.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
#[serde(deny_unknown_fields)]
pub struct PortalsDef {
    pub rooms: BTreeMap<String, Vec<RoomBox>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub portals: Vec<Portal>,
}

fn box_problem(lo: Vec3, hi: Vec3, flat: bool) -> Option<&'static str> {
    if !(lo.is_finite() && hi.is_finite()) {
        return Some("`lo` and `hi` must be finite numbers");
    }
    let ordered = if flat { lo.cmple(hi).all() } else { lo.cmplt(hi).all() };
    (!ordered).then_some(if flat { "`lo` must not be over `hi` on any axis" } else { "`lo` must be under `hi` on every axis" })
}

/// How far the point is from the box (0 inside it).
fn point_to_box(p: Vec3, lo: Vec3, hi: Vec3) -> f32 {
    (lo - p).max(p - hi).max(Vec3::ZERO).length()
}

/// How far apart two boxes are (0 when they touch or overlap).
fn box_to_box(a: (Vec3, Vec3), b: (Vec3, Vec3)) -> f32 {
    (a.0 - b.1).max(b.0 - a.1).max(Vec3::ZERO).length()
}

impl PortalsDef {
    /// What is wrong with it, one line each.
    pub fn problems(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.rooms.is_empty() {
            out.push("`rooms` is empty: name at least one room, like { \"hall\": [(lo: (0.0, 0.0, 0.0), hi: (8.0, 3.0, 6.0))] }".to_owned());
        }
        for (name, boxes) in &self.rooms {
            if boxes.is_empty() {
                out.push(format!("room `{name}` has no box"));
            }
            for (i, b) in boxes.iter().enumerate() {
                if let Some(why) = box_problem(b.lo, b.hi, false) {
                    out.push(format!("room `{name}`, box {i}: {why}"));
                }
            }
        }
        for (i, portal) in self.portals.iter().enumerate() {
            let what = format!("portal {i} ({})", portal.between.join(" - "));
            if !(1..=2).contains(&portal.between.len()) || portal.between.first() == portal.between.get(1) {
                out.push(format!("portal {i}: `between` names two different rooms, or one room the portal leads out of"));
                continue;
            }
            if let Some(why) = box_problem(portal.lo, portal.hi, true) {
                out.push(format!("{what}: {why}"));
                continue;
            }
            for name in &portal.between {
                let Some(boxes) = self.rooms.get(name) else {
                    let hint = closest(name, self.rooms.keys().map(String::as_str)).map(|c| format!(" (did you mean `{c}`?)")).unwrap_or_default();
                    out.push(format!("{what}: no room `{name}`{hint}"));
                    continue;
                };
                let apart = boxes.iter().map(|b| box_to_box((b.lo, b.hi), (portal.lo, portal.hi))).fold(f32::INFINITY, f32::min);
                if apart > TOUCH {
                    out.push(format!("{what}: it is {apart:.1} m from the room `{name}`: a portal touches the rooms it joins"));
                }
            }
        }
        out
    }
}

impl ContentDef for PortalsDef {
    const KIND: &'static str = "portals";
    // Only the picture reads it: editing it never makes a replay diverge or a co-op handshake fail.
    const SIMULATION: bool = false;

    fn validate(&self, id: &str, refs: &mut Refs) {
        for problem in self.problems() {
            refs.error(problem);
        }
        refs.require::<LevelDef>(id, "the definition's id (a `portals` is named after its level)");
    }
}

/// A room as it stands in the world.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanRoom {
    /// The level instance.
    pub instance: u32,
    /// The level's content id.
    pub level: String,
    pub name: String,
    /// Its boxes, as world boxes (a level placed turned gets the boxes around its turned ones).
    pub boxes: Vec<(Vec3, Vec3)>,
    /// Its portals, by index.
    pub portals: Vec<usize>,
}

/// A portal as it stands in the world.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanPortal {
    pub from: usize,
    /// `None`: it leads out of the rooms.
    pub to: Option<usize>,
    pub corners: [Vec3; 8],
    pub lo: Vec3,
    pub hi: Vec3,
}

impl PlanPortal {
    /// The room on the other side from `room`.
    fn beyond(&self, room: usize) -> Option<usize> {
        if self.from == room {
            self.to
        } else {
            Some(self.from)
        }
    }

    /// The part of the window `through` the portal shows, if any of it is in the window.
    fn window(&self, eye: &Eye, through: Window) -> Option<Window> {
        // In it or at it: whatever the eye sees, it sees past it.
        if point_to_box(eye.at, self.lo, self.hi) <= REACH {
            return Some(through);
        }
        let (mut lo, mut hi) = (Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY));
        let (mut front, mut behind) = (false, false);
        for corner in self.corners {
            let clip = eye.clip_from_world * corner.extend(1.0);
            if clip.w <= BEHIND {
                behind = true;
            } else {
                front = true;
                let at = clip.truncate().truncate() / clip.w;
                (lo, hi) = (lo.min(at), hi.max(at));
            }
        }
        if !front {
            return None;
        }
        if behind {
            // It crosses the eye's own plane: its outline on the screen has no bound.
            return Some(through);
        }
        let shown = Window { lo: (lo - PAD).max(through.lo), hi: (hi + PAD).min(through.hi) };
        shown.lo.cmplt(shown.hi).all().then_some(shown)
    }
}

/// A part of the screen, in NDC (-1 to 1 each way).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Window {
    lo: Vec2,
    hi: Vec2,
}

impl Window {
    const WHOLE: Self = Self { lo: Vec2::splat(-1.0), hi: Vec2::splat(1.0) };

    fn holds(&self, other: &Window) -> bool {
        self.lo.cmple(other.lo).all() && self.hi.cmpge(other.hi).all()
    }
}

/// Where a camera looks from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Eye {
    pub at: Vec3,
    pub clip_from_world: Mat4,
}

/// What one eye sees of a [`Plan`].
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Seen {
    /// Why everything is seen, when it is: nothing is left out then, whatever `rooms` says.
    pub everything: Option<&'static str>,
    /// For each room of the plan, whether it is seen.
    pub rooms: Vec<bool>,
    /// The rooms the eye is in.
    pub inside: Vec<usize>,
}

impl Seen {
    fn all(why: &'static str) -> Self {
        Self { everything: Some(why), ..default() }
    }

    /// Whether what stands in these rooms is drawn: one of them is seen, or it stands in none, or everything is.
    pub fn shows(&self, rooms: &[u16]) -> bool {
        self.everything.is_some() || rooms.is_empty() || rooms.iter().any(|r| self.rooms.get(*r as usize).copied().unwrap_or(true))
    }
}

/// The rooms and portals of every level that stands and has a `portals` definition, in the world.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Plan {
    pub rooms: Vec<PlanRoom>,
    pub portals: Vec<PlanPortal>,
}

impl Plan {
    /// Adds a level's rooms, placed by `at`.
    pub fn add_level(&mut self, instance: u32, level: &str, def: &PortalsDef, at: Transform) {
        let matrix = at.to_matrix();
        let corners = |lo: Vec3, hi: Vec3| -> [Vec3; 8] {
            std::array::from_fn(|i| {
                matrix.transform_point3(Vec3::new(
                    if i & 1 == 0 { lo.x } else { hi.x },
                    if i & 2 == 0 { lo.y } else { hi.y },
                    if i & 4 == 0 { lo.z } else { hi.z },
                ))
            })
        };
        let around = |corners: &[Vec3; 8]| {
            corners.iter().fold((Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)), |(lo, hi), c| (lo.min(*c), hi.max(*c)))
        };
        let first = self.rooms.len();
        let index: BTreeMap<&str, usize> = def.rooms.keys().enumerate().map(|(i, name)| (name.as_str(), first + i)).collect();
        for (name, boxes) in &def.rooms {
            let boxes = boxes.iter().map(|b| around(&corners(b.lo, b.hi))).collect();
            self.rooms.push(PlanRoom { instance, level: level.to_owned(), name: name.clone(), boxes, portals: Vec::new() });
        }
        for portal in &def.portals {
            // (A definition with a problem is not in the database; a name that is not a room is skipped all the same.)
            let Some(&from) = portal.between.first().and_then(|n| index.get(n.as_str())) else {
                continue;
            };
            let to = match portal.between.get(1) {
                Some(name) => match index.get(name.as_str()) {
                    Some(&to) => Some(to),
                    None => continue,
                },
                None => None,
            };
            let corners = corners(portal.lo, portal.hi);
            let (lo, hi) = around(&corners);
            let at = self.portals.len();
            self.portals.push(PlanPortal { from, to, corners, lo, hi });
            self.rooms[from].portals.push(at);
            if let Some(to) = to {
                self.rooms[to].portals.push(at);
            }
        }
    }

    /// The rooms a world box touches, into `out` (emptied first).
    pub fn rooms_of(&self, lo: Vec3, hi: Vec3, out: &mut Vec<u16>) {
        out.clear();
        for (i, room) in self.rooms.iter().enumerate() {
            if room.boxes.iter().any(|b| lo.cmple(b.1).all() && hi.cmpge(b.0).all()) {
                out.push(i as u16);
            }
        }
    }

    /// The rooms a sphere reaches (a lamp's light), into `out` (emptied first).
    pub fn rooms_in_reach(&self, centre: Vec3, radius: f32, out: &mut Vec<u16>) {
        out.clear();
        for (i, room) in self.rooms.iter().enumerate() {
            if room.boxes.iter().any(|b| point_to_box(centre, b.0, b.1) <= radius) {
                out.push(i as u16);
            }
        }
    }

    /// The rooms `eye` sees: those it is in, and those seen through the portals in its view, room after room.
    pub fn see(&self, eye: &Eye) -> Seen {
        if self.rooms.is_empty() {
            return Seen::all("no level that stands has rooms");
        }
        let inside: Vec<usize> =
            (0..self.rooms.len()).filter(|r| self.rooms[*r].boxes.iter().any(|b| point_to_box(eye.at, b.0, b.1) <= REACH)).collect();
        if inside.is_empty() {
            return Seen::all("the eye is in no room");
        }
        let mut seen = Seen { everything: None, rooms: vec![false; self.rooms.len()], inside };
        // The windows each room was already walked with: a room is walked again only through a window none of them holds.
        let mut walked: Vec<Vec<Window>> = vec![Vec::new(); self.rooms.len()];
        let mut todo: Vec<(usize, Window)> = seen.inside.iter().map(|r| (*r, Window::WHOLE)).collect();
        let mut visits = 0;
        while let Some((room, window)) = todo.pop() {
            if walked[room].iter().any(|w| w.holds(&window)) {
                continue;
            }
            walked[room].push(window);
            seen.rooms[room] = true;
            visits += 1;
            if visits > MAX_VISITS {
                seen.everything = Some("too many portals see each other");
                break;
            }
            for &o in &self.rooms[room].portals {
                let portal = &self.portals[o];
                let Some(through) = portal.window(eye, window) else {
                    continue;
                };
                match portal.beyond(room) {
                    Some(next) => todo.push((next, through)),
                    None => {
                        seen.everything = Some("a portal out of the rooms is in view");
                        return seen;
                    }
                }
            }
        }
        seen
    }
}

/// The world box of a box `centre` ± `half` under `matrix`.
#[cfg_attr(not(feature = "render"), allow(dead_code, reason = "only a picture places bounds"))]
fn world_box(matrix: &bevy::math::Affine3A, centre: Vec3A, half: Vec3A) -> (Vec3, Vec3) {
    let middle = matrix.transform_point3a(centre);
    let reach = matrix.matrix3.abs() * half;
    ((middle - reach).into(), (middle + reach).into())
}

pub(crate) fn register(world: &mut World) {
    register_tool(world, "portals", Scope::Player, ToolKind::Query, portals);
    // Picture only, like `baked_light_set`: not journaled or recorded.
    register_tool(world, "portals_set", Scope::Dev, ToolKind::Query, portals_set);
}

/// Turns leaving out what no camera sees on or off (the picture is the same either way: it is there to compare
/// frame times, and to check that it is the same).
#[derive(Deserialize, JsonSchema, Default)]
pub struct PortalsSetArgs {
    pub on: bool,
}

/// The levels' rooms and what each camera sees of them now: the rooms each level's `portals` definition names, and
/// in a drawn game, for each 3D camera, the rooms its eye is in, the rooms it sees and how many meshes were left
/// out of its view, and how many lamps and light probes are hidden because their light reaches no room in sight.
fn portals(In(_): In<Call<NoArgs>>, world: &World) -> ToolResult {
    let db = world.get_resource::<ContentDb>().ok_or("no content database")?;
    let mut out = Vec::new();
    let ids: Vec<&str> = db.peek_ids::<PortalsDef>().collect();
    out.push(format!("portals: {} levels have rooms", ids.len()));
    for id in ids {
        let Some(def) = db.peek::<PortalsDef>(id) else {
            continue;
        };
        let out_of = def.portals.iter().filter(|o| o.between.len() == 1).count();
        out.push(format!("  {id}: {} rooms, {} portals ({out_of} out of the rooms)", def.rooms.len(), def.portals.len()));
    }
    out.extend(drawn_lines(world));
    Ok(out.join("\n"))
}

fn portals_set(In(call): In<Call<PortalsSetArgs>>, world: &mut World) -> ToolResult {
    set_on(world, call.args.on)
}

#[cfg(not(feature = "render"))]
fn drawn_lines(_: &World) -> Vec<String> {
    vec!["  nothing is left out (no picture in this game)".to_owned()]
}

#[cfg(not(feature = "render"))]
fn set_on(_: &mut World, _: bool) -> ToolResult {
    Err("no picture in this game: there is nothing to leave out".to_owned())
}

#[cfg(feature = "render")]
fn drawn_lines(world: &World) -> Vec<String> {
    render::lines(world)
}

#[cfg(feature = "render")]
fn set_on(world: &mut World, on: bool) -> ToolResult {
    let mut sight = world.get_resource_mut::<RoomSight>().ok_or("no picture in this game: there is nothing to leave out")?;
    if sight.on != on {
        sight.on = on;
    }
    Ok(format!("what no camera sees is {}", if on { "left out" } else { "drawn" }))
}

#[cfg(feature = "render")]
pub(crate) use render::plugin as render_plugin;
#[cfg(feature = "render")]
pub use render::{InRooms, RoomSight, RoomView};

#[cfg(feature = "render")]
mod render {
    use std::any::TypeId;

    use bevy::camera::primitives::Aabb;
    use bevy::camera::visibility::{NoFrustumCulling, VisibilitySystems, VisibleEntities};
    use bevy::camera::CameraUpdateSystems;
    use bevy::ecs::entity::EntityHashSet;
    use bevy::light::{LightProbe, PointLight, SpotLight};
    use bevy::prelude::*;
    use bevy::transform::TransformSystems;
    use shards_content::ContentDb;
    use shards_light::LightPicture;
    use shards_motion::Noclip;

    use super::{world_box, Eye, Plan, PortalsDef, Seen};
    use crate::baked::BakedPicture;
    use crate::spawn::LevelInstances;

    /// What the cameras see of the levels' rooms, and whether what they do not see is left out. The picture's: in no
    /// snapshot or replay.
    #[derive(Resource, Debug)]
    pub struct RoomSight {
        /// Whether what no camera sees is left out. A game or the `portals_set` tool turns it off to compare.
        pub on: bool,
        plan: Plan,
        /// Counts the plans: what a mesh's [`InRooms`] says is of one plan.
        stamp: u32,
        views: Vec<RoomView>,
        /// The lamps and probes this module hid, to show again (never one a game hid itself).
        hidden: EntityHashSet,
        lamps: (usize, usize),
        probes: (usize, usize),
    }

    impl Default for RoomSight {
        fn default() -> Self {
            Self { on: true, plan: Plan::default(), stamp: 0, views: Vec::new(), hidden: EntityHashSet::default(), lamps: (0, 0), probes: (0, 0) }
        }
    }

    impl RoomSight {
        /// The rooms and portals of the levels that stand.
        pub fn plan(&self) -> &Plan {
            &self.plan
        }

        /// What each 3D camera saw in the last frame.
        pub fn views(&self) -> &[RoomView] {
            &self.views
        }
    }

    /// What one camera saw in the last frame.
    #[derive(Clone, Debug)]
    pub struct RoomView {
        pub camera: Entity,
        pub seen: Seen,
        /// The meshes taken out of its view.
        pub left_out: usize,
    }

    /// The rooms a mesh's bounds touch (indices into the plan it was placed in). On every mesh with bounds while a
    /// level with rooms stands; a mesh that touches no room is never left out.
    #[derive(Component, Clone, Debug, Default)]
    pub struct InRooms {
        stamp: u32,
        rooms: Vec<u16>,
    }

    pub(crate) fn plugin(app: &mut App) {
        app.init_resource::<RoomSight>();
        app.add_systems(
            PostUpdate,
            (
                // With this frame's poses and projection, before visibility is worked out: a lamp hidden here is out of
                // this frame, and a camera that was just moved (a teleport, a cut) sees by where it is now.
                (plan_rooms, place_in_rooms, see_rooms)
                    .chain()
                    .after(TransformSystems::Propagate)
                    .after(CameraUpdateSystems)
                    .before(VisibilitySystems::VisibilityPropagate),
                // After Bevy listed what each camera's frustum holds, before anything draws by the list.
                leave_out_unseen.after(VisibilitySystems::CheckVisibility),
            ),
        );
    }

    /// `PostUpdate`: the plan is of the levels that stand and their definitions as they are.
    fn plan_rooms(mut sight: ResMut<RoomSight>, instances: Option<Res<LevelInstances>>, db: Option<Res<ContentDb>>) {
        let (Some(instances), Some(db)) = (instances, db) else {
            return;
        };
        if !instances.is_changed() && !db.is_changed() && !sight.is_added() {
            return;
        }
        let mut plan = Plan::default();
        for instance in instances.iter() {
            if let Some(def) = db.peek::<PortalsDef>(&instance.label) {
                plan.add_level(instance.id, &instance.label, def, instance.at);
            }
        }
        if plan != sight.plan {
            sight.plan = plan;
            sight.stamp = sight.stamp.wrapping_add(1);
        }
    }

    type Meshes<'w, 's> = Query<'w, 's, (Entity, Ref<'static, GlobalTransform>, Ref<'static, Aabb>, Option<&'static mut InRooms>), With<Mesh3d>>;

    /// `PostUpdate`: each mesh with bounds knows the rooms it touches: worked out when it appears, when it moves, and
    /// for all of them when the plan changes.
    fn place_in_rooms(mut commands: Commands, sight: Res<RoomSight>, mut last: Local<Option<u32>>, mut meshes: Meshes, mut scratch: Local<Vec<u16>>) {
        if sight.plan.rooms.is_empty() {
            return;
        }
        let all = *last != Some(sight.stamp);
        *last = Some(sight.stamp);
        for (entity, at, bounds, placed) in &mut meshes {
            if !(all || placed.is_none() || at.is_changed() || bounds.is_changed()) {
                continue;
            }
            let (lo, hi) = world_box(&at.affine(), bounds.center, bounds.half_extents);
            sight.plan.rooms_of(lo, hi, &mut scratch);
            match placed {
                Some(mut placed) => {
                    if placed.stamp != sight.stamp || placed.rooms != *scratch {
                        placed.stamp = sight.stamp;
                        placed.rooms.clone_from(&scratch);
                    }
                }
                None => {
                    commands.entity(entity).try_insert(InRooms { stamp: sight.stamp, rooms: scratch.clone() });
                }
            }
        }
    }

    type Lamps<'w, 's> = Query<
        'w,
        's,
        (Entity, &'static GlobalTransform, Option<&'static PointLight>, Option<&'static SpotLight>, &'static mut Visibility),
        With<LightPicture>,
    >;
    type Probes<'w, 's> =
        Query<'w, 's, (Entity, &'static GlobalTransform, &'static mut Visibility), (With<BakedPicture>, With<LightProbe>, Without<LightPicture>)>;

    /// Shows or hides one lamp or probe: hidden only from `Inherited`, shown again only when this module hid it.
    fn show(entity: Entity, in_sight: bool, visibility: &mut Mut<Visibility>, hidden: &mut EntityHashSet, still: &mut EntityHashSet) -> bool {
        if in_sight {
            if hidden.contains(&entity) && **visibility == Visibility::Hidden {
                **visibility = Visibility::Inherited;
            }
            return false;
        }
        if hidden.contains(&entity) && **visibility == Visibility::Hidden {
            still.insert(entity);
            return true;
        }
        if **visibility == Visibility::Inherited {
            **visibility = Visibility::Hidden;
            still.insert(entity);
            return true;
        }
        false
    }

    /// `PostUpdate`, before visibility is worked out: what each 3D camera sees of the rooms; a content light whose
    /// range reaches rooms and none that any camera sees is hidden, and a baked probe whose box touches rooms and none
    /// that is seen.
    fn see_rooms(
        mut sight: ResMut<RoomSight>,
        cameras: Query<(Entity, &Camera, &GlobalTransform), With<Camera3d>>,
        mut lamps: Lamps,
        mut probes: Probes,
        flying: Query<(), With<Noclip>>,
        mut rooms: Local<Vec<u16>>,
    ) {
        let sight = &mut *sight;
        sight.views.clear();
        // (Nothing was ever hidden and no level has rooms: a game without `portals` content pays for an empty loop.)
        if sight.plan.rooms.is_empty() && sight.hidden.is_empty() {
            return;
        }
        for (camera, settings, at) in &cameras {
            if !settings.is_active {
                continue;
            }
            let seen = if !sight.on {
                Seen { everything: Some("turned off"), ..default() }
            } else if !flying.is_empty() {
                // A developer's body in a wall or behind one: its eye is where no player's can be.
                Seen { everything: Some("a body flies through the walls (`noclip`)"), ..default() }
            } else {
                sight.plan.see(&Eye { at: at.translation(), clip_from_world: settings.clip_from_view() * at.to_matrix().inverse() })
            };
            sight.views.push(RoomView { camera, seen, left_out: 0 });
        }
        let (plan, views) = (&sight.plan, &sight.views);
        // In sight: some camera sees a room it reaches (or everything), or it reaches no room at all.
        let in_sight = |rooms: &[u16]| views.is_empty() || views.iter().any(|v| v.seen.shows(rooms));
        let mut still = EntityHashSet::default();
        sight.lamps = (0, 0);
        for (entity, at, point, spot, mut visibility) in &mut lamps {
            // (A spot's light is inside the sphere of its range.)
            let Some(range) = point.map(|p| p.range).or(spot.map(|s| s.range)) else {
                continue;
            };
            plan.rooms_in_reach(at.translation(), range, &mut rooms);
            sight.lamps.1 += 1;
            sight.lamps.0 += usize::from(show(entity, in_sight(&rooms), &mut visibility, &mut sight.hidden, &mut still));
        }
        sight.probes = (0, 0);
        for (entity, at, mut visibility) in &mut probes {
            // A probe's box is the unit cube under its transform.
            let (lo, hi) = world_box(&at.affine(), Vec3A::ZERO, Vec3A::splat(0.5));
            plan.rooms_of(lo, hi, &mut rooms);
            sight.probes.1 += 1;
            sight.probes.0 += usize::from(show(entity, in_sight(&rooms), &mut visibility, &mut sight.hidden, &mut still));
        }
        sight.hidden = still;
    }

    /// `PostUpdate`, after Bevy listed what each camera's frustum holds: a mesh that touches only rooms the camera
    /// does not see leaves the camera's list (and no other: a lamp's shadow view still draws it).
    fn leave_out_unseen(mut sight: ResMut<RoomSight>, mut cameras: Query<&mut VisibleEntities>, placed: Query<&InRooms, Without<NoFrustumCulling>>) {
        let sight = &mut *sight;
        let stamp = sight.stamp;
        for view in &mut sight.views {
            if view.seen.everything.is_some() {
                continue;
            }
            let Ok(mut visible) = cameras.get_mut(view.camera) else {
                continue;
            };
            // (Kept in order: Bevy compares the lists of two frames by walking both.)
            let list = visible.get_mut(TypeId::of::<Mesh3d>());
            let before = list.len();
            // (A mesh that is not placed, was placed in an older plan, or is drawn whatever its bounds, is drawn.)
            list.retain(|mesh| placed.get(*mesh).map_or(true, |p| p.stamp != stamp || view.seen.shows(&p.rooms)));
            view.left_out = before - list.len();
        }
    }

    /// The `portals` query's lines of a drawn game.
    pub(super) fn lines(world: &World) -> Vec<String> {
        let Some(sight) = world.get_resource::<RoomSight>() else {
            return vec!["  nothing is left out (no picture in this game)".to_owned()];
        };
        let plan = &sight.plan;
        let name = |room: usize| plan.rooms.get(room).map_or_else(|| "?".to_owned(), |r| format!("{}/{}", r.level, r.name));
        let mut out = vec![format!(
            "  what no camera sees is {} · {} rooms and {} portals stand",
            if sight.on { "left out" } else { "drawn (turned off)" },
            plan.rooms.len(),
            plan.portals.len()
        )];
        for view in &sight.views {
            let camera = world.get::<Name>(view.camera).map_or_else(|| format!("{:?}", view.camera), |n| n.as_str().to_owned());
            let inside: Vec<String> = view.seen.inside.iter().map(|r| name(*r)).collect();
            match view.seen.everything {
                Some(why) => out.push(format!("  camera `{camera}`: sees everything ({why})")),
                None => {
                    let seen: Vec<String> = (0..plan.rooms.len()).filter(|r| view.seen.rooms[*r]).map(name).collect();
                    out.push(format!(
                        "  camera `{camera}`: in {} · sees {} of {} rooms ({}) · {} meshes left out of its view",
                        inside.join(", "),
                        seen.len(),
                        plan.rooms.len(),
                        seen.join(", "),
                        view.left_out
                    ));
                }
            }
        }
        out.push(format!("  lamps hidden: {} of {} · baked probes hidden: {} of {}", sight.lamps.0, sight.lamps.1, sight.probes.0, sight.probes.1));
        out
    }

    #[cfg(test)]
    mod tests {
        use bevy::camera::ComputedCameraValues;
        use bevy::ecs::system::RunSystemOnce;

        use super::super::tests::{perspective, three_rooms};
        use super::*;

        /// A camera as the projection systems would leave it (none runs in these worlds).
        fn eye_at(at: Vec3, toward: Vec3) -> (Camera, GlobalTransform) {
            let clip_from_view = perspective(std::f32::consts::FRAC_PI_2, 16.0 / 9.0, 0.1);
            let camera = Camera { computed: ComputedCameraValues { clip_from_view, ..default() }, ..default() };
            (camera, GlobalTransform::from(Transform::from_translation(at).looking_at(toward, Vec3::Y)))
        }

        /// A world with the three rooms' plan, and a camera that saw `seen` of it: the walk has its own tests, these
        /// test what is done with what it finds.
        fn world_seeing(seen: Seen) -> (World, Entity) {
            let mut world = World::new();
            let mut plan = Plan::default();
            plan.add_level(1, "row", &three_rooms(), Transform::IDENTITY);
            let camera = world.spawn(VisibleEntities::default()).id();
            let mut sight = RoomSight { plan, stamp: 7, ..default() };
            sight.views.push(RoomView { camera, seen, left_out: 0 });
            world.insert_resource(sight);
            (world, camera)
        }

        fn in_rooms(world: &mut World, rooms: &[u16]) -> Entity {
            world.spawn(InRooms { stamp: 7, rooms: rooms.to_vec() }).id()
        }

        #[test]
        fn a_mesh_in_rooms_the_camera_does_not_see_leaves_its_list_and_the_order_stays() {
            let (mut world, camera) = world_seeing(Seen { everything: None, rooms: vec![true, true, false], inside: vec![0] });
            let near = in_rooms(&mut world, &[0]);
            let far = in_rooms(&mut world, &[2]);
            let between = in_rooms(&mut world, &[1, 2]);
            let nowhere = in_rooms(&mut world, &[]);
            let unplaced = world.spawn_empty().id();
            let stale = world.spawn(InRooms { stamp: 6, rooms: vec![2] }).id();
            let mut all = [near, far, between, nowhere, unplaced, stale];
            all.sort_unstable();
            world.get_mut::<VisibleEntities>(camera).unwrap().get_mut(TypeId::of::<Mesh3d>()).extend(all.iter().copied());
            world.run_system_once(leave_out_unseen).unwrap();
            let kept = world.get::<VisibleEntities>(camera).unwrap().get(TypeId::of::<Mesh3d>()).to_vec();
            let want: Vec<Entity> = all.iter().copied().filter(|e| *e != far).collect();
            assert_eq!(
                kept, want,
                "only the mesh that touches no seen room is gone: one in two rooms, one in none, one not placed and one placed in an older plan stay"
            );
            assert_eq!(world.resource::<RoomSight>().views()[0].left_out, 1);
        }

        #[test]
        fn a_camera_that_sees_everything_keeps_its_whole_list() {
            let (mut world, camera) = world_seeing(Seen { everything: Some("the eye is in no room"), ..default() });
            let far = in_rooms(&mut world, &[2]);
            world.get_mut::<VisibleEntities>(camera).unwrap().get_mut(TypeId::of::<Mesh3d>()).push(far);
            world.run_system_once(leave_out_unseen).unwrap();
            assert_eq!(world.get::<VisibleEntities>(camera).unwrap().get(TypeId::of::<Mesh3d>()), [far]);
        }

        #[test]
        fn a_lamp_whose_light_reaches_no_seen_room_is_hidden_and_shown_again_and_a_games_own_hiding_is_left() {
            let mut world = World::new();
            let mut plan = Plan::default();
            plan.add_level(1, "row", &three_rooms(), Transform::IDENTITY);
            world.insert_resource(RoomSight { plan, stamp: 1, ..default() });
            let owner = world.spawn_empty().id();
            let lamp = |world: &mut World, x: f32, range: f32, visibility: Visibility| {
                world.spawn((LightPicture { owner }, PointLight { range, ..default() }, GlobalTransform::from_xyz(x, 1.0, 1.0), visibility)).id()
            };
            // The rooms stand at x 0..4, 4..8 and 8..12; the eye is in the first and looks away from the door.
            let near = lamp(&mut world, 2.0, 3.0, Visibility::Inherited);
            let far = lamp(&mut world, 10.0, 1.5, Visibility::Inherited);
            let far_reaching = lamp(&mut world, 10.0, 8.0, Visibility::Inherited);
            let games_own = lamp(&mut world, 2.0, 3.0, Visibility::Hidden);
            let in_no_room = lamp(&mut world, 60.0, 1.5, Visibility::Inherited);
            let camera = world.spawn((Camera3d::default(), eye_at(Vec3::new(1.0, 1.0, 1.0), Vec3::new(-5.0, 1.0, 1.0)))).id();
            let look = |world: &mut World, e: Entity| *world.get::<Visibility>(e).unwrap();
            world.run_system_once(see_rooms).unwrap();
            assert_eq!(
                world.resource::<RoomSight>().views()[0].seen.rooms,
                [true, false, false],
                "{:?}",
                world.resource::<RoomSight>().views()[0].seen
            );
            assert_eq!(
                [
                    look(&mut world, near),
                    look(&mut world, far),
                    look(&mut world, far_reaching),
                    look(&mut world, games_own),
                    look(&mut world, in_no_room)
                ],
                [Visibility::Inherited, Visibility::Hidden, Visibility::Inherited, Visibility::Hidden, Visibility::Inherited],
                "the lamp two rooms away is hidden unless its light reaches the room in sight; one outside the rooms is left alone"
            );
            assert_eq!(world.resource::<RoomSight>().lamps, (1, 5));
            // The eye leaves the rooms (a free camera): everything is seen, and only what this module hid is shown.
            *world.get_mut::<GlobalTransform>(camera).unwrap() = GlobalTransform::from_xyz(0.0, 50.0, 0.0);
            world.run_system_once(see_rooms).unwrap();
            assert_eq!([look(&mut world, far), look(&mut world, games_own)], [Visibility::Inherited, Visibility::Hidden]);
            assert_eq!(world.resource::<RoomSight>().lamps, (0, 5));
            // Turned off, nothing is hidden.
            *world.get_mut::<GlobalTransform>(camera).unwrap() = eye_at(Vec3::new(1.0, 1.0, 1.0), Vec3::new(-5.0, 1.0, 1.0)).1;
            world.run_system_once(see_rooms).unwrap();
            assert_eq!(look(&mut world, far), Visibility::Hidden);
            world.resource_mut::<RoomSight>().on = false;
            world.run_system_once(see_rooms).unwrap();
            assert_eq!(look(&mut world, far), Visibility::Inherited);
            // A body flying through the walls: nothing is hidden either, whoever's eye it is.
            world.resource_mut::<RoomSight>().on = true;
            world.run_system_once(see_rooms).unwrap();
            assert_eq!(look(&mut world, far), Visibility::Hidden);
            world.spawn(Noclip::default());
            world.run_system_once(see_rooms).unwrap();
            assert_eq!(look(&mut world, far), Visibility::Inherited);
            assert_eq!(world.resource::<RoomSight>().views()[0].seen.everything, Some("a body flies through the walls (`noclip`)"));
        }

        #[test]
        fn a_mesh_is_placed_in_the_rooms_its_bounds_touch_and_again_when_it_moves() {
            let mut world = World::new();
            let mut plan = Plan::default();
            plan.add_level(1, "row", &three_rooms(), Transform::IDENTITY);
            world.insert_resource(RoomSight { plan, stamp: 1, ..default() });
            let bounds = Aabb::from_min_max(Vec3::splat(-0.5), Vec3::splat(0.5));
            let mesh = world.spawn((Mesh3d::default(), bounds, GlobalTransform::from_xyz(2.0, 1.0, 1.0))).id();
            let outside = world.spawn((Mesh3d::default(), bounds, GlobalTransform::from_xyz(2.0, 40.0, 1.0))).id();
            let mut place = bevy::ecs::system::IntoSystem::into_system(place_in_rooms);
            place.initialize(&mut world);
            let mut run = |world: &mut World| {
                place.run((), world).unwrap();
                place.apply_deferred(world);
            };
            run(&mut world);
            assert_eq!((world.get::<InRooms>(mesh).unwrap().rooms.clone(), world.get::<InRooms>(outside).unwrap().rooms.clone()), (vec![0], vec![]));
            // It moves into the doorway between the first two rooms.
            *world.get_mut::<GlobalTransform>(mesh).unwrap() = GlobalTransform::from_xyz(4.0, 1.0, 1.0);
            run(&mut world);
            assert_eq!(world.get::<InRooms>(mesh).unwrap().rooms, [0, 1]);
        }

        /// With Bevy's own visibility systems in the schedule (and nothing that draws): the camera's list is the one
        /// Bevy made this frame, less the mesh that stands in a room the eye does not see.
        #[test]
        fn a_mesh_out_of_sight_leaves_the_list_bevys_own_check_made() {
            let mut app = App::new();
            app.add_plugins((
                bevy::app::TaskPoolPlugin::default(),
                bevy::transform::TransformPlugin,
                bevy::asset::AssetPlugin::default(),
                bevy::camera::CameraPlugin,
            ));
            app.init_asset::<Mesh>().init_asset::<bevy::mesh::skinning::SkinnedMeshInverseBindposes>();
            plugin(&mut app);
            let mut plan = Plan::default();
            plan.add_level(1, "row", &three_rooms(), Transform::IDENTITY);
            let mut sight = app.world_mut().resource_mut::<RoomSight>();
            sight.plan = plan;
            sight.stamp = 1;
            // The eye stands in the first room by its side wall and looks out through it, the doorway to the second
            // room behind its shoulder: the frustum holds a mesh in that wall of the first room, and a long one that
            // reaches from far out into the wall of the second.
            let at = Vec3::new(3.0, 1.5, 0.2);
            let (settings, _) = eye_at(at, at + Vec3::NEG_Z);
            let projection =
                Projection::Perspective(PerspectiveProjection { fov: std::f32::consts::FRAC_PI_2, aspect_ratio: 16.0 / 9.0, near: 0.1, ..default() });
            let turned = |toward: Vec3| Transform::from_translation(at).looking_at(toward, Vec3::Y);
            let camera = app.world_mut().spawn((Camera3d::default(), settings, projection, turned(at + Vec3::NEG_Z))).id();
            let bounds = Aabb::from_min_max(Vec3::splat(-0.25), Vec3::splat(0.25));
            let long = Aabb::from_min_max(Vec3::new(-0.25, -0.25, -1.0), Vec3::new(0.25, 0.25, 1.0));
            let here = app.world_mut().spawn((Mesh3d::default(), bounds, Transform::from_xyz(3.0, 1.5, -0.2))).id();
            let there = app.world_mut().spawn((Mesh3d::default(), long, Transform::from_xyz(4.6, 1.5, -0.9))).id();
            let listed = |app: &App| {
                let mut list = app.world().get::<VisibleEntities>(camera).unwrap().get(TypeId::of::<Mesh3d>()).to_vec();
                list.sort_unstable();
                list
            };
            let mut both = vec![here, there];
            both.sort_unstable();

            app.update();
            assert_eq!(
                (app.world().get::<InRooms>(here).unwrap().rooms.clone(), app.world().get::<InRooms>(there).unwrap().rooms.clone()),
                (vec![0], vec![1])
            );
            assert_eq!(app.world().resource::<RoomSight>().views()[0].seen.rooms, [true, false, false]);
            assert_eq!(listed(&app), [here], "the mesh by the second room is in the frustum and out of sight");
            assert_eq!(app.world().resource::<RoomSight>().views()[0].left_out, 1);
            assert!(
                app.world().get::<ViewVisibility>(there).unwrap().get(),
                "Bevy's own check found it in the frustum: a lamp's shadow view still draws it"
            );

            // Turned off: the list is Bevy's.
            app.world_mut().resource_mut::<RoomSight>().on = false;
            app.update();
            assert_eq!(listed(&app), both);
            app.world_mut().resource_mut::<RoomSight>().on = true;
            app.update();
            assert_eq!(listed(&app), [here]);

            // The eye steps back and turns to the doorway: the second room is in sight, and so is the mesh by it.
            *app.world_mut().get_mut::<Transform>(camera).unwrap() = Transform::from_xyz(3.0, 1.5, 1.9).looking_at(Vec3::new(4.0, 1.5, 1.0), Vec3::Y);
            app.update();
            assert_eq!(app.world().resource::<RoomSight>().views()[0].seen.rooms, [true, true, false]);
            assert!(listed(&app).contains(&there), "{:?}", listed(&app));
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Three rooms in a row along x, 4 m each, 3 m high and 2 m deep, with a doorway 1 m wide in each wall between
    /// them, at z 0.5..1.5.
    pub(crate) fn three_rooms() -> PortalsDef {
        ron::from_str(
            r#"(
                rooms: {
                    "a": [(lo: (0.0, 0.0, 0.0), hi: (4.0, 3.0, 2.0))],
                    "b": [(lo: (4.0, 0.0, 0.0), hi: (8.0, 3.0, 2.0))],
                    "c": [(lo: (8.0, 0.0, 0.0), hi: (12.0, 3.0, 2.0))],
                },
                portals: [
                    (between: ["a", "b"], lo: (3.9, 0.0, 0.5), hi: (4.1, 2.0, 1.5)),
                    (between: ["b", "c"], lo: (7.9, 0.0, 0.5), hi: (8.1, 2.0, 1.5)),
                ],
            )"#,
        )
        .unwrap()
    }

    fn plan_of(def: &PortalsDef) -> Plan {
        let mut plan = Plan::default();
        plan.add_level(1, "row", def, Transform::IDENTITY);
        plan
    }

    fn eye(at: Vec3, toward: Vec3) -> Eye {
        let view = Transform::from_translation(at).looking_at(toward, Vec3::Y).to_matrix().inverse();
        Eye { at, clip_from_world: perspective(std::f32::consts::FRAC_PI_2, 16.0 / 9.0, 0.1) * view }
    }

    /// A perspective projection as Bevy's cameras make it: reverse depth, no far plane.
    pub(crate) fn perspective(fov_y: f32, aspect: f32, near: f32) -> Mat4 {
        let f = 1.0 / bevy::math::ops::tan(0.5 * fov_y);
        Mat4::from_cols(
            Vec4::new(f / aspect, 0.0, 0.0, 0.0),
            Vec4::new(0.0, f, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 0.0, -1.0),
            Vec4::new(0.0, 0.0, near, 0.0),
        )
    }

    #[test]
    fn rooms_are_seen_through_the_portals_in_view_and_no_further() {
        let plan = plan_of(&three_rooms());
        // From the first room's far end, looking down the row through both doorways.
        let seen = plan.see(&eye(Vec3::new(1.0, 1.5, 1.0), Vec3::new(11.0, 1.5, 1.0)));
        assert_eq!((seen.everything, seen.rooms.clone(), seen.inside.clone()), (None, vec![true, true, true], vec![0]));
        // Looking away from the door: only the room the eye is in.
        let seen = plan.see(&eye(Vec3::new(1.0, 1.5, 1.0), Vec3::new(-9.0, 1.5, 1.0)));
        assert_eq!(seen.rooms, [true, false, false]);
        // From beside the first room's far wall, the first doorway is in view and the second is hidden by the wall
        // between the rooms: its outline on the screen does not meet the first's.
        let seen = plan.see(&eye(Vec3::new(3.0, 1.5, 1.9), Vec3::new(4.0, 1.5, 1.0)));
        assert_eq!(seen.rooms, [true, true, false], "{seen:?}");
        // What stands in the rooms is drawn by them.
        assert!(seen.shows(&[1]) && !seen.shows(&[2]) && seen.shows(&[1, 2]) && seen.shows(&[]));
    }

    #[test]
    fn an_eye_in_a_doorway_sees_both_rooms_and_one_in_no_room_sees_everything() {
        let plan = plan_of(&three_rooms());
        // In the doorway, looking back into the first room: the room behind is seen too (the eye is in both).
        let seen = plan.see(&eye(Vec3::new(4.0, 1.5, 1.0), Vec3::new(0.0, 1.5, 1.0)));
        assert_eq!((seen.inside.clone(), &seen.rooms[..2]), (vec![0, 1], &[true, true][..]));
        let seen = plan.see(&eye(Vec3::new(2.0, 30.0, 1.0), Vec3::new(2.0, 0.0, 1.0)));
        assert_eq!(seen.everything, Some("the eye is in no room"));
        assert!(seen.shows(&[2]));
        assert_eq!(Plan::default().see(&eye(Vec3::ZERO, Vec3::X)).everything, Some("no level that stands has rooms"));
    }

    #[test]
    fn a_portal_out_of_the_rooms_shows_everything_only_while_it_is_in_view() {
        let mut def = three_rooms();
        def.portals.push(Portal { between: vec!["c".into()], lo: Vec3::new(11.9, 0.0, 0.5), hi: Vec3::new(12.1, 2.0, 1.5) });
        let plan = plan_of(&def);
        let seen = plan.see(&eye(Vec3::new(1.0, 1.5, 1.0), Vec3::new(11.0, 1.5, 1.0)));
        assert_eq!(seen.everything, Some("a portal out of the rooms is in view"));
        let seen = plan.see(&eye(Vec3::new(1.0, 1.5, 1.0), Vec3::new(-9.0, 1.5, 1.0)));
        assert_eq!((seen.everything, seen.rooms), (None, vec![true, false, false]));
    }

    #[test]
    fn rooms_in_a_ring_are_walked_once() {
        // Four rooms around a pillar, each open to the next: the walk ends, and sees the two it looks at.
        let def: PortalsDef = ron::from_str(
            r#"(
                rooms: {
                    "n": [(lo: (0.0, 0.0, 4.0), hi: (8.0, 3.0, 8.0))],
                    "e": [(lo: (4.0, 0.0, 0.0), hi: (8.0, 3.0, 8.0))],
                    "s": [(lo: (0.0, 0.0, 0.0), hi: (8.0, 3.0, 4.0))],
                    "w": [(lo: (0.0, 0.0, 0.0), hi: (4.0, 3.0, 8.0))],
                },
                portals: [
                    (between: ["n", "e"], lo: (4.0, 0.0, 4.0), hi: (8.0, 3.0, 8.0)),
                    (between: ["e", "s"], lo: (4.0, 0.0, 0.0), hi: (8.0, 3.0, 4.0)),
                    (between: ["s", "w"], lo: (0.0, 0.0, 0.0), hi: (4.0, 3.0, 4.0)),
                    (between: ["w", "n"], lo: (0.0, 0.0, 4.0), hi: (4.0, 3.0, 8.0)),
                ],
            )"#,
        )
        .unwrap();
        assert!(def.problems().is_empty(), "{:?}", def.problems());
        let seen = plan_of(&def).see(&eye(Vec3::new(2.0, 1.5, 6.0), Vec3::new(6.0, 1.5, 6.0)));
        assert_eq!(seen.everything, None);
        assert!(seen.rooms.iter().all(|r| *r), "the portals are the rooms' own corners here: all four are seen");
    }

    #[test]
    fn a_level_placed_elsewhere_has_its_rooms_there() {
        let mut plan = Plan::default();
        plan.add_level(
            3,
            "row",
            &three_rooms(),
            Transform::from_xyz(100.0, 0.0, 0.0).with_rotation(Quat::from_rotation_y(std::f32::consts::FRAC_PI_2)),
        );
        // Turned a quarter about the vertical: the row runs along -z from x 100.
        let mut rooms = Vec::new();
        plan.rooms_of(Vec3::new(100.5, 1.0, -9.5), Vec3::new(101.5, 2.0, -8.5), &mut rooms);
        assert_eq!(rooms, [2]);
        plan.rooms_of(Vec3::new(100.5, 1.0, -4.5), Vec3::new(101.5, 2.0, -3.5), &mut rooms);
        assert_eq!(rooms, [0, 1], "a box across the wall between two rooms is in both");
        assert_eq!((plan.rooms[2].instance, plan.rooms[2].name.as_str()), (3, "c"));
        // A lamp in the middle room: its light reaches the rooms beside it from 2 m away, or it does not.
        plan.rooms_in_reach(Vec3::new(101.0, 1.0, -6.0), 2.5, &mut rooms);
        assert_eq!(rooms, [0, 1, 2]);
        plan.rooms_in_reach(Vec3::new(101.0, 1.0, -6.0), 1.5, &mut rooms);
        assert_eq!(rooms, [1]);
        plan.rooms_in_reach(Vec3::new(160.0, 1.0, -6.0), 1.5, &mut rooms);
        assert!(rooms.is_empty());
    }

    #[test]
    fn a_portals_definition_names_its_mistakes() {
        assert!(three_rooms().problems().is_empty(), "{:?}", three_rooms().problems());
        let bad: PortalsDef = ron::from_str(
            r#"(
                rooms: {
                    "hall": [(lo: (0.0, 0.0, 0.0), hi: (4.0, 3.0, 2.0))],
                    "flat": [(lo: (4.0, 0.0, 0.0), hi: (8.0, 0.0, 2.0))],
                    "none": [],
                },
                portals: [
                    (between: ["hall", "hal"], lo: (3.9, 0.0, 0.5), hi: (4.1, 2.0, 1.5)),
                    (between: ["hall", "hall"], lo: (3.9, 0.0, 0.5), hi: (4.1, 2.0, 1.5)),
                    (between: ["hall", "flat"], lo: (30.0, 0.0, 0.5), hi: (30.2, 2.0, 1.5)),
                    (between: ["hall"], lo: (0.0, 2.0, 0.5), hi: (0.0, 0.0, 1.5)),
                ],
            )"#,
        )
        .unwrap();
        let text = bad.problems().join("\n");
        for want in [
            "room `flat`, box 0: `lo` must be under `hi` on every axis",
            "room `none` has no box",
            "portal 0 (hall - hal): no room `hal` (did you mean `hall`?)",
            "portal 1: `between` names two different rooms, or one room the portal leads out of",
            "portal 2 (hall - flat): it is 26.0 m from the room `hall`: a portal touches the rooms it joins",
            "portal 3 (hall): `lo` must not be over `hi` on any axis",
        ] {
            assert!(text.contains(want), "{want}\n---\n{text}");
        }
        assert!(PortalsDef::default().problems()[0].starts_with("`rooms` is empty"));
    }
}
