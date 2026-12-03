//! # shards_content — the content database
//!
//! A game's numbers and definitions live in files, not code: attacks, weapons,
//! enemies, prefabs. Each kind is a Rust type implementing [`ContentDef`], registered
//! with [`ContentAppExt::add_content`]; its definitions live in
//! `<assets>/content/**/*.<kind>.ron`, one map of stable ids per file:
//!
//! ```ron
//! // assets/content/combat/attacks.attack.ron
//! {
//!     "sword": (windup: 0.15, recover: 0.25, damage: 25.0),
//!     "claw": (windup: 0.45, recover: 0.6, damage: 8.0),
//! }
//! ```
//!
//! - **Loading**: the folder loads through the asset server while the loading gate holds
//!   the simulation; then every file is parsed and the whole database validated
//!   (schema, duplicate ids, references between definitions). Problems are journaled
//!   with file, line and id; definitions that parsed are used anyway, also those next to
//!   a definition that did not (only a broken map, a syntax error or a bad id, drops its file).
//! - **Reading**: [`ContentDb::get`] or the [`Content`] system param. Gameplay never
//!   writes content. What the simulation reads is noted, and the replay check `content` covers
//!   only that ([`db`]); a reader that is not the simulation inside its scope uses
//!   [`ContentDb::peek`].
//! - **Hot reload** (`hot_reload` feature): an edited file is checked against the whole
//!   database; a clean edit is applied through the `content_apply` tool, recorded in
//!   the replay at its tick, and journaled: `content reloaded: combat/attacks.attack.ron
//!   (1 definition changed)`. A broken edit is journaled and the previous version kept: a
//!   file applies whole, so one broken definition keeps the previous version of all of its file.
//!   While a module holds content ([`ContentGuards`]: a co-op session) an edit waits and
//!   the tools refuse.
//! - **Checking without a game**: [`check_dir`] for a `--check-content` CI step.
//! - **Prefabs**: entities defined in content ([`PrefabDef`], [`spawn_prefab`]).
//!
//! Tools: `content_list`, `content_get`, `content_check`, `content_reload`,
//! `content_apply`, `spawn_prefab`.

pub mod color;
pub mod db;
pub mod edits;
pub mod load;
pub mod prefab;
mod tools;

use std::marker::PhantomData;

use ai_core::replay::ReplaySystems;
use ai_core::AiAppExt;
use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use shards_core::EngineAppExt;

pub use color::parse_color;
pub use edits::{ContentEdit, ContentEdits};
pub use db::{check_dir, ContentDb, ContentDef, ContentError, ContentKinds, DefChange, Refs, Summary};
pub use load::{asset_root, defs_ahead, ContentText};
pub use prefab::{spawn_prefab, spawn_prefab_cached, spawn_prefab_named, PrefabCache, PrefabDef};

/// The types a game module uses most.
pub mod prelude {
    pub use crate::{Content, ContentAppExt, ContentDb, ContentDef, ContentPlugin, PrefabDef, Refs};
}

/// Registration API for content kinds.
pub trait ContentAppExt {
    /// Registers content kind `T`: its files (`content/**/*.<KIND>.ron`) load into the
    /// [`ContentDb`]. Call it while building the app (before `App::finish`).
    fn add_content<T: ContentDef>(&mut self) -> &mut Self;

    /// Ids of kind `T` the game's code uses by name: content without one of them has an
    /// error saying `by` (`AttackKind`) needs it. Reported at load and by
    /// `--check-content`, and a hot edit that deletes one is refused.
    fn require_content<T: ContentDef>(&mut self, ids: &[&str], by: &str) -> &mut Self;

    /// A check of kind `T`'s definitions that a module other than the kind's own adds: it
    /// runs after the kind's `validate`, wherever content is validated (see
    /// [`ContentKinds::add_check`]).
    fn add_content_check<T: ContentDef>(&mut self, name: &'static str, check: fn(&T, &str, &mut Refs)) -> &mut Self;

    /// A module that cannot have this game's content change under it at times says when, and
    /// why ([`ContentGuards`]).
    fn add_content_guard(&mut self, guard: fn(&World) -> Option<String>) -> &mut Self;

    /// Runs `hook` after every content change a game applies while it runs (`content_apply`,
    /// `content_reload`, a file edited on disk), inside the call that applies it, so a replay
    /// runs it at the same tick ([`ContentAppliedHooks`]): what a module built from content that
    /// cannot be patched in place is built again there. What it returns (`voxel region isle regenerated …`)
    /// is a line of the call's answer.
    fn on_content_applied(&mut self, hook: fn(&mut World) -> Option<String>) -> &mut Self;
}

/// What runs after a content change is applied ([`ContentAppExt::on_content_applied`]), in the
/// order registered. Not after a snapshot load puts back the content it was taken with: the
/// snapshot rebuilds the world itself.
#[derive(Resource, Default, Clone)]
pub struct ContentAppliedHooks(pub Vec<fn(&mut World) -> Option<String>>);

/// Why the content of this game must not change right now, from the modules that may say so:
/// while a guard gives a reason, `content_apply`, `content_reload` and a level's reload refuse
/// with it, and a file changed on disk waits (said once in the journal) until no guard holds.
/// A co-op session holds content while other machines play it (`shards_net`): changed on one of
/// them only, it would desync them. The reason finishes the sentence "a content reload …":
/// `during a co-op session would desync its 2 clients; …`.
#[derive(Resource, Default, Clone)]
pub struct ContentGuards(Vec<fn(&World) -> Option<String>>);

/// The first reason a guard gives for content to stay as it is now ([`ContentGuards`]).
pub fn content_held(world: &World) -> Option<String> {
    world.get_resource::<ContentGuards>()?.0.iter().find_map(|guard| guard(world))
}

/// Makes `db` the world's content database, counting what the world's simulation reads from it
/// ([`ContentDb::used_parts`]). A copy of the world's database ([`ContentDb::clone`]) counts for
/// the same world already.
pub fn install(world: &mut World, mut db: ContentDb) {
    db.watch(world.get_resource::<ai_core::SimScope>().cloned());
    world.insert_resource(db);
}

/// What `content` (the replay check and the snapshot check) says when it differs.
const CONTENT_HINT: &str = "the content the session read differs from this game's: put those definitions back, or record \
     the session (or take the snapshot) again";

fn used_parts(world: &World) -> Vec<(String, u64)> {
    world.get_resource::<ContentDb>().map_or_else(Vec::new, ContentDb::used_parts)
}

fn whole_hash(world: &World) -> u64 {
    world.get_resource::<ContentDb>().map_or(0, ContentDb::hash)
}

impl ContentAppExt for App {
    fn add_content<T: ContentDef>(&mut self) -> &mut Self {
        self.world_mut().get_resource_or_init::<ContentKinds>().register::<T>();
        self
    }

    fn require_content<T: ContentDef>(&mut self, ids: &[&str], by: &str) -> &mut Self {
        let mut kinds = self.world_mut().get_resource_or_init::<ContentKinds>();
        for id in ids {
            kinds.require::<T>(id, by);
        }
        self
    }

    fn add_content_check<T: ContentDef>(&mut self, name: &'static str, check: fn(&T, &str, &mut Refs)) -> &mut Self {
        self.world_mut().get_resource_or_init::<ContentKinds>().add_check::<T>(name, check);
        self
    }

    fn add_content_guard(&mut self, guard: fn(&World) -> Option<String>) -> &mut Self {
        self.world_mut().get_resource_or_init::<ContentGuards>().0.push(guard);
        self
    }

    fn on_content_applied(&mut self, hook: fn(&mut World) -> Option<String>) -> &mut Self {
        self.world_mut().get_resource_or_init::<ContentAppliedHooks>().0.push(hook);
        self
    }
}

/// Typed read access to one content kind, for systems:
///
/// ```ignore
/// fn swing(attacks: Content<AttackDef>, ...) {
///     let Some(sword) = attacks.get("sword") else { return };
/// }
/// ```
#[derive(SystemParam)]
pub struct Content<'w, T: ContentDef> {
    db: Res<'w, ContentDb>,
    marker: PhantomData<fn() -> T>,
}

impl<'w, T: ContentDef> Content<'w, T> {
    /// Definition `id`.
    pub fn get(&self, id: &str) -> Option<&T> {
        self.db.get::<T>(id)
    }

    /// Ids, sorted.
    pub fn ids(&self) -> impl Iterator<Item = &str> {
        self.db.ids::<T>()
    }

    /// Definitions by id, sorted.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &T)> {
        self.db.iter::<T>()
    }

    /// Definition `id`, for a reader that is not the simulation ([`ContentDb::peek`]).
    pub fn peek(&self, id: &str) -> Option<&T> {
        self.db.peek::<T>(id)
    }

    /// Definitions by id, for a reader that is not the simulation ([`ContentDb::peek_iter`]).
    pub fn peek_iter(&self) -> impl Iterator<Item = (&str, &T)> {
        self.db.peek_iter::<T>()
    }

    /// The whole database.
    pub fn db(&self) -> &ContentDb {
        &self.db
    }
}

/// The content database, its loading, hot reload, tools and the `prefab` kind. Needs
/// the asset plugin and `CorePlugin` (`shards::EnginePlugins` adds all three).
pub struct ContentPlugin;

impl Plugin for ContentPlugin {
    fn build(&self, app: &mut App) {
        let registry = app.world().resource::<AppTypeRegistry>().clone();
        app.world_mut().get_resource_or_init::<ContentKinds>().set_type_registry(registry);
        app.init_asset::<ContentText>()
            .add_content::<PrefabDef>()
            .init_resource::<ContentDb>()
            .init_resource::<PrefabCache>()
            .init_resource::<load::ContentLoading>()
            .require_loaded("content", load::content_status)
            .add_engine_module("content", env!("CARGO_PKG_VERSION"))
            // The definitions the simulation read, each a part (`action/swing`): a replay or
            // a snapshot names the ones that differ. Files without the parts were made when the
            // check hashed every definition, and a session that plays or loads one does that.
            .add_parts_check("content", CONTENT_HINT, used_parts, whole_hash)
            // Content is files, not snapshot state; what `content_apply` set apart from them is
            // (`ContentEdits`), and goes over this game's files before the check compares the two
            // databases. Each machine of a co-op session keeps its own.
            .add_snapshot_resource::<ContentEdits>()
            .net_ignore_resource::<ContentEdits>()
            .add_snapshot_prepare("content", &["content"], edits::snapshot_prepare)
            .add_systems(Startup, load::start_loading)
            .add_systems(
                Update,
                (load::finish_loading, load::rescan_folder, load::collect_changes, load::apply_changes).chain(),
            )
            .add_systems(FixedFirst, load::prepare_playback.before(ReplaySystems::Calls));
        tools::register(app.world_mut());
    }

    fn finish(&self, app: &mut App) {
        // Every kind is registered by now: one loader claims all their extensions.
        let loader = load::ContentLoader::new(app.world().resource::<ContentKinds>());
        app.register_asset_loader(loader);
    }
}
