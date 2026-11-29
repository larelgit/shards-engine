//! Flying through the world (`noclip`): a developer's way to look at a level from anywhere. A body with
//! [`Noclip`] is moved by its input alone: no gravity, no ground, no wall, no ladder, no water and no
//! other body stops it or holds it. It still touches volumes (a trigger it flies into fires), and it
//! still has its collider, so what looks for it (a monster's sight, a hit) finds it.

use ai_core::dev::toggle_line;
use ai_core::prelude::*;
use ai_core::{label, DevCommand};
use bevy::prelude::*;
use schemars::JsonSchema;
use serde::Deserialize;

use super::CharacterController;

/// The speed a `noclip` flies at unless the call names one, m/s.
pub const DEFAULT_SPEED: f32 = 8.0;

/// How much faster the sprint input flies.
pub const SPRINT: f32 = 3.0;

/// The body flies through the world (the `noclip` dev tool puts it on and takes it off). The
/// controller moves it by its input and nothing else: `move_dir` along the look when the body's yaw is
/// bound to it (`face: Look`: forward goes where the eye looks, up and down too), flat otherwise;
/// the held `jump` and `crouch` inputs go straight up and down; `sprint` is [`SPRINT`] times faster.
/// Its [`MotionState`](super::MotionState) says `Air` meanwhile, with the speed it flies at, and it
/// falls from where it is, at that speed, once this is taken off.
#[derive(Component, Reflect, Clone, Copy, Debug, PartialEq)]
#[reflect(Component, Default)]
pub struct Noclip {
    /// m/s at full input.
    pub speed: f32,
}

impl Default for Noclip {
    fn default() -> Self {
        Self { speed: DEFAULT_SPEED }
    }
}

/// What a flying body's tick needs beside the walker's input.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Fly {
    pub speed: f32,
    /// Straight up (1) or down (-1) by the held inputs.
    pub rise: f32,
}

pub(super) fn plugin(app: &mut App) {
    // Known to the world from the start, so the menu's line reads it before anyone flew.
    app.world_mut().register_component::<Noclip>();
    app.add_ai_tool("noclip", Scope::Dev, noclip).add_dev_entry("world", "noclip", "Fly through walls on / off", DevCommand::Live(noclip_line));
}

fn noclip_line(world: &World, caller: &Caller) -> Result<String, String> {
    let me = caller.require_subject()?;
    Ok(toggle_line("noclip", world.get::<Noclip>(me).is_some()))
}

/// Fly through the world: no gravity and no collisions for the body (default: you). It moves by its
/// movement input along its look, `sprint` is three times faster, held `jump` and `crouch` go up and down.
/// Without `on` it switches.
#[derive(Deserialize, JsonSchema, Default)]
pub struct NoclipArgs {
    pub id: Option<Id>,
    /// false ends it. Default: the other state.
    pub on: Option<bool>,
    /// Metres a second at full input. Default 8.
    pub speed: Option<f32>,
}

fn noclip(In(call): In<Call<NoclipArgs>>, world: &mut World) -> ToolResult {
    let e = match call.args.id {
        Some(id) => id.entity(world)?,
        None => call.caller.require_subject()?,
    };
    let who = label(world, e);
    if world.get::<CharacterController>(e).is_none() {
        return Err(format!("{who} is not a character the controller moves: `noclip` is for a body with a CharacterController"));
    }
    if let Some(speed) = call.args.speed
        && !(speed > 0.0 && speed <= 1000.0)
    {
        return Err(format!("speed={speed} is not a speed to fly at: give metres a second above 0 and at most 1000 (default {DEFAULT_SPEED})"));
    }
    let flying = world.get::<Noclip>(e).copied();
    if call.args.on.unwrap_or(flying.is_none() || call.args.speed.is_some()) {
        let speed = call.args.speed.or(flying.map(|f| f.speed)).unwrap_or(DEFAULT_SPEED);
        world.entity_mut(e).insert(Noclip { speed });
        Ok(format!("{who} flies through the world at {speed} m/s (sprint x{SPRINT}); `noclip on=false` lands it"))
    } else {
        world.entity_mut(e).remove::<Noclip>();
        Ok(format!("{who} is solid again, and falls from where it is"))
    }
}
