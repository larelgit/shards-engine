//! `noclip`: a body that flies through the world by its input alone.

use bevy::prelude::*;
use serde_json::json;
use shards_core::input_names::{CROUCH, JUMP, SPRINT};
use shards_core::{Gaze, Intent};
use shards_motion::*;

use crate::common::*;
use crate::engine::*;

/// A floor, and a wall 1 m thick across the way north (-Z), 4 m ahead.
fn walled(app: &mut App) {
    floor(app.world_mut());
    block(app.world_mut(), Vec3::new(-20.0, 0.0, -5.0), Vec3::new(20.0, 10.0, -4.0));
}

fn looker(app: &mut App) -> Entity {
    let params = CharacterParams { face: Facing::Look, ..default() };
    let e = app.world_mut().spawn((Name::new("Hero"), CharacterController::default(), params, Intent::default(), Transform::default())).id();
    step(app, 3);
    e
}

#[test]
fn a_body_that_flies_goes_through_a_wall_and_does_not_fall() {
    let mut app = app();
    walled(&mut app);
    let e = hero(app.world_mut(), Vec3::new(0.0, 3.0, 0.0));
    app.world_mut().entity_mut(e).insert(Noclip { speed: 6.0 });
    step(&mut app, 30);
    assert_eq!(feet(&app, e), Vec3::new(0.0, 3.0, 0.0), "no input, no gravity: it hangs where it is");
    assert_eq!(state(&app, e).mode, MotionMode::Air);

    walk(app.world_mut(), e, Vec3::NEG_Z);
    step(&mut app, 120);
    let at = feet(&app, e);
    assert!((at.z + 12.0).abs() < 0.01, "2 s at 6 m/s is 12 m, through the wall at -4..-5: {at}");
    assert_eq!(at.y, 3.0);
    assert_eq!(state(&app, e).velocity, Vec3::new(0.0, 0.0, -6.0));
    assert!(seen(&app).landed.is_empty());
}

#[test]
fn it_stands_in_a_wall_and_is_pushed_out_only_once_it_is_solid_again() {
    let mut app = app();
    walled(&mut app);
    let e = hero(app.world_mut(), Vec3::new(0.0, 0.0, -4.5));
    app.world_mut().entity_mut(e).insert(Noclip::default());
    step(&mut app, 60);
    assert_eq!(feet(&app, e), Vec3::new(0.0, 0.0, -4.5), "inside the wall, and left there");

    app.world_mut().entity_mut(e).remove::<Noclip>();
    step(&mut app, 60);
    assert_clear(&app, e);
}

#[test]
fn forward_goes_along_the_look_and_the_held_inputs_straight_up_and_down() {
    let mut app = app();
    floor(app.world_mut());
    let e = looker(&mut app);
    app.world_mut().entity_mut(e).insert(Noclip { speed: 6.0 });
    {
        let mut intent = app.world_mut().get_mut::<Intent>(e).unwrap();
        intent.look = Some(Gaze::from_degrees(0.0, 30.0));
        intent.move_dir = Vec3::NEG_Z;
    }
    step(&mut app, 60);
    let at = feet(&app, e);
    assert!((at.y - 3.0).abs() < 0.02 && (at.z + 6.0 * 0.866).abs() < 0.02, "1 s at 6 m/s, 30 degrees up: {at}");

    // A strafe stays level whatever the pitch.
    app.world_mut().get_mut::<Intent>(e).unwrap().move_dir = Vec3::X;
    let from = feet(&app, e);
    step(&mut app, 60);
    let moved = feet(&app, e) - from;
    assert!((moved - Vec3::X * 6.0).length() < 0.02, "{moved}");

    // Held jump goes up, held crouch down, and the body does not crouch; sprint is three times the speed.
    let fly = |app: &mut App, held: &[&str]| {
        {
            let mut intent = app.world_mut().get_mut::<Intent>(e).unwrap();
            intent.move_dir = Vec3::ZERO;
            for input in [JUMP, CROUCH, SPRINT] {
                intent.set_held(input, held.contains(&input));
            }
        }
        let from = feet(app, e);
        step(app, 60);
        feet(app, e) - from
    };
    assert!((fly(&mut app, &[JUMP]) - Vec3::Y * 6.0).length() < 0.02);
    assert!((fly(&mut app, &[CROUCH]) + Vec3::Y * 6.0).length() < 0.02);
    assert!(app.world().get::<Crouch>(e).is_none_or(|c| c.depth == 0.0), "a flying body goes down by crouch: it does not crouch");
    assert!((fly(&mut app, &[JUMP, SPRINT]) - Vec3::Y * 18.0).length() < 0.05);
}

#[test]
fn it_touches_the_volumes_it_flies_through() {
    let mut app = app();
    walled(&mut app);
    let trigger = volume(
        app.world_mut(),
        Vec3::new(-2.0, 0.0, -9.0),
        Vec3::new(2.0, 4.0, -7.0),
        VolumeKind::Trigger { name: "behind_the_wall".into() },
    );
    let e = hero(app.world_mut(), Vec3::new(0.0, 0.5, 0.0));
    app.world_mut().entity_mut(e).insert(Noclip { speed: 6.0 });
    walk(app.world_mut(), e, Vec3::NEG_Z);
    step(&mut app, 80);
    assert_eq!(seen(&app).entered.iter().filter(|v| v.volume == trigger).count(), 1);
    assert!(state(&app, e).volumes.contains(&trigger));
    step(&mut app, 60);
    assert_eq!(seen(&app).exited.iter().filter(|v| v.volume == trigger).count(), 1);
}

#[test]
fn let_go_in_the_air_it_falls_from_there_and_lands() {
    let mut app = app();
    floor(app.world_mut());
    let e = hero(app.world_mut(), Vec3::new(0.0, 2.0, 0.0));
    app.world_mut().entity_mut(e).insert(Noclip::default());
    step(&mut app, 30);
    app.world_mut().entity_mut(e).remove::<Noclip>();
    step(&mut app, 120);
    assert_eq!(state(&app, e).mode, MotionMode::Ground);
    let landed = &seen(&app).landed;
    assert_eq!(landed.len(), 1);
    assert!((landed[0].fall_height - 2.0).abs() < 0.1, "the fall is counted from where it was let go: {landed:?}");
}

#[test]
fn others_are_not_pushed_by_a_flying_body() {
    let mut app = app();
    floor(app.world_mut());
    let other = hero(app.world_mut(), Vec3::new(0.0, 0.0, -3.0));
    let e = hero(app.world_mut(), Vec3::ZERO);
    step(&mut app, 10);
    let stood = feet(&app, other);
    app.world_mut().entity_mut(e).insert(Noclip { speed: 6.0 });
    walk(app.world_mut(), e, Vec3::NEG_Z);
    step(&mut app, 60);
    assert!((feet(&app, e).z + 6.0).abs() < 0.01);
    assert_eq!(feet(&app, other), stood);
}

#[test]
fn the_tool_switches_it_and_teaches_its_errors() {
    let mut app = app();
    walled(&mut app);
    let e = player(app.world_mut(), Vec3::ZERO);
    step(&mut app, 3);

    let on = ok(&mut app, "noclip", json!({}));
    assert!(on.contains("flies through the world at 8 m/s") && on.contains("noclip on=false"), "{on}");
    assert_eq!(app.world().get::<Noclip>(e), Some(&Noclip { speed: 8.0 }));
    let faster = ok(&mut app, "noclip", json!({"speed": 20}));
    assert!(faster.contains("20 m/s"), "{faster}");
    assert_eq!(app.world().get::<Noclip>(e), Some(&Noclip { speed: 20.0 }), "a speed alone keeps it flying");
    let off = ok(&mut app, "noclip", json!({}));
    assert!(off.contains("solid again"), "{off}");
    assert!(app.world().get::<Noclip>(e).is_none());
    assert!(ok(&mut app, "noclip", json!({"on": false})).contains("solid again"), "off twice is off");

    let bad = fails(&mut app, "noclip", json!({"speed": 0}));
    assert!(bad.contains("above 0 and at most 1000"), "{bad}");
    let wall = block(app.world_mut(), Vec3::new(30.0, 0.0, 0.0), Vec3::new(31.0, 1.0, 1.0));
    step(&mut app, 1);
    let id = app.world().get::<ai_core::AiId>(wall).copied();
    if let Some(id) = id {
        let not_a_body = fails(&mut app, "noclip", json!({"id": id.0}));
        assert!(not_a_body.contains("CharacterController"), "{not_a_body}");
    }
}
