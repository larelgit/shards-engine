//! NVIDIA DLSS on the cameras (the engine's `dlss` feature, Bevy's): the player's `graphics.dlss` onto every 3D
//! camera with a [`ThirdPersonCamera`] or a [`FirstPersonCamera`], while the machine can (an NVIDIA RTX card, the
//! Vulkan renderer, `nvngx_dlss.dll` beside the program). `dlaa` anti-aliases the picture at its own resolution;
//! the other modes draw the world smaller and upscale it; `auto`, the default, is the mode the game names
//! (`EngineConfig::dlss_auto`) on a machine that can and nothing on one that cannot, so one build serves both.
//! [`DlssState`] says what is there and what is in force.
//!
//! While a camera draws with DLSS it has Bevy's `Dlss` and what that needs (HDR, a depth and a motion vector
//! prepass, a jittered projection, a mip bias, no MSAA), and neither the content's anti-aliasing pass nor its own
//! ([`Upscaled`], decided before the content's picture: the pass steps aside in the frame DLSS starts and is back in
//! the frame it stops); turning the setting off, or a picture too small for DLSS, gives the camera back what it had.
//! What DLSS and the content's picture both change (HDR for a bloom, MSAA off for SSAO) goes back to what the camera
//! had whichever of the two lets go first.
//! The view model's camera (`shards_action`) is another camera: the arms are drawn over the upscaled world at the
//! picture's own resolution, with their own MSAA.
//!
//! **What Bevy 0.20 gets wrong, and is put right here.** Below `dlaa` the world is drawn into a corner of the
//! camera's texture (`MainPassResolutionOverride`), but Bevy 0.20's clustered lights and its SSAO still measure the
//! screen by the whole picture: lamps go missing in rectangles of the cluster grid and the occlusion is worked out
//! from the wrong places (bevyengine/bevy#26668; Bevy's `main` reads `main_pass_viewport` there). [`fix`] makes the
//! render world's copy of such a view say the size it is drawn at wherever those two read it. **Delete [`fix`] when
//! the engine moves to a Bevy that has the fix.**
//!
//! Not corrected: an outline (`shards_look`) and a gizmo line are so many pixels of the 3D picture wide, so in an
//! upscaling mode they are as much thicker on screen as the world is drawn smaller (as at a `render_scale` below 1).
//! Outline hulls, particles and decals write no motion vectors: DLSS moves them with what is behind them. A camera
//! with Bevy's `MotionBlur` blurs by the smaller picture's vectors: do not combine it with an upscaling mode.
//!
//! Only the picture changes: nothing here is in a snapshot or a replay.

use ai_core::display::{DlssState, DlssSupport};
use bevy::anti_alias::dlss::{Dlss, DlssPerfQualityMode, DlssSuperResolutionFeature, DlssSuperResolutionSupported};
use bevy::camera::{Hdr, Projection};
use bevy::core_pipeline::prepass::{DepthPrepass, MotionVectorPrepass};
use bevy::post_process::bloom::Bloom;
use bevy::prelude::*;
use bevy::render::camera::{MipBias, TemporalJitter};
use bevy::render::view::Msaa;
use bevy::transform::TransformSystems;
use shards_core::EngineConfig;
use shards_settings::{DlssMode, GraphicsSettings};

use super::picture::{PictureSet, Upscaled};
use super::{FirstPersonCamera, ThirdPersonCamera};

// NVIDIA's library reads the registry, and `dlss_wgpu` does not name the system library that has it: a program with
// nothing else that does (a test binary of this crate) would not link.
#[cfg(windows)]
#[link(name = "advapi32")]
unsafe extern "system" {}

/// The smallest picture, in pixels, a camera draws with DLSS: NVIDIA's own floor is 64 by 32, and a picture this
/// small gains nothing from it. Below it (a window dragged to a sliver, a minimised one) the camera draws without.
pub const SMALLEST_PICTURE: UVec2 = UVec2::new(256, 144);

/// A camera that moved further than this (m), or turned more than [`CUT_TURN`], between two frames was cut, not
/// moved (a teleport, a load, a camera shot's cut): DLSS forgets the frames before.
const CUT_MOVE: f32 = 2.0;
/// Radians: 45 degrees in one frame.
const CUT_TURN: f32 = std::f32::consts::FRAC_PI_4;

type DlssCamera = Dlss<DlssSuperResolutionFeature>;

/// What DLSS changed on a camera, kept so that turning it off gives the camera back what it had.
#[derive(Component, Clone, Debug)]
pub struct DlssSet {
    mode: DlssMode,
    /// What `Dlss` needs that the camera did not have, and loses with it.
    hdr_added: bool,
    depth_added: bool,
    motion_added: bool,
    jitter_added: bool,
    /// The camera's own mip bias (`None`: it had none).
    mip_bias: Option<f32>,
    /// The camera's own MSAA (or none), when DLSS had to turn it off.
    msaa: Option<Option<Msaa>>,
    /// Frames until DLSS forgets its history once more: the first frame of a mode or a size is drawn before the
    /// render world knows its size ([`fix`]), and should not stay in the next ones.
    settle: u8,
    /// Where the camera was last frame, and the size it drew.
    last: Option<(Vec3, Quat)>,
    size: UVec2,
}

/// A camera DLSS just let go of that still draws in the HDR DLSS gave it: Bevy cleans its render world's side of a
/// camera only while the camera is in HDR, so the HDR goes a frame after the `Dlss`.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct DlssLeft;

fn bevy_mode(mode: DlssMode) -> DlssPerfQualityMode {
    match mode {
        // `Off` is never asked for: the camera has no `Dlss` then.
        DlssMode::Off | DlssMode::Dlaa => DlssPerfQualityMode::Dlaa,
        DlssMode::Quality => DlssPerfQualityMode::Quality,
        DlssMode::Balanced => DlssPerfQualityMode::Balanced,
        DlssMode::Performance => DlssPerfQualityMode::Performance,
        DlssMode::UltraPerformance => DlssPerfQualityMode::UltraPerformance,
    }
}

/// The mip bias NVIDIA asks for: textures are sampled as for the picture's resolution, not the smaller one the
/// world is drawn at, and one mip sharper. (Bevy sets it for one frame only: the camera's own is extracted again.)
fn mip_bias(mode: DlssMode) -> f32 {
    bevy::math::ops::log2(mode.drawn_share()) - 1.0
}

fn component(mode: DlssMode) -> DlssCamera {
    DlssCamera { perf_quality_mode: bevy_mode(mode), reset: true, ..default() }
}

/// What a camera has of what DLSS needs.
type Needs = (Has<Hdr>, Has<DepthPrepass>, Has<MotionVectorPrepass>, Has<TemporalJitter>, Option<&'static MipBias>, Option<&'static Msaa>);

/// The cameras DLSS draws: every 3D camera with a [`ThirdPersonCamera`] or a [`FirstPersonCamera`].
type Drawn = (With<Camera3d>, Or<(With<ThirdPersonCamera>, With<FirstPersonCamera>)>);

type Cameras<'w, 's> = Query<
    'w,
    's,
    (Entity, &'static Camera, &'static Projection, Has<DlssCamera>, Option<&'static DlssSet>, Has<DlssLeft>, Has<Bloom>, Option<&'static PictureSet>, Needs),
    Drawn,
>;

/// The mode `graphics.dlss` asks the cameras to draw with: the player's, or under `auto` the game's
/// (`EngineConfig::dlss_auto`, `dlaa` in an app without the engine's config). None with `off`, on a machine
/// without DLSS, and in an app without the settings. The one place `auto` becomes a mode.
fn asked(settings: Option<&GraphicsSettings>, config: Option<&EngineConfig>, supported: bool) -> Option<DlssMode> {
    let auto = config.and_then(|config| DlssMode::parse(&config.dlss_auto)).unwrap_or(DlssMode::Dlaa);
    let asked = settings.map_or(DlssMode::Off, |s| s.dlss_choice().mode(auto));
    (supported && asked != DlssMode::Off).then_some(asked)
}

/// Whether DLSS draws a camera's picture: a perspective of at least [`SMALLEST_PICTURE`].
fn fits(camera: &Camera, projection: &Projection) -> bool {
    let size = camera.physical_viewport_size().unwrap_or_default();
    matches!(projection, Projection::Perspective(_)) && size.x >= SMALLEST_PICTURE.x && size.y >= SMALLEST_PICTURE.y
}

/// `Update`, before the content's picture: [`Upscaled`] on the cameras DLSS draws this frame and off the others, so
/// that the anti-aliasing pass steps aside in the frame DLSS starts and is back in the frame it stops.
pub(super) fn mark_upscaled(
    settings: Option<Res<GraphicsSettings>>,
    config: Option<Res<EngineConfig>>,
    supported: Option<Res<DlssSuperResolutionSupported>>,
    cameras: Query<(Entity, &Camera, &Projection, Has<Upscaled>), Drawn>,
    mut commands: Commands,
) {
    let mode = asked(settings.as_deref(), config.as_deref(), supported.is_some());
    for (entity, camera, projection, upscaled) in &cameras {
        let draws = mode.is_some() && fits(camera, projection);
        if draws && !upscaled {
            commands.entity(entity).insert(Upscaled);
        } else if !draws && upscaled {
            commands.entity(entity).remove::<Upscaled>();
        }
    }
}

/// `Update`, after the content's picture: `graphics.dlss` onto the cameras, and [`DlssState`].
pub(super) fn apply_dlss(
    settings: Option<Res<GraphicsSettings>>,
    config: Option<Res<EngineConfig>>,
    supported: Option<Res<DlssSuperResolutionSupported>>,
    mut state: ResMut<DlssState>,
    cameras: Cameras,
    mut commands: Commands,
) {
    let support = if supported.is_some() { DlssSupport::Supported } else { DlssSupport::Unsupported };
    let mode = asked(settings.as_deref(), config.as_deref(), supported.is_some());
    let mut drawing = false;
    for (entity, camera, projection, has_dlss, set, left, bloom, picture, (hdr, depth, motion, jitter, own_bias, msaa)) in &cameras {
        let size = camera.physical_viewport_size().unwrap_or_default();
        let here = mode.filter(|_| fits(camera, projection));
        drawing |= here.is_some();
        let mut camera = commands.entity(entity);
        match (here, set) {
            (Some(mode), None) => {
                if left {
                    camera.remove::<DlssLeft>();
                }
                if msaa != Some(&Msaa::Off) {
                    camera.insert(Msaa::Off);
                }
                camera.insert((
                    component(mode),
                    MipBias(mip_bias(mode)),
                    DlssSet {
                        mode,
                        // A camera DLSS left a frame ago is in HDR only until that frame's clean-up.
                        hdr_added: !hdr || left,
                        depth_added: !depth,
                        motion_added: !motion,
                        jitter_added: !jitter,
                        mip_bias: own_bias.map(|b| b.0),
                        msaa: (msaa != Some(&Msaa::Off)).then(|| msaa.copied()),
                        settle: 2,
                        last: None,
                        size,
                    },
                ));
            }
            (Some(mode), Some(set)) => {
                // Another module took away something DLSS needs (a prepass it had given, the MSAA it holds off).
                let broken = !has_dlss || !hdr || !depth || !motion || !jitter || msaa != Some(&Msaa::Off);
                if !broken && set.mode == mode {
                    continue;
                }
                let mut set = set.clone();
                if !hdr {
                    camera.insert(Hdr);
                    set.hdr_added = true;
                }
                if !depth {
                    camera.insert(DepthPrepass);
                    set.depth_added = true;
                }
                if !motion {
                    camera.insert(MotionVectorPrepass);
                    set.motion_added = true;
                }
                if !jitter {
                    camera.insert(TemporalJitter::default());
                    set.jitter_added = true;
                }
                if msaa != Some(&Msaa::Off) {
                    // What the camera was given meanwhile is what it gets back.
                    set.msaa = Some(msaa.copied());
                    camera.insert(Msaa::Off);
                }
                set.mode = mode;
                set.settle = 2;
                camera.insert((component(mode), MipBias(mip_bias(mode)), set));
            }
            (None, Some(set)) => {
                camera.remove::<(DlssCamera, DlssSet)>();
                if set.depth_added {
                    camera.remove::<DepthPrepass>();
                }
                if set.motion_added {
                    camera.remove::<MotionVectorPrepass>();
                }
                if set.jitter_added {
                    camera.remove::<TemporalJitter>();
                }
                match set.mip_bias {
                    Some(bias) => camera.insert(MipBias(bias)),
                    None => camera.remove::<MipBias>(),
                };
                if let Some(own) = set.msaa {
                    match picture.filter(|picture| picture.holds_msaa()) {
                        // The content's SSAO, begun while DLSS held MSAA off, kept the `Off` it found: it holds MSAA
                        // off still, and gives the camera's own back when it ends.
                        Some(picture) => {
                            let mut picture = picture.clone();
                            picture.hold_msaa(own);
                            camera.insert(picture);
                        }
                        None => match own {
                            Some(own) => {
                                camera.insert(own);
                            }
                            None => {
                                camera.remove::<Msaa>();
                            }
                        },
                    }
                }
                // The render world lets go of a camera's DLSS only while the camera draws in HDR: the HDR goes a frame
                // later, the one DLSS gave and one another module took away this frame (a bloom that ended with it).
                if !hdr {
                    camera.insert(Hdr);
                }
                if set.hdr_added || !hdr {
                    camera.insert(DlssLeft);
                }
            }
            (None, None) => {
                // A bloom that came meanwhile draws in the HDR DLSS gave: it goes when the bloom does.
                if left && !bloom {
                    camera.remove::<(Hdr, DlssLeft)>();
                }
            }
        }
    }
    // What is in force: a mode only while a camera draws with it (not in a picture too small, nor with no 3D camera).
    let next = DlssState { support, mode: mode.filter(|_| drawing).map(DlssMode::name) };
    if *state != next {
        *state = next;
    }
}

/// `PostUpdate`, once the cameras stand where this frame draws them: DLSS forgets the frames before a cut, and the
/// first frame of a mode or of a picture's size.
fn forget_stale_frames(mut cameras: Query<(&Camera, &GlobalTransform, &mut DlssCamera, &mut DlssSet)>) {
    for (camera, at, mut dlss, mut set) in &mut cameras {
        let (_, facing, place) = at.to_scale_rotation_translation();
        let mut forget = set.last.is_some_and(|(was, faced)| was.distance_squared(place) > CUT_MOVE * CUT_MOVE || faced.angle_between(facing) > CUT_TURN);
        set.last = Some((place, facing));
        let size = camera.physical_viewport_size().unwrap_or_default();
        if size != set.size {
            set.size = size;
            set.settle = 2;
        }
        if set.settle > 0 {
            set.settle -= 1;
            forget |= set.settle == 0;
        }
        if forget && !dlss.reset {
            dlss.reset = true;
        }
    }
}

pub(super) fn plugin(app: &mut App) {
    use super::picture::apply_picture;
    app.add_systems(Update, (mark_upscaled.before(apply_picture), apply_dlss.after(apply_picture)))
        .add_systems(PostUpdate, forget_stale_frames.after(TransformSystems::Propagate))
        .add_plugins(fix::DlssViewSizes);
}

/// Bevy 0.20's clustered lights and SSAO under an upscaling mode (the module's text): the render world's copy of
/// a DLSS view says the size it is drawn at where they read it, and the picture's size where DLSS reads it.
///
/// Who reads what, in the order of Bevy's render sets:
///
/// * `prepare_lights` (`CreateViews`) works out how many light clusters a pixel is from `ExtractedView::viewport`:
///   the drawn size, or a fragment looks its lights up in a cluster up and to the left of its own;
/// * `prepare_dlss` (`PrepareViews`) reads the same field as the size to upscale to: the picture's;
/// * `prepare_view_uniforms` and `prepare_ssao_textures` (`PrepareResources`) and the SSAO node read
///   `ExtractedView::viewport` and `ExtractedCamera::physical_viewport_size`: the drawn size, or the occlusion is
///   worked out from depths sampled elsewhere. The bloom reads the second too, and only for its aspect.
///
/// Both are extracted afresh every frame, so nothing is put back. The first frame of a mode or a size has the old
/// size in its clusters (the override is made after `prepare_lights`): [`forget_stale_frames`](super::forget_stale_frames)
/// has DLSS drop it.
mod fix {
    use bevy::anti_alias::dlss::Dlss;
    use bevy::camera::MainPassResolutionOverride;
    use bevy::prelude::*;
    use bevy::render::camera::ExtractedCamera;
    use bevy::render::view::ExtractedView;
    use bevy::render::{Render, RenderApp, RenderSystems};

    pub struct DlssViewSizes;

    impl Plugin for DlssViewSizes {
        fn build(&self, _: &mut App) {}

        /// Once the render app is there (headless there is none).
        fn finish(&self, app: &mut App) {
            let Some(render) = app.get_sub_app_mut(RenderApp) else { return };
            render.add_systems(
                Render,
                (
                    drawn_size_for_the_lights.after(RenderSystems::ExtractCommands).before(RenderSystems::CreateViews),
                    whole_size_for_dlss.after(RenderSystems::Specialize).before(RenderSystems::PrepareViews),
                    drawn_size_for_the_rest.after(RenderSystems::PrepareViews).before(RenderSystems::Queue),
                ),
            );
        }
    }

    type Views<'w, 's> = Query<'w, 's, (&'static mut ExtractedView, &'static mut ExtractedCamera, &'static MainPassResolutionOverride), With<Dlss>>;

    fn drawn_size_for_the_lights(mut views: Views) {
        for (mut view, _, drawn) in &mut views {
            view.viewport.z = drawn.0.x;
            view.viewport.w = drawn.0.y;
        }
    }

    fn whole_size_for_dlss(mut views: Views) {
        for (mut view, camera, _) in &mut views {
            if let Some(size) = camera.physical_viewport_size {
                view.viewport.z = size.x;
                view.viewport.w = size.y;
            }
        }
    }

    fn drawn_size_for_the_rest(mut views: Views) {
        for (mut view, mut camera, drawn) in &mut views {
            view.viewport.z = drawn.0.x;
            view.viewport.w = drawn.0.y;
            camera.physical_viewport_size = Some(drawn.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::picture::apply_picture;
    use crate::camera::{AntiAliasing, BloomTuning, CameraTuning, PictureTuning, SsaoTuning};
    use bevy::anti_alias::smaa::Smaa;
    use bevy::camera::{ComputedCameraValues, RenderTargetInfo};

    /// A game that can draw with DLSS, whose player turned it off, and a camera that draws a picture of `size`
    /// pixels.
    fn game(size: UVec2) -> (App, Entity) {
        let mut app = App::new();
        app.init_resource::<CameraTuning>()
            .init_resource::<DlssState>()
            .insert_resource(GraphicsSettings { dlss: "off".into(), ..default() })
            .insert_resource(DlssSuperResolutionSupported)
            .add_systems(Update, (mark_upscaled, apply_picture, apply_dlss).chain())
            .add_systems(PostUpdate, forget_stale_frames);
        let camera = app.world_mut().spawn((Camera3d::default(), ThirdPersonCamera::default(), GlobalTransform::default())).id();
        resize(&mut app, camera, size);
        app.update();
        (app, camera)
    }

    fn resize(app: &mut App, camera: Entity, size: UVec2) {
        let mut entity = app.world_mut().entity_mut(camera);
        let mut camera = entity.get_mut::<Camera>().unwrap();
        camera.computed = ComputedCameraValues { target_info: Some(RenderTargetInfo { physical_size: size, scale_factor: 1.0 }), ..default() };
    }

    fn set(app: &mut App, mode: &str) {
        app.world_mut().resource_mut::<GraphicsSettings>().dlss = mode.into();
        app.update();
    }

    fn picture(app: &mut App, picture: PictureTuning) {
        app.world_mut().resource_mut::<CameraTuning>().picture = picture;
        app.update();
    }

    fn mode(app: &App, camera: Entity) -> Option<DlssPerfQualityMode> {
        app.world().get::<DlssCamera>(camera).map(|d| d.perf_quality_mode)
    }

    const HD: UVec2 = UVec2::new(1280, 720);

    #[test]
    fn the_setting_puts_dlss_on_a_camera_with_what_it_needs_and_off_gives_the_camera_back() {
        let (mut app, camera) = game(HD);
        app.world_mut().entity_mut(camera).insert(Msaa::Sample4);
        assert!(mode(&app, camera).is_none(), "off draws without");
        assert_eq!(*app.world().resource::<DlssState>(), DlssState { support: DlssSupport::Supported, mode: None });

        set(&mut app, "quality");
        let world = app.world();
        assert_eq!(mode(&app, camera), Some(DlssPerfQualityMode::Quality));
        assert_eq!(world.resource::<DlssState>().mode, Some("quality"));
        assert!(world.get::<Hdr>(camera).is_some() && world.get::<DepthPrepass>(camera).is_some() && world.get::<MotionVectorPrepass>(camera).is_some());
        assert!(world.get::<TemporalJitter>(camera).is_some() && world.get::<Upscaled>(camera).is_some());
        assert_eq!(world.get::<Msaa>(camera), Some(&Msaa::Off), "DLSS draws without MSAA");
        let bias = world.get::<MipBias>(camera).unwrap().0;
        assert!((bias - (bevy::math::ops::log2(2.0 / 3.0) - 1.0)).abs() < 1e-4, "{bias}");

        set(&mut app, "performance");
        assert_eq!(mode(&app, camera), Some(DlssPerfQualityMode::Performance), "another mode replaces it");
        assert!((app.world().get::<MipBias>(camera).unwrap().0 + 2.0).abs() < 1e-4);

        set(&mut app, "off");
        let world = app.world();
        assert!(mode(&app, camera).is_none() && world.get::<DlssSet>(camera).is_none() && world.get::<Upscaled>(camera).is_none());
        assert!(world.get::<DepthPrepass>(camera).is_none() && world.get::<MotionVectorPrepass>(camera).is_none() && world.get::<TemporalJitter>(camera).is_none());
        assert!(world.get::<MipBias>(camera).is_none(), "no mip bias it did not have");
        assert_eq!(world.get::<Msaa>(camera), Some(&Msaa::Sample4), "its own MSAA back");
        assert!(world.get::<Hdr>(camera).is_some(), "the HDR stays for the frame Bevy cleans the render world in");
        app.update();
        assert!(app.world().get::<Hdr>(camera).is_none() && app.world().get::<DlssLeft>(camera).is_none(), "and then goes");
    }

    #[test]
    fn a_camera_keeps_the_hdr_and_the_prepass_it_had() {
        let (mut app, camera) = game(HD);
        app.world_mut().entity_mut(camera).insert((Hdr, DepthPrepass, MipBias(-0.5)));
        set(&mut app, "dlaa");
        assert_eq!(mode(&app, camera), Some(DlssPerfQualityMode::Dlaa));
        assert_eq!(app.world().get::<MipBias>(camera).unwrap().0, -1.0);
        set(&mut app, "off");
        app.update();
        let world = app.world();
        assert!(world.get::<Hdr>(camera).is_some() && world.get::<DepthPrepass>(camera).is_some(), "its own stay");
        assert_eq!(world.get::<MipBias>(camera).map(|b| b.0), Some(-0.5));
        assert!(world.get::<MotionVectorPrepass>(camera).is_none());
    }

    #[test]
    fn dlss_takes_the_place_of_the_contents_anti_aliasing_pass_and_gives_it_back() {
        let (mut app, camera) = game(HD);
        picture(&mut app, PictureTuning { anti_aliasing: Some(AntiAliasing::Smaa), ..default() });
        assert!(app.world().get::<Smaa>(camera).is_some());
        set(&mut app, "dlaa");
        assert!(mode(&app, camera).is_some() && app.world().get::<Smaa>(camera).is_none(), "one anti-aliasing at a time, from the frame DLSS starts");
        set(&mut app, "off");
        assert!(mode(&app, camera).is_none() && app.world().get::<Smaa>(camera).is_some(), "the content's pass again in the frame it stops");
    }

    #[test]
    fn a_bloom_and_dlss_that_end_together_leave_the_hdr_a_frame_for_the_render_world() {
        let (mut app, camera) = game(HD);
        picture(&mut app, PictureTuning { bloom: Some(BloomTuning::default()), ..default() });
        set(&mut app, "quality");
        assert!(!app.world().get::<DlssSet>(camera).unwrap().hdr_added, "the bloom's HDR");
        app.world_mut().resource_mut::<CameraTuning>().picture = PictureTuning::default();
        set(&mut app, "off");
        let world = app.world();
        assert!(world.get::<Hdr>(camera).is_some() && world.get::<DlssLeft>(camera).is_some(), "Bevy cleans a camera's DLSS out of the render world only while it draws in HDR");
        app.update();
        assert!(app.world().get::<Hdr>(camera).is_none() && app.world().get::<DlssLeft>(camera).is_none(), "and then the HDR neither needs goes");
    }

    #[test]
    fn the_hdr_dlss_gave_stays_while_a_bloom_draws_in_it_and_goes_with_the_bloom() {
        let (mut app, camera) = game(HD);
        set(&mut app, "quality");
        picture(&mut app, PictureTuning { bloom: Some(BloomTuning::default()), ..default() });
        set(&mut app, "off");
        app.update();
        app.update();
        assert!(app.world().get::<Hdr>(camera).is_some(), "the bloom draws in it");
        picture(&mut app, PictureTuning::default());
        assert!(app.world().get::<Hdr>(camera).is_none() && app.world().get::<DlssLeft>(camera).is_none(), "no HDR the camera did not have");
    }

    #[test]
    fn an_ssao_begun_under_dlss_gives_the_camera_its_own_msaa_back() {
        let (mut app, camera) = game(HD);
        app.world_mut().entity_mut(camera).insert(Msaa::Sample4);
        set(&mut app, "dlaa");
        picture(&mut app, PictureTuning { ssao: Some(SsaoTuning::default()), ..default() });
        set(&mut app, "off");
        assert_eq!(app.world().get::<Msaa>(camera), Some(&Msaa::Off), "the SSAO still needs it off");
        picture(&mut app, PictureTuning::default());
        assert_eq!(app.world().get::<Msaa>(camera), Some(&Msaa::Sample4), "and gives back the camera's own, which DLSS had kept");
    }

    #[test]
    fn auto_is_the_games_mode_on_a_machine_with_dlss_and_nothing_on_one_without() {
        assert_eq!(GraphicsSettings::default().dlss, "auto", "what a player who chose nothing has");
        let (mut app, camera) = game(HD);
        set(&mut app, "auto");
        assert_eq!(mode(&app, camera), Some(DlssPerfQualityMode::Dlaa), "the engine's own, in an app without the engine's config");
        assert_eq!(app.world().resource::<DlssState>().mode, Some("dlaa"), "what is in force is a mode, never `auto`");
        assert_eq!(app.world().get::<DlssSet>(camera).unwrap().mode, DlssMode::Dlaa);

        app.insert_resource(EngineConfig { dlss_auto: "quality".into(), ..default() });
        app.update();
        assert_eq!(mode(&app, camera), Some(DlssPerfQualityMode::Quality), "the mode the game names");
        assert_eq!(app.world().resource::<DlssState>().mode, Some("quality"));
        set(&mut app, "performance");
        assert_eq!(mode(&app, camera), Some(DlssPerfQualityMode::Performance), "a player's own choice is not the game's to change");
        set(&mut app, "auto");

        app.world_mut().resource_mut::<EngineConfig>().dlss_auto = "off".into();
        app.update();
        assert!(mode(&app, camera).is_none() && app.world().get::<Upscaled>(camera).is_none(), "a game whose players turn it on themselves");
        assert_eq!(*app.world().resource::<DlssState>(), DlssState { support: DlssSupport::Supported, mode: None });

        app.world_mut().resource_mut::<EngineConfig>().dlss_auto = "quality".into();
        app.world_mut().remove_resource::<DlssSuperResolutionSupported>();
        app.update();
        assert!(mode(&app, camera).is_none() && app.world().get::<Upscaled>(camera).is_none(), "the same build on a machine without DLSS");
        assert_eq!(*app.world().resource::<DlssState>(), DlssState { support: DlssSupport::Unsupported, mode: None });
        assert_eq!(app.world().resource::<GraphicsSettings>().dlss, "auto", "and the setting is as it was");
    }

    #[test]
    fn a_machine_without_dlss_keeps_the_setting_and_draws_without() {
        let (mut app, camera) = game(HD);
        app.world_mut().remove_resource::<DlssSuperResolutionSupported>();
        set(&mut app, "quality");
        assert!(mode(&app, camera).is_none());
        assert_eq!(*app.world().resource::<DlssState>(), DlssState { support: DlssSupport::Unsupported, mode: None });
        assert_eq!(app.world().resource::<GraphicsSettings>().dlss, "quality", "the player's choice is not rewritten");
    }

    #[test]
    fn a_picture_too_small_draws_without_and_dlss_comes_back_with_its_size() {
        let (mut app, camera) = game(HD);
        set(&mut app, "ultra_performance");
        assert_eq!(mode(&app, camera), Some(DlssPerfQualityMode::UltraPerformance));
        resize(&mut app, camera, UVec2::new(200, 40));
        app.update();
        assert!(mode(&app, camera).is_none(), "NVIDIA refuses a picture this small, and Bevy would stop the game on it");
        assert_eq!(app.world().resource::<DlssState>().mode, None, "and nothing draws with the mode");
        resize(&mut app, camera, HD);
        app.update();
        assert_eq!(mode(&app, camera), Some(DlssPerfQualityMode::UltraPerformance));
        assert_eq!(app.world().resource::<DlssState>().mode, Some("ultra_performance"));
    }

    #[test]
    fn a_prepass_another_module_takes_away_comes_back() {
        let (mut app, camera) = game(HD);
        set(&mut app, "balanced");
        app.world_mut().entity_mut(camera).remove::<DepthPrepass>().insert(Msaa::Sample8);
        app.update();
        let world = app.world();
        assert!(world.get::<DepthPrepass>(camera).is_some(), "without it Bevy draws the smaller picture and upscales nothing");
        assert_eq!(world.get::<Msaa>(camera), Some(&Msaa::Off));
        set(&mut app, "off");
        assert_eq!(app.world().get::<Msaa>(camera), Some(&Msaa::Sample8), "what the camera was given meanwhile is its own");
    }

    #[test]
    fn dlss_forgets_the_frames_before_a_cut_and_the_first_of_a_mode() {
        let (mut app, camera) = game(HD);
        let reset = |app: &mut App| {
            let mut dlss = app.world_mut().get_mut::<DlssCamera>(camera).unwrap();
            std::mem::take(&mut dlss.reset)
        };
        set(&mut app, "quality");
        assert!(reset(&mut app), "a new mode starts afresh");
        app.update();
        assert!(reset(&mut app), "and again a frame later: the first was drawn before the render world knew its size");
        app.update();
        assert!(!reset(&mut app), "then the frames are kept");
        *app.world_mut().get_mut::<GlobalTransform>(camera).unwrap() = GlobalTransform::from_xyz(0.2, 0.0, 0.0);
        app.update();
        assert!(!reset(&mut app), "a step is not a cut");
        *app.world_mut().get_mut::<GlobalTransform>(camera).unwrap() = GlobalTransform::from_xyz(40.0, 0.0, 0.0);
        app.update();
        assert!(reset(&mut app), "a teleport is");
        *app.world_mut().get_mut::<GlobalTransform>(camera).unwrap() = Transform::from_xyz(40.0, 0.0, 0.0).with_rotation(Quat::from_rotation_y(2.0)).into();
        app.update();
        assert!(reset(&mut app), "and so is a view that turns a hundred degrees in a frame");
    }
}
