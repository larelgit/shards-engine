//! `graphics.fps_limit`: no more than so many frames a second in a window.
//!
//! At 0 (the default) nothing is limited: the game draws as fast as it can, or as the display refreshes under `vsync`.
//! With a limit the frames come evenly spaced on a machine that could draw more: the gap between two frames is the
//! same each time, instead of what each frame happened to cost.
//!
//! How: the window's loop is left asleep in the system's wait for messages (Bevy's reactive update mode with no wait
//! of its own, which a wake-up alone ends), and a clock of the engine's, on a thread of its own, wakes it when the next
//! frame is due. The clock keeps the frames on a grid, each due one gap after the one before *was due*, so a frame a
//! little late does not push the rest back; it sleeps to a millisecond before the moment and spins the rest, which no
//! timer of the system's does. The sleep is before a frame's input is read (the loop goes on taking the mouse's and
//! the keys' messages while it waits), so the picture is not farther behind the mouse than without a limit.
//!
//! It makes no frame faster, and takes none away: for a frame that takes longer than the gap the wake-up is already
//! waiting when the frame ends, and the next one starts at once. A limit the machine cannot reach costs nothing.
//!
//! Bevy's own wait (`UpdateMode::Reactive { wait }`) is not used: on Windows, Bevy 0.20 asks twice in one turn of the
//! loop when the next frame is due, so the frame after one that was late waits a whole gap more. A limit of 240 on a
//! machine that draws 232 gave 168 that way.
//!
//! Without focus the window updates 60 times a second as Bevy's does, or by the limit when that is lower. If a frame
//! the clock woke does not begin, the clock wakes it again a quarter of a second later, so nothing a window does can
//! leave the loop asleep for good.
//!
//! Only when frames come to the screen: what is `--offscreen` or headless has no such loop, and `--verify` in a window
//! takes every frame it can get ([`Unpaced`]).

use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, Instant};

use bevy::prelude::*;
use bevy::winit::{EventLoopProxyWrapper, UpdateMode, WinitSettings, WinitUserEvent};
use shards_settings::GraphicsSettings;

/// The plugin: a frame tells the clock that it began, and the loop is given to the clock when a limit is set.
pub(crate) struct FrameLimitPlugin;

impl Plugin for FrameLimitPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Pace>()
            .add_systems(First, begin.run_if(not(resource_exists::<Unpaced>)))
            .add_systems(Update, apply.run_if(not(resource_exists::<Unpaced>)));
    }
}

/// A run that takes every frame it can get, whatever the settings say.
#[derive(Resource)]
pub(crate) struct Unpaced;

/// Updates a second without focus (Bevy's own), when the limit is not lower.
const UNFOCUSED: u32 = 60;

/// How close to the moment the clock's thread sleeps; it spins the rest. A sleep on Windows ends up to 0.9 ms late.
const SPIN: Duration = Duration::from_millis(1);

/// How long the clock gives a frame it woke to begin before it wakes it again.
const RETRY: Duration = Duration::from_millis(250);

/// The gap between two frames at `frames` a second.
fn every(frames: u32) -> Duration {
    Duration::from_secs_f64(1.0 / f64::from(frames.max(1)))
}

/// How the window's loop runs under a limit: asleep until the clock wakes it, with focus and without.
pub fn woken() -> WinitSettings {
    // Nothing but the clock starts a frame: a mouse that moves would otherwise start one for each of its events.
    let mode = UpdateMode::Reactive {
        wait: Duration::MAX,
        react_to_device_events: false,
        react_to_user_events: true,
        react_to_window_events: false,
    };
    WinitSettings { focused_mode: mode, unfocused_mode: mode }
}

/// What a frame tells the clock.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Beat {
    /// A frame began at `at`; the next is wanted `every` after this one was due.
    Frame { at: Instant, every: Duration },
    /// No more frames are wanted from the clock (the limit was taken off).
    Rest,
}

/// The limit as the loop has it.
#[derive(Resource, Default)]
struct Pace {
    /// The limit the loop runs under (0: none, the loop is the game's own).
    limit: u32,
    /// How the loop ran before a limit was set, to give back when the limit is taken off (a game may have set its own).
    before: Option<WinitSettings>,
    /// The clock's thread, from the first limit on.
    clock: Option<Sender<Beat>>,
}

impl Pace {
    /// Starts the clock: `wake` wakes the window's loop, and says `false` when the loop is no more.
    fn start(&mut self, wake: impl Fn() -> bool + Send + 'static) {
        let (to_clock, beats) = mpsc::channel();
        let clock = std::thread::Builder::new().name("frame limit".into()).spawn(move || clock(&beats, wake, RETRY));
        match clock {
            Ok(_) => self.clock = Some(to_clock),
            Err(e) => warn!("frame limit: no thread for the clock, so no limit: {e}"),
        }
    }

    fn tell(&self, beat: Beat) {
        if let Some(clock) = &self.clock {
            // A clock that is gone (the loop ended under it) has nothing left to wake.
            let _ = clock.send(beat);
        }
    }
}

/// When the frame after the one that began at `at` is due, the one that began having been due at `due`.
///
/// On the grid while frames keep to it, so that the frames a second are the limit exactly and a late frame is made up
/// for; a frame a whole gap late has the next one at once and the grid from there; and a frame that began before the
/// clock woke it (something else started it) has the next one a gap after itself, never sooner.
fn next_due(due: Option<Instant>, at: Instant, every: Duration) -> Instant {
    match due {
        Some(due) if at < due => at + every,
        Some(due) if at.duration_since(due) < every => due + every,
        Some(_) => at,
        None => at + every,
    }
}

/// Returns at `due`, not before and not a millisecond after.
fn sleep_until(due: Instant) {
    loop {
        let left = due.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return;
        }
        if left > SPIN {
            std::thread::sleep(left - SPIN);
        } else {
            std::hint::spin_loop();
        }
    }
}

/// The clock: for every frame that began, wakes the loop when the next one is due. Ends with the game (`beats` closed,
/// or `wake` saying that the loop is gone).
fn clock(beats: &Receiver<Beat>, wake: impl Fn() -> bool, retry: Duration) {
    let mut due = None;
    // A frame was woken and has not begun yet.
    let mut woke = false;
    // A beat that came while the clock slept.
    let mut came: Option<Beat> = None;
    loop {
        let beat = match came.take() {
            Some(beat) => beat,
            None if woke => match beats.recv_timeout(retry) {
                Ok(beat) => beat,
                Err(RecvTimeoutError::Timeout) => {
                    if !wake() {
                        return;
                    }
                    continue;
                }
                Err(RecvTimeoutError::Disconnected) => return,
            },
            None => match beats.recv() {
                Ok(beat) => beat,
                Err(_) => return,
            },
        };
        // Only the newest says where the loop is.
        let beat = beats.try_iter().last().unwrap_or(beat);
        woke = false;
        let Beat::Frame { at, every } = beat else {
            due = None;
            continue;
        };
        let next = next_due(due, at, every);
        due = Some(next);
        sleep_until(next);
        // A frame that began meanwhile needs no waking, and a clock told to rest wakes nothing.
        came = beats.try_iter().last();
        if came.is_some() {
            continue;
        }
        if !wake() {
            return;
        }
        woke = true;
    }
}

/// A frame begins: the clock hears of it, and wakes the next.
fn begin(pace: Res<Pace>, windows: Query<&Window>) {
    if pace.limit == 0 {
        return;
    }
    // As Bevy tells a focused window's loop from an unfocused one's.
    let focused = windows.iter().any(|window| window.focused);
    let frames = if focused { pace.limit } else { pace.limit.min(UNFOCUSED) };
    pace.tell(Beat::Frame { at: Instant::now(), every: every(frames) });
}

/// Gives the loop to the clock when a limit is set, and back when it is taken off.
fn apply(
    settings: Res<GraphicsSettings>,
    winit: Option<ResMut<WinitSettings>>,
    proxy: Option<Res<EventLoopProxyWrapper>>,
    mut pace: ResMut<Pace>,
) {
    let limit = settings.frame_limit();
    if limit == pace.limit {
        return;
    }
    let Some(mut winit) = winit else { return };
    if pace.clock.is_none() {
        // No window's loop to wake (a headless run): nothing to limit.
        let Some(proxy) = proxy else { return };
        let proxy = (**proxy).clone();
        pace.start(move || proxy.send_event(WinitUserEvent::WakeUp).is_ok());
        if pace.clock.is_none() {
            return;
        }
    }
    let was = std::mem::replace(&mut pace.limit, limit);
    if limit == 0 {
        *winit = pace.before.take().unwrap_or_default();
        pace.tell(Beat::Rest);
    } else if was == 0 {
        pace.before = Some(std::mem::replace(&mut *winit, woken()));
        // This frame began without the clock: from here the clock wakes the next, and `begin` tells it of each.
        pace.tell(Beat::Frame { at: Instant::now(), every: every(limit) });
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::Arc;

    use super::*;

    /// An app under `limit`, its clock waking nothing but a counter.
    fn app_with(limit: u32) -> (App, Arc<AtomicU32>) {
        let mut app = App::new();
        app.insert_resource(GraphicsSettings { fps_limit: limit, ..default() }).insert_resource(WinitSettings::game()).add_plugins(FrameLimitPlugin);
        let wakes = Arc::new(AtomicU32::new(0));
        let counted = wakes.clone();
        app.world_mut().resource_mut::<Pace>().start(move || {
            counted.fetch_add(1, Ordering::SeqCst);
            true
        });
        (app, wakes)
    }

    /// Waits for `wakes` to reach `count`, a second at most.
    fn reached(wakes: &AtomicU32, count: u32) -> bool {
        let until = Instant::now() + Duration::from_secs(1);
        while wakes.load(Ordering::SeqCst) < count && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(1));
        }
        wakes.load(Ordering::SeqCst) >= count
    }

    #[test]
    fn without_a_limit_the_loop_is_left_as_it_was() {
        let (mut app, wakes) = app_with(0);
        app.insert_resource(WinitSettings::desktop_app());
        app.update();
        app.update();
        let winit = app.world().resource::<WinitSettings>();
        assert_eq!(winit.focused_mode, WinitSettings::desktop_app().focused_mode, "a game's own loop is not touched");
        std::thread::sleep(Duration::from_millis(30));
        assert_eq!(wakes.load(Ordering::SeqCst), 0, "and nothing wakes it");
    }

    #[test]
    fn a_limit_gives_the_loop_to_the_clock_and_taking_it_off_gives_it_back() {
        let (mut app, wakes) = app_with(200);
        app.update();
        let winit = app.world().resource::<WinitSettings>().clone();
        for mode in [winit.focused_mode, winit.unfocused_mode] {
            assert_eq!(
                mode,
                UpdateMode::Reactive { wait: Duration::MAX, react_to_device_events: false, react_to_user_events: true, react_to_window_events: false },
                "only a wake-up starts a frame"
            );
        }
        assert!(reached(&wakes, 1), "the clock wakes the frame after the one the limit was set in");

        app.world_mut().resource_mut::<GraphicsSettings>().fps_limit = 100;
        app.update();
        assert_eq!(app.world().resource::<WinitSettings>().focused_mode, winit.focused_mode, "another limit is the same loop");
        assert!(reached(&wakes, 2), "and the clock wakes on");

        app.world_mut().resource_mut::<GraphicsSettings>().fps_limit = 0;
        app.update();
        let winit = app.world().resource::<WinitSettings>().clone();
        assert_eq!(winit.focused_mode, UpdateMode::Continuous, "as fast as it can again");
        assert_eq!(winit.unfocused_mode, WinitSettings::game().unfocused_mode);
        // The wake-up of the frame before may still come; after it, none.
        std::thread::sleep(Duration::from_millis(40));
        let then = wakes.load(Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(60));
        assert_eq!(wakes.load(Ordering::SeqCst), then, "the clock rests");
    }

    #[test]
    fn a_run_that_takes_every_frame_is_not_paced() {
        let (mut app, wakes) = app_with(144);
        app.insert_resource(Unpaced);
        app.update();
        app.update();
        assert_eq!(app.world().resource::<WinitSettings>().focused_mode, UpdateMode::Continuous);
        std::thread::sleep(Duration::from_millis(30));
        assert_eq!(wakes.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn the_next_frame_is_due_on_the_grid_and_at_once_after_a_frame_a_gap_late() {
        let (t, gap) = (Instant::now(), Duration::from_millis(10));
        let ms = Duration::from_millis;
        assert_eq!(next_due(None, t, gap), t + gap, "the first frame starts the grid");
        assert_eq!(next_due(Some(t), t + Duration::from_micros(80), gap), t + gap, "woken on time: a gap after it was due, not after it began");
        assert_eq!(next_due(Some(t), t + ms(6), gap), t + gap, "a late frame is made up for");
        assert_eq!(next_due(Some(t), t + ms(10), gap), t + ms(10), "a frame a gap late: the next at once");
        assert_eq!(next_due(Some(t), t + ms(37), gap), t + ms(37), "and the grid from there");
        assert_eq!(next_due(Some(t + ms(8)), t, gap), t + gap, "a frame something else began early: a gap after it, never sooner");
    }

    #[test]
    fn a_machine_slower_than_the_limit_is_never_made_to_wait() {
        // Frames of 12 ms under a gap of 10: each is due before it can begin.
        let (gap, cost) = (Duration::from_millis(10), Duration::from_millis(12));
        let mut at = Instant::now();
        let mut due = None;
        for frame in 0..100 {
            let next = next_due(due, at, gap);
            assert!(next <= at + cost, "frame {frame}: the next is due {:?} after this one ends", next.saturating_duration_since(at + cost));
            due = Some(next);
            at += cost;
        }
    }

    #[test]
    fn the_clock_wakes_a_frame_when_it_is_due_and_again_when_it_does_not_begin() {
        let (to_clock, beats) = mpsc::channel();
        let wakes = Arc::new(AtomicU32::new(0));
        let counted = wakes.clone();
        let clock = std::thread::spawn(move || {
            clock(
                &beats,
                move || {
                    counted.fetch_add(1, Ordering::SeqCst);
                    true
                },
                Duration::from_millis(30),
            );
        });
        let (began, gap) = (Instant::now(), Duration::from_millis(20));
        to_clock.send(Beat::Frame { at: began, every: gap }).unwrap();
        assert!(reached(&wakes, 1));
        assert!(began.elapsed() >= gap, "not before it is due: woken {:?} after the frame began", began.elapsed());
        assert!(reached(&wakes, 2), "a frame that does not begin is woken again");
        // Told to rest while it sleeps towards a frame, it wakes nothing.
        to_clock.send(Beat::Frame { at: Instant::now(), every: gap }).unwrap();
        to_clock.send(Beat::Rest).unwrap();
        std::thread::sleep(Duration::from_millis(50));
        let then = wakes.load(Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(80));
        assert_eq!(wakes.load(Ordering::SeqCst), then, "at rest");
        drop(to_clock);
        clock.join().expect("the clock ends with the game");
    }
}
