//! The frame counter and the performance panel in the game's picture (the `showfps` dev tool, and two
//! lines of the developer menu): what a developer who plays looks at to see where a frame's time goes.
//!
//! Level 1 is a counter in the top right corner: frames a second and the frame's time. Level 2 is a
//! panel there: the same against the budget, a graph of the last frames, the main world's time split
//! into the simulation's ticks and the rest, the render world's time with its draws and triangles, and
//! the GPU's time pass by pass, the costliest first (a pass that draws several views, as the shadows
//! do, says how many: `x12`). It reads what [`super`] measures and Bevy's render diagnostics, so it
//! shows what `frames` in `ai/status` reports; the passes are there where the GPU times them (Vulkan
//! and DX12) and never in a `dist` build, which has no developer tools at all.
//!
//! What it does not show is which system of the main world costs what: that is a profiler's (the
//! `trace_tracy` feature). The panel itself is drawn by the frames it measures: some 130 UI nodes.
//!
//! Nothing here is simulation state: the tool is a developer query, in no replay.

use std::collections::{BTreeMap, VecDeque};
use std::time::{Duration, Instant};

use ai_core::prelude::*;
use ai_core::tools::{register_tool, ToolKind};
use ai_core::DevCommand;
use bevy::diagnostic::DiagnosticsStore;
use bevy::picking::Pickable;
use bevy::prelude::*;
use schemars::JsonSchema;
use serde::Deserialize;

use super::{Frame, FrameClock, FrameStats};

/// The frames the panel's numbers and graph are of: two seconds at 60 a second.
pub const WINDOW: usize = 120;

/// How often the numbers change, so that they can be read.
const REFRESH: Duration = Duration::from_millis(250);

/// The graph's height, px: a frame of twice the budget fills it.
const GRAPH_HEIGHT: f32 = 48.0;

/// The GPU passes listed.
const PASSES: usize = 10;

/// What of the frames is shown in the picture: 0 nothing, 1 the counter, 2 the panel.
#[derive(Resource, Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct FramePanel {
    pub level: u8,
}

/// The time the simulation's ticks took, frame by frame (measured while the panel shows).
#[derive(Resource, Default)]
struct TickCost {
    started: Option<Instant>,
    /// This frame's ticks so far: their time and how many.
    now: (Duration, u32),
    recent: VecDeque<(Duration, u32)>,
}

/// The panel's root: the level it was built for, and when its numbers were last written.
#[derive(Component)]
struct Root {
    level: u8,
    written: Option<Instant>,
}

#[derive(Component)]
struct Numbers;

/// A column of the graph: the newest frame is the last.
#[derive(Component)]
struct Column(usize);

pub(super) fn plugin(app: &mut App) {
    app.init_resource::<FramePanel>().init_resource::<TickCost>();
    register_tool(app.world_mut(), "showfps", Scope::Dev, ToolKind::Query, showfps);
    app.add_dev_entry(
        "performance",
        "showfps",
        "Frame counter on / off",
        DevCommand::Live(|w, _| Ok(format!("showfps level={}", u8::from(w.resource::<FramePanel>().level != 1)))),
    )
    .add_dev_entry(
        "performance",
        "frame_panel",
        "Performance panel on / off",
        DevCommand::Live(|w, _| Ok(format!("showfps level={}", if w.resource::<FramePanel>().level == 2 { 0 } else { 2 }))),
    )
    .add_systems(FixedFirst, tick_started.run_if(panel_shown))
    .add_systems(FixedLast, tick_ended.run_if(panel_shown))
    .add_systems(Update, show.run_if(ai_core::display::drawn));
}

fn panel_shown(panel: Res<FramePanel>) -> bool {
    panel.level == 2
}

fn tick_started(mut cost: ResMut<TickCost>) {
    cost.started = Some(Instant::now());
}

fn tick_ended(mut cost: ResMut<TickCost>) {
    if let Some(started) = cost.started.take() {
        cost.now.0 += started.elapsed();
        cost.now.1 += 1;
    }
}

/// Show the frames in the game's picture: `level=1` a counter in the corner (frames a second, the
/// frame's time), `level=2` the performance panel (the frame against its budget, a graph, the main
/// world's time and the ticks' share of it, the render world's, draws, triangles and the GPU's time
/// pass by pass), `level=0` nothing. Without `level`: the counter, or nothing when something shows.
#[derive(Deserialize, JsonSchema)]
pub struct ShowFpsArgs {
    /// 0, 1 or 2.
    pub level: Option<u8>,
}

fn showfps(In(call): In<Call<ShowFpsArgs>>, mut panel: ResMut<FramePanel>) -> ToolResult {
    let level = call.args.level.unwrap_or(u8::from(panel.level == 0));
    if level > 2 {
        return Err(format!("level={level} is not a level: 0 hides it, 1 is the frame counter, 2 the performance panel"));
    }
    panel.level = level;
    Ok(match level {
        0 => "the frames are not shown".into(),
        1 => "the frame counter is in the top right corner; `showfps level=2` is the performance panel".into(),
        _ => "the performance panel is in the top right corner; `showfps level=0` hides it".to_string(),
    })
}

/// The numbers of the last [`WINDOW`] frames.
fn recent(clock: &FrameClock) -> (FrameStats, Vec<Frame>) {
    let frames: Vec<Frame> = clock.recent.iter().rev().take(WINDOW).rev().copied().collect();
    let mut stats = FrameStats::default();
    for frame in &frames {
        stats.add(frame, clock.budget);
    }
    (stats, frames)
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// `1234567` as `1.23M`, `12345` as `12.3k`.
fn short(n: f64) -> String {
    match n {
        n if n >= 1e6 => format!("{:.2}M", n / 1e6),
        n if n >= 1e4 => format!("{:.1}k", n / 1e3),
        n => format!("{n:.0}"),
    }
}

/// What the GPU reports of its passes: each outer pass's time (ms) with how many spans it holds, and
/// the triangles of them all. `(path components, value)` of the diagnostics that are fresh.
#[derive(Debug, Default, PartialEq)]
struct Passes {
    /// The costliest first: name, ms, the spans inside it.
    by_cost: Vec<(String, f64, usize)>,
    total_ms: f64,
    triangles: Option<f64>,
}

fn passes<'a>(diagnostics: impl Iterator<Item = (Vec<&'a str>, f64)>) -> Passes {
    let mut outer: BTreeMap<String, (f64, usize)> = BTreeMap::new();
    let mut triangles = None;
    for (path, value) in diagnostics {
        match path.as_slice() {
            ["render", pass, "elapsed_gpu"] => outer.entry((*pass).to_owned()).or_default().0 += value,
            ["render", pass, _, "elapsed_gpu"] => outer.entry((*pass).to_owned()).or_default().1 += 1,
            ["render", .., "clipper_primitives_out"] => *triangles.get_or_insert(0.0) += value,
            _ => {}
        }
    }
    let total_ms = outer.values().map(|(ms, _)| ms).sum();
    let mut by_cost: Vec<(String, f64, usize)> = outer.into_iter().map(|(name, (ms, inside))| (name, ms, inside)).collect();
    // The name breaks a tie, so the list does not shuffle between two refreshes.
    by_cost.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    Passes { by_cost, total_ms, triangles }
}

/// The fresh render diagnostics: those measured within a second (a pass that no longer runs keeps
/// its last value for ever), smoothed.
fn fresh(store: &DiagnosticsStore, now: Instant) -> Passes {
    passes(store.iter().filter_map(|d| {
        let measurement = d.measurement()?;
        if now.saturating_duration_since(measurement.time) > Duration::from_secs(1) {
            return None;
        }
        Some((d.path().components().collect(), d.smoothed().unwrap_or(measurement.value)))
    }))
}

/// The counter's line: `63 fps  15.8 ms`.
fn counter_text(stats: &FrameStats) -> String {
    match stats.fps() {
        Some(fps) => format!("{fps:.0} fps  {:.1} ms", ms(stats.avg())),
        None => "- fps".into(),
    }
}

/// The panel's lines. A pass's time comes before its name: the picture's font is not a fixed-width one,
/// and numbers of one length line the names up.
fn panel_text(stats: &FrameStats, budget: Duration, ticks: &VecDeque<(Duration, u32)>, gpu: Option<&Passes>) -> String {
    let mut out = Vec::new();
    let fps = stats.fps().map_or("-".into(), |f| format!("{f:.0}"));
    out.push(format!("{fps} fps   {:.2} ms   worst {:.2}", ms(stats.avg()), ms(stats.max)));
    out.push(format!("{} of {} frames over {:.2} ms", stats.over_budget, stats.frames, ms(budget)));
    let frames = ticks.len().max(1) as f64;
    let tick_ms = ticks.iter().map(|(d, _)| ms(*d)).sum::<f64>() / frames;
    let per_frame = ticks.iter().map(|(_, n)| f64::from(*n)).sum::<f64>() / frames;
    let main = ms(stats.avg_main());
    out.push(format!("main   {main:6.2} ms   ticks {tick_ms:.2} ({per_frame:.1} a frame)   rest {:.2}", (main - tick_ms).max(0.0)));
    let draws = stats.draws_avg().map_or(String::new(), |d| format!("   draws {}", short(d)));
    let triangles = gpu.and_then(|g| g.triangles).map_or(String::new(), |t| format!("   triangles {}", short(t)));
    out.push(format!("render {:6.2} ms{draws}{triangles}", ms(stats.avg_render())));
    match gpu.filter(|g| !g.by_cost.is_empty()) {
        Some(gpu) => {
            out.push(format!("gpu    {:6.2} ms", gpu.total_ms));
            for (name, pass_ms, inside) in gpu.by_cost.iter().take(PASSES) {
                let inside = if *inside > 1 { format!("  x{inside}") } else { String::new() };
                out.push(format!("  {pass_ms:5.2}  {name}{inside}"));
            }
            if gpu.by_cost.len() > PASSES {
                let rest: f64 = gpu.by_cost[PASSES..].iter().map(|p| p.1).sum();
                out.push(format!("  {rest:5.2}  {} more", gpu.by_cost.len() - PASSES));
            }
        }
        None => out.push("gpu    not timed here (no timestamp queries, or a dist build)".into()),
    }
    out.join("\n")
}

/// A column of the graph for a frame that cost `cost`: its height (px) and its colour.
fn column(cost: Duration, budget: Duration) -> (f32, Color) {
    let share = (cost.as_secs_f32() / budget.as_secs_f32().max(1e-6)) * 0.5;
    let color = match share {
        s if s <= 0.5 => Color::srgb(0.35, 0.85, 0.4),
        s if s <= 1.0 => Color::srgb(0.95, 0.8, 0.25),
        _ => Color::srgb(0.95, 0.3, 0.25),
    };
    ((share.clamp(0.0, 1.0) * GRAPH_HEIGHT).max(1.0), color)
}

fn root(level: u8) -> (Node, BackgroundColor, GlobalZIndex, Pickable, Root) {
    let node = Node {
        position_type: PositionType::Absolute,
        top: Val::Px(6.0),
        right: Val::Px(6.0),
        padding: UiRect::all(Val::Px(6.0)),
        flex_direction: FlexDirection::Column,
        row_gap: Val::Px(4.0),
        ..default()
    };
    (node, BackgroundColor(Color::srgba(0.02, 0.02, 0.04, 0.85)), GlobalZIndex(90), Pickable::IGNORE, Root { level, written: None })
}

type Columns<'w, 's> = Query<'w, 's, (&'static Column, &'static mut Node, &'static mut BackgroundColor)>;

fn show(
    mut commands: Commands,
    panel: Res<FramePanel>,
    mut cost: ResMut<TickCost>,
    clock: Res<FrameClock>,
    store: Option<Res<DiagnosticsStore>>,
    mut roots: Query<(Entity, &mut Root)>,
    (mut numbers, mut columns): (Query<&mut Text, With<Numbers>>, Columns),
) {
    // This frame's ticks have run (the fixed loop is before `Update`).
    let ticks = std::mem::take(&mut cost.now);
    if panel.level == 2 {
        if cost.recent.len() == WINDOW {
            cost.recent.pop_front();
        }
        cost.recent.push_back(ticks);
    } else if !cost.recent.is_empty() {
        cost.recent.clear();
    }
    let built = roots.iter_mut().next();
    if built.as_ref().is_none_or(|(_, root)| root.level != panel.level) {
        if let Some((entity, _)) = built {
            commands.entity(entity).despawn();
        }
        if panel.level > 0 {
            let font = (TextFont::from_font_size(if panel.level == 1 { 16.0 } else { 13.0 }), TextColor(Color::srgb(0.9, 0.95, 0.9)));
            let root = commands.spawn(root(panel.level)).with_child((Text::new(""), font, Numbers, Pickable::IGNORE)).id();
            if panel.level == 2 {
                let graph = Node { height: Val::Px(GRAPH_HEIGHT), align_items: AlignItems::FlexEnd, column_gap: Val::Px(1.0), ..default() };
                commands.spawn((graph, Pickable::IGNORE, ChildOf(root))).with_children(|graph| {
                    for i in 0..WINDOW {
                        let bar = Node { width: Val::Px(2.0), height: Val::Px(1.0), ..default() };
                        graph.spawn((bar, BackgroundColor(Color::NONE), Pickable::IGNORE, Column(i)));
                    }
                });
            }
        }
        return;
    }
    let Some((_, mut root)) = built else { return };
    let (stats, frames) = recent(&clock);
    let now = Instant::now();
    if root.written.is_none_or(|at| now.saturating_duration_since(at) >= REFRESH) {
        root.written = Some(now);
        let body = if root.level == 1 {
            counter_text(&stats)
        } else {
            let gpu = store.as_deref().map(|store| fresh(store, now));
            panel_text(&stats, clock.budget, &cost.recent, gpu.as_ref())
        };
        if let Some(mut text) = numbers.iter_mut().next()
            && text.0 != body
        {
            text.0 = body;
        }
    }
    // The newest frame is the last column; a game that has drawn fewer leaves the first ones empty.
    let empty = WINDOW - frames.len();
    for (column_of, mut node, mut color) in &mut columns {
        let (height, shade) = match column_of.0.checked_sub(empty).and_then(|i| frames.get(i)) {
            Some(frame) => column(frame.cost(), clock.budget),
            None => (1.0, Color::NONE),
        };
        if node.height != Val::Px(height) {
            node.height = Val::Px(height);
        }
        if color.0 != shade {
            color.0 = shade;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stats(frames: &[(u64, u64)]) -> FrameStats {
        let mut stats = FrameStats::default();
        let start = Instant::now();
        let mut at = start;
        for (i, &(main, render)) in frames.iter().enumerate() {
            let frame = Frame {
                frame: i as u64 + 1,
                at,
                main: Duration::from_millis(main),
                render: Some(Duration::from_millis(render)),
                draws: Some(800),
            };
            stats.add(&frame, Duration::from_millis(16));
            at += Duration::from_millis(20);
        }
        stats
    }

    #[test]
    fn the_passes_are_listed_by_cost_with_the_spans_inside_them() {
        let got = passes(
            [
                (vec!["render", "main_opaque_pass_3d", "elapsed_gpu"], 2.0),
                (vec!["render", "shadows", "elapsed_gpu"], 4.0),
                (vec!["render", "shadows", "light_0", "elapsed_gpu"], 1.5),
                (vec!["render", "shadows", "light_1", "elapsed_gpu"], 2.5),
                (vec!["render", "shadows", "light_1", "clipper_primitives_out"], 400.0),
                (vec!["render", "main_opaque_pass_3d", "clipper_primitives_out"], 600.0),
                (vec!["render", "shadows", "elapsed_cpu"], 9.0),
                (vec!["fps"], 60.0),
            ]
            .into_iter(),
        );
        assert_eq!(got.by_cost, vec![("shadows".to_owned(), 4.0, 2), ("main_opaque_pass_3d".to_owned(), 2.0, 0)]);
        assert_eq!(got.total_ms, 6.0, "the inner spans are inside the outer one");
        assert_eq!(got.triangles, Some(1000.0));
        assert_eq!(passes(std::iter::empty()), Passes::default());
    }

    #[test]
    fn the_panel_says_where_the_frame_goes() {
        let stats = stats(&[(6, 10), (6, 10), (8, 30)]);
        let ticks: VecDeque<(Duration, u32)> = [(Duration::from_millis(2), 1), (Duration::from_millis(2), 1), (Duration::from_millis(5), 2)].into();
        let gpu = passes([(vec!["render", "shadows", "elapsed_gpu"], 4.0), (vec!["render", "shadows", "a", "elapsed_gpu"], 4.0)].into_iter());
        let text = panel_text(&stats, Duration::from_millis(16), &ticks, Some(&gpu));
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "50 fps   16.67 ms   worst 30.00");
        assert_eq!(lines[1], "1 of 3 frames over 16.00 ms");
        assert_eq!(lines[2], "main     6.67 ms   ticks 3.00 (1.3 a frame)   rest 3.67");
        assert_eq!(lines[3], "render  16.67 ms   draws 800");
        assert_eq!(lines[4], "gpu      4.00 ms");
        assert_eq!(lines[5], "   4.00  shadows", "one span inside is no count");
        let two = passes([(vec!["render", "shadows", "elapsed_gpu"], 4.0), (vec!["render", "shadows", "a", "elapsed_gpu"], 1.0), (vec!["render", "shadows", "b", "elapsed_gpu"], 3.0)].into_iter());
        assert!(panel_text(&stats, Duration::from_millis(16), &ticks, Some(&two)).ends_with("   4.00  shadows  x2"));
        assert_eq!(counter_text(&stats), "50 fps  16.7 ms");

        let untimed = panel_text(&stats, Duration::from_millis(16), &ticks, None);
        assert!(untimed.ends_with("gpu    not timed here (no timestamp queries, or a dist build)"), "{untimed}");
        assert_eq!(counter_text(&FrameStats::default()), "- fps");
    }

    #[test]
    fn a_column_is_as_tall_as_its_frame_against_twice_the_budget() {
        let budget = Duration::from_millis(16);
        let (half, green) = column(Duration::from_millis(16), budget);
        assert_eq!(half, GRAPH_HEIGHT / 2.0);
        let (full, yellow) = column(Duration::from_millis(32), budget);
        assert_eq!(full, GRAPH_HEIGHT);
        let (capped, red) = column(Duration::from_millis(100), budget);
        assert_eq!(capped, GRAPH_HEIGHT);
        assert!(green != yellow && yellow != red);
        assert_eq!(column(Duration::ZERO, budget).0, 1.0);
    }

    #[test]
    fn large_numbers_are_short() {
        assert_eq!(short(812.0), "812");
        assert_eq!(short(12_345.0), "12.3k");
        assert_eq!(short(1_234_567.0), "1.23M");
    }
}
