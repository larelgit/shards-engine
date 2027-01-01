<p align="center">
  <img src="docs/media/banner.svg" width="100%" alt="Shards: a deterministic game engine in Rust that coding agents can play, test and debug from the terminal">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Rust-1.99-3f8fd8?style=flat-square&labelColor=121a33&logo=rust&logoColor=white" alt="Rust 1.99">
  <img src="https://img.shields.io/badge/Bevy-0.20-3f8fd8?style=flat-square&labelColor=121a33" alt="Bevy 0.20">
  <img src="https://img.shields.io/badge/platforms-Windows%20%7C%20Linux-3f8fd8?style=flat-square&labelColor=121a33" alt="Windows and Linux">
  <img src="https://img.shields.io/badge/LLM%20inside-none-3f8fd8?style=flat-square&labelColor=121a33" alt="No LLM inside">
  <a href="#license"><img src="https://img.shields.io/badge/license-MIT%20or%20Apache--2.0-3f8fd8?style=flat-square&labelColor=121a33" alt="License: MIT or Apache-2.0"></a>
</p>

<p align="center">
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="#what-an-agent-sees"><b>What an agent sees</b></a> ·
  <a href="#features"><b>Features</b></a> ·
  <a href="#make-a-game-on-shards-step-by-step"><b>Make a game</b></a> ·
  <a href="docs/manual.md"><b>Manual</b></a> ·
  <a href="CHANGELOG.md"><b>Changelog</b></a>
</p>

Shards is built on Bevy 0.20. A game depends on one crate, `shards`, and gets a fixed-tick simulation, physics, a character controller, data-driven combat, generated regions, NPC enemies, co-op, saves, UI, audio and the tools to package it for players. All of it is open to agents (Claude Code, Codex and the like) through the `shards` CLI: the world as text, typed actions, time on demand, replays and snapshots.

## Built with Shards: Cranium

<p align="center">
  <a href="https://www.linkedin.com/feed/update/urn:li:activity:7544583143614398464/"><img src="docs/media/cranium-preview.webp" width="640" alt="Cranium gameplay preview captured in the Shards engine"></a>
  <br>
  <sub><b>Cranium</b>, an in-development, narrative first-person game. In-engine gameplay footage. <a href="https://www.linkedin.com/feed/update/urn:li:activity:7544583143614398464/">Watch the original video.</a></sub>
</p>

## Why Shards

<table>
  <tr>
    <td width="50%" valign="top"><b>Agents are first-class players</b><br><code>observe</code> describes the world as text, <code>act</code> calls typed tools, <code>step</code> moves time. An agent does not need to read pixels.</td>
    <td width="50%" valign="top"><b>No AI inside</b><br>The engine has no LLM, built-in agent, model call or API key. The game is an environment; an agent, a person, a script or CI drives it from outside.</td>
  </tr>
  <tr>
    <td valign="top"><b>Deterministic by design</b><br>The same seed and inputs give the same game; replays recorded on Windows 11 match on Linux (Ubuntu 24.04 under WSL1, the same x86_64 machine). Every session is a replay that checks the next build.</td>
    <td valign="top"><b>Content, not code</b><br>Numbers, attacks, enemies, screens, texts, sounds, looks and effects are files that reload while the game runs.</td>
  </tr>
  <tr>
    <td valign="top"><b>Bugs stop where they happen</b><br>A broken invariant, a panicking system or a co-op desync stops the game on that tick, with a replay saved.</td>
    <td valign="top"><b>One dependency</b><br>A game never changes engine code. The template game shows the whole path, from a copy to a build for players.</td>
  </tr>
</table>

## What an agent sees

<p align="center">
  <img src="docs/media/fight.gif" width="640" alt="The sandbox's boss, the Frost Warden, swings at the player; a red zone on the ground shows where the strike lands, and the player hits back">
  <br>
  <sub>The sandbox's boss fight, driven from the terminal with <code>step</code>, <code>dodge</code> and <code>light_attack</code>. Frames from <code>shards shot</code> on a game run with <code>--offscreen</code>.</sub>
</p>

The game runs paused, so nothing happens between commands. In this fight, the agent runs time until the boss winds up, reads where the strike will land, and rolls away. This is real output from the sandbox (`cargo shards` in this repository), shortened where it says `…`.

**1. Run time until the boss winds up**

```console
$ shards step 300 --until "journal:winds up"
ran 208 ticks (0 → 208), stopped: journal: 208 e6 winds up shockwave (0.50s) ≈ line 9m×1.6m
ticks: avg 0.32 ms, max 1.83 ms (tick 1), budget 16.7 ms
CHANGES
  ~ e6 Boss "Frost Warden": +windup shockwave 0.50s (zone line 9m×1.6m); +fight e5 · token · leash 11/26m; moved 10.6m S
  …
JOURNAL
  2 e6 guard → fight e5
  2 e6 takes an attack token on e5 (1/1)
  208 e6 winds up shockwave (0.50s) ≈ line 9m×1.6m
```

**2. Read where the strike will land**

```console
$ shards observe
tick 208 (3.47s) | paused | speed 1x | seed 42 | you e5
YOU  e5 Player  hp 100/100  stam 100/100  poise 60/60  flask 3/3  player  at (0.0, 12.0) facing N
ALERT in hit zone of e6 shockwave (lands in 0.50s): move 1.3m E to leave it
SEEN (by threat)
  e6 Boss "Frost Warden"  hp 600/600  poise 140/140  windup shockwave 0.50s (zone line 9m×1.6m)  fight e5 · token · leash 11/26m  warden  phase 1  7.4m N  scr(640,252)
  e7 Skeleton  hp 40/40  poise 20/20  idle · leash 0/30m  skeleton  15.6m NW  occluded  scr(277,228)
  …
```

**3. Roll out of the way**

```console
$ shards act dodge away_from=e6
ok: roll (S)

$ shards step 60
ran 60 ticks (208 → 268)
ticks: avg 0.36 ms, max 1.41 ms (tick 240), budget 16.7 ms
CHANGES
  ~ e5 Player: moved 4.0m S
  ~ e6 Boss "Frost Warden": windup shockwave 0.50s (zone line 9m×1.6m) → recovery shockwave 0.75s
```

The roll is an ordinary player input: the agent's tools go through the same `Intent` as the keyboard, and the session's replay records them.

<table>
  <tr>
    <td width="50%"><img src="docs/media/region.png" alt="A generated region: grass, bushes and rocks over the tiles, and two skeletons coming from their camp"></td>
    <td width="50%"><img src="docs/media/telegraph.png" alt="The Frost Warden raises its sword; a red decal on the ground marks the line its shockwave will hit, and the player rolls out of it"></td>
  </tr>
  <tr>
    <td align="center"><sub>A generated region (<code>regen region=wilds seed=42</code>): foliage scattered over the tiles, and skeletons from a camp.</sub></td>
    <td align="center"><sub>A telegraph: the decal shows where the shockwave lands, half a second before it does.</sub></td>
  </tr>
</table>

## Quick start

> [!TIP]
> Starting a game in a folder of its own, outside this repository? Use the [external developer quickstart](docs/external-quickstart.md).

Rust is installed through [rustup](https://rustup.rs/), and the version comes from `rust-toolchain.toml`. On Linux, install the system packages once:

```bash
sudo apt install pkg-config libasound2-dev libudev-dev
```

**Start the sandbox** without a window, paused: time moves only on `step`. It takes a free port and writes it to a file.

```bash
cargo sandbox --headless --paused --port 0 --port-file /tmp/shards.port &
export SHARDS_PORT_FILE=/tmp/shards.port
```

**Play it** from the same or another terminal (in another one, set `SHARDS_PORT_FILE` there too):

```bash
cargo shards wait                          # ready: tick 0 · pid 4242 · seed 42 · port 40817
cargo shards observe                       # a text snapshot of the world + the journal since last time
cargo shards tools                         # what can be done (--json: with argument schemas)
cargo shards act attack target=e6 repeat=true
cargo shards step --until journal:winds    # the reply has CHANGES and JOURNAL
cargo shards content check                 # ok: 304 definitions in 109 files
cargo shards save-replay                   # the session from tick 0 → replays/tick<T>.json
cargo shards quit                          # stop the game
```

**Check a recorded session** without a window; `--verify` compares it with the recording:

```bash
cargo sandbox --replay tests/replays/combat_prototype.json --verify
# replay finished at tick 2307: identical to the recording (39 checks)
```

**Open a window** with the game, and take a screenshot with `eN` labels (needs a display and a GPU):

```bash
cargo sandbox
cargo shards shot
```

<details>
<summary><b>Controls in the window</b></summary>

| Input | Action |
|---|---|
| <kbd>W</kbd> <kbd>A</kbd> <kbd>S</kbd> <kbd>D</kbd> or arrows | Walk |
| Mouse | Camera |
| <kbd>Space</kbd> | Jump |
| <kbd>Shift</kbd> | Sprint |
| <kbd>Ctrl</kbd> | Roll |
| Left / right mouse button | Light / heavy attack |
| <kbd>Q</kbd> | Block |

</details>

<details>
<summary><b>Good to know: aliases, build time, tokens, stopping the game</b></summary>

- `cargo sandbox` and `cargo shards` are aliases from `.cargo/config.toml` (`cargo run -p sandbox --` and `cargo run -q -p shards_cli --`); flags after them go to the game or to the CLI.
- The first build of Bevy is slow, and `.cargo/config.toml` limits it to four parallel jobs (raise `jobs` if you have the RAM).
- Run `shards` from the game folder or below it: the token that lets it talk to the game lies in `.shards/<port>.token`.
- On Linux, `kill <pid>` with the pid from `wait` also stops the game. Do not use `kill -9`: the game removes its token and port file as it closes. Windows has no signals, so use `cargo shards quit` there.

</details>

## Features

Open a group for the details; the [manual](docs/manual.md) has the full reference.

<details>
<summary><b>For agents</b>: the world as text, typed tools, time on demand, replays, snapshots, fuzzing</summary>

- `observe` returns the world as text (what is in view, threats, landmarks, what changed); `act` calls typed tools, and `shards tools --json` gives their argument schemas.
- A journal of game events and `warn!`/`error!` lines, each with its tick; enemy attacks are announced before they land (`e6 winds up slam (0.50s)`).
- `step N --until <condition>` runs the simulation up to a journal line, a distance or a game-defined condition; when the game is paused, time moves only on `step`.
- Invariants (`shards assert add`) and panicking systems stop the game on the tick they happen and save a replay; `shards fuzz` and `shards soak` play with seeded inputs until a rule or the sync breaks.
- Scenario files (`*.scenario`) hold commands, expectations and invariants; the same file runs against a live game and inside `cargo test`.
- Replays record every session from tick 0; `--replay FILE --verify` names the first check that diverged, with or without a window.
- Snapshots save the state at any tick and load it back; a replay can start from a snapshot.
- `shards shot` takes a screenshot with `eN` entity labels and a legend, also without a window (`--offscreen`).
- A stand of one host and several clients starts with one command, with simulated latency and packet loss.
- A developer menu (F10) and a console (`` ` ``) call the same tools as the CLI.

</details>

<details>
<summary><b>Gameplay</b>: character controller, combat as data, NPCs, navigation</summary>

- A kinematic character controller (walk, sprint, jump, ledge climb, swim) on a physics layer, an input map for keyboard, mouse and gamepad, a third-person camera and a first-person one (at the body's eye, with a view model).
- Combat as data: actions with phases, hit windows, invulnerability, cancels and stamina costs; movesets, block, parry, dodge, lock-on, statuses, ground telegraphs; a game has its say before a death (survive, or go down for a partner to revive).
- Animation from content: a set maps states and actions to the clips of a glTF skeleton; attack and roll displacement is baked from the clips.
- NPCs with behaviour state machines, sight, hearing and memory, and attack plans, all in content; a leash keeps an enemy near its home.
- A combat director hands out attack tokens, so a limited number of enemies attack at once.
- Navigation on a navmesh baked per tile and stitched across the region; `move_to` and `path_to` use the same routes.

</details>

<details>
<summary><b>World</b>: generated regions, dungeons, levels from Blender, streaming</summary>

- Procedural regions: tiles with sockets on their edges, rotations, weights and points of interest, assembled by a solver with checks, retries and a fallback map.
- The same seed, generator version and content give the same region byte for byte; `shards worldgen` checks a thousand seeds in one command.
- Dungeons from the same generator.
- Levels from Blender: glTF with custom properties becomes colliders, sensors, markers, prefabs and components.
- Regions load through a loading screen; active zones around the players keep the rest dormant, and tile visuals stream in by distance.

</details>

<details>
<summary><b>Co-op</b>: host-authoritative sessions, prediction, desync detection, Steam relay</summary>

- Host-authoritative sessions: clients send input, the host runs the world and sends the state; one code path for single player, host and client.
- Prediction of the player's own body and smoothing of the other players' bodies.
- Desync detection (`net: desync …`).
- In-memory, UDP (LAN) and Steam relay transports (the relay sits behind the optional `steam` feature); `--net-sim latency=150,loss=0.02` simulates a bad link.
- Saves work in co-op: the character travels with the player, the world is stored by the host.

</details>

<details>
<summary><b>Content, UI and audio</b>: hot-reloaded RON, prefabs, screens, localization, layered music</summary>

- Numbers and definitions are RON files (`assets/content/**/*.<kind>.ron`) that reload while the game runs; an error names the file, the line and the id and keeps the previous version.
- Prefabs by component name with `extends`; `--check-content` finds broken references without starting the game.
- HUD and menus are content (`*.screen.ron`, themes); agents read the UI tree and click through it with `ui_read` and `ui_click`.
- Fluent localization: languages as content, parameters and plurals, the language switched while the game runs.
- Audio: sounds, buses with the player's volumes, voices with priorities and limits, positional sounds and music in layers that follow the game; agents listen through the `audio` tool.

</details>

<details>
<summary><b>Saves and settings</b>: versioned slots with migrations, autosave, key rebinding</summary>

- Saves: engine and game sections, slots, a versioned format with migrations, atomic writes with three copies and recovery, autosave, Continue in the main menu.
- Player settings (graphics, audio, controls, accessibility) in `settings.toml`, with key rebinding.

</details>

<details>
<summary><b>Look and platform</b>: stylised materials, effects, lights, budgets, packaging</summary>

- Stylised materials from content: toon bands, flat low-poly faces, outlines, glow.
- Foliage and small props scattered over region tiles from content, with levels of detail.
- Particle effects from pools, attack telegraphs drawn as decals on the ground, and gore from content: marks (blood, holes) laid on any wall, floor or ceiling, and chunks of debris that bounce and stay where they land.
- Lights from content (point and spot, colour or temperature, flicker, a shadow budget) and colour-grading volumes that blend the picture's palette where the player stands.
- Performance budgets: tick time in every `step` reply, frame time in `shards status`, and an autotest (`--perf`) that checks the budgets of a reference scene.
- Crash reports with the stack, the machine, the log and a replay of the session.
- `shards package` builds a game for players and checks the result (Windows and Linux).
- The game runs without a window (`--headless`), or with the GPU drawing but no window (`--offscreen`).

</details>

## Make a game on Shards, step by step

A game is a separate repository with one dependency, `shards`. The starting point is [`template/`](template/README.md): a minimal game with a hero, an enemy, an arena, a generated valley, numbers in content, its own agent tool, a scenario, a replay and tests. Details for every step are in [`template/README.md`](template/README.md).

> [!IMPORTANT]
> If you are setting up Shards outside this repository for the first time, start with the [external developer quickstart](docs/external-quickstart.md), which pins matching template, engine and CLI revisions and includes Windows and Linux checks. The detached workflow still needs independent validation.

### 1. Copy the template

Start from a source checkout at the same revision as your game dependency (see the external developer quickstart), and rename the package:

```bash
mkdir -p ~/games && cp -r template ~/games/pit && cd ~/games/pit && git init
grep -rIl my_game . | grep -v Cargo.lock | xargs sed -i 's/my_game/pit/g'   # the package `pit` and the settings folder `SettingsAppId::new("pit")`; Cargo.lock fixes itself
```

### 2. Depend on the engine by git

In `Cargo.toml`, replace the path (`../crates/shards`) with a git dependency on the CI-verified development revision:

```toml
[dependencies]
shards = { git = "https://github.com/larelgit/shards-engine", rev = "d251cef61c413adf7cae3f20b8c9e16eb8b4f489", default-features = false }
```

Install the CLI of the same revision:

```bash
cargo install --locked shards_cli --git https://github.com/larelgit/shards-engine --rev d251cef61c413adf7cae3f20b8c9e16eb8b4f489
```

- **Keep the three together.** Pin the template copy, dependency and CLI to the same revision. The build does not change until you change the git pin and lockfile.
- **Do not use older tags.** The template uses saves, co-op, screens and texts, so it needs the engine of phases C–E (`0.4.0`); `0.2.0` and `0.3.0` will not do, and the `v0.4.0` tag's CI had failures. Versions and tags are described in [CHANGELOG.md](CHANGELOG.md).
- **Features are yours to switch.** `default-features = false` lets your game turn features (`render`, `remote`, `hot_reload`, `audio`, `gamepad`, …) on in its own `[features]`.
- **Nothing else to add.** Bevy, serde and schemars come through `shards`.

### 3. Assemble the app

`main` is one line, and `build_app` assembles the engine and the game. `shards::run` reads the command line and handles `kill` and a closed terminal; `EnginePlugins` is the whole engine from one `EngineConfig`.

```rust
fn main() -> std::process::ExitCode {
    shards::run(pit::build_app)
}

pub fn build_app(config: &EngineConfig) -> App {
    let mut app = App::new();
    app.add_plugins(EnginePlugins::new(EngineConfig { title: "My game".into(), ..config.clone() }))
        .add_plugins(GamePlugin);
    if config.draws() {
        #[cfg(feature = "render")]
        app.add_plugins(visuals::VisualsPlugin);   // meshes, light, camera: only when drawing
    }
    app
}
```

### 4. Build, run, check

```bash
cargo test                       # the template's tests, scenarios and replay: no window, seconds
cargo game                       # a window (`cargo game` is `cargo run --`, see .cargo/config.toml)
cargo run -- --check-content     # broken references name the file and the field
cargo game --headless --paused --port 0 --port-file /tmp/my-game.port &   # then drive it with `shards`
```

### 5. Put numbers in content, then add code

Movement, actions, movesets, fighters (prefabs) and enemy behaviour are files in `assets/content/`, and they reload while the game runs. Code adds what files cannot: your own content kind (`ContentDef`), an enemy brain that writes into `Intent`, a tool or a condition for agents (`add_ai_tool`, `add_ai_condition`). Create the world in `OnEnter(EngineState::InGame)`, not in `Startup`.

### 6. Write scenarios, record replays, set up CI

A scenario in `scenarios/*.scenario` runs against a live game (`shards scenario`) and in `cargo test`. Save a good session as a reference (`shards save-replay`) and check it with `cargo run -- --replay tests/replays/smoke.json --verify`. CI runs `cargo test --locked`, `--check-content`, `--worldgen-report valley --seeds 1..1000` and `--verify` for every replay; a working `ci.yml` is in the template's guide.

### 7. Package it for players

```bash
shards package        # writes the program and assets/ to dist/, then checks them
```

The build uses the `dist` profile and feature: window, sound and gamepads, without the `shards` server, hot reload and developer keys. The check runs a copy of the package in a bare environment (`--check-content`, `--smoke 300`) and confirms that the program writes nothing to its own folder.

### Where to go next

The rules that keep a game deterministic (gameplay in `FixedUpdate`, randomness only through `SimRng`, order by `AiId`, control only through `Intent`) are in the template's guide, section ["Determinism: rules for the game"](template/README.md#determinism-rules-for-the-game). Regions, NPC enemies, Blender levels, looks, effects and moving to a newer engine version continue in the [full step list](docs/manual.md#make-a-game-on-shards-step-by-step) of the manual.

## How it works

```mermaid
flowchart LR
  KB[Keyboard, mouse, gamepad] --> I
  AG[Agent, script or CI] -->|shards CLI| T[Agent tools] --> I
  NPC[NPC brains] --> I
  RP[Replays] --> I
  I([Intent]) --> SIM[Fixed tick simulation]
  C[(Content files)] --> SIM
  SIM --> O[World as text, journal]
  SIM --> P[Picture and sound]
```

- **Engine and game.** The engine gives mechanisms and tools: a deterministic tick, physics, a character controller, an action system, a content database and the AI layer. A game gives the content: weapons, attacks, enemies, tiles, story, balance, looks. A mechanism that a second game with a different story would also need belongs to the engine; a concrete "what" belongs to the game's content. So engine code has no names from any particular game, and a game depends only on `shards` and never changes engine code (a test in the template, `manifest.rs`, checks that).
- **The fixed tick.** All gameplay runs in `FixedUpdate`, inside a `SimSet`. Randomness comes only from `SimRng`, and entities are ordered by `AiId`, not by `Entity`. That is what lets a seed and a list of inputs reproduce a game.
- **One way to steer a character.** The keyboard, agent tools, NPC brains and replays all write to `Intent`.
- **The CLI.** `shards` talks to the running game over JSON-RPC: `ai/*` methods on the Bevy Remote Protocol, on 127.0.0.1, with a token per game. There is no MCP layer in between.

<details>
<summary><b>The crates, one by one</b></summary>

| Crate | What it does |
|---|---|
| `shards` | The only dependency of a game: `EnginePlugins`, `EngineConfig`, the standard `main` (`run`), test apps, the prelude |
| `shards_core` | Config, engine states, the loading gate, `Intent` and orders, the module registry |
| `shards_content` | Typed RON definitions, validation, references, hot reload, prefabs |
| `shards_motion` | Physics layer, kinematic character controller, input map, third- and first-person cameras |
| `shards_action` | Data-driven action machine, hits, damage, fighter resources, statuses, telegraphs |
| `shards_level` | Levels from Blender: glTF becomes entities, colliders, volumes and markers |
| `shards_world` | Tiles and sockets, the region generator, manifests, dungeons, region loading, active zones, tile streaming |
| `shards_npc` | Behaviour state machines, perception, the combat director with attack tokens, the attack planner, navmesh navigation |
| `shards_net` | Transports (in-memory, UDP), the link layer, the co-op session, the in-process stand |
| `shards_steam` | Steam lobbies and relay transport, achievements as content, Steam Cloud saves (optional `steam` feature) |
| `shards_save` | Save sections, versioned slots with migrations, atomic writes with backups, autosave |
| `shards_settings` | Player settings: graphics, audio, controls, accessibility |
| `shards_ui` | Screens and widgets from content, screen stack, focus and navigation, the UI tree for agents |
| `shards_locale` | Languages as content, Fluent text with parameters and plurals, language switch at runtime |
| `shards_audio` | Buses, voices with priorities, positional sounds, music in layers that follow the game |
| `shards_look` | Stylised materials as content: colours, toon bands, flat faces, outlines |
| `shards_scatter` | Foliage and small props strewn over region tiles from content, with levels of detail |
| `shards_fx` | Particle effects from pools, attack telegraphs as ground decals, marks on any surface, and debris that lands and stays |
| `shards_hitstop` | Hit stop: a brief hold of the picture (and of the real-time clock when playing alone) when a blow lands, from a table in content |
| `shards_light` | Lights as content: point and spot lights with colour or temperature, flicker (letter patterns, noise) and a shadow budget; colour grading volumes live in the camera |
| `shards_rules` | Rule sets as content: the mode a world plays (difficulty), by class of body and by session size, changed only by the host and out of combat |
| `shards_dev` | The in-game developer menu and console |
| `ai_core` | The AI layer: ids, the world as text, the journal, tools, time control, replays, snapshots, invariants |
| `shards_script` | Scenario files and `--until` conditions (no Bevy) |
| `shards_cli` | The `shards` binary: a thin client for the game's `ai/*` methods |
| `sandbox` | The engine's test arena, built on `shards` like any game |
| `template/` | A minimal game to copy; a separate workspace with `shards` as its only dependency |

</details>

## Status

All five phases of the engine spec are built. The recommended [development revision passed its CI checks](https://github.com/larelgit/shards-engine/actions/runs/48391293829).

| Phase | What it covers | State |
|:---:|---|:---:|
| **A** | The combat prototype | Built |
| **B** | The world: regions, NPCs, navmesh and Blender levels | Built |
| **C** | Co-op, saves and settings | Built |
| **D** | UI, localization and audio | Built |
| **E** | The platform: looks, foliage, effects, performance budgets, Steam, packaging, crash reports and screenshots without a window | Built |

**Still to verify.** These need clean external setups, hardware or accounts that the checks cannot reach:

- [ ] detached template and matching installed CLI verified on Windows and Linux
- [ ] 60 FPS at 1080p on the target PC
- [ ] the packaged build on a clean Windows machine
- [ ] two players over the Steam relay from two accounts

> [!WARNING]
> The published `v0.4.0` tag is not a validated stable release: its [CI](https://github.com/larelgit/shards-engine/actions/runs/39136357640) and [cross-platform replay run](https://github.com/larelgit/shards-engine/actions/runs/39136357516) failed. The subsequent fix is included in the CI-verified development revision recommended above. See the [external developer quickstart and release gates](docs/external-quickstart.md) for further checks. Progress against the spec, item by item, is in [docs/engine-progress.md](docs/engine-progress.md).

Shards is being built for the game *Осколки Предела*, which lives in its own repository. Nothing from that game is in the engine code.

## Documentation

| Document | What is in it |
|---|---|
| [External developer quickstart](docs/external-quickstart.md) | External developer setup and validation gates |
| [Manual](docs/manual.md) | The full reference: every module, its tools, content formats and checks |
| [Template guide](template/README.md) | The game template, step by step |
| [Performance case study](docs/case-studies/headless-performance.md) | Headless performance engineering |
| [Engine specification](docs/engine-tz.md) | What the engine is meant to be |
| [Engine progress](docs/engine-progress.md) | Progress against the specification |
| [Changelog](CHANGELOG.md) | Versions and changes |
| [AGENTS.md](AGENTS.md) | The short core of the rules for coding agents that work in this repository, with an index of topic files in [docs/agents/](docs/agents/) |

## Working on the engine with a coding agent

- There is no LLM in the engine and there must not be one: no built-in or local agents, no model API calls, no API keys. What an agent needs is added as a tool (`add_ai_tool` / `add_ai_query`) or a `shards` command, not as code that thinks for the agent.
- Code, comments and documentation are in English.
- Bevy is pinned at `0.20.0`; do not upgrade it as a side effect of another task.
- Check changes with `cargo test --workspace` and `cargo clippy --workspace --all-targets -- -D warnings`; if the template can see the change, also `cargo test --manifest-path template/Cargo.toml`.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or <https://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or <https://opensource.org/licenses/MIT>)

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.

Third-party assets keep their own licences: the Fira Sans font in `crates/shards_ui/fonts/` is under the SIL Open Font Licence (`FiraSans-OFL.txt`).
