# External developer quickstart (preview)

This guide starts a game in a **separate directory**, using Shards as its sole Cargo dependency. No model, API key or engine-side coding agent is required. The goal is to compile the template, drive its hero from a terminal and verify a prerecorded session before changing the game.

## Choose a revision

Use commit `d251cef61c413adf7cae3f20b8c9e16eb8b4f489` for the template, engine dependency and CLI together. This is a **CI-verified development revision**, not a new release or a promise of API stability.

[CI at this revision](https://github.com/larelgit/shards-engine/actions/runs/48391293829) completed successfully on December 9, 2026: 3,825 workspace tests and 8 performance tests passed (some tests skipped), the template passed 45 tests and verified its two reference replays, and the headless sandbox passed its live scenarios. The template's automated job uses a local path dependency; this detached Git-dependency walkthrough has not yet been run by an external developer.

The older `v0.4.0` tag must not be treated as a green release: its [CI run](https://github.com/larelgit/shards-engine/actions/runs/39136357640) and [cross-platform replay run](https://github.com/larelgit/shards-engine/actions/runs/39136357516) failed. The release changed the engine version without updating two snapshot-based replay fixtures and a hard-coded test value. [The fix](https://github.com/larelgit/shards-engine/commit/5fbb8bb917d2d615e78a6864a5c5fb5d98ac62dc) is included in the revision above.

## 1. Prerequisites

- Git and [rustup](https://rustup.rs/). The pinned repository's `rust-toolchain.toml` selects Rust 1.99.0 and its components. The first compilation downloads and builds Bevy and dependencies; allow substantial time, memory and disk space.
- Linux (Ubuntu/Debian): install a C toolchain and required system development libraries:
  ```bash
  sudo apt-get update
  sudo apt-get install build-essential pkg-config libasound2-dev libudev-dev
  ```
- Windows: install [Visual Studio Build Tools](https://visualstudio.microsoft.com/downloads/) with **Desktop development with C++**, MSVC x64 tools and a Windows SDK. Use the x86_64-pc-windows-msvc Rust toolchain (the template uses `link.exe`). Open PowerShell from the x64 Native Tools command environment if your ordinary terminal cannot find the linker.
- A working graphics driver is needed for the optional graphical run. The headless run below does not need a display. macOS is not covered by this guide.

## 2. Copy the matching template

Choose a fresh parent directory and make sure the two destination names do not already exist. Linux (Bash):

```bash
git clone https://github.com/larelgit/shards-engine shards-source
git -C shards-source checkout --detach d251cef61c413adf7cae3f20b8c9e16eb8b4f489
cp -R shards-source/template shards-demo
cd shards-demo
```

Windows (PowerShell):

```powershell
git clone https://github.com/larelgit/shards-engine shards-source
git -C shards-source checkout --detach d251cef61c413adf7cae3f20b8c9e16eb8b4f489
Copy-Item -LiteralPath .\shards-source\template -Destination .\shards-demo -Recurse
Set-Location .\shards-demo
```

The two folders should be siblings, not nested. Check that the copied folder contains `Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml`, `.cargo/config.toml`, `assets/` and `tests/`. Keep template sources unchanged for the first smoke test. In the copied **shards-demo/Cargo.toml** replace the active line

```toml
shards = { path = "../crates/shards", default-features = false }
```

with

```toml
shards = { git = "https://github.com/larelgit/shards-engine", rev = "d251cef61c413adf7cae3f20b8c9e16eb8b4f489", default-features = false }
```

Do not mix today's template with an older Git tag. Preserve the copied lockfile: let Cargo resolve the dependency source change once, then use `--locked` for repeatable checks. Do **not** delete the lockfile or run a blanket `cargo update` for this baseline.

In the copied game directory (both platforms):

```text
rustup show active-toolchain
rustc --version
cargo metadata --format-version 1
cargo test --locked
cargo run --locked -- --check-content
cargo run --locked -- --worldgen-report valley --seeds 1..1000
cargo install --locked shards_cli --git https://github.com/larelgit/shards-engine --rev d251cef61c413adf7cae3f20b8c9e16eb8b4f489
shards --version
```

If an older `shards` binary is already installed, do not use it by accident; confirm the installed source in `cargo install --list`. If installation refuses because a conflicting `shards` is installed, isolate this installation with `cargo install --root <new-directory> …` and call the executable by its full path (rather than overwriting your other tools).

Expected: the template tests, including the one-dependency manifest check, pass; content validates; all 1,000 valley seeds pass. If Cargo rejects the lock or any step fails, stop and report the error rather than loosening the pin or changing project source. The first run of `cargo metadata` updates the lock source from the in-repo path to Git; commit that updated lock in a real game.

## 3. Run a headless session and replay

Open **two terminals** in the copied `shards-demo` directory. Leave the first running:

```text
cargo game --headless --paused --port 0 --port-file smoke.port
```

`cargo game` is the template's alias for `cargo run --`. In the second terminal:

```text
shards --port-file smoke.port wait --timeout 180
shards --port-file smoke.port observe
shards --port-file smoke.port tools
shards --port-file smoke.port scenario scenarios/smoke.scenario
shards --port-file smoke.port save-replay
shards --port-file smoke.port quit
```

Expected: a ready message at tick 0, text describing the hero and the grunt, a successful scenario in which the hero defeats the grunt without dying, a replay path, and a clean shutdown. Use the CLI from the game directory so it can locate its local authentication token. Do not share the token or port file. The CLI's `quit` is preferable to a forced process kill; if a step fails, record the error and try a clean shutdown.

Now verify the **checked-in** replays, not just the replay you created. Linux:

```bash
(
  set -e
  for replay in tests/replays/*.json; do
    cargo run --locked -- --replay "$replay" --verify
  done
)
```

Windows (PowerShell):

```powershell
Get-ChildItem tests\replays\*.json | ForEach-Object {
  cargo run --locked -- --replay $_.FullName --verify
  if ($LASTEXITCODE -ne 0) { throw "Replay verification failed: $($_.Name)" }
}
```

Both reference sessions must say `identical to the recording`. Reject any failed or interrupted replay; do not bypass identity checks or regenerate reference files to make this test pass.

Optional: `cargo game` opens the graphical game (WASD, mouse, Space, Shift, Ctrl, left mouse button). Use Escape to reach the menu. This is a separate check from the headless scenario.

## 4. Turn the template into your own game

After the baseline passes, read [the template manual](../template/README.md), rename the `my_game` package, crate references and settings application ID together, and edit the RON content. Add your own systems and agent tools only when content alone is insufficient. Keep the pinned dependency and lockfile and rerun the checks after changes.

For the engine API, game customization and builds for players, see [the engine manual](manual.md). This guide is a smoke test of the developer workflow, not proof that a packaged game runs on every machine.

## Independent validation and release gate

An external tester should start without an engine checkout, follow this guide without help, and record:

- OS/version, CPU/GPU, Rust and Git versions, exact revision;
- installation/build time and peak disk use if available;
- pass/fail of tests, content check, headless smoke scenario and both reference replays;
- whether a window launched and controls worked, with a screenshot if practical;
- first blocker or unclear instruction, exact command and sanitized error output, and any workaround required.

Report results through a repository issue or directly to the maintainer. Never include credentials, local auth tokens, or personal paths in logs. A failed step is useful data; do not silently work around it.

Before calling a new release stable: verify a clean external Git-pinned template **and matching installed CLI on Windows and Linux**; rerun required CI on the release commit; verify reference replays using the real build; complete clean-machine packaged game, target-PC 1080p/60 FPS and real two-account Steam relay checks. Do not infer these from headless CI, and do not move the existing tag. Release versioning and tagging remain the maintainer's decision.
