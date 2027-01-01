# Making headless game tests faster without changing gameplay

*Shards Engine engineering case study · December 2026*

[Implementation and measurements (PR #156)](https://github.com/larelgit/shards-engine/pull/156) · [Shards Engine](../../README.md) · [Cranium gameplay preview](https://www.linkedin.com/feed/update/urn:li:activity:7544583143614398464/)

Shards is a deterministic Rust/Bevy game engine designed to let developers and external coding agents inspect, test, and replay gameplay. A game test may start a fresh headless simulation hundreds of times. Repeated startup cost becomes a developer productivity problem, even if frame rate during play is good.

## The result

| Metric | Before | After | Change |
| --- | ---: | ---: | ---: |
| Game startup in a test | 2.7 s | 1.2 s | −56% |
| Per-game memory in headless testing | 0.8 GB | 0.2 GB | −75% |

Six reference replays continued to verify as recorded. These are measurements reported in the merged PR, from one game's test workload, not a fresh or independently reproduced benchmark.

## Finding the bottleneck

A sampling profile traced approximately 2.2 seconds of a 2.7-second startup to a content-validation path. The engine generated typo suggestions for component names even when the caller discarded the resulting error. Headless tests also loaded visual level assets they never rendered.

## Engineering changes

- Introduced `find_component` for checks that do not need typo suggestions, retaining detailed errors when callers need them.
- Skipped impossible typo candidates and unnecessary entity queries. Cached unchanged sound and animation metadata rather than repeatedly reading files.
- Added an optional `EngineConfig::level_pictures` configuration flag that can skip visual level assets in headless tests while preserving gameplay data from the same level file. Visual assets remain enabled by default.

## Verification

The PR records tests for component lookup equivalence, cache invalidation, and consistent gameplay-level placement without visual assets. Six reference replay sessions verified as recorded. Two Windows CRLF example-test failures were disclosed as unrelated to this change, so not every test was green.

The reported full 384-test suite (eight at once) went from 399 to 164 seconds with additional game-side changes. The difference cannot be attributed entirely to this PR.

## Why this matters for AI engineering

Fast, reproducible tests reduce feedback-loop costs for both human developers and coding agents. Instead of asking an agent whether a change works, the engine can expose a repeatable scenario and compare its simulation outcome. The objective is a faster check with the same relevant gameplay behavior, rather than skipping gameplay checks to save time.

## Evidence and reproducibility

See [merged PR #156](https://github.com/larelgit/shards-engine/pull/156) for the implementation, sampling profile findings, and recorded test results. The [engine README](../../README.md#what-an-agent-sees) describes the deterministic replay workflow.

This was an AI-assisted engineering change; the PR credits [Claude Code](https://claude.com/claude-code). No independent benchmark was run for this case study. To reproduce the measurements independently, rerun equivalent before/after builds with pinned commits, the same workload and machine, repeated cold and warm measurements, and reference replay verification.
