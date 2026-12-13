# Issue drafts

Drafts from `BACKLOG.md`. Repo noted per issue. Nothing filed yet.

---

## [dies] Epic: executor / strategy lifecycle rework

Dies does nothing until an executor is started. Starting one in live mode is
all-or-nothing: it needs vision and radio, and takes control of every robot it
finds. That doesn't fit flexible testing, and it's what produced the hacky test
bench.

Target model:
- Dies boots straight into live or sim. There is no "no executor" state.
- Each robot has an owner: `idle`, `manual` (RC/webui), or `strategy`.
- **Match mode**: every robot is `strategy`, locked. **Testing mode**:
  opt-in, partial, permissive.
- The strategy is optional and can be attached/detached at runtime.

Sub-issues:
- [ ] Boot directly into live/sim; remove the no-executor state
- [ ] Per-robot ownership + match/testing modes
- [ ] Partial live modes: radio-only and vision-only
- [ ] Decouple strategy lifecycle from executor

Open: is the test bench fully replaced by this, or does it keep a role?

---

## [dies] Boot directly into live/sim; remove the no-executor state

Runtime live↔sim switching was never really needed. Pick the mode at startup
and drop the idle "no executor" state.

- Default for bare `cargo run`: live if a basestation is detected, otherwise
  sim. Explicit flags (`--live` / `--sim`) override.
- No runtime mode switching. Delete the executor-task plumbing that exists for
  it.
- Simulator starts by default, with a reset action instead of
  teardown/recreate.

**Done when:** `cargo run` lands in a running executor with no UI action
needed; the start/stop executor flow and the code behind it are gone; sim can
be reset from the UI.

---

## [dies] Per-robot ownership + match/testing modes

Replace "executor controls everything it sees" with explicit per-robot
ownership: `idle | manual | strategy`.

- `idle` robots get no commands at all. We no longer send commands to every
  robot that comes online.
- `manual` = driven from RC/gamepad or webui manual control.
- `strategy` = driven by the attached strategy.
- **Testing mode** (default outside matches): robots start `idle`, and are
  opted in individually.
- **Match mode**: all robots `strategy`, ownership locked. Room for other
  match-only adjustments.
- Changing ownership away from `strategy`/`manual` sends an explicit stop.
- Webui: show and change ownership per robot.

---

## [dies] Partial live modes: radio-only and vision-only

Depends on: ownership.

- **Radio without vision**: drive and test robots over radio with no SSL
  vision. Target feature parity with `Scripts_RemoteControl`:
  - gamepad drive in local and global frame
  - kicker modes: normal / magnet / reflex-kick / magnet+reflex variants
  - telemetry and odometry views
- **Vision without radio**: just view vision data, no basestation required.
- Neither mode should error out because the other input is missing.

Goal: retire `Scripts_RemoteControl` and the test bench for these workflows.

---

## [dies] Decouple strategy lifecycle from executor

Depends on: ownership.

- The executor runs fine with no strategy attached. This is the default
  outside match mode.
- Attach a strategy to a running executor; detach it; attach a different one.
- On detach, its robots stop (explicit stop command, see robot
  `RADIO_TIMEOUT`).

Note: strategy hot-reload is going away separately, so don't build on it.

---

## [dies] Remove frontend build from `dies-webui/build.rs`

Problems:
- Everyone building dies needs node + pnpm, even if they never touch the
  frontend.
- `build.rs` slows down builds in general.

Current behaviour:
- `crates/dies-webui/static` is committed, but its freshness hash lives in
  `OUT_DIR`. A fresh clone, new profile, or `cargo clean` → `vite build` →
  panic without pnpm. So the committed bundle doesn't save anyone from needing
  node.
- Any `webui/src` edit triggers a full `vite build` on the next cargo build,
  even though dev uses the vite dev server.

Proposal: `build.rs` does no frontend work. The bundle is rebuilt explicitly
(script or CI job).

To decide: keep committing the bundle (works everywhere without node; churns
hashed asset filenames → merge conflicts), or build in CI and embed only in
release builds (dev builds serve a "use vite dev server" page; field machines
need a release build).

**Done when:** `cargo build` on a machine without node succeeds and serves a UI
(or the documented placeholder).

---

## [dies] Replace typeshare with ts-rs

- `build.rs` reruns on any edit in `dies-core/src` / `dies-webui/src` and
  shells out to the `typeshare` CLI. If the CLI is missing it only warns, which
  leaves silently stale bindings.
- Hand-maintained aliases are appended for types typeshare can't resolve.

Proposal: switch to `ts-rs` (derive-based, no external CLI). Export
`webui/src/bindings.ts` via `cargo test`; CI checks it's up to date. Remove the
bindings step from `build.rs` (and with the issue above, `build.rs` entirely).

---

## [dies] Basestation client: tick-coupled batched writes + async reader

Current (`dies-basestation-client`):
- Executor emits commands on a separate 40 Hz `CMD_INTERVAL` timer.
- The BS client thread loops at 300 Hz and re-sends the latest command for one
  robot per iteration, round-robin (300/N Hz per robot). Then it does a
  non-blocking feedback read. It's a leftover from half-duplex old firmware.
- One `write_all` per command.

Base firmware already keeps a latest-only buffer per robot. It free-runs the
radio, delivers each command once with retry-until-ack, and gets feedback from
ack payloads at radio poll rate, independent of how often dies writes. So the
300 Hz re-sending is pure redundancy.

Proposal:
1. **Define the live-mode tick.** Today it's vision-driven updates plus a
   separate 40 Hz command timer. Settle this first.
2. **Write path**: once per tick, one command per controlled robot, all
   concatenated into a single USB write (base firmware already drains all
   serial input before each radio round, so no firmware change is needed). Add a
   batch-send API to glue, or write raw frames.
3. **Read path**: a separate reader thread continuously drains feedback, fully
   async from writes. glue owns the serial port, so it needs a glue change
   (`try_clone` the port, or split reader/writer).
4. Remove the 300 Hz loop, round-robin, `COMMAND_MAX_AGE` re-send logic, and
   the boot-gate if it is no longer needed.
5. **Bench**: measure per-robot radio poll rate (single vs multi-radio base) and
   USB write→ack latency. Confirm link time is negligible vs. tick.

---

## [dies] Audit: all radio commands safe to drop

Base delivers each command once and overwrites the buffer when a new one
arrives. A command is lost if it's superseded before being acked. Nothing
should depend on one specific packet arriving.

- Kick: counter-based ✓
- Check: dribbler/magnet modes, arm/reflex states, heading set, odometry
  override, channel/config ops via the bench path, beep/calibrate one-shots.
  Each must be level-triggered or counter-based, or go through a path with
  explicit confirmation (config ops: read back the value).

---

## [Firmware_BaseStation] Remove per-command debug output on serial

In `scanInput()` / `handleIncomingSerialMessage()`, every incoming command
produces:
- `Serial.printf("len = %u\n", len)`: **unframed** text on the data stream;
  the host has to resync past it.
- `bprintf("Sending message to robot <%u>, type(%u)", ...)`: a framed string
  per command.

That's roughly twice the command bytes of noise back up the USB link on every
command. Remove both, or put them behind a debug flag.

---

## [Firmware_BaseStation] Round-robin only polls robots 0–5; modulo typo

`RadioStation::run()`:
- Polls `(online_scan_id + radio) % 6`, a hardcoded 6. IDs ≥ 6 are never
  polled, although `txBuffer` holds 16 and `getMaxNumRobots()` returns 16.
- `num_online_radios %= 6;` is almost certainly meant to be
  `online_scan_id %= 6`. As written, the `uint8_t` `online_scan_id` wraps at
  256 (not a multiple of 6), which gives a round-robin hiccup on every wrap.

Fix: poll over the set of IDs that have commands or were recently online (or
up to the configured max), and wrap the scan index correctly.

---

## [Firmware_Primary] `RADIO_TIMEOUT` of 1 s is too long

`main.cpp`: the robot stops (motors coast, magnet off, dribbler off) only after
1000 ms without a Command/GlobalCommand (NoOp polls correctly don't count).
If dies crashes or the link dies, robots keep executing the last command for up
to a second. That's ~2–3 m at speed.

Proposal: reduce to ~200–300 ms. The host sends every tick (≥ 40 Hz), so even
a few dropped ticks stay well under that. Dies should still send explicit stops
on detach/shutdown.
