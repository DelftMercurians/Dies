# Backlog (brain dump)

Raw items to organize/discuss before turning into GH issues.

---

## Executor lifecycle rework

**Problem.** Dies does nothing until an executor is started. Starting one in
live mode is all-or-nothing: it needs vision *and* radio, and it takes control
of every robot it can find. That doesn't fit flexible testing scenarios, and it
is what produced the hacky test bench.

**Proposal.**

1. **Remove the "no executor" state.** Dies boots straight into either live
   mode (default when a basestation is available) or sim. Chosen by CLI flag
   only — runtime live↔sim switching was never really needed. Should let us
   delete a chunk of the executor-task plumbing.
2. **Partial live modes.**
   - Radio without vision: drive/test robots over radio with no SSL vision
     (feature parity with `Scripts_RemoteControl`: gamepad drive in local/global
     frame, kicker/magnet/reflex-kick modes, telemetry/odometry views).
   - Vision without radio: just view vision data.
   - Don't blast commands at every robot that comes online — control only the
     robots explicitly opted in.
3. **Match vs testing modes.** Very different requirements. Match = full control
   of all robots (plus possibly other match-only adjustments). Testing = opt-in,
   partial, permissive.
4. **Simplified simulator lifecycle.** Sim starts by default; support resetting
   it instead of tearing down/recreating.
5. **Decouple strategy lifecycle from executor.** Executor can run with no
   strategy at all (the default outside match mode). Strategies can be detached
   and a new one attached to a running executor.

**Decisions / notes.**
- Core concept: per-robot ownership — each robot is `idle`, `manual`
  (RC/webui), or `strategy`. Match mode = everything `strategy`, locked.
  Partial live modes and strategy attach/detach fall out of this.
- "Live if basestation available, else sim" is just the default for bare
  `cargo run`; explicit flags still override.
- Strategy detach → its robots stop.
- Open: is the test bench fully replaced by (2)+(5), or does it keep a role?

---

## WebUI build

**Problem.**
- Everyone building dies needs node + pnpm, even if they never touch the
  frontend.
- The `dies-webui` `build.rs` slows down builds in general.
- typeshare is annoying; ts-rs would be better.

**Notes from current `build.rs`.**
- The bundle in `crates/dies-webui/static` is already committed, but the
  "is it fresh" hash lives in `OUT_DIR`. A fresh clone / new profile / `cargo
  clean` has no hash → runs `vite build` → panics without pnpm. So the
  committed bundle doesn't actually save anyone from needing node.
- `rerun-if-changed` covers all of `dies-core/src` and `dies-webui/src`, so
  any edit there reruns the script and shells out to the `typeshare` CLI
  (warns, doesn't fail, if missing → silently stale bindings).
- Any `webui/src` edit triggers a full `vite build` on the next cargo build,
  even though dev iteration uses the vite dev server anyway.

**Direction (to discuss).**
- Take frontend building out of `build.rs` entirely. Serve the committed
  bundle; rebuild it explicitly (script / CI job) when the frontend changes.
  Maybe a CI check that the committed bundle matches the sources.
- Switch to ts-rs: bindings are emitted by `cargo test` (derive-based, no
  external CLI, no source parsing), so `build.rs` for bindings goes away too.
  CI can check `bindings.ts` is up to date.

---

## Basestation send rate / radio link

**Problem.** The current send rate is weird and probably too high, and it isn't
tied to anything.

**Proposal.**
1. Couple dies' BS writes to the executor tick: one command per controlled
   robot per tick.
2. Batch all robot commands for a tick into one transaction over glue.
3. BS client: write path = wait for tick → send batch. Separate reader thread
   continuously drains feedback (fully async read/write).
4. Optimize the dies ↔ glue ↔ basestation link so transmission is negligible
   vs. the tick (probably already true; bench-test it).
5. Make every command safe to drop. The basestation keeps one latest-command
   buffer per robot and sends it as fast as the link allows. **This is
   already how base firmware works, see below.**

**How it works today: dies side** (`dies-basestation-client`, `dies-executor/src/lib.rs`)
- Live executor updates the world per vision packet, but emits commands on a
  separate fixed `CMD_INTERVAL` = 40 Hz timer.
- BS client thread loops at `DEFAULT_BASE_STATION_READ_FREQ` = 300 Hz, keeps the
  latest command per robot (aged out after 200 ms), and writes **one robot per
  iteration, round-robin**. So each robot is re-sent at 300/N Hz regardless of
  whether the command changed. Then it does a non-blocking feedback drain.
  The one-poll-one-read logic is a leftover for "half-duplex old firmware" that
  no longer applies.
- Each command is a separate `write_all` (~35 B framed). USB CDC, so the 115200
  baud is nominal.

**How it works today: basestation firmware** (`Firmware_BaseStation`, `lib/radio_station`)
- `loop()`: `while(scanInput())` drains **all** available serial bytes first,
  then does one `radio.run()`. So several commands in one USB write already
  get parsed before the next radio round. **Batching (2) needs no firmware
  change**, only a single concatenated write on the dies side (or a batch API
  in glue).
- `queueMessageToRobot` just overwrites `txBuffer[id]`. That is a latest-only
  per-robot buffer: nothing queues, and spikes cost staleness only.
- `radio.run()` free-runs: each round, each online radio does a non-blocking TX
  of `txBuffer[r]` to one robot, then `txStandBy(1)` waits ≤1 ms for the ack,
  round-robin over robots. On ack the buffer becomes `NoOp`, so **each command
  is delivered once**, followed by NoOp polls until dies writes a new one. On
  failure the buffer is kept and retried next round (plus `setRetries(2,2)` in
  hardware).
- Feedback comes back as ack payloads, which the robot refreshes after *any*
  received packet, NoOps included. So **feedback rate is set by the radio poll
  loop, not by dies' send rate**. The robot rotates its ack payload through
  its status messages (HF/LF/IMU/odo…), so per-message-type rate =
  poll rate / number of types.
- Implication: dies' 300 Hz round-robin re-sending is pure redundancy. It
  re-delivers identical commands that the base already retries until acked.
  Writing once per tick on change loses nothing.

**Firmware issues found along the way.**
- `scanInput` does `Serial.printf("len = %u\n")` (**unframed** text) and
  `bprintf("Sending message to robot …")` (framed string) for **every**
  incoming command. That is ~2× command bytes of debug spam back up the USB,
  and glue has to resync past the unframed text. Remove both.
- `run()` polls `(online_scan_id+radio) % 6`, a hardcoded 6. Robot IDs ≥ 6 are
  never polled, although `txBuffer` holds 16.
- `run()` does `num_online_radios %= 6;`, almost certainly meant to be
  `online_scan_id %= 6`. `online_scan_id` is `uint8_t` and wraps at 256
  (256 % 6 ≠ 0), which gives a small round-robin hiccup on wrap.
- Robot side (`Firmware_Primary` `main.cpp`): `RADIO_TIMEOUT` = 1000 ms since
  the last real Command/GlobalCommand (NoOps don't count). If dies stops
  sending, robots keep executing the last command for up to 1 s. Strategy
  detach / executor stop should send an explicit stop, not rely on this. 1 s
  is probably too long anyway.

**Open questions.**
- What is "the tick" in live mode? Today it's vision-driven updates plus a
  separate 40 Hz command timer. Settle this before coupling to it.
- Drop-safety audit: with deliver-once + overwrite, a command is lost only if
  it's overwritten before being acked. Kick uses a counter. Check that
  everything else (dribbler/magnet modes, arm states, heading/odometry
  overrides, config ops via the bench path) is level-triggered or
  counter-based.
- Bench: measure actual radio poll rate per robot (single vs multi-radio base)
  and USB write→ack latency to confirm (4).
