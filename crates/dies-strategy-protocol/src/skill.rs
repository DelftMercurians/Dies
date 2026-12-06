//! Skill command and status types.
//!
//! Skills are the primary way strategies control robots. Each skill has specific
//! parameters and completion conditions.

use serde::{Deserialize, Serialize};

use crate::{Angle, MotionBounds, PlayerId, Vector2};

/// A command to execute a skill on a player.
///
/// ## Skill Categories
///
/// Skills are divided into two categories:
///
/// ### Continuous Skills
/// - `GoToPos`, `Dribble`: Call each frame, parameters update smoothly
/// - If the same skill type is already running, parameters are updated without interruption
///
/// ### Discrete Skills
/// - `Shoot`, `Receive`, `Snatch`: Start once, run to completion
/// - Monitor via `SkillStatus`; can update parameters while running
///
/// ## Update Semantics
///
/// | Incoming Command  | Current Skill    | Action                                   |
/// |-------------------|------------------|------------------------------------------|
/// | None              | Any              | Continue current skill with last params  |
/// | Same skill type   | Running          | Update parameters on existing skill      |
/// | Different type    | Running          | Interrupt current, start new skill       |
/// | Any command       | Succeeded/Failed | Start new skill instance                 |
/// | Stop              | Any              | Interrupt current, robot stops           |
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum SkillCommand {
    /// Move to a target position.
    ///
    /// **Type**: Continuous - call each frame with updated position for smooth motion.
    ///
    /// **Parameters**:
    /// - `position`: Target position in mm
    /// - `heading`: Optional target heading; if `None`, robot maintains current heading
    /// - `hold_ground`: Refuse to be deflected by opponents charging at this
    ///   robot (ORCA closing-speed attribution) while still avoiding opponents
    ///   it drives toward. For wall/hold roles.
    ///
    /// **Completion**: `Succeeded` when robot arrives at position (within tolerance)
    GoToPos {
        position: Vector2,
        heading: Option<Angle>,
        hold_ground: bool,
        avoid_robots: bool,
    },

    /// Move to a target position with aggressive direct-velocity control,
    /// constrained to a bounded region.
    ///
    /// **Type**: Continuous - call each frame with updated position/bounds.
    ///
    /// Unlike `GoToPos`, this bypasses the path follower and global planner and
    /// drives the robot directly toward the target with a snappy profile, while a
    /// no-overshoot velocity envelope keeps it inside `bounds`. Built for the
    /// goalkeeper holding its guard arc; the aggressive control profile (gains,
    /// speed/accel caps, ORCA-off) lives in the executor skill, not here.
    ///
    /// **Parameters**:
    /// - `position`: Target position in mm (should lie inside `bounds`)
    /// - `heading`: Optional target heading
    /// - `bounds`: Region the robot must not leave
    ///
    /// **Completion**: `Succeeded` when the robot arrives at the target.
    GoToBounded {
        position: Vector2,
        heading: Option<Angle>,
        bounds: MotionBounds,
    },

    /// Dribble with the ball to a target position.
    ///
    /// **Type**: Continuous - call each frame with updated position.
    ///
    /// **Parameters**:
    /// - `target_pos`: Target position in mm
    /// - `target_heading`: Heading to maintain while dribbling
    ///
    /// **Behavior**:
    /// - Dribbler is activated
    /// - Uses limited acceleration to avoid losing the ball
    ///
    /// **Completion**:
    /// - `Succeeded` when robot arrives at position with ball
    /// - `Failed` if ball is lost during dribble
    Dribble {
        target_pos: Vector2,
        target_heading: Angle,
    },

    /// Orient toward a target and kick.
    ///
    /// **Type**: Discrete - start once, wait for completion.
    ///
    /// **Parameters**:
    /// - `target`: Position to kick toward (e.g., goal center)
    ///
    /// **Behavior**:
    /// 1. Rotate to face target
    /// 2. Arm kicker
    /// 3. Kick when aligned and ready
    ///
    /// **Completion**:
    /// - `Succeeded` when ball is kicked
    /// - `Failed` if angle is impossible or ball lost
    Shoot { target: Vector2 },

    /// Receive a pass as a **one-timer**: position to intercept the ball with the
    /// firmware reflex kick *pre-armed* and the robot facing `target`, so the kicker
    /// fires the instant the ball trips the breakbeam — a zero-handling-latency
    /// redirect/shot. It never holds the ball; the firmware fires it onward.
    ///
    /// **Type**: Discrete - start once, wait for completion.
    ///
    /// **Geometry note**: the robot faces `target`, so the incoming pass must arrive
    /// within the kicker-mouth acceptance cone (roughly: passer in front of the
    /// receiver relative to `target`). The skill does not model the cone — feasible
    /// geometry is the caller's responsibility.
    ///
    /// **Parameters**:
    /// - `from_pos`: where the pass originates (for the interception prediction)
    /// - `intercept_pos`: planned waiting/intercept point on the pass line
    /// - `target`: the shot target the robot faces and fires toward
    /// - `capture_limit`: maximum perpendicular slide to meet the ball
    ///
    /// **Completion**:
    /// - `Succeeded` when the ball departs at speed after arriving (reflex fired)
    /// - `Failed` on timeout (the ball never arrives / never trips the breakbeam)
    ReflexReceive {
        from_pos: Vector2,
        intercept_pos: Vector2,
        target: Vector2,
        capture_limit: f64,
    },

    /// Receive a pass with the v2 receiver and the chosen [`CaptureMode`].
    ///
    /// **Type**: Continuous - call each frame; the live ball feeds the prediction.
    ///
    /// **Completion**: `Succeeded` on possession, otherwise keeps running.
    ReceiveV2 {
        from_pos: Vector2,
        target_pos: Vector2,
        capture_limit: f64,
        cushion: bool,
        mode: CaptureMode,
    },

    /// Coordinate a pass between two players.
    ///
    /// **Type**: Joint - this command occupies the skill slot of BOTH the passer
    /// and the receiver. The same logical pass is commanded to each robot, with the
    /// other named as `partner`. A dedicated joint coordinator (ticked once per
    /// frame, not per-player) owns both robots through one state machine.
    ///
    /// **Release mechanics**: the passer NEVER holds the ball. It stages behind
    /// the free ball on the pass axis (hold-fire) while the receiver gets into
    /// position, then releases via the drive-through reflex strike
    /// ([`BallAction::Strike`] with `acquire_first: false`) — a single
    /// firmware-timed contact with verified departure. Consequences:
    /// - The ball must be FREE and near the passer at pass start. Commanding a
    ///   pass while the passer holds the ball fails fast with
    ///   [`PassFailure::BallLost`] (ball handling lives entirely in
    ///   `HandleBall`; release it by moving away first).
    /// - A whiff fails BOTH robots jointly and immediately
    ///   ([`PassFailure::KickFailed`]) — the receiver never chases the ball back
    ///   toward the passer; the strategy re-decides.
    ///
    /// **Parameters**:
    /// - `partner`: The other robot in the pass (receiver if this is the passer,
    ///   passer if this is the receiver)
    /// - `role`: Whether this robot is the `Passer` or `Receiver`
    /// - `target_hint`: Optional bias for where the receiver should end up; if
    ///   `None`, the coordinator computes the intercept geometry itself
    /// - `forward_to`: `None` = catch pass (receiver secures the ball on its
    ///   dribbler). `Some(point)` = **one-timer**: the receiver waits with the
    ///   firmware reflex kick pre-armed, facing `point`, and redirects the ball
    ///   toward it the instant it trips the breakbeam — zero handling latency.
    ///   Geometry convention: the deflection angle is `angle(incoming, outgoing)`
    ///   where `incoming = intercept − ball` and `outgoing = forward_to −
    ///   intercept`. Since the robot faces the OUTGOING direction, the incoming
    ///   ball reaches the kicker face only when this angle is large: 180° is a
    ///   head-on return (ideal), 90° is the physical limit (ball parallel to the
    ///   face), below that the ball arrives behind the mouth. The coordinator
    ///   enforces this pre-commit: while staging, geometry below the
    ///   `ONE_TIMER_MIN_DEFLECTION` tunable fails the pass with
    ///   [`PassFailure::InfeasibleGeometry`] before the strike can release.
    ///
    /// **Completion** (joint - both robots report the same status):
    /// - `Succeeded` when the receiver holds SECURE possession (sustained fused
    ///   `has_ball`, not one breakbeam frame; `forwarded: false`), or — in
    ///   one-timer mode — when the deflection is verified (ball arrived at the
    ///   mouth then departed fast; `forwarded: true`). A one-timer whose reflex
    ///   duds but where the ball ends up seated on the receiver still succeeds
    ///   as a catch. After success the coordinator keeps actively holding the
    ///   receiver (dribbler on) until this slot's command changes — issue the
    ///   follow-up command promptly.
    /// - `Failed` with a typed [`PassResult`] reason otherwise (the coordinator
    ///   never leaves a robot stuck; both are released on any terminal outcome)
    Pass {
        partner: PlayerId,
        role: PassRole,
        target_hint: Option<Vector2>,
        forward_to: Option<Vector2>,
        /// Per-pass sequence number: stable across the frames of one pass,
        /// fresh for every new pass the strategy decides — lets the executor
        /// tell "still the same pass" from "a new pass between the same pair",
        /// so commands re-sent after a pass finished (strategy latency) cannot
        /// resurrect it and wipe its un-consumed result. `0` = no nonce
        /// (legacy matching, no stale-command suppression).
        seq: u64,
    },

    /// Strip the ball off an opponent that is holding it on its dribbler.
    ///
    /// **Type**: Discrete - start once, wait for completion.
    ///
    /// The robot presses its own dribbler against the held ball (keeping a body
    /// standoff so it contacts the *ball*, never the opponent chassis) and slowly
    /// rotates in place. On real hardware the circular shear peels the ball out of
    /// the opponent's dribbler; in simulation the [`crate`]-side peel model drags
    /// the ball around the holder by the contesting robot's rotation rate until it
    /// leaves the holder's dribbler cone. This is a *strip-for-a-teammate*: success
    /// is the opponent losing the ball, not us securing it.
    ///
    /// **Parameters**:
    /// - `release_hint`: Optional point to knock the ball toward (e.g. a supporting
    ///   teammate or open space). The approach side and rotation direction are
    ///   chosen so the ball pops loose toward this point. `None` defaults toward
    ///   midfield.
    ///
    /// **Completion**:
    /// - `Succeeded` when the targeted opponent no longer holds the ball
    /// - `Failed` on timeout or if no opponent is holding the ball to strip
    Snatch { release_hint: Option<Vector2> },

    /// Unified ball handling: acquire the ball if we don't have it, then perform a
    /// continuously-supplied terminal action with it.
    ///
    /// **Type**: Continuous — call each frame with the latest `action`/`acquire`.
    /// Acquire *and* the terminal action are one command **variant**, so swapping
    /// the action mid-handle (e.g. once the ball is secured) is a live parameter
    /// update on the same skill instance (no teardown), so the delicate acquire→act
    /// transition no longer discards state.
    ///
    /// **Parameters**:
    /// - `action`: the terminal intent (see [`BallAction`]). Updated live.
    /// - `acquire`: which side of the ball to take it from during the *acquire*
    ///   sub-phase (see [`AcquirePosition`]).
    ///
    /// **Completion**:
    /// - `Succeeded` only when a kick departs (`Shoot`/`Strike`). `Carry` and
    ///   `Hold` never self-complete — they run until the strategy commands
    ///   something else (the caller decides arrival).
    /// - `Failed` on an unrecoverable acquire/aim/kick problem (the skill silently
    ///   re-acquires brief ball losses internally before giving up).
    HandleBall {
        action: BallAction,
        acquire: AcquirePosition,
        /// Strategy-level opt-in for firmware magnet capture during the final
        /// commit drive (default `true`). ANDed with the skill-level
        /// `MAGNET_ENABLED` tunable and the robot's ToF capability; a no-op on
        /// robots without a working ToF sensor and in sim.
        magnet: bool,
    },

    /// Stop all motion immediately.
    ///
    /// **Type**: Immediate
    ///
    /// **Behavior**:
    /// - Sets velocity to zero
    /// - Disables dribbler
    /// - Transitions to `Idle` status
    Stop,
}

/// How [`SkillCommand::ReceiveV2`] captures the ball.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum CaptureMode {
    /// Hold `target_pos` and wait for the ball to arrive.
    #[default]
    Hold,
    /// Track the live ball and attempt to intercept it.
    Intercept,
}

/// The terminal intent for a [`SkillCommand::HandleBall`]. The skill acquires the
/// ball first if needed, then realises this action; all fields are live-updatable.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum BallAction {
    /// Capture the ball, aim it at `target` (orbit in place / short reposition),
    /// then kick. The open-play shot path — always captures and aims, never a
    /// one-touch strike.
    Shoot { target: Vector2 },
    /// Strike the ball toward `target` via a firmware reflex kick — fired the
    /// instant the ball trips the breakbeam, so it is a single firmware-timed
    /// contact (double-touch-safe). Used for attacking restarts.
    ///
    /// `acquire_first` selects the entry path:
    /// - `false`: a one-motion drive-through a **free** ball, **never holding it** —
    ///   stage behind the ball and strike through it (the attacking-restart release).
    ///   A whiff fails rather than falling back to a hold.
    /// - `true`: **acquire the ball first**, aim at `target`, then release via the
    ///   reflex kick. A seated ball already trips the breakbeam, so arming fires it
    ///   immediately along the aim heading — a single continuous touch from
    ///   possession (e.g. the designated kicker on an attacking free kick).
    Strike {
        target: Vector2,
        acquire_first: bool,
    },
    /// Acquire the ball then dribble it to `to`, facing `heading`. Does not kick
    /// and does not self-complete (the caller decides arrival).
    Carry { to: Vector2, heading: Angle },
    /// Acquire the ball then keep possession, facing `heading`. Never completes —
    /// the "just go get it and hold" action (loose-ball capture, pass-secure).
    Hold { heading: Angle },
}

/// Which side of the ball the *acquire* sub-phase of [`SkillCommand::HandleBall`]
/// takes it from. The skill always samples candidate sides around the ball and
/// rejects blocked / ball-out-of-bounds ones; this only selects how the remaining
/// candidates are ranked.
#[derive(Clone, Copy, Debug, PartialEq, Default, Serialize, Deserialize)]
pub enum AcquirePosition {
    /// Approach from whichever reachable side is closest to the robot — no
    /// exit-heading bias. The fastest capture, ignoring where the ball ends up
    /// pointing.
    Fastest,
    /// Bias the approach toward an exit heading derived from the `BallAction`
    /// (aim at the shot/strike target, or face the carry/hold heading). The
    /// default: a well-aimed capture is worth approaching from a bit farther away.
    #[default]
    Default,
    /// Bias the approach toward this explicit exit heading, overriding the one
    /// derived from the action.
    Heading(Angle),
}

/// The role a robot plays in a [`SkillCommand::Pass`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PassRole {
    /// Secures the ball, aims, and kicks toward the receiver.
    Passer,
    /// Moves to the intercept point and captures the ball.
    Receiver,
}

/// The rich, typed outcome of a pass.
///
/// Unlike the generic [`SkillStatus`] (which collapses to `Succeeded`/`Failed`),
/// this carries *why* a pass failed and where the ball ended up, so the strategy
/// can react intelligently. It is delivered to the strategy out-of-band via the
/// `pass_results` map on the world update.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum PassResult {
    /// The pass reached the receiver. `forwarded` distinguishes how it ended:
    /// `false` = the ball is seated on the receiver's dribbler (a catch — also
    /// the outcome of a one-timer whose reflex dudded but where the ball still
    /// stuck); `true` = the one-timer fired and the ball was verified departing
    /// onward toward the pass's `forward_to` point.
    Success { receiver: PlayerId, forwarded: bool },
    /// The pass failed; see `reason`. Both robots have been released cleanly.
    Failure {
        reason: PassFailure,
        ball_state: PassBallState,
    },
}

/// Why a pass failed. The only unambiguous success is the receiver's breakbeam;
/// every other terminal condition is one of these.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PassFailure {
    /// The ball was not passable: too far from the passer at start, already on
    /// the passer's dribbler (a pass never starts from possession), moved away /
    /// taken by an opponent while staging, or lost from vision. The pass never
    /// chases a loose ball.
    BallLost,
    /// The strike never connected: the reflex kick whiffed (armed but the ball
    /// never departed) or the drive-through had to bail. The ball is still loose
    /// near the passer; the strategy re-decides — the receiver never chases.
    KickFailed,
    /// One-timer geometry rejected before commit: the requested deflection
    /// (`angle(incoming, outgoing)`, see `forward_to` on [`SkillCommand::Pass`])
    /// is below the coordinator's `ONE_TIMER_MIN_DEFLECTION` tunable — the
    /// incoming pass would arrive behind the kicker face and could never trip
    /// the breakbeam. Failed while staging, before the strike releases; the
    /// ball never moves.
    InfeasibleGeometry,
    /// The ball was kicked but the receiver could not reach the intercept point
    /// (trajectory diverged beyond the capture window).
    ReceiverMissed,
    /// The ball was kicked but stopped short of the receiver.
    StoppedShort,
    /// An opponent intercepted the ball in flight.
    Intercepted,
    /// A phase exceeded its time budget (aim, receiver positioning, or flight).
    Timeout,
    /// The partner's slot stopped referencing this pass (reassigned/stopped by the
    /// strategy). The orphaned side releases cleanly.
    PartnerLeft,
    /// The strategy explicitly cancelled (e.g. `Stop`) before completion.
    Cancelled,
}

/// A minimal snapshot of where the ball ended up when a pass terminated.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum PassBallState {
    /// The receiver has the ball.
    WithReceiver,
    /// The passer still has the ball (failed before/at kick).
    WithPasser,
    /// The ball is loose at the given position.
    Loose { position: Vector2 },
    /// An opponent has/controls the ball.
    WithOpponent,
    /// Possession could not be determined.
    Unknown,
}

/// The status of a skill's execution.
///
/// This is reported back to strategies each frame so they can monitor skill progress.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum SkillStatus {
    /// No skill has been commanded yet for this player.
    #[default]
    Idle,

    /// The skill is currently executing.
    ///
    /// For continuous skills, this means the robot is moving toward the target.
    /// For discrete skills, this means the skill is in progress.
    Running,

    /// The skill completed successfully.
    ///
    /// - For `GoToPos`/`Dribble`: Robot arrived at target position
    /// - For `HandleBall`: A `Shoot`/`Strike` kick departed
    /// - For `Shoot`: Ball was kicked
    ///
    /// The robot is stopped. Status remains `Succeeded` until a new skill is commanded.
    Succeeded,

    /// The skill failed.
    ///
    /// - For `Dribble`: Ball was lost during dribble
    /// - For `HandleBall`: Could not acquire/aim, or lost the ball too many times
    /// - For `Shoot`: Could not align or ball lost
    ///
    /// The robot is stopped. Status remains `Failed` until a new skill is commanded.
    Failed,
}
