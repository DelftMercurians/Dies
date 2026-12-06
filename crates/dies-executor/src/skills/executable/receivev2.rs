//! `ReceiveV2` — pass receiver with a selectable [`CaptureMode`].
//!
//! Geometry, defense-area legality, and the pass-line solve are shared with
//! [`super::receive`]; this skill adds the capture-mode switch. Like
//! [`super::receive::ReceiveSkill`] it is coordinator-internal: it returns
//! `success()` on possession and `Continue` otherwise.

use super::handle_ball::clamp_into_field;
use super::receive::ReceiveSkill;
use dies_core::{FieldGeometry, Vector2};
use dies_strategy_protocol::{SkillCommand, SkillStatus};
use dies_tunables_macro::tunables;

use crate::control::skill_executor::{ExecutableSkill, SkillContext, SkillProgress, SkillResult};

pub use dies_strategy_protocol::CaptureMode;

tunables! {
    section "Receivev2";

    /// Average robot speed used to estimate the nearest intercept point to the ball.
    /// This is used to calculate the time it takes for the robot to reach the intercept point.
    #[tunable(unit = "mm/s", min = 1.0, max = 1000.0, step = 25.0)]
    AVG_ROBOT_SPEED: f64 = 2500.0;

    /// Extra margin added to the pass line to ensure that the robot can reach the ball.
    #[tunable(unit = "s", min = 0.0, max = 5.0, step = 0.1)]
    EXTRA_TIME_MARGIN: f64 = 1.0;

    /// Rolling friction coefficient μ (dimensionless). The ball's rolling
    /// deceleration is `μ · g`; the default matches the simulator's
    /// `ball_roll_decel = 1310 mm/s²` (1310 / 9810 ≈ 0.1335).
    #[tunable(min = 0.0, max = 1.0, step = 0.005)]
    FRICTION_COEFFICIENT: f64 = 0.1335;

    /// Number of uniform time samples used to bracket the earliest reachable
    /// crossing before bisection. The scan only has to land in the right cell;
    /// bisection does the precision work, so this can be modest.
    #[tunable(unit = "samples", min = 16.0, max = 1024.0, step = 16.0)]
    SOLVE_SCAN_STEPS: f64 = 256.0;

    /// Number of bisection halvings refining the bracketed crossing. Eight is
    /// enough: the scan already leaves a `t_hi/256` bracket, the aim point moves
    /// by ~`closing_speed · Δt`, and closure is bounded by a ball at ~6 m/s plus
    /// a ~2.5 m/s robot (≈ 8.5 m/s), so eight halvings give well under 1 mm of
    /// aim error — finer than the model's own accuracy.
    #[tunable(unit = "iterations", min = 0.0, max = 40.0, step = 1.0)]
    SOLVE_BISECT_ITERATIONS: f64 = 8.0;
}

/// Gravitational acceleration in mm/s² — the normal-load term of the rolling
/// friction deceleration `μ · g`.
const GRAVITY_MM_S2: f64 = 9810.0;

fn dkey(ctx: &SkillContext<'_>, tag: &str) -> String {
    format!("p{}.recv2.{}", ctx.player.id.as_u32(), tag)
}

/// Rolling friction deceleration (mm/s²) opposing the ball's motion.
fn roll_decel() -> f64 {
    FRICTION_COEFFICIENT() * GRAVITY_MM_S2
}

/// Ball position `t` seconds ahead under constant rolling deceleration: speed
/// falls linearly with time and the ball comes to rest at `t_stop = |v| / a`,
/// after which it stays put at `|v|² / (2a)` along its direction of travel.
/// Falls back to straight constant-velocity extrapolation when the ball is
/// (nearly) stationary or there is no friction.
fn ball_pos_at(ball_pos: Vector2, ball_vel: Vector2, t: f64, decel: f64) -> Vector2 {
    let speed = ball_vel.norm();
    if speed < 1e-9 || decel < 1e-9 {
        return ball_pos + ball_vel * t;
    }
    let dir = ball_vel / speed;
    let t_stop = speed / decel;
    if t >= t_stop {
        // Already stopped: park at the stopping point along the travel line.
        ball_pos + dir * (speed * speed / (2.0 * decel))
    } else {
        ball_pos + dir * (speed * t - 0.5 * decel * t * t)
    }
}

/// Earliest `t >= 0` at which the robot (straight-line reachable-disk model
/// `|ball(t) - robot| <= robot_speed * t`) meets the rolling ball. The ball
/// decelerates under `decel` and comes to rest at its stopping point, so a ball
/// that outruns the robot is still catchable once it stops — and the catch time
/// must use the slowed trajectory, not a constant-velocity extrapolation.
///
/// Returns `None` only when the ball is unreachable: with no friction and no
/// real root (ball moving away faster than the robot). With friction the ball
/// always stops, so there is always a finite catch time.
fn intercept_time(
    ball_pos: Vector2,
    ball_vel: Vector2,
    robot_pos: Vector2,
    robot_speed: f64,
    decel: f64,
) -> Option<f64> {
    if robot_speed <= 0.0 {
        return None;
    }
    let d = ball_pos - robot_pos;
    if d.norm() < 1e-6 {
        // Already on the ball.
        return Some(0.0);
    }
    let speed = ball_vel.norm();
    if speed < 1e-9 || decel < 1e-9 {
        // No friction / stationary ball: the constant-velocity solve is exact.
        return constant_velocity_intercept(d, ball_vel, robot_speed);
    }

    let dir = ball_vel / speed;
    let t_stop = speed / decel;
    let stop_point = ball_pos + dir * (speed * speed / (2.0 * decel));

    // Signed reachability gap: `>= 0` means the ball is within the robot's reach.
    let gap =
        |t: f64| robot_speed * t - (ball_pos_at(ball_pos, ball_vel, t, decel) - robot_pos).norm();

    // Upper bound on the catch time: the ball is at rest at `stop_point` by
    // `t_stop`, and the robot reaches that point by `|stop_point - robot| / R`,
    // whichever is later. The catch happens no later than that.
    let t_hi = t_stop.max((stop_point - robot_pos).norm() / robot_speed);
    if gap(t_hi) < -1e-6 {
        return None;
    }

    // Scan forward to the first sample where the ball is reachable, then bisect
    // that bracket to refine the earliest crossing. The scan only has to land in
    // the right cell (a brief grazing of the reachable disk must not be skipped);
    // bisection provides the precision.
    let steps = SOLVE_SCAN_STEPS().round().max(1.0) as usize;
    let mut lo = 0.0;
    let mut hi = t_hi;
    for i in 1..=steps {
        let t = t_hi * i as f64 / steps as f64;
        if gap(t) >= 0.0 {
            lo = t_hi * (i - 1) as f64 / steps as f64;
            hi = t;
            break;
        }
    }
    // Fine scan for the earliest crossing. Bisect only a handful of times — the
    // scan already leaves a `t_hi/steps` bracket, so a few halvings give sub-mm
    // aim error, and the model's own uncertainty dwarfs anything finer.
    let iterations = SOLVE_BISECT_ITERATIONS().round().max(0.0) as usize;
    for _ in 0..iterations {
        let mid = 0.5 * (lo + hi);
        if gap(mid) >= 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Some(hi)
}

/// Constant-velocity intercept solve: earliest `t >= 0` with
/// `|d + ball_vel * t| = robot_speed * t` (the old quadratic). Used when there
/// is no rolling friction to model.
fn constant_velocity_intercept(d: Vector2, ball_vel: Vector2, robot_speed: f64) -> Option<f64> {
    let a = ball_vel.norm_squared() - robot_speed * robot_speed;
    let b = 2.0 * d.dot(&ball_vel);
    let c = d.norm_squared();

    if a.abs() < 1e-9 * robot_speed * robot_speed {
        // Ball and robot travel at (near) the same speed: radius grows at the
        // same rate the ball does, so the quadratic collapses to a line.
        if b.abs() < 1e-12 {
            return None;
        }
        let t = -c / b;
        return (t >= 0.0).then_some(t);
    }

    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        // No real intersection: the ball never enters the reachable region.
        return None;
    }
    let sqrt_disc = disc.sqrt();
    let t1 = (-b - sqrt_disc) / (2.0 * a);
    let t2 = (-b + sqrt_disc) / (2.0 * a);
    // Earliest non-negative crossing is the one we can actually reach.
    [t1, t2]
        .into_iter()
        .filter(|t| t.is_finite() && *t >= 0.0)
        .reduce(f64::min)
}

#[derive(Clone)]
pub struct ReceiveV2Skill {
    from_pos: Vector2,
    target_pos: Vector2,
    capture_limit: f64,
    cushion: bool,
    mode: CaptureMode,
    status: SkillStatus,
}

impl ReceiveV2Skill {
    pub fn new(
        from_pos: Vector2,
        target_pos: Vector2,
        capture_limit: f64,
        cushion: bool,
        mode: CaptureMode,
    ) -> Self {
        Self {
            from_pos,
            target_pos,
            capture_limit,
            cushion,
            mode,
            status: SkillStatus::Running,
        }
    }

    /// The pass-line origin this receiver is intercepting from.
    pub fn from_pos(&self) -> Vector2 {
        self.from_pos
    }

    /// The active capture mode.
    pub fn mode(&self) -> CaptureMode {
        self.mode
    }

    /// Update the geometry and mode in place (used when composed inside a
    /// coordinator that feeds fresh passer/intercept positions each frame).
    pub fn reconfigure(
        &mut self,
        from_pos: Vector2,
        target_pos: Vector2,
        capture_limit: f64,
        cushion: bool,
        mode: CaptureMode,
    ) {
        self.from_pos = from_pos;
        self.target_pos = target_pos;
        self.capture_limit = capture_limit;
        self.cushion = cushion;
        self.mode = mode;
    }
}

/// Helper methods
impl ReceiveV2Skill {
    /// Find the intercept point of the ball and the robot.
    fn find_intercept(
        &self,
        ball: Option<(Vector2, Vector2)>,
        robot_pos: Vector2,
        field: Option<&FieldGeometry>,
    ) -> Vector2 {
        let Some((ball_pos, ball_vel)) = ball else {
            return Vector2::zeros();
        };
        let robot_speed = AVG_ROBOT_SPEED();
        let decel = roll_decel();

        // Earliest time at which the robot's reachable disk meets the rolling,
        // decelerating ball. Modeling friction here (not just in the final
        // extrapolation) is what makes balls that outrun the robot but then stop
        // count as catchable.
        let t = intercept_time(ball_pos, ball_vel, robot_pos, robot_speed, decel);

        // Uncatchable: fall back to chasing the ball's current position.
        let Some(t) = t else {
            return clamp_into_field(ball_pos, field);
        };

        // Extend the meeting time by the margin, then extrapolate the ball's
        // decelerating path. `ball_pos_at` clamps to the stopping point, so the
        // margin can never push the target past where the ball actually rests.
        let intercept = ball_pos_at(ball_pos, ball_vel, t + EXTRA_TIME_MARGIN(), decel);
        // TODO: Later on clamp along the ball vel line instead of this
        clamp_into_field(intercept, field)
    }
}

/// Skill implementations for the different capture modes
impl ReceiveV2Skill {
    /// Find the nearest intercept point along the rolling ball's path, capture there
    fn resolve_intercept(&self, ctx: SkillContext<'_>) -> SkillProgress {
        let ball = ctx
            .world
            .ball
            .as_ref()
            .map(|b| (b.position.xy(), b.velocity.xy()));

        let robot_pos = ctx.player.position.xy();
        let target_pos = self.find_intercept(ball, robot_pos, ctx.world.field_geom.as_ref());
        let from_pos = ball.map_or(Vector2::zeros(), |(pos, _)| pos);

        ReceiveSkill::new(from_pos, target_pos, self.capture_limit, self.cushion).tick(ctx)
    }

    /// Hold `target_pos` and catch on the normal line.
    fn resolve_hold(&self, ctx: SkillContext<'_>) -> SkillProgress {
        return ReceiveSkill::new(
            self.from_pos,
            self.target_pos,
            self.capture_limit,
            self.cushion,
        )
        .tick(ctx);
    }
}

impl ReceiveV2Skill {
    /// Advance the receiver one frame. Coordinator-internal: the caller owns the
    /// terminal decision, so this only ever returns `success()` (on possession)
    /// or `Continue`.
    pub fn tick(&mut self, ctx: SkillContext<'_>) -> SkillProgress {
        match self.mode {
            CaptureMode::Hold => return self.resolve_hold(ctx),
            CaptureMode::Intercept => return self.resolve_intercept(ctx),
        }
    }
}

impl ExecutableSkill for ReceiveV2Skill {
    fn matches_command(&self, command: &SkillCommand) -> bool {
        matches!(command, SkillCommand::ReceiveV2 { .. })
    }

    fn update_params(&mut self, command: &SkillCommand) {
        if let SkillCommand::ReceiveV2 {
            from_pos,
            target_pos,
            capture_limit,
            cushion,
            mode,
        } = command
        {
            self.reconfigure(*from_pos, *target_pos, *capture_limit, *cushion, *mode);
        }
    }

    fn tick(&mut self, ctx: SkillContext<'_>) -> SkillProgress {
        let progress = ReceiveV2Skill::tick(self, ctx);
        self.status = match progress {
            SkillProgress::Continue(_) => SkillStatus::Running,
            SkillProgress::Done(SkillResult::Success) => SkillStatus::Succeeded,
            SkillProgress::Done(SkillResult::Failure) => SkillStatus::Failed,
        };
        progress
    }

    fn status(&self) -> SkillStatus {
        self.status
    }

    fn skill_type(&self) -> &'static str {
        "ReceiveV2"
    }

    fn description(&self) -> String {
        match self.mode {
            CaptureMode::Hold => {
                format!("hold ({:.0}, {:.0})", self.target_pos.x, self.target_pos.y)
            }
            CaptureMode::Intercept => "intercepting live ball".to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn intercept(ball_pos: Vector2, ball_vel: Vector2) -> Vector2 {
        ReceiveV2Skill::new(
            Vector2::zeros(),
            Vector2::zeros(),
            100.0,
            false,
            CaptureMode::Intercept,
        )
        .find_intercept(Some((ball_pos, ball_vel)), Vector2::zeros(), None)
    }

    /// `intercept_time` with a hand-picked robot speed and deceleration, robot at
    /// the origin, so the expected times are easy to compute by hand.
    fn catch_time(
        ball_pos: Vector2,
        ball_vel: Vector2,
        robot_speed: f64,
        decel: f64,
    ) -> Option<f64> {
        intercept_time(ball_pos, ball_vel, Vector2::zeros(), robot_speed, decel)
    }

    #[test]
    fn stationary_ball_catch_time_is_distance_over_speed() {
        // A ball sitting 5 s away: the robot arrives at t = 5.
        let t = catch_time(Vector2::new(5000.0, 0.0), Vector2::zeros(), 1000.0, 1000.0);
        assert!((t.unwrap() - 5.0).abs() < 1e-6);
    }

    #[test]
    fn ball_stopping_short_is_caught_at_its_resting_point() {
        // Ball 4000 out at 2000 toward the robot; decel 1000 stops it after
        // v²/2a = 2000 mm at x=2000, which the 1000 mm/s robot reaches at t=2 —
        // exactly when the ball comes to rest there.
        let t = catch_time(
            Vector2::new(4000.0, 0.0),
            Vector2::new(-2000.0, 0.0),
            1000.0,
            1000.0,
        );
        assert!((t.unwrap() - 2.0).abs() < 1e-6);
    }

    #[test]
    fn ball_outrunning_the_robot_is_caught_once_it_stops() {
        // Regression for the whole point of friction: a constant-velocity solve
        // calls this uncatchable, but the ball stops after v²/2a = 4500 mm at
        // x=5500, which the robot reaches at t=5.5.
        let t = catch_time(
            Vector2::new(1000.0, 0.0),
            Vector2::new(3000.0, 0.0),
            1000.0,
            1000.0,
        );
        assert!((t.unwrap() - 5.5).abs() < 1e-6);
    }

    #[test]
    fn without_friction_a_ball_outrunning_the_robot_is_uncatchable() {
        let t = catch_time(
            Vector2::new(1000.0, 0.0),
            Vector2::new(3000.0, 0.0),
            1000.0,
            0.0,
        );
        assert!(t.is_none());
    }

    #[test]
    fn fast_incoming_ball_is_caught_at_first_entry() {
        // Ball 4000 out closing at 3000 with decel 1000: it enters the robot's
        // reach at the first crossing t = 4 - 2√2 ≈ 1.172 (it flies past the
        // origin at t=2). We must take that first entry, not a later one.
        let t = catch_time(
            Vector2::new(4000.0, 0.0),
            Vector2::new(-3000.0, 0.0),
            1000.0,
            1000.0,
        );
        // Tolerance reflects the solve's design precision (a few 1e-5 s after
        // the scan + bisection) rather than exact roots — well under 1 mm.
        assert!((t.unwrap() - (4.0 - 2.0_f64.sqrt() * 2.0)).abs() < 1e-4);
    }

    #[test]
    fn zero_robot_speed_is_uncatchable() {
        let t = catch_time(Vector2::new(1000.0, 0.0), Vector2::zeros(), 0.0, 1000.0);
        assert!(t.is_none());
    }

    #[test]
    fn find_intercept_aims_ahead_of_a_ball_that_outruns_the_robot() {
        // Old code fell back to the ball's current position here. With friction
        // the ball stops and is catchable, so the target must lead it.
        let s = AVG_ROBOT_SPEED();
        let ball_pos = Vector2::new(500.0, 0.0);
        let ball_vel = Vector2::new(3.0 * s, 0.0);
        let got = intercept(ball_pos, ball_vel);
        assert!(
            got.x > ball_pos.x + 100.0,
            "expected a lead onto the stopped ball, got {got:?}"
        );
    }

    #[test]
    fn stationary_ball_is_the_target() {
        // Zero velocity: the robot drives to the ball and the intercept is the
        // ball's position (the margin can't move a still ball).
        let s = AVG_ROBOT_SPEED();
        let ball_pos = Vector2::new(3.0 * s, 4.0 * s);
        assert!((intercept(ball_pos, Vector2::zeros()) - ball_pos).norm() < 1e-6);
    }

    #[test]
    fn ball_pos_at_clamps_to_the_stopping_point() {
        // A ball at 1310 mm/s under 1310 mm/s² stops after 1 s, having rolled
        // v² / (2a) = 655 mm. Any later time must return that resting point.
        let decel = 1310.0;
        let start = Vector2::new(1000.0, 0.0);
        let vel = Vector2::new(1310.0, 0.0);
        let stopped = start + Vector2::new(655.0, 0.0);
        assert!((ball_pos_at(start, vel, 1.5, decel) - stopped).norm() < 1e-6);
        assert!((ball_pos_at(start, vel, 10.0, decel) - stopped).norm() < 1e-6);
        // Before the stop, position follows the decelerating integral.
        let at_half = start + Vector2::new(1310.0 * 0.5 - 0.5 * decel * 0.25, 0.0);
        assert!((ball_pos_at(start, vel, 0.5, decel) - at_half).norm() < 1e-6);
    }

    #[test]
    fn roll_decel_matches_the_simulator() {
        // Default μ · g should land on the simulator's ball_roll_decel (1310).
        assert!((roll_decel() - 1310.0).abs() < 1.0);
    }
}
