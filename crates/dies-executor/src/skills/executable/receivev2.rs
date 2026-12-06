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

use crate::control::skill_executor::{
    ExecutableSkill, SkillContext, SkillProgress, SkillResult,
};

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
}

fn dkey(ctx: &SkillContext<'_>, tag: &str) -> String {
    format!("p{}.recv2.{}", ctx.player.id.as_u32(), tag)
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

        //TODO: add rolling ball friction to calculation
        
        // Intercept is where the ball's straight path meets the robot's reachable
        // circle at time t: |ball_pos + ball_vel*t - robot_pos| = robot_speed*t.
        // Squaring gives the quadratic a*t^2 + b*t + c = 0.
        let d = ball_pos - robot_pos;
        let a = ball_vel.norm_squared() - robot_speed * robot_speed;
        let b = 2.0 * d.dot(&ball_vel);
        let c = d.norm_squared();

        let t = if a.abs() < 1e-9 * robot_speed * robot_speed {
            // Ball and robot travel at (near) the same speed: radius grows at the
            // same rate the ball does, so the quadratic collapses to a line.
            if b.abs() < 1e-12 {
                None
            } else {
                let t = -c / b;
                (t >= 0.0).then_some(t)
            }
        } else {
            let disc = b * b - 4.0 * a * c;
            if disc < 0.0 {
                // No real intersection: the ball never enters the reachable region.
                None
            } else {
                let sqrt_disc = disc.sqrt();
                let t1 = (-b - sqrt_disc) / (2.0 * a);
                let t2 = (-b + sqrt_disc) / (2.0 * a);
                // Earliest non-negative crossing is the one we can actually reach.
                [t1, t2]
                    .into_iter()
                    .filter(|t| t.is_finite() && *t >= 0.0)
                    .reduce(f64::min)
            }
        };

        // Uncatchable: fall back to chasing the ball's current position.
        let Some(t) = t else {
            return clamp_into_field(ball_pos, field);
        };

        let intercept = ball_pos + ball_vel * (t + EXTRA_TIME_MARGIN());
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
            CaptureMode::Hold => format!(
                "hold ({:.0}, {:.0})",
                self.target_pos.x, self.target_pos.y
            ),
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

    /// Assert `find_intercept` (robot at the origin) picks the earliest reachable
    /// crossing `expected_t` and appends the extra margin along the ball's path.
    fn assert_intercept_time(ball_pos: Vector2, ball_vel: Vector2, expected_t: f64) {
        let s = AVG_ROBOT_SPEED();
        let margin = EXTRA_TIME_MARGIN();

        // The hand-computed time must be a genuine crossing of the reachable
        // circle, otherwise the test setup itself is wrong.
        let meeting = ball_pos + ball_vel * expected_t;
        assert!(
            (meeting.norm() - s * expected_t).abs() < 1e-6,
            "bad test setup: meeting point {meeting:?} not on the reachable circle"
        );

        let got = intercept(ball_pos, ball_vel);
        let expected = ball_pos + ball_vel * (expected_t + margin);
        assert!(
            (got - expected).norm() < 1e-6,
            "expected intercept {expected:?}, got {got:?}"
        );
    }

    #[test]
    fn ball_rolling_toward_the_robot() {
        // Ball 4s out moving straight at the robot at 2s. Two reachable
        // crossings (t = 4/3 and t = 4); the earliest is the catch.
        let s = AVG_ROBOT_SPEED();
        assert_intercept_time(
            Vector2::new(4.0 * s, 0.0),
            Vector2::new(-2.0 * s, 0.0),
            4.0 / 3.0,
        );
    }

    #[test]
    fn ball_rolling_away_slower_than_the_robot() {
        // Ball at 1s moving away at half the robot's speed: the robot still
        // closes the gap and catches it at t = 2.
        let s = AVG_ROBOT_SPEED();
        assert_intercept_time(Vector2::new(s, 0.0), Vector2::new(0.5 * s, 0.0), 2.0);
    }

    #[test]
    fn ball_rolling_sideways() {
        // Ball beside the robot (offset s in y) drifting at half robot speed
        // along +x: the intercept is ahead of it at t = 2/√3.
        let s = AVG_ROBOT_SPEED();
        assert_intercept_time(
            Vector2::new(0.0, s),
            Vector2::new(0.5 * s, 0.0),
            2.0 / 3.0_f64.sqrt(),
        );
    }

    #[test]
    fn ball_rolling_straight_away_faster_than_the_robot_is_uncatchable() {
        // Ball at 1s moving directly away at 2s: no positive real crossing, so
        // we fall back to chasing the ball's current position.
        let s = AVG_ROBOT_SPEED();
        let ball_pos = Vector2::new(s, 0.0);
        let ball_vel = Vector2::new(2.0 * s, 0.0);
        let got = intercept(ball_pos, ball_vel);
        assert!(
            (got - ball_pos).norm() < 1e-6,
            "uncatchable ball should fall back to its current position, got {got:?}"
        );
    }

    #[test]
    fn stationary_ball_is_the_target() {
        // Zero velocity: the robot just drives to the ball, arriving at
        // t = |d| / s regardless of the margin.
        let s = AVG_ROBOT_SPEED();
        let ball_pos = Vector2::new(3.0 * s, 4.0 * s);
        assert_intercept_time(ball_pos, Vector2::zeros(), 5.0);
        assert!((intercept(ball_pos, Vector2::zeros()) - ball_pos).norm() < 1e-6);
    }

    #[test]
    fn fast_ball_toward_robot_uses_the_earliest_of_two_crossings() {
        // Ball 4s out closing at 3s (faster than the robot). The ball's path
        // crosses the reachable circle twice, at t = 1 and t = 2; we must take
        // the first, not the far one behind the robot.
        let s = AVG_ROBOT_SPEED();
        assert_intercept_time(Vector2::new(4.0 * s, 0.0), Vector2::new(-3.0 * s, 0.0), 1.0);
    }

    #[test]
    fn skips_a_past_crossing_and_takes_the_future_one() {
        // One root is negative (last time the circle grazed the ball's line, in
        // the past) and one is positive. The negative root must be discarded and
        // the reachable future crossing at t = 6 selected.
        let s = AVG_ROBOT_SPEED();
        assert_intercept_time(
            Vector2::new(-3.0 * s, 0.0),
            Vector2::new(-0.5 * s, 0.0),
            6.0,
        );
    }
}
