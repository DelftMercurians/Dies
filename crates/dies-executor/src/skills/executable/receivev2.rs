//! `ReceiveV2` — pass receiver with a selectable [`CaptureMode`].
//!
//! Geometry, defense-area legality, and the pass-line solve are shared with
//! [`super::receive`]; this skill adds the capture-mode switch. Like
//! [`super::receive::ReceiveSkill`] it is coordinator-internal: it returns
//! `success()` on possession and `Continue` otherwise.

use super::handle_ball::clamp_into_field;
use super::receive::ReceiveSkill;
use dies_core::{FieldGeometry, Vector2};
use dies_tunables_macro::tunables;

use crate::control::skill_executor::{SkillContext, SkillProgress};

tunables! {
    section "Receivev2";

    /// Average robot speed used to estimate the nearest intercept point to the ball.
    /// This is used to calculate the time it takes for the robot to reach the intercept point.
    #[tunable(unit = "mm/s", min = 1.0, max = 1000.0, step = 25.0)]
    AVG_ROBOT_SPEED: f64 = 250.0;

    /// Time step at which the point for intercepting the ball are generated
    /// along the pass line.
    #[tunable(unit = "s", min = 0.01, max = 1.0, step = 0.01)]
    POINT_STEP: f64 = 0.1;

    /// Maximum number of points to generate along the pass line.
    #[tunable(min = 1.0, max = 50.0, step = 1.0)]
    MAX_POINT_CNT: f64 = 20.0;

    /// Extra margin added to the pass line to ensure that the robot can reach the ball.
    #[tunable(unit = "s", min = 0.0, max = 5.0, step = 0.1)]
    EXTRA_POINT_MARGIN: f64 = 1.0;
}

fn dkey(ctx: &SkillContext<'_>, tag: &str) -> String {
    format!("p{}.recv2.{}", ctx.player.id.as_u32(), tag)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CaptureMode {
    /// Hold `target_pos` and wait for the ball to arrive.
    #[default]
    Hold,
    /// Track the live ball and attempt to intercept it.
    Intercept,
}

#[derive(Clone)]
pub struct ReceiveV2Skill {
    from_pos: Vector2,
    target_pos: Vector2,
    capture_limit: f64,
    cushion: bool,
    mode: CaptureMode,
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
        
        // TODO: remake mess into a circle line quadratic intercept calculation
        // v mess 
        // Estimate the robot's velocity vector towards the ball
        let robot_vel = (ball_pos - robot_pos)
            .try_normalize(1e-6)
            .map(|dir| dir * robot_speed)
            .unwrap_or(Vector2::zeros());
        // Simple linear interpolation to find the intercept
        // !FIX: if they are moving same speed then its cooked and intercept will be crazy far away meaning its uncatchable at avg robot speed
        // Balls faster than the robot are uncatchable not even worth trying automatically go for clamped
        let t = (robot_pos - ball_pos).norm() / (robot_vel - ball_vel).norm();
        // TODO: Also not great fix should be clamped to some min distance from the ball
        if t.is_infinite() || t.is_nan() {
            return Vector2::zeros();
        }
        // ^ mess

        let intercept = ball_pos + ball_vel * (t + EXTRA_POINT_MARGIN());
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
