//! Shared obstacle model for the avoidance stack.
//!
//! One geometry primitive ([`ObstacleShape`]) with a signed-distance + gradient
//! query ([`ObstacleShape::clearance`]) is read by **both** avoidance layers:
//! the global planner (occupancy / line-of-sight via the distance) and the ORCA
//! solver (static keep-out half-planes via the distance + gradient).
//!
//! The static/dynamic split is structural, not a flag: walls, defense areas and
//! the ball are [`StaticObstacle`]s (plain blockers); robots are
//! [`DynamicAgent`]s (reciprocal agents for ORCA, frozen-as-discs for the
//! planner). An [`ObstacleSet`] is built per robot per tick by
//! [`ObstacleSet::build`], which consolidates what the old iLQR `build_obstacles`
//! and the team controller's ad-hoc ball logic each used to do.
//!
//! Everything is in team-relative coordinates, millimetres.

use dies_core::{
    AvoidanceConfig, BallData, FieldGeometry, FieldMask, GameState, PlayerId, TeamData, Vector2,
    BALL_RADIUS, PLAYER_RADIUS,
};

/// Center-to-center ball keep-out for our kickoff kicker during `PrepareKickoff`.
/// Just enough to guarantee the robot edge clears the ball edge with margin
/// (`PLAYER_RADIUS + BALL_RADIUS` ≈ 111 mm, contact threshold), so the kicker can
/// stage close inside the center circle while never touching the ball.
const KICKOFF_KICKER_NO_TOUCH_RADIUS: f64 = PLAYER_RADIUS + BALL_RADIUS + 140.0;

/// Geometry of a single keep-out / keep-in region.
#[derive(Clone, Copy, Debug)]
pub enum ObstacleShape {
    /// Keep-out disk: clearance is `‖p − center‖ − radius` (safe when ≥ 0).
    Circle { center: Vector2, radius: f64 },
    /// Keep-in half-plane: clearance is `offset − normal·p` (safe when ≥ 0).
    /// `normal` is unit length and points toward the forbidden side.
    HalfPlane { normal: Vector2, offset: f64 },
    /// Axis-aligned keep-out box: clearance is the box signed distance —
    /// positive outside the box, negative inside.
    Box { min: Vector2, max: Vector2 },
}

impl ObstacleShape {
    /// Signed clearance `d` and its gradient `∂d/∂p` at position `p`. Clearance
    /// is positive in the safe region; the gradient points away from the
    /// obstacle (toward increasing clearance) and is unit length except at
    /// degenerate points. Ported from the iLQR obstacle barrier (Hessian
    /// dropped — ORCA only linearises, it doesn't need curvature).
    pub fn clearance(&self, p: Vector2) -> (f64, Vector2) {
        match *self {
            ObstacleShape::Circle { center, radius } => {
                let delta = p - center;
                let dist = delta.norm();
                if dist > 1.0e-9 {
                    (dist - radius, delta / dist)
                } else {
                    // Exactly on the centre: pick an arbitrary outward direction.
                    (-radius, Vector2::new(1.0, 0.0))
                }
            }
            ObstacleShape::HalfPlane { normal, offset } => (offset - normal.dot(&p), -normal),
            ObstacleShape::Box { min, max } => {
                let center = 0.5 * (min + max);
                let half = 0.5 * (max - min);
                let rel = p - center;
                let sgn = Vector2::new(
                    if rel.x >= 0.0 { 1.0 } else { -1.0 },
                    if rel.y >= 0.0 { 1.0 } else { -1.0 },
                );
                // q = |rel| − half, per axis. q > 0 means outside along that axis.
                let q = Vector2::new(rel.x.abs() - half.x, rel.y.abs() - half.y);
                if q.x > 0.0 || q.y > 0.0 {
                    // Outside: Euclidean distance to the nearest face / corner.
                    let qpos = Vector2::new(q.x.max(0.0), q.y.max(0.0));
                    let dist = qpos.norm();
                    if dist > 1.0e-9 {
                        let grad = Vector2::new(qpos.x * sgn.x, qpos.y * sgn.y) / dist;
                        (dist, grad)
                    } else if q.x >= q.y {
                        (q.x, Vector2::new(sgn.x, 0.0))
                    } else {
                        (q.y, Vector2::new(0.0, sgn.y))
                    }
                } else {
                    // Inside: clearance is the (negative) distance to the closest
                    // face; gradient points out along that axis.
                    if q.x >= q.y {
                        (q.x, Vector2::new(sgn.x, 0.0))
                    } else {
                        (q.y, Vector2::new(0.0, sgn.y))
                    }
                }
            }
        }
    }

    /// Signed clearance only (no gradient).
    pub fn distance(&self, p: Vector2) -> f64 {
        self.clearance(p).0
    }
}

/// What a [`StaticObstacle`] represents. Lets a consumer enforce a subset of the
/// static geometry — e.g. ORCA applies **walls only** for a robot that ignores
/// other robots (`avoid_robots = false`) so a commit drive isn't deflected by the
/// defense box or ball, while still being kept inside the field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObstacleKind {
    Wall,
    DefenseArea,
    Ball,
    PlacementCorridor,
}

/// A non-reciprocal blocker: walls, defense boxes, the ball, the ball-placement
/// corridor. ORCA treats it as a one-sided linearised constraint; the planner
/// treats it as solid geometry.
#[derive(Clone, Copy, Debug)]
pub struct StaticObstacle {
    pub shape: ObstacleShape,
    pub kind: ObstacleKind,
}

impl StaticObstacle {
    fn new(shape: ObstacleShape, kind: ObstacleKind) -> Self {
        Self { shape, kind }
    }
}

/// A reciprocal agent: every robot other than the ego robot. For ORCA the
/// `radius` is the **single** robot radius — ORCA sums the two radii pairwise,
/// so baking `2·R` in here (as iLQR did) would double-count.
#[derive(Clone, Copy, Debug)]
pub struct DynamicAgent {
    /// Own robot → ORCA reciprocal responsibility 0.5; opponent → 1.0 (we take
    /// the full avoidance burden, since they don't cooperate).
    pub is_own: bool,
    pub position: Vector2,
    pub velocity: Vector2,
    pub radius: f64,
}

/// Everything one robot must avoid this tick.
#[derive(Clone, Debug, Default)]
pub struct ObstacleSet {
    pub statics: Vec<StaticObstacle>,
    pub agents: Vec<DynamicAgent>,
}

/// Per-robot avoidance gates, mirroring the flags the old MTP/iLQR paths used.
///
/// Robot-robot avoidance is always on (own robots are always added); these gates
/// only toggle the *other* obstacle classes.
#[derive(Clone, Copy, Debug)]
pub struct AvoidanceGates {
    pub avoid_defense_area: bool,
    pub avoid_ball: bool,
    pub avoid_ball_care: f64,
    /// When false, opponents are dropped from the agent set (the waller-near-own
    /// goal exception).
    pub avoid_opp_robots: bool,
    /// This robot is our kickoff taker. It must approach the ball to take the
    /// restart, so it's exempt from the kickoff ball keep-out applied to everyone
    /// else.
    pub is_kickoff_kicker: bool,
    /// Scales the wall keep-out margin (`wall_care * cfg.wall_margin`). Mirrors
    /// `PlayerControlInput::wall_care`.
    pub wall_care: f64,
}

// Hand-written (not derived) so `wall_care` defaults to 1.0, not 0.0: a derived
// `Default` would silently build zero-margin walls (robot edge at the physical
// boundary) for any `..Default::default()` construction.
impl Default for AvoidanceGates {
    fn default() -> Self {
        Self {
            avoid_defense_area: false,
            avoid_ball: false,
            avoid_ball_care: 0.0,
            avoid_opp_robots: false,
            is_kickoff_kicker: false,
            wall_care: 1.0,
        }
    }
}

impl ObstacleSet {
    /// Build the obstacle set for one robot in team-relative coordinates.
    ///
    /// Consolidates the per-robot construction the iLQR wrapper did (robots →
    /// discs, walls → half-planes, defense areas → boxes) and the team
    /// controller's game-state-dependent ball logic into one place.
    pub fn build(
        world: &TeamData,
        this_id: PlayerId,
        gates: AvoidanceGates,
        game_state: GameState,
        cfg: &AvoidanceConfig,
        field_mask: &FieldMask,
    ) -> ObstacleSet {
        let mut set = ObstacleSet::default();

        // Robots → reciprocal agents. Own players (excluding self) are always
        // avoided; opponents only when `avoid_opp_robots` (the waller-near-own
        // goal exception turns them off).
        for p in world.own_players.iter().filter(|p| p.id != this_id) {
            set.agents.push(DynamicAgent {
                is_own: true,
                position: p.position,
                velocity: p.velocity,
                radius: PLAYER_RADIUS,
            });
        }
        if gates.avoid_opp_robots {
            for p in world.opp_players.iter() {
                set.agents.push(DynamicAgent {
                    is_own: false,
                    position: p.position,
                    velocity: p.velocity,
                    radius: PLAYER_RADIUS,
                });
            }
        }

        // Sidelined robots (radio-lost / card-removed) are always avoided — a
        // solid object on the field the waller-near-goal exception must not skip.
        // A card-removed robot drives off under our own ORCA control, so it is
        // reciprocal (`is_own: true`); a radio-lost robot won't cooperate, so we
        // take the full avoidance burden (`is_own: false`).
        for p in world.sidelined_players.iter().filter(|p| p.id != this_id) {
            set.agents.push(DynamicAgent {
                is_own: p.is_card_removed(),
                position: p.position,
                velocity: p.velocity,
                radius: PLAYER_RADIUS,
            });
        }

        if let Some(field) = world.field_geom.as_ref() {
            set.push_walls(field, cfg, gates.wall_care, field_mask);
            if gates.avoid_defense_area {
                set.push_defense_areas(field, cfg);
            }
        }

        set.push_ball(world.ball.as_ref(), game_state, gates, cfg);

        set
    }

    /// Field walls → keep-in half-planes, inset from the physical boundary by
    /// `wall_care * wall_margin`. `.max(0.0)` is the hardware safety floor: a
    /// negative margin would push the keep-in plane outside the physical wall and
    /// let the robot leave the field.
    ///
    /// The walls are the intersection of the physical field with the vision
    /// `field_mask` sub-rectangle, so a sub-field test region is treated as a
    /// wall (robots stop `margin` inside the crop and stay tracked). The mask
    /// can only *shrink* the field; the full-field default (`[-1, 1]`) is a
    /// no-op and reduces to the symmetric physical walls. Mask fractions are
    /// scaled by the same `field_extent/2 + boundary_width` used in
    /// [`FieldMask::contains`].
    fn push_walls(
        &mut self,
        field: &FieldGeometry,
        cfg: &AvoidanceConfig,
        wall_care: f64,
        mask: &FieldMask,
    ) {
        let margin = (wall_care * cfg.wall_margin).max(0.0);
        let phys_x = field.field_length / 2.0 + field.boundary_width;
        let phys_y = field.field_width / 2.0 + field.boundary_width;
        let upper_x = phys_x.min(mask.x_max * phys_x) - margin;
        let lower_x = (-phys_x).max(mask.x_min * phys_x) + margin;
        let upper_y = phys_y.min(mask.y_max * phys_y) - margin;
        let lower_y = (-phys_y).max(mask.y_min * phys_y) + margin;
        for (normal, offset) in [
            (Vector2::new(1.0, 0.0), upper_x),
            (Vector2::new(-1.0, 0.0), -lower_x), // keep-in: p.x >= lower_x
            (Vector2::new(0.0, 1.0), upper_y),
            (Vector2::new(0.0, -1.0), -lower_y), // keep-in: p.y >= lower_y
        ] {
            self.statics.push(StaticObstacle::new(
                ObstacleShape::HalfPlane { normal, offset },
                ObstacleKind::Wall,
            ));
        }
    }

    /// Defense areas → keep-out boxes, extended behind the goal line so a robot
    /// near one is always pushed back out toward the field.
    fn push_defense_areas(&mut self, field: &FieldGeometry, cfg: &AvoidanceConfig) {
        let hl = field.field_length / 2.0;
        let depth = field.penalty_area_depth;
        let half_w = field.penalty_area_width / 2.0;
        let m = cfg.defense_margin;
        let back = field.boundary_width + m;
        for (min, max) in [
            (
                Vector2::new(-hl - back, -half_w - m),
                Vector2::new(-hl + depth + m, half_w + m),
            ),
            (
                Vector2::new(hl - depth - m, -half_w - m),
                Vector2::new(hl + back, half_w + m),
            ),
        ] {
            self.statics.push(StaticObstacle::new(
                ObstacleShape::Box { min, max },
                ObstacleKind::DefenseArea,
            ));
        }
    }

    /// Ball → keep-out disk (game-state-dependent radius), plus the placement
    /// corridor during `BallReplacement` (approximated as discs along the
    /// ball→target segment).
    fn push_ball(
        &mut self,
        ball: Option<&BallData>,
        game_state: GameState,
        gates: AvoidanceGates,
        cfg: &AvoidanceConfig,
    ) {
        let Some(ball) = ball else { return };
        let ball_pos = ball.position.xy();

        // The full ball keep-out applies to everyone during `Stop`, and to every
        // robot during the kickoff *except* our kicker once it may take the restart.
        // The kicker exemption only holds after Normal Start (`Kickoff`) — during
        // setup (`PrepareKickoff`) NO robot may touch the ball (rules §5.3.2).
        // This is state+role based, not gated on `avoid_ball`, so it holds even
        // though the kicker's own pickup skill raises `avoid_ball` while staging.
        let rule_keepout = game_state == GameState::Stop
            || (matches!(game_state, GameState::PrepareKickoff | GameState::Kickoff)
                && !gates.is_kickoff_kicker);

        // Our kicker during setup may stage right up against the ball — inside the
        // center circle, poised to pounce on Normal Start — but must not *touch*
        // it. A tight no-touch ring enforces that without the full stop standoff.
        let kicker_no_touch = game_state == GameState::PrepareKickoff && gates.is_kickoff_kicker;

        let want_ball = rule_keepout
            || kicker_no_touch
            || gates.avoid_ball
            || game_state == GameState::PreparePenalty;
        if want_ball {
            // Rule keep-out routes paths well clear of the ball (full radius); the
            // softer `avoid_ball` gate (e.g. a pickup staging approach) uses the
            // small care-scaled radius so the robot can still get close.
            let radius = if rule_keepout {
                cfg.ball_stop_radius
            } else if kicker_no_touch {
                KICKOFF_KICKER_NO_TOUCH_RADIUS
            } else {
                (cfg.ball_base_radius + cfg.ball_care_scale * gates.avoid_ball_care)
                    .max(BALL_RADIUS)
            };
            self.statics.push(StaticObstacle::new(
                ObstacleShape::Circle {
                    center: ball_pos,
                    radius,
                },
                ObstacleKind::Ball,
            ));
        }

        if let GameState::BallReplacement(target) = game_state {
            // Keep-out corridor between the ball and its placement target. Discs
            // along the segment approximate the swept tube faithfully
            let radius = cfg.ball_stop_radius;
            let seg = target - ball_pos;
            let len = seg.norm();
            let step = (radius * 0.5).max(1.0);
            let n = (len / step).ceil() as usize;
            for i in 0..=n {
                let t = if n == 0 { 0.0 } else { i as f64 / n as f64 };
                self.statics.push(StaticObstacle::new(
                    ObstacleShape::Circle {
                        center: ball_pos + seg * t,
                        radius,
                    },
                    ObstacleKind::PlacementCorridor,
                ));
            }
        }
    }

    /// Signed clearance from `p` to the nearest obstacle, treating agents as
    /// discs at their true radius (the frozen-planner view with no extra
    /// inflation). Positive = free space; the magnitude is how far the point is
    /// from the nearest blocker edge. `∞` when there are no obstacles.
    ///
    /// Skills use this to test candidate ball-relative poses (capture approach
    /// points, shot launch points) against static geometry + opponents without
    /// reaching into the planner.
    pub fn clearance_at(&self, p: Vector2) -> f64 {
        self.as_planner_shapes(0.0)
            .map(|s| s.distance(p))
            .fold(f64::INFINITY, f64::min)
    }

    /// Whether a robot of `ego_radius` can occupy `p` without overlapping any
    /// obstacle (static geometry or a frozen opponent disc).
    pub fn point_clear(&self, p: Vector2, ego_radius: f64) -> bool {
        self.clearance_at(p) >= ego_radius
    }

    /// Whether a robot of `ego_radius` can travel the straight segment `a → b`
    /// without any obstacle clearance dropping below `ego_radius`. Sampled every
    /// `step` mm. Mirrors the planner's line-of-sight test for skill use (e.g.
    /// "is the commit line / shot lane clear?").
    pub fn segment_clear(&self, a: Vector2, b: Vector2, ego_radius: f64, step: f64) -> bool {
        let len = (b - a).norm();
        let n = (len / step.max(1.0)).ceil() as usize;
        for k in 0..=n {
            let t = if n == 0 { 0.0 } else { k as f64 / n as f64 };
            if !self.point_clear(a + (b - a) * t, ego_radius) {
                return false;
            }
        }
        true
    }

    /// If `target` sits just inside a **wall** or **defense area** by only a
    /// small margin, project it out to the nearest point that clears
    /// `ego_radius` and return that point. Moving robots and the ball are
    /// deliberately ignored — ORCA handles those reactively, and snapping out of
    /// a disc that moves next frame is pointless.
    ///
    /// Only shallow penetrations are corrected: `max_snap` caps how far *inside*
    /// the physical obstacle the target may be — a target buried deeper than
    /// `max_snap` mm is genuinely interior and returns `None` so the caller keeps
    /// its `no_path` fallback. (The resulting nudge is larger than the
    /// penetration, since it also has to back the robot's radius clear of the
    /// edge.) Returns `None` (no change) when the target already clears these
    /// shapes.
    pub fn snap_out_of_static(
        &self,
        target: Vector2,
        ego_radius: f64,
        max_snap: f64,
    ) -> Option<Vector2> {
        const EPS: f64 = 1.0;
        let relevant =
            |k: ObstacleKind| matches!(k, ObstacleKind::Wall | ObstacleKind::DefenseArea);
        let mut p = target;
        // A handful of iterations: one push can leave the target inside a
        // neighbouring wall/defense box (e.g. a defense-area corner), and box
        // gradients are piecewise so a single step needn't fully clear.
        for _ in 0..4 {
            // Most-penetrated relevant shape (smallest clearance below the
            // ego radius), with its outward gradient.
            let mut worst: Option<(f64, Vector2)> = None;
            for s in &self.statics {
                if !relevant(s.kind) {
                    continue;
                }
                let (c, g) = s.shape.clearance(p);
                if c < ego_radius && worst.map_or(true, |(wc, _)| c < wc) {
                    worst = Some((c, g));
                }
            }
            let Some((clearance, grad)) = worst else {
                // Clear of all walls / defense areas.
                return (p != target).then_some(p);
            };
            // Depth of `p` inside the physical shape (0 if it's already outside
            // the edge but merely within the robot radius of it). Only shallow
            // penetrations qualify for a snap.
            if (-clearance).max(0.0) > max_snap {
                return None;
            }
            p += grad * (ego_radius - clearance + EPS);
        }
        None // didn't converge within the iteration budget
    }

    /// Frozen view for the planner: dynamic agents become keep-out discs at
    /// their current position (inflated by `clearance`) alongside the static
    /// shapes. The planner treats the whole world as solid geometry and tests
    /// each shape's signed distance against the ego radius, so `clearance` here
    /// is the only agent-specific inflation; the ego radius is applied uniformly
    /// by the caller.
    pub fn as_planner_shapes(&self, clearance: f64) -> impl Iterator<Item = ObstacleShape> + '_ {
        let agent_discs = self.agents.iter().map(move |a| ObstacleShape::Circle {
            center: a.position,
            radius: a.radius + clearance,
        });
        self.statics.iter().map(|s| s.shape).chain(agent_discs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dies_core::{GameStateData, Possession, Vector3};

    fn team(field: FieldGeometry, ball: Option<BallData>) -> TeamData {
        TeamData {
            t_received: 0.0,
            t_capture: 0.0,
            dt: 0.0,
            own_players: Vec::new(),
            opp_players: Vec::new(),
            sidelined_players: Vec::new(),
            ball,
            field_geom: Some(field),
            current_game_state: GameStateData::default(),
            ball_on_our_side: None,
            ball_on_opp_side: None,
            kicked_ball: None,
            possession: Possession::default(),
        }
    }

    fn ball_at(x: f64, y: f64) -> BallData {
        BallData {
            timestamp: 0.0,
            position: Vector3::new(x, y, 0.0),
            raw_position: Vec::new(),
            velocity: Vector3::zeros(),
            detected: true,
        }
    }

    fn gates(wall_care: f64, avoid_defense_area: bool, avoid_ball: bool) -> AvoidanceGates {
        AvoidanceGates {
            wall_care,
            avoid_defense_area,
            avoid_ball,
            ..Default::default()
        }
    }

    /// Offsets of the `Wall`-kinded half-planes, in push order (x, x, y, y).
    fn wall_offsets(set: &ObstacleSet) -> Vec<f64> {
        set.statics
            .iter()
            .filter(|s| s.kind == ObstacleKind::Wall)
            .map(|s| match s.shape {
                ObstacleShape::HalfPlane { offset, .. } => offset,
                _ => panic!("wall must be a half-plane"),
            })
            .collect()
    }

    #[test]
    fn push_walls_offsets_and_kind() {
        let field = FieldGeometry::default();
        let cfg = AvoidanceConfig::default();
        let set = ObstacleSet::build(
            &team(field.clone(), None),
            PlayerId::new(0),
            gates(1.0, false, false),
            GameState::Run,
            &cfg,
            &FieldMask::default(),
        );
        let w = wall_offsets(&set);
        assert_eq!(w.len(), 4, "four keep-in walls");
        let x_max = field.field_length / 2.0 + field.boundary_width - cfg.wall_margin;
        let y_max = field.field_width / 2.0 + field.boundary_width - cfg.wall_margin;
        assert!((w[0] - x_max).abs() < 1e-6 && (w[1] - x_max).abs() < 1e-6);
        assert!((w[2] - y_max).abs() < 1e-6 && (w[3] - y_max).abs() < 1e-6);
    }

    #[test]
    fn wall_care_scales_margin_with_floor() {
        let field = FieldGeometry::default();
        let cfg = AvoidanceConfig::default();
        let base_x = field.field_length / 2.0 + field.boundary_width;
        let off = |care: f64| {
            wall_offsets(&ObstacleSet::build(
                &team(field.clone(), None),
                PlayerId::new(0),
                gates(care, false, false),
                GameState::Run,
                &cfg,
                &FieldMask::default(),
            ))[0]
        };
        // care = 0 → offset at the physical boundary (no margin).
        assert!((off(0.0) - base_x).abs() < 1e-6);
        // care = 0.5 → half the configured margin.
        assert!((off(0.5) - (base_x - 0.5 * cfg.wall_margin)).abs() < 1e-6);
        // negative care → clamped to the physical boundary (floor).
        assert!((off(-1.0) - base_x).abs() < 1e-6);
    }

    #[test]
    fn field_mask_shrinks_walls() {
        let field = FieldGeometry::default();
        let cfg = AvoidanceConfig::default();
        let phys_x = field.field_length / 2.0 + field.boundary_width;
        let phys_y = field.field_width / 2.0 + field.boundary_width;
        // Right-half mask: x in [0, 1], full y. The -x keep-in plane moves in to
        // the center line + margin; the other three stay at the physical wall.
        let mask = FieldMask {
            x_min: 0.0,
            x_max: 1.0,
            y_min: -1.0,
            y_max: 1.0,
        };
        let set = ObstacleSet::build(
            &team(field.clone(), None),
            PlayerId::new(0),
            gates(1.0, false, false),
            GameState::Run,
            &cfg,
            &mask,
        );
        // Order is (+x, -x, +y, -y); the -x plane's offset is `-lower_x`.
        let w = wall_offsets(&set);
        assert!(
            (w[0] - (phys_x - cfg.wall_margin)).abs() < 1e-6,
            "+x unchanged"
        );
        assert!(
            (w[1] - (-cfg.wall_margin)).abs() < 1e-6,
            "-x at center+margin"
        );
        assert!(
            (w[2] - (phys_y - cfg.wall_margin)).abs() < 1e-6,
            "+y unchanged"
        );
        assert!(
            (w[3] - (phys_y - cfg.wall_margin)).abs() < 1e-6,
            "-y unchanged"
        );
    }

    #[test]
    fn static_kinds_are_tagged() {
        let field = FieldGeometry::default();
        let cfg = AvoidanceConfig::default();
        // Walls + defense boxes + ball disc, all gated on.
        let set = ObstacleSet::build(
            &team(field.clone(), Some(ball_at(0.0, 0.0))),
            PlayerId::new(0),
            gates(1.0, true, true),
            GameState::Run,
            &cfg,
            &FieldMask::default(),
        );
        let count = |k: ObstacleKind| set.statics.iter().filter(|s| s.kind == k).count();
        assert_eq!(count(ObstacleKind::Wall), 4);
        assert_eq!(count(ObstacleKind::DefenseArea), 2);
        assert_eq!(count(ObstacleKind::Ball), 1);

        // Wall-only vs minus-walls partitions are complementary.
        let walls = count(ObstacleKind::Wall);
        let non_walls = set
            .statics
            .iter()
            .filter(|s| s.kind != ObstacleKind::Wall)
            .count();
        assert_eq!(walls + non_walls, set.statics.len());

        // Defense boxes drop when the gate is off.
        let ungated = ObstacleSet::build(
            &team(field.clone(), None),
            PlayerId::new(0),
            gates(1.0, false, false),
            GameState::Run,
            &cfg,
            &FieldMask::default(),
        );
        assert_eq!(
            ungated
                .statics
                .iter()
                .filter(|s| s.kind == ObstacleKind::DefenseArea)
                .count(),
            0
        );
    }

    #[test]
    fn placement_corridor_is_tagged() {
        let field = FieldGeometry::default();
        let cfg = AvoidanceConfig::default();
        let set = ObstacleSet::build(
            &team(field, Some(ball_at(0.0, 0.0))),
            PlayerId::new(0),
            gates(1.0, false, false),
            GameState::BallReplacement(Vector2::new(1000.0, 0.0)),
            &cfg,
            &FieldMask::default(),
        );
        assert!(
            set.statics
                .iter()
                .filter(|s| s.kind == ObstacleKind::PlacementCorridor)
                .count()
                > 1
        );
    }

    /// Build a set with a single box obstacle of the given kind centred at the
    /// origin, spanning `±half` on each axis.
    fn box_set(kind: ObstacleKind, half: f64) -> ObstacleSet {
        ObstacleSet {
            statics: vec![StaticObstacle::new(
                ObstacleShape::Box {
                    min: Vector2::new(-half, -half),
                    max: Vector2::new(half, half),
                },
                kind,
            )],
            agents: Vec::new(),
        }
    }

    const EGO: f64 = 90.0;
    const SNAP: f64 = 100.0;

    #[test]
    fn snap_shallow_penetration_clears_ego_radius() {
        let set = box_set(ObstacleKind::DefenseArea, 300.0);
        // 40 mm inside the +x face.
        let target = Vector2::new(260.0, 0.0);
        let snapped = set
            .snap_out_of_static(target, EGO, SNAP)
            .expect("should snap");
        // Pushed out along +x, now clearing the ego radius.
        assert!(snapped.x > target.x);
        assert!((snapped.y - target.y).abs() < 1e-9);
        assert!(set.clearance_at(snapped) >= EGO);
    }

    #[test]
    fn deep_penetration_is_left_alone() {
        let set = box_set(ObstacleKind::DefenseArea, 300.0);
        // 150 mm inside the +x face — deeper than SNAP.
        let target = Vector2::new(150.0, 0.0);
        assert!(set.snap_out_of_static(target, EGO, SNAP).is_none());
    }

    #[test]
    fn clear_target_is_unchanged() {
        let set = box_set(ObstacleKind::Wall, 300.0);
        let target = Vector2::new(1000.0, 0.0); // well outside
        assert!(set.snap_out_of_static(target, EGO, SNAP).is_none());
    }

    #[test]
    fn ball_and_robots_are_ignored() {
        // A ball keep-out disc and an opponent agent both covering the target,
        // but no wall / defense area → snap declines (ORCA's job).
        let set = ObstacleSet {
            statics: vec![StaticObstacle::new(
                ObstacleShape::Circle {
                    center: Vector2::new(0.0, 0.0),
                    radius: 300.0,
                },
                ObstacleKind::Ball,
            )],
            agents: vec![DynamicAgent {
                is_own: false,
                position: Vector2::new(0.0, 0.0),
                velocity: Vector2::zeros(),
                radius: 90.0,
            }],
        };
        assert!(set
            .snap_out_of_static(Vector2::new(20.0, 0.0), EGO, SNAP)
            .is_none());
    }

    #[test]
    fn snap_escapes_a_defense_box_corner() {
        // Just inside a corner: both faces bind, needs more than one step.
        let set = box_set(ObstacleKind::DefenseArea, 300.0);
        let target = Vector2::new(280.0, 280.0);
        let snapped = set
            .snap_out_of_static(target, EGO, SNAP)
            .expect("should snap");
        assert!(set.clearance_at(snapped) >= EGO);
    }
}
