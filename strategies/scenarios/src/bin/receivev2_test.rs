//! `ReceiveV2` in Intercept mode: chase the live ball and capture it — on a loop.
//!
//! Unlike `pass.rs`, there is no passer: the skill tracks the live ball and
//! drives to where its path meets the robot's reachable circle, so a ball
//! seeded anywhere near the robot is simply captured where it lies.
//!
//! Seed a snapshot with the ball near robot 0, then pick `receivev2_test` in
//! the strategy picker (or `--strategy receivev2_test`).

use scenarios::prelude::*;

/// Maximum lateral slide toward the ball's path.
const CAPTURE_LIMIT: f64 = 600.0;

fn main() {
    run_scenario(|| {
        let r = PlayerId::new(0);
        Scenario::looping(move || {
            vec![
                Step::skill("intercept + capture", r, move |h| {
                    h.receive_v2(
                        Vector2::zeros(),
                        Vector2::zeros(),
                        CAPTURE_LIMIT,
                        true,
                        CaptureMode::Intercept,
                    );
                })
                .timeout(15.0),
                Step::wait(5.0),
            ]
        })
    });
}
