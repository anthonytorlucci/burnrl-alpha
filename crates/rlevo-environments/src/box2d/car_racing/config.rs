//! Configuration for the `CarRacing` environment.
//!
//! [`CarRacingConfig`] groups all tunable parameters for track generation,
//! physics, and reward shaping. Call [`Default::default`] for a standard
//! 1000-step episode, and override fields with struct-update syntax.

use rlevo_core::config::{self, ConfigError, Validate};
use serde::{Deserialize, Serialize};

/// Configuration for [`super::CarRacing`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CarRacingConfig {
    /// Number of control points the track's spline passes through. At least
    /// three, the fewest that enclose an area.
    pub track_n_checkpoints: usize,
    /// Track turn rate (curvature control).
    pub track_turn_rate: f32,
    /// Full width of the road surface, in thirtieths of a world unit: the
    /// default of 40 is a road 1.33 world units wide.
    pub track_width: f32,
    /// Fraction of track tiles that must be visited to complete a lap.
    pub lap_complete_percent: f32,
    /// Total reward for a full lap, distributed evenly across the track's tiles.
    ///
    /// A full lap (every tile visited) sums to exactly `lap_reward`; the effective per-tile reward
    /// is therefore `lap_reward / total_tiles`, computed per episode from the actual generated tile
    /// count. This matches the canonical Gymnasium `CarRacing` formulation (`+1000 / len(track)`
    /// per tile), where a full lap pays `$\approx 1000$` regardless of the episode's tile count.
    pub lap_reward: f32,
    /// Penalty applied every step regardless of tile visits.
    pub frame_penalty: f32,
    /// Car body density.
    pub car_density: f32,
    /// Road friction coefficient.
    pub friction: f32,
    /// RNG seed for track generation.
    pub seed: u64,
    /// Maximum steps per episode (Truncated after this).
    pub max_steps: usize,
    /// Physics timestep (seconds).
    pub dt: f32,
    /// The world's gravity along y, in world units per second squared, signed.
    /// `CarRacing` is seen from above, so the default is 0; any other value
    /// pulls the car towards one side of the track.
    pub gravity: f32,
}

impl Default for CarRacingConfig {
    fn default() -> Self {
        Self {
            track_n_checkpoints: 12,
            track_turn_rate: 0.31,
            track_width: 40.0,
            lap_complete_percent: 0.95,
            lap_reward: 1000.0, // full-lap total; per-tile = lap_reward / total_tiles
            frame_penalty: -0.1,
            car_density: 0.001,
            friction: 1.0,
            seed: 0,
            max_steps: 1000,
            dt: 1.0 / 50.0,
            gravity: 0.0, // top-down view: no vertical gravity
        }
    }
}

impl Validate for CarRacingConfig {
    fn validate(&self) -> Result<(), ConfigError> {
        const C: &str = "CarRacingConfig";
        config::at_least(
            C,
            "track_n_checkpoints",
            self.track_n_checkpoints,
            super::track::MIN_CHECKPOINTS,
        )?;
        config::positive(C, "track_width", f64::from(self.track_width))?;
        config::positive(
            C,
            "lap_complete_percent",
            f64::from(self.lap_complete_percent),
        )?;
        config::in_range(
            C,
            "lap_complete_percent",
            0.0,
            1.0,
            f64::from(self.lap_complete_percent),
        )?;
        config::positive(C, "lap_reward", f64::from(self.lap_reward))?;
        config::ordered(C, "frame_penalty", f64::from(self.frame_penalty), 0.0)?;
        config::positive(C, "car_density", f64::from(self.car_density))?;
        config::in_range(C, "friction", 0.0, f64::INFINITY, f64::from(self.friction))?;
        config::in_range(
            C,
            "gravity",
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::from(self.gravity),
        )?;
        config::nonzero(C, "max_steps", self.max_steps)?;
        config::positive(C, "dt", f64::from(self.dt))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default() {
        let cfg = CarRacingConfig::default();
        assert!(cfg.lap_reward > 0.0);
        assert!(cfg.frame_penalty < 0.0);
        assert_eq!(cfg.track_n_checkpoints, 12);
    }

    #[test]
    fn default_config_validates() {
        assert!(CarRacingConfig::default().validate().is_ok());
    }

    #[test]
    fn rejects_non_positive_track_width() {
        let bad = CarRacingConfig {
            track_width: 0.0,
            ..Default::default()
        };
        assert_eq!(bad.validate().unwrap_err().field, "track_width");
    }

    /// Gravity has no bound and must still be finite (ADR 0060): a
    /// non-finite one makes every step non-finite. Any finite value
    /// validates, whatever its sign.
    #[test]
    fn test_car_racing_config_rejects_non_finite_gravity() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let err = CarRacingConfig {
                gravity: bad,
                ..Default::default()
            }
            .validate()
            .unwrap_err();
            assert_eq!(err.field, "gravity", "{bad}");
            assert!(
                matches!(err.kind, config::ConstraintKind::NotFinite { .. }),
                "gravity = {bad}: {:?}",
                err.kind
            );
        }
        for gravity in [-1e38, -9.8, 0.0, 9.8] {
            let config = CarRacingConfig {
                gravity,
                ..Default::default()
            };
            assert!(config.validate().is_ok(), "gravity = {gravity}");
        }
    }

    /// Three control points are the fewest that enclose an area. One gives a
    /// point and two a line; both used to validate.
    #[test]
    fn test_car_racing_config_needs_three_checkpoints() {
        for checkpoints in [0, 1, 2] {
            let err = CarRacingConfig {
                track_n_checkpoints: checkpoints,
                ..CarRacingConfig::default()
            }
            .validate()
            .expect_err("fewer than three checkpoints is refused");
            assert_eq!(err.field, "track_n_checkpoints", "{checkpoints}: {err:?}");
            assert_eq!(
                err.kind,
                config::ConstraintKind::TooSmall {
                    min: 3,
                    got: checkpoints as u64
                },
                "{checkpoints} checkpoints"
            );
        }
        assert!(
            CarRacingConfig {
                track_n_checkpoints: 3,
                ..CarRacingConfig::default()
            }
            .validate()
            .is_ok(),
            "three checkpoints validate"
        );
    }
}
