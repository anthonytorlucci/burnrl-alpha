//! Configuration for [`super::InvertedPendulum`].

use rlevo_core::bounds::Bounds;
use rlevo_core::config::{self, ConfigError, Validate};

use crate::locomotion::common::{Gear, HealthyCheck, TerminationMode};

/// Environment configuration for [`super::InvertedPendulum`].
///
/// Defaults match the Gymnasium v5 XML (gear 100, dt 0.01, `frame_skip` 1,
/// healthy-angle band `(-0.2, 0.2)`, reset noise 0.01, truncation at 1000).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct InvertedPendulumConfig {
    /// RNG seed used to initialise the reset-noise sampler.
    pub seed: u64,
    /// Force multiplier applied to the raw action before it is passed to
    /// Rapier. The Gymnasium XML uses `gear = [100]`, so an action of `1.0`
    /// becomes a `100 N` force on the cart.
    pub gear: Gear<1>,
    /// Physics integration timestep in seconds. Gymnasium default: `0.01 s`.
    pub dt: f32,
    /// Number of Rapier substeps taken per `step()` call. Gymnasium default: `1`.
    pub frame_skip: u32,
    /// Healthiness bounds used to determine pole-fall termination. The default
    /// checks only `angle_range = (-0.2, 0.2)` radians.
    pub healthy: HealthyCheck,
    /// Whether an unhealthy state triggers episode termination or is silently
    /// ignored (useful for evaluating without early stopping).
    pub termination: TerminationMode,
    /// Half-width of the uniform noise added to each initial state variable
    /// `(cart_x, pole_angle, cart_vx, pole_angvel_y)` on reset.
    /// Gymnasium default: `0.01`.
    pub reset_noise_scale: f32,
    /// Maximum number of steps before the episode is truncated.
    /// Gymnasium default: `1000`.
    pub max_steps: usize,
    /// Inclusive `[min, max]` bounds to which the raw action scalar is clipped
    /// before the gear multiplier is applied. Default: `[-3.0, 3.0]`.
    pub action_clip: Bounds,
    /// Mass of the cart body in kilograms. Default: `10.0 kg`.
    pub cart_mass: f32,
    /// Mass of the pole body in kilograms. Default: `1.0 kg`.
    pub pole_mass: f32,
    /// Full length of the pole from pivot to tip in metres. Default: `0.6 m`.
    pub pole_length: f32,
    /// Capsule radius of the pole collider in metres. Default: `0.05 m`.
    pub pole_radius: f32,
    /// Half-extents `[x, y, z]` of the cart cuboid collider in metres.
    /// Default: `[0.15, 0.05, 0.05]`.
    pub cart_half_extents: [f32; 3],
    /// Gravitational acceleration along the world-z axis in `$\text{m/s}^2$`. Should be negative
    /// for downward gravity. Default: `$-9.81\ \text{m/s}^2$`.
    pub gravity: f32,
}

impl Default for InvertedPendulumConfig {
    fn default() -> Self {
        Self {
            seed: 0,
            gear: Gear::new([100.0]),
            dt: 0.01,
            frame_skip: 1,
            healthy: HealthyCheck {
                angle_range: Some(Bounds::new(-0.2, 0.2)),
                ..HealthyCheck::none()
            },
            termination: TerminationMode::OnUnhealthy,
            reset_noise_scale: 0.01,
            max_steps: 1000,
            action_clip: Bounds::new(-3.0, 3.0),
            cart_mass: 10.0,
            pole_mass: 1.0,
            pole_length: 0.6,
            pole_radius: 0.05,
            cart_half_extents: [0.15, 0.05, 0.05],
            gravity: -9.81,
        }
    }
}

impl Validate for InvertedPendulumConfig {
    fn validate(&self) -> Result<(), ConfigError> {
        const C: &str = "InvertedPendulumConfig";
        config::positive(C, "dt", f64::from(self.dt))?;
        config::nonzero(C, "frame_skip", self.frame_skip as usize)?;
        config::in_range(
            C,
            "reset_noise_scale",
            0.0,
            f64::INFINITY,
            f64::from(self.reset_noise_scale),
        )?;
        config::nonzero(C, "max_steps", self.max_steps)?;
        for ratio in *self.gear.values() {
            config::in_range(
                C,
                "gear",
                f64::NEG_INFINITY,
                f64::INFINITY,
                f64::from(ratio),
            )?;
        }
        config::in_range(
            C,
            "gravity",
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::from(self.gravity),
        )?;
        config::positive(C, "cart_mass", f64::from(self.cart_mass))?;
        config::positive(C, "pole_mass", f64::from(self.pole_mass))?;
        config::positive(C, "pole_length", f64::from(self.pole_length))?;
        config::positive(C, "pole_radius", f64::from(self.pole_radius))?;
        for extent in self.cart_half_extents {
            config::positive(C, "cart_half_extents", f64::from(extent))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_validates() {
        assert!(InvertedPendulumConfig::default().validate().is_ok());
    }

    #[test]
    fn rejects_non_positive_dt() {
        let bad = InvertedPendulumConfig {
            dt: 0.0,
            ..Default::default()
        };
        assert_eq!(bad.validate().unwrap_err().field, "dt");
    }

    /// A value the simulation multiplies by must be finite (ADR 0060). These
    /// have no other bound, and a non-finite one makes every step non-finite.
    #[test]
    fn rejects_non_finite_unbounded_values() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut cases = vec![(
                "gear",
                InvertedPendulumConfig {
                    gear: Gear::new([bad]),
                    ..Default::default()
                },
            )];
            cases.push((
                "gravity",
                InvertedPendulumConfig {
                    gravity: bad,
                    ..Default::default()
                },
            ));
            for (field, config) in cases {
                let err = config.validate().unwrap_err();
                assert_eq!(err.field, field, "{bad}");
                assert!(
                    matches!(err.kind, config::ConstraintKind::NotFinite { .. }),
                    "{field} = {bad}: {:?}",
                    err.kind
                );
            }
        }
    }

    /// Finite and unbounded: a negative or a very large value still validates.
    #[test]
    fn accepts_any_finite_gear() {
        for ratio in [-1e30, -1.0, 0.0, 1e30] {
            let config = InvertedPendulumConfig {
                gear: Gear::new([ratio; 1]),
                ..Default::default()
            };
            assert!(config.validate().is_ok(), "gear = {ratio}");
        }
    }
}
