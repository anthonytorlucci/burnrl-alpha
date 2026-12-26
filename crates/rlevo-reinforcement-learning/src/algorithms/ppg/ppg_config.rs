//! Hyperparameter configuration for Phasic Policy Gradient (PPG).
//!
//! PPG (Cobbe et al. 2021) augments PPO with a periodic **auxiliary phase**
//! that retrains the value function and an auxiliary value head on the policy
//! network, while distilling the pre-aux-phase policy via KL. The rollout
//! collection and the policy-phase update remain identical to PPO; the extra
//! fields here control only the auxiliary-phase cadence and mix.
//!
//! Defaults follow `CleanRL`'s [`ppg_procgen.py`](https://docs.cleanrl.dev/rl-algorithms/ppg/).
//!
//! The `ppo` field is re-used verbatim (no forking): `PpgAgent` delegates to
//! the PPO loss functions and `RolloutBuffer` from
//! [`crate::algorithms::ppo`].

use crate::algorithms::ppo::ppo_config::PpoTrainingConfig;
use rlevo_core::config::{self, ConfigError, Validate};
use serde::{Deserialize, Serialize};

/// Training configuration for a PPG agent.
///
/// Extends [`PpoTrainingConfig`] with the four PPG-specific knobs: the
/// auxiliary-phase cadence, the number of auxiliary epochs, the distillation
/// coefficient, and the auxiliary minibatch size.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PpgConfig {
    /// Policy-phase configuration (rollout sizing, clip coefficient, etc.).
    ///
    /// Consumed by the policy phase exactly as `PpoAgent` would consume it.
    pub ppo: PpoTrainingConfig,

    /// Number of policy-phase iterations between auxiliary phases.
    ///
    /// After `n_iteration` policy phases, the auxiliary buffer is drained
    /// through `e_aux` epochs of auxiliary updates. `CleanRL` default: `32`.
    pub n_iteration: usize,

    /// Auxiliary epochs per auxiliary phase.
    ///
    /// `CleanRL` default: `6`.
    pub e_aux: usize,

    /// Behavioral-cloning / distillation coefficient on the KL term.
    ///
    /// Scales the `$KL(\pi_{old} \Vert \pi_{new})$` distillation loss added to the
    /// auxiliary-value loss on the policy network. `CleanRL` default: `1.0`.
    pub beta_clone: f32,

    /// Minibatch size used in the auxiliary phase.
    ///
    /// Not derived from `ppo.batch_size()` because the auxiliary buffer holds
    /// `n_iteration` rollouts, a much larger pool than one rollout.
    /// `CleanRL` default: `256`.
    pub aux_batch_size: usize,
}

impl Default for PpgConfig {
    fn default() -> Self {
        Self {
            ppo: PpoTrainingConfig::default(),
            n_iteration: 32,
            e_aux: 6,
            beta_clone: 1.0,
            aux_batch_size: 256,
        }
    }
}

impl PpgConfig {
    /// Transitions per rollout (delegates to the wrapped PPO config).
    #[must_use]
    pub fn batch_size(&self) -> usize {
        self.ppo.batch_size()
    }
}

impl Validate for PpgConfig {
    fn validate(&self) -> Result<(), ConfigError> {
        const C: &str = "PpgConfig";
        self.ppo.validate()?;
        config::nonzero(C, "n_iteration", self.n_iteration)?;
        config::nonzero(C, "e_aux", self.e_aux)?;
        config::in_range(
            C,
            "beta_clone",
            0.0,
            f64::INFINITY,
            f64::from(self.beta_clone),
        )?;
        config::nonzero(C, "aux_batch_size", self.aux_batch_size)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ppg_config_defaults_match_cleanrl() {
        let cfg = PpgConfig::default();
        assert_eq!(cfg.n_iteration, 32);
        assert_eq!(cfg.e_aux, 6);
        assert!((cfg.beta_clone - 1.0).abs() < 1e-6);
        assert_eq!(cfg.aux_batch_size, 256);
        assert_eq!(cfg.ppo.num_steps, 128);
    }

    #[test]
    fn test_ppg_config_batch_size_delegates() {
        let cfg = PpgConfig {
            ppo: PpoTrainingConfig {
                num_envs: 1,
                num_steps: 128,
                ..Default::default()
            },
            ..Default::default()
        };
        assert_eq!(cfg.batch_size(), 128);
    }

    #[test]
    fn test_ppg_config_default_is_valid() {
        assert!(PpgConfig::default().validate().is_ok());
    }

    #[test]
    fn test_ppg_config_rejects_zero_e_aux() {
        let err = PpgConfig {
            e_aux: 0,
            ..Default::default()
        }
        .validate()
        .unwrap_err();
        assert_eq!(err.field, "e_aux");
    }

    #[test]
    fn test_ppg_config_delegates_to_wrapped_ppo() {
        let err = PpgConfig {
            ppo: PpoTrainingConfig {
                num_envs: 2,
                ..Default::default()
            },
            ..Default::default()
        }
        .validate()
        .unwrap_err();
        assert_eq!(err.field, "num_envs");
    }
}
