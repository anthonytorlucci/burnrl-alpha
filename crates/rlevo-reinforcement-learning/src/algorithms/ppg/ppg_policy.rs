//! Auxiliary-head contract for Phasic Policy Gradient policy networks.
//!
//! In addition to the standard
//! [`PpoPolicy`](crate::algorithms::ppo::ppo_policy::PpoPolicy) surface (policy-phase sampling
//! and log-prob evaluation), PPG requires two extra forward passes during the
//! auxiliary phase:
//!
//! 1. `aux_value(obs) → V_aux(s)` — an auxiliary value head that shares the
//!    policy network's trunk, trained against the same target returns as the
//!    main value network.
//! 2. `logits(obs) → logits(s)` — access to the raw pre-softmax logits so the
//!    auxiliary phase can compute `$KL(\pi_{old} \Vert \pi_{new})$` for distillation.
//!
//! # Scope
//!
//! v1 of PPG is discrete-only: we expose logits directly and compute the KL
//! via `$\sum \text{p\_old} \cdot (\log \text{p\_old} - \log \text{p\_new})$`. A continuous analogue (exposing
//! Gaussian distribution parameters) is a follow-up once a Gaussian PPG head
//! drives a second concrete consumer — matching the "cross-algo abstraction
//! waits until SAC/PPG drive a concrete second consumer" pattern noted in
//! [`ppo_policy`](crate::algorithms::ppo::ppo_policy).

use burn::tensor::Tensor;

/// Auxiliary-phase contract for PPG policy networks.
///
/// Implemented by any policy network used with
/// [`PpgAgent`](crate::algorithms::ppg::ppg_agent::PpgAgent). The network is
/// expected to also implement
/// [`PpoPolicy`](crate::algorithms::ppo::ppo_policy::PpoPolicy) (enforced by
/// the trait bounds on
/// [`PpgAgent`](crate::algorithms::ppg::ppg_agent::PpgAgent)) so the policy
/// phase runs unchanged.
///
/// The `BOR` const generic is the batched observation tensor rank
/// (`BOR = O::SHAPE.len() + 1`).
///
/// # Invariants
///
/// - [`aux_value`](Self::aux_value) must return shape `[obs.dims()[0]]`.
/// - [`logits`](Self::logits) must return shape `[obs.dims()[0], num_actions]`
///   with finite entries for finite observations — PPG captures a frozen
///   `old_logits` snapshot across the entire auxiliary buffer for `e_aux`
///   epochs, so a single non-finite row poisons the whole KL distillation
///   target.
/// - [`aux_value_and_logits`](Self::aux_value_and_logits) must return values
///   matching `aux_value` and `logits` on the same input.
///
/// # Examples
///
/// ```rust
/// use burn::tensor::{Device, Tensor};
/// use rlevo_reinforcement_learning::algorithms::ppg::policies::PpgCategoricalPolicyHeadConfig;
/// use rlevo_reinforcement_learning::algorithms::ppg::ppg_policy::PpgAuxValueHead;
///
/// fn aux_forward<P: PpgAuxValueHead<2>>(head: &P, obs: Tensor<2>) -> (Tensor<1>, Tensor<2>) {
///     head.aux_value_and_logits(obs)
/// }
///
/// let device = Device::flex();
/// let head = PpgCategoricalPolicyHeadConfig {
///     obs_dim: 4,
///     hidden: 8,
///     num_actions: 2,
/// }
/// .try_init(&device)
/// .unwrap();
/// let (aux_v, logits) = aux_forward(&head, Tensor::zeros([3, 4], &device));
/// assert_eq!(aux_v.dims(), [3]);
/// assert_eq!(logits.dims(), [3, 2]);
/// ```
pub trait PpgAuxValueHead<const BOR: usize>: burn::module::Module + Send + Sync {
    /// Auxiliary value prediction, shape `(batch,)`.
    ///
    /// Trained in the auxiliary phase against the same target returns as the
    /// main value network. Unused during the policy phase.
    fn aux_value(&self, obs: Tensor<BOR>) -> Tensor<1>;

    /// Raw policy logits, shape `(batch_size, num_actions)`.
    ///
    /// Exposed so the auxiliary phase can compute
    /// `$KL(\pi_{old} \Vert \pi_{new}) = \sum \text{softmax}(\text{old\_logits}) \cdot (\text{log\_softmax}(\text{old\_logits}) - \text{log\_softmax}(\text{new\_logits}))$`
    /// for distillation. Returning logits (rather than pre-computed
    /// log-probs) keeps the KL kernel decoupled from how the network
    /// internally parameterises its distribution.
    fn logits(&self, obs: Tensor<BOR>) -> Tensor<2>;

    /// Auxiliary value prediction and raw policy logits in one forward pass.
    ///
    /// Returns `(aux_value, logits)` with shapes
    /// `((batch_size,), (batch_size, num_actions))`. Networks whose auxiliary
    /// value head and policy logits share a trunk should override this to run
    /// the trunk once per auxiliary minibatch instead of twice.
    ///
    /// The default implementation delegates to [`aux_value`](Self::aux_value)
    /// and [`logits`](Self::logits).
    fn aux_value_and_logits(&self, obs: Tensor<BOR>) -> (Tensor<1>, Tensor<2>) {
        (self.aux_value(obs.clone()), self.logits(obs))
    }
}

#[cfg(test)]
mod tests {
    use burn::module::Module;
    use burn::tensor::{Device, Tensor, TensorData};

    use super::PpgAuxValueHead;

    #[derive(Module, Debug)]
    struct TestDefaultAuxHead;

    impl PpgAuxValueHead<2> for TestDefaultAuxHead {
        fn aux_value(&self, obs: Tensor<2>) -> Tensor<1> {
            obs.sum_dim(1).squeeze_dim::<1>(1)
        }

        fn logits(&self, obs: Tensor<2>) -> Tensor<2> {
            obs * 2.0
        }
    }

    #[test]
    fn test_ppg_policy_default_aux_value_and_logits_delegates_to_separate_methods() {
        let device = Device::flex();
        let obs: Tensor<2> = Tensor::from_data(
            TensorData::new(vec![1.0_f32, 2.0, -3.0, 4.0], vec![2, 2]),
            &device,
        );
        let head = TestDefaultAuxHead;

        let (aux, logits) = head.aux_value_and_logits(obs.clone());
        let expected_aux = head
            .aux_value(obs.clone())
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32 aux");
        let actual_aux = aux
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32 aux");
        assert_eq!(
            actual_aux, expected_aux,
            "default aux_value_and_logits must match aux_value"
        );

        let expected_logits = head
            .logits(obs)
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32 logits");
        let actual_logits = logits
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32 logits");
        assert_eq!(
            actual_logits, expected_logits,
            "default aux_value_and_logits must match logits"
        );
    }
}
