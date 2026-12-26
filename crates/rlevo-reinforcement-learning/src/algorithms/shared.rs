//! Shared infrastructure for the algorithm implementations in this module.
//!
//! Hosts [`Slot`], the network-ownership newtype every agent uses to hold a
//! trainable network across a Burn optimizer step (public, re-exported as
//! `crate::algorithms::Slot`, and documented on the type itself);
//! [`clamp_preserving_nan`], the backend-independent clamp used wherever a
//! `NaN` must stay observable; [`FiniteLossGuard`], the non-finite-loss
//! skip-and-warn guard every learn step consults before `backward()` (ADR
//! 0056); [`FiniteRewardGuard`], the non-finite-reward drop-and-warn guard
//! every off-policy `remember` consults before pushing into the replay buffer
//! (ADR 0065); [`FiniteObsGuard`], its observation-side counterpart, which
//! drops and counts at `remember` and detects and reports at `act` (ADR 0067);
//! and the three pieces every default network is built from
//! ([`hidden_layers`], [`run_hidden`], [`flatten_batch`]); and
//! [`upload_rows`], the one place an agent lays out a batch of observations. [`rl_counter`]
//! names each counter an agent reports through `Agent::emit_metrics`.

use std::sync::atomic::{AtomicU64, Ordering};

use burn::module::Module;
use burn::nn::{Linear, LinearConfig};
use burn::optim::{GradientsParams, LearningRate, ModuleOptimizer};
use burn::tensor::{Device, Tensor, TensorData};

use rlevo_core::action::BoundedAction;
use rlevo_core::base::{HostRow, Observation};
use rlevo_core::config::{self, ConfigError};
use rlevo_core::fitness::Metric;

use crate::replay::{ImportanceExponent, SampledBatch};

/// Panic message for a read against a poisoned slot.
///
/// Deliberately names the *cause* (a panic inside the optimizer step, the one
/// irreducible window — see [`Slot`]) and the *remedy* (rebuild the
/// agent), rather than naming a method. Agents disagree on what their learn
/// step is called (`learn_step` for the DQN family, `update` for PPO/PPG), so a
/// method name here would be wrong for half the crate.
const POISONED: &str = "network slot is empty: the agent was poisoned by a panic inside an earlier \
                        optimizer step and cannot recover (the module was moved into `step` and \
                        lost during unwinding); rebuild the agent from a fresh network";

/// Owns a trainable network across a Burn optimizer step.
///
/// `Slot` is a newtype over `Option<M>` whose entire purpose is to make the
/// wide "module is temporarily nowhere" window **unrepresentable**. The module
/// is `None` only for the duration of the [`ModuleOptimizer::step`] call inside
/// [`step_with`](Self::step_with); at every point a caller can observe, it is
/// `Some`.
///
/// The type is never empty at birth — there is no `Default` and no dangling
/// constructor. A `Slot` is [`new`](Self::new)'d from a module and stays
/// populated unless [`step_with`](Self::step_with) panics.
///
/// Every agent in this crate holds its trainable networks in `Slot`s. The type
/// is public so that an agent implemented outside the crate can hold its
/// networks the same way.
///
/// # Why a `Slot` exists
///
/// Burn's [`ModuleOptimizer::step`] consumes the module **by value** and returns the
/// updated module:
///
/// ```text
/// fn step(&mut self, lr: LearningRate, module: M, grads: GradientsParams) -> M;
/// ```
///
/// An agent that owns its network in a plain field therefore cannot call
/// `step` through `&mut self` — the module must first be moved out. The
/// obvious idiom is to store the network as `Option<M>` and `take()` it for the
/// duration of an entire learn step, as this crate's agents once did:
///
/// ```text
/// let net = self.net.take().expect("...");   // field is now None
/// let loss = net.forward(batch);             // ← any panic here
/// let grads = loss.backward();               // ← or here
/// let grads = GradientsParams::from_grads(grads, &net);
/// self.net = Some(self.optimizer.step(lr, net, grads));
/// ```
///
/// Every line between the `take()` and the write-back is a window in which a
/// panic leaves the field permanently `None`, bricking the agent: every later
/// `act` / `learn_step` hits the `expect` and panics again, with a message
/// pointing at the *wrong* method. `Slot` closes that window by construction —
/// the module is only ever out of the field for the duration of the `step`
/// call itself, inside [`step_with`](Self::step_with), which nothing else can
/// widen.
///
/// # The residual window is irreducible — do not try to close it
///
/// A panic *inside* [`ModuleOptimizer::step`] still poisons the slot, and this is
/// accepted by design. It cannot be fixed, only paid for:
///
/// - **An RAII drop guard cannot help.** A guard restores a value it still
///   holds. Once `module` has been moved into `step`, this code no longer owns
///   it — there is nothing left to restore. The value is in `step`'s frame and
///   is dropped during unwinding.
/// - **`catch_unwind` cannot help either.** Catching the unwind tells us the
///   step failed; it does not hand the moved-in module back. `step` returns `M`
///   only on the success path.
/// - **The only real fix is a clone**, i.e. keeping a spare copy of the weights
///   to restore from. That is a full copy of every parameter tensor on *every*
///   step of the hot training loop, to defend against a panic that only occurs
///   on an already-fatal bug (shape mismatch, device OOM, NaN assertion). The
///   cost is rejected.
///
/// So the contract is: do all fallible work — `forward`, loss, `backward`,
/// [`GradientsParams::from_grads`] — on a borrow from [`get`](Self::get)
/// *before* calling [`step_with`](Self::step_with), and accept that a panic in
/// `step` itself is terminal for the agent that owns the slot. A poisoned slot
/// cannot be repaired; the owning agent must be rebuilt from a fresh network.
///
/// Post-step reads, such as refreshing a target network with
/// `net.get().valid()`, go through [`get`](Self::get) too.
///
/// # Panics
///
/// [`get`](Self::get) and [`step_with`](Self::step_with) panic on a poisoned
/// slot, i.e. one whose module was lost to a panic inside an earlier
/// [`ModuleOptimizer::step`]. Check [`is_poisoned`](Self::is_poisoned) to detect that
/// state without unwinding.
///
/// # There is deliberately no closure-taking variant
///
/// An `update_with(f: impl FnOnce(M) -> M)` would be the "flexible" API, and it
/// would reintroduce exactly the bug this type exists to prevent: a caller
/// could put the forward pass, the loss, and `backward` back *inside* the
/// closure — i.e. back inside the window where the module is out of the slot —
/// and every panic in that region would poison the agent again. The absence of
/// the closure is the design. Keep [`step_with`](Self::step_with) closure-free.
///
/// # Invariants
///
/// - `Slot` is `Some` immediately after [`new`](Self::new).
/// - `Slot` is `Some` after a [`step_with`](Self::step_with) that returns
///   normally.
/// - `Slot` is `None` (poisoned, permanently) only if
///   [`step_with`](Self::step_with) unwound. The section on the residual
///   window above explains why this case is irreducible.
pub struct Slot<M>(Option<M>);

/// The importance-sampling exponent (`$\beta$`) the off-policy agents pass to
/// [`ReplayStrategy::sample`].
///
/// Every agent draws from a [`UniformReplay`], which emits no IS weights and therefore ignores
/// `$\beta$` entirely (ADR 0050 §3). The value is [`ImportanceExponent::ONE`] — the fully-annealed,
/// no-correction end of Schaul's schedule — so that it stays correct as a fallback rather than
/// merely inert. When prioritized replay is wired in (ADR 0050 step 4) the agents that adopt it
/// replace this constant with `beta(self.step)` off their own config schedule; the ones that keep
/// uniform replay keep this.
///
/// The type is [`ImportanceExponent`], not `f32`: `$\beta$` is `finite && [0, 1]` by construction
/// so that a bad value cannot reach `powf` and poison a batch's importance weights (ADR 0051 §3).
///
/// [`ReplayStrategy::sample`]: crate::replay::ReplayStrategy::sample
/// [`UniformReplay`]: crate::replay::UniformReplay
/// [`ImportanceExponent`]: crate::replay::ImportanceExponent
/// [`ImportanceExponent::ONE`]: crate::replay::ImportanceExponent::ONE
pub(crate) const UNIFORM_REPLAY_BETA: ImportanceExponent = ImportanceExponent::ONE;

/// One counter an agent reports through
/// [`Agent::emit_metrics`](rlevo_core::agent::Agent::emit_metrics), named
/// `rl/` and `name`.
///
/// `rl/` is the reinforcement-learning agents' namespace, as `ea/` is the
/// evolutionary loops': one prefix for all eight agents, so a counter that
/// means the same thing in two agents has the same name in both reports. It
/// is not `agent/`, which the harness keeps for the names it re-homes.
pub(crate) fn rl_counter(name: &str, count: u64) -> Metric {
    Metric::Counter {
        name: format!("rl/{name}"),
        count,
    }
}

/// Asserts that `A`'s action bounds satisfy the whole [`BoundedAction`]
/// contract: `low().len() == high().len() == COMPONENTS`, and
/// `low()[i] < high()[i]` for every component.
///
/// [`BoundedAction::low`] and [`BoundedAction::high`] return `&'static [f32]`,
/// which cannot encode its own length, so neither half of that contract is a
/// compile-time guarantee — both are obligations on the implementor
/// (ADR 0053 §4). The three continuous-control agents index those slices per
/// component on every `act`, so a short slice would surface as an
/// out-of-bounds panic mid-episode, pointing at the agent rather than at the
/// offending impl.
///
/// The **ordering** half fails more quietly still. Both DDPG's and SAC's
/// warm-up samplers build `self.low[i]..=self.high[i]` and hand it to
/// [`Rng::random_range`](rand::Rng::random_range), which panics on an empty
/// range — but only for `low > high`; an *equal* pair yields a degenerate
/// action space that samples one value forever and never reports anything.
/// The per-component `clamp` on the policy path is worse: `f32::clamp` panics
/// on `min > max`, again mid-episode and again naming the agent. Checking here
/// means a nonconforming impl is rejected at agent-build time, by a message
/// that names the component.
///
/// # Panics
///
/// Panics if `A::low().len()` or `A::high().len()` differs from
/// `A::COMPONENTS`, or if `A::low()[i] >= A::high()[i]` for any component `i`.
pub(crate) fn assert_bounds_match_components<A: BoundedAction>() {
    assert_eq!(
        A::low().len(),
        A::COMPONENTS,
        "BoundedAction contract violated: low() has {} elements but COMPONENTS is {}",
        A::low().len(),
        A::COMPONENTS,
    );
    assert_eq!(
        A::high().len(),
        A::COMPONENTS,
        "BoundedAction contract violated: high() has {} elements but COMPONENTS is {}",
        A::high().len(),
        A::COMPONENTS,
    );
    for (i, (low, high)) in A::low().iter().zip(A::high()).enumerate() {
        assert!(
            low < high,
            "BoundedAction contract violated: component {i} has low() = {low} but \
             high() = {high}; every component needs low < high",
        );
    }
}

/// Builds the `[1, COMPONENTS]` per-component lower/upper bound tensors used
/// by the DDPG and TD3 target-action clip.
///
/// TD3 Eq. 14 (Fujimoto et al. 2018) clips the target action against the
/// `Box(low, high)` **vectors**, one limit per component. Burn's `clamp`
/// family takes a scalar and cannot express that, so the clip goes through
/// `max_pair`/`min_pair`, which need a tensor operand broadcastable to the
/// `[batch, COMPONENTS]` action tensor. Leading dim `1` broadcasts across
/// the batch.
///
/// Built once per agent, at construction: the bounds are `&'static` (ADR 0053
/// §2) and the device is already in hand, so nothing here belongs on the
/// per-`learn_step` path.
pub(crate) fn action_bound_tensors<A>(device: &Device) -> (Tensor<2>, Tensor<2>)
where
    A: BoundedAction,
{
    let shape = [1, A::COMPONENTS];
    let low = Tensor::from_data(TensorData::new(A::low().to_vec(), shape), device);
    let high = Tensor::from_data(TensorData::new(A::high().to_vec(), shape), device);
    (low, high)
}

/// Maximum continuous action width buffered on the stack in [`with_action_buf`].
const INLINE_ACTION_BUF_CAP: usize = 8;

/// Calls `f` with a zeroed `&mut [f32]` of length `len`, using a stack array
/// when `len <= INLINE_ACTION_BUF_CAP` and falling back to a `Vec<f32>` for
/// wider continuous action spaces.
///
/// Continuous agents call this on `select` / `act_with` to avoid a per-step
/// heap allocation without needing `generic_const_exprs` on `A::COMPONENTS`
/// (ADR 0100).
pub(crate) fn with_action_buf<R>(len: usize, f: impl FnOnce(&mut [f32]) -> R) -> R {
    if len <= INLINE_ACTION_BUF_CAP {
        let mut buf = [0.0_f32; INLINE_ACTION_BUF_CAP];
        f(&mut buf[..len])
    } else {
        let mut buf = vec![0.0_f32; len];
        f(&mut buf)
    }
}

/// Clips a batch of actions to `[low, high]` **per component**.
///
/// This is TD3 Eq. 14's outer clip, shared by DDPG's target path (which is the
/// same clip without the smoothing noise). `low` and `high` come from
/// [`action_bound_tensors`] and are shaped `[1, COMPONENTS]`, so they
/// broadcast across the batch dimension of `actions`.
///
/// Burn 0.21's `clamp` / `clamp_min` / `clamp_max` take a scalar
/// `E: ElementConversion` and cannot express one limit per component, so this
/// is `max_pair` followed by `min_pair` — two broadcast elementwise ops rather
/// than one fused scalar clamp, over the same `[batch, COMPONENTS]` data.
pub(crate) fn clip_to_action_bounds(
    actions: Tensor<2>,
    low: Tensor<2>,
    high: Tensor<2>,
) -> Tensor<2> {
    actions.max_pair(low).min_pair(high)
}

/// Reduces a per-sample `[batch]` loss to a scalar, first scaling each sample by
/// its importance-sampling weight when the batch carries any.
///
/// This is where Schaul Algorithm 1 line 13's `$w_j \cdot \delta_j$` enters an autodiff
/// framework: multiplying the per-sample **loss** by `$w_j$` before reduction
/// scales that sample's gradient contribution by `$w_j$`, exactly as the paper
/// scales the per-sample update. The weight touches only the loss — never the
/// TD-target computation and never `$\delta$` itself (ADR 0050 §10, §14).
///
/// - **Uniform replay** emits [`SampledBatch::weights`] of `None`, so this is a
///   plain `.mean()` — **bit-identical** to the pre-PER reduction, which is what
///   keeps the uniform path a behavioural no-op.
/// - **Prioritized replay** emits max-normalized weights in `(0, 1]`; a weight of
///   `0` (unreachable under Schaul's construction, but well-defined here) zeroes
///   that sample's contribution to both loss and gradient.
///
/// The largest weight in a prioritized batch is exactly `1.0`, so a batch drawn
/// with `$\beta = 0$` (all weights `1.0`) also reduces to a plain mean.
pub(crate) fn reduce_weighted_loss(
    per_sample: Tensor<1>,
    batch: &SampledBatch,
    device: &Device,
) -> Tensor<1> {
    match batch.weights() {
        None => per_sample.mean(),
        Some(weights) => {
            let n = weights.len();
            let w: Tensor<1> =
                Tensor::from_data(TensorData::new(weights.to_vec(), vec![n]), device);
            (per_sample * w).mean()
        }
    }
}

// ---------------------------------------------------------------------------
// The default networks' hidden layers
// ---------------------------------------------------------------------------

/// Builds a default network's hidden layers: one [`Linear`] per width, in
/// order, starting from `input` features. Returns the layers and the width
/// the network's head reads (`input` when `widths` is empty).
///
/// Each layer is `LinearConfig::new(in, out).init(device)`, built first to
/// last and before the head, so the device's RNG is drawn layer by layer.
/// A hand-written network built the same way from the same seed has the same
/// parameters, bit for bit.
pub(crate) fn hidden_layers(
    input: usize,
    widths: &[usize],
    device: &Device,
) -> (Vec<Linear>, usize) {
    let mut layers = Vec::with_capacity(widths.len());
    let mut width = input;
    for &next in widths {
        layers.push(LinearConfig::new(width, next).init(device));
        width = next;
    }
    (layers, width)
}

/// Runs `x` through `layers`, applying `activation` after each one.
pub(crate) fn run_hidden(
    layers: &[Linear],
    x: Tensor<2>,
    activation: fn(Tensor<2>) -> Tensor<2>,
) -> Tensor<2> {
    layers
        .iter()
        .fold(x, |x, layer| activation(layer.forward(x)))
}

/// The number of `f32` values one row of `O` stages: the product of
/// [`Observation::SHAPE`].
pub(crate) fn row_len<O: Observation>() -> usize {
    O::SHAPE.iter().product()
}

/// States, at build time, that a model taking rank-`BOR` input suits `O`:
/// `BOR` is the observation's rank plus the batch axis (ADR 0101).
///
/// Evaluated when the calling function is instantiated, so a mismatch fails
/// `cargo build` and `cargo test`, naming the instantiation; `cargo check`
/// does not instantiate and does not report it.
pub(crate) fn assert_batch_rank<O: Observation, const BOR: usize>() {
    const {
        assert!(
            O::SHAPE.len() + 1 == BOR,
            "the model's input rank must be the observation's rank plus one"
        );
    }
}

/// Uploads `n` staged rows of `O` as one `[n, ..O::SHAPE]` tensor of rank
/// `BOR` on `device`.
///
/// The one place an agent lays out a batch of observations (ADR 0028
/// Decision 2, restored by ADR 0101). `buf` holds the rows as
/// [`HostRow::write_host_row`] pushed them, `n * row_len::<O>()` values.
pub(crate) fn upload_rows<O: Observation, const BOR: usize>(
    buf: Vec<f32>,
    n: usize,
    device: &Device,
) -> Tensor<BOR> {
    assert_batch_rank::<O, BOR>();
    debug_assert_eq!(buf.len(), n * row_len::<O>());
    let mut shape = [0_usize; BOR];
    shape[0] = n;
    shape[1..].copy_from_slice(O::SHAPE);
    Tensor::from_data(TensorData::new(buf, shape), device)
}

/// Stages one observation and uploads it as a batch of one, `[1, ..O::SHAPE]`.
///
/// The act and value paths' entry to [`upload_rows`].
pub(crate) fn upload_one<O: HostRow, const BOR: usize>(obs: &O, device: &Device) -> Tensor<BOR> {
    let mut buf: Vec<f32> = Vec::with_capacity(row_len::<O>());
    obs.write_host_row(&mut buf);
    upload_rows::<O, BOR>(buf, 1, device)
}

/// Flattens a batch of observations of rank `BOR` to `(batch, features)`.
///
/// The identity at `BOR = 2`. A rank below 2 has no feature axis, and is a
/// compile error where the network is used at that rank.
pub(crate) fn flatten_batch<const BOR: usize>(observations: Tensor<BOR>) -> Tensor<2> {
    const {
        assert!(
            BOR >= 2,
            "a batch of observations has a batch axis and at least one feature axis"
        );
    }
    observations.flatten(1, BOR - 1)
}

/// Rejects a zero width in a default network's `hidden` list.
///
/// # Errors
///
/// Returns [`config::ConstraintKind::Zero`] on field `hidden` for the first
/// zero width.
pub(crate) fn nonzero_widths(
    config_name: &'static str,
    widths: &[usize],
) -> Result<(), ConfigError> {
    widths
        .iter()
        .try_for_each(|&width| config::nonzero(config_name, "hidden", width))
}

// ---------------------------------------------------------------------------
// Parameter checksum — the target-network observation seam (ADR 0058)
// ---------------------------------------------------------------------------

/// Sums every float parameter of `module` into one `f64`.
///
/// # Why this exists
///
/// Until ADR 0058 there was **no way to read a target network's weights**, and
/// that is precisely how the two-schedule defect survived its own test suite:
/// the tests could observe that `learn_step` returned, not what it did to the
/// target. This is the missing observation seam, in its smallest useful form.
///
/// # Why a plain sum is enough
///
/// Polyak averaging is *linear* in each parameter, so the sum is exact under it: if `$t$` and `$a$`
/// are the target's and active network's checksums before an update, the checksum after
/// `$\text{target} \leftarrow (1 - \tau) \cdot \text{target} + \tau \cdot \text{active}$` is
/// `$(1 - \tau) \cdot t + \tau \cdot a$`, up to `f32` rounding. A caller can therefore assert not
/// merely *that* the target moved but that it moved by exactly `$\tau$` of the gap — the property a
/// cadence test needs. It cannot distinguish two different weight vectors with equal sums, so a
/// caller asserting "unchanged" should first assert that the live and target checksums genuinely
/// differ, or the assertion is vacuous.
///
/// # Not a test for "did it move"
///
/// Equal sums are not rare after one optimizer step. Adam's first step moves every parameter by
/// about the learning rate, up or down by the sign of its gradient, so the sum moves by the
/// learning rate times the difference between the two counts. When the counts are equal the sum
/// does not move: measured on a 30-parameter network, 50 of 3000 freshly initialised agents left
/// this checksum bit-identical across a step that changed all 30 parameters. To assert that a
/// network changed, or did not, compare [`param_values`].
///
/// Int and bool parameters are not visited: `polyak_update` blends floats only,
/// so anything else is invariant under the operation being observed.
///
/// # Visibility
///
/// `#[cfg(test)] pub(crate)` — this is instrumentation, not API. It is reachable
/// only from this crate's own unit tests. Making it public would commit the
/// crate to a checksum's stability across backends and dtypes, which nothing
/// outside a test needs.
#[cfg(test)]
pub(crate) fn param_checksum<M: burn::module::Module>(module: &M) -> f64 {
    use burn::module::{ModuleVisitor, Param};

    struct Summer {
        total: f64,
    }

    impl ModuleVisitor for Summer {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            self.total += f64::from(param.val().sum().into_scalar::<f32>());
        }
    }

    let mut summer = Summer { total: 0.0 };
    module.visit(&mut summer);
    summer.total
}

/// Every float parameter of `module`, flattened in visit order.
///
/// Two reads compare equal exactly when no parameter changed, which is what a
/// test of "this step moved the network" or "this step left it alone" needs.
/// [`param_checksum`] cannot say either: changes that cancel leave a sum where
/// it was. `#[cfg(test)] pub(crate)` for the reason [`param_checksum`] is.
#[cfg(test)]
pub(crate) fn param_values<M: burn::module::Module>(module: &M) -> Vec<f32> {
    use burn::module::{ModuleVisitor, Param};

    struct Values(Vec<f32>);

    impl ModuleVisitor for Values {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            let values = param
                .val()
                .into_data()
                .convert::<f32>()
                .try_into_vec::<f32>()
                .expect("a float parameter reads as f32");
            self.0.extend(values);
        }
    }

    let mut values = Values(Vec::new());
    module.visit(&mut values);
    values.0
}

/// Whether `module` has a float parameter and every one is plain: on a device
/// without autodiff, not requiring a gradient, and untracked.
///
/// Autodiff is device state in Burn 0.22, so no type keeps a target network
/// off the graph; each agent's target-path test asserts it with this, paired
/// with [`params_train`] on the trained network so the assertion is not
/// vacuous. `#[cfg(test)] pub(crate)` for the reason [`param_checksum`] is.
#[cfg(test)]
pub(crate) fn params_are_plain<M: burn::module::Module>(module: &M) -> bool {
    param_modes(module).0
}

/// Whether `module` has a float parameter and every one is on an autodiff
/// device and requires a gradient: a network the agent trains.
#[cfg(test)]
pub(crate) fn params_train<M: burn::module::Module>(module: &M) -> bool {
    param_modes(module).1
}

/// `(every parameter plain, every parameter training)`, both `false` for a
/// module with no float parameter, so neither check passes vacuously.
#[cfg(test)]
fn param_modes<M: burn::module::Module>(module: &M) -> (bool, bool) {
    use burn::module::{ModuleVisitor, Param};

    struct Modes {
        plain: bool,
        train: bool,
        seen: usize,
    }

    impl ModuleVisitor for Modes {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            let value = param.val();
            let autodiff = value.device().is_autodiff();
            self.plain &= !autodiff && !param.is_require_grad() && !value.is_tracked();
            self.train &= autodiff && param.is_require_grad();
            self.seen += 1;
        }
    }

    let mut modes = Modes {
        plain: true,
        train: true,
        seen: 0,
    };
    module.visit(&mut modes);
    let any = modes.seen > 0;
    (any && modes.plain, any && modes.train)
}

// A network's `Debug` would dump every parameter tensor, so report the slot's
// state and the module's type instead. This also keeps `Slot<M>: Debug` free of
// an `M: Debug` bound, mirroring the hand-written `DqnAgent` impl's summary
// style.
impl<M> std::fmt::Debug for Slot<M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Slot")
            .field("module", &std::any::type_name::<M>())
            .field("poisoned", &self.is_poisoned())
            .finish()
    }
}

impl<M> Slot<M> {
    /// Wraps `module`, producing a populated (never poisoned) slot.
    ///
    /// # Arguments
    ///
    /// - `module` — the network this slot takes ownership of.
    ///
    /// # Returns
    ///
    /// A `Slot` for which [`is_poisoned`](Self::is_poisoned) is `false`.
    #[must_use]
    pub fn new(module: M) -> Self {
        Self(Some(module))
    }

    /// Borrows the network.
    ///
    /// This is the single read path for a `Slot`, and the only read-side
    /// `expect` in the crate. Use it for the forward pass, for
    /// [`GradientsParams::from_grads`], and for post-step reads such as
    /// `slot.get().valid()` — an owned module is never needed on the read side,
    /// because every consumer of the trained network (`Module::valid`,
    /// `forward`, [`polyak_update`](crate::utils::polyak_update)) takes `&self`.
    ///
    /// # Returns
    ///
    /// A shared reference to the owned network.
    ///
    /// # Panics
    ///
    /// Panics if the slot is poisoned — i.e. a previous
    /// [`step_with`](Self::step_with) unwound and the module was lost inside
    /// [`ModuleOptimizer::step`]. The agent cannot be recovered and must be rebuilt;
    /// the [`Slot`] docs explain why. Check [`is_poisoned`](Self::is_poisoned)
    /// first if a caller needs to handle this without unwinding.
    #[must_use]
    pub fn get(&self) -> &M {
        self.0.as_ref().expect(POISONED)
    }

    /// Reports whether the network was lost to a panic inside a previous
    /// optimizer step.
    ///
    /// # Returns
    ///
    /// `true` if the slot is empty, in which case [`get`](Self::get) and
    /// [`step_with`](Self::step_with) will panic and the owning agent must be
    /// rebuilt. `false` in every other case.
    #[must_use]
    pub fn is_poisoned(&self) -> bool {
        self.0.is_none()
    }

    /// Applies one optimizer step to the owned network, in place.
    ///
    /// Moves the module out, hands it to [`ModuleOptimizer::step`] (which consumes
    /// it), and writes the returned module back. This method is intentionally
    /// closure-free: the module is out of the slot for this call and nothing
    /// else, so no caller can widen the poison window — see the type-level docs.
    ///
    /// All fallible preparation (`forward`, `backward`,
    /// [`GradientsParams::from_grads`]) must already have happened against
    /// [`get`](Self::get) before this is called.
    ///
    /// # Arguments
    ///
    /// - `opt` — the optimizer paired with this network.
    /// - `lr` — learning rate for this step.
    /// - `grads` — gradients, already reduced to per-parameter form by
    ///   [`GradientsParams::from_grads`].
    ///
    /// # Panics
    ///
    /// Panics if the slot is already poisoned (see [`get`](Self::get)).
    ///
    /// Additionally, if [`ModuleOptimizer::step`] itself panics, the slot is left
    /// poisoned: the module was already moved into `step` and is dropped during
    /// unwinding, so there is nothing left to restore. This residual window is
    /// accepted by design and is not fixable with a drop guard or
    /// `catch_unwind` — read the [`Slot`] docs before proposing either.
    pub fn step_with(&mut self, opt: &mut ModuleOptimizer, lr: LearningRate, grads: GradientsParams)
    where
        M: Module,
    {
        let module = self.0.take().expect(POISONED);
        self.0 = Some(opt.step(lr, module, grads));
    }
}

// ---------------------------------------------------------------------------
// Numerics — the NaN-preserving clamp
// ---------------------------------------------------------------------------

/// Clamps `t` into `[lo, hi]` **without** rescuing `NaN`, on every backend.
///
/// # Why this exists
///
/// [`Tensor::clamp`]'s behaviour on `NaN` is **undocumented**, and it has
/// differed between backends without a word:
///
/// - `burn-flex` (the host backend the whole test suite runs on) lowers it to
///   [`f32::clamp`], which **propagates** `NaN`.
/// - On burn 0.21, `burn-cubecl`/wgpu lowered it to the WGSL `clamp` builtin,
///   which naga emits as Metal's `fmin(fmax(…))`. Both are "return the other
///   operand on `NaN`" functions, so the composition **rescued** `NaN` to `lo`.
///   Measured on an Apple M2 Pro (macOS 26.5.2, Metal 4; burn 0.21, cubecl
///   0.10, wgpu 29): `clamp(NaN, -10, 10)` was `NaN` on Flex and `-10.0` on
///   Metal.
/// - On burn 0.22, `burn-cubecl` lowers it to cubecl's `clamp_nan`, which the
///   WGSL compiler expands into `min`/`max` guarded by an `is_nan` select, so
///   it propagates `NaN` like Flex. Measured on the same machine (burn 0.22.1,
///   cubecl 0.11.3, wgpu 30): `NaN` on both.
///
/// Vulkan, CUDA and the `cubecl-cpp` paths are unmeasured, and nothing
/// documents the current behaviour, so this function keeps the property
/// rather than trusting each backend's lowering of the day.
///
/// A rescued `NaN` is worse than a propagated one. It turns a poisoned value
/// into an ordinary in-range number that no downstream finiteness guard —
/// [`FiniteLossGuard`], [`FiniteRewardGuard`] — can see, so the GPU path trains
/// on corrupted data while the host path fails loudly on the same input. That
/// is exactly the asymmetry measured in the C51 categorical projection: on
/// Metal a `NaN` reward produced a well-formed probability row summing to
/// exactly `1.0`, claiming certainty of the worst return.
///
/// This function restores one behaviour on both: clamp, then write the `NaN`s
/// back where the input had them.
///
/// # `is_nan`, not `is_finite` — deliberately
///
/// `$\pm\infty$` is **not** masked, because `clamp` already handles it correctly and identically on
/// both backends: it pins `+inf` to `hi` and `-inf` to `lo`. For the projection that is the
/// algorithm's intended semantics (an infinite reward genuinely means "a return of at least
/// `v_max`"), so masking on `is_finite` would regress a currently-correct path into an all-`NaN`
/// target. Only `NaN` — the value with no meaningful clamp — is preserved.
///
/// # The `is_nan` guarantee, and when to re-verify it
///
/// This is only sound because [`Tensor::is_nan`] itself survives the GPU
/// pipeline. It does: `cubecl-wgpu` does **not** lower it as `x != x` (which a
/// fast-math compiler is free to fold to `false`); it emits an integer
/// bit-pattern polyfill — reinterpret the bits, mask the sign bit, compare
/// against the infinity pattern (`0x7f80_0000` for `f32`). That form has no
/// floating-point comparison for a compiler to optimise away. On
/// `cubecl-wgpu` 0.10.0 it was confirmed both in the dumped shader and by
/// execution on the machine above; 0.11.3 keeps the same polyfill (its
/// `is_nan` compares the masked bits as unsigned integers), and
/// `clamp_preserving_nan_matches_flex_on_wgpu` runs it there in the GPU tier.
///
/// **Re-verify this if `cubecl-wgpu`'s `msl` or `spirv` features are ever
/// enabled.** Those paths go through `cubecl-cpp`, which emits Metal's native
/// `isnan` builtin and marks it `can_optimize() -> true` — i.e. it is
/// explicitly fast-math-vulnerable, and a build with fast math enabled may fold
/// it to a constant `false`. This function would then silently become a plain
/// `clamp` again.
///
/// # Arguments
///
/// - `t` — the tensor to clamp.
/// - `lo`, `hi` — inclusive clamp bounds, as for [`Tensor::clamp`].
///
/// # Returns
///
/// A tensor whose finite and infinite elements are clamped into `[lo, hi]`, and
/// whose `NaN` elements are still `NaN`.
///
/// # Examples
///
/// ```ignore
/// // On every backend: [-10.0, 10.0, NaN, 0.5]
/// let out = clamp_preserving_nan(input, -10.0, 10.0);
/// // input was [-1e9, 1e9, f32::NAN, 0.5]
/// ```
///
/// [`Tensor::clamp`]: burn::tensor::Tensor::clamp
/// [`Tensor::is_nan`]: burn::tensor::Tensor::is_nan
pub(crate) fn clamp_preserving_nan<const D: usize>(t: Tensor<D>, lo: f32, hi: f32) -> Tensor<D> {
    let nan = t.clone().is_nan();
    t.clamp(lo, hi).mask_fill(nan, f32::NAN)
}

/// Non-finite-loss skip-and-warn guard for one loss site of one agent
/// (ADR 0056).
///
/// Burn does not panic on `NaN` — it propagates it silently, folding a poisoned
/// loss into the weights on the next optimizer step while training keeps
/// reporting finite-looking metrics. Every agent already reads its loss scalar
/// host-side (`into_scalar().elem::<f32>()`) *before* `loss.backward()` for its
/// metrics, so a finiteness check on that `f32` costs no extra device→host
/// sync. [`check`](Self::check) rides that existing read: on a non-finite value
/// it tells the caller to skip both `backward()` and the optimizer step, so the
/// poison never reaches the parameters and the next minibatch can recover.
///
/// This generalizes the SAC-`$\alpha$` optimizer guard ([`sac_alpha`](super::sac::sac_alpha)) from
/// one hand-rolled optimizer to every agent's learn step. The canonical precedent outside RL is
/// `PyTorch` AMP's `GradScaler`, which skips `optimizer.step()` when the unscaled gradients contain
/// `inf`/`NaN` so the params stay uncorrupted, and continues.
///
/// # Why a decade schedule and not a one-shot latch
///
/// A skipped update is not a free self-healing hiccup: it is *lost throughput*,
/// and its **magnitude** is the operational fact an operator needs. "One `NaN`
/// in a 1M-step run" and "37% of updates were never applied" are entirely
/// different situations — the first is a blip, the second means the run's
/// nominal step budget bought a third less learning than it looks like it did.
/// A one-shot latch destroys exactly that distinction: it reports that the
/// failure mode exists and nothing about its rate, so the two cases produce
/// byte-identical logs.
///
/// So the warning escalates by decades — it fires at the 1st, 10th, 100th,
/// 1000th, … skip, carrying the running total. That bounds log volume at ~7
/// lines over any realistic run (a 10M-skip run emits 8) while making a
/// persistent source impossible to mistake for an isolated blip (ADR 0072 §1,
/// mirroring [`FiniteRewardGuard`]).
///
/// [`skipped`](Self::skipped) is the programmatic half of the same fact, and it
/// composes with the *attempt* counters ADR 0059 introduced for the target-update
/// cadence (`gradient_updates`, `critic_updates`): those count learn steps
/// entered, this counts the ones that were thrown away, so
/// `$\text{applied} = \text{attempts} - \text{skipped}$` is recoverable without parsing a log line.
///
/// One guard instance owns one loss site: each distinct failure mode keeps its
/// own counter and its own warning schedule, so one site firing cannot silence
/// or inflate another's diagnostic.
pub(crate) struct FiniteLossGuard {
    /// Running count of gradient updates skipped for a non-finite loss.
    skipped: u64,
    /// Next value of `skipped` at which a `warn!` is due: 1, 10, 100, 1000, ….
    /// Schedules the `warn!` only — never the skip.
    next_warn_at: u64,
    /// Static site label (e.g. `"ppo/policy_loss"`) used in the warning's
    /// structured `site` field and message.
    label: &'static str,
}

impl FiniteLossGuard {
    /// Creates a guard for the loss site named `label` (e.g.
    /// `"ppo/policy_loss"`), with its first warning due on the first skip.
    pub(crate) const fn new(label: &'static str) -> Self {
        Self {
            skipped: 0,
            next_warn_at: 1,
            label,
        }
    }

    /// Returns `true` if `loss` is finite — the caller proceeds to `backward()` and the optimizer
    /// step. Returns `false` if non-finite (NaN/`$\pm$`Inf) — the caller MUST skip both. Emits a
    /// `tracing::warn!` on the 1st, 10th, 100th, … skip.
    ///
    /// CRITICAL: the skip (returning `false`) fires on EVERY non-finite
    /// occurrence; only the `warn!` is scheduled. Never gate the return value
    /// on `next_warn_at` or on `skipped` — a run that emits NaN every step must
    /// be protected every step (ADR 0056 §3, reaffirmed by ADR 0072 §1, and the
    /// mixed-precision `GradScaler` precedent). Silencing the log is a cosmetic
    /// concern; folding one poisoned loss into the weights corrupts every
    /// subsequent step of the run.
    pub(crate) fn check(&mut self, loss: f32) -> bool {
        if loss.is_finite() {
            return true;
        }
        self.skipped += 1;
        if self.skipped >= self.next_warn_at {
            self.next_warn_at = self.next_warn_at.saturating_mul(10);
            tracing::warn!(
                loss = loss,
                skipped = self.skipped,
                site = self.label,
                "Non-finite loss ({loss}) at {} — the backward pass and \
                 optimizer step were SKIPPED to keep weights uncorrupted \
                 (Burn propagates NaN silently rather than panicking). This \
                 step's value is excluded from the reported mean. {} update(s) \
                 skipped so far; this warning repeats at 1, 10, 100, … skips. \
                 One isolated occurrence is usually harmless; a persistent \
                 source is almost always a diverging policy/critic, a bad \
                 learning rate, or a degenerate log/div (e.g. PPO ratio \
                 exp-overflow). Check loss magnitudes and lower the learning \
                 rate or rescale rewards if they grow without bound.",
                self.label,
                self.skipped,
            );
        }
        false
    }

    /// Number of gradient updates skipped so far at this loss site for a
    /// non-finite loss.
    ///
    /// Not test-gated: this is the per-site input the agents' public
    /// `skipped_*_updates` accessors read, and the term each agent contributes
    /// to the canonical `skipped_updates` metric (ADR 0072 §2, §3). A caller
    /// tuning a run needs a programmatic way to discover how much of its step
    /// budget never reached the weights, rather than having to scrape log
    /// output.
    pub(crate) const fn skipped(&self) -> u64 {
        self.skipped
    }
}

/// Non-finite-reward drop-and-warn guard for the `remember` ingestion site of
/// one off-policy agent (ADR 0065).
///
/// [`FiniteLossGuard`] keeps a `NaN` *loss* out of the weights, but it does
/// nothing about a `NaN` *reward*: an environment that emits one puts it in the
/// FIFO replay buffer, where it survives until capacity eviction. Every
/// minibatch that happens to resample that transition produces a non-finite
/// loss, which the loss guard then correctly skips — so the run silently loses
/// gradient updates for as long as the poisoned transition is resident. The
/// weights stay clean (that is ADR 0056's job); what is lost is throughput, and
/// what the loss guard cannot surface at all is the root cause: it sees a
/// poisoned *loss*, never the poisoned reward that produced it.
///
/// [`admit`](Self::admit) closes that at the ingestion boundary: `remember`
/// takes the reward as an `f32`, so this is the one chokepoint every
/// environment's reward passes through.
/// A non-finite value is **discarded, not stored** — the transition never enters
/// the buffer, so no later minibatch can be poisoned by it.
///
/// # Why a decade schedule and not a one-shot latch
///
/// Both guards use the same schedule: they fire at the 1st, 10th, 100th, 1000th,
/// … rejection, carrying the running total. (ADR 0072 brought
/// [`FiniteLossGuard`] onto this schedule; it originally latched its warning
/// once.) The shared reason is that the *rate* is the operational fact, not the
/// mere existence of the failure mode: "one `NaN` in a 1M-step run" and "37% of
/// events rejected" are entirely different situations, and a single latched
/// line renders them identically. The schedule bounds log volume at ~7 lines
/// over any realistic run (10M rejections emit 8) while making a persistent
/// source impossible to mistake for an isolated blip.
///
/// What still differs between the two is the *consequence*, and it is why this
/// guard exists on top of the loss guard. A skipped update is transient: the
/// offending minibatch is gone by the next step and the run can recover on its
/// own. A dropped transition concerns data that would otherwise have *persisted*
/// — a poisoned reward stays resident in the FIFO buffer, poisoning every
/// minibatch that resamples it until eviction, so rejecting it at ingestion
/// removes a recurring cost rather than a one-step one.
///
/// One guard instance owns one ingestion site, mirroring the one-guard-per-loss
/// site rule above.
pub(crate) struct FiniteRewardGuard {
    /// Running count of transitions discarded for a non-finite reward.
    dropped: u64,
    /// Next value of `dropped` at which a `warn!` is due: 1, 10, 100, 1000, ….
    /// Schedules the `warn!` only — never the drop.
    next_warn_at: u64,
    /// Static site label (e.g. `"dqn/remember"`) used in the warning's
    /// structured `site` field and message.
    label: &'static str,
}

impl FiniteRewardGuard {
    /// Creates a guard for the ingestion site named `label` (e.g.
    /// `"dqn/remember"`), with its first warning due on the first drop.
    pub(crate) const fn new(label: &'static str) -> Self {
        Self {
            dropped: 0,
            next_warn_at: 1,
            label,
        }
    }

    /// Returns `true` if `reward` is finite — the caller proceeds to push the transition into the
    /// replay buffer. Returns `false` if non-finite (NaN/`$\pm$`Inf) — the caller MUST return
    /// without pushing. Emits a `tracing::warn!` on the 1st, 10th, 100th, … rejection.
    ///
    /// CRITICAL: the rejection (returning `false`) fires on EVERY non-finite
    /// occurrence; only the `warn!` is scheduled. Never gate the return value
    /// on `next_warn_at` or on `dropped` — an environment that emits `NaN`
    /// every step must be kept out of the buffer every step, exactly as ADR
    /// 0056 §3 requires of the loss skip. Silencing the log is a cosmetic
    /// concern; admitting one poisoned transition costs every minibatch that
    /// later resamples it.
    pub(crate) fn admit(&mut self, reward: f32) -> bool {
        if reward.is_finite() {
            return true;
        }
        self.dropped += 1;
        if self.dropped >= self.next_warn_at {
            self.next_warn_at = self.next_warn_at.saturating_mul(10);
            tracing::warn!(
                reward = reward,
                dropped = self.dropped,
                site = self.label,
                "Non-finite reward ({reward}) at {} — the transition was \
                 DISCARDED, not stored, so it can never poison a minibatch \
                 (Burn propagates NaN silently rather than panicking). \
                 {} transition(s) dropped so far; this warning repeats at 1, \
                 10, 100, … drops. The environment emitted a non-finite \
                 reward: check for a division by zero, an unbounded \
                 accumulator, or an exploding physics/dynamics term in its \
                 reward function. A persistent source means the buffer may \
                 never reach `batch_size`, in which case training silently \
                 never starts.",
                self.label,
                self.dropped,
            );
        }
        false
    }

    /// Number of transitions discarded so far for a non-finite reward.
    ///
    /// Not test-gated: `remember` is public API driven directly from outside
    /// this crate (integration tests, benches, hand-rolled training loops), so
    /// a caller needs a programmatic way to discover that its data was dropped
    /// rather than having to scrape log output.
    pub(crate) const fn dropped(&self) -> u64 {
        self.dropped
    }
}

/// Which seam a [`FiniteObsGuard`] instance sits on, and therefore what its
/// counter counts and what its warning tells the operator to do.
///
/// The two roles are deliberately *not* interchangeable. They count different
/// events, and an instance is created for exactly one of them (ADR 0067
/// §Decision 3 and §Decision 4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ObsGuardRole {
    /// A replay-ingestion site (`"dqn/remember"`, …). The caller **drops** the
    /// transition when the guard rejects, so the counter is *transitions
    /// dropped*.
    Ingestion,
    /// An action-selection site (`"dqn/act"`, …). Per ADR 0067 §Decision 4 the
    /// caller **proceeds** — it does not substitute an action — so the counter
    /// is *degenerate action selections observed*, not a drop count.
    Act,
}

/// Non-finite-**observation** guard: drop-and-count at replay ingestion,
/// detect-and-report at action selection (ADR 0067).
///
/// The counterpart to [`FiniteRewardGuard`], and deliberately the same shape:
/// a running count, an unlatched decade `warn!` schedule, a `&'static str` site
/// label, one instance per site. It differs in what it inspects — the
/// observation *row*, via [`HostRow::row_is_finite`] — and in how it is shared.
///
/// [`HostRow::row_is_finite`]: rlevo_core::base::HostRow::row_is_finite
///
/// # Why this cannot be caught anywhere else
///
/// On a backend whose `relu` maps `NaN` to `0.0` — Burn 0.21's CPU (`flex`)
/// backend did — a **fully non-finite** observation driven through a real
/// agent yields a finite, in-domain, `is_valid() == true` action, with a
/// `q_row` bit-identical to the all-`NaN` case, because the first `relu`
/// zeroed everything and the output is bias-only. The observation has been
/// *erased*, not corrupted: [`FiniteLossGuard`], a Q-value check and an action
/// check ([`Action::is_valid`]) all pass it.
///
/// Burn 0.22's `relu` propagates `NaN` on every backend measured (Flex and
/// wgpu/Metal), so the failure now surfaces downstream — as a non-finite loss
/// the loss guard skips, a continuous action that fails `is_valid`, or a
/// discrete action picked from a `NaN` row — but never with its cause. Only a
/// check on the observation itself, **before** `to_tensor`, names it.
///
/// [`Action::is_valid`]: rlevo_core::base::Action::is_valid
///
/// # Why atomics and `&self`
///
/// `act_greedy(&self, ..)` and `act_greedy_with(&self, ..)` take `&self`, and
/// agents must stay `Sync` because the evolution layer evaluates them in
/// parallel. A `Cell` would break `Sync`; a `&mut self` guard method could not
/// be called from `act_greedy` at all. So the state is [`AtomicU64`] with
/// `Relaxed` ordering: nothing here orders any other memory, and the only
/// requirement is that each call observes a distinct running total.
///
/// # Relationship to [`FiniteRewardGuard`]'s counter
///
/// A transition that carries **both** a non-finite reward and a non-finite
/// observation increments only [`FiniteRewardGuard::dropped`]: the reward guard
/// runs first at `remember` and returns early. The two counters will therefore
/// disagree, and neither is the total number of dropped transitions on its own
/// (ADR 0067 §Consequences).
#[derive(Debug)]
pub(crate) struct FiniteObsGuard {
    /// Running count of events observed at this site. Its meaning is fixed by
    /// [`role`](Self::role): transitions dropped, or degenerate action
    /// selections observed.
    count: AtomicU64,
    /// Next value of `count` at which a `warn!` is due: 1, 10, 100, 1000, ….
    /// Schedules the `warn!` only — never the rejection, and never the count.
    next_warn_at: AtomicU64,
    /// Static site label (e.g. `"dqn/remember"` or `"dqn/act"`) used in the
    /// warning's structured `site` field and message.
    label: &'static str,
    /// Which seam this instance guards; selects the warning text.
    role: ObsGuardRole,
}

impl FiniteObsGuard {
    /// Creates a guard for the **replay-ingestion** site named `label` (e.g.
    /// `"dqn/remember"`), with its first warning due on the first drop.
    ///
    /// Use with [`admit`](Self::admit).
    pub(crate) const fn ingestion(label: &'static str) -> Self {
        Self::new(label, ObsGuardRole::Ingestion)
    }

    /// Creates a guard for the **action-selection** site named `label` (e.g.
    /// `"dqn/act"`), with its first warning due on the first occurrence.
    ///
    /// Use with [`report`](Self::report).
    pub(crate) const fn act(label: &'static str) -> Self {
        Self::new(label, ObsGuardRole::Act)
    }

    const fn new(label: &'static str, role: ObsGuardRole) -> Self {
        Self {
            count: AtomicU64::new(0),
            next_warn_at: AtomicU64::new(1),
            label,
            role,
        }
    }

    /// Ingestion seam. Returns `true` if the observation row is finite — the caller proceeds to
    /// push the transition into the replay buffer. Returns `false` if the row carries a `NaN` or
    /// `$\pm\infty$` — the caller MUST return without pushing. Emits a `tracing::warn!` on the 1st,
    /// 10th, 100th, … rejection.
    ///
    /// `row_is_finite` is the already-evaluated predicate — typically
    /// `obs.row_is_finite(&mut scratch) && next_obs.row_is_finite(&mut scratch)`
    /// — so this type stays free of `HostRow` bounds and one call covers both
    /// rows of a transition.
    ///
    /// CRITICAL: the rejection (returning `false`) fires on EVERY non-finite
    /// occurrence; only the `warn!` is scheduled. Never gate the return value
    /// on `next_warn_at` or on the count — a sensor or integrator that emits a
    /// `NaN` every step must be kept out of the buffer every step. Admitting
    /// nine of every ten poisoned rows would be strictly worse than no guard,
    /// because the run would look fixed.
    pub(crate) fn admit(&self, row_is_finite: bool) -> bool {
        debug_assert_eq!(
            self.role,
            ObsGuardRole::Ingestion,
            "`admit` is the ingestion seam; an `act`-role guard must use `report`"
        );
        if row_is_finite {
            return true;
        }
        self.record();
        false
    }

    /// `act` seam. Records that an action was selected from a non-finite
    /// observation row, and warns on the 1st, 10th, 100th, … occurrence.
    ///
    /// Returns nothing, on purpose. Per ADR 0067 §Decision 4 the caller does
    /// **not** substitute an action: substituting a plausible in-domain action
    /// is the same class of failure this guard exists to surface — a
    /// legal-looking action that makes a broken run appear healthy. The value
    /// here is *attribution*, and there is no value to return that a call site
    /// could act on without reintroducing the harm.
    ///
    /// CRITICAL: the count increments on EVERY occurrence; only the `warn!` is
    /// scheduled.
    pub(crate) fn report(&self, row_is_finite: bool) {
        debug_assert_eq!(
            self.role,
            ObsGuardRole::Act,
            "`report` is the act seam; an ingestion-role guard must use `admit`"
        );
        if row_is_finite {
            return;
        }
        self.record();
    }

    /// Counts one occurrence and emits the decade-scheduled warning.
    ///
    /// The count is incremented unconditionally; the `compare_exchange` decides
    /// only whether *this* call is the one that emits the line, so a decade
    /// boundary cannot be logged twice when two threads cross it together.
    fn record(&self) {
        let count = self.count.fetch_add(1, Ordering::Relaxed) + 1;
        let due = self.next_warn_at.load(Ordering::Relaxed);
        if count < due
            || self
                .next_warn_at
                .compare_exchange(
                    due,
                    due.saturating_mul(10),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                )
                .is_err()
        {
            return;
        }
        match self.role {
            ObsGuardRole::Ingestion => tracing::warn!(
                dropped = count,
                site = self.label,
                "Non-finite observation at {} — the transition was DISCARDED, \
                 not stored, so it can never poison a minibatch (Burn \
                 propagates NaN silently rather than panicking). {} \
                 transition(s) dropped so far; this warning repeats at 1, 10, \
                 100, … drops. The environment emitted an observation \
                 containing NaN or ±Inf: check for a division by zero, an \
                 unbounded accumulator, or an exploding physics/dynamics term \
                 in its state update. A persistent source means the buffer may \
                 never reach `batch_size`, in which case training silently \
                 never starts. Under prioritized replay a poisoned row that DID \
                 enter would pin its own priority at the running maximum and \
                 never decay, so it would be resampled more often than average.",
                self.label,
                count,
            ),
            ObsGuardRole::Act => tracing::warn!(
                dropped = count,
                site = self.label,
                "Non-finite observation at {} — an action WAS selected from it \
                 and has already been returned to the caller. That action is \
                 MEANINGLESS despite looking fine: on the CPU backend `relu` \
                 maps NaN to 0.0, so the network erased the observation and \
                 produced a finite, in-domain, `is_valid() == true` action from \
                 it. There is no NaN downstream to find — no loss guard, no \
                 Q-value check and no action validity check will ever fire on \
                 this. {} degenerate action selection(s) observed so far; this \
                 warning repeats at 1, 10, 100, … occurrences. Treat every step \
                 since the first as unattributable: discard the affected \
                 episode's return, and fix the observation source (a division \
                 by zero, an unbounded accumulator, or an exploding \
                 physics/dynamics term in the environment's state update).",
                self.label,
                count,
            ),
        }
    }

    /// Number of events counted so far at this site.
    ///
    /// Its meaning depends on the role this guard was constructed with:
    /// transitions **dropped** for an [`ingestion`](Self::ingestion) guard,
    /// degenerate action selections **observed** (and proceeded with) for an
    /// [`act`](Self::act) guard.
    ///
    /// Not test-gated: `remember` and `act` are public API driven directly from
    /// outside this crate (integration tests, benches, hand-rolled training
    /// loops), so a caller needs a programmatic way to discover that its data
    /// was dropped rather than having to scrape log output.
    pub(crate) fn count(&self) -> u64 {
        self.count.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::panic::AssertUnwindSafe;
    use std::sync::Arc;

    use burn::module::Module;
    use burn::optim::AdamConfig;

    /// Minimal trainable network for slot tests.
    #[derive(Module, Debug)]
    struct TestNet {
        linear: Linear,
    }

    impl TestNet {
        fn init(device: &Device) -> Self {
            Self {
                linear: LinearConfig::new(2, 2).init(device),
            }
        }

        fn forward(&self, x: Tensor<2>) -> Tensor<2> {
            self.linear.forward(x)
        }
    }

    fn test_optimizer() -> ModuleOptimizer {
        AdamConfig::new().init()
    }

    fn test_batch(device: &Device) -> Tensor<2> {
        Tensor::from_data(TensorData::new(vec![0.5_f32, -0.25], vec![1, 2]), device)
    }

    /// Runs one full learn step against `slot`: forward / backward on a borrow,
    /// then the closure-free optimizer step.
    fn learn_step(slot: &mut Slot<TestNet>, opt: &mut ModuleOptimizer) {
        let device = Device::flex().autodiff();
        let loss = slot.get().forward(test_batch(&device)).sum();
        let grads = loss.backward();
        let grads = GradientsParams::from_grads(grads, slot.get());
        slot.step_with(opt, 1e-2, grads);
    }

    /// Reads the linear layer's weights back to the host, element-wise.
    ///
    /// Deliberately not a `sum()` proxy: Adam's first step moves each weight by roughly
    /// `$\pm\text{lr}$` in the direction of its gradient's sign, and for this network the
    /// per-element steps very nearly cancel in the sum — a summed proxy reports a ~5e-7 delta for
    /// an update that actually moved every weight by ~1e-2, and would make "did the optimizer run"
    /// untestable.
    fn weights(slot: &Slot<TestNet>) -> Vec<f32> {
        slot.get()
            .linear
            .weight
            .val()
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("weight tensor host read")
    }

    /// Largest element-wise absolute difference between two weight snapshots.
    fn max_abs_diff(before: &[f32], after: &[f32]) -> f32 {
        assert_eq!(
            before.len(),
            after.len(),
            "weight snapshots must have equal length"
        );
        before
            .iter()
            .zip(after)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max)
    }

    #[test]
    fn test_slot_new_populates_and_get_returns_module() {
        let device = Device::flex().autodiff();
        let slot = Slot::new(TestNet::init(&device));

        assert!(
            !slot.is_poisoned(),
            "a freshly constructed Slot must hold its module"
        );
        let out = slot.get().forward(test_batch(&device));
        assert_eq!(
            out.dims(),
            [1, 2],
            "get() must return a usable module: forward through the borrow yields [batch, out]"
        );
    }

    #[test]
    fn test_slot_get_supports_repeated_borrows() {
        let device = Device::flex().autodiff();
        let slot = Slot::new(TestNet::init(&device));

        let first = weights(&slot);
        let second = weights(&slot);
        assert!(
            max_abs_diff(&first, &second) < 1e-6,
            "get() is a pure borrow: repeated reads must observe identical weights"
        );
    }

    #[test]
    fn test_slot_get_supports_valid_snapshot_post_step() {
        // Agents refresh their target network with `self.net.get().valid()`
        // after a step; `valid()` takes `&self`, so the borrow suffices and no
        // owned module is ever needed on the read side.
        let device = Device::flex().autodiff();
        let mut slot = Slot::new(TestNet::init(&device));
        let mut opt = test_optimizer();

        learn_step(&mut slot, &mut opt);

        let inner = slot.get().valid();
        let out = inner.forward(Tensor::from_data(
            TensorData::new(vec![0.5_f32, -0.25], vec![1, 2]),
            &device,
        ));
        assert_eq!(
            out.dims(),
            [1, 2],
            "valid() snapshot taken through get() after a step must be usable for inference"
        );
    }

    #[test]
    fn test_slot_step_with_leaves_slot_populated() {
        let device = Device::flex().autodiff();
        let mut slot = Slot::new(TestNet::init(&device));
        let mut opt = test_optimizer();

        learn_step(&mut slot, &mut opt);

        assert!(
            !slot.is_poisoned(),
            "a successful step_with must write the updated module back into the slot"
        );
        // `get()` must not panic — this is the assertion that a naive
        // take()-without-restore would fail.
        let _ = slot.get();
    }

    #[test]
    fn test_slot_is_poisoned_false_after_successful_step() {
        let device = Device::flex().autodiff();
        let mut slot = Slot::new(TestNet::init(&device));
        let mut opt = test_optimizer();

        for _ in 0..3 {
            learn_step(&mut slot, &mut opt);
            assert!(
                !slot.is_poisoned(),
                "is_poisoned must stay false across repeated successful steps"
            );
        }
    }

    #[test]
    fn test_slot_step_with_updates_weights() {
        let device = Device::flex().autodiff();
        let mut slot = Slot::new(TestNet::init(&device));
        let mut opt = test_optimizer();

        let before = weights(&slot);
        learn_step(&mut slot, &mut opt);
        let after = weights(&slot);

        // Guards against the `Module` derive silently treating `TestNet` as a
        // parameter-free module, which would make every other assertion here
        // vacuous. Adam's first step is ~lr per weight, so 1e-4 is a wide
        // margin under the 1e-2 learning rate `learn_step` uses.
        let delta = max_abs_diff(&before, &after);
        assert!(
            delta > 1e-4,
            "step_with must actually apply the optimizer update: \
             max weight delta was {delta}"
        );
    }

    #[test]
    fn test_slot_panic_in_borrow_region_leaves_slot_intact() {
        // This is the panic-poisoning failure `Slot` fixes. Under the old
        // `Option<M>` + `take()` idiom the module was out of the field for
        // the whole forward/backward region, so a panic there — a shape
        // mismatch, a device error, a failed host read — left the field
        // `None` forever and every subsequent call panicked with a
        // misleading message. With `Slot` the module never leaves the field
        // during that region, so the agent survives a caught unwind
        // unharmed.
        let device = Device::flex().autodiff();
        let mut slot = Slot::new(TestNet::init(&device));
        let mut opt = test_optimizer();

        let before = weights(&slot);

        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let loss = slot.get().forward(test_batch(&device)).sum();
            let _grads = loss.backward();
            panic!("simulated failure in the forward/backward region");
        }));

        assert!(result.is_err(), "the simulated failure must have unwound");
        assert!(
            !slot.is_poisoned(),
            "a panic before step_with must not poison the slot — the module never left it"
        );
        let after = weights(&slot);
        assert!(
            max_abs_diff(&before, &after) < 1e-6,
            "the surviving module must be the original, unmodified network"
        );

        // The agent is fully usable afterwards: a real learn step still works.
        learn_step(&mut slot, &mut opt);
        assert!(
            !slot.is_poisoned(),
            "the slot must remain usable for training after a caught panic in the borrow region"
        );
    }

    #[test]
    fn test_slot_poisoned_read_panics_with_actionable_message() {
        // A poisoned slot can only arise from a panic *inside*
        // `ModuleOptimizer::step` — which is irreducible by design (the module is
        // moved into `step` and dropped during unwinding; see the module
        // docs), and cannot be provoked here without a deliberately broken
        // optimizer. Construct the state directly to pin the read behaviour:
        // `is_poisoned` reports it, and `get` panics with a message that names
        // the cause and the remedy rather than a per-agent method name.
        let slot: Slot<TestNet> = Slot(None);

        assert!(
            slot.is_poisoned(),
            "an empty slot must report itself as poisoned"
        );

        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let _ = slot.get();
        }));
        let payload = result.expect_err("get() on a poisoned slot must panic");
        let message = payload
            .downcast_ref::<String>()
            .map_or_else(String::new, Clone::clone);
        assert!(
            message.contains("optimizer step"),
            "the panic message must name the cause (a panic inside the optimizer step), got: \
             {message}"
        );
        assert!(
            message.contains("rebuild the agent"),
            "the panic message must name the remedy (rebuild the agent), got: {message}"
        );
    }

    #[test]
    fn test_slot_debug_reports_state_without_dumping_weights() {
        let device = Device::flex().autodiff();
        let slot = Slot::new(TestNet::init(&device));

        let rendered = format!("{slot:?}");
        assert!(
            rendered.contains("poisoned: false"),
            "Debug must surface the slot's poison state, got: {rendered}"
        );
        assert!(
            rendered.contains("TestNet"),
            "Debug must name the module type, got: {rendered}"
        );
    }

    // -------- assert_bounds_match_components --------

    use rlevo_core::action::ContinuousAction;
    use rlevo_core::base::Action;

    /// Declares a two-component [`BoundedAction`] fixture with the given
    /// bounds, so each way the contract can break has a witness.
    ///
    /// Hand-written types rather than one const-generic fixture: `low`/`high`
    /// return `&'static [f32]`, so every variant needs its own literal anyway.
    macro_rules! bounds_fixture {
        ($name:ident, $low:expr, $high:expr) => {
            #[derive(Debug, Clone, Copy)]
            struct $name([f32; 2]);

            impl Action for $name {
                fn is_valid(&self) -> bool {
                    self.0.iter().all(|v| v.is_finite())
                }
            }

            impl ContinuousAction for $name {
                const COMPONENTS: usize = 2;

                fn as_slice(&self) -> &[f32] {
                    &self.0
                }
                fn from_slice(values: &[f32]) -> Self {
                    assert_eq!(values.len(), Self::COMPONENTS);
                    Self([values[0], values[1]])
                }
            }

            impl BoundedAction for $name {
                fn low() -> &'static [f32] {
                    $low
                }
                fn high() -> &'static [f32] {
                    $high
                }
            }
        };
    }

    bounds_fixture!(ConformingBounds, &[-1.0, 0.0], &[1.0, 1.0]);
    bounds_fixture!(OverLongLowBounds, &[-1.0, 0.0, 0.0], &[1.0, 1.0]);
    bounds_fixture!(InvertedBounds, &[1.0, 0.0], &[-1.0, 1.0]);
    bounds_fixture!(DegenerateBounds, &[1.0, 0.0], &[1.0, 1.0]);

    #[test]
    fn test_assert_bounds_match_components_accepts_a_conforming_impl() {
        assert_bounds_match_components::<ConformingBounds>();
    }

    #[test]
    #[should_panic(expected = "low() has 3 elements but COMPONENTS is 2")]
    fn test_assert_bounds_match_components_rejects_a_wrong_length() {
        assert_bounds_match_components::<OverLongLowBounds>();
    }

    #[test]
    #[should_panic(expected = "component 0 has low() = 1 but high() = -1")]
    fn test_assert_bounds_match_components_rejects_inverted_bounds() {
        // ADR 0053's trait docs and docs/rules.md §3 both state
        // `low()[i] < high()[i]`. Left unchecked, an inverted pair reaches
        // `rng.random_range(low..=high)` (empty-range panic) and `f32::clamp`
        // (`min > max` panic) mid-episode, naming the agent instead of the impl.
        assert_bounds_match_components::<InvertedBounds>();
    }

    #[test]
    #[should_panic(expected = "component 0 has low() = 1 but high() = 1")]
    fn test_assert_bounds_match_components_rejects_a_degenerate_component() {
        // `low == high` is the quieter half: `random_range` is happy with a
        // one-point inclusive range, so a degenerate action space would train
        // silently forever rather than reporting anything.
        assert_bounds_match_components::<DegenerateBounds>();
    }

    // -------- reduce_weighted_loss --------

    use crate::replay::TransitionId;

    fn per_sample(values: Vec<f32>) -> Tensor<1> {
        let device = Device::flex();
        let n = values.len();
        Tensor::from_data(TensorData::new(values, vec![n]), &device)
    }

    fn scalar(t: Tensor<1>) -> f32 {
        t.into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32 host read")[0]
    }

    #[test]
    fn test_reduce_weighted_loss_unweighted_is_a_plain_mean() {
        let device = Device::flex();
        let batch = SampledBatch::unweighted(vec![TransitionId::new(0); 4]);
        let reduced = reduce_weighted_loss(per_sample(vec![1.0, 2.0, 3.0, 4.0]), &batch, &device);
        assert!(
            (scalar(reduced) - 2.5).abs() < 1e-6,
            "an unweighted batch must reduce to the plain mean, preserving the uniform path"
        );
    }

    #[test]
    fn test_reduce_weighted_loss_zero_weight_zeroes_that_sample() {
        // Schaul Alg. 1 line 13: w_j scales sample j's contribution. A weight of
        // 0 must remove that sample from both loss and gradient — the mean is
        // taken over the batch size, so the zeroed sample drags the mean down.
        let device = Device::flex();
        let batch = SampledBatch::weighted(vec![TransitionId::new(0); 4], vec![1.0, 0.0, 1.0, 1.0]);
        let reduced = reduce_weighted_loss(per_sample(vec![1.0, 1.0, 1.0, 1.0]), &batch, &device);
        assert!(
            (scalar(reduced) - 0.75).abs() < 1e-6,
            "a zero weight must zero that sample's loss contribution: (1+0+1+1)/4 = 0.75"
        );
    }

    #[test]
    fn test_reduce_weighted_loss_scales_before_reducing() {
        let device = Device::flex();
        let batch = SampledBatch::weighted(vec![TransitionId::new(0); 3], vec![1.0, 0.5, 0.25]);
        // (2*1.0 + 4*0.5 + 8*0.25) / 3 = (2 + 2 + 2) / 3 = 2.0
        let reduced = reduce_weighted_loss(per_sample(vec![2.0, 4.0, 8.0]), &batch, &device);
        assert!(
            (scalar(reduced) - 2.0).abs() < 1e-6,
            "each sample must be scaled by its own weight before the batch mean"
        );
    }

    // -------- clip_to_action_bounds --------

    fn bound_row(values: &[f32]) -> Tensor<2> {
        let device = Device::flex();
        Tensor::from_data(
            TensorData::new(values.to_vec(), vec![1, values.len()]),
            &device,
        )
    }

    #[test]
    fn test_clip_to_action_bounds_respects_asymmetric_components() {
        // ADR 0053 §6's regression witness, at the level DDPG's target path
        // uses directly. CarRacing is `Box([-1,0,0], [1,1,1])`: steering is
        // signed, gas and brake are not. The pre-fix scalar clip used
        // `low[0]`/`high[0]` = `-1`/`1` for all three components, so a target
        // actor emitting -5 everywhere produced a target action of
        // `[-1, -1, -1]` — negative gas and negative brake, actions the
        // environment cannot execute, whose Q-values TD3 Eq. 14 exists to keep
        // out of the target. Per-component clipping floors both at 0.
        let device = Device::flex();
        let low = bound_row(&[-1.0, 0.0, 0.0]);
        let high = bound_row(&[1.0, 1.0, 1.0]);
        // Two rows: the `[1, 3]` bounds must broadcast over the batch dim.
        let actions: Tensor<2> = Tensor::from_data(
            TensorData::new(vec![-5.0_f32, -5.0, -5.0, 5.0, 5.0, 5.0], vec![2, 3]),
            &device,
        );

        let out = clip_to_action_bounds(actions, low, high);
        let data = out.into_data().convert::<f32>();
        let got = data.as_slice::<f32>().expect("f32 host read");

        let expected = [-1.0_f32, 0.0, 0.0, 1.0, 1.0, 1.0];
        for (i, want) in expected.iter().enumerate() {
            assert!(
                (got[i] - want).abs() < 1e-6,
                "component {i} must clip to its own bound {want}, got {} (full row: {got:?})",
                got[i]
            );
        }
        assert!(
            got[1] >= -1e-6 && got[2] >= -1e-6,
            "gas and brake have a lower bound of 0 and must never go negative, got {got:?}"
        );
    }

    #[test]
    fn test_clip_to_action_bounds_is_a_noop_inside_the_box() {
        let device = Device::flex();
        let low = bound_row(&[-1.0, 0.0, 0.0]);
        let high = bound_row(&[1.0, 1.0, 1.0]);
        let actions: Tensor<2> = Tensor::from_data(
            TensorData::new(vec![-0.5_f32, 0.25, 0.75], vec![1, 3]),
            &device,
        );

        let out = clip_to_action_bounds(actions, low, high);
        let data = out.into_data().convert::<f32>();
        let got = data.as_slice::<f32>().expect("f32 host read");

        for (i, want) in [-0.5_f32, 0.25, 0.75].iter().enumerate() {
            assert!(
                (got[i] - want).abs() < 1e-6,
                "an in-bounds action must pass through unchanged at component {i}: \
                 wanted {want}, got {}",
                got[i]
            );
        }
    }

    // -------- clamp_preserving_nan --------

    /// The mixed input every `clamp_preserving_nan` test below shares: values
    /// past both bounds, both infinities, a `NaN`, an in-range value, and both
    /// bounds exactly.
    const CLAMP_INPUT: [f32; 8] = [
        -1e9,
        1e9,
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::NAN,
        0.5,
        -10.0,
        10.0,
    ];

    /// Runs [`clamp_preserving_nan`] over `values` on backend `BI` and reads
    /// the result back to the host.
    fn clamped_row(values: &[f32], lo: f32, hi: f32, device: &Device) -> Vec<f32> {
        let n = values.len();
        let t: Tensor<1> = Tensor::from_data(TensorData::new(values.to_vec(), vec![n]), device);
        clamp_preserving_nan(t, lo, hi)
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32 host read")
    }

    #[test]
    fn clamp_preserving_nan_keeps_nan_and_clamps_everything_else() {
        let device = Device::flex();
        let got = clamped_row(&CLAMP_INPUT, -10.0, 10.0, &device);

        assert!(
            got[4].is_nan(),
            "NaN must survive the clamp so downstream finiteness guards can see \
             it; got {got:?}"
        );
        // Every slot but the NaN one (index 4) must be finite and in range.
        let expected: [(usize, f32); 7] = [
            (0, -10.0),
            (1, 10.0),
            (2, -10.0),
            (3, 10.0),
            (5, 0.5),
            (6, -10.0),
            (7, 10.0),
        ];
        for (i, want) in expected {
            assert!(
                (got[i] - want).abs() < 1e-6,
                "element {i} must clamp to {want}, got {}: {got:?}",
                got[i]
            );
        }
    }

    #[test]
    fn clamp_preserving_nan_does_not_mask_infinities() {
        // Pins the `is_nan`-not-`is_finite` choice. `clamp` already handles `$\pm$`inf correctly
        // and identically on both backends, and the C51 projection relies on that (an infinite
        // reward means "a return of at least v_max"). Masking on `is_finite` would turn both into
        // NaN and regress a currently-correct path.
        let device = Device::flex();
        let got = clamped_row(&[f32::NEG_INFINITY, f32::INFINITY], -3.0, 7.0, &device);

        assert!(
            (got[0] + 3.0).abs() < 1e-6,
            "-inf must clamp to lo, got {}",
            got[0]
        );
        assert!(
            (got[1] - 7.0).abs() < 1e-6,
            "+inf must clamp to hi, got {}",
            got[1]
        );
    }

    #[test]
    #[ignore = "requires a wgpu/Metal or wgpu/Vulkan adapter; every CI workflow \
                runs on ubuntu-latest with no GPU and cubecl-wgpu aborts on \
                device init — run on a GPU host with `cargo xtask test-gpu \
                rlevo-reinforcement-learning:lib`"]
    fn clamp_preserving_nan_matches_flex_on_wgpu() {
        // NOT RUN IN CI. Regression protection for this class is a manual GPU
        // run; the assertion below is the only thing in the workspace that can
        // observe the divergence it exists to close, and nothing automated
        // executes it.
        //
        // The plain `Tensor::clamp` has disagreed across these two backends on
        // NaN: on burn 0.21 burn-flex lowered it to `f32::clamp` (propagates)
        // and burn-cubecl/wgpu to the WGSL `clamp` builtin, which naga emits as
        // Metal `fmin(fmax(..))` (rescues to `lo`): measured on an Apple M2 Pro
        // / macOS 26.5.2 / Metal 4 with burn 0.21, cubecl 0.10, wgpu 29,
        // `clamp(NaN, -10, 10)` was NaN on Flex and -10.0 on Metal. Burn 0.22
        // propagates on both. `clamp_preserving_nan` must hold either way.
        let flex_device = Device::flex();
        let flex = clamped_row(&CLAMP_INPUT, -10.0, 10.0, &flex_device);

        // Initializing a wgpu device aborts (not a catchable error) on hosts
        // without an adapter: cubecl-wgpu panics on a worker thread and the
        // calling thread then panics on the severed channel. There is no clean
        // in-process probe across the cubecl boundary, hence `#[ignore]`.
        let wgpu_device = Device::wgpu(Default::default());
        let wgpu = clamped_row(&CLAMP_INPUT, -10.0, 10.0, &wgpu_device);

        assert_eq!(
            flex.len(),
            wgpu.len(),
            "both backends must return the same number of elements"
        );
        for (i, (&f, &w)) in flex.iter().zip(&wgpu).enumerate() {
            assert_eq!(
                f.is_nan(),
                w.is_nan(),
                "element {i} must have the same NaN-ness on both backends: \
                 flex={f}, wgpu={w} (flex={flex:?}, wgpu={wgpu:?})"
            );
            if !f.is_nan() {
                assert!(
                    (f - w).abs() < 1e-6,
                    "element {i} must clamp to the same value on both backends: \
                     flex={f}, wgpu={w}"
                );
            }
        }
        assert!(
            flex[4].is_nan(),
            "the NaN input must still be NaN after the clamp; got {flex:?}"
        );
    }

    // -------- FiniteLossGuard --------

    #[test]
    fn finite_loss_guard_passes_finite_and_does_not_count() {
        let mut guard = FiniteLossGuard::new("test/site");
        assert!(guard.check(1.5), "a finite positive loss must proceed");
        assert!(guard.check(0.0), "zero is finite and must proceed");
        assert!(guard.check(-3.25), "a finite negative loss must proceed");
        assert_eq!(
            guard.skipped(),
            0,
            "no finite loss may increment the skipped-update counter"
        );
    }

    #[test]
    fn finite_loss_guard_skips_and_counts_on_nan() {
        let mut guard = FiniteLossGuard::new("test/site");
        assert!(
            !guard.check(f32::NAN),
            "a NaN loss must return false (skip)"
        );
        assert_eq!(guard.skipped(), 1, "the skip for NaN must be counted once");
    }

    #[test]
    fn finite_loss_guard_skips_and_counts_on_infinities() {
        for inf in [f32::INFINITY, f32::NEG_INFINITY] {
            let mut guard = FiniteLossGuard::new("test/site");
            assert!(!guard.check(inf), "±inf ({inf}) must return false (skip)");
            assert_eq!(
                guard.skipped(),
                1,
                "the skip for {inf} must be counted exactly once"
            );
        }
    }

    #[test]
    fn finite_loss_guard_skip_is_never_latched() {
        // ADR 0056 §3, reaffirmed by ADR 0072 §1: the skip must fire on EVERY
        // non-finite occurrence — only the `warn!` is scheduled. Gating the
        // return value on the warn schedule would fold nine of every ten
        // poisoned losses into the weights, which is strictly worse than no
        // guard at all (it would look fixed).
        let mut guard = FiniteLossGuard::new("test/site");
        for i in 1..=10_u64 {
            assert!(
                !guard.check(f32::NAN),
                "NaN #{i} must STILL be skipped — the skip is never latched"
            );
            assert_eq!(guard.skipped(), i, "every skip must be counted");
        }
        assert!(
            guard.check(2.0),
            "a healthy loss after a run of skips must proceed again"
        );
        assert_eq!(
            guard.skipped(),
            10,
            "proceeding on a finite loss must not disturb the skip count"
        );
    }

    #[test]
    fn finite_loss_guard_counts_every_skip() {
        // The counter is the `$\text{applied} = \text{attempts} - \text{skipped}$` term of ADR 0072
        // §2, so it must track the true skip total across a mixed stream, not just a monotone run
        // of failures.
        let mut guard = FiniteLossGuard::new("test/site");
        for i in 1..=100_u64 {
            assert!(!guard.check(f32::NAN), "NaN #{i} must be skipped");
            assert_eq!(guard.skipped(), i, "skip #{i} must be counted immediately");
            assert!(
                guard.check(0.5),
                "the finite loss interleaved after NaN #{i} must proceed"
            );
            assert_eq!(
                guard.skipped(),
                i,
                "the finite loss after NaN #{i} must leave the count at {i}"
            );
        }
        assert_eq!(
            guard.skipped(),
            100,
            "all 100 interleaved skips must be counted, and no finite loss \
             may have added to them"
        );
    }

    /// The decade schedule is asserted on the **emitted `tracing` events**, not
    /// on the counter alone: the schedule *is* the log output, so observing the
    /// real events is the only assertion a "simplify the schedule" mutation
    /// cannot pass vacuously. See the capture harness note below.
    #[test]
    fn finite_loss_guard_warns_on_the_decade_schedule() {
        // Skip counts at which a WARN is expected, over 100 consecutive skips.
        let expected_at = [1_u64, 10, 100];

        let events = capture_warnings(|| {
            let mut guard = FiniteLossGuard::new("test/site");
            for _ in 0..100 {
                assert!(!guard.check(f32::NAN), "every NaN is skipped");
            }
            assert_eq!(guard.skipped(), 100, "all 100 skips are counted");
        });

        let fired_at: Vec<u64> = events.iter().filter_map(|e| e.skipped).collect();
        assert_eq!(
            fired_at, expected_at,
            "the WARN must fire at exactly skips 1, 10 and 100 and nowhere in \
             between; captured events: {events:?}"
        );
        assert_eq!(
            events.len(),
            expected_at.len(),
            "every captured WARN must carry a `skipped` field; got {events:?}"
        );
        assert!(
            events
                .iter()
                .all(|e| e.site.as_deref() == Some("test/site")),
            "every WARN must name its loss site; got {events:?}"
        );
        let first = events[0]
            .message
            .as_deref()
            .expect("the first WARN carries a message");
        assert!(
            first.contains("SKIPPED"),
            "the message must tell the operator the update was not applied; \
             got {first}"
        );
    }

    #[test]
    fn finite_loss_guard_emits_no_warning_for_finite_losses() {
        let events = capture_warnings(|| {
            let mut guard = FiniteLossGuard::new("test/site");
            for good in [0.0_f32, -0.0, 1.5, f32::MIN, f32::MAX] {
                assert!(guard.check(good), "finite losses proceed");
            }
        });
        assert!(
            events.is_empty(),
            "a healthy stream of losses must emit no WARN at all; got {events:?}"
        );
    }

    #[test]
    fn finite_loss_guard_counts_are_per_site() {
        // One guard instance owns one loss site (ADR 0072 §2): the per-site
        // counters are what the agents' `skipped_*_updates` accessors read, so
        // one diverging site must not inflate another's number.
        let mut policy = FiniteLossGuard::new("test/policy_loss");
        let mut value = FiniteLossGuard::new("test/value_loss");
        for i in 1..=5_u64 {
            assert!(!policy.check(f32::NAN), "policy NaN #{i} must be skipped");
        }
        assert_eq!(
            policy.skipped(),
            5,
            "the policy site must count exactly its own 5 skips"
        );
        assert_eq!(
            value.skipped(),
            0,
            "the value site saw no loss at all and must still read 0"
        );
        assert!(
            value.check(1.0),
            "the untouched site still passes finite losses"
        );
        assert_eq!(
            value.skipped(),
            0,
            "a finite loss at the value site must leave its count at 0"
        );
    }

    // -------- FiniteRewardGuard --------

    #[test]
    fn finite_reward_guard_admits_finite_values() {
        let mut guard = FiniteRewardGuard::new("test/remember");
        for good in [0.0_f32, -0.0, 1.5, -3.25, f32::MIN, f32::MAX] {
            assert!(
                guard.admit(good),
                "a finite reward ({good}) must be admitted to the buffer"
            );
        }
        assert_eq!(
            guard.dropped(),
            0,
            "no finite reward may increment the dropped-transition counter"
        );
    }

    #[test]
    fn finite_reward_guard_rejects_non_finite_values() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut guard = FiniteRewardGuard::new("test/remember");
            assert!(
                !guard.admit(bad),
                "a non-finite reward ({bad}) must be rejected (dropped)"
            );
            assert_eq!(guard.dropped(), 1, "the rejection of {bad} must be counted");
        }
    }

    #[test]
    fn finite_reward_guard_rejection_is_not_latched() {
        // ADR 0065: the drop must fire on EVERY non-finite occurrence — only
        // the `warn!` is scheduled. Gating the return value on the warn
        // schedule would admit nine of every ten poisoned transitions, which
        // is strictly worse than no guard at all (it would look fixed).
        let mut guard = FiniteRewardGuard::new("test/remember");
        for i in 1..=10_u64 {
            assert!(
                !guard.admit(f32::NAN),
                "NaN #{i} must STILL be rejected — the drop is never latched"
            );
            assert_eq!(guard.dropped(), i, "every rejection must be counted");
        }
        assert!(
            guard.admit(1.0),
            "a finite reward after a run of drops must be admitted again"
        );
        assert_eq!(
            guard.dropped(),
            10,
            "admitting a finite reward must not disturb the drop count"
        );
    }

    /// The decade schedule is asserted on the **emitted `tracing` events**, not
    /// on a test-only counter: the schedule *is* the log output, so observing
    /// the real events is the only assertion a "simplify the schedule" mutation
    /// cannot pass vacuously. The capture harness is the one from
    /// `ppo::policies::gaussian` — see the note there on why this crate
    /// hand-rolls a `Subscriber` instead of taking a dev-dependency.
    #[test]
    fn finite_reward_guard_warns_on_the_decade_schedule() {
        // Drop counts at which a WARN is expected, over 100 consecutive drops.
        let expected_at = [1_u64, 10, 100];

        let events = capture_warnings(|| {
            let mut guard = FiniteRewardGuard::new("test/remember");
            for _ in 0..100 {
                assert!(!guard.admit(f32::NAN), "every NaN is dropped");
            }
            assert_eq!(guard.dropped(), 100, "all 100 drops are counted");
        });

        let fired_at: Vec<u64> = events.iter().filter_map(|e| e.dropped).collect();
        assert_eq!(
            fired_at, expected_at,
            "the WARN must fire at exactly drops 1, 10 and 100 and nowhere in \
             between; captured events: {events:?}"
        );
        assert_eq!(
            events.len(),
            expected_at.len(),
            "every captured WARN must carry a `dropped` field; got {events:?}"
        );
        assert!(
            events
                .iter()
                .all(|e| e.site.as_deref() == Some("test/remember")),
            "every WARN must name its ingestion site; got {events:?}"
        );
        let first = events[0]
            .message
            .as_deref()
            .expect("the first WARN carries a message");
        assert!(
            first.contains("DISCARDED"),
            "the message must tell the operator the transition was not stored; \
             got {first}"
        );
    }

    #[test]
    fn finite_reward_guard_emits_no_warning_for_finite_rewards() {
        let events = capture_warnings(|| {
            let mut guard = FiniteRewardGuard::new("test/remember");
            for good in [0.0_f32, -0.0, 1.5, f32::MIN, f32::MAX] {
                assert!(guard.admit(good), "finite rewards are admitted");
            }
        });
        assert!(
            events.is_empty(),
            "a healthy stream of rewards must emit no WARN at all; got {events:?}"
        );
    }

    // -------- FiniteObsGuard --------

    #[test]
    fn finite_obs_guard_admits_finite_rows() {
        let guard = FiniteObsGuard::ingestion("test/remember");
        for _ in 0..5 {
            assert!(
                guard.admit(true),
                "a transition whose rows are finite must be admitted to the buffer"
            );
        }
        assert_eq!(
            guard.count(),
            0,
            "no finite observation may increment the dropped-transition counter"
        );
    }

    #[test]
    fn finite_obs_guard_rejects_non_finite_rows() {
        let guard = FiniteObsGuard::ingestion("test/remember");
        assert!(
            !guard.admit(false),
            "a transition with a non-finite observation row must be rejected (dropped)"
        );
        assert_eq!(guard.count(), 1, "the rejection must be counted");
    }

    #[test]
    fn finite_obs_guard_rejection_is_not_latched() {
        // ADR 0067 mirrors 0065 here: the drop must fire on EVERY non-finite
        // occurrence — only the `warn!` is scheduled. Gating the return value
        // on the warn schedule would admit nine of every ten poisoned
        // transitions, which is strictly worse than no guard at all (it would
        // look fixed).
        let guard = FiniteObsGuard::ingestion("test/remember");
        for i in 1..=10_u64 {
            assert!(
                !guard.admit(false),
                "non-finite row #{i} must STILL be rejected — the drop is never latched"
            );
            assert_eq!(guard.count(), i, "every rejection must be counted");
        }
        assert!(
            guard.admit(true),
            "a finite observation after a run of drops must be admitted again"
        );
        assert_eq!(
            guard.count(),
            10,
            "admitting a finite observation must not disturb the drop count"
        );
    }

    #[test]
    fn finite_obs_guard_act_role_counts_every_occurrence() {
        // ADR 0067 §Decision 4: `report` returns nothing — the caller proceeds
        // with the action it already computed — but the count is still exact.
        let guard = FiniteObsGuard::act("test/act");
        for i in 1..=10_u64 {
            guard.report(false);
            assert_eq!(
                guard.count(),
                i,
                "every degenerate action selection must be counted"
            );
        }
        guard.report(true);
        assert_eq!(
            guard.count(),
            10,
            "a finite observation must not increment the act counter"
        );
    }

    /// The decade schedule is asserted on the **emitted `tracing` events**, for
    /// the same reason as [`finite_reward_guard_warns_on_the_decade_schedule`]:
    /// the schedule *is* the log output, so observing the real events is the
    /// only assertion a "simplify the schedule" mutation cannot pass vacuously.
    #[test]
    fn finite_obs_guard_warns_on_the_decade_schedule() {
        let expected_at = [1_u64, 10, 100];

        let events = capture_warnings(|| {
            let guard = FiniteObsGuard::ingestion("test/remember");
            for _ in 0..100 {
                assert!(!guard.admit(false), "every non-finite row is dropped");
            }
            assert_eq!(guard.count(), 100, "all 100 drops are counted");
        });

        let fired_at: Vec<u64> = events.iter().filter_map(|e| e.dropped).collect();
        assert_eq!(
            fired_at, expected_at,
            "the WARN must fire at exactly drops 1, 10 and 100 and nowhere in \
             between; captured events: {events:?}"
        );
        assert!(
            events
                .iter()
                .all(|e| e.site.as_deref() == Some("test/remember")),
            "every WARN must name its ingestion site; got {events:?}"
        );
        let first = events[0]
            .message
            .as_deref()
            .expect("the first WARN carries a message");
        assert!(
            first.contains("DISCARDED"),
            "the ingestion message must tell the operator the transition was \
             not stored; got {first}"
        );
    }

    /// The `act`-site warning must carry ADR 0067's central, counter-intuitive
    /// finding: the action already returned looks completely valid and is
    /// nonetheless meaningless, and nothing downstream will ever flag it.
    #[test]
    fn finite_obs_guard_act_warning_says_the_action_is_meaningless() {
        let events = capture_warnings(|| {
            let guard = FiniteObsGuard::act("test/act");
            for _ in 0..10 {
                guard.report(false);
            }
        });

        let fired_at: Vec<u64> = events.iter().filter_map(|e| e.dropped).collect();
        assert_eq!(
            fired_at,
            vec![1_u64, 10],
            "the act-site WARN follows the same decade schedule; got {events:?}"
        );
        let first = events[0]
            .message
            .as_deref()
            .expect("the first WARN carries a message");
        assert!(
            first.contains("MEANINGLESS"),
            "the operator must be told the action just taken is meaningless \
             despite looking fine; got {first}"
        );
        assert!(
            first.contains("no loss guard"),
            "the operator must be told no downstream guard will ever fire on \
             this; got {first}"
        );
    }

    #[test]
    fn finite_obs_guard_emits_no_warning_for_finite_rows() {
        let events = capture_warnings(|| {
            let ingestion = FiniteObsGuard::ingestion("test/remember");
            let act = FiniteObsGuard::act("test/act");
            for _ in 0..5 {
                assert!(ingestion.admit(true), "finite rows are admitted");
                act.report(true);
            }
        });
        assert!(
            events.is_empty(),
            "a healthy stream of observations must emit no WARN at all; got {events:?}"
        );
    }

    /// The guard takes `&self` so that `act_greedy(&self, ..)` can call it and
    /// agents stay `Sync` for the evolution layer's parallel evaluation. This
    /// pins that property: it fails to compile, not at runtime, if the guard
    /// ever regains interior mutability that is not thread-safe.
    #[test]
    fn finite_obs_guard_is_sync_and_shareable() {
        fn assert_sync<T: Sync + Send>() {}
        assert_sync::<FiniteObsGuard>();

        let guard = Arc::new(FiniteObsGuard::ingestion("test/remember"));
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let guard = Arc::clone(&guard);
                std::thread::spawn(move || {
                    for _ in 0..250 {
                        assert!(!guard.admit(false), "every non-finite row is dropped");
                    }
                })
            })
            .collect();
        for handle in handles {
            handle.join().expect("worker thread must not panic");
        }
        assert_eq!(
            guard.count(),
            1000,
            "concurrent drops must all be counted exactly once"
        );
    }

    // -----------------------------------------------------------------
    // `tracing` capture harness
    //
    // Mirrors `ppo::policies::gaussian`'s: the schedule under test is a
    // property of the emitted events, and a latch/counter-only assertion
    // cannot distinguish "fires at 1, 10, 100" from "fires every time" once
    // the counter itself is the thing being asserted on. The subscriber is
    // the crate's one hand-rolled capture, in `test_support`: `tracing` is
    // already a direct dependency of this crate, so no capture dependency is
    // needed (rules §8).
    // -----------------------------------------------------------------

    /// The fields of one captured `tracing` event that the warnings are
    /// asserted on.
    #[derive(Debug, Clone, Default)]
    struct CapturedEvent {
        /// The structured `dropped` field: the running drop total.
        dropped: Option<u64>,
        /// The structured `skipped` field: the running skipped-update total
        /// emitted by [`FiniteLossGuard`].
        skipped: Option<u64>,
        /// The structured `site` field, e.g. `"test/remember"`.
        site: Option<String>,
        /// The rendered human-readable message.
        message: Option<String>,
    }

    /// Pulls the asserted fields out of an event's payload.
    struct FieldVisitor<'a>(&'a mut CapturedEvent);

    impl tracing::field::Visit for FieldVisitor<'_> {
        fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
            if field.name() == "site" {
                self.0.site = Some(value.to_owned());
            }
        }

        fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
            match field.name() {
                "dropped" => self.0.dropped = Some(value),
                "skipped" => self.0.skipped = Some(value),
                _ => {}
            }
        }

        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            let rendered = format!("{value:?}");
            match field.name() {
                "message" => self.0.message = Some(rendered),
                // Only reached if `site` ever stops being a `&'static str`;
                // strip the `Debug` quotes so assertions stay stable either way.
                "site" => self.0.site = Some(rendered.trim_matches('"').to_owned()),
                _ => {}
            }
        }
    }

    /// Runs `f` and returns the `WARN`-level events it emitted on this
    /// thread, in order.
    ///
    /// Through the crate's one capture
    /// ([`capture_events`](crate::test_support::capture_events)),
    /// whose docs say why a subscriber scoped to this thread would not do.
    fn capture_warnings(f: impl FnOnce()) -> Vec<CapturedEvent> {
        crate::test_support::capture_events(
            |event| {
                (*event.metadata().level() == tracing::Level::WARN).then(|| {
                    let mut captured = CapturedEvent::default();
                    event.record(&mut FieldVisitor(&mut captured));
                    captured
                })
            },
            f,
        )
    }

    #[test]
    fn test_with_action_buf_handles_inline_and_heap_widths() {
        for len in [
            0_u8,
            1,
            4,
            u8::try_from(INLINE_ACTION_BUF_CAP).expect("cap fits in u8"),
            u8::try_from(INLINE_ACTION_BUF_CAP + 1).expect("cap+1 fits in u8"),
            17,
        ] {
            let copied: Vec<f32> = with_action_buf(usize::from(len), |buf| {
                assert_eq!(
                    buf.len(),
                    usize::from(len),
                    "buffer length must match requested width"
                );
                assert!(
                    buf.iter().all(|&v| v == 0.0),
                    "with_action_buf must supply a zeroed slice"
                );
                for (i, dst) in buf.iter_mut().enumerate() {
                    let idx = u8::try_from(i).expect("index fits in u8");
                    *dst = f32::from(idx) + 0.5;
                }
                buf.to_vec()
            });
            let expected: Vec<f32> = (0..len).map(|i| f32::from(i) + 0.5).collect();
            assert_eq!(
                copied, expected,
                "with_action_buf must preserve written values for width {len}"
            );
        }
    }

    /// Pins `upload_rows` row order and element layout for both rank-2 feature
    /// observations and rank-4 image observations (#374).
    #[test]
    fn test_upload_rows_preserves_row_order_and_layout_for_rank2_and_rank4() {
        #[derive(Debug, Clone, Copy)]
        struct Obs2([f32; 3]);
        impl Observation for Obs2 {
            const SHAPE: &'static [usize] = &[3];
        }
        impl HostRow for Obs2 {
            fn write_host_row(&self, buf: &mut Vec<f32>) {
                buf.extend_from_slice(&self.0);
            }
        }

        #[derive(Debug, Clone, Copy)]
        struct ObsImg([f32; 8]);
        impl Observation for ObsImg {
            const SHAPE: &'static [usize] = &[2, 2, 2];
        }
        impl HostRow for ObsImg {
            fn write_host_row(&self, buf: &mut Vec<f32>) {
                buf.extend_from_slice(&self.0);
            }
        }

        let device = Device::flex();

        // Rank-2: 3 rows of 3 distinct elements.
        let rows2 = [
            Obs2([1.0, 2.0, 3.0]),
            Obs2([10.0, 20.0, 30.0]),
            Obs2([100.0, 200.0, 300.0]),
        ];
        let mut flat2 = Vec::new();
        for r in &rows2 {
            r.write_host_row(&mut flat2);
        }
        let t2: Tensor<2> = upload_rows::<Obs2, 2>(flat2, rows2.len(), &device);
        assert_eq!(t2.dims(), [3, 3], "rank-2 batch shape must be [3, 3]");
        let got2: Vec<f32> = t2.into_data().convert::<f32>().try_into_vec().expect("f32");
        assert_eq!(
            got2,
            vec![1.0, 2.0, 3.0, 10.0, 20.0, 30.0, 100.0, 200.0, 300.0],
            "rank-2 staged rows must preserve exact row and element order"
        );

        // Rank-4: 2 rows of [2, 2, 2] distinct elements.
        let rows4 = [
            ObsImg([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
            ObsImg([11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0]),
        ];
        let mut flat4 = Vec::new();
        for r in &rows4 {
            r.write_host_row(&mut flat4);
        }
        let t4: Tensor<4> = upload_rows::<ObsImg, 4>(flat4, rows4.len(), &device);
        assert_eq!(
            t4.dims(),
            [2, 2, 2, 2],
            "rank-4 batch shape must be [2, 2, 2, 2]"
        );
        let got4: Vec<f32> = t4.into_data().convert::<f32>().try_into_vec().expect("f32");
        assert_eq!(
            got4,
            vec![
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0,
                18.0,
            ],
            "rank-4 staged rows must preserve exact [batch, C, H, W] order"
        );
    }
}
