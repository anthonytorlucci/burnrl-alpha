---
project: rlevo
status: active
type: decision
date: 2026-12-16
tags: [adr, decision, locomotion, environment, invariant, panic, rapier3d]
---

# ADR 0109: A locomotion body handle that names nothing is a panic

## Status

**Accepted (2026-12-16).** Resolves issue #977. Supersedes nothing. It
carries ADR [0108](0108-a-missing-box2d-handle-is-a-panic.md)'s rule from the
`rapier2d` environments to the four `rapier3d` ones.

No public item is added, removed or renamed. Three public functions gain a
panic: `Rapier3DBackend::get_pose`, `get_vel` and `contact_force`. No call an
environment makes reaches it.

## Context

The four locomotion environments build their bodies in one function, keep the
handles in their state, and read the world through those handles on every
step. Eight reads were written to survive a handle naming nothing:

| Read | What a missing body became |
|------|----------------------------|
| `Rapier3DBackend::get_pose` | a body at the origin, upright |
| `Rapier3DBackend::get_vel` | a body at rest |
| `Rapier3DBackend::contact_force` | no contact: `[0.0; 6]` |
| the cart force in `InvertedPendulum` and `InvertedDoublePendulum` | the action was dropped |
| the two joint torques and the drag in `Swimmer` | the torque or the drag was dropped |

`contact_force` had a ninth: a contact pair naming a collider the world did
not hold used the contact's local point as if it were a world point, and
summed a torque about the wrong arm.

Each fallback is a value the simulation also produces honestly. An upright
body at rest at the origin is what an `InvertedPendulum` reset with no noise
looks like, so a policy would have been trained on a body that was not there
and nothing downstream could have told.

The state cannot be reached through an environment. Every constructor builds
the world before it returns, every `reset` rebuilds it and writes every
handle, and nothing removes a body in between. The three backend functions
are public, so an outside caller can pass them a handle of their own; the
only ones such a caller can make are `RigidBodyHandle::invalid()` and a
handle from raw parts, since no public call adds a body to a
`Rapier3DWorld`.

`Reacher` already treated its joints this way. `apply_joint_torque` returns
`BackendError::InvalidJointHandle`, and `Reacher::step` calls `expect` on it,
citing the programming-error rule.

The same issue reported that these functions pass a non-finite pose or
impulse through. That half is ADR
[0106](0106-a-diverged-locomotion-step-terminates-the-episode.md)'s: an
environment ends the episode on a non-finite observation or reward term, and
every value these functions return reaches one of the two.

## Decision

### 1. A body handle that names nothing is a programming error, and panics

`docs/rules.md` permits a panic for a programming error and forbids one for
user-supplied runtime data. A handle is not runtime data: no config field
holds one and none is deserialized. The lookups panic in every build profile,
with a message that names the invariant.

### 2. The lookups are two crate-internal methods on `Rapier3DWorld`

`body` and `body_mut`, each `pub(crate)`, return the body or panic. The
environments and the three backend functions read a body through these and
nothing else. `bodies` and `bodies_mut`, which handed out the whole set, are
removed; they were crate-internal, and with the lookups in place no caller
was left.

### 3. `contact_force` panics on a contact pair with a missing collider

The collider is one of the queried body's own, and the body was just found.
A world that holds the body and not its collider is broken in the same way.

### 4. `apply_joint_torque` keeps its `Result`

It has two failures, and one of them, a joint that is not revolute, is a
fact about the joint a caller may want to branch on. `Reacher` goes on
calling `expect` on it.

### 5. The backend does not filter a non-finite value

It reports what the world holds. Sanitising to zero, as the issue offers for
`contact_force`, would turn a diverged step into a calm one and hide it from
the check that ends the episode.

## Consequences

- A build function that fails to create a body, or a later change that
  removes one mid-episode, stops the run at the first read, in release as in
  debug.
- `Environment::step` of the four environments has a panic it did not have,
  documented on each and listed in the panic contracts table of
  `docs/rules.md`.
- Trajectories do not change: with every handle valid, each lookup returns
  what the fallible read returned.

## Alternatives considered

**Return `Option` or `Result` from the three functions.** The triage of the
issue notes that the trait which once made this disruptive is gone. It would
still put an error path on every observation read for a state no environment
reaches, and each environment would answer it with `expect`.

**A `debug_assert!` beside each fallback.** Training runs are release builds.

**A `Rapier3DWorld::is_healthy` scan for non-finite bodies.** ADR 0106's
check on the observation and the reward terms already ends the episode, and
sees exactly the values a policy would have been given.

## References

- Issue #977.
- ADR [0108](0108-a-missing-box2d-handle-is-a-panic.md): the same rule for
  the `rapier2d` environments.
- ADR [0106](0106-a-diverged-locomotion-step-terminates-the-episode.md): the
  rule for a world that is present and not finite.
- `docs/rules.md`, the panic contracts table.
- `crates/rlevo-environments/src/locomotion/backend/rapier3d.rs`: the two
  lookups.
