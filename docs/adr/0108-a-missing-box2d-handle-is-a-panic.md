---
project: rlevo
status: active
type: decision
date: 2026-12-16
tags: [adr, decision, box2d, environment, invariant, panic, rapier2d]
---

# ADR 0108: A Box2D handle that names nothing is a panic

## Status

**Accepted (2026-12-16).** Resolves issues #696 and #644. Supersedes nothing.
It adds to ADR [0039](0039-box2d-states-own-markov-dofs.md), which gave the
three Box2D states an `is_valid` invariant checked by a `debug_assert!`, the
check a release build did not have.

No public item is added, removed or renamed. No reachable behaviour changes:
the state this ADR is about cannot be reached through any public call.

## Context

Each of the three `rapier2d` environments builds its bodies and joints in one
function, keeps their handles in its state, and reads the world through those
handles on every step. Every such read was written to survive the handle
naming nothing:

| Read | What a missing body or joint became |
|------|-------------------------------------|
| `BipedalWalker` hull pose and velocity, joint angles and speeds | zeros in the observation |
| `BipedalWalker` lidar | ten readings of `1.0`, nothing in range |
| `BipedalWalker` hull position, for the reward | `0.0` |
| leg and hull contact, in `BipedalWalker` and `LunarLander` | `false` |
| `BipedalWalker` joint motors, `LunarLander` wind and engines, `CarRacing` controls | the action was dropped |
| `LunarLander` pose and velocity | a lander at the origin, at rest |
| `LunarLander` position, for the bounds test | the origin |
| `CarRacing` car position and heading | the origin, heading zero |
| `CarRacing` wheel mass and inertia | that wheel left out of the sum |

There were 25 such reads. Each fallback is a value the simulation can also
produce honestly, so nothing downstream could tell a broken world from a real
one: the episode went on, and the policy was trained on an observation of a
body that was not there.

The one check was `debug_assert!(self.state.is_valid())` at the end of `reset`
and `step` (ADR 0039). It compares each handle with `invalid()`, so it sees a
handle that was never set and not one that names a body since removed, and a
release build does not run it.

`LunarLander::hull_in_contact` documented its fallback as deliberate: "a
missing body degrades to `false` (never panics) per the
never-panic-on-runtime-data rule." The rule it cites does not apply. A handle
is not runtime data. No caller supplies one, no config field holds one, and
none is deserialized: each is written by the environment's own build function
and read by the same type.

The state cannot be reached today. Every constructor builds the world before
it returns, every `reset` rebuilds it and sets every handle, and nothing
removes a body or a joint in between.

## Decision

### 1. A handle that names nothing is a programming error, and panics

`docs/rules.md` permits a panic for a programming error and forbids one for
user-supplied runtime data. A missing body is the first kind. The lookups
panic, in every build profile, with a message that names the invariant.

### 2. The lookups are five crate-internal methods on `RapierWorld`

`body`, `body_mut`, `joint`, `joint_mut` and `body_is_in_contact`, each
`pub(crate)`. The first four return the item or panic. The fifth answers for
the body's first collider and also panics if the body has none; every body
the environments ask about for contact has exactly one.

The environments call these and nothing else to read a body or a joint by a
handle they hold. The public `bodies`, `bodies_mut`, `joints` and `joints_mut`
are unchanged.

### 3. The drawing helpers keep their fallbacks

`cuboid_outlines` and `body_point` take any handle and return nothing for one
that names no body. They are general helpers over a world, tested with a
missing body, and a scene that omits a part is not a number a policy learns
from. A `scene` still panics where it reads a body through the lookups of
decision 2.

### 4. `is_valid` and its assertions stay

They check more than handles: that the last observation is finite, and
`CarRacing`'s tile counts. For handles they are now the weaker check and are
left as they are.

## Consequences

- A build function that fails to create a body, or a future change that
  removes one mid-episode, stops the run at the first read with the invariant
  named, in release as in debug. It no longer trains on zeros.
- `Environment::step` of the four environments has a panic it did not have.
  It is a row in the panic contracts table of `docs/rules.md`, beside
  `Slot::get`, the other row whose condition is a state reached only through
  an earlier programming error.
- The reads are shorter. Twenty-five `if let`, `map_or`, `and_then` and
  `unwrap_or_default` forms are gone, and with them the indentation each put
  around the code that used the body.
- Trajectories do not change: with every handle valid, each lookup returns
  what the fallible one returned.

## Alternatives considered

**Return an `EnvironmentError`.** The issue offers a new variant,
`SimulationDiverged`. It would be a public addition to `rlevo-core` for a
state no public call reaches, every driver would have to decide what to do
with an error that means "the library has a bug", and the name is wrong: a
diverged simulation is a real state with its own rule (ADR 0107), and this is
not one.

**Fold it into the diverged-step rule.** Issue #644 offers this. ADR 0107
ends the episode as `Terminated` on a non-finite world, because a diverged
world is an outcome of the dynamics under some valid config. A missing body
is not an outcome of the dynamics. Reporting it as `Terminated` would hide a
bug as an ordinary episode end, which is what the fallbacks did.

**Keep the fallbacks and rely on the `debug_assert!`.** This is what ADR 0039
left. Training runs are release builds.

**`debug_assert!` on presence beside each fallback.** The same gap, at 25
sites.

## References

- Issues #696 and #644.
- ADR [0039](0039-box2d-states-own-markov-dofs.md): the state structs and
  their `is_valid` invariants.
- ADR [0107](0107-a-diverged-box2d-step-terminates-the-episode.md): the rule
  for a world that is present and not finite.
- `docs/rules.md`, the panic contracts table.
- `crates/rlevo-environments/src/box2d/physics.rs`: the five lookups.
