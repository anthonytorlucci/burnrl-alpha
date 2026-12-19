---
project: rlevo
status: active
type: decision
date: 2026-12-19
tags: [adr, decision, environments, box2d, bipedal-walker, reward, termination, physics, lidar]
---

# ADR 0112: The BipedalWalker grips, has joint stops, and is paid as the reference is

## Status

**Accepted (2026-12-19).** Supersedes nothing. It follows ADR
[0111](0111-bipedal-walker-terrain-is-its-only-ground.md), which gave the
walker a full-size course and left open whether a walker could cover it.

`BipedalWalker::step` loses one way of ending an episode. Its reward, its
default `lidar_range` and its joint-angle observations change.

## Context

With the course at full size, no learner learned to walk. SAC at a million
steps and CMA-ES at a million steps each learned the same thing: throw the
hull two to four units forward and fall. Of 625 constant-action policies,
none stayed up for 400 steps.

The walker differed from the reference environment, Gymnasium's
`BipedalWalker-v3`, in ways that each work against a gait.

| | Here | Reference |
|---|---|---|
| Ground friction | the hull's coefficient, 0.1 | 2.5 |
| Grip of a foot on the ground | 0.15, the mean of 0.2 and 0.1 | 0.71, the geometric mean of 0.2 and 2.5 |
| Joint stops | none | hip −0.8 to 1.1, knee −1.6 to −0.1 |
| Motor | a damper of gain 80 | reaches its speed unless the torque cap stops it |
| A fall costs | 100, what 2 units of progress pay | 100, what 23 units pay |
| Ends an episode | a total reward below −100 | nothing of the kind |
| Lidar range | 160 world units | 160 / 30, about 5.3 |

Three of these were measured rather than read:

- **The total.** The control cost was `$0.3 \sum a_i^2$`, up to 1.2 a
  step, so a walker at full effort reached a total of −100 in 84 steps
  unless it also moved faster than 1.2 units a second. A learner's first
  policies are near full effort.
- **The fall.** A unit of progress paid 50 and a fall cost 100, so a lunge
  of more than two units that ended in a fall came out ahead of standing.
  Every learner found it.
- **The joints.** A knee folded through three radians either way. The
  joint-angle observation is the difference of two body angles, each in
  `$(-\pi, \pi]$`, so it also jumped by a turn: a hip at 1.1 read as −5.18
  once the hull had tipped past the back of the circle.

## Decision

1. **The terrain has its own friction, 1.2.** Rapier takes the mean of two
   coefficients where Box2D takes the geometric mean, so 1.2 against the
   default `leg_friction` of 0.2 gives a foot the reference's grip, 0.7.
   It is a constant. `hull_friction` is the hull's again and no longer
   sets the ground.
2. **Hips and knees have the reference's stops.** A knee bends one way and
   never quite straightens. The walker is still built with straight legs,
   as the reference's is, and the first steps bring the knees inside.
3. **The motor's gain is `1e5`,** high enough that the gain is not what
   limits the motor. `motors_torque` stays the cap and nothing else.
4. **The reward has the reference's weights.**

   $$\text{reward} = \frac{130}{30}\,\Delta x - 0.028 \sum_i |a_i|$$

   and a fall takes 100 from its step. `$\Delta x$` is still the distance
   the hull moved over the step.
5. **A low total does not end an episode.** The running total had no other
   reader and is removed from the environment.
6. **`lidar_range` defaults to `160 / 30`.**
7. **A joint's observed angle is taken back into `$(-\pi, \pi]$`.**

## What is not changed

- **What an action means.** Here a component is a target speed, at the
  torque cap. In the reference it is a torque, at full speed. Trained on
  one seed with everything above in place, SAC walked 100 units in 200,000
  steps with speed commands and did not move with torque commands; at
  400,000 it walked 131 against 54.
- **The reward's two other terms.** The reference also pays for a level
  hull, `$-5\,\Delta|\theta|$`, and replaces a fall's reward with −100
  where this subtracts 100. A gait is learned without either.
- **The hull.** It is 0.8 by 0.47 and weighs 1.9, where the reference's is
  2.13 by 0.57 and weighs 5.4.
- **The scale of the velocity and knee observations**, and the lidar's
  fan, which here sweeps from straight down to straight up.
- **The course's length and the step cap.**

## Consequences

- Every trajectory and every return changes. A return is on the
  reference's scale: about 4.3 a unit.
- A walker can be trained. On one seed, on an Apple M2 Pro with the Flex
  backend, SAC at its defaults covered 100 units of the flat course in a
  1600-step episode after 200,000 steps, at 3.1 units a second, and 131
  after 400,000, at 4.1, without a fall. Before, the best of any run was
  3.9 units and a fall.
- The default course is still not covered: it takes 5.94 units a second.
  Whether a walker can reach that is the next measurement, over more seeds
  and steps, and the course's length is decided after it.
- An idle walker no longer stands. Its knees settle against their stops,
  which leaves it off balance, and it falls in about 120 steps. The
  reference's idle walker is limp and falls sooner.
- The motor is still soft under load: at any gain the solver closes about
  half of a free leg's speed error in a step. That is rapier's solver at
  its default iterations, and more iterations were not needed for a gait.
- The lidar's shallow rays read nothing on flat ground: at 5.3 the ground
  is in range of the four steepest.
- An episode that goes nowhere now runs to `max_steps`.

## Alternatives considered

- **Change the reward and leave the physics, or the reverse.** Each was
  trained alone. With the reward alone SAC stood and covered 0.2 units;
  with the physics alone it covered −0.9. Both are needed.
- **A `ground_friction` field on the config.** Rejected for now: nothing
  asks for another value, and a constant adds nothing public.
- **The reference's torque commands.** Not adopted, for the measurement
  above. It is the largest remaining difference in what an action means,
  and a second seed could reverse it.
- **More solver iterations, or rapier's force-based motor,** to make an
  idle walker stand. Twelve iterations moved its fall from step 117 to
  131, and the force-based motor changed nothing. Standing still is not
  what the environment is for.
