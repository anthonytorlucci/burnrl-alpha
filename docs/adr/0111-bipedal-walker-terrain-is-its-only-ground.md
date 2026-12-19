---
project: rlevo
status: active
type: decision
date: 2026-12-19
tags: [adr, decision, environments, box2d, bipedal-walker, terrain, termination, units]
---

# ADR 0111: The BipedalWalker's terrain is its only ground, in world units

## Status

**Accepted (2026-12-19).** Resolves issue #260. Supersedes nothing. It
settles what ADR [0040](0040-environment-config-error-and-terrain-output-contract.md)
left to the builder: that ADR's contract says a terrain point is in world
space, and says nothing of what `BipedalWalker` does with one.

`BipedalWalker::step` ends an episode in two cases it did not have before.
`RoughTerrain::default()` changes its `roughness` from `1.5` to `0.1`.

## Context

### Two grounds

`build_ground` laid a flat box 200 wide and 1 thick under the whole world,
its top level with the spawn pad's terrain line, and then one thin box per
pair of terrain points on top of it. A comment called the slab temporary.

### A division by 30

Every terrain point was divided by `SCALE = 30` before its segment was built.
`SCALE` converts the walker's dimensions, which are written in the reference
environment's pixels, into world units. The terrain generators do not write
pixels: their constants and docs are world units, and ADR 0040 says so.

Executed on `main` before this change, with a ray cast straight down:

| Where | Surface height | What was hit |
|---|---|---|
| Flat terrain | $-0.95$ | a terrain segment |
| The middle of a pit | $-1.0$ | the slab; the pit's floor was at $-1.017$ |
| The top of a stump | $-0.90$ | a terrain segment |
| Past the terrain's end, to $x = 100$ | $-1.0$ | the slab |

Against a walker whose hull is 0.8 wide, whose foot is 0.27 wide and whose
leg is 2.27 long:

- a pit was 0.067 deep and 0.067 to 0.167 wide, narrower than a foot, and
  floored by the slab;
- a stump was 0.05 tall;
- the course ran from $x = -0.33$ to $x = 6.33$, and the slab ran on from
  there.

`Hardcore` was not harder than `Flat` in any way a walker could feel.

### The reference environment

Read from Gymnasium's `main` on 2026-12-19, `bipedal_walker.py`:

- a terrain step is `14 / SCALE`, 0.467 world units, and the course is 200
  steps, 93 units;
- a pit is 4 steps deep, 1.87 units, and 3 or 4 steps wide; a stump is 1 or
  2 steps square;
- rough ground is a damped random walk whose height changes by a few
  hundredths of a unit per step;
- the episode is terminated with the fall's $-100$ when the hull's `x` is
  below 0, the left end of the terrain, and terminated with no penalty when
  it passes the right end.

## Decision

### 1. A terrain point is a world point

`build_ground` uses each point as it is, adding only `GROUND_Y` to its
height, so that a terrain height of 0 is the level the walker spawns on.
`SCALE` no longer touches the terrain. The shipped generators then build a
course from $x = -10$ to $x = 190$, pits 2 deep and 2 to 5 wide, and stumps
1.5 tall and 0.5 wide.

### 2. The terrain is the only ground

The slab is removed. The ground is one thin box per pair of distinct
consecutive points, centred on the line between them. A point given twice
builds nothing. There is nothing under the line and nothing past its ends.

### 3. Leaving the course ends the episode

With no slab, a hull past either end of the terrain has nothing under it.
`build_ground` records the first and last points' `x` as the course, and
`step` reads it:

- hull `x` below the first point's: a fall. `Terminated`, with the fall's
  $-100$.
- hull `x` above the last point's: the course is covered. `Terminated`, with
  no penalty.

A hull exactly over an end point is still on the course. Both rules are the
reference environment's. They apply to any `TerrainGenerator`, since they
read the points it returned.

### 4. `RoughTerrain`'s default roughness is 0.1

The default was `1.5`: heights drawn from $[-1.5, 1.5]$ at unit spacing.
Divided by 30 that was gravel. In world units it is a sawtooth with teeth up
to 3 high, taller than the walker's legs are long, under a variant the docs
call intermediate. At `0.1` neighbouring samples differ by at most 0.2 over
a unit, about 11 degrees, and the typical step is close to the reference's.
The generator and the meaning of `roughness` are unchanged, and
`RoughTerrain::new` accepts what it accepted.

## Consequences

- `Hardcore` has obstacles: a body over a pit falls 2 to its floor, which a
  test shows with a dropped ball.
- Every trajectory changes, `Flat` included. The spawn pad is the same
  height, but its segments are 1 long where they were 0.033, and contacts
  resolve differently at their joins. One test assumed which way an idle
  walker falls, and now measures the fall's penalty against the total
  before it.
- The default course is 200 long. At the default `max_steps` of 1600 and
  `dt` of 1/50 a walker has 32 seconds, so covering it needs more than 6
  units a second. The reference course is 93. This ADR does not change the
  length or the step cap.
- `lidar_range` defaults to 160 world units, where the reference's is
  `160 / SCALE`, about 5.3. With the course 6 long that was invisible. It is
  now a lidar that sees most of the course. This ADR does not change it.
- A custom `TerrainGenerator` written against the old behaviour, with
  coordinates 30 times too large to compensate, now builds what it says.
  None is known; the docs always said world units.

## Alternatives considered

- **Remove the slab and keep the division.** Rejected: the pits stay
  narrower than a foot, so the issue's complaint, that hardcore terrain is
  rough only to look at, stays true.
- **One terrain unit as one reference step, `14 / 30`.** It matches the
  reference's course length and spawn pad. Rejected: it makes a terrain
  point something other than a world point, against ADR 0040 and the
  generator docs, and adds a unit to explain.
- **A solid ground, each segment a polygon reaching down to a floor.** It
  cannot be tunnelled through. Rejected for now: a segment is 0.1 thick and
  a leg 0.27 wide, so passing through one in a step takes about 18 units a
  second, and a fall into a pit reaches about 6. The scene code draws
  cuboids only.
- **A polyline or heightfield collider.** A heightfield needs even spacing,
  which pits and stumps do not have. A polyline has no thickness at all.
- **A catch-all for a hull far below the terrain.** Not needed: between the
  end points there is always ground under the hull, and outside them the
  episode has ended.
