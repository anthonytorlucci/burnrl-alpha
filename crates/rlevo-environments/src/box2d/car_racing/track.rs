//! Procedural track generation for the `CarRacing` environment.
//!
//! Each call to [`Track::generate`] builds a closed-loop road that does not
//! cross itself by:
//!
//! 1. Placing `track_n_checkpoints` control points uniformly around a circle of
//!    radius 30 world units.
//! 2. Perturbing each point's angle (`$\pm 0.4$` rad) and radius (`$\times 0.7\text{–}1.3$`) with the
//!    seeded RNG.
//! 3. Fitting a Catmull-Rom spline through the control points (5 samples per
//!    segment) to produce a smooth centreline.
//! 4. Keeping the centreline only if it does not meet itself. A rejected one
//!    is drawn again from step 2 with a weaker perturbation, so how many
//!    draws a track consumes from the RNG depends on the seed.
//! 5. Extruding each consecutive centreline pair into a quad [`TrackTile`]
//!    perpendicular to the road direction. Every third tile is coloured white
//!    (kerb); the rest are grey (asphalt).
//!
//! The centreline is simple. The road has a width, and on the inside of a
//! tight bend neighbouring tiles can still overlap.
//!
//! Tile-visit detection uses a nearest-centre scan ([`Track::nearest_tile`]),
//! not physics contacts, so it works even when the car body overlaps multiple
//! tiles simultaneously.

use rand::RngExt;
use rand::rngs::StdRng;

use super::config::CarRacingConfig;

/// A single quad tile of road surface.
#[derive(Debug, Clone)]
pub struct TrackTile {
    /// Four world-space corners of the tile quad (winding: CCW).
    pub vertices: [[f32; 2]; 4],
    /// World-space centroid of the quad, precomputed once at generation time so
    /// [`Track::nearest_tile`] need not recompute it on every comparison.
    pub centre: [f32; 2],
    /// RGB colour for rendering.
    pub color: [u8; 3],
    /// Whether this tile has been visited by the car.
    pub visited: bool,
}

/// A closed-loop procedurally generated racing track.
#[derive(Debug, Clone)]
pub struct Track {
    /// Road surface tiles making up the full closed loop (CCW winding).
    pub tiles: Vec<TrackTile>,
    /// World-space spawn position `[x, y]` at the start of the centreline.
    pub start_pos: [f32; 2],
    /// Track heading angle at the spawn position (radians, from `atan2`).
    pub start_angle: f32,
}

/// The fewest control points that enclose an area. One gives a point and two
/// a line traced out and back.
pub(super) const MIN_CHECKPOINTS: usize = 3;

/// The radius of the circle the control points are scattered about, in world
/// units.
const RADIUS: f32 = 900.0 / 30.0;

/// How far a control point's angle is moved from its place on the circle, in
/// radians either way, at full strength.
const ANGLE_JITTER: f32 = 0.4;

/// How far a control point's radius is scaled from [`RADIUS`], as a fraction
/// either way, at full strength.
const RADIUS_JITTER: f32 = 0.3;

/// Centreline points sampled along each spline segment.
const SAMPLES_PER_SEGMENT: usize = 5;

/// How many times a rejected track is drawn again, each time with the
/// perturbation one step weaker, before the unperturbed circle is used.
const SHRINK_STEPS: u8 = 16;

/// The shortest step between two centreline points a track may have, in
/// world units. A shorter one has no direction to build a tile across.
const MIN_SEGMENT: f64 = 1e-3;

impl Track {
    /// Generate a randomised closed-loop track that does not cross itself.
    ///
    /// Algorithm:
    /// 1. Place N control points uniformly around a circle, N being
    ///    `track_n_checkpoints`.
    /// 2. Perturb each point's angle and radius.
    /// 3. Use Catmull-Rom interpolation to produce the centreline.
    /// 4. Keep the centreline if it does not meet itself. If
    ///    it does, draw again from step 2 with a weaker perturbation.
    /// 5. Tesselate into `TrackTile` quads.
    ///
    /// Step 4 is what makes the loop simple. Neither the order of the control
    /// points nor their spacing does: the spline loops back on itself wherever
    /// two neighbours are close in angle and far apart in radius. About a
    /// third of the tracks drawn at the default config are rejected at full
    /// strength.
    ///
    /// The generator always returns. Each rejection weakens the perturbation
    /// by one of sixteen equal steps, and after the last the control
    /// points are left on the circle, which no draw can spoil.
    ///
    /// A `track_n_checkpoints` below three is read as three.
    /// [`CarRacingConfig::validate`](rlevo_core::config::Validate::validate)
    /// refuses such a config, and this function does not validate, so a
    /// caller that skips validation still gets a track with an area.
    #[must_use]
    pub fn generate(config: &CarRacingConfig, rng: &mut StdRng) -> Self {
        Self::generate_counted(config, rng).0
    }

    /// [`generate`](Self::generate), and how many times the perturbation was
    /// weakened before a track was kept: zero for a track kept at full
    /// strength, [`SHRINK_STEPS`] for the unperturbed circle.
    fn generate_counted(config: &CarRacingConfig, rng: &mut StdRng) -> (Self, u8) {
        let n = config.track_n_checkpoints.max(MIN_CHECKPOINTS);
        let half_width = config.track_width / 2.0 / 30.0;
        for step in 0..SHRINK_STEPS {
            let shrink = f32::from(step) / f32::from(SHRINK_STEPS);
            let centreline = centreline(&perturbed_points(n, shrink, rng));
            if is_simple(&centreline) {
                return (Self::from_centreline(&centreline, half_width), step);
            }
        }
        let circle = centreline(&circle_points(n));
        (Self::from_centreline(&circle, half_width), SHRINK_STEPS)
    }

    /// Extrudes each consecutive pair of centreline points into a quad tile
    /// across the road's direction. Every third tile is a kerb.
    fn from_centreline(centreline: &[[f32; 2]], half_width: f32) -> Self {
        const ROAD: [u8; 3] = [102, 102, 102];
        const KERB: [u8; 3] = [255, 255, 255];

        let count = centreline.len();
        let tiles = (0..count)
            .map(|i| {
                let from = centreline[i];
                let to = centreline[(i + 1) % count];
                let (dx, dy) = (to[0] - from[0], to[1] - from[1]);
                // A kept track has no step shorter than `MIN_SEGMENT`. The
                // floor is for the unperturbed circle at a checkpoint count so
                // large that neighbouring samples coincide in `f32`: the tile
                // then has no width, and is not `NaN`.
                let len = (dx * dx + dy * dy).sqrt().max(1e-6);
                // The unit normal to the road's direction.
                let (nx, ny) = (-dy / len, dx / len);
                let vertices = [
                    [from[0] + nx * half_width, from[1] + ny * half_width],
                    [from[0] - nx * half_width, from[1] - ny * half_width],
                    [to[0] - nx * half_width, to[1] - ny * half_width],
                    [to[0] + nx * half_width, to[1] + ny * half_width],
                ];
                let cx = vertices.iter().map(|v| v[0]).sum::<f32>() / 4.0;
                let cy = vertices.iter().map(|v| v[1]).sum::<f32>() / 4.0;
                TrackTile {
                    vertices,
                    centre: [cx, cy],
                    color: if i % 3 == 0 { KERB } else { ROAD },
                    visited: false,
                }
            })
            .collect();

        let start_pos = centreline[0];
        let dx = centreline[1][0] - centreline[0][0];
        let dy = centreline[1][1] - centreline[0][1];
        Self {
            tiles,
            start_pos,
            start_angle: dy.atan2(dx),
        }
    }

    /// Return the index of the tile closest to `pos`.
    ///
    /// Reads each tile's precomputed [`centre`](TrackTile::centre) rather than
    /// recomputing the centroid inside the comparison.
    #[must_use]
    pub fn nearest_tile(&self, pos: [f32; 2]) -> Option<usize> {
        self.tiles
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                let da = dist2(pos, a.centre);
                let db = dist2(pos, b.centre);
                da.total_cmp(&db)
            })
            .map(|(i, _)| i)
    }
}

/// `n` control points scattered about the circle: each one's angle moved by
/// up to [`ANGLE_JITTER`] and its radius scaled by up to [`RADIUS_JITTER`],
/// both weakened by `shrink`, which is `0.0` for full strength and below
/// `1.0`.
///
/// Every angle is drawn before any radius. At `shrink == 0.0` the draws and
/// the arithmetic are the ones the generator has always made, so a track kept
/// at full strength is the track that seed gave before rejection existed.
// Justified: `n` is a checkpoint count, far below the 2^24 an `f32` holds exactly.
#[allow(clippy::cast_precision_loss)]
fn perturbed_points(n: usize, shrink: f32, rng: &mut StdRng) -> Vec<[f32; 2]> {
    let jitter = ANGLE_JITTER * (1.0 - shrink);
    let (low, high) = (
        1.0 - RADIUS_JITTER + RADIUS_JITTER * shrink,
        1.0 + RADIUS_JITTER - RADIUS_JITTER * shrink,
    );
    let angles: Vec<f32> = (0..n)
        .map(|i| {
            let base = std::f32::consts::TAU * i as f32 / n as f32;
            base + rng.random_range(-jitter..=jitter)
        })
        .collect();
    let radii: Vec<f32> = (0..n)
        .map(|_| RADIUS * rng.random_range(low..=high))
        .collect();
    angles
        .iter()
        .zip(&radii)
        .map(|(angle, radius)| [radius * angle.cos(), radius * angle.sin()])
        .collect()
}

/// `n` control points evenly spaced on the circle, with no draw made.
// Justified: `n` is a checkpoint count, far below the 2^24 an `f32` holds exactly.
#[allow(clippy::cast_precision_loss)]
fn circle_points(n: usize) -> Vec<[f32; 2]> {
    (0..n)
        .map(|i| {
            let angle = std::f32::consts::TAU * i as f32 / n as f32;
            [RADIUS * angle.cos(), RADIUS * angle.sin()]
        })
        .collect()
}

/// The closed Catmull-Rom spline through `points`, sampled
/// [`SAMPLES_PER_SEGMENT`] times between each point and the next.
// Justified: `SAMPLES_PER_SEGMENT` and the sample index are single digits.
#[allow(clippy::cast_precision_loss)]
fn centreline(points: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let count = points.len();
    let mut samples = Vec::with_capacity(count * SAMPLES_PER_SEGMENT);
    for i in 0..count {
        let p0 = points[(i + count - 1) % count];
        let p1 = points[i];
        let p2 = points[(i + 1) % count];
        let p3 = points[(i + 2) % count];
        for sample in 0..SAMPLES_PER_SEGMENT {
            let t = sample as f32 / SAMPLES_PER_SEGMENT as f32;
            samples.push([
                catmull_rom(p0[0], p1[0], p2[0], p3[0], t),
                catmull_rom(p0[1], p1[1], p2[1], p3[1], t),
            ]);
        }
    }
    samples
}

/// Whether the closed polyline `points` is a simple loop: no two of its steps
/// meet anywhere but at the point two neighbours share, and none is shorter
/// than [`MIN_SEGMENT`].
///
/// The test errs toward `false`. Two steps that only touch, or that lie
/// along one line, count as meeting, and a `NaN` anywhere fails it.
///
/// Steps are compared in order of their left ends, and each only with those
/// that begin before it ends, so the cost follows the number of steps that
/// overlap in `x`. For a loop that is a handful per step. Comparing every
/// pair would be quadratic in a checkpoint count no config bounds.
fn is_simple(points: &[[f32; 2]]) -> bool {
    let count = points.len();
    let step = |i: usize| -> ([f64; 2], [f64; 2]) {
        let (from, to) = (points[i], points[(i + 1) % count]);
        (
            [f64::from(from[0]), f64::from(from[1])],
            [f64::from(to[0]), f64::from(to[1])],
        )
    };
    // Twice the signed area of the triangle `o`, `a`, `b`: which side of the
    // line through `o` and `a` the point `b` is on.
    let side = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };

    let mut spans = Vec::with_capacity(count);
    for i in 0..count {
        let (from, to) = step(i);
        let length = (to[0] - from[0]).hypot(to[1] - from[1]);
        if length.is_nan() || length < MIN_SEGMENT {
            return false;
        }
        spans.push((from[0].min(to[0]), from[0].max(to[0]), i));
    }
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));

    for (at, &(_, right, i)) in spans.iter().enumerate() {
        for &(left, _, j) in &spans[at + 1..] {
            if left > right {
                break;
            }
            let neighbours = (i + 1) % count == j || (j + 1) % count == i;
            if neighbours {
                continue;
            }
            let ((a, b), (p, q)) = (step(i), step(j));
            let apart = side(p, q, a) * side(p, q, b) > 0.0 || side(a, b, p) * side(a, b, q) > 0.0;
            if !apart {
                return false;
            }
        }
    }
    true
}

/// Evaluates one dimension of a Catmull-Rom spline at parameter `$t \in [0, 1)$`.
fn catmull_rom(p0: f32, p1: f32, p2: f32, p3: f32, t: f32) -> f32 {
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t * t
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t * t * t)
}

fn dist2(a: [f32; 2], b: [f32; 2]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    dx * dx + dy * dy
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    /// Generates a track with the given seed using default config.
    fn make_track(seed: u64) -> Track {
        let cfg = CarRacingConfig::default();
        let mut rng = StdRng::seed_from_u64(seed);
        Track::generate(&cfg, &mut rng)
    }

    #[test]
    fn test_tile_count() {
        let track = make_track(0);
        assert!(
            track.tiles.len() >= 50,
            "track must have at least 50 tiles, got {}",
            track.tiles.len()
        );
    }

    #[test]
    fn test_tile_vertices_count() {
        let track = make_track(1);
        for tile in &track.tiles {
            assert_eq!(tile.vertices.len(), 4);
        }
    }

    /// Two tracks from one seed are the same track, tile for tile. Seed 0
    /// is one the generator has to draw more than once.
    #[test]
    fn test_determinism() {
        for seed in [0, 42] {
            let (a, b) = (make_track(seed), make_track(seed));
            assert_eq!(a.tiles.len(), b.tiles.len(), "seed {seed}: tile count");
            for (ta, tb) in a.tiles.iter().zip(b.tiles.iter()) {
                assert!(
                    ta.vertices == tb.vertices,
                    "seed {seed}: the same seed gives the same tiles"
                );
            }
        }
    }

    fn track_with(checkpoints: usize, seed: u64) -> (Track, u8) {
        let cfg = CarRacingConfig {
            track_n_checkpoints: checkpoints,
            ..CarRacingConfig::default()
        };
        Track::generate_counted(&cfg, &mut StdRng::seed_from_u64(seed))
    }

    /// The centreline a track was built from, read back from its tiles: the
    /// middle of each tile's leading edge.
    fn centreline_of(track: &Track) -> Vec<[f32; 2]> {
        track
            .tiles
            .iter()
            .map(|tile| {
                let [left, right, ..] = tile.vertices;
                [
                    f32::midpoint(left[0], right[0]),
                    f32::midpoint(left[1], right[1]),
                ]
            })
            .collect()
    }

    /// How many pairs of steps of the closed polyline cross, by comparing
    /// every pair. The reference `is_simple` is checked against.
    fn crossings(points: &[[f32; 2]]) -> usize {
        let count = points.len();
        let at = |i: usize| {
            [
                f64::from(points[i % count][0]),
                f64::from(points[i % count][1]),
            ]
        };
        let side = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| {
            (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
        };
        let mut found = 0;
        for i in 0..count {
            for j in (i + 2)..count {
                if i == 0 && j == count - 1 {
                    continue;
                }
                let (a, b, p, q) = (at(i), at(i + 1), at(j), at(j + 1));
                if side(p, q, a) * side(p, q, b) < 0.0 && side(a, b, p) * side(a, b, q) < 0.0 {
                    found += 1;
                }
            }
        }
        found
    }

    fn shortest_step(points: &[[f32; 2]]) -> f32 {
        (0..points.len())
            .map(|i| dist2(points[i], points[(i + 1) % points.len()]).sqrt())
            .fold(f32::MAX, f32::min)
    }

    /// No generated track crosses itself, at any checkpoint count. A third
    /// of the default config's tracks used to, seed 0 among them.
    #[test]
    fn test_track_generate_never_crosses_itself() {
        for checkpoints in [3, 4, 7, 12, 24, 48] {
            for seed in 0..300 {
                let (track, _) = track_with(checkpoints, seed);
                let centreline = centreline_of(&track);
                assert_eq!(
                    track.tiles.len(),
                    checkpoints * SAMPLES_PER_SEGMENT,
                    "{checkpoints} checkpoints, seed {seed}: one tile per sample"
                );
                assert_eq!(
                    crossings(&centreline),
                    0,
                    "{checkpoints} checkpoints, seed {seed}: the centreline crosses itself"
                );
            }
        }
    }

    /// Every tile has a length and the road's full width, so none is the
    /// collapsed quad a pair of coincident centreline points used to give.
    #[test]
    fn test_track_generate_gives_every_tile_a_length_and_a_width() {
        let width = CarRacingConfig::default().track_width / 30.0;
        for checkpoints in [3, 12, 48] {
            for seed in 0..100 {
                let (track, _) = track_with(checkpoints, seed);
                assert!(
                    shortest_step(&centreline_of(&track)) > 0.9e-3,
                    "{checkpoints} checkpoints, seed {seed}: a tile has no length"
                );
                for (i, tile) in track.tiles.iter().enumerate() {
                    let across = dist2(tile.vertices[0], tile.vertices[1]).sqrt();
                    assert!(
                        (across - width).abs() < 1e-3,
                        "{checkpoints} checkpoints, seed {seed}, tile {i}: \
                         {across} wide, not {width}"
                    );
                }
            }
        }
    }

    /// A track that does not cross itself at full strength is kept as drawn,
    /// so those seeds give the track they always gave. Seed 1 is one, and
    /// its start is pinned here; seed 0 is not.
    #[test]
    fn test_track_generate_keeps_a_sound_track_as_first_drawn() {
        let (track, steps) = track_with(12, 1);
        assert_eq!(steps, 0, "seed 1 is kept at full strength");
        // The values the generator gave for this seed before it rejected
        // anything. The tolerance is for `sin` and `cos`, which differ in
        // their last bits between platforms.
        for (got, pinned) in [
            (track.start_pos[0], 34.072_53),
            (track.start_pos[1], 9.062_644),
            (track.start_angle, 2.154_615_6),
        ] {
            assert!(
                (got - pinned).abs() < 1e-4,
                "seed 1's start: {got} is not {pinned}"
            );
        }

        let (_, steps) = track_with(12, 0);
        assert!(
            steps > 0,
            "seed 0's first draw crosses itself and is drawn again"
        );

        let kept = (0..500).filter(|seed| track_with(12, *seed).1 == 0).count();
        assert!(
            (300..=400).contains(&kept),
            "about two thirds of default tracks are kept at full strength, got {kept} of 500"
        );
    }

    /// The circle the generator falls back on is a track it would keep, at
    /// every checkpoint count from the fewest up, so the generator's last
    /// resort is sound. No seed tried reaches it.
    #[test]
    fn test_track_generate_last_resort_is_a_sound_track() {
        for checkpoints in MIN_CHECKPOINTS..=64 {
            let circle = centreline(&circle_points(checkpoints));
            assert!(
                is_simple(&circle),
                "the {checkpoints}-point circle is simple"
            );
            assert_eq!(
                crossings(&circle),
                0,
                "the {checkpoints}-point circle crosses"
            );
        }
        for checkpoints in [3, 12, 24, 48] {
            for seed in 0..300 {
                let (_, steps) = track_with(checkpoints, seed);
                assert!(
                    steps < SHRINK_STEPS,
                    "{checkpoints} checkpoints, seed {seed}: fell back on the circle"
                );
            }
        }
    }

    /// Each rejection draws from a narrower range, and every step's range is
    /// one the RNG accepts: the last step's is still not empty.
    #[test]
    fn test_perturbed_points_stay_within_the_weakened_range() {
        for step in 0..SHRINK_STEPS {
            let shrink = f32::from(step) / f32::from(SHRINK_STEPS);
            let (low, high) = (
                RADIUS * (1.0 - RADIUS_JITTER * (1.0 - shrink)),
                RADIUS * (1.0 + RADIUS_JITTER * (1.0 - shrink)),
            );
            let mut rng = StdRng::seed_from_u64(u64::from(step));
            for point in perturbed_points(64, shrink, &mut rng) {
                let radius = point[0].hypot(point[1]);
                assert!(
                    radius >= low - 1e-3 && radius <= high + 1e-3,
                    "step {step}: radius {radius} is outside {low}..={high}"
                );
            }
        }
    }

    /// A count below three is read as three, so a caller that skips
    /// validation gets a track with an area and not a point or a line.
    #[test]
    fn test_track_generate_reads_too_few_checkpoints_as_three() {
        let (three, _) = track_with(3, 7);
        for checkpoints in [0, 1, 2] {
            let (track, _) = track_with(checkpoints, 7);
            assert_eq!(
                track.tiles.len(),
                three.tiles.len(),
                "{checkpoints} checkpoints"
            );
            assert!(
                track
                    .tiles
                    .iter()
                    .zip(&three.tiles)
                    .all(|(a, b)| a.vertices == b.vertices),
                "{checkpoints} checkpoints give the three-checkpoint track"
            );
        }
    }

    #[test]
    fn test_is_simple_accepts_a_loop_and_refuses_each_way_it_can_fail() {
        let square = [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]];
        assert!(is_simple(&square), "a square");
        assert!(
            is_simple(&[[0.0, 4.0], [4.0, 4.0], [4.0, 0.0], [0.0, 0.0]]),
            "a square walked the other way"
        );
        let cases: [(&str, &[[f32; 2]]); 6] = [
            (
                "a figure of eight",
                &[[0.0, 0.0], [4.0, 4.0], [4.0, 0.0], [0.0, 4.0]],
            ),
            (
                "a corner that touches another side",
                &[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [2.0, 0.0], [0.0, 4.0]],
            ),
            (
                "a point visited twice",
                &[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [4.0, 4.0], [0.0, 4.0]],
            ),
            (
                "a step shorter than the least",
                &[
                    [0.0, 0.0],
                    [4.0, 0.0],
                    [4.0, 4.0],
                    [4.0, 4.0005],
                    [0.0, 4.0],
                ],
            ),
            (
                "a NaN",
                &[[0.0, 0.0], [4.0, 0.0], [f32::NAN, 4.0], [0.0, 4.0]],
            ),
            (
                "a loop traced twice",
                &[
                    [0.0, 0.0],
                    [4.0, 0.0],
                    [4.0, 4.0],
                    [0.0, 4.0],
                    [0.0, 0.0],
                    [4.0, 0.0],
                    [4.0, 4.0],
                    [0.0, 4.0],
                ],
            ),
        ];
        for (what, points) in cases {
            assert!(!is_simple(points), "{what} is not a simple loop");
        }
    }

    /// A triangle's three steps are all neighbours, so none is compared
    /// with another, and only the length check can see a `NaN` in it.
    #[test]
    fn test_is_simple_refuses_a_nan_in_a_triangle() {
        assert!(
            is_simple(&[[0.0, 0.0], [4.0, 0.0], [0.0, 4.0]]),
            "a triangle"
        );
        assert!(
            !is_simple(&[[0.0, 0.0], [f32::NAN, 0.0], [0.0, 4.0]]),
            "a triangle with a NaN corner"
        );
    }

    /// Every third tile is a white kerb, starting with the first, and the
    /// rest are grey road.
    #[test]
    fn test_track_generate_colours_every_third_tile_as_kerb() {
        for (i, tile) in make_track(3).tiles.iter().enumerate() {
            let expected = if i % 3 == 0 { [255; 3] } else { [102; 3] };
            assert_eq!(tile.color, expected, "tile {i}");
        }
    }

    /// `is_simple` agrees with comparing every pair of steps, on first draws
    /// at full strength, where both answers are common.
    #[test]
    fn test_is_simple_agrees_with_comparing_every_pair() {
        let (mut sound, mut crossed) = (0, 0);
        for checkpoints in [5, 12, 24] {
            for seed in 0..400 {
                let mut rng = StdRng::seed_from_u64(seed);
                let line = centreline(&perturbed_points(checkpoints, 0.0, &mut rng));
                let reference = crossings(&line) == 0 && shortest_step(&line) >= 1e-3;
                assert_eq!(
                    is_simple(&line),
                    reference,
                    "{checkpoints} checkpoints, seed {seed}"
                );
                if reference {
                    sound += 1;
                } else {
                    crossed += 1;
                }
            }
        }
        assert!(
            sound > 100 && crossed > 100,
            "both answers must be common, or this tests one: {sound} sound, {crossed} crossed"
        );
    }
}
