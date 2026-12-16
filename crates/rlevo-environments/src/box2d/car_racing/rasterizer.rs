//! Software rasterizer for the `$96 \times 96 \times 3$` `CarRacing` observation.
//!
//! No external image crate dependency. Uses scan-line fill for convex polygons.
//!
//! # Pixel space
//!
//! The origin is the frame's top-left corner, `+x` runs right and `+y` runs
//! down. Pixel `(px, py)` is the unit square from `(px, py)` to
//! `(px + 1, py + 1)`, and its centre is `(px + 0.5, py + 0.5)`.
//!
//! # What gets painted
//!
//! A shape paints the pixels whose centre it covers, and no others. A span
//! from `lo` to `hi` covers a centre `c` when `$lo \le c < hi$`, on both axes
//! and for both fill routines, so two shapes that share an edge paint every
//! pixel along it exactly once.
//!
//! A shape that lies partly outside the frame is cut to it, and one that lies
//! wholly outside paints nothing. No coordinate makes a fill routine panic:
//! [`Rasterizer::fill_polygon`] draws nothing for a polygon with a `NaN` or an
//! infinite vertex, and [`Rasterizer::fill_rect`] saturates where a sum of its
//! arguments would overflow.

// The `$96 \times 96 \times 3$` pixel array (27,648 bytes) exceeds clippy's 16 KiB stack-array
// threshold, but every construction site immediately moves it into a `Box` or `Arc`, and the array
// type is part of this module's public observation API (`Arc<[u8; PIXEL_BYTES]>`). Switching to a
// heap-allocated slice to satisfy the lint would change that public type for no runtime benefit.
#![allow(clippy::large_stack_arrays)]

use std::ops::Range;

/// Width and height of the rendered frame (pixels).
pub const FRAME_SIZE: usize = 96;

/// Total pixel buffer size (`$\text{width} \times \text{height} \times 3$` RGB channels).
pub const PIXEL_BYTES: usize = FRAME_SIZE * FRAME_SIZE * 3;

/// [`FRAME_SIZE`] as the signed type the clipping arithmetic is done in.
const FRAME_END: i32 = FRAME_SIZE as i32;

/// Cuts the half-open pixel range `lo..hi` to the frame.
///
/// This is the one place a signed coordinate becomes an index, and it is cast
/// only after it is clamped, so the range it returns is always within
/// `0..=FRAME_SIZE` and never reversed. A range that lies outside the frame,
/// or that is empty or reversed as given, comes back empty.
fn clip(lo: i32, hi: i32) -> Range<usize> {
    let lo = lo.clamp(0, FRAME_END);
    let hi = hi.clamp(lo, FRAME_END);
    lo as usize..hi as usize
}

/// The pixels along one axis whose centre lies in `[lo, hi)`, cut to the
/// frame.
///
/// Pixel `p` has its centre at `p + 0.5`, so the first one covered is
/// `ceil(lo - 0.5)` and the first one past the span is `ceil(hi - 0.5)`. The
/// casts saturate, so a bound far outside the frame clips like any other. A
/// `NaN` bound covers nothing; a cast would have read it as zero.
fn centres_within(lo: f64, hi: f64) -> Range<usize> {
    if lo.is_nan() || hi.is_nan() {
        return 0..0;
    }
    clip((lo - 0.5).ceil() as i32, (hi - 0.5).ceil() as i32)
}

/// Software rasterizer producing a `$96 \times 96$` RGB pixel buffer.
///
/// The module docs give the pixel-space convention and the rule for which
/// pixels a shape paints.
pub struct Rasterizer {
    buffer: Box<[u8; PIXEL_BYTES]>,
    /// The x-crossings of the scan line being filled. Kept between calls so
    /// that a frame of polygons allocates once and not once per row.
    crossings: Vec<f64>,
}

impl std::fmt::Debug for Rasterizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Rasterizer")
            .field("size", &FRAME_SIZE)
            .finish()
    }
}

impl Rasterizer {
    /// Create a new rasterizer (buffer initialised to black).
    #[must_use]
    pub fn new() -> Self {
        Self {
            buffer: Box::new([0u8; PIXEL_BYTES]),
            crossings: Vec::new(),
        }
    }

    /// Clear the buffer to `color` (RGB).
    pub fn clear(&mut self, color: [u8; 3]) {
        for pixel in self.buffer.as_chunks_mut::<3>().0 {
            *pixel = color;
        }
    }

    /// Paints the columns `columns` of row `row`.
    ///
    /// Every pixel write of the fill routines goes through here. Both
    /// arguments come from [`clip`], which is what keeps the slices in bounds.
    fn fill_row(&mut self, row: usize, columns: Range<usize>, color: [u8; 3]) {
        debug_assert!(
            row < FRAME_SIZE && columns.start <= columns.end && columns.end <= FRAME_SIZE,
            "fill_row was given row {row}, columns {columns:?}, which clip never returns"
        );
        let row = &mut self.buffer[row * FRAME_SIZE * 3..][..FRAME_SIZE * 3];
        for pixel in row[columns.start * 3..columns.end * 3]
            .as_chunks_mut::<3>()
            .0
        {
            *pixel = color;
        }
    }

    /// Fill a convex polygon defined by `vertices` in pixel space.
    ///
    /// Vertices are `[pixel_x, pixel_y]` floats, in the pixel space the module
    /// docs describe, and the polygon paints the pixels whose centre it
    /// covers. It is assumed convex; non-convex polygons may render
    /// incorrectly.
    ///
    /// Nothing is drawn for fewer than three vertices, or if any coordinate
    /// is `NaN` or infinite: such a polygon has no region to fill. A finite
    /// polygon is cut to the frame however far outside it reaches. No input
    /// panics.
    pub fn fill_polygon(&mut self, vertices: &[[f32; 2]], color: [u8; 3]) {
        if vertices.len() < 3 || vertices.iter().flatten().any(|c| !c.is_finite()) {
            return;
        }
        // The arithmetic is done in `f64`: the difference of two finite `f32`
        // values cannot overflow there, so every crossing below is finite.
        let (top, bottom) = vertices
            .iter()
            .map(|v| f64::from(v[1]))
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), y| {
                (lo.min(y), hi.max(y))
            });

        let mut crossings = std::mem::take(&mut self.crossings);
        for row in centres_within(top, bottom) {
            let y = row as f64 + 0.5;
            crossings.clear();
            for (i, a) in vertices.iter().enumerate() {
                let b = vertices[(i + 1) % vertices.len()];
                let (ax, ay) = (f64::from(a[0]), f64::from(a[1]));
                let (bx, by) = (f64::from(b[0]), f64::from(b[1]));
                // The edge crosses the scan line, counted half-open so that a
                // vertex on the line is one crossing and not two.
                if (ay <= y && by > y) || (by <= y && ay > y) {
                    let t = (y - ay) / (by - ay);
                    crossings.push(ax + t * (bx - ax));
                }
            }
            crossings.sort_by(f64::total_cmp);
            for span in crossings.as_chunks::<2>().0 {
                self.fill_row(row, centres_within(span[0], span[1]), color);
            }
        }
        self.crossings = crossings;
    }

    /// Draw a filled rectangle in pixel space.
    ///
    /// The rectangle covers the pixels `x..x + w` by `y..y + h`, cut to the
    /// frame. A width or height of zero or less draws nothing. No input
    /// panics: a sum that would overflow saturates.
    pub fn fill_rect(&mut self, x: i32, y: i32, w: i32, h: i32, color: [u8; 3]) {
        let columns = clip(x, x.saturating_add(w));
        for row in clip(y, y.saturating_add(h)) {
            self.fill_row(row, columns.clone(), color);
        }
    }

    /// Return the raw pixel buffer (row-major, RGB).
    #[must_use]
    pub fn pixels(&self) -> &[u8; PIXEL_BYTES] {
        &self.buffer
    }

    /// Move the filled framebuffer out, swapping in a fresh zeroed buffer.
    ///
    /// This is the zero-copy hand-off used on the render hot path: it transfers
    /// ownership of the current buffer to the caller instead of copying its 27 KB.
    /// The swapped-in buffer is zeroed; `render_frame` calls [`clear`](Self::clear)
    /// before drawing, so the zero-init is overwritten each frame.
    pub fn take_pixels(&mut self) -> Box<[u8; PIXEL_BYTES]> {
        std::mem::replace(&mut self.buffer, Box::new([0u8; PIXEL_BYTES]))
    }
}

impl Default for Rasterizer {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    const INK: [u8; 3] = [9, 9, 9];

    /// The `(x, y)` of every pixel that is not black.
    fn painted(r: &Rasterizer) -> BTreeSet<(usize, usize)> {
        r.pixels()
            .as_chunks::<3>()
            .0
            .iter()
            .enumerate()
            .filter(|(_, pixel)| **pixel != [0, 0, 0])
            .map(|(i, _)| (i % FRAME_SIZE, i / FRAME_SIZE))
            .collect()
    }

    /// The pixels `columns` by `rows`, as `painted` reports them.
    fn block(columns: Range<usize>, rows: Range<usize>) -> BTreeSet<(usize, usize)> {
        rows.flat_map(|y| columns.clone().map(move |x| (x, y)))
            .collect()
    }

    fn polygon(vertices: &[[f32; 2]]) -> BTreeSet<(usize, usize)> {
        let mut r = Rasterizer::new();
        r.fill_polygon(vertices, INK);
        painted(&r)
    }

    /// The axis-aligned rectangle `x0..x1` by `y0..y1`, drawn as a polygon.
    fn quad(x0: f32, x1: f32, y0: f32, y1: f32) -> BTreeSet<(usize, usize)> {
        polygon(&[[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    }

    fn rect(x: i32, y: i32, w: i32, h: i32) -> BTreeSet<(usize, usize)> {
        let mut raster = Rasterizer::new();
        raster.fill_rect(x, y, w, h, INK);
        painted(&raster)
    }

    /// The pixels whose centre is strictly inside the convex polygon
    /// `vertices`, found by a half-plane test on every pixel of the frame: a
    /// second way to the answer `fill_polygon` reaches by scan lines.
    fn centres_inside(vertices: &[[f32; 2]]) -> BTreeSet<(usize, usize)> {
        let side = |a: [f32; 2], b: [f32; 2], x: f64, y: f64| {
            (f64::from(b[0]) - f64::from(a[0])) * (y - f64::from(a[1]))
                - (f64::from(b[1]) - f64::from(a[1])) * (x - f64::from(a[0]))
        };
        block(0..FRAME_SIZE, 0..FRAME_SIZE)
            .into_iter()
            .filter(|&(px, py)| {
                let (x, y) = (px as f64 + 0.5, py as f64 + 0.5);
                let sides: Vec<f64> = (0..vertices.len())
                    .map(|i| side(vertices[i], vertices[(i + 1) % vertices.len()], x, y))
                    .collect();
                sides.iter().all(|s| *s > 0.0) || sides.iter().all(|s| *s < 0.0)
            })
            .collect()
    }

    #[test]
    fn test_clear_sets_color() {
        let mut r = Rasterizer::new();
        r.clear([255, 0, 0]);
        assert!(
            r.pixels()
                .as_chunks::<3>()
                .0
                .iter()
                .all(|p| *p == [255, 0, 0]),
            "every pixel takes the colour, channel for channel"
        );
    }

    #[test]
    fn test_clip_cuts_a_range_to_the_frame() {
        assert_eq!(clip(10, 20), 10..20, "a range inside the frame is kept");
        assert_eq!(clip(-5, 3), 0..3, "the left end is cut at zero");
        assert_eq!(clip(90, 200), 90..96, "the right end is cut at the frame");
        assert_eq!(
            clip(i32::MIN, i32::MAX),
            0..96,
            "the extremes are the frame"
        );
        for (lo, hi) in [
            (200, 210),
            (-210, -200),
            (96, 97),
            (-1, 0),
            (20, 10),
            (7, 7),
        ] {
            assert!(
                clip(lo, hi).is_empty(),
                "{lo}..{hi} has no pixel in the frame, got {:?}",
                clip(lo, hi)
            );
        }
    }

    /// A pixel is painted when its centre lies in `[lo, hi)`: the low edge is
    /// in, the high edge is out, and a span that reaches no centre is empty.
    #[test]
    fn test_centres_within_is_half_open_on_pixel_centres() {
        assert_eq!(centres_within(10.2, 12.9), 10..13, "10.5, 11.5 and 12.5");
        assert_eq!(centres_within(10.6, 12.4), 11..12, "11.5 alone");
        assert_eq!(
            centres_within(10.5, 12.5),
            10..12,
            "10.5 is in, 12.5 is out"
        );
        assert!(
            centres_within(10.6, 11.4).is_empty(),
            "a span between two centres covers none"
        );
        assert!(centres_within(f64::NAN, 5.0).is_empty(), "NaN low end");
        assert!(centres_within(5.0, f64::NAN).is_empty(), "NaN high end");
        assert_eq!(
            centres_within(f64::NEG_INFINITY, f64::INFINITY),
            0..96,
            "an unbounded span is the frame"
        );
    }

    /// The rounding the scan-line fill used to do painted `10..=12` by a
    /// single row for the second rectangle here.
    #[test]
    fn test_fill_polygon_paints_the_pixels_whose_centre_it_covers() {
        assert_eq!(
            quad(10.2, 12.9, 20.2, 22.9),
            block(10..13, 20..23),
            "centres 10.5 to 12.5 by 20.5 to 22.5"
        );
        assert_eq!(
            quad(10.6, 12.4, 20.6, 22.4),
            block(11..12, 21..22),
            "only the centre (11.5, 21.5) is covered"
        );
        assert_eq!(
            quad(20.0, 30.0, 10.5, 12.5),
            block(20..30, 10..12),
            "a vertex on a row of centres: the top row is in, the bottom out"
        );
        assert!(
            quad(10.6, 11.4, 20.0, 30.0).is_empty(),
            "a sliver that reaches no pixel centre paints nothing"
        );
    }

    /// Sloped edges, against a half-plane test of every pixel centre. The
    /// vertices are chosen so that no centre lies on an edge.
    #[test]
    fn test_fill_polygon_agrees_with_a_half_plane_test() {
        let polygons: [&[[f32; 2]]; 5] = [
            &[[10.1, 10.2], [50.3, 10.7], [30.4, 50.9]],
            &[[30.4, 50.9], [50.3, 10.7], [10.1, 10.2]],
            &[[3.3, 40.1], [47.7, 2.9], [91.2, 44.6], [45.1, 93.8]],
            &[
                [20.2, 20.3],
                [70.9, 25.1],
                [80.4, 60.6],
                [50.7, 85.2],
                [15.8, 55.4],
            ],
            &[[-30.3, 20.1], [60.2, -40.7], [140.9, 70.3], [40.6, 130.8]],
        ];
        for vertices in polygons {
            let expected = centres_inside(vertices);
            assert!(
                !expected.is_empty(),
                "{vertices:?} covers part of the frame"
            );
            assert_eq!(polygon(vertices), expected, "{vertices:?}");
        }
    }

    /// Two polygons that share an edge paint each pixel along it once: the
    /// edge at x = 30.5 runs through the centres of column 30, which belongs
    /// to the right-hand polygon and not the left.
    #[test]
    fn test_fill_polygon_shared_edge_is_painted_once() {
        let left = quad(20.0, 30.5, 10.0, 20.0);
        let right = quad(30.5, 40.0, 10.0, 20.0);
        assert_eq!(
            left,
            block(20..30, 10..20),
            "the left stops before column 30"
        );
        assert_eq!(
            right,
            block(30..40, 10..20),
            "the right starts at column 30"
        );
        assert!(left.is_disjoint(&right), "no pixel is painted by both");
    }

    /// A polygon wholly outside the frame paints nothing, on any side. A
    /// polygon to the right used to paint column 95, and one to the left
    /// column 0.
    #[test]
    fn test_fill_polygon_off_screen_paints_nothing() {
        let off: [(&str, [f32; 4]); 10] = [
            ("right", [200.0, 210.0, 10.0, 20.0]),
            ("left", [-210.0, -200.0, 10.0, 20.0]),
            ("below", [10.0, 20.0, 200.0, 210.0]),
            ("above", [10.0, 20.0, -210.0, -200.0]),
            ("just right", [96.0, 99.0, 10.0, 20.0]),
            ("just left", [-3.0, 0.0, 10.0, 20.0]),
            ("just below", [10.0, 20.0, 96.0, 99.0]),
            ("just above", [10.0, 20.0, -3.0, 0.0]),
            ("corner", [150.0, 160.0, 150.0, 160.0]),
            ("far", [1e30, 2e30, 1e30, 2e30]),
        ];
        for (side, [x0, x1, y0, y1]) in off {
            assert!(
                quad(x0, x1, y0, y1).is_empty(),
                "a polygon off the frame to the {side} paints nothing"
            );
        }
    }

    #[test]
    fn test_fill_polygon_is_cut_to_the_frame() {
        assert_eq!(
            quad(-5.3, 3.3, 10.0, 12.0),
            block(0..3, 10..12),
            "cut at the left edge"
        );
        assert_eq!(
            quad(92.6, 300.0, 10.0, 12.0),
            block(93..96, 10..12),
            "cut at the right edge"
        );
        assert_eq!(
            quad(10.0, 12.0, -7.0, 2.4),
            block(10..12, 0..2),
            "cut at the top edge"
        );
        assert_eq!(
            quad(10.0, 12.0, 93.7, 1e9),
            block(10..12, 94..96),
            "cut at the bottom edge"
        );
        let m = f32::MAX;
        assert_eq!(
            quad(-m, m, -m, m),
            block(0..FRAME_SIZE, 0..FRAME_SIZE),
            "the largest finite polygon paints the whole frame"
        );
    }

    /// A `NaN` or an infinity in any coordinate of any vertex draws nothing
    /// and does not panic. One `NaN` x used to paint 1220 pixels.
    #[test]
    fn test_fill_polygon_non_finite_vertex_paints_nothing() {
        let triangle = [[10.0_f32, 10.0], [50.0, 10.0], [30.0, 50.0]];
        assert!(
            !polygon(&triangle).is_empty(),
            "the triangle itself is drawn"
        );
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for vertex in 0..3 {
                for axis in 0..2 {
                    let mut vertices = triangle;
                    vertices[vertex][axis] = bad;
                    assert!(
                        polygon(&vertices).is_empty(),
                        "{bad} at vertex {vertex}, axis {axis} draws nothing"
                    );
                }
            }
        }
        assert!(
            polygon(&[[f32::NAN, 10.0], [f32::INFINITY, 10.0], [30.0, -1e30]]).is_empty(),
            "several non-finite coordinates at once draw nothing"
        );
    }

    #[test]
    fn test_fill_polygon_degenerate_paints_nothing() {
        assert!(polygon(&[]).is_empty(), "no vertices");
        assert!(polygon(&[[10.0, 10.0]]).is_empty(), "one vertex");
        assert!(polygon(&[[10.0, 10.0], [20.0, 10.0]]).is_empty(), "two");
        assert!(
            polygon(&[[10.0, 10.0], [20.0, 10.0], [30.0, 10.0]]).is_empty(),
            "three vertices on one line enclose nothing"
        );
    }

    /// The crossings buffer is kept between calls; a second polygon must not
    /// see the first one's.
    #[test]
    fn test_fill_polygon_calls_do_not_share_crossings() {
        let mut r = Rasterizer::new();
        r.fill_polygon(&[[10.1, 10.2], [50.3, 10.7], [30.4, 50.9]], INK);
        r.clear([0, 0, 0]);
        r.fill_polygon(
            &[[60.0, 60.0], [70.0, 60.0], [70.0, 70.0], [60.0, 70.0]],
            INK,
        );
        assert_eq!(painted(&r), block(60..70, 60..70), "only the second");
    }

    #[test]
    fn test_fill_rect_paints_exactly_its_pixels() {
        assert_eq!(
            rect(5, 5, 10, 10),
            block(5..15, 5..15),
            "ten by ten at (5, 5)"
        );
        assert_eq!(
            rect(0, 0, 96, 96).len(),
            FRAME_SIZE * FRAME_SIZE,
            "the frame"
        );
        assert_eq!(rect(95, 95, 1, 1), block(95..96, 95..96), "the last pixel");
        let mut r = Rasterizer::new();
        r.fill_rect(5, 5, 1, 1, [1, 2, 3]);
        let at = (5 * FRAME_SIZE + 5) * 3;
        assert_eq!(r.pixels()[at..at + 3], [1, 2, 3], "channels in RGB order");
    }

    /// A rectangle wholly outside the frame paints nothing. One to the right
    /// used to paint column 95, and one below row 95.
    #[test]
    fn test_fill_rect_off_screen_paints_nothing() {
        for (side, x, y) in [
            ("right", 200, 10),
            ("below", 10, 200),
            ("left", -50, 10),
            ("above", 10, -50),
            ("just right", 96, 10),
            ("just below", 10, 96),
            ("just left", -5, 10),
            ("just above", 10, -5),
        ] {
            assert!(
                rect(x, y, 5, 5).is_empty(),
                "a rect off the frame to the {side} paints nothing"
            );
        }
    }

    #[test]
    fn test_fill_rect_is_cut_to_the_frame() {
        assert_eq!(rect(-5, -5, 8, 8), block(0..3, 0..3), "top-left corner");
        assert_eq!(rect(93, 94, 50, 50), block(93..96, 94..96), "bottom-right");
        assert_eq!(
            rect(-10, 4, 1000, 2),
            block(0..96, 4..6),
            "a full-width band"
        );
    }

    #[test]
    fn test_fill_rect_empty_or_negative_extent_paints_nothing() {
        for (w, h) in [
            (0, 5),
            (5, 0),
            (-3, 5),
            (5, -3),
            (i32::MIN, 5),
            (5, i32::MIN),
        ] {
            assert!(rect(10, 10, w, h).is_empty(), "w = {w}, h = {h}");
        }
    }

    /// `x + w` overflowed and panicked in a debug build. It saturates: the
    /// rectangle reaches as far as an `i32` goes, and is cut to the frame.
    #[test]
    fn test_fill_rect_saturates_where_its_extent_overflows() {
        assert!(rect(i32::MAX, 10, 5, 5).is_empty(), "off to the right");
        assert!(rect(10, i32::MAX, 5, 5).is_empty(), "off below");
        assert!(rect(i32::MIN, 10, -5, 5).is_empty(), "negative overflow");
        assert_eq!(
            rect(90, 90, i32::MAX, i32::MAX),
            block(90..96, 90..96),
            "an extent past i32::MAX reaches the frame's end"
        );
    }

    #[test]
    fn test_take_pixels_transfers_and_zeroes() {
        let mut r = Rasterizer::new();
        r.clear([7, 8, 9]);
        let taken = r.take_pixels();
        assert!(
            taken.as_chunks::<3>().0.iter().all(|p| *p == [7, 8, 9]),
            "the taken buffer holds the filled contents"
        );
        assert!(
            r.pixels().iter().all(|&b| b == 0),
            "the rasterizer is left with a fresh zeroed buffer"
        );
    }
}
