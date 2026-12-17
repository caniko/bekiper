//! Whisker-fan geometry edge cases through the public API: outlines of every
//! shape, right-side wins, edges parallel to a wedge boundary and zero-length
//! (duplicate-vertex) edges.
use bekiper_perimeter::circle::Circle;
use bekiper_perimeter::fan::{FanHit, FanSide, fan_hit, outline};
use bekiper_perimeter::object_shape::ObjectShape;
use bekiper_perimeter::polygon::Polygon;
use bekiper_perimeter::rectangle::Rectangle;
use bekiper_perimeter::triangle::Triangle;

const L: f64 = 0.0117;

/// Apex at the origin, head along +x: left fan opens toward +y, right toward -y.
fn hit(poly: &[(f64, f64)]) -> Option<FanHit> {
    fan_hit((0.0, 0.0), (1.0, 0.0), 30.0, L, poly)
}

#[test]
fn side_names() {
    assert_eq!(FanSide::Left.as_str(), "left");
    assert_eq!(FanSide::Right.as_str(), "right");
}

#[test]
fn outline_covers_every_shape() {
    let polygon = vec![(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 2.0)];
    assert_eq!(
        outline(&ObjectShape::Polygon(Polygon::new(polygon.clone()))),
        polygon
    );
    let triangle = Triangle::new((0.0, 0.0), (1.0, 0.0), (0.0, 1.0));
    assert_eq!(
        outline(&ObjectShape::Triangle(triangle)),
        [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
    );
    assert_eq!(
        outline(&ObjectShape::Rectangle(Rectangle::new(1.0, 2.0, 2.0, 4.0))),
        [(0.0, 0.0), (2.0, 0.0), (2.0, 4.0), (0.0, 4.0)]
    );
    let circle = outline(&ObjectShape::Circle(Circle::new(1.0, 1.0, 0.5)));
    assert_eq!(circle.len(), 128);
    assert!(
        circle
            .iter()
            .all(|&(x, y)| ((x - 1.0).hypot(y - 1.0) - 0.5).abs() < 1e-12)
    );
}

#[test]
fn nearer_right_fan_wins_when_both_fans_hit() {
    // A stepped bar behind the head: the right wedge reaches its x = -0.001
    // face at 2 mm, the left wedge only the x = -0.002 face at about 4 mm.
    let bar = [
        (-0.003, -0.006),
        (-0.001, -0.006),
        (-0.001, 0.0),
        (-0.002, 0.0),
        (-0.002, 0.006),
        (-0.003, 0.006),
    ];
    let h = hit(&bar).unwrap();
    assert_eq!(h.side, FanSide::Right);
    assert!((h.distance - 0.002).abs() < 1e-6, "{}", h.distance);
}

#[test]
fn edges_parallel_to_the_wedge_boundary_clip_by_half_plane() {
    // The left wedge's first boundary ray points along (sin 30, cos 30).
    let along = (0.001 * 0.5, 0.001 * 3f64.sqrt() / 2.0);
    let triangle_with_parallel_edge = |origin: (f64, f64)| {
        [
            origin,
            (origin.0 + along.0, origin.1 + along.1),
            (origin.0 + along.0, origin.1 + 2.0 * along.1),
        ]
    };
    // Outside the half-plane the parallel edge is skipped.
    assert!(hit(&triangle_with_parallel_edge((0.006, 0.002))).is_none());
    // Inside it the parallel edge is kept and the triangle is found.
    let h = hit(&triangle_with_parallel_edge((-0.001, 0.004))).unwrap();
    assert_eq!(h.side, FanSide::Left);
}

#[test]
fn zero_length_edges_are_points_inside_or_beyond_the_reach() {
    // Duplicate vertices create degenerate edges: one within reach and the
    // wedge, one beyond the length.
    let poly = [
        (-0.001, 0.004),
        (-0.001, 0.004),
        (0.001, 0.004),
        (0.0, 0.02),
        (0.0, 0.02),
    ];
    let h = hit(&poly).unwrap();
    assert_eq!(h.side, FanSide::Left);
    assert!((h.distance - 0.004).abs() < 1e-9);
}
