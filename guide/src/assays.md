# Neo/Imen scoring and endpoints

These are the selected Neo/Imen policies, not library-wide defaults. A rerun
uses the settings recorded in that trial's recipe, even if a later decision
changed them. It applies them with the scoring code of the installed release,
which can differ from the code that produced archived results (see the NORT
contact policy below).

## Open field (NORT habituation)

The 40 × 40 cm floor has a 24 × 24 cm centre and an 8 cm peripheral band.
The scorer uses axis-aligned rectangles for the recorded `arena` and
`center_zone`, taking the bounding box of a polygon. Without a recorded
centre, it centres a square on the arena: its side is the shorter arena side
minus twice that side times `peripheral_band_fraction` (0.2 for Neo/Imen).
The window starts at the first finite body-centroid observation and runs
for up to 300 s; the last sample is clipped if it spans the window end.
Actual duration and window completeness are reported.

The 2026-11-05 amendment set minimum zone dwell to zero for this assay (the
generic default remains 1 s). Each run of observed centroid membership is one
visit. Centre, periphery and quadrant entries, time, distance and mean speed
use their respective membership masks. The “quadrants” form a 4 × 4 grid of
16 cells named `q_r_c`, with zero-based row and column indices. There is no
zone-gap bridging. Missing pose breaks a run. Periphery requires a centroid
inside the arena and outside the centre; in Neo/Imen the centre lies inside
the arena, so a point outside the arena counts toward neither. Centre and
periphery percentages divide by analysed duration, not tracked duration
(2026-10-22), so they need not sum to 100%.
Centre latency (`center_summary.latency_seconds` in the native
result, `latency_to_center_s` in engine aggregates) is the elapsed time from
the start of the analysed window to the first scored centre entry, or absent
if there is none.
Total path length sums displacements between adjacent finite centroids,
including zone crossings; it does not join across a missing centroid.

### Posture diagnostics

The OFT exports unvalidated top-view posture proxies, not measurements of
vertical rearing or grooming. Rearing uses centroid speed at most 0.01 m/s
and projected nose-to-tail length at most 0.05 m for at least 0.5 s. The
2026-11-05 clarification retained 0.01 m/s, not 0.02 m/s.
`max_body_length_ratio` is recorded but not applied. Grooming uses centroid
speed at most 0.005 m/s and projected nose-to-tail length of 0.04–0.08 m
(inclusive) for at least 1 s. OFT measures both minimum bout lengths on
the sample clock. By default the speed test compares single-step centroid
displacement with the speed limit divided by scorer fps. Either proxy can
instead use a trailing speed window: net centroid displacement divided by
the window duration, not path length or average step speed. This uses
timestamps when available (otherwise a constant clock at scorer fps) and
interpolates at the trailing boundary only within an uninterrupted run of
finite poses. A partial window does not qualify.

`FreezingHeuristic` marks immobility when displacement is at or below the
configured limit in metres (default 0.005 m, not a speed). The default
`cumulative_path` mode sums centroid step lengths over a full rolling window
of `round(window_seconds × scorer fps)` samples. The first finite pose of an
observed run contributes zero; a missing pose invalidates windows containing
it. The opt-in `net_displacement` mode measures straight-line distance from
the pose one window earlier, interpolating at that time when timestamps are
available. Without timestamps it uses the pose that many rounded frames
earlier. It needs an uninterrupted finite run spanning the window. In either
mode the recipe's window (default 1 s) must round to at least one scorer frame.
A separate OFT bout rule then keeps stationary runs lasting at least
`freezing_min_bout_seconds` (1 s by default, unchanged for Neo/Imen), measured
on the sample clock. OFT `freezing` and `immobility` use this same
bout-filtered mask without subtracting grooming or rearing proxies.

## Novel object recognition

T1 is familiarisation with two identical objects; T2 is the novel-versus-familiar
test. The recorded geometry includes the same nominal arena and centre dimensions
as OFT (2026-10-28). The scorer uses the full prepared trial; the first object
approach is reported but does not start a shorter scoring window.

The 0.03 m nose proximity zone, 0.005 m nose contact zone and 0.01 m eroded
body footprint are offsets of the object's convex hull, not of any concavities
in its outline. For a circle the radius is adjusted directly. The gate reads the
prepared `body_center`: a prepared centroid inside the eroded footprint fails
it, and a missing prepared centroid passes it. `body_center` is derived
before smoothing, so the gate reads its prepared value, not the tail. Neither
the nose rule nor the fan requires the tail.

The nose rule requires proximity and either contact or a head angle of at
most 45° (with a numerical tolerance), measured toward the nearest point
on the true, unexpanded outline. When the nose is inside or on the outline
and the heading is valid and nonzero, the angle is 0° regardless of its
direction, so the frame meets the angle condition, including on posture proxy
frames. A missing or zero heading fails it. The enabled whisker fan is an
alternative to the nose rule. With `exclude_posture` (2026-10-22), grooming
and rearing proxy frames must meet the nose proximity and orientation rule;
nose contact or a fan hit alone cannot qualify the frame. The posture mask uses
the same default speed and length limits as OFT and accepts the same optional
speed windows. Unlike OFT, NORT still counts posture runs of at least 1 s
(grooming) or 0.5 s (rearing) in frames at the scorer fps.

Candidate frames that qualify for both objects are assigned to the nearer
outline by nose-to-boundary distance for the Neo/Imen landmarks. For each
object, merge same-object gaps of at most 1.0 s, without bridging over
assigned candidates for the other object, then require at least 0.25 s of
half-open bout duration including bridged gaps. The 0.25 s minimum
(2026-10-28) supersedes the 0.5 s minimum of 2026-10-13; inclusive gaps
and disabled speed filtering remain. The 0.05 m/s nose-speed reference is
diagnostic only. A merged bout passes the orientation filter if its median
head angle is at most 45° or any frame in its span, including bridged gaps,
has nose contact or an enabled fan hit and is not screened by
`exclude_posture`. With that setting on, the contact policy is
`any_non_posture_nose_or_whisker_contact` with the fan on and
`any_non_posture_nose_contact` with it off. Proxy frames admitted by angle
still contribute to the median, but cannot rescue the bout. Raw geometric
nose contact is still available for inspection. With posture exclusion off,
rescue remains unscreened. Results archived under an `any_observed_*` policy
were scored with unscreened nose-contact rescue (whisker-fan candidates were
already posture-screened when `exclude_posture` was on). A recipe does not
record the policy name: replay derives it from the fan and `exclude_posture`,
so such a recipe with posture exclusion on now rescores with screened rescue
and is not guaranteed to reproduce archived results. Reproducing them exactly
needs the source revision that produced them.

### Whisker fan

Since 2026-10-28 the apex is 0.9 of the way from the inter-ear midpoint
to the nose. Two circular sectors span ±30° around the lateral perpendiculars
to the head axis. A hit is an intersection with the filled footprint of the
true outline, including when the apex is inside it. Circles are approximated
by inscribed 128-sided polygons for this test. A hit indicates **possible**,
not observed, whisker contact. The head-scaled radius selected on 2026-11-09
is `11.7 mm × H / 16.2 mm`. `H` is the median projected midpoint-to-nose
distance over every frame with both landmarks finite; there is no level-head
filter, so pitch can shorten the projection. The 16.2 mm reference is the
cohort median of per-recording medians. The radius is fixed within each
recording; with no usable distance, every frame misses.
Head scaling is an unvalidated hypothesis, not a measurement of whisker
length. The 11.7 mm reference is the array-centre arclength reported by
Bresee et al. (2023, *J Exp Biol* 226:jeb245597); it does not validate
straight-line reach. The 2026-11-05 fixed 11.7 mm radius is now a comparison,
alongside the descriptive 20 mm, 30 mm and nose-only variants.

### Native and descriptive results

Native object totals are gap-inclusive and carry bout counts. The 15 s total
exploration threshold produces a reporting flag, not a library exclusion.
The native object order is A/B from smaller to larger outline-centroid X.
The T1 object contrast is `(A − B)/(A + B)`; with the configured non-strict
policy the native side contrast is `(B − A)/(A + B)`. Both are undefined
at zero total. They do not establish the externally registered physical
side of an object. The T2 discrimination index is
`(novel − familiar)/(novel + familiar)` and the recognition index is
`novel/(novel + familiar)`, using recipe object labels for the roles. Both
are undefined at zero total.

Total distance and mean speed use the head centre (`center_ear`), not the
body centroid; the observation and non-observation median speeds also use
head displacements, multiplied by scorer fps.

Per-channel body proximity, olfaction and `whisker_interaction` (an ear-ray
proxy with no whisker length) are descriptive, not alternative names for
native exploration. Observed-only time omits bridged frames and is not the
native gap-inclusive endpoint. The library does not apply downstream
scientific exclusions, session-level side mappings or cohort statistics.

## Y-maze

The 2026-10-28 `imen_arm_start_crossline_v1` geometry measures from the
arm-start edge `(c1, c2)` to the distal line `(d1, d2)`. At fractional
depth `p`, the threshold joins `c1 + p(d1 − c1)` and `c2 + p(d2 − c2)`.
The head centre (`center_ear`) and tail base must both belong to the same
arm polygon and lie on or beyond the cross-line; at 0%, arm membership
suffices. These are not percentages of a radius from the maze centre.
Centre membership uses the head alone: it must be inside the centre polygon
or inside an arm on the proximal side of that arm's cross-line. At 0% there
is no added proximal arm region.

| Variant | Threshold | Temporal dwell |
| --- | ---: | --- |
| `arm0_dwell1s` | 0% | At least 1 s, bridging interruptions up to 1 s |
| `arm25` | 25% | None |
| `arm45` | 45% | None |
| `arm65` | 65% | None |

Scoring starts at the first row with both landmarks finite, if there is
one. All four variants disable forward-fill and hysteresis for arm entry.
In `arm0_dwell1s`, the 1 s dwell also applies to centre visits. At 25%, 45%
or 65%, a head that retreats behind the line in the same arm and then
re-crosses produces a centre visit and a same-arm re-entry, once both
landmarks again meet the arm rule. Away from the centre polygon, a head
past the line without its tail past the line is unassigned. Separately from
dwell, all four bridge runs of unassigned samples up to
`round(1.0 × scorer fps)` frames. A longer gap ends the current visit, so
the next scored zone counts as a new entry even when it is the same arm; the
arm sequence, and the triads taken from it, continue across the gap. A scored
centre visit is a transition, not a gap.

The raw sequence bypasses arm dwell, forward-fill, hysteresis and
sequence bridging. Zone occupancy summaries use dwell-selected masks by
default; the `raw` option uses pre-dwell masks, not the raw entry sequence.
Total distance and speed and the zone summaries use the head coordinates,
and the per-zone motion summaries use the centroid coordinates; for Neo/Imen
both are the head centre (`center_ear`).
If an alternate recipe enables pose forward-fill, opt-in net-displacement
freezing is evaluated on the head coordinates before that fill.
Archived radial variants keep their recorded geometry and policies.

Overlapping groups of three successive arm entries form triads. Three
different arms are correct; a third entry that repeats the second is
neutral; other repeats are incorrect. The `ymaze.toml` projection reports
both raw and scored denominators:

- `spontaneous_alternation_pct`: 100 × correct / (correct + incorrect).
  Undefined when there are no usable triads.
- `spontaneous_alternation_pct_standard`: 100 × correct / (`entries − 2`).
  Includes neutral triads in the denominator; undefined below three entries.

These native-sequence summaries are not inferential estimates. The raw
view and raw-minus-scored entry difference are descriptive; the difference
does not identify how many visits failed the dwell test. The projection
flags fewer than eight entries and fewer than five usable triads without
excluding the trial. The expected-duration flag used in engine Y-maze and
NORT aggregate rows is not a standalone endpoint or a cap.
