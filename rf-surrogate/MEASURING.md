# Measuring RF chain inputs

This document defines the inputs produced by `tools/measure_rf_chain.py`. A second implementation, including a Java implementation, must follow these definitions. The measuring tool reads only the KiCad board, the start pad, and the end pad. It does not read `features.json`, `placement.json`, generator recipes, or stored S-parameters.

## Units

- Lengths are millimetres (mm).
- Angles are degrees.
- Impedance is ohm.
- Counts are dimensionless integers stored as numbers.
- Relative permittivity is dimensionless.
- A missing value is JSON `null`. A missing value is never replaced by 0.

## Coordinates

Board coordinates are the KiCad PCB coordinates in millimetres. Footprint and pad rotations are applied so that every pad position is an absolute board coordinate. Segment endpoints, via centres, and pad centres use those absolute coordinates.

## Pads

A pad is named `REF.PAD`, for example `J1.1`. `REF` is the footprint reference. `PAD` is the pad number. If several copper shapes share the same reference and pad number, the start or end pad is the shape whose net is not a power or ground net. If every shape is power or ground, the first shape is used.

Power and ground nets are nets whose names, compared without regard to case, are `GND`, end with `GND`, start with `GND`, or start with one of: `VCC`, `VDD`, `VSS`, `VEE`, `VIN`, `VBUS`, `VBAT`, `3V3`, `3.3V`, `5V`, `+3V3`, `+5V`, `+VIN`.

## Chain start and end

The chain start is the named start pad. The chain end is the named end pad.

The chain nets are found by a net walk:

1. Begin at the net of the start pad. If that net is empty or a power/ground net, the chain cannot be measured.
2. If the end pad is on the same net, the chain has that one net.
3. Otherwise walk from net to net. Two nets are adjacent when one footprint has a non-power pad on each of those nets. If that footprint has more than four distinct non-power pad numbers, the hop is allowed only onto the end-pad net or onto a net that already has a track. Power and ground nets are not entered.
4. The chain nets are the nets on a shortest such walk from the start-pad net to the end-pad net.
5. If the end-pad net cannot be reached, the chain nets contain only the start-pad net, `path_connected` is 0, and values that need a completed start-to-end copper path are missing.

`series_hop_count` is the number of footprint hops on that walk. It is 0 when start and end share a net.

## Copper contact

Two pieces of copper contact when their copper outlines overlap or lie within 0.05 mm.

- A track contacts a pad when the distance from the pad centre to the track centre-line is at most half the pad diagonal plus half the track width plus 0.05 mm.
- A via contacts a pad when the distance between centres is at most half the pad diagonal plus half the via diameter plus 0.05 mm.
- A via contacts a track when the distance from the via centre to the track centre-line is at most half the via diameter plus half the track width plus 0.05 mm.
- Two track endpoints on chain nets contact when they lie within 0.05 mm.

Contact is judged from geometry. Segment order, segment direction, and splitting one straight track into several touching segments must not change any measured value. The number of segments is not an input.

## Path length

`path_connected` is 1 when a contacting copper route exists from the start pad to the end pad on the chain nets, including pad and via contacts. Otherwise it is 0.

`path_length_mm` is the length of the shortest contacting copper route from the start-pad centre to the end-pad centre. Track centre-line length is included. A pad or via contact adds the straight distance between the contacted centres. When the route must cross a series footprint, the hop adds the straight distance between the two pad centres of that footprint. If no contacting route exists, `path_length_mm` is missing.

`chain_copper_length_mm` is the sum of centre-line lengths of every track whose net is a chain net. If the board has no such track, this value is missing.

## Bend

A bend is counted on the shortest contacting route after collinear cleanup.

1. Collect the ordered centre points of the route.
2. Remove an interior point when the heading into the point and the heading out of the point differ by at most 1 degree, or when the incoming piece has length 0.
3. On the remaining polyline, an interior vertex is a bend when the heading change is at least 15 degrees.

`bend_count` is the number of such bends. If the start and end pads are not copper-connected, the same bend rule is applied to the longest contacting polyline of chain-net tracks. If there is no chain-net track, `bend_count` is missing.

Splitting a straight track does not create a bend, because collinear vertices are removed first.

## Stub

When a contacting start-to-end route exists, a stub is chain-net copper that does not lie on that route.

A chain-net track lies on the route when both endpoints and the track midpoint are within half the track width plus 0.05 mm of the route polyline. Every other chain-net track is a stub.

- `stub_count` is the number of stub tracks after the board is read. Because a straight track may be stored as several segments, this count is not used as a model input. The model uses `stub_length_total_mm`.
- `stub_length_total_mm` is the sum of centre-line lengths of stub tracks. If the route exists and there is no stub, the value is 0. That 0 is a measured zero. Split pieces of a route track still lie on the route, so stub length does not change.

If the start and end pads are not copper-connected, stub values use the longest contacting polyline of chain-net tracks as the route. If there is no chain-net track, both stub values are missing.

The measuring tool still reports `stub_count` in JSON for inspection. Training drops `stub_count` because it depends on how tracks were split.

## Return via

A return via is a ground via. Ground vias are vias on a ground net as defined above.

Distances from a via to the chain are distances from the via centre to the nearest chain-net track centre-line.

- `return_via_count` is the number of ground vias whose distance to the chain is at most 3.0 mm. If chain tracks exist and the board has no ground via, the count is 0.
- `return_via_min_mm` is the smallest distance from any ground via to the chain. If there is no ground via, the value is missing.
- `return_via_mean_mm` is the mean, over sample points on the chain tracks, of the distance from the sample point to the nearest ground via. Sample points are both endpoints and the midpoint of every chain-net track. If there is no ground via, the value is missing.

If the board has no chain-net track, all three return-via values are missing.

## Ground gap

Ground copper is ground-zone outline copper, ground vias, and ground pads.

For each sample point on a chain-net track, the distance to ground is the smallest of:

- distance to a ground-zone outline, or 0 if the point is inside the outline
- distance to a ground via centre minus the via radius, not below 0
- distance to a ground pad centre minus half the pad diagonal, not below 0

The gap at that sample is the ground distance minus half the track width, not below 0.

- `ground_gap_min_mm` is the smallest sample gap.
- `ground_gap_mean_mm` is the mean sample gap.

If there is no chain track or no ground copper, both values are missing.

## Width and impedance

`width_mean_mm`, `width_min_mm`, and `width_max_mm` are taken from chain-net track widths. If there is no chain-net track, they are missing.

Characteristic impedance of each chain-net track uses the Hammerstad-Jensen microstrip formula with copper thickness.

Let `w` be the track width, `h` the dielectric height, `t` the copper thickness, and `er` the relative permittivity.

Effective width, Hammerstad thickness correction:

- if `t <= 0`, `we = w`
- otherwise let `u = w/h`
- if `u > 1/(2*pi)`, `we = w + (t/pi) * (1 + ln(2*h/t))`
- otherwise `we = w + (t/pi) * (1 + ln(4*pi*w/t))`

Then `u = we/h` and

- `a = 1 + ln((u^4 + (u/52)^2)/(u^4 + 0.432))/49 + ln(1 + (u/18.1)^3)/18.7`
- `b = 0.564 * ((er - 0.9)/(er + 3))^0.053`
- `eeff = (er+1)/2 + (er-1)/2 * (1 + 10/u)^(-a*b)`
- `F = 6 + (2*pi - 6) * exp(-(30.666/u)^0.7528)`
- `Z0 = 60 * ln(F/u + sqrt(1 + (2/u)^2)) / sqrt(eeff)`

`z0_mean_ohm`, `z0_std_ohm`, `z0_min_ohm`, and `z0_max_ohm` are the mean, population standard deviation, minimum, and maximum of the track impedances. If impedance cannot be computed, the value is missing.

The formula does not assume that 0.3 mm is 50 ohm, and it does not assume a fixed FR-4 board.

## Stackup

If the board file contains a `(stackup ...)` block, dielectric height is the sum of dielectric thicknesses from `F.Cu` down to the next copper layer. Relative permittivity is the thickness-weighted mean of those dielectrics. Copper thickness is the `F.Cu` thickness. `stackup_source` is `board`.

If the board has no stackup block, or the block does not give a positive dielectric height, the simulation stackup is used and recorded:

- dielectric height 0.635 mm
- relative permittivity 3.66
- copper thickness 0.035 mm unless the board stackup gave a copper thickness
- `stackup_source` is `simulation`

These simulation values are the substrate used by the v2.2 openEMS labels. They are not taken from `features.json`.

## Other inputs

- `start_end_distance_mm` is the straight-line distance between the start-pad centre and the end-pad centre.
- `n_signal_vias` is the number of vias on chain nets.
- `dielectric_height_mm`, `epsilon_r`, and `copper_thickness_mm` are the stackup values used for impedance.

## Missing values

A value is missing when the board does not contain the copper, pad, via, zone, or stackup quantity needed to compute it, or when the start-to-end copper path required by that definition does not exist. Missing values stay `null`. They are not written as 0.

A measured zero is allowed only when the definition was applied and the counted or summed quantity is actually zero, for example no stub on a connected path, or no ground via within 3 mm.

## Outputs not used as model inputs

The JSON also records the board path, pad names, chain nets, stackup source, and `stub_count`. `stub_count` is omitted from the model because one straight trace may be stored as several segments.
