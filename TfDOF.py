#%%TfDoF_Computation
import numpy as np
from scipy.spatial import Voronoi
from shapely.geometry import Polygon, box

X_MIN, X_MAX = -52.5, 52.5
Y_MIN, Y_MAX = -34.0, 34.0
BOUNDARY_TOLERANCE = 2.0
OFFSIDE_TOLERANCE = 1.5
BOUNDARY_TOUCH_TOL = 0.1

FIELD_BOX = box(X_MIN, Y_MIN, X_MAX, Y_MAX)

BASELINE_INTERIOR_STEP = 90
BASELINE_EXTERIOR_STEP = 45


def snap_and_check_bounds(players_data, tolerance=BOUNDARY_TOLERANCE):
    valid, out = [], []
    for p in players_data:
        item = dict(p)
        x, y = float(item["x"]), float(item["y"])
        is_out = False

        if x < X_MIN:
            if x >= X_MIN - tolerance:
                x = X_MIN
            else:
                is_out = True
        elif x > X_MAX:
            if x <= X_MAX + tolerance:
                x = X_MAX
            else:
                is_out = True

        if y < Y_MIN:
            if y >= Y_MIN - tolerance:
                y = Y_MIN
            else:
                is_out = True
        elif y > Y_MAX:
            if y <= Y_MAX + tolerance:
                y = Y_MAX
            else:
                is_out = True

        if is_out:
            out.append(item["player"])
        else:
            item["x"], item["y"] = x, y
            valid.append(item)
    return valid, out


def normalize_attack_direction_right(players, gk_x):
    if abs(gk_x) < 0.1:
        raise ValueError("Goalkeeper x-coordinate is too close to zero for orientation.")
    if gk_x > 0:
        return [{**p, "x": -p["x"], "y": -p["y"]} for p in players]
    return [dict(p) for p in players]


def voronoi_finite_polygons_2d(vor, radius=None):
    new_regions, new_vertices = [], vor.vertices.tolist()
    center = vor.points.mean(axis=0)
    if radius is None:
        radius = vor.points.ptp(axis=0).max() * 2

    all_ridges = {}
    for (p1, p2), (v1, v2) in zip(vor.ridge_points, vor.ridge_vertices):
        all_ridges.setdefault(p1, []).append((p2, v1, v2))
        all_ridges.setdefault(p2, []).append((p1, v1, v2))

    for p1, region in enumerate(vor.point_region):
        vertices_idx = vor.regions[region]
        if all(v >= 0 for v in vertices_idx):
            new_regions.append(vertices_idx)
            continue

        ridges = all_ridges.get(p1, [])
        new_region = [v for v in vertices_idx if v >= 0]
        for p2, v1, v2 in ridges:
            if v2 < 0:
                v1, v2 = v2, v1
            if v1 >= 0:
                continue
            t = vor.points[p2] - vor.points[p1]
            t /= np.linalg.norm(t)
            n = np.array([-t[1], t[0]])
            midpoint = vor.points[[p1, p2]].mean(axis=0)
            direction = np.sign(np.dot(midpoint - center, n)) * n
            far_point = vor.vertices[v2] + direction * radius
            new_vertices.append(far_point.tolist())
            new_region.append(len(new_vertices) - 1)

        vs = np.asarray([new_vertices[v] for v in new_region])
        c = vs.mean(axis=0)
        angles = np.arctan2(vs[:, 1] - c[1], vs[:, 0] - c[0])
        new_regions.append([new_region[i] for i in np.argsort(angles)])

    return new_regions, np.asarray(new_vertices)


def clip_voronoi_to_field(vor, field_box=FIELD_BOX):
    regions, vertices = voronoi_finite_polygons_2d(vor)
    return [Polygon(vertices[r]).intersection(field_box) for r in regions]


def _region_coords(region):
    if region.is_empty:
        return []
    if region.geom_type == "Polygon":
        return list(region.exterior.coords)
    if region.geom_type == "MultiPolygon":
        coords = []
        for p in region.geoms:
            coords.extend(list(p.exterior.coords))
        return coords
    return []


def check_boundary_touch(region, tolerance=BOUNDARY_TOUCH_TOL):
    coords = _region_coords(region)
    return any(
        abs(x - X_MIN) < tolerance
        or abs(x - X_MAX) < tolerance
        or abs(y - Y_MIN) < tolerance
        or abs(y - Y_MAX) < tolerance
        for x, y in coords
    )


def check_x_boundary_touch(region, tolerance=BOUNDARY_TOUCH_TOL):
    coords = _region_coords(region)
    return any(abs(x - X_MIN) < tolerance or abs(x - X_MAX) < tolerance for x, _ in coords)


def calculate_angle_from_centroid(x, y, centroid):
    angle = np.degrees(np.arctan2(y - centroid[1], x - centroid[0]))
    return angle + 360.0 if angle < 0 else angle


def get_dynamic_sector(angle, step):
    idx = int(angle // step)
    if idx * step == 360:
        idx -= 1
    return f"{idx * step}-{(idx + 1) * step}"


def compute_gt_binary(
    players,
    ball_carrier_name,
    gk_names,
    offside_tolerance=OFFSIDE_TOLERANCE,
    field_box=FIELD_BOX,
):
    if len(players) != 22:
        raise ValueError(f"Expected exactly 22 players, got {len(players)}.")

    carrier = next((p for p in players if p["player"] == ball_carrier_name), None)
    if carrier is None:
        raise ValueError(f"Ball carrier '{ball_carrier_name}' not found in players.")

    attacking_team = carrier["team"]
    gk_set = set(gk_names)

    atk_gks = [p for p in players if p["team"] == attacking_team and p["player"] in gk_set]
    if not atk_gks:
        raise ValueError("Attacking team goalkeeper not found.")

    norm_players = normalize_attack_direction_right(players, atk_gks[0]["x"])
    norm_carrier = next(p for p in norm_players if p["player"] == ball_carrier_name)

    outfield = [p for p in norm_players if p["player"] not in gk_set]
    centroid = (
        np.mean([[p["x"], p["y"]] for p in outfield], axis=0)
        if outfield
        else np.array([0.0, 0.0])
    )

    coords_all = np.array([[p["x"], p["y"]] for p in norm_players], dtype=float)
    vor = Voronoi(coords_all)
    clipped_regions = clip_voronoi_to_field(vor, field_box)

    player_polygon_map = {
        p["player"]: clipped_regions[idx] for idx, p in enumerate(norm_players)
    }
    anchored_gk_polygons = [
        player_polygon_map[name]
        for name in gk_set
        if name in player_polygon_map and check_x_boundary_touch(player_polygon_map[name])
    ]

    defending_players = [p for p in norm_players if p["team"] != attacking_team]
    offside_line_x = 0.0
    if len(defending_players) >= 2:
        defs_x_desc = sorted([p["x"] for p in defending_players], reverse=True)
        offside_line_x = max(defs_x_desc[1], norm_carrier["x"], 0.0)

    sector_counts = {}
    excluded_offside_count = 0

    for p in norm_players:
        if p["player"] == ball_carrier_name:
            continue

        poly = player_polygon_map[p["player"]]
        is_exterior = check_boundary_touch(poly) or any(
            poly.touches(gk_poly) for gk_poly in anchored_gk_polygons
        )
        vor_type = "Exterior" if is_exterior else "Interior"
        step = BASELINE_EXTERIOR_STEP if is_exterior else BASELINE_INTERIOR_STEP

        angle = calculate_angle_from_centroid(p["x"], p["y"], centroid)
        key = f"{vor_type}_{get_dynamic_sector(angle, step)}"
        if key not in sector_counts:
            sector_counts[key] = {"t": 0, "o": 0}

        if p["team"] == attacking_team:
            is_offside = p["x"] > (offside_line_x + offside_tolerance)
            if not is_offside:
                sector_counts[key]["t"] += 1
            else:
                excluded_offside_count += 1
        else:
            sector_counts[key]["o"] += 1

    gt_binary = sum(
        1 for c in sector_counts.values() if c["t"] > 0 and c["t"] > c["o"]
    )

    return {
        "gt_binary": gt_binary,
        "excluded_offside_count": excluded_offside_count,
    }
