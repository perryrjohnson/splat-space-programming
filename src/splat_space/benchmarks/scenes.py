"""Deterministic procedural 2D scenes and top-down maps for the synthetic 2DGS suites."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from splat_space.gs2d.renderer import make_pixel_grid


@dataclass(frozen=True)
class TargetSceneSpec:
    """Ground-truth raster target scene with semantic metadata."""

    name: str
    category: str  # "map" | "icon" | "floorplan"
    description: str
    image: np.ndarray  # (H, W, 3) float32 in [0, 1]
    background: tuple[float, float, float]
    region_masks: dict[str, np.ndarray]  # semantic boolean masks of shape (H, W)


SCENE_NAMES: tuple[str, ...] = (
    "park_river_map",
    "street_intersection",
    "floorplan_studio",
    "coastal_harbor",
    "stop_sign",
    "compass_rose",
)


def _paint(img: np.ndarray, mask: np.ndarray, color: tuple[float, float, float]) -> None:
    img[mask] = np.asarray(color, dtype=np.float32)


def _build_park_river_map(height: int, width: int) -> TargetSceneSpec:
    x, y = make_pixel_grid(height, width)
    bg = (0.34, 0.64, 0.30)  # lush park grass
    img = np.broadcast_to(np.asarray(bg, dtype=np.float32), (height, width, 3)).copy()

    # Winding blue river flowing from top-left to bottom-right
    river_center_y = 0.55 * x + 0.18 * np.sin(3.2 * x)
    river = np.abs(y - river_center_y) < 0.16
    _paint(img, river, (0.16, 0.48, 0.84))

    # Wooden bridge crossing the river near center
    bridge = (np.abs(x) < 0.12) & (np.abs(y - 0.0) < 0.24)
    _paint(img, bridge, (0.62, 0.42, 0.22))

    # Three distinct buildings on the park grounds
    b1 = (x > -0.78) & (x < -0.42) & (y > 0.28) & (y < 0.68)
    b2 = (x > 0.36) & (x < 0.78) & (y > -0.74) & (y < -0.36)
    b3 = (x > 0.46) & (x < 0.76) & (y > 0.46) & (y < 0.78)
    buildings = b1 | b2 | b3
    _paint(img, b1, (0.78, 0.34, 0.26))
    _paint(img, b2, (0.82, 0.78, 0.72))
    _paint(img, b3, (0.74, 0.36, 0.28))

    return TargetSceneSpec(
        name="park_river_map",
        category="map",
        description=(
            "Top-down 2D map of a green park with a winding blue river flowing diagonally "
            "from top-left to bottom-right, a brown wooden bridge near the center, and three "
            "rectangular buildings."
        ),
        image=img,
        background=bg,
        region_masks={
            "river": river & (~bridge) & (~buildings),
            "bridge": bridge & (~buildings),
            "buildings": buildings,
        },
    )


def _build_street_intersection(height: int, width: int) -> TargetSceneSpec:
    x, y = make_pixel_grid(height, width)
    bg = (0.38, 0.62, 0.34)  # green city blocks
    img = np.broadcast_to(np.asarray(bg, dtype=np.float32), (height, width, 3)).copy()

    # Crossroads asphalt
    road_h = np.abs(y) < 0.22
    road_v = np.abs(x) < 0.22
    roads = road_h | road_v
    _paint(img, roads, (0.24, 0.25, 0.28))

    # Yellow lane dashes outside center box
    dash_h = (np.abs(y) < 0.025) & (np.abs(x) > 0.28) & (np.sin(14.0 * x) > 0.0)
    dash_v = (np.abs(x) < 0.025) & (np.abs(y) > 0.28) & (np.sin(14.0 * y) > 0.0)
    dashes = dash_h | dash_v
    _paint(img, dashes, (0.95, 0.82, 0.20))

    # Northwest slate-blue office block & southeast warm building
    nw_building = (x > -0.82) & (x < -0.34) & (y > -0.82) & (y < -0.34)
    se_building = (x > 0.36) & (x < 0.80) & (y > 0.36) & (y < 0.78)
    _paint(img, nw_building, (0.32, 0.44, 0.66))
    _paint(img, se_building, (0.76, 0.54, 0.36))

    # Bright red car on eastbound lane
    car = (x > 0.44) & (x < 0.68) & (y > 0.04) & (y < 0.16)
    _paint(img, car, (0.88, 0.16, 0.16))

    return TargetSceneSpec(
        name="street_intersection",
        category="map",
        description=(
            "Top-down 2D map of a four-way asphalt street intersection with yellow center "
            "dashes, green corner lots, two corner buildings (blue NW, tan SE), and a red "
            "car driving on the eastbound lane."
        ),
        image=img,
        background=bg,
        region_masks={
            "roads": roads & (~dashes) & (~car) & (~nw_building) & (~se_building),
            "dashes": dashes & (~car),
            "buildings": nw_building | se_building,
            "car": car,
        },
    )


def _build_floorplan_studio(height: int, width: int) -> TargetSceneSpec:
    x, y = make_pixel_grid(height, width)
    bg = (0.94, 0.93, 0.90)  # warm off-white floor
    img = np.broadcast_to(np.asarray(bg, dtype=np.float32), (height, width, 3)).copy()

    # Bathroom tile zone (top-right)
    bath = (x > 0.18) & (x < 0.80) & (y > -0.80) & (y < -0.10)
    _paint(img, bath, (0.74, 0.86, 0.94))

    # Furniture blocks: bed (bottom-left) and dining table (bottom-right)
    bed = (x > -0.74) & (x < -0.22) & (y > 0.24) & (y < 0.74)
    table = (x > 0.30) & (x < 0.72) & (y > 0.26) & (y < 0.62)
    _paint(img, bed, (0.36, 0.52, 0.72))
    _paint(img, table, (0.68, 0.48, 0.28))

    # Exterior walls with doorway gap at bottom center
    outer_box = (np.abs(x) <= 0.84) & (np.abs(y) <= 0.84)
    inner_box = (np.abs(x) < 0.76) & (np.abs(y) < 0.76)
    doorway = (y > 0.72) & (np.abs(x) < 0.14)
    outer_walls = outer_box & (~inner_box) & (~doorway)

    # Interior partition wall around bathroom with entrance gap
    inner_v = (np.abs(x - 0.18) < 0.04) & (y > -0.80) & (y < -0.10) & (~((y > -0.42) & (y < -0.22)))
    inner_h = (np.abs(y - (-0.10)) < 0.04) & (x > 0.18) & (x < 0.80)
    walls = outer_walls | inner_v | inner_h
    _paint(img, walls, (0.16, 0.17, 0.20))

    return TargetSceneSpec(
        name="floorplan_studio",
        category="floorplan",
        description=(
            "Top-down architectural studio floorplan with dark exterior walls, a bottom doorway, "
            "a light-blue tiled bathroom in the top-right corner, a blue bed in the bottom-left, "
            "and a brown table in the bottom-right."
        ),
        image=img,
        background=bg,
        region_masks={
            "walls": walls,
            "bathroom": bath & (~walls),
            "furniture": (bed | table) & (~walls),
        },
    )


def _build_coastal_harbor(height: int, width: int) -> TargetSceneSpec:
    x, y = make_pixel_grid(height, width)
    bg = (0.12, 0.40, 0.72)  # deep ocean water
    img = np.broadcast_to(np.asarray(bg, dtype=np.float32), (height, width, 3)).copy()

    # Curved sandy beach + inland green coast on the left
    coast_x = -0.18 + 0.16 * np.sin(2.4 * y)
    sand = x < coast_x
    inland = x < (coast_x - 0.22)
    _paint(img, sand, (0.88, 0.80, 0.58))
    _paint(img, inland, (0.36, 0.60, 0.32))

    # Wooden pier jutting into harbor
    pier = (x > -0.28) & (x < 0.36) & (np.abs(y - 0.05) < 0.09)
    _paint(img, pier, (0.56, 0.38, 0.22))

    # Two white boats moored in water
    boat1 = (((x - 0.54) / 0.14) ** 2 + ((y + 0.44) / 0.07) ** 2) < 1.0
    boat2 = (((x - 0.58) / 0.14) ** 2 + ((y - 0.48) / 0.07) ** 2) < 1.0
    boats = boat1 | boat2
    _paint(img, boats, (0.96, 0.96, 0.96))

    # Red lighthouse beacon on headland
    lighthouse = ((x + 0.44) ** 2 + (y + 0.54) ** 2) < 0.11**2
    _paint(img, lighthouse, (0.88, 0.20, 0.18))

    return TargetSceneSpec(
        name="coastal_harbor",
        category="map",
        description=(
            "Top-down coastal harbor map with green inland and sandy shoreline on the left, "
            "deep blue ocean on the right, a brown wooden pier extending east, two white boats, "
            "and a red circular lighthouse in the northwest."
        ),
        image=img,
        background=bg,
        region_masks={
            "land": sand & (~pier) & (~lighthouse),
            "pier": pier,
            "boats": boats,
            "lighthouse": lighthouse,
        },
    )


def _build_stop_sign(height: int, width: int) -> TargetSceneSpec:
    x, y = make_pixel_grid(height, width)
    bg = (0.86, 0.91, 0.96)  # soft sky backdrop
    img = np.broadcast_to(np.asarray(bg, dtype=np.float32), (height, width, 3)).copy()

    # Regular octagon condition: max(|x|, |y|, (|x|+|y|)/sqrt(2)) <= r
    oct_metric = np.maximum(
        np.maximum(np.abs(x), np.abs(y)), (np.abs(x) + np.abs(y)) / np.sqrt(2.0)
    )
    outer = oct_metric <= 0.72
    border = (oct_metric <= 0.66) & (oct_metric >= 0.60)
    bar = (np.abs(y) < 0.11) & (np.abs(x) < 0.44)

    _paint(img, outer, (0.84, 0.12, 0.14))
    _paint(img, border, (0.98, 0.98, 0.98))
    _paint(img, bar, (0.98, 0.98, 0.98))

    return TargetSceneSpec(
        name="stop_sign",
        category="icon",
        description=(
            "Centered red octagonal stop sign on a pale blue background with a white inner "
            "octagonal border and a bold horizontal white center bar."
        ),
        image=img,
        background=bg,
        region_masks={"sign": outer & (~border) & (~bar), "white_details": border | bar},
    )


def _build_compass_rose(height: int, width: int) -> TargetSceneSpec:
    x, y = make_pixel_grid(height, width)
    bg = (0.96, 0.94, 0.88)  # parchment
    img = np.broadcast_to(np.asarray(bg, dtype=np.float32), (height, width, 3)).copy()

    r = np.sqrt(x * x + y * y)
    ring = (r >= 0.66) & (r <= 0.74)
    _paint(img, ring, (0.76, 0.60, 0.22))

    # Four-point diamond star
    north = (y <= 0.0) & (np.abs(x) <= 0.22 * (1.0 + y / 0.78)) & (y >= -0.78)
    south = (y >= 0.0) & (np.abs(x) <= 0.22 * (1.0 - y / 0.78)) & (y <= 0.78)
    east = (x >= 0.0) & (np.abs(y) <= 0.18 * (1.0 - x / 0.66)) & (x <= 0.66)
    west = (x <= 0.0) & (np.abs(y) <= 0.18 * (1.0 + x / 0.66)) & (x >= -0.66)

    _paint(img, east | west, (0.28, 0.34, 0.46))
    _paint(img, south, (0.18, 0.20, 0.24))
    _paint(img, north, (0.86, 0.18, 0.16))

    hub = r <= 0.10
    _paint(img, hub, (0.94, 0.80, 0.30))

    return TargetSceneSpec(
        name="compass_rose",
        category="icon",
        description=(
            "Geometric four-point compass rose inside a gold ring on parchment background, "
            "with a red north pointer, dark south pointer, slate east/west pointers, and gold hub."
        ),
        image=img,
        background=bg,
        region_masks={
            "ring": ring,
            "north_pointer": north & (~hub),
            "star": (north | south | east | west) & (~hub),
        },
    )


def _build_apartment_floorplan_hd(
    height: int,
    width: int,
    *,
    seal_study_door: bool = False,
) -> TargetSceneSpec:
    """Detailed 4-room + central-corridor apartment floorplan for 256x256 navigation tasks."""
    x, y = make_pixel_grid(height, width)
    bg = (0.93, 0.91, 0.86)  # warm cream tile/wood floor
    img = np.broadcast_to(np.asarray(bg, dtype=np.float32), (height, width, 3)).copy()

    wall_col = (0.17, 0.20, 0.26)  # dark slate walls
    t = 0.045  # wall thickness

    # Outer perimeter walls
    outer = (
        (np.abs(x + 0.90) < t)
        | (np.abs(x - 0.90) < t)
        | (np.abs(y + 0.90) < t)
        | (np.abs(y - 0.90) < t)
    ) & (np.abs(x) <= 0.945) & (np.abs(y) <= 0.945)

    # Interior vertical divider at x = -0.14 (splits left rooms from central corridor)
    # Doorway from top-left bedroom into corridor at y in [-0.28, -0.02]
    # Doorway from bottom-left living room into corridor at y in [0.16, 0.44]
    v_left = (
        (np.abs(x + 0.14) < t)
        & (y >= -0.90)
        & (y <= 0.90)
        & ~((y >= -0.28) & (y <= -0.02))
        & ~((y >= 0.16) & (y <= 0.44))
    )

    # Interior horizontal wall splitting top-left bedroom & bottom-left living room at y = 0.04
    h_left = (np.abs(y - 0.04) < t) & (x >= -0.90) & (x <= -0.14)

    # Interior vertical divider at x = +0.16 (splits corridor from right rooms)
    # Kitchen doorway at y in [-0.52, -0.24]
    # Study doorway at y in [0.36, 0.64] (sealed in `open_doorway` variant!)
    study_door = (y >= 0.36) & (y <= 0.64) if not seal_study_door else np.zeros_like(x, dtype=bool)
    v_right = (
        (np.abs(x - 0.16) < t)
        & (y >= -0.90)
        & (y <= 0.90)
        & ~((y >= -0.52) & (y <= -0.24))
        & ~study_door
    )

    # Interior horizontal wall splitting top-right kitchen & bottom-right study at y = 0.10
    h_right = (np.abs(y - 0.10) < t) & (x >= 0.16) & (x <= 0.90)

    walls = outer | v_left | h_left | v_right | h_right

    # Furniture (solid colored obstacles with distinct hues)
    # 1. Bedroom (top-left): navy bed + light pillow
    bed = (x >= -0.80) & (x <= -0.44) & (y >= -0.80) & (y <= -0.48)
    pillow = (x >= -0.78) & (x <= -0.66) & (y >= -0.76) & (y <= -0.52)

    # 2. Living room (bottom-left): muted sage rug (traversable!) + coral-red sofa (solid!)
    rug = (x >= -0.78) & (x <= -0.28) & (y >= 0.24) & (y <= 0.78)
    sofa_main = (x >= -0.72) & (x <= -0.34) & (y >= 0.56) & (y <= 0.72)
    sofa_arm = (x >= -0.72) & (x <= -0.56) & (y >= 0.34) & (y <= 0.72)
    sofa = sofa_main | sofa_arm

    # 3. Kitchen (top-right): dark teal counter along top wall + warm oak dining table
    # Placed so the 0.38x0.38 L-sofa fits cleanly between counter (y=-0.66) and table (y=-0.14)
    # with >= 0.07 clear floor margin on every side (no forced collision).
    counter = (x >= 0.34) & (x <= 0.82) & (y >= -0.82) & (y <= -0.66)
    table = (x >= 0.56) & (x <= 0.82) & (y >= -0.14) & (y <= 0.04)

    # 4. Study (bottom-right): steel-blue desk against right wall
    desk = (x >= 0.64) & (x <= 0.82) & (y >= 0.24) & (y <= 0.68)

    # Paint back-to-front
    _paint(img, rug, (0.68, 0.78, 0.68))
    _paint(img, bed, (0.20, 0.35, 0.62))
    _paint(img, pillow, (0.88, 0.90, 0.94))
    _paint(img, sofa, (0.84, 0.26, 0.22))
    _paint(img, counter, (0.16, 0.50, 0.52))
    _paint(img, table, (0.68, 0.46, 0.24))
    _paint(img, desk, (0.30, 0.54, 0.82))
    _paint(img, walls, wall_col)

    sealed_segment = (np.abs(x - 0.16) < 0.07) & (y >= 0.34) & (y <= 0.66)
    obstacles = walls | bed | sofa | counter | table | desk
    traversable = (np.abs(x) < 0.86) & (np.abs(y) < 0.86) & (~obstacles)

    return TargetSceneSpec(
        name="apartment_floorplan_sealed_hd" if seal_study_door else "apartment_floorplan_hd",
        category="floorplan",
        description=(
            "High-resolution 2D architectural floorplan of a 4-room apartment on cream flooring "
            "with dark slate walls, central vertical hallway, top-left bedroom (navy bed), "
            "bottom-left living room (coral-red L-sofa on sage rug), top-right kitchen "
            "(teal counter, oak table), and bottom-right study (blue desk)."
        ),
        image=img,
        background=bg,
        region_masks={
            "walls": walls,
            "sofa": sofa & (~walls),
            "bed": bed & (~walls),
            "counter": counter & (~walls),
            "table": table & (~walls),
            "desk": desk & (~walls),
            "obstacles": obstacles,
            "traversable": traversable,
            "target_doorway": sealed_segment,
            "kitchen_drop_zone": (
                (x >= 0.24)
                & (x <= 0.76)
                & (y >= -0.63)
                & (y <= -0.17)
                & (~walls)
                & (~counter)
                & (~table)
            ),
        },
    )


def _build_city_campus_map_hd(
    height: int,
    width: int,
    *,
    include_bridge: bool = True,
    block_bridge: bool = False,
) -> TargetSceneSpec:
    """Detailed urban campus map with winding river, avenues, buildings, and bridge variants."""
    x, y = make_pixel_grid(height, width)
    bg = (0.36, 0.64, 0.33)  # park grass (traversable on foot)
    img = np.broadcast_to(np.asarray(bg, dtype=np.float32), (height, width, 3)).copy()

    # Winding blue river dividing North (y < 0) from South (y > 0)
    river_y = -0.04 + 0.12 * np.sin(2.5 * x)
    river = np.abs(y - river_y) < 0.14

    # Two north-south asphalt avenues + one north east-west boulevard + one south boulevard
    ave_west = np.abs(x + 0.44) < 0.095
    ave_east = np.abs(x - 0.44) < 0.095
    blvd_north = np.abs(y + 0.56) < 0.085
    blvd_south = np.abs(y - 0.56) < 0.085
    roads = (ave_west | ave_east | blvd_north | blvd_south) & (~river)

    # Dashed yellow center stripes along boulevards
    stripes_n = (np.abs(y + 0.56) < 0.012) & ((np.floor((x + 1.0) * 10.0) % 2) == 0) & (~river)
    stripes_s = (np.abs(y - 0.56) < 0.012) & ((np.floor((x + 1.0) * 10.0) % 2) == 0) & (~river)
    stripes = stripes_n | stripes_s

    # West concrete/wood bridge crossing the river on the west avenue (x ≈ -0.44)
    y_bridge_center = -0.04 + 0.12 * np.sin(2.5 * (-0.44))
    bridge = (
        (np.abs(x + 0.44) < 0.11) & (np.abs(y - y_bridge_center) < 0.20)
        if include_bridge
        else np.zeros_like(x, dtype=bool)
    )

    # Optional bright orange-red construction barricade completely blocking the west bridge
    barricade = (
        (np.abs(x + 0.44) < 0.14) & (np.abs(y - y_bridge_center) < 0.065)
        if (include_bridge and block_bridge)
        else np.zeros_like(x, dtype=bool)
    )

    # Four distinct campus buildings (solid obstacles)
    b_nw = (x >= -0.84) & (x <= -0.60) & (y >= -0.84) & (y <= -0.68)  # amber hall
    b_nc = (x >= -0.22) & (x <= 0.22) & (y >= -0.84) & (y <= -0.68)  # pale limestone library
    b_ne = (x >= 0.62) & (x <= 0.86) & (y >= -0.40) & (y <= -0.22)  # steel-blue lab
    b_sw = (x >= -0.84) & (x <= -0.60) & (y >= 0.24) & (y <= 0.44)  # terracotta gym
    b_sc = (x >= -0.22) & (x <= 0.22) & (y >= 0.24) & (y <= 0.42)  # slate auditorium
    buildings = b_nw | b_nc | b_ne | b_sw | b_sc

    # Paint layers
    _paint(img, roads, (0.28, 0.30, 0.34))
    _paint(img, stripes, (0.94, 0.82, 0.22))
    _paint(img, river, (0.14, 0.45, 0.82))
    _paint(img, bridge, (0.64, 0.45, 0.24))
    _paint(img, barricade, (0.92, 0.24, 0.14))
    _paint(img, b_nw, (0.84, 0.62, 0.20))
    _paint(img, b_nc, (0.86, 0.83, 0.76))
    _paint(img, b_ne, (0.26, 0.46, 0.72))
    _paint(img, b_sw, (0.78, 0.34, 0.24))
    _paint(img, b_sc, (0.42, 0.46, 0.54))

    # Target east bridge zone (for constructive `build_bridge` task)
    y_east_center = -0.04 + 0.12 * np.sin(2.5 * 0.44)
    east_bridge_zone = (np.abs(x - 0.44) < 0.13) & (np.abs(y - y_east_center) < 0.22)

    obstacles = (river & (~bridge)) | buildings | barricade
    traversable = ~obstacles

    variant_name = (
        "city_campus_no_bridge_hd"
        if not include_bridge
        else ("city_campus_blocked_bridge_hd" if block_bridge else "city_campus_map_hd")
    )
    return TargetSceneSpec(
        name=variant_name,
        category="map",
        description=(
            "High-resolution top-down city campus map on green park terrain with a winding blue "
            "river dividing north and south, two dark-asphalt north-south avenues and two yellow-striped "
            "boulevards, five distinct campus buildings, and a brown west bridge."
        ),
        image=img,
        background=bg,
        region_masks={
            "river": river & (~bridge),
            "roads": roads,
            "bridge": bridge & (~barricade),
            "barricade": barricade,
            "buildings": buildings,
            "obstacles": obstacles,
            "traversable": traversable,
            "east_bridge_zone": east_bridge_zone,
        },
    )


_BUILDERS = {
    "park_river_map": _build_park_river_map,
    "street_intersection": _build_street_intersection,
    "floorplan_studio": _build_floorplan_studio,
    "coastal_harbor": _build_coastal_harbor,
    "stop_sign": _build_stop_sign,
    "compass_rose": _build_compass_rose,
    "apartment_floorplan_hd": lambda height, width: _build_apartment_floorplan_hd(
        height, width, seal_study_door=False
    ),
    "apartment_floorplan_sealed_hd": lambda height, width: _build_apartment_floorplan_hd(
        height, width, seal_study_door=True
    ),
    "city_campus_map_hd": lambda height, width: _build_city_campus_map_hd(
        height, width, include_bridge=True, block_bridge=False
    ),
    "city_campus_blocked_bridge_hd": lambda height, width: _build_city_campus_map_hd(
        height, width, include_bridge=True, block_bridge=True
    ),
    "city_campus_no_bridge_hd": lambda height, width: _build_city_campus_map_hd(
        height, width, include_bridge=False, block_bridge=False
    ),
}


def build_target_scene(name: str, height: int = 64, width: int = 64) -> TargetSceneSpec:
    """Build one named synthetic benchmark target scene."""
    if name not in _BUILDERS:
        raise KeyError(f"Unknown scene '{name}'. Available: {SCENE_NAMES}")
    return _BUILDERS[name](height=height, width=width)


def build_all_target_scenes(height: int = 64, width: int = 64) -> dict[str, TargetSceneSpec]:
    """Build all benchmark target scenes at the requested resolution."""
    return {name: build_target_scene(name, height=height, width=width) for name in SCENE_NAMES}
