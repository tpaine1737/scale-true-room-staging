import numpy as np
import pytest
from synthetic import make_synthetic_scene

from scaletrue.core.geometry import project, vertical_height
from scaletrue.planning.floormap import build_floor_map
from scaletrue.planning.placement import PlacementRequest, plan_placement
from scaletrue.planning.product import load_products


@pytest.fixture(scope="module")
def world():
    scene, truth = make_synthetic_scene()
    fmap = build_floor_map(scene.K, scene.up, scene.h, scene.d1, scene.d2, scene.groups)
    return scene, truth, fmap, load_products()


def px_of(scene, s, t):
    return tuple(project(scene.from_floor(np.array([s, t])), scene.K)[0])


def test_walls_found_at_true_positions(world):
    _, truth, fmap, _ = world
    back = [w for w in fmap.walls if w.axis == "t" and w.room_side == -1]
    left = [w for w in fmap.walls if w.axis == "s" and w.room_side == +1]
    assert back and abs(back[0].offset - truth["room_t"][1]) < 0.03
    assert left and abs(left[0].offset - truth["room_s"][0]) < 0.03


def test_box_projection_is_metrically_exact(world):
    scene, _, fmap, products = world
    p = plan_placement(
        scene, fmap, products["armchair"], PlacementRequest("armchair", px_of(scene, -0.1, 2.8))
    )
    C = np.array(p.geometry["corners_cam_m"])
    assert np.allclose(C[:4] @ scene.up, -scene.h)  # footprint on the floor plane
    t = p.target
    H = vertical_height(np.array(t["base_px"]), np.array(t["top_px"]), scene.K, scene.up, scene.h)
    assert H == pytest.approx(0.95, abs=1e-6)  # single-view metrology inverts the projection
    edges = np.linalg.norm(C[1] - C[0]), np.linalg.norm(C[3] - C[0]), np.linalg.norm(C[4] - C[0])
    assert np.allclose(edges, (0.80, 0.85, 0.95))


def test_free_placement_accepted_and_collision_rejected(world):
    scene, _, fmap, products = world
    ok = plan_placement(
        scene, fmap, products["armchair"], PlacementRequest("armchair", px_of(scene, -0.1, 2.8))
    )
    assert ok.accepted, ok.reasons
    bad = plan_placement(
        scene, fmap, products["armchair"], PlacementRequest("armchair", px_of(scene, -1.3, 1.75))
    )
    assert not bad.accepted
    assert any("collides" in r for r in bad.reasons)


def test_against_wall_snaps_back_face_to_wall(world):
    scene, truth, fmap, products = world
    p = plan_placement(
        scene, fmap, products["sofa_3seat"], PlacementRequest("sofa_3seat", px_of(scene, 0.0, 4.2))
    )
    assert p.accepted, p.reasons
    fp = np.array(p.geometry["footprint_floor_st_m"])
    assert fp[:, 1].max() == pytest.approx(truth["room_t"][1] - 0.02, abs=0.02)  # back face at wall - gap
    assert np.ptp(fp[:, 0]) == pytest.approx(2.10, abs=1e-6)  # width runs along the wall


def test_through_wall_and_door_and_border_rejected(world):
    scene, _, fmap, products = world
    behind = plan_placement(
        scene, fmap, products["floor_lamp"], PlacementRequest("floor_lamp", px_of(scene, -0.5, 5.6))
    )
    assert not behind.accepted and any("wall" in r or "visible floor" in r for r in behind.reasons)
    door_s = np.mean(world[1]["door"][0])
    door = plan_placement(
        scene, fmap, products["bookshelf"], PlacementRequest("bookshelf", px_of(scene, door_s, 4.6))
    )
    assert not door.accepted and any("door" in r for r in door.reasons)
    W, H = scene.size
    cut = plan_placement(scene, fmap, products["armchair"], PlacementRequest("armchair", (W / 2, H - 5)))
    assert not cut.accepted and any("border" in r for r in cut.reasons)


def test_anchor_on_object_and_rug_under_furniture(world):
    scene, _, fmap, products = world
    on_obj = plan_placement(
        scene, fmap, products["armchair"], PlacementRequest("armchair", px_of(scene, -1.3, 2.3))
    )
    assert not on_obj.accepted and "anchor pixel is on furniture" in on_obj.reasons[0]
    rug = plan_placement(
        scene, fmap, products["rug_200x140"], PlacementRequest("rug_200x140", px_of(scene, -1.0, 2.9))
    )
    assert rug.accepted, rug.reasons  # rugs may go under furniture
    assert rug.checks["under_furniture_frac"] > 0
    # the part hidden by the obstacle is excluded from the visible (editable) mask; only
    # pixels at the obstacle's base, within the depth tolerance of the floor, may remain
    assert rug.checks["occluded_frac"] > 0.02
    obstacle = scene.groups["furniture"]
    assert (rug.masks["visible"] & obstacle).sum() < 0.15 * (rug.masks["object"] & obstacle).sum()


def test_free_product_nudged_out_of_wall(world):
    scene, truth, fmap, products = world
    # plant centre 20 cm from the back wall: its 60 cm footprint would cross the wall by 10 cm
    p = plan_placement(
        scene,
        fmap,
        products["potted_plant"],
        PlacementRequest("potted_plant", px_of(scene, 0.5, truth["room_t"][1] - 0.2)),
    )
    assert p.accepted, p.reasons
    assert any("nudged" in w for w in p.warnings)
    # back face at most one grid cell (2 cm) from the true wall surface
    assert np.array(p.geometry["footprint_floor_st_m"])[:, 1].max() <= truth["room_t"][1] + 0.005
    assert sum("nudged" in w for w in p.warnings) == 1


def test_auto_place_finds_valid_position_or_explains(world):
    from dataclasses import replace

    from scaletrue.planning.placement import auto_place

    scene, _, fmap, products = world
    best, log = auto_place(scene, fmap, products["floor_lamp"], step_m=0.25)
    assert best is not None and best.accepted and log["n_accepted"] > 0
    huge = replace(products["armchair"], id="huge", width_m=6.0, depth_m=6.0)
    none, log = auto_place(scene, fmap, huge, step_m=0.25)
    assert none is None and log["n_accepted"] == 0 and log["rejection_reasons"]
