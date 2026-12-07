"""Simulator and environment checks (Stage 3-4). Run: python -m pytest -q"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ems.config import load_config  # noqa: E402
from ems.env import EMSEnv  # noqa: E402
from ems.generators import generate_day  # noqa: E402
from ems.network import NetworkData, Router, build_synthetic, network_arrays_from_osmnx  # noqa: E402
from ems.simulator import MOVING, RELOC, TO_SCENE, Simulator  # noqa: E402


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    cfg = load_config()
    d = tmp_path_factory.mktemp("data")
    net = build_synthetic(cfg)
    net.save(d)
    net = NetworkData.load(d)
    return cfg, net, Router(net, cfg, d / "matrices.npz")


def run(env, seed, act=None):
    obs, info = env.reset(seed)
    steps, rewards = 0, []
    while True:
        assert info["mask"].any(), "a decision must always have a valid action"
        a = act(env, info) if act else env.rule_action()
        assert info["mask"][a]
        obs, r, done, info = env.step(a)
        assert np.isfinite(obs).all() and math.isfinite(r)
        assert info["dt"] >= 0
        rewards.append(r)
        steps += 1
        if done:
            return info["metrics"], steps, rewards


def test_matrices_consistent(world):
    cfg, net, r = world
    assert np.isfinite(r.T).all()
    assert (np.diagonal(r.T, axis1=1, axis2=2) == 0).all()
    # peak hour is never faster than night
    assert (r.T[18] >= r.T[3] - 1e-4).all()
    # matrix entry equals an on-demand shortest path
    a, b = int(net.station_node[0]), int(net.cell_node[5])
    assert abs(r.travel_time(a, b, 8) - r.path(a, b, 8)[2][-1]) < 1e-3


def test_closure_never_shortens(world):
    cfg, net, r = world
    a, b = int(net.station_node[0]), int(net.cell_node[-1])
    nodes, edges, _ = r.path(a, b, 12)
    closed = frozenset([edges[len(edges) // 2]])
    assert r.travel_time(a, b, 12, closed) >= r.travel_time(a, b, 12) - 1e-6
    rev = r.to_target_all(b, 12, closed)
    assert abs(rev[a] - r.travel_time(a, b, 12, closed)) < 1e-3


def test_generator_reproducible(world):
    cfg, net, r = world
    d1 = generate_day(net, r, cfg, {}, 42)
    d2 = generate_day(net, r, cfg, {}, 42)
    assert np.array_equal(d1.call_t, d2.call_t) and d1.closures == d2.closures
    assert abs(len(d1.call_t) - cfg["demand"]["calls_per_day"] * cfg["episode"]["call_horizon_min"] / 1440) < 80


def test_full_day_rule_policy(world):
    cfg, net, r = world
    env = EMSEnv(net, r, cfg, "high_closure")
    m, steps, _ = run(env, 3)
    assert steps > 100
    assert m["unserved_at_end"] <= 3
    sim = env.sim
    # occupancy never exceeds capacity and matches ambulances idle at / relocating to each station
    occ = np.zeros(sim.S, int)
    for a in sim.ambs:
        if a.status in (0, RELOC) and a.station >= 0:
            occ[a.station] += 1
    assert np.array_equal(occ, sim.occ)
    assert (sim.occ <= sim.cap).all()


def test_every_call_served_in_order(world):
    cfg, net, r = world
    env = EMSEnv(net, r, cfg, "reduced_fleet")
    run(env, 5)
    for c in env.sim.calls:
        if c.t < cfg["episode"]["length_min"] - 120:
            assert not math.isnan(c.t_scene), "call never reached"
            assert c.t <= c.t_dispatch <= c.t_scene + 1e-9


def test_random_valid_policy(world):
    cfg, net, r = world
    env = EMSEnv(net, r, cfg, "normal")
    rng = np.random.default_rng(0)
    run(env, 11, act=lambda e, info: int(rng.choice(np.flatnonzero(info["mask"]))))


def test_common_random_numbers(world):
    cfg, net, r = world
    e1, e2 = EMSEnv(net, r, cfg, "normal"), EMSEnv(net, r, cfg, "normal")
    rng = np.random.default_rng(1)
    run(e1, 77)
    run(e2, 77, act=lambda e, info: int(rng.choice(np.flatnonzero(info["mask"]))))
    t1 = [c.t for c in e1.sim.calls]
    t2 = [c.t for c in e2.sim.calls]
    assert t1 == t2, "different policies must see the same calls"


def test_event_log_consistent(world):
    cfg, net, r = world
    env = EMSEnv(net, r, cfg, "high_closure", log=True)
    run(env, 9)
    log = env.sim.event_log()
    for L in log["legs"]:
        assert L["nodes"][0] != L["nodes"][-1] or len(L["nodes"]) == 1
        assert abs(L["times"][0] - L["t0"]) < 1e-6 and abs(L["times"][-1] - L["t1"]) < 1e-6
        if L["cut"] is not None:
            assert L["t0"] <= L["cut"] <= L["t1"]
    # each served call's ambulance has a to-scene leg ending at its arrival
    by_amb = {}
    for L in log["legs"]:
        by_amb.setdefault(L["amb"], []).append(L)
    for c in log["calls"][:50]:
        if c["t_scene"] is None:
            continue
        legs = [L for L in by_amb[c["amb"]] if L["status"] == TO_SCENE and L["nodes"][-1] == c["node"]
                and L["cut"] is None and abs(L["t1"] - c["t_scene"]) < 1e-6]
        assert legs or c["t_dispatch"] == c["t_scene"]


def test_osmnx_conversion():
    nx = pytest.importorskip("networkx")
    G = nx.MultiDiGraph()
    G.add_node(1, x=67.00, y=24.90)
    G.add_node(2, x=67.01, y=24.90)
    G.add_node(3, x=67.01, y=24.91)
    G.add_edge(1, 2, length=1000.0, highway="primary")
    G.add_edge(2, 1, length=1000.0, highway=["secondary", "primary"])
    G.add_edge(2, 3, length=1100.0, highway="tertiary")
    G.add_edge(2, 3, length=900.0, highway="tertiary_link")     # parallel edge: keep the shorter
    lat, lon, u, v, length, cls = network_arrays_from_osmnx(G)
    assert len(u) == 3
    assert sorted(length.tolist()) == [900.0, 1000.0, 1000.0]
    assert sorted(cls.tolist()) == [0, 0, 2]


def test_moving_ambulance_position_on_path(world):
    cfg, net, r = world
    day = generate_day(net, r, cfg, {}, 21)
    sim = Simulator(net, r, cfg, day)
    d = sim.run_until_decision()
    while d is not None and d.kind != "D":
        sim.apply_redeploy(d, int(np.argmax(d.st_mask)))
        d = sim.run_until_decision()
    sim.apply_dispatch(d, 0)
    a = sim.ambs[d.cand[0][0]]
    assert a.status in MOVING
    nodes, _, cum = sim._ensure_path(a)
    sim.t = a.t0 + (a.t1 - a.t0) / 2
    assert sim.current_node(a) in nodes


def test_action_stats_rule_policy(world):
    from ems.runner import policy_fn, run_day
    cfg, net, r = world
    env = EMSEnv(net, r, cfg, "normal")
    m = run_day(env, policy_fn(None, env, "rule"), 13)
    assert m["share_dispatch_nearest"] == 1.0
    assert m["share_redeploy_home"] > 0.95          # home unless the home station is full or unreachable
    assert m["n_dispatch"] > 100 and m["n_redeploy"] > 100


def test_traffic_scale_and_matrix_cache(tmp_path):
    from ems.config import apply_traffic_scale
    from ems.runner import load_world
    cfg = load_config()
    flat = apply_traffic_scale(cfg, 0.0)
    assert all(a == 1.0 for prof in flat["roads"]["alpha"].values() for a in prof)
    same = apply_traffic_scale(cfg, 1.0)
    assert same["roads"]["alpha"] == cfg["roads"]["alpha"]
    strong = apply_traffic_scale(cfg, 1.5)
    assert all(0.15 <= a <= 1 for prof in strong["roads"]["alpha"].values() for a in prof)

    net = build_synthetic(cfg)
    net.save(tmp_path)
    _, r1 = load_world(tmp_path, cfg)
    _, r0 = load_world(tmp_path, cfg, 0.0)
    _, r15 = load_world(tmp_path, cfg, 1.5)
    assert (tmp_path / "matrices_traffic0.npz").exists() and (tmp_path / "matrices_traffic1.5.npz").exists()
    # weaker congestion is never slower, stronger never faster; at night (no congestion) all equal
    assert (r0.T <= r1.T + 1e-4).all() and (r15.T >= r1.T - 1e-4).all()
    assert np.allclose(r0.T[2], r1.T[2]) and (r15.T[18] > r1.T[18] + 1e-6).any()
    # a cache built with different multipliers is not reused
    cfg2 = load_config(overrides={"roads": {"speed_kmh": {"major": 80}}})
    r2 = Router(NetworkData.load(tmp_path), cfg2, tmp_path / "matrices.npz")
    assert not np.allclose(r2.T, r1.T)


def test_select_hospitals():
    from ems.network import select_hospitals
    ll = np.array([[24.90, 67.00], [24.9005, 67.0005],   # two features ~70 m apart: one hospital mapped twice
                   [24.95, 67.05], [24.85, 67.10], [24.92, 67.12], [24.88, 67.03]])
    urgent = np.array([False, True, False, True, False, False])
    area = np.array([5000, 100, 9000, 0, 300, 20000])
    keep = select_hospitals(ll, urgent, area, max_n=None, dedupe_m=200)
    assert 1 in keep and 0 not in keep                 # the duplicate pair keeps the urgent one
    assert len(keep) == 5
    keep = select_hospitals(ll, urgent, area, max_n=3, dedupe_m=200)
    assert set(keep) == {1, 3, 5}                      # both urgent ones, then the largest other building


def test_raster_population_into_cells(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin
    import h3
    from ems.network import raster_cell_population
    # 0.001-degree pixels over a small area; 10 people per pixel, 0 in the eastern half
    arr = np.full((200, 200), 10.0, dtype="float32")
    arr[:, 100:] = 0
    arr[0, 0] = -99999                                    # nodata-like value must be ignored
    tif = tmp_path / "pop.tif"
    with rasterio.open(tif, "w", driver="GTiff", height=200, width=200, count=1, dtype="float32",
                       crs="EPSG:4326", transform=from_origin(67.0, 25.0, 0.001, 0.001)) as dst:
        dst.write(arr, 1)
    west = h3.latlng_to_cell(24.9, 67.05, 7)
    east = h3.latlng_to_cell(24.9, 67.17, 7)
    pop = raster_cell_population(tif, [west, east], 7)
    assert pop[0] > 1000 and pop[1] == 0


def test_build_osm_offline(monkeypatch):
    """build_osm end to end with a fake osmnx (stations tag, emergency-only hospitals)."""
    gpd = pytest.importorskip("geopandas")
    nx = pytest.importorskip("networkx")
    from shapely.geometry import Point
    import osmnx
    from ems.network import build_osm
    cfg0 = load_config()
    syn = build_synthetic(cfg0)
    G = nx.MultiDiGraph()
    for i, (a, b) in enumerate(zip(syn.node_lat, syn.node_lon)):
        G.add_node(i, y=float(a), x=float(b))
    hw = {0: "primary", 1: "secondary", 2: "tertiary"}
    for u, v, ln, c in zip(syn.edge_u, syn.edge_v, syn.edge_len, syn.edge_cls):
        G.add_edge(int(u), int(v), length=float(ln), highway=hw[int(c)])
    seen_tags = []

    def feats(bbox, tags):
        seen_tags.append(tags)
        if "emergency" in tags and tags.get("emergency") == "ambulance_station":
            pts = [(24.86, 67.01), (24.8601, 67.0101), (24.93, 67.09), (24.95, 67.00)]   # 2nd is a duplicate
            return gpd.GeoDataFrame({"name": ["A", "A dup", "B", "C"]},
                                    geometry=[Point(b, a) for a, b in pts], crs="EPSG:4326")
        pts = [(24.87, 67.02), (24.92, 67.08), (24.95, 67.05), (24.85, 67.12)]
        return gpd.GeoDataFrame({"name": ["H1", "H2", "Clinic", "H3"], "emergency": ["yes", "yes", None, "yes"]},
                                geometry=[Point(b, a) for a, b in pts], crs="EPSG:4326")

    monkeypatch.setattr(osmnx, "graph_from_bbox", lambda bbox, **k: G)
    monkeypatch.setattr(osmnx, "features_from_bbox", feats)
    monkeypatch.setattr(osmnx, "project_graph", lambda g, **k: g)
    monkeypatch.setattr(osmnx, "consolidate_intersections", lambda g, **k: g)
    cfg = load_config(overrides={"data": {"source": "osm", "bbox": [25.02, 24.80, 67.20, 66.97], "n_stations": 5,
                                          "hospital_mode": "emergency_only"}})
    net = build_osm(cfg)
    assert {"emergency": "ambulance_station", "amenity": "ambulance_station"} in seen_tags
    m = net.meta
    assert m["osm_stations_found"] == 4 and m["osm_stations_after_dedupe"] == 3
    assert [x["source"] for x in m["stations"]].count("osm") == 3 and len(net.station_node) == 5
    assert len(net.hosp_node) == 3 and net.hosp_urgent.all()
    assert "Clinic" not in [h["name"] for h in m["hospitals"]]
    # more OSM stations than wanted: the best n_stations real ones are used, none placed
    cfg2 = load_config(overrides={"data": {"source": "osm", "bbox": [25.02, 24.80, 67.20, 66.97], "n_stations": 2,
                                           "hospital_mode": "emergency_only"}})
    net2 = build_osm(cfg2)
    assert len(net2.station_node) == 2 and all(x["source"] == "osm" for x in net2.meta["stations"])
    # n_stations: all -> every real station (after merging duplicates), none placed
    cfg3 = load_config(overrides={"data": {"source": "osm", "bbox": [25.02, 24.80, 67.20, 66.97], "n_stations": "all",
                                           "hospital_mode": "emergency_only"}})
    net3 = build_osm(cfg3)
    assert len(net3.station_node) == 3 and all(x["source"] == "osm" for x in net3.meta["stations"])
    # all real stations + placed sites up to min_stations; hospital corrections by name and coordinates
    cfg4 = load_config(overrides={"data": {"source": "osm", "bbox": [25.02, 24.80, 67.20, 66.97], "n_stations": "all",
                                           "min_stations": 5, "hospital_mode": "emergency_only",
                                           "hospital_include_names": ["clinic", "nowhere"],
                                           "hospital_exclude_names": ["h2"],
                                           "extra_hospitals": [{"name": "Extra", "lat": 24.99, "lon": 67.10}]}})
    net4 = build_osm(cfg4)
    src = [x["source"] for x in net4.meta["stations"]]
    assert src.count("osm") == 3 and src.count("placed") == 2
    names = [h["name"] for h in net4.meta["hospitals"]]
    assert "Clinic" in names and "H2" not in names and "Extra" in names and net4.hosp_urgent.all()
    assert net4.meta["hospital_corrections"]["include_unmatched"] == ["nowhere"]
