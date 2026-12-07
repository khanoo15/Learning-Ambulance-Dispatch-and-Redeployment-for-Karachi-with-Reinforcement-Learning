"""Stage 1: road network, H3 cells, stations, hospitals, travel-time matrices.

Two builders produce the same `NetworkData`:
  * `build_osm`       – real Karachi network via OSMnx (needs internet, run once)
  * `build_synthetic` – an offline Karachi-like grid for testing and development

`Router` wraps the graph in igraph and answers every travel-time question the
simulator asks, with 24 hourly edge-weight sets and road closures.
"""
from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import h3
import igraph as ig
import numpy as np

ROAD_CLASSES = ["major", "secondary", "tertiary"]
HWY_MAP = {
    "motorway": "major", "motorway_link": "major", "trunk": "major", "trunk_link": "major",
    "primary": "major", "primary_link": "major",
    "secondary": "secondary", "secondary_link": "secondary",
    "tertiary": "tertiary", "tertiary_link": "tertiary",
}
BIG = 1e7          # weight given to closed edges
UNREACH = 1e6      # travel times above this are treated as unreachable


# --------------------------------------------------------------------------- #
# Data container
# --------------------------------------------------------------------------- #
class NetworkData:
    ARRAYS = ["node_lat", "node_lon", "node_pop", "edge_u", "edge_v", "edge_len", "edge_cls",
              "cell_node", "cell_w", "cell_zone", "cell_lat", "cell_lon",
              "station_node", "hosp_node", "hosp_urgent"]

    def __init__(self, **kw):
        self.meta: dict = kw.pop("meta", {})
        self.cells: list[str] = kw.pop("cells", [])
        for k in self.ARRAYS:
            setattr(self, k, kw.get(k))

    @property
    def n_nodes(self):
        return len(self.node_lat)

    @property
    def n_edges(self):
        return len(self.edge_u)

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / "network.npz", **{k: getattr(self, k) for k in self.ARRAYS})
        with open(folder / "meta.json", "w") as f:
            json.dump({"meta": self.meta, "cells": self.cells}, f, indent=1)

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        z = np.load(folder / "network.npz")
        with open(folder / "meta.json") as f:
            m = json.load(f)
        return cls(meta=m["meta"], cells=m["cells"], **{k: z[k] for k in cls.ARRAYS})


# --------------------------------------------------------------------------- #
# Helpers shared by both builders
# --------------------------------------------------------------------------- #
def _largest_scc(n, u, v, *extra):
    g = ig.Graph(n=n, edges=list(zip(u.tolist(), v.tolist())), directed=True)
    comp = max(g.connected_components(mode="strong"), key=len)
    keep = np.zeros(n, bool)
    keep[comp] = True
    remap = -np.ones(n, np.int64)
    remap[keep] = np.arange(keep.sum())
    emask = keep[u] & keep[v]
    return keep, remap[u[emask]], remap[v[emask]], [x[emask] for x in extra]


def _nearest_node(lat, lon, node_lat, node_lon):
    """Index of the nearest node for each (lat, lon) query (equirectangular metric)."""
    lat = np.atleast_1d(lat)
    lon = np.atleast_1d(lon)
    k = math.cos(math.radians(float(np.mean(node_lat))))
    out = np.empty(len(lat), np.int64)
    for i in range(0, len(lat), 256):
        dy = lat[i:i + 256, None] - node_lat[None]
        dx = (lon[i:i + 256, None] - node_lon[None]) * k
        out[i:i + 256] = np.argmin(dy * dy + dx * dx, axis=1)
    return out


def _dist_km(a, b):
    """Straight-line km between every row of a (n, 2) and b (m, 2), lat/lon."""
    k = math.cos(math.radians(float(np.mean(a[:, 0]))))
    dy = (a[:, None, 0] - b[None, :, 0]) * 111.0
    dx = (a[:, None, 1] - b[None, :, 1]) * 111.0 * k
    return np.hypot(dy, dx)


def dedupe_points(latlon, min_m):
    """Indices of points kept so that no two are closer than min_m metres (first one wins)."""
    latlon = np.asarray(latlon, float)
    kept = []
    for i in range(len(latlon)):
        if kept and _dist_km(latlon[i:i + 1], latlon[kept]).min() * 1000 < min_m:
            continue
        kept.append(i)
    return np.array(kept, int)


def greedy_pmedian(cand, cells, w, k, fixed=None):
    """Pick k candidate sites, one at a time, each time the one that most reduces the
    demand-weighted distance from cells to their nearest site. `fixed` sites already exist."""
    if k <= 0:
        return np.array([], int)
    D = _dist_km(np.asarray(cells, float), np.asarray(cand, float))        # (C, n)
    best = (_dist_km(np.asarray(cells, float), np.asarray(fixed, float)).min(1)
            if fixed is not None and len(fixed) else np.full(len(cells), 1e9))
    chosen = []
    for _ in range(min(k, D.shape[1])):
        gain = (w[:, None] * (best[:, None] - np.minimum(best[:, None], D))).sum(0)
        gain[chosen] = -1
        j = int(np.argmax(gain))
        chosen.append(j)
        best = np.minimum(best, D[:, j])
    return np.array(chosen, int)


def raster_cell_population(path, cells, res):
    """Sum a population-count raster (e.g. WorldPop, people per pixel) into H3 cells.

    Every pixel is assigned to the H3 cell containing its centre, so the result is people
    per cell, independent of how many roads the cell has.
    """
    import rasterio
    from rasterio.warp import transform, transform_bounds
    from rasterio.windows import from_bounds

    bounds = [h3.cell_to_boundary(c) for c in cells]
    lats = [p[0] for b in bounds for p in b]
    lons = [p[1] for b in bounds for p in b]
    w, s_, e, n = min(lons), min(lats), max(lons), max(lats)
    pos = {c: i for i, c in enumerate(cells)}
    out = np.zeros(len(cells))
    with rasterio.open(path) as src:
        crs = src.crs
        if crs and crs.to_epsg() != 4326:
            w, s_, e, n = transform_bounds("EPSG:4326", crs, w, s_, e, n)
        win = from_bounds(w, s_, e, n, src.transform).round_offsets().round_lengths()
        arr = src.read(1, window=win, masked=True).filled(0).astype(float)
        tr = src.window_transform(win)
    arr[arr < 0] = 0
    rows, cols = np.nonzero(arr > 0)
    if len(rows) == 0:
        raise ValueError(f"{path}: no population inside the study area; is it the right country/CRS?")
    xs = tr.c + (cols + 0.5) * tr.a + (rows + 0.5) * tr.b
    ys = tr.f + (cols + 0.5) * tr.d + (rows + 0.5) * tr.e
    if crs and crs.to_epsg() != 4326:
        xs, ys = transform(crs, "EPSG:4326", xs, ys)
    vals = arr[rows, cols]
    for x, y, v in zip(xs, ys, vals):
        i = pos.get(h3.latlng_to_cell(float(y), float(x), res))
        if i is not None:
            out[i] += v
    return out


def _weighted_kmeans(x, w, k, rng, iters=60):
    """Weighted k-means; returns centre coordinates (k, 2) and labels."""
    w = np.asarray(w, float) + 1e-9
    idx = rng.choice(len(x), size=k, replace=False, p=w / w.sum())
    c = x[idx].copy()
    for _ in range(iters):
        d = ((x[:, None] - c[None]) ** 2).sum(-1)
        lab = d.argmin(1)
        for j in range(k):
            m = lab == j
            if m.any():
                c[j] = (x[m] * w[m, None]).sum(0) / w[m].sum()
    return c, lab


def _finalize(node_lat, node_lon, node_pop, u, v, length, cls, cfg, rng,
              stations_ll=None, hospitals_ll=None, hosp_urgent=None, meta=None,
              cell_pop_fn=None, station_names=None):
    """Largest SCC, H3 cells, zones, stations and hospitals -> NetworkData.

    cell_pop_fn(cells) -> population per cell (e.g. from a WorldPop raster). Without it,
    demand is weighted by node_pop summed per cell (road-node density for OSM data).
    """
    meta = dict(meta or {})
    n = len(node_lat)
    keep, u, v, (length, cls) = _largest_scc(n, u, v, length, cls)
    node_lat, node_lon, node_pop = node_lat[keep], node_lon[keep], node_pop[keep]

    res = cfg["data"]["h3_resolution"]
    node_cell = np.array([h3.latlng_to_cell(a, b, res) for a, b in zip(node_lat, node_lon)])
    cells, counts = np.unique(node_cell, return_counts=True)
    cells = cells[counts >= cfg["data"]["min_nodes_per_cell"]]
    cell_lat = np.array([h3.cell_to_latlng(c)[0] for c in cells])
    cell_lon = np.array([h3.cell_to_latlng(c)[1] for c in cells])
    pos = {c: i for i, c in enumerate(cells)}
    cell_w = np.zeros(len(cells))
    if cell_pop_fn is not None:
        cell_w = np.asarray(cell_pop_fn(list(cells)), float)
        meta["population_in_cells"] = float(cell_w.sum())
        cell_w = cell_w + 1e-6 * max(cell_w.sum(), 1.0) / len(cells)   # empty cells still get a tiny weight
    else:
        for c, p in zip(node_cell, node_pop):
            if c in pos:
                cell_w[pos[c]] += p
    cell_w = cell_w / cell_w.sum()
    # centroid node: nearest node that lies inside the cell
    cell_node = np.empty(len(cells), np.int64)
    for i, c in enumerate(cells):
        inside = np.where(node_cell == c)[0]
        j = _nearest_node(cell_lat[i], cell_lon[i], node_lat[inside], node_lon[inside])[0]
        cell_node[i] = inside[j]

    xy = np.c_[cell_lat, cell_lon]
    _, cell_zone = _weighted_kmeans(xy, cell_w, cfg["data"]["n_zones"], rng)
    # order zones by demand so zone 0 is the busiest (used by the surge scenario)
    order = np.argsort([-cell_w[cell_zone == z].sum() for z in range(cfg["data"]["n_zones"])])
    cell_zone = np.argsort(order)[cell_zone]

    S = cfg["data"]["n_stations"]
    use_all = S is None or str(S).lower() == "all"
    if use_all and (stations_ll is None or len(stations_ll) == 0):
        raise ValueError("n_stations is 'all' but no stations were found; set n_stations to a number")
    if stations_ll is None or len(stations_ll) == 0:
        # no real stations: demand-weighted k-means (synthetic data)
        cen, _ = _weighted_kmeans(xy, cell_w, S, rng)
        stations_ll = np.asarray(cen)
        meta["stations"] = [{"name": "", "source": "placed", "lat": round(float(a), 6), "lon": round(float(b), 6)}
                            for a, b in stations_ll]
    else:
        real = np.asarray(stations_ll, float)
        names = list(station_names) if station_names is not None else [""] * len(real)
        keep = dedupe_points(real, cfg["data"].get("station_dedupe_m", 100))
        real, names = real[keep], [names[i] for i in keep]
        meta["osm_stations_after_dedupe"] = int(len(real))
        if use_all:
            # keep every real station; optionally add sites up to min_stations to fill coverage gaps
            S = max(len(real), int(cfg["data"].get("min_stations") or 0))
        if len(real) > S:
            # more real stations than wanted: choose the S that best serve demand (greedy p-median)
            chosen = greedy_pmedian(real, xy, cell_w, S)
            placed = np.zeros((0, 2))
        else:
            chosen = np.arange(len(real))
            # fewer than wanted: keep them all and add new sites where they most reduce distance to demand
            extra = greedy_pmedian(xy, xy, cell_w, S - len(real), fixed=real) if len(real) < S else []
            placed = xy[extra] if len(extra) else np.zeros((0, 2))
        stations_ll = np.r_[real[chosen], placed]
        meta["stations"] = ([{"name": names[i], "source": "osm", "lat": round(float(real[i, 0]), 6),
                              "lon": round(float(real[i, 1]), 6)} for i in chosen]
                            + [{"name": "", "source": "placed", "lat": round(float(a), 6), "lon": round(float(b), 6)}
                               for a, b in placed])
    station_node = _nearest_node(stations_ll[:, 0], stations_ll[:, 1], node_lat, node_lon)
    _, first = np.unique(station_node, return_index=True)       # two stations on one road node -> one
    first = np.sort(first)
    if all(x["source"] == "placed" for x in meta["stations"]):
        first = first[np.argsort(station_node[first])]           # same order as earlier versions
    station_node = station_node[first]
    meta["stations"] = [meta["stations"][i] for i in first]

    if hospitals_ll is None:
        H = cfg["data"]["n_hospitals"]
        cen, lab = _weighted_kmeans(xy, cell_w, H, rng)
        hospitals_ll = cen
        load = np.array([cell_w[lab == j].sum() for j in range(H)])
        hosp_urgent = np.zeros(H, bool)
        hosp_urgent[np.argsort(-load)[: cfg["data"]["n_urgent_hospitals"]]] = True
    hosp_node = _nearest_node(hospitals_ll[:, 0], hospitals_ll[:, 1], node_lat, node_lon)
    hosp_urgent = np.asarray(hosp_urgent, bool)
    if not hosp_urgent.any():
        hosp_urgent[:] = True

    meta.update(source=meta.get("source", "unknown"), h3_resolution=res,
                built_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    return NetworkData(
        meta=meta, cells=[str(c) for c in cells],
        node_lat=node_lat, node_lon=node_lon, node_pop=node_pop,
        edge_u=u.astype(np.int64), edge_v=v.astype(np.int64),
        edge_len=length.astype(np.float64), edge_cls=cls.astype(np.int8),
        cell_node=cell_node, cell_w=cell_w, cell_zone=cell_zone.astype(np.int64),
        cell_lat=cell_lat, cell_lon=cell_lon,
        station_node=station_node.astype(np.int64),
        hosp_node=hosp_node.astype(np.int64), hosp_urgent=hosp_urgent)


def _haversine(lat1, lon1, lat2, lon2):
    r = 6371000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


# --------------------------------------------------------------------------- #
# Synthetic Karachi-like network (offline)
# --------------------------------------------------------------------------- #
# Approximate population centres (lat, lon, relative weight, spread in degrees).
_CENTRES = [
    (24.860, 67.010, 1.0, 0.020),   # Saddar / old city
    (24.925, 67.090, 1.0, 0.025),   # Gulshan-e-Iqbal
    (24.940, 67.040, 0.9, 0.020),   # North Nazimabad
    (24.960, 66.995, 0.9, 0.020),   # Orangi
    (24.845, 67.135, 0.8, 0.025),   # Korangi
    (24.985, 67.065, 0.7, 0.025),   # New Karachi / North Karachi
    (24.900, 67.150, 0.6, 0.025),   # Malir side
    (24.815, 67.060, 0.5, 0.015),   # Clifton / DHA
]


def build_synthetic(cfg) -> NetworkData:
    """A perturbed grid over Karachi's bounding box. Roads do NOT match real streets."""
    rng = np.random.default_rng(cfg["data"]["seed"])
    north, south, east, west = 25.02, 24.80, 67.20, 66.97
    spacing_deg = 0.0045                       # about 450-500 m
    lats = np.arange(south, north, spacing_deg)
    lons = np.arange(west, east, spacing_deg)
    ny, nx = len(lats), len(lons)
    jj, ii = np.meshgrid(np.arange(nx), np.arange(ny))
    lat = lats[ii].ravel() + rng.normal(0, spacing_deg * 0.12, ii.size)
    lon = lons[jj].ravel() + rng.normal(0, spacing_deg * 0.12, jj.size)
    # carve out the sea in the south-west
    coast = 24.835 + 0.55 * np.clip(67.03 - lon, 0, None)
    land = lat > coast
    rid = lambda r, c: r * nx + c  # noqa: E731

    def road_class(k, along):
        if k % 8 == 0:
            return 0
        if k % 4 == 0:
            return 1
        return 2

    us, vs, cl = [], [], []
    for r in range(ny):
        for c in range(nx):
            a = rid(r, c)
            if c + 1 < nx:
                us.append(a); vs.append(rid(r, c + 1)); cl.append(road_class(r, "h"))
            if r + 1 < ny:
                us.append(a); vs.append(rid(r + 1, c)); cl.append(road_class(c, "v"))
    us, vs, cl = np.array(us), np.array(vs), np.array(cl)
    ok = land[us] & land[vs]
    drop = (cl == 2) & (rng.random(len(cl)) < 0.08)        # break up the grid a little
    ok &= ~drop
    us, vs, cl = us[ok], vs[ok], cl[ok]
    u = np.r_[us, vs]
    v = np.r_[vs, us]
    cls = np.r_[cl, cl]
    length = _haversine(lat[u], lon[u], lat[v], lon[v]) * 1.08

    pop = np.zeros(len(lat))
    for clat, clon, w, s in _CENTRES:
        pop += w * np.exp(-(((lat - clat) ** 2 + (lon - clon) ** 2) / (2 * s * s)))
    pop = pop + 0.05
    return _finalize(lat, lon, pop, u, v, length, cls, cfg, rng, meta={"source": "synthetic"})


# --------------------------------------------------------------------------- #
# Real Karachi network via OSMnx (needs internet; run once, then cached)
# --------------------------------------------------------------------------- #
def network_arrays_from_osmnx(G):
    """Convert an OSMnx MultiDiGraph (lat/lon CRS) to plain arrays."""
    nodes = list(G.nodes)
    idx = {n: i for i, n in enumerate(nodes)}
    lat = np.array([G.nodes[n]["y"] for n in nodes], float)
    lon = np.array([G.nodes[n]["x"] for n in nodes], float)
    best = {}
    for a, b, d in G.edges(data=True):
        if a == b:
            continue
        hw = d.get("highway", "tertiary")
        hw = hw if isinstance(hw, (list, tuple)) else [hw]
        c = min(ROAD_CLASSES.index(HWY_MAP.get(h, "tertiary")) for h in hw)
        ln = float(d.get("length", 0.0)) or float(_haversine(lat[idx[a]], lon[idx[a]], lat[idx[b]], lon[idx[b]]))
        key = (idx[a], idx[b])
        if key not in best or ln < best[key][0]:
            best[key] = (ln, c)
    u = np.array([k[0] for k in best], np.int64)
    v = np.array([k[1] for k in best], np.int64)
    length = np.array([best[k][0] for k in best])
    cls = np.array([best[k][1] for k in best], np.int8)
    return lat, lon, u, v, length, cls


def _feature_points(gdf):
    pts = gdf.geometry.representative_point()
    return np.c_[pts.y.values, pts.x.values]


def select_hospitals(latlon, urgent, area_m2, max_n=None, dedupe_m=200.0):
    """Reduce OSM 'hospital' features to the ones that matter for ambulance transport.

    OSM tags many small clinics and maternity homes as amenity=hospital, and maps some
    hospitals twice (point + building). Steps:
      1. order by urgent-capable first, then building footprint area (larger first)
      2. drop any feature within `dedupe_m` metres of one already kept (duplicates)
      3. keep every urgent-capable hospital, then the largest others up to `max_n` in total
    Returns the indices kept, in priority order.
    """
    latlon = np.asarray(latlon, float)
    urgent = np.asarray(urgent, bool)
    area = np.nan_to_num(np.asarray(area_m2, float))
    order = np.lexsort((-area, ~urgent))           # urgent first, then by area, descending
    k = math.cos(math.radians(float(latlon[:, 0].mean())))
    kept = []
    for i in order:
        if kept:
            d = np.hypot((latlon[kept, 0] - latlon[i, 0]) * 111_000, (latlon[kept, 1] - latlon[i, 1]) * 111_000 * k)
            if d.min() < dedupe_m:
                continue
        kept.append(int(i))
    kept = np.array(kept, int)
    if max_n is not None and len(kept) > max_n:
        u = kept[urgent[kept]]
        others = kept[~urgent[kept]][: max(0, int(max_n) - len(u))]
        kept = np.r_[u, others]
    return kept


def build_osm(cfg) -> NetworkData:
    import osmnx as ox

    dcfg = cfg["data"]
    rng = np.random.default_rng(dcfg["seed"])
    cf = ('["highway"~"motorway|motorway_link|trunk|trunk_link|primary|primary_link|'
          'secondary|secondary_link|tertiary|tertiary_link"]')
    if dcfg.get("bbox"):
        n, s, e, w = dcfg["bbox"]
        G = ox.graph_from_bbox((w, s, e, n), custom_filter=cf, simplify=True)
        feats = lambda tags: ox.features_from_bbox((w, s, e, n), tags=tags)  # noqa: E731
    else:
        G = ox.graph_from_place(dcfg["place"], custom_filter=cf, simplify=True)
        feats = lambda tags: ox.features_from_place(dcfg["place"], tags=tags)  # noqa: E731
    Gp = ox.project_graph(G)
    Gp = ox.consolidate_intersections(Gp, tolerance=15, rebuild_graph=True, dead_ends=False)
    G = ox.project_graph(Gp, to_crs="EPSG:4326")
    lat, lon, u, v, length, cls = network_arrays_from_osmnx(G)

    try:
        from osmnx._errors import InsufficientResponseError
    except ImportError:                                   # older/newer osmnx
        InsufficientResponseError = ValueError

    def get_features(tags):
        """OSM features matching ANY of the tags; None if there are none (other errors are raised)."""
        try:
            g = feats(tags)
        except InsufficientResponseError:
            return None
        return g if len(g) else None

    # ---- ambulance stations: current tag emergency=ambulance_station, older amenity=ambulance_station
    st_tags = dcfg.get("station_tags") or {"emergency": "ambulance_station", "amenity": "ambulance_station"}
    sg = get_features(st_tags)
    st = _feature_points(sg) if sg is not None else None
    st_names = (sg["name"].fillna("").astype(str).values if sg is not None and "name" in sg else None)

    # ---- hospitals
    mode = dcfg.get("hospital_mode", "filtered")          # emergency_only | filtered | all
    hg = get_features({"amenity": "hospital"})
    found = 0 if hg is None else len(hg)
    hosp, urgent, hosp_info = None, None, []
    if hg is not None:
        pts = _feature_points(hg)
        em = (hg["emergency"] == "yes").fillna(False).values.astype(bool) if "emergency" in hg else np.zeros(found, bool)
        area = hg.to_crs(hg.estimate_utm_crs()).geometry.area.values       # 0 for point features
        names = hg["name"].fillna("").astype(str).values if "name" in hg else np.array([""] * found)
        dedupe_m = dcfg.get("hospital_dedupe_m", 200)
        # manual corrections by name (case-insensitive "contains"): OSM's emergency=yes tag is incomplete
        low = np.array([n.lower() for n in names])
        inc_pat = [x.lower() for x in (dcfg.get("hospital_include_names") or [])]
        exc_pat = [x.lower() for x in (dcfg.get("hospital_exclude_names") or [])]
        inc = np.array([any(p in n for p in inc_pat) for n in low], bool) if inc_pat else np.zeros(found, bool)
        exc = np.array([any(p in n for p in exc_pat) for n in low], bool) if exc_pat else np.zeros(found, bool)
        hosp_corrections = {
            "include_unmatched": [p for p in inc_pat if not any(p in n for n in low)],
            "exclude_unmatched": [p for p in exc_pat if not any(p in n for n in low)],
            "included_by_name": sorted({names[i] for i in np.flatnonzero(inc & ~em & ~exc)}),
            "excluded_by_name": sorted({names[i] for i in np.flatnonzero(exc)}),
        }
        em = (em | inc) & ~exc
        if mode == "emergency_only":
            if not em.any():
                raise ValueError("hospital_mode is emergency_only but no hospital in the area has emergency=yes; "
                                 "use hospital_mode: filtered or hospital_include_names")
            idx = np.flatnonzero(em)
            keep = idx[select_hospitals(pts[idx], em[idx], area[idx], None, dedupe_m)]
        elif mode == "filtered":
            idx = np.flatnonzero(~exc)
            keep = idx[select_hospitals(pts[idx], em[idx], area[idx], dcfg.get("max_hospitals"), dedupe_m)]
        elif mode == "all":
            keep = np.flatnonzero(~exc)
        else:
            raise ValueError(f"unknown hospital_mode {mode!r}")
        hosp = pts[keep]
        # with emergency_only every kept hospital takes urgent calls
        urgent = np.ones(len(keep), bool) if mode == "emergency_only" else em[keep]
        hosp_info = [{"name": names[i], "urgent": bool(urgent[j]), "footprint_m2": round(float(area[i]), 1),
                      "lat": round(float(pts[i, 0]), 6), "lon": round(float(pts[i, 1]), 6), "source": "osm"}
                     for j, i in enumerate(keep)]
    else:
        hosp_corrections = {}
    # hospitals given by coordinates (missing from OSM); always urgent-capable
    extra = dcfg.get("extra_hospitals") or []
    if extra:
        e_ll = np.array([[float(h["lat"]), float(h["lon"])] for h in extra])
        hosp = e_ll if hosp is None else np.r_[hosp, e_ll]
        urgent = np.ones(len(e_ll), bool) if urgent is None else np.r_[urgent, np.ones(len(e_ll), bool)]
        hosp_info += [{"name": h.get("name", ""), "urgent": True, "footprint_m2": 0.0, "lat": float(h["lat"]),
                       "lon": float(h["lon"]), "source": "config"} for h in extra]

    # ---- demand weights
    res = dcfg["h3_resolution"]
    pop = np.ones(len(lat))                                # road-node density proxy
    cell_pop_fn = None
    if dcfg.get("worldpop_tif"):
        path = dcfg["worldpop_tif"]
        cell_pop_fn = lambda cells: raster_cell_population(path, cells, res)  # noqa: E731

    meta = {"source": "osm", "place": dcfg.get("place"), "bbox": dcfg.get("bbox"),
            "osm_download_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "station_tags": st_tags,
            "osm_stations_found": 0 if st is None else int(len(st)),
            "osm_hospitals_found": int(found),
            "hospital_mode": mode,
            "hospitals_kept": 0 if hosp is None else int(len(hosp)),
            "hospital_filter": {"max_hospitals": dcfg.get("max_hospitals"), "dedupe_m": dcfg.get("hospital_dedupe_m", 200)},
            "hospitals": hosp_info,
            "hospital_corrections": hosp_corrections,
            "demand_weights": f"population raster: {dcfg['worldpop_tif']}" if cell_pop_fn else "road-node density proxy"}
    return _finalize(lat, lon, pop, u, v, length, cls, cfg, rng,
                     stations_ll=st, hospitals_ll=hosp, hosp_urgent=urgent, meta=meta,
                     cell_pop_fn=cell_pop_fn, station_names=st_names)


# --------------------------------------------------------------------------- #
# Routing
# --------------------------------------------------------------------------- #
def hourly_weights(net: NetworkData, cfg) -> np.ndarray:
    """Edge travel time in minutes for each hour: shape (24, E)."""
    sp = np.array([cfg["roads"]["speed_kmh"][c] for c in ROAD_CLASSES], float)
    al = np.array([cfg["roads"]["alpha"][c] for c in ROAD_CLASSES], float)   # (3, 24)
    v_m_per_min = sp[net.edge_cls] * 1000.0 / 60.0                           # (E,)
    return (net.edge_len[None, :] / (v_m_per_min[None, :] * al[net.edge_cls].T)).astype(np.float64)


class Router:
    """Travel times on the road graph with hourly weights and closures.

    Key nodes = stations + hospitals + cell centroids. Travel times between key
    nodes are precomputed for each hour with no closures. While closures are
    active, rows are computed when first needed and cached under
    (hour, closed-edge set).
    """

    def __init__(self, net: NetworkData, cfg, matrices_path=None):
        self.net = net
        self.g = ig.Graph(n=net.n_nodes, edges=list(zip(net.edge_u.tolist(), net.edge_v.tolist())),
                          directed=True)
        self.W = hourly_weights(net, cfg)
        self.key_nodes = np.r_[net.station_node, net.hosp_node, net.cell_node].astype(np.int64)
        S, H = len(net.station_node), len(net.hosp_node)
        self.st_keys = np.arange(S)
        self.h_keys = np.arange(S, S + H)
        self.c_keys = np.arange(S + H, S + H + len(net.cell_node))
        self.node2key = {}
        for k, n in enumerate(self.key_nodes.tolist()):
            self.node2key.setdefault(n, k)
        self.edge_index = {(a, b): i for i, (a, b) in enumerate(zip(net.edge_u.tolist(), net.edge_v.tolist()))}
        self.uniq_nodes, self.key_inv = np.unique(self.key_nodes, return_inverse=True)
        self._cache: dict = {}
        alpha = np.array([cfg["roads"]["alpha"][c] for c in ROAD_CLASSES], float)
        speeds = np.array([cfg["roads"]["speed_kmh"][c] for c in ROAD_CLASSES], float)
        cached = None
        if matrices_path is not None and Path(matrices_path).exists():
            z = np.load(matrices_path)
            # reuse the cache only if it was built with the same speeds and hourly multipliers
            if "alpha" in z and np.allclose(z["alpha"], alpha) and np.allclose(z["speeds"], speeds):
                cached = z
        if cached is not None:
            self.T, self.D = cached["T"], cached["D"]
        else:
            self.T, self.D = self.precompute()
            if matrices_path is not None:                    # atomic write: parallel jobs may read it
                tmp = Path(str(matrices_path) + f".tmp{os.getpid()}")
                with open(tmp, "wb") as f:
                    np.savez_compressed(f, T=self.T, D=self.D, alpha=alpha, speeds=speeds)
                os.replace(tmp, matrices_path)

    # -- precomputation ----------------------------------------------------- #
    def precompute(self):
        un, inv = self.uniq_nodes.tolist(), self.key_inv
        K = len(self.key_nodes)
        T = np.empty((24, K, K), np.float32)
        for h in range(24):
            d = np.asarray(self.g.distances(source=un, target=un, weights=self.W[h].tolist()), np.float32)
            T[h] = d[np.ix_(inv, inv)]
        d = np.asarray(self.g.distances(source=un, target=un, weights=self.net.edge_len.tolist()), np.float32)
        D = d[np.ix_(inv, inv)] / 1000.0
        return T, D   # minutes, km

    # -- weights -------------------------------------------------------------- #
    def weights(self, hour, closed=frozenset()):
        w = self.W[hour % 24]
        if closed:
            w = w.copy()
            w[list(closed)] = BIG
        return w.tolist()

    @staticmethod
    def _clean(x):
        x = np.asarray(x, np.float64)
        x[x >= UNREACH] = np.inf
        return x

    # -- queries ----------------------------------------------------------- #
    def key_row(self, src_key, hour, closed=frozenset()):
        """Travel time from key node `src_key` to every key node (minutes)."""
        hour %= 24
        if not closed:
            return self.T[hour, src_key].astype(np.float64)
        bucket = self._cache.setdefault((hour, closed), {})
        if src_key not in bucket:
            d = self.g.distances(source=[int(self.key_nodes[src_key])], target=self.uniq_nodes.tolist(),
                                 weights=self.weights(hour, closed))[0]
            bucket[src_key] = self._clean(d)[self.key_inv]
            if len(self._cache) > 64:                    # keep memory bounded
                self._cache.pop(next(iter(self._cache)))
        return bucket[src_key]

    def key_rows(self, src_keys, hour, closed=frozenset()):
        if not closed:
            return self.T[hour % 24][np.asarray(src_keys)].astype(np.float64)
        return np.stack([self.key_row(int(k), hour, closed) for k in src_keys])

    def to_target_all(self, node, hour, closed=frozenset()):
        """Reverse Dijkstra: travel time from EVERY node to `node`."""
        d = self.g.distances(source=[int(node)], weights=self.weights(hour, closed), mode="in")[0]
        return self._clean(d)

    def travel_time(self, src, dst, hour, closed=frozenset()):
        if src == dst:
            return 0.0
        ks, kd = self.node2key.get(int(src)), self.node2key.get(int(dst))
        if ks is not None and kd is not None:
            return float(self.key_row(ks, hour, closed)[kd])
        d = self.g.distances(source=[int(src)], target=[int(dst)], weights=self.weights(hour, closed))[0][0]
        return float(self._clean([d])[0])

    def distance_km(self, src, dst):
        ks, kd = self.node2key.get(int(src)), self.node2key.get(int(dst))
        if ks is not None and kd is not None:
            return float(self.D[ks, kd])
        d = self.g.distances(source=[int(src)], target=[int(dst)], weights=self.net.edge_len.tolist())[0][0]
        return float(d) / 1000.0

    def path(self, src, dst, hour, closed=frozenset()):
        """Node path, edge ids and cumulative minutes from src to dst."""
        if src == dst:
            return [int(src)], [], [0.0]
        w = self.weights(hour, closed)
        ep = self.g.get_shortest_paths(int(src), to=int(dst), weights=w, output="epath")[0]
        nodes = [int(src)] + [int(self.net.edge_v[e]) for e in ep]
        cum = np.cumsum([0.0] + [w[e] for e in ep]).tolist()
        return nodes, list(ep), cum

    def reverse_edge(self, e):
        return self.edge_index.get((int(self.net.edge_v[e]), int(self.net.edge_u[e])))
