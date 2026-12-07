"""Check a prepared data folder: summary numbers and a map of roads, stations,
hospitals and H3 demand cells.

    python scripts/check_data.py --data data/karachi

Writes <data>/check_map.png and prints warnings for common problems.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import h3  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402

from ems.network import ROAD_CLASSES, NetworkData  # noqa: E402


def km(lat1, lon1, lat2, lon2):
    k = np.cos(np.radians((lat1 + lat2) / 2))
    return np.hypot((lat1 - lat2) * 111.0, (lon1 - lon2) * 111.0 * k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    net = NetworkData.load(a.data)
    meta = net.meta
    warn = []

    print(f"source: {meta.get('source')}   downloaded: {meta.get('osm_download_utc', '-')}")
    print(f"roads: {net.n_nodes} nodes, {net.n_edges} directed edges "
          + ", ".join(f"{ROAD_CLASSES[c]} {int((net.edge_cls == c).sum())}" for c in range(3)))
    print(f"H3 cells: {len(net.cells)}  (about {len(net.cells) * 5.16:.0f} km2 at resolution 7)")
    dw = meta.get("demand_weights")
    pop_proxy = ("proxy" in dw) if dw else bool(np.allclose(net.node_pop, net.node_pop[0]))
    print(f"demand weights: {dw or ('road-node density proxy' if pop_proxy else 'population')}"
          + (f"  (population inside cells: {meta['population_in_cells']:,.0f})" if "population_in_cells" in meta else ""))
    if pop_proxy:
        warn.append("Demand uses road-node density, which over-weights dense street grids and under-weights large "
                    "residential areas. Set data.worldpop_tif for population-based demand.")

    st_found = meta.get("osm_stations_found")
    src = [x.get("source") for x in meta.get("stations", [])]
    n_osm = src.count("osm") if src else None
    print(f"stations: {len(net.station_node)} used  (OSM features found: {st_found if st_found is not None else '-'}"
          + (f", after merging duplicates: {meta['osm_stations_after_dedupe']}" if "osm_stations_after_dedupe" in meta else "")
          + (f"; used from OSM: {n_osm}, placed: {len(src) - n_osm}" if src else "") + ")")
    if n_osm is not None and len(src) - n_osm > 0 and st_found:
        warn.append(f"{len(src) - n_osm} stations were placed by the model, not taken from OSM.")
    st_ll = np.c_[net.node_lat[net.station_node], net.node_lon[net.station_node]]
    far = np.array([km(la, lo, st_ll[:, 0], st_ll[:, 1]).min() for la, lo in zip(net.cell_lat, net.cell_lon)])
    share_far = float(net.cell_w[far > 4].sum())
    print(f"share of demand more than 4 km (straight line) from any station: {100 * share_far:.0f}%")
    if share_far > 0.15:
        warn.append(f"{100 * share_far:.0f}% of demand is more than 4 km from a station. If the OSM stations are "
                    "incomplete, set n_stations to a number above the OSM count so extra sites fill the gaps.")
    if len(net.station_node) > 40:
        warn.append(f"{len(net.station_node)} stations: the redeployment decision has one option per station, which makes "
                    "learning slower, and with a small fleet most stations stay empty. Consider a fixed n_stations.")
    if st_found == 0:
        warn.append("No ambulance stations were found in OSM; all stations are placed by k-means. "
                    "Say so in the report, or add real station coordinates.")

    hn, hu = net.hosp_node, net.hosp_urgent
    _, per_node = np.unique(hn, return_counts=True)
    print(f"hospitals: {len(hn)} kept (OSM features found: {meta.get('osm_hospitals_found', '-')}), "
          f"{int(hu.sum())} urgent-capable, on {len(per_node)} distinct road nodes (max {per_node.max()} on one node)")
    if len(hn) > 100:
        warn.append(f"{len(hn)} hospitals is probably too many: small clinics make non-urgent transports unrealistically "
                    "short. Set data.max_hospitals (e.g. 40) and rebuild.")
    if per_node.max() > 3:
        warn.append("Several hospitals snap to the same road node; likely duplicates or clinics. Check data.hospital_dedupe_m.")

    d_u = np.array([km(la, lo, net.node_lat[hn[hu]], net.node_lon[hn[hu]]).min()
                    for la, lo in zip(net.cell_lat, net.cell_lon)]) if hu.any() else np.full(len(net.cells), np.nan)
    d_a = np.array([km(la, lo, net.node_lat[hn], net.node_lon[hn]).min() for la, lo in zip(net.cell_lat, net.cell_lon)])
    d_s = np.array([km(la, lo, net.node_lat[net.station_node], net.node_lon[net.station_node]).min()
                    for la, lo in zip(net.cell_lat, net.cell_lon)])
    print(f"straight-line distance from cell centres (median / 90th pct / max, km):")
    print(f"  to nearest station:                 {np.median(d_s):.1f} / {np.percentile(d_s, 90):.1f} / {d_s.max():.1f}")
    print(f"  to nearest hospital (non-urgent):   {np.median(d_a):.1f} / {np.percentile(d_a, 90):.1f} / {d_a.max():.1f}")
    print(f"  to nearest urgent-capable hospital: {np.nanmedian(d_u):.1f} / {np.nanpercentile(d_u, 90):.1f} / {np.nanmax(d_u):.1f}")
    if np.median(d_a) < 1.5:
        warn.append(f"Median distance to the nearest hospital is only {np.median(d_a):.1f} km, which suggests clinics "
                    "are counted as hospitals.")
    if meta.get("stations") and n_osm:
        print("stations from OSM (first 15):")
        for x in [x for x in meta["stations"] if x["source"] == "osm"][:15]:
            print(f"  {x['name'] or '(no name)'}")
    if "hospital_mode" in meta:
        print(f"hospital mode: {meta['hospital_mode']}")
    corr = meta.get("hospital_corrections") or {}
    for key, label in (("included_by_name", "added by hospital_include_names"),
                       ("excluded_by_name", "removed by hospital_exclude_names")):
        if corr.get(key):
            print(f"{label}: " + "; ".join(corr[key]))
    for key in ("include_unmatched", "exclude_unmatched"):
        if corr.get(key):
            warn.append(f"hospital_{key.split('_')[0]}_names patterns that matched no OSM hospital: "
                        + ", ".join(corr[key]) + ". Check the spelling, or add the hospital under extra_hospitals.")
    if "hospitals" in meta and meta["hospitals"]:
        print(f"kept hospitals ({len(meta['hospitals'])}):")
        for h in meta["hospitals"]:
            print(f"  {'URGENT ' if h['urgent'] else '       '}{h['name'] or '(no name)'}  "
                  f"[{h.get('source', 'osm')}, {h['footprint_m2']:.0f} m2, {h['lat']:.4f}, {h['lon']:.4f}]")
        nm = [h["name"].lower() for h in meta["hospitals"]]
        flag = [h["name"] for h in meta["hospitals"] if any(w in h["name"].lower() for w in
                ("maternity", "clinic", "school", "cancer", "eye", "dental", "lab"))]
        if flag:
            warn.append("Kept hospitals whose names suggest they may not run an emergency department: "
                        + "; ".join(flag) + ". Remove them with hospital_exclude_names if so.")

    # ---- map
    k = np.cos(np.radians(float(np.mean(net.node_lat))))
    fig, axes = plt.subplots(1, 2, figsize=(18, 9))
    ax = axes[0]
    style = {0: ("#444", 1.6), 1: ("#888", 1.0), 2: ("#bbb", 0.6)}
    for c in (2, 1, 0):
        m = net.edge_cls == c
        segs = [[(net.node_lon[u] * k, net.node_lat[u]), (net.node_lon[v] * k, net.node_lat[v])]
                for u, v in zip(net.edge_u[m], net.edge_v[m])]
        ax.add_collection(LineCollection(segs, colors=style[c][0], linewidths=style[c][1]))
    ax.scatter(net.node_lon[hn[~hu]] * k, net.node_lat[hn[~hu]], s=12, c="#f4a3a3", zorder=3,
               label=f"hospital, not urgent-capable ({int((~hu).sum())})")
    ax.scatter(net.node_lon[hn[hu]] * k, net.node_lat[hn[hu]], s=70, marker="P", c="#c62828", edgecolors="white",
               zorder=4, label=f"urgent-capable hospital ({int(hu.sum())})")
    st_src = np.array([x.get("source", "placed") for x in meta.get("stations", [])] or ["placed"] * len(net.station_node))
    for srcname, col in (("osm", "#1b4f9c"), ("placed", "#5fa8ff")):
        m = st_src == srcname
        if m.any():
            ax.scatter(net.node_lon[net.station_node[m]] * k, net.node_lat[net.station_node[m]], s=70, marker="s", c=col,
                       edgecolors="white", zorder=5,
                       label=f"station, {'from OSM' if srcname == 'osm' else 'placed by model'} ({int(m.sum())})")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_title("Road network, stations and hospitals")
    ax = axes[1]
    polys = [[(lng * k, lat) for lat, lng in h3.cell_to_boundary(c)] for c in net.cells]
    pc = PolyCollection(polys, array=net.cell_w, cmap="YlOrRd", edgecolors="#666", linewidths=0.4)
    ax.add_collection(pc)
    fig.colorbar(pc, ax=ax, fraction=0.03, label="share of demand")
    for z in np.unique(net.cell_zone):
        m = net.cell_zone == z
        ax.text(net.cell_lon[m].mean() * k, net.cell_lat[m].mean(), f"Z{z}", fontsize=11, weight="bold", ha="center")
    ax.scatter(net.node_lon[net.station_node] * k, net.node_lat[net.station_node], s=50, marker="s", c="#1b4f9c",
               edgecolors="white")
    ax.set_title("H3 cells: share of demand, and zones (Z0 = busiest)")
    for ax in axes:
        ax.set_aspect("equal")
        ax.autoscale()
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    out = Path(a.data) / "check_map.png"
    fig.savefig(out, dpi=110)
    print(f"\nmap: {out}")
    if warn:
        print("\nWARNINGS")
        for w in warn:
            print(" - " + w)
    else:
        print("\nno warnings")


if __name__ == "__main__":
    main()
