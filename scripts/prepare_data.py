"""Stage 1 (run once): build the network and the 24 hourly travel-time matrices.

    python scripts/prepare_data.py --out data/synthetic
    python scripts/prepare_data.py --config config/karachi.yaml --out data/karachi

The output folder is all later stages need; they never contact OSM again.
Re-run only if the study area, road filter, stations or hospitals change.
If only speeds/hourly multipliers change, delete matrices.npz and re-run with
--matrices-only (no new download).
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from ems.config import load_config  # noqa: E402
from ems.network import NetworkData, Router, build_osm, build_synthetic  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--matrices-only", action="store_true",
                    help="reuse the saved network, only recompute travel-time matrices")
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = Path(a.out)
    t0 = time.time()
    if a.matrices_only:
        net = NetworkData.load(out)
        (out / "matrices.npz").unlink(missing_ok=True)
    else:
        net = build_osm(cfg) if cfg["data"]["source"] == "osm" else build_synthetic(cfg)
        net.save(out)
    print(f"network: {net.n_nodes} nodes, {net.n_edges} directed edges, {len(net.cells)} H3 cells, "
          f"{len(net.station_node)} stations, {len(net.hosp_node)} hospitals "
          f"({int(net.hosp_urgent.sum())} urgent-capable)  [{time.time() - t0:.1f}s]")
    t1 = time.time()
    r = Router(net, cfg, matrices_path=out / "matrices.npz")
    T = r.T
    print(f"travel-time matrices: {T.shape} (hours x key x key), "
          f"unreachable pairs: {int(np.isinf(T).sum())}  [{time.time() - t1:.1f}s]")
    st2c = T[:, r.st_keys][:, :, r.c_keys]
    best = st2c.min(axis=1)
    print(f"nearest-station travel time to cells: median {np.median(best):.1f} min, "
          f"90th pct {np.percentile(best, 90):.1f} min (all hours)")


if __name__ == "__main__":
    main()
