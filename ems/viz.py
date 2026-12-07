"""Stage 9: turn a simulator event log into an animated map.

* `write_html` - self-contained interactive map (Leaflet is embedded, so it opens
  offline; the OpenStreetMap basemap tiles need internet and can be switched off)
* `write_video` - MP4 (or GIF) for slides, drawn with matplotlib
"""
from __future__ import annotations

import bisect
import json
from pathlib import Path

import numpy as np

from .simulator import STATUS_NAMES

ASSETS = Path(__file__).parent / "viz_assets"
STATUS_COLORS = {"idle": "#2e9e44", "relocating": "#2f6fd6", "to_scene": "#e02424",
                 "on_scene": "#f08c00", "to_hospital": "#8e3fd0", "handover": "#d6409f"}
ROAD_STYLE = {0: ("#6b6b6b", 3.0), 1: ("#8f8f8f", 2.0), 2: ("#bdbdbd", 1.0)}


# --------------------------------------------------------------------------- #
# Trajectories (shared by HTML and video)
# --------------------------------------------------------------------------- #
def build_payload(log: dict, net, title: str = "") -> dict:
    lat, lon = net.node_lat, net.node_lon
    r5 = lambda x: round(float(x), 5)  # noqa: E731
    legs = {}
    for L in log["legs"]:
        end = L["cut"] if L["cut"] is not None else L["t1"]
        legs.setdefault(L["amb"], []).append({
            "s": L["status"], "t0": round(L["t0"], 3), "end": round(end, 3),
            "tt": [round(x, 3) for x in L["times"]],
            "xy": [[r5(lat[n]), r5(lon[n])] for n in L["nodes"]]})
    for v in legs.values():
        v.sort(key=lambda x: x["t0"])
    status = {}
    for t, a, s in log["status"]:
        status.setdefault(a, []).append([round(t, 3), s])
    ambs = [{"id": a["id"], "home": [r5(lat[net.station_node[a["home"]]]), r5(lon[net.station_node[a["home"]]])],
             "legs": legs.get(a["id"], []), "status": status.get(a["id"], [[0, 0]])}
            for a in log["ambulances"]]
    calls = [{"t": round(c["t"], 3), "xy": [r5(lat[c["node"]]), r5(lon[c["node"]])], "p": c["prio"],
              "ts": None if c["t_scene"] is None else round(c["t_scene"], 3),
              "td": None if c["t_dispatch"] is None else round(c["t_dispatch"], 3),
              "q": bool(c["queued"])} for c in log["calls"]]
    closures = [{"t0": c["t0"], "t1": c["t1"],
                 "xy": [[[r5(lat[net.edge_u[e]]), r5(lon[net.edge_u[e]])],
                         [r5(lat[net.edge_v[e]]), r5(lon[net.edge_v[e]])]] for e in c["edges"]]}
                for c in log["closures"]]
    seen, roads = set(), {0: [], 1: [], 2: []}
    for u, v, c in zip(net.edge_u.tolist(), net.edge_v.tolist(), net.edge_cls.tolist()):
        k = (min(u, v), max(u, v))
        if k in seen:
            continue
        seen.add(k)
        roads[c].append([[r5(lat[u]), r5(lon[u])], [r5(lat[v]), r5(lon[v])]])
    return {
        "title": title, "source": net.meta.get("source", ""),
        "statusNames": STATUS_NAMES, "statusColors": STATUS_COLORS,
        "ambs": ambs, "calls": calls, "closures": closures,
        "roads": {str(k): v for k, v in roads.items()},
        "stations": [[r5(lat[n]), r5(lon[n])] for n in net.station_node],
        "hospitals": [[r5(lat[n]), r5(lon[n]), bool(u)] for n, u in zip(net.hosp_node, net.hosp_urgent)],
        "center": [r5(np.mean(net.node_lat)), r5(np.mean(net.node_lon))],
        "bounds": [[r5(lat.min()), r5(lon.min())], [r5(lat.max()), r5(lon.max())]],
        "targets": [8, 15],
        "metrics": log.get("metrics", {}),
    }


def amb_state(amb: dict, t: float):
    """(lat, lon, status index) of one ambulance at time t (mirrors the JavaScript)."""
    st = amb["status"]
    i = bisect.bisect_right([x[0] for x in st], t) - 1
    s = st[max(i, 0)][1]
    legs = amb["legs"]
    j = bisect.bisect_right([L["t0"] for L in legs], t) - 1
    if j < 0:
        return amb["home"][0], amb["home"][1], s
    L = legs[j]
    tt, xy = L["tt"], L["xy"]
    tq = min(t, L["end"])
    k = bisect.bisect_right(tt, tq) - 1
    if k >= len(tt) - 1:
        return xy[-1][0], xy[-1][1], s
    k = max(k, 0)
    f = 0.0 if tt[k + 1] == tt[k] else (tq - tt[k]) / (tt[k + 1] - tt[k])
    return xy[k][0] + f * (xy[k + 1][0] - xy[k][0]), xy[k][1] + f * (xy[k + 1][1] - xy[k][1]), s


# --------------------------------------------------------------------------- #
# Interactive HTML
# --------------------------------------------------------------------------- #
_HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>__LEAFLET_CSS__</style>
<style>
  html,body{margin:0;height:100%;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;}
  #map{position:absolute;top:0;bottom:0;left:0;right:320px;background:#f4f2ee;}
  #side{position:absolute;top:0;bottom:0;right:0;width:320px;box-sizing:border-box;padding:14px 16px;
        overflow:auto;background:#fff;border-left:1px solid #ddd;font-size:13px;color:#222;}
  h1{font-size:15px;margin:0 0 4px} .sub{color:#666;font-size:12px;margin-bottom:10px}
  #clock{font-size:34px;font-weight:600;font-variant-numeric:tabular-nums;margin:6px 0 2px}
  .row{display:flex;gap:8px;align-items:center;margin:8px 0}
  button{font-size:14px;padding:6px 14px;border:1px solid #bbb;background:#f7f7f7;border-radius:6px;cursor:pointer}
  button:hover{background:#eee} select{font-size:13px;padding:4px}
  input[type=range]{width:100%}
  table{border-collapse:collapse;width:100%;margin-top:6px} td{padding:3px 0;border-bottom:1px solid #f0f0f0}
  td.v{text-align:right;font-variant-numeric:tabular-nums;font-weight:600}
  .lg{display:flex;align-items:center;gap:8px;margin:3px 0} .dot{width:12px;height:12px;border-radius:50%;display:inline-block}
  .sq{width:11px;height:11px;display:inline-block;background:#1b4f9c} .sec{margin-top:14px;font-weight:600}
  .note{color:#777;font-size:11px;margin-top:12px;line-height:1.4}
  .hosp{font:bold 12px sans-serif;color:#fff;background:#c62828;border-radius:3px;text-align:center;line-height:16px}
  .hosp.nu{background:#ef8a8a} .stn{background:#1b4f9c;border:2px solid #fff;box-shadow:0 0 2px #000}
</style></head>
<body><div id="map"></div>
<div id="side">
  <h1>__TITLE__</h1><div class="sub" id="sub"></div>
  <div id="clock">00:00</div>
  <div class="row"><button id="play">&#9654; Play</button>
    <label>Speed <select id="speed">
      <option value="1">1 min/s</option><option value="2">2 min/s</option><option value="5">5 min/s</option>
      <option value="10" selected>10 min/s</option><option value="20">20 min/s</option>
      <option value="30">30 min/s</option><option value="60">60 min/s</option></select></label></div>
  <input type="range" id="slider" min="0" max="1440" step="0.5" value="0">
  <table>
    <tr><td>Calls waiting for an ambulance</td><td class="v" id="c_wait">0</td></tr>
    <tr><td>&nbsp;&nbsp;of which in the queue</td><td class="v" id="c_queue">0</td></tr>
    <tr><td>Calls reached so far</td><td class="v" id="c_served">0</td></tr>
    <tr><td>Mean response time so far</td><td class="v" id="c_rt">&ndash;</td></tr>
    <tr><td>Reached within target</td><td class="v" id="c_tgt">&ndash;</td></tr>
    <tr><td>Ambulances busy</td><td class="v" id="c_busy">0</td></tr>
    <tr><td>Road closures active</td><td class="v" id="c_clo">0</td></tr>
  </table>
  <div class="sec">Ambulances</div><div id="legend"></div>
  <div class="sec">Map</div>
  <div class="lg"><span class="dot" style="background:#e02424;border:2px solid #600"></span>Urgent call</div>
  <div class="lg"><span class="dot" style="background:#ffd43b;border:2px solid #7a5d00"></span>Non-urgent call</div>
  <div class="lg"><span class="dot" style="background:#fff;border:2px dashed #000"></span>Call in the queue</div>
  <div class="lg"><span class="sq stn"></span>Station</div>
  <div class="lg"><span class="hosp" style="width:16px">H</span>Hospital (pale = not for urgent calls)</div>
  <div class="lg"><span style="display:inline-block;width:18px;height:4px;background:#ff0000"></span>Closed road</div>
  <div class="row"><label><input type="checkbox" id="tiles"> OpenStreetMap basemap (needs internet)</label></div>
  <div class="row"><label><input type="checkbox" id="roads" checked> Simulated road network</label></div>
  <div class="note" id="note"></div>
</div>
<script>__LEAFLET_JS__</script>
<script>
const D = __DATA__;
const map = L.map('map', {preferCanvas: true, zoomSnap: 0.25});
map.fitBounds(D.bounds, {padding: [10, 10]});
const tiles = L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',
  {maxZoom: 19, attribution: '&copy; OpenStreetMap contributors'});
const roadLayer = L.layerGroup().addTo(map);
const styles = {"0": ["#6b6b6b", 3], "1": ["#8f8f8f", 2], "2": ["#c4c4c4", 1]};
for (const c of ["2", "1", "0"]) {
  L.polyline(D.roads[c], {color: styles[c][0], weight: styles[c][1], opacity: 0.8, interactive: false}).addTo(roadLayer);
}
document.getElementById('tiles').checked = D.source === 'osm';
if (D.source === 'osm') tiles.addTo(map);
document.getElementById('tiles').onchange = e => e.target.checked ? tiles.addTo(map) : map.removeLayer(tiles);
document.getElementById('roads').onchange = e => e.target.checked ? roadLayer.addTo(map) : map.removeLayer(roadLayer);
document.getElementById('sub').textContent = D.subtitle || '';
document.getElementById('note').innerHTML = D.source === 'synthetic'
  ? 'Synthetic test network: roads are a generated grid over Karachi\'s area and do not match real streets. Rebuild the data with the OSM option for the real network.'
  : 'Road network from OpenStreetMap.';

for (const s of D.stations) L.marker(s, {icon: L.divIcon({className: 'stn', iconSize: [12, 12]}), zIndexOffset: 500}).addTo(map).bindTooltip('Station');
for (const h of D.hospitals) L.marker([h[0], h[1]], {icon: L.divIcon({className: 'hosp' + (h[2] ? '' : ' nu'), html: 'H', iconSize: [16, 16]}), zIndexOffset: 600})
  .addTo(map).bindTooltip(h[2] ? 'Hospital (urgent-capable)' : 'Hospital');

const lg = document.getElementById('legend');
D.statusNames.forEach(n => { lg.insertAdjacentHTML('beforeend',
  `<div class="lg"><span class="dot" style="background:${D.statusColors[n]}"></span>${n.replace('_', ' ')}</div>`); });

// ---------- helpers
function bs(arr, t, key) { // index of last element with key <= t
  let lo = 0, hi = arr.length - 1, r = -1;
  while (lo <= hi) { const m = (lo + hi) >> 1; if (key(arr[m]) <= t) { r = m; lo = m + 1; } else hi = m - 1; }
  return r;
}
function ambState(a, t) {
  const si = bs(a.status, t, x => x[0]);
  const s = a.status[Math.max(si, 0)][1];
  const j = bs(a.legs, t, L => L.t0);
  if (j < 0) return [a.home[0], a.home[1], s];
  const L = a.legs[j], tq = Math.min(t, L.end);
  const k = bs(L.tt, tq, x => x);
  if (k >= L.tt.length - 1) return [L.xy[L.xy.length - 1][0], L.xy[L.xy.length - 1][1], s];
  const kk = Math.max(k, 0), d = L.tt[kk + 1] - L.tt[kk], f = d > 0 ? (tq - L.tt[kk]) / d : 0;
  return [L.xy[kk][0] + f * (L.xy[kk + 1][0] - L.xy[kk][0]), L.xy[kk][1] + f * (L.xy[kk + 1][1] - L.xy[kk][1]), s];
}

// ---------- dynamic layers
const callLayer = L.layerGroup().addTo(map);
const callMarkers = D.calls.map(c => L.circleMarker(c.xy, {radius: c.p === 1 ? 7 : 6,
  color: c.p === 1 ? '#600' : '#7a5d00', weight: 2, fillColor: c.p === 1 ? '#e02424' : '#ffd43b', fillOpacity: 0.95})
  .bindTooltip(`${c.p === 1 ? 'Urgent' : 'Non-urgent'} call`));
const closLayer = L.layerGroup().addTo(map);
const closLines = D.closures.map(c => L.polyline(c.xy, {color: '#ff0000', weight: 6, opacity: 0.9}));
map.createPane('ambPane'); map.getPane('ambPane').style.zIndex = 650;
const ambRenderer = L.svg({pane: 'ambPane'});
const ambMarkers = D.ambs.map(a => L.circleMarker(a.home, {radius: 8, color: '#fff', weight: 2, fillOpacity: 1, pane: 'ambPane', renderer: ambRenderer})
  .bindTooltip('Ambulance ' + a.id).addTo(map));

let t = 0, playing = false, last = null;
const slider = document.getElementById('slider');
function fmt(m) { const mm = Math.floor(((m % 1440) + 1440) % 1440); return String(Math.floor(mm / 60)).padStart(2, '0') + ':' + String(mm % 60).padStart(2, '0'); }

function render() {
  document.getElementById('clock').textContent = fmt(t);
  slider.value = t;
  let busy = 0;
  const stacks = {};
  D.ambs.forEach((a, i) => {
    let [la, lo, s] = ambState(a, t);
    if (s === 0) {  // spread idle ambulances sharing a station so each is visible
      const key = la.toFixed(5) + ',' + lo.toFixed(5);
      const n = stacks[key] = (stacks[key] || 0) + 1;
      if (n > 1) { const ang = (n - 2) * 1.2566; la += 0.0016 * Math.sin(ang); lo += 0.0016 * Math.cos(ang); }
    }
    const m = ambMarkers[i];
    m.setLatLng([la, lo]);
    m.setStyle({fillColor: D.statusColors[D.statusNames[s]]});
    if (s >= 2) busy++;
  });
  let wait = 0, queue = 0, served = 0, rtSum = 0, inT = 0;
  D.calls.forEach((c, i) => {
    const active = c.t <= t && (c.ts === null || t < c.ts);
    const mk = callMarkers[i];
    if (active) {
      wait++;
      const q = c.q && (c.td === null || t < c.td);
      if (q) queue++;
      mk.setStyle({dashArray: q ? '3 3' : null, color: q ? '#000' : (c.p === 1 ? '#600' : '#7a5d00')});
      if (!callLayer.hasLayer(mk)) callLayer.addLayer(mk);
    } else if (callLayer.hasLayer(mk)) callLayer.removeLayer(mk);
    if (c.ts !== null && c.ts <= t) { served++; const rt = c.ts - c.t; rtSum += rt; if (rt <= D.targets[c.p - 1]) inT++; }
  });
  let nc = 0;
  D.closures.forEach((c, i) => {
    const on = c.t0 <= t && t < c.t1; if (on) nc++;
    if (on && !closLayer.hasLayer(closLines[i])) closLayer.addLayer(closLines[i]);
    if (!on && closLayer.hasLayer(closLines[i])) closLayer.removeLayer(closLines[i]);
  });
  document.getElementById('c_wait').textContent = wait;
  document.getElementById('c_queue').textContent = queue;
  document.getElementById('c_served').textContent = served;
  document.getElementById('c_rt').textContent = served ? (rtSum / served).toFixed(1) + ' min' : '–';
  document.getElementById('c_tgt').textContent = served ? Math.round(100 * inT / served) + '%' : '–';
  document.getElementById('c_busy').textContent = busy + ' / ' + D.ambs.length;
  document.getElementById('c_clo').textContent = nc;
}
function frame(ts) {
  if (!playing) { last = null; return; }
  if (last !== null) {
    t += (ts - last) / 1000 * parseFloat(document.getElementById('speed').value);
    if (t >= 1440) { t = 1440; playing = false; document.getElementById('play').innerHTML = '&#9654; Play'; }
  }
  last = ts; render(); requestAnimationFrame(frame);
}
document.getElementById('play').onclick = () => {
  playing = !playing;
  document.getElementById('play').innerHTML = playing ? '&#10074;&#10074; Pause' : '&#9654; Play';
  if (playing) { if (t >= 1440) t = 0; requestAnimationFrame(frame); }
};
slider.oninput = () => { t = parseFloat(slider.value); render(); };
const start = parseFloat(new URLSearchParams(location.search).get('t') || '0');
t = isNaN(start) ? 0 : start;
render();
if (new URLSearchParams(location.search).get('play') === '1') document.getElementById('play').click();
</script></body></html>
"""


def write_html(payload: dict, out_path, subtitle: str = ""):
    payload = dict(payload, subtitle=subtitle)
    html = (_HTML.replace("__LEAFLET_CSS__", (ASSETS / "leaflet.css").read_text())
            .replace("__LEAFLET_JS__", (ASSETS / "leaflet.js").read_text())
            .replace("__TITLE__", payload.get("title") or "Ambulance simulation")
            .replace("__DATA__", json.dumps(payload, separators=(",", ":"))))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(html, encoding="utf-8")


# --------------------------------------------------------------------------- #
# Video (MP4 / GIF)
# --------------------------------------------------------------------------- #
def write_video(payload: dict, out_path, start_min=7 * 60, end_min=10 * 60, step_min=1.0, fps=20, dpi=110):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, PillowWriter
    from matplotlib.collections import LineCollection

    fig, ax = plt.subplots(figsize=(11, 8))
    k = np.cos(np.radians(payload["center"][0]))
    for c in ("2", "1", "0"):
        col, w = ROAD_STYLE[int(c)]
        segs = [[(p[1] * k, p[0]) for p in s] for s in payload["roads"][c]]
        ax.add_collection(LineCollection(segs, colors=col, linewidths=w * 0.6, zorder=1))
    st = np.array(payload["stations"])
    ax.scatter(st[:, 1] * k, st[:, 0], marker="s", s=40, c="#1b4f9c", edgecolors="white", zorder=3, label="station")
    hs = np.array([h[:2] for h in payload["hospitals"]])
    ax.scatter(hs[:, 1] * k, hs[:, 0], marker="P", s=90, c="#c62828", edgecolors="white", zorder=3, label="hospital")
    (b0, b1) = payload["bounds"]
    ax.set_xlim(b0[1] * k, b1[1] * k)
    ax.set_ylim(b0[0], b1[0])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    calls_sc = ax.scatter([], [], s=90, marker="^", edgecolors="black", linewidths=0.8, zorder=4)
    amb_sc = ax.scatter([], [], s=70, edgecolors="white", linewidths=1.2, zorder=5)
    clos = LineCollection([], colors="red", linewidths=3.5, zorder=2)
    ax.add_collection(clos)
    title = ax.set_title("")
    names, colors = payload["statusNames"], payload["statusColors"]
    for n in names:
        ax.scatter([], [], c=colors[n], s=50, label=n.replace("_", " "))
    ax.scatter([], [], c="#e02424", marker="^", edgecolors="black", s=70, label="urgent call")
    ax.scatter([], [], c="#f2b705", marker="^", edgecolors="black", s=70, label="non-urgent call")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9, frameon=False)
    fig.subplots_adjust(left=0.02, right=0.80, top=0.94, bottom=0.03)
    frames = np.arange(start_min, end_min + 1e-9, step_min)

    def update(t):
        pos = [amb_state(a, t) for a in payload["ambs"]]
        amb_sc.set_offsets([(p[1] * k, p[0]) for p in pos])
        amb_sc.set_color([colors[names[p[2]]] for p in pos])
        act = [c for c in payload["calls"] if c["t"] <= t and (c["ts"] is None or t < c["ts"])]
        calls_sc.set_offsets([(c["xy"][1] * k, c["xy"][0]) for c in act] or np.zeros((0, 2)))
        calls_sc.set_color(["#e02424" if c["p"] == 1 else "#f2b705" for c in act])
        clos.set_segments([[(p[1] * k, p[0]) for p in seg] for c in payload["closures"]
                           if c["t0"] <= t < c["t1"] for seg in c["xy"]])
        mm = int(t) % 1440
        busy = sum(p[2] >= 2 for p in pos)
        title.set_text(f"{payload.get('title', '')}   {mm // 60:02d}:{mm % 60:02d}   "
                       f"calls waiting: {len(act)}   busy: {busy}/{len(pos)}")
        return amb_sc, calls_sc, clos, title

    from matplotlib.animation import FuncAnimation
    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix == ".gif":
        anim.save(out_path, writer=PillowWriter(fps=fps), dpi=dpi)
    else:
        anim.save(out_path, writer=FFMpegWriter(fps=fps, codec="libx264", extra_args=["-preset", "veryfast", "-pix_fmt", "yuv420p"]), dpi=dpi)
    plt.close(fig)
