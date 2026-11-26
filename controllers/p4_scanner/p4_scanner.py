"""
ESP32-P4 conveyor barcode scan station (Webots supervisor controller, Python).

The supervisor spawns packed items (random size, yaw, label position and
label rotation) onto a high-speed belt and moves them at belt speed.
A downward 1280x720 camera above the belt feeds the ESP32-P4 pipeline
emulator; its compute budget decides which frames / ROIs get decoded.

Items turn GREEN when their EAN-13 is read, RED when they leave the scan
zone unread (no-read -> reject bin in a real line).

Args:  controllerArgs ["--mode=p4_roi", "--speed=2.5", "--items=60"]
  or   env P4CV_MODE, P4CV_SPEED, P4CV_ITEMS (0 = run forever), P4CV_QUIT=1
Modes: naive_mcu | p4_fullframe | p4_roi | ideal_gpu
"""
import csv
import json
import math
import os
import sys
import time

import cv2
import numpy as np
from controller import Display, Supervisor

import ean13
import p4_pipeline as pp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RESULTS = os.path.join(ROOT, "results")
TEXDIR = os.path.join(ROOT, "worlds", "textures").replace("\\", "/")


def arg(name, default):
    env = os.environ.get("P4CV_" + name.upper())
    if env:
        return env
    for a in sys.argv[1:]:
        if a.startswith(f"--{name}="):
            return a.split("=", 1)[1]
    return default


cfg = json.load(open(os.path.join(HERE, "config.json")))
lab = json.load(open(os.path.join(HERE, "labels.json")))
MODE = arg("mode", cfg["default_mode"])
SPEED = float(arg("speed", cfg["default_speed"]))
N_ITEMS = int(arg("items", "0"))
QUIT = arg("quit", "0") == "1"
SHOW = arg("display", "1") == "1"
rng = np.random.default_rng(int(arg("seed", "11")))
mcfg, ccfg, rcfg, icfg = cfg["modes"][MODE], cfg["compute"], cfg["roi"], cfg["items"]
belt = lab["belt"]
LBL_L, LBL_W = lab["label_size_m"]

sup = Supervisor()
dt_ms = int(sup.getBasicTimeStep())
dt = dt_ms / 1000.0
period = max(dt_ms, int(round(mcfg["frame_period_ms"] / dt_ms)) * dt_ms)
cam = sup.getDevice("scan_cam")
cam.enable(period)
W, H = cam.getWidth(), cam.getHeight()
display = sup.getDevice("p4_view") if SHOW else None
root_children = sup.getRoot().getField("children")
belt_tt = sup.getFromDef("BELT_TT")
belt_tt_field = belt_tt.getField("translation") if belt_tt else None

scanner_pos = sup.getSelf().getPosition()
geom = pp.DownCamera(W, H, cam.getFov(), scanner_pos)
sensor = pp.SensorModel(mcfg, rng)
compute = pp.ComputeModel(ccfg, mcfg["dual_core"])
tracker = pp.Tracker(rcfg["track_gate_px"])
BELT_TOP = belt["top"]
HALF = belt["length"] / 2
X_SPAWN, X_EXIT = -HALF + 0.25, HALF - 0.05
fov_half_m = (H / 2) / geom.px_per_m(BELT_TOP)
X_DECIDE = scanner_pos[0] + fov_half_m + 0.15      # item must be read before here (diverter)

print(f"[p4_scanner] mode={MODE} ({mcfg['label']}) belt={SPEED} m/s fps={1000/period:.0f} "
      f"res={W}x{H} {1000/geom.px_per_m(BELT_TOP):.3f} mm/px at belt, "
      f"{lab['module_mm']*geom.px_per_m(BELT_TOP)/1000:.2f} px/module")


# ----------------------------------------------------------------------------- items
class Item:
    pass


items, done_items = [], []
label_idx = int(rng.integers(0, len(lab["labels"])))
spawned = 0


pool = []
node_count = 0


def new_node():
    """Item nodes are recycled: Webots can crash when imported nodes are removed."""
    global node_count
    k = node_count
    node_count += 1
    root_children.importMFNodeFromString(-1, (
        f'DEF ITEM_{k} Solid {{ translation 0 0 -5 name "item_{k}" children [ '
        f'Shape {{ appearance PBRAppearance {{ baseColor 0.7 0.55 0.4 roughness 0.9 metalness 0 }} geometry Box {{ size 0.2 0.2 0.1 }} }} '
        f'Pose {{ children [ Shape {{ appearance PBRAppearance {{ baseColorMap ImageTexture {{ url [ "{TEXDIR}/art/art_0.png" ] }} '
        f'roughness 0.9 metalness 0 }} geometry Plane {{ size 0.2 0.2 }} }} ] }} '
        f'Pose {{ children [ Shape {{ appearance PBRAppearance {{ baseColorMap ImageTexture {{ url [ "{TEXDIR}/labels/label_000.png" ] }} '
        f'roughness 0.7 metalness 0 }} geometry Plane {{ size {LBL_L:.4f} {LBL_W:.4f} }} }} ] }} ] }}'))
    n = sup.getFromDef(f"ITEM_{k}")
    ch = n.getField("children")
    box_shape, art_pose, lbl_pose = ch.getMFNode(0), ch.getMFNode(1), ch.getMFNode(2)
    art_shape = art_pose.getField("children").getMFNode(0)
    lbl_shape = lbl_pose.getField("children").getMFNode(0)
    tex = lambda shp: shp.getField("appearance").getSFNode().getField("baseColorMap").getSFNode().getField("url")
    return {"node": n, "tr": n.getField("translation"), "rot": n.getField("rotation"),
            "size": box_shape.getField("geometry").getSFNode().getField("size"),
            "color": box_shape.getField("appearance").getSFNode().getField("baseColor"),
            "art_pose": art_pose.getField("translation"), "art_url": tex(art_shape),
            "art_size": art_shape.getField("geometry").getSFNode().getField("size"),
            "lbl_pose": lbl_pose.getField("translation"), "lbl_rot": lbl_pose.getField("rotation"),
            "lbl_url": tex(lbl_shape)}


def spawn():
    global label_idx, spawned
    it = Item()
    it.L = rng.uniform(*icfg["length"]); it.W = rng.uniform(*icfg["width"]); it.H = rng.uniform(*icfg["height"])
    it.yaw = math.radians(rng.uniform(-icfg["yaw_deg"], icfg["yaw_deg"]))
    it.x = X_SPAWN - it.L / 2
    it.y = rng.uniform(-icfg["lateral_jitter"], icfg["lateral_jitter"])
    rel = rng.integers(0, 4) * math.pi / 2 + math.radians(rng.uniform(-1, 1) * icfg["label_yaw_jitter_deg"])
    # label footprint inside the top face
    ex = abs(LBL_L * math.cos(rel)) + abs(LBL_W * math.sin(rel))
    ey = abs(LBL_L * math.sin(rel)) + abs(LBL_W * math.cos(rel))
    it.lx = rng.uniform(-1, 1) * max(0.0, (it.L - ex) / 2 - 0.01)
    it.ly = rng.uniform(-1, 1) * max(0.0, (it.W - ey) / 2 - 0.01)
    it.lrel = rel
    entry = lab["labels"][label_idx % len(lab["labels"])]
    label_idx += 1
    it.code = entry["code"]
    it.id = spawned
    spawned += 1
    color = np.array([0.74, 0.58, 0.40]) + rng.normal(0, 0.03, 3)
    art = f"{TEXDIR}/art/art_{int(rng.integers(0, 4))}.png"
    lbl = f"{TEXDIR}/{entry['file']}"
    ztop = it.H / 2
    if pool:
        h = pool.pop()
    else:
        h = new_node()
    it.h = h
    h["size"].setSFVec3f([it.L, it.W, it.H])
    h["color"].setSFColor([float(c) for c in color])
    h["art_url"].setMFString(0, art)
    h["art_size"].setSFVec2f([it.L - 0.004, it.W - 0.004])
    h["art_pose"].setSFVec3f([0, 0, ztop + 0.0004])
    h["lbl_url"].setMFString(0, lbl)
    h["lbl_pose"].setSFVec3f([it.lx, it.ly, ztop + 0.0009])
    h["lbl_rot"].setSFRotation([0, 0, 1, rel])
    h["rot"].setSFRotation([0, 0, 1, it.yaw])
    h["tr"].setSFVec3f([it.x, it.y, BELT_TOP + it.H / 2])
    it.tr, it.color = h["tr"], h["color"]
    it.state = "pending"          # pending | read | noread
    it.opportunity_t = None       # first time label fully inside the image
    it.read_t = None
    it.read_x = None
    it.t_spawn = t
    items.append(it)
    return it


def label_corners(it):
    c, s = math.cos(it.yaw), math.sin(it.yaw)
    lx = it.x + c * it.lx - s * it.ly
    ly = it.y + s * it.lx + c * it.ly
    a = it.yaw + it.lrel
    ca, sa = math.cos(a), math.sin(a)
    z = BELT_TOP + it.H
    pts = []
    for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        px = lx + ca * dx * LBL_L / 2 - sa * dy * LBL_W / 2
        py = ly + sa * dx * LBL_L / 2 + ca * dy * LBL_W / 2
        pts.append(geom.project(px, py, z))
    return pts


def item_region(it):
    c, s = math.cos(it.yaw), math.sin(it.yaw)
    z = BELT_TOP + it.H
    us, vs = [], []
    for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        u, v = geom.project(it.x + c * dx * it.L / 2 - s * dy * it.W / 2, it.y + s * dx * it.L / 2 + c * dy * it.W / 2, z)
        us.append(u); vs.append(v)
    return int(min(us)), int(min(vs)), int(max(us)) + 1, int(max(vs)) + 1


def inside(pts, m=3):
    return all(m <= u <= W - m and m <= v <= H - m for u, v in pts)


# ----------------------------------------------------------------------------- stats
st = {"frames": 0, "frames_dropped": 0, "roi_dropped": 0, "decode_attempts": 0, "decode_px": 0,
      "dedup_skips": 0, "misreads": 0, "false_rois": 0, "latency": [], "blur": []}
os.makedirs(RESULTS, exist_ok=True)
tag = f"{MODE}_v{SPEED:.1f}"
item_csv = open(os.path.join(RESULTS, f"items_{tag}.csv"), "w", newline="")
iw = csv.writer(item_csv)
iw.writerow(["id", "code", "L", "W", "H", "label_rel_deg", "had_opportunity", "state", "read_latency_ms", "read_x"])


def finish_item(it):
    lat = (it.read_t - it.opportunity_t) * 1000 if (it.read_t and it.opportunity_t) else ""
    iw.writerow([it.id, it.code, round(it.L, 3), round(it.W, 3), round(it.H, 3),
                 round(math.degrees(it.lrel) % 360, 1), it.opportunity_t is not None, it.state,
                 round(lat, 1) if lat != "" else "", round(it.read_x, 3) if it.read_x else ""])
    done_items.append(it)


def register_read(code, t_ready):
    cands = [it for it in items if it.code == code and it.state == "pending"]
    if not cands:
        if not any(it.code == code for it in items):
            st["misreads"] += 1
        return
    it = cands[0]
    it.state = "read"
    it.read_t = t_ready
    it.read_x = it.x + SPEED * (t_ready - t)
    it.color.setSFColor([0.15, 0.75, 0.25])


def summary(wall):
    n = len(done_items)
    reads = sum(i.state == "read" and i.read_x is not None and i.read_x <= X_DECIDE for i in done_items)
    reads_any = sum(i.state == "read" for i in done_items)
    opp = sum(i.opportunity_t is not None for i in done_items)
    reads_opp = sum(i.state == "read" for i in done_items if i.opportunity_t is not None)
    lat = np.array(st["latency"]) * 1000 if st["latency"] else np.zeros(1)
    sim_t = t
    return {
        "mode": MODE, "label": mcfg["label"], "speed_mps": SPEED, "fps": 1000 / period,
        "exposure_ms": mcfg["exposure_ms"], "resolution": f"{W}x{H}",
        "items": n, "items_per_min": round(n / max(sim_t, 1e-6) * 60, 1),
        "read_rate": round(reads_any / n, 4) if n else None,
        "read_rate_before_diverter": round(reads / n, 4) if n else None,
        "items_with_full_label_view": opp,
        "read_rate_given_view": round(reads_opp / opp, 4) if opp else None,
        "no_reads": n - reads_any, "misreads": st["misreads"],
        "frames": st["frames"], "frames_dropped_compute": st["frames_dropped"],
        "rois_dropped_compute": st["roi_dropped"], "decode_attempts": st["decode_attempts"],
        "dedup_skips": st["dedup_skips"],
        "avg_decode_px_per_frame": round(st["decode_px"] / max(1, st["frames"])),
        "pixel_reduction_vs_fullframe": round(1 - st["decode_px"] / max(1, st["frames"] * W * H), 4),
        "decode_latency_ms_p50": round(float(np.percentile(lat, 50)), 2),
        "decode_latency_ms_p95": round(float(np.percentile(lat, 95)), 2),
        "max_blur_px": round(max(st["blur"]) if st["blur"] else 0, 2),
        "cpu_load_core0": round(compute.used[0] / max(sim_t, 1e-6), 4),
        "cpu_load_core1": round(compute.used[1] / max(sim_t, 1e-6), 4),
        "sim_time_s": round(sim_t, 2), "wall_time_s": round(wall, 1),
        "compute_model": ccfg,
    }


# ----------------------------------------------------------------------------- overlay
def draw(img, rois, info):
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for r in rois:
        tr = r.get("track")
        col = (0, 220, 255)
        if tr is not None and tr.get("decoded"):
            col = (0, 255, 0)
        if r.get("skipped"):
            col = (160, 160, 160)
        cv2.rectangle(vis, (r["x0"], r["y0"]), (r["x1"] - 1, r["y1"] - 1), col, 4)
        if tr is not None and tr.get("decoded"):
            cv2.putText(vis, tr["decoded"], (r["x0"], max(30, r["y0"] - 10)), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 0), 3)
    small = cv2.resize(vis, (400, 225), interpolation=cv2.INTER_AREA)
    y = 13
    for line in info:
        cv2.putText(small, line, (4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 3)
        cv2.putText(small, line, (4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
        y += 13
    ir = display.imageNew(cv2.cvtColor(small, cv2.COLOR_BGR2BGRA).tobytes(), Display.BGRA, 400, 225)
    display.imagePaste(ir, 0, 0, False)
    display.imageDelete(ir)


# ----------------------------------------------------------------------------- main loop
t = 0.0
step_i = 0
wall0 = time.time()
belt_phase = 0.0
next_gap = 0.0
frame_div = period // dt_ms
z_ref = BELT_TOP + 0.12     # typical item top for tracker motion prediction

while sup.step(dt_ms) != -1:
    t += dt
    step_i += 1

    # --- belt + items (kinematic)
    belt_phase = (belt_phase - SPEED * dt / belt["length"]) % 1.0
    if belt_tt_field:
        belt_tt_field.setSFVec2f([belt_phase, 0])
    last = items[-1] if items else None
    if (N_ITEMS == 0 or spawned < N_ITEMS) and (last is None or last.x - last.L / 2 > X_SPAWN + next_gap):
        spawn()
        next_gap = rng.uniform(*icfg["gap"])
    for it in list(items):
        it.x += SPEED * dt
        it.tr.setSFVec3f([it.x, it.y, BELT_TOP + it.H / 2])
        if it.opportunity_t is None and abs(it.x - scanner_pos[0]) < 0.5 and inside(label_corners(it)):
            it.opportunity_t = t
        if it.state == "pending" and it.x - it.L / 2 > scanner_pos[0] + fov_half_m:
            it.state = "noread"
            it.color.setSFColor([0.85, 0.12, 0.1])
        if it.x - it.L / 2 > X_EXIT:
            finish_item(it)
            it.tr.setSFVec3f([0, 0, -5])       # park under the floor, reuse later
            pool.append(it.h)
            items.remove(it)

    # --- camera frame
    if step_i % frame_div == 0:
        st["frames"] += 1
        raw = np.frombuffer(cam.getImage(), np.uint8).reshape(H, W, 4)
        gray = cv2.cvtColor(raw, cv2.COLOR_BGRA2GRAY)
        regions = [(0, 0, W, H, 0.0, -SPEED * geom.px_per_m(BELT_TOP))]
        for it in items:
            if abs(it.x - scanner_pos[0]) < 0.6:
                x0, y0, x1, y1 = item_region(it)
                regions.append((x0, y0, x1, y1, 0.0, -SPEED * geom.px_per_m(BELT_TOP + it.H)))
        img, blur = sensor.apply(gray, regions)
        st["blur"].append(blur)
        t_cap = t
        t_next = t_cap + period / 1000.0          # next frame arrives: late work is dropped
        unl = mcfg["unlimited_compute"]
        rois = []

        if mcfg["roi_gating"]:
            t_ready = t_cap + compute.ppa_latency(W * H)
            small = pp.ppa_downscale(img, rcfg["downscale"])
            fin0 = compute.try_run(0, t_ready, compute.cyc_detect(small.size) + ccfg["tracker_cycles"], t_next, unl)
            if fin0 is None:
                st["frames_dropped"] += 1
            else:
                tracker.predict(-SPEED * period / 1000 * geom.px_per_m(z_ref))
                rois = tracker.associate(pp.detect_rois(small, rcfg["downscale"], (H, W), rcfg), st["frames"])
                n_dec = 0
                for r in rois:
                    tr = r["track"]
                    if tr["decoded"]:
                        r["skipped"] = True
                        st["dedup_skips"] += 1
                        continue
                    if tr["attempts"] >= rcfg["max_attempts"]:
                        r["skipped"] = True          # persistent decoy (printed stripes etc.)
                        continue
                    if n_dec >= rcfg["max_rois_per_frame"]:
                        break
                    px = pp.roi_area(r)
                    diag = math.hypot(r["x1"] - r["x0"], r["y1"] - r["y0"])
                    cyc = compute.cyc_decode_roi(px, diag, ccfg["scanlines"])
                    t_crop = fin0 + compute.ppa_latency(px)
                    # decode lives on core 1; spill to core 0 only if core 1 is busy and core 0 is idle
                    fin = compute.try_run(1, t_crop, cyc, t_next, unl)
                    if fin is None and mcfg["dual_core"]:
                        fin = compute.try_run(0, t_crop, cyc, t_next, unl)
                    if fin is None:
                        st["roi_dropped"] += 1
                        continue
                    n_dec += 1
                    st["decode_attempts"] += 1
                    st["decode_px"] += px
                    tr["attempts"] += 1
                    code, _ = ean13.decode(img[r["y0"]:r["y1"], r["x0"]:r["x1"]], n_lines=ccfg["scanlines"])
                    if os.environ.get("P4CV_DEBUG") == "1":
                        print(f"dec f={st['frames']} px={px} cyc={cyc/1e6:.2f}M lat={(fin-t_cap)*1000:.1f}ms code={code}", flush=True)
                    if code:
                        tr["decoded"] = code
                        st["latency"].append(fin - t_cap)
                        register_read(code, fin)
        else:
            core = compute.earliest_free(t_cap)
            fin = compute.try_run(core, t_cap, compute.cyc_decode_full(W * H), t_next, unl)
            if fin is None:
                st["frames_dropped"] += 1
            else:
                st["decode_attempts"] += 1
                st["decode_px"] += W * H
                # localisation shares the ROI search; the cost charged above is full-frame
                small = pp.ppa_downscale(img, rcfg["downscale"])
                rois = pp.detect_rois(small, rcfg["downscale"], (H, W), rcfg)
                for r in rois:
                    code, _ = ean13.decode(img[r["y0"]:r["y1"], r["x0"]:r["x1"]], n_lines=ccfg["scanlines"])
                    if code:
                        r["track"] = {"decoded": code}
                        st["latency"].append(fin - t_cap)
                        register_read(code, fin)

        if display is not None and st["frames"] % 3 == 0:
            n = len(done_items) + sum(i.state != "pending" for i in items)
            rd = sum(i.state == "read" for i in done_items + items)
            draw(img, rois, [
                f"{MODE}  {1000/period:.0f} FPS  exp {mcfg['exposure_ms']} ms  belt {SPEED} m/s",
                f"blur {blur:4.1f} px   items {n}  read {rd}  ({(rd/n*100 if n else 0):.0f}%)",
                f"core0 {compute.used[0]/max(t,1e-6)*100:3.0f}%  core1 {compute.used[1]/max(t,1e-6)*100:3.0f}%"
                f"  dropped {st['frames_dropped']}/{st['frames']}",
            ])

    if step_i % int(5.0 / dt) == 0:
        n = len(done_items)
        rd = sum(i.state == "read" for i in done_items)
        print(f"[p4_scanner] t={t:6.1f}s items done={n} read={rd} ({(rd/n*100 if n else 0):.1f}%) "
              f"misreads={st['misreads']} core0={compute.used[0]/t*100:.0f}% core1={compute.used[1]/t*100:.0f}%")

    if N_ITEMS and len(done_items) >= N_ITEMS:
        s = summary(time.time() - wall0)
        with open(os.path.join(RESULTS, f"summary_{tag}.json"), "w") as f:
            json.dump(s, f, indent=2)
        item_csv.close()
        print("[p4_scanner] SUMMARY " + json.dumps({k: v for k, v in s.items() if k != "compute_model"}))
        if QUIT:
            sup.simulationQuit(0)
        while sup.step(dt_ms) != -1:
            pass
        break
