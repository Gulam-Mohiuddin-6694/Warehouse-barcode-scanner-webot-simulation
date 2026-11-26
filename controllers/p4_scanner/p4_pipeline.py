"""
ESP32-P4 scan-station pipeline emulator (Webots-independent).

  Sensor   : exposure-dependent motion blur per item (each box top is at its
             own height, so its image speed differs), brightness, read noise.
  PPA      : SRM downscale for the ROI search; crop for decode (DMA, no CPU).
  Core 0   : structure-tensor ROI gating on the downscaled frame + tracker.
  Core 1   : EAN-13 scanline decode of ROI crops only (ean13.py).
  Budget   : stages -> cycles @ 400 MHz (config.json). Work that cannot start
             before the next frame is DROPPED, so the compute limit becomes
             missed reads, exactly as it would on the chip.
The cycle constants are engineering estimates. Replace them with numbers
measured on a real ESP32-P4.
"""
import math

import cv2
import numpy as np


# ----------------------------------------------------------------------------- blur / sensor
def blur_kernel(bx, by):
    length = math.hypot(bx, by)
    if length < 0.75:
        return None
    k = max(3, int(math.ceil(length)) | 1)
    kern = np.zeros((k, k), np.float32)
    c = k // 2
    ux, uy = bx / length, by / length
    n = max(4, int(length * 3))
    for i in range(n):
        t = (i / (n - 1) - 0.5) * length
        x, y = c + ux * t, c + uy * t
        x0, y0 = int(math.floor(x)), int(math.floor(y))
        fx, fy = x - x0, y - y0
        for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            if 0 <= x0 + dx < k and 0 <= y0 + dy < k:
                kern[y0 + dy, x0 + dx] += w
    return kern / kern.sum()


class SensorModel:
    def __init__(self, mode_cfg, rng):
        self.exp = mode_cfg["exposure_ms"] / 1000.0
        self.bright = mode_cfg.get("brightness", 1.0)
        self.noise = mode_cfg.get("read_noise_dn", 2.0)
        self.rng = rng

    def apply(self, gray, regions):
        """regions: list of (x0, y0, x1, y1, vx_px_s, vy_px_s), background first (full frame)."""
        out = gray.copy()
        max_blur = 0.0
        H, W = gray.shape
        for (x0, y0, x1, y1, vx, vy) in regions:
            bx, by = vx * self.exp, vy * self.exp
            max_blur = max(max_blur, math.hypot(bx, by))
            k = blur_kernel(bx, by)
            if k is None:
                continue
            m = k.shape[0]
            cx0, cx1 = min(max(x0, 0), W), min(max(x1, 0), W)
            cy0, cy1 = min(max(y0, 0), H), min(max(y1, 0), H)
            if cx1 - cx0 < 1 or cy1 - cy0 < 1:
                continue
            ex0, ey0 = max(0, cx0 - m), max(0, cy0 - m)
            ex1, ey1 = min(W, cx1 + m), min(H, cy1 + m)
            b = cv2.filter2D(gray[ey0:ey1, ex0:ex1], -1, k, borderType=cv2.BORDER_REPLICATE)
            out[cy0:cy1, cx0:cx1] = b[cy0 - ey0:cy1 - ey0, cx0 - ex0:cx1 - ex0]
        f = out.astype(np.float32) * self.bright
        if self.noise > 0:
            f += self.rng.normal(0, self.noise / max(self.bright, 0.2), f.shape).astype(np.float32)
        return np.clip(f, 0, 255).astype(np.uint8), max_blur


# ----------------------------------------------------------------------------- PPA
def ppa_downscale(gray, factor):
    h, w = gray.shape
    return cv2.resize(gray, (w // factor, h // factor), interpolation=cv2.INTER_AREA)


# ----------------------------------------------------------------------------- ROI gating (core 0)
def detect_rois(small, factor, full_shape, cfg):
    """1-D barcode candidates: high gradient energy AND one dominant gradient direction."""
    g = small.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    win = (cfg["tensor_win"], cfg["tensor_win"])
    jxx = cv2.boxFilter(gx * gx, -1, win)
    jyy = cv2.boxFilter(gy * gy, -1, win)
    jxy = cv2.boxFilter(gx * gy, -1, win)
    energy = jxx + jyy
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (energy + 1e-3)
    # bars alternate dark/light, so their signed gradients cancel; a single edge's do not
    sw = (cfg["sign_win"], cfg["sign_win"])
    mag = np.sqrt(gx * gx + gy * gy)
    cancel = np.sqrt(cv2.boxFilter(gx, -1, sw) ** 2 + cv2.boxFilter(gy, -1, sw) ** 2) / (cv2.boxFilter(mag, -1, sw) + 1e-3)
    e_thr = max(cfg["min_energy"], float(np.percentile(energy, 50)) * cfg["energy_k"])
    mask = ((energy > e_thr) & (coh > cfg["min_coherence"]) & (cancel < cfg["max_sign_ratio"])).astype(np.uint8)
    k = cfg.get("open_px", 3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    d = cfg.get("merge_px", 5)          # re-join fragments of one barcode
    mask = cv2.dilate(mask, np.ones((d, d), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    H, W = full_shape
    out = []
    min_area = cfg["min_area_px"] / (factor * factor)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area or w * h * factor * factor > cfg["max_area_px"]:
            continue
        pts = np.column_stack(np.nonzero(labels[y:y + h, x:x + w] == i))[:, ::-1] + [x, y]
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(pts.astype(np.float32))
        long_side, short_side = max(rw, rh), min(rw, rh)
        if short_side < 2 or long_side / max(short_side, 1) > cfg["max_aspect"]:
            continue
        score = float(coh[labels == i].mean())
        m = 1 + 2 * cfg["margin"]
        bw = (w * factor) * m + 16
        bh = (h * factor) * m + 16
        out.append(_box(cx * factor + factor / 2, cy * factor + factor / 2, bw, bh, W, H, "detected", score))
    out.sort(key=lambda r: -r["score"] * math.sqrt(roi_area(r)))
    return out


def _box(cx, cy, w, h, W, H, kind, score=0.0):
    return {"x0": int(max(0, cx - w / 2)), "y0": int(max(0, cy - h / 2)),
            "x1": int(min(W, cx + w / 2)), "y1": int(min(H, cy + h / 2)),
            "cx": cx, "cy": cy, "kind": kind, "score": score}


def roi_area(r):
    return (r["x1"] - r["x0"]) * (r["y1"] - r["y0"])


# ----------------------------------------------------------------------------- tracker (core 0)
class Tracker:
    """Belt-encoder tracker: a decoded label is never decoded again (saves core 1)."""

    def __init__(self, gate_px):
        self.tracks = []
        self.gate = gate_px
        self.next_id = 0

    def predict(self, dv_px):
        for t in self.tracks:
            t["cy"] += dv_px
            t["age"] += 1
        self.tracks = [t for t in self.tracks if t["cy"] > -200 and t["age"] - t["seen"] < 15]

    def associate(self, rois, frame_i):
        for r in rois:
            best, bd = None, self.gate
            for t in self.tracks:
                d = math.hypot(t["cx"] - r["cx"], t["cy"] - r["cy"])
                if d < bd:
                    best, bd = t, d
            if best is None:
                best = {"id": self.next_id, "cx": r["cx"], "cy": r["cy"], "decoded": None, "age": 0, "seen": 0,
                        "attempts": 0}
                self.next_id += 1
                self.tracks.append(best)
            best["cx"], best["cy"], best["seen"] = r["cx"], r["cy"], best["age"]
            r["track"] = best
        return rois


# ----------------------------------------------------------------------------- compute budget
class ComputeModel:
    def __init__(self, cfg, dual_core):
        self.c = cfg
        self.f = cfg["cpu_hz"]
        self.dual = dual_core
        self.busy = [0.0, 0.0]
        self.used = [0.0, 0.0]

    def cyc_detect(self, small_px):
        return small_px * self.c["cpp_roi_detect"]

    def cyc_decode_roi(self, roi_px, diag_px, n_lines):
        return (roi_px * self.c["cpp_orientation"] + n_lines * diag_px * self.c["cyc_per_scan_px"]
                + self.c["decode_overhead_cycles"])

    def cyc_decode_full(self, px):
        return px * self.c["cpp_fullframe_decode"] + self.c["decode_overhead_cycles"]

    def ppa_latency(self, px):
        return px / self.c["ppa_pixels_per_s"]

    def try_run(self, core, t_start, cycles, deadline, unlimited=False):
        """Queue a job on a core. It may start late (behind earlier jobs) but must
        start before `deadline` (normally the next frame), otherwise it is dropped."""
        if unlimited:
            return t_start
        core = core if self.dual else 0
        start = max(self.busy[core], t_start)
        if start > deadline + 1e-9:
            return None
        dt = cycles / self.f
        self.busy[core] = start + dt
        self.used[core] += dt
        return start + dt

    def earliest_free(self, t):
        cores = [0, 1] if self.dual else [0]
        return min(cores, key=lambda c: max(self.busy[c], t))


# ----------------------------------------------------------------------------- geometry
class DownCamera:
    """Pinhole camera looking straight down. Image up = world +x (downstream), image left = world +y."""

    def __init__(self, W, H, hfov, cam_pos):
        self.W, self.H = W, H
        self.f = (W / 2) / math.tan(hfov / 2)
        self.cx, self.cy, self.cz = cam_pos

    def project(self, X, Y, Z):
        dz = self.cz - Z
        return self.W / 2 - (Y - self.cy) * self.f / dz, self.H / 2 - (X - self.cx) * self.f / dz

    def px_per_m(self, Z):
        return self.f / (self.cz - Z)
