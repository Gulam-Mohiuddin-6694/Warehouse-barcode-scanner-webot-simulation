"""
EAN-13 encode (for label textures) + scanline decoder (MCU-style).

The decoder is deliberately what you would write in C for the ESP32-P4:
orientation from the structure tensor -> rotate ROI -> a handful of averaged
scanlines -> adaptive binarisation -> run lengths -> guard/digit matching ->
checksum. No OpenCV barcode module, no zbar: deterministic and portable.
"""
import math

import cv2
import numpy as np

_L = {'0': '0001101', '1': '0011001', '2': '0010011', '3': '0111101', '4': '0100011',
      '5': '0110001', '6': '0101111', '7': '0111011', '8': '0110111', '9': '0001011'}
_G = {k: ''.join('1' if c == '0' else '0' for c in v)[::-1] for k, v in _L.items()}
_R = {k: ''.join('1' if c == '0' else '0' for c in v) for k, v in _L.items()}
_PARITY = ['LLLLLL', 'LLGLGG', 'LLGGLG', 'LLGGGL', 'LGLLGG', 'LGGLLG', 'LGGGLL', 'LGLGLG', 'LGLGGL', 'LGGLGL']
_PAR2FIRST = {p: str(i) for i, p in enumerate(_PARITY)}


def check_digit(d12):
    s = sum(int(c) * (3 if i % 2 else 1) for i, c in enumerate(d12))
    return str((10 - s % 10) % 10)


def modules(code13):
    p = _PARITY[int(code13[0])]
    m = '101'
    for i, c in enumerate(code13[1:7]):
        m += (_L if p[i] == 'L' else _G)[c]
    m += '01010'
    for c in code13[7:]:
        m += _R[c]
    return m + '101'


def _runs(bits):
    out, cur, n = [], bits[0], 0
    for b in bits:
        if b == cur:
            n += 1
        else:
            out.append(n); cur, n = b, 1
    out.append(n)
    return np.array(out, float)


# digit templates: 4 run widths (in modules), normalised to sum 7
_TPL_LEFT = [(d, 'L', _runs(v)) for d, v in _L.items()] + [(d, 'G', _runs(v)) for d, v in _G.items()]
_TPL_RIGHT = [(d, 'R', _runs(v)) for d, v in _R.items()]


def _match(widths, tpls):
    w = widths / widths.sum() * 7.0
    best, best_e = None, 9e9
    for d, par, t in tpls:
        e = np.abs(w - t).sum()
        if e < best_e:
            best, best_e = (d, par), e
    return best, best_e


def _decode_runs(runs, colors, max_err):
    """runs: widths, colors: 1 = bar. Try every bar start with a quiet zone before it."""
    n = len(runs)
    for i in range(1, n - 58):
        if colors[i] != 1:
            continue
        seg = runs[i:i + 59]
        mod = seg.sum() / 95.0
        if mod < 3.0:
            continue
        if runs[i - 1] < 4 * mod:                      # quiet zone
            continue
        g = np.concatenate([seg[0:3], seg[27:32], seg[56:59]]) / mod
        if np.any(np.abs(g - 1) > 0.75):
            continue
        digits, parity, err = '', '', 0.0
        ok = True
        for k in range(6):
            (d, p), e = _match(seg[3 + 4 * k: 7 + 4 * k], _TPL_LEFT)
            if e > max_err:
                ok = False; break
            digits += d; parity += p; err += e
        if not ok or parity not in _PAR2FIRST:
            continue
        for k in range(6):
            (d, p), e = _match(seg[32 + 4 * k: 36 + 4 * k], _TPL_RIGHT)
            if e > max_err:
                ok = False; break
            digits += d; err += e
        if not ok:
            continue
        code = _PAR2FIRST[parity] + digits
        if check_digit(code[:12]) == code[12]:
            return code, err
    return None, None


def bar_orientation(gray):
    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    jxx, jyy, jxy = float((gx * gx).sum()), float((gy * gy).sum()), float((gx * gy).sum())
    theta = 0.5 * math.atan2(2 * jxy, jxx - jyy)          # dominant gradient direction
    coh = math.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6)
    return theta, coh


def decode(gray, n_lines=9, max_err=1.6):
    """Decode an EAN-13 in a grayscale ROI. Returns (code, stats) or (None, stats)."""
    stats = {"scanlines": 0, "px": int(gray.size)}
    if gray.shape[0] < 12 or gray.shape[1] < 40:
        return None, stats
    theta, coh = bar_orientation(gray)
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), math.degrees(theta), 1.0)
    diag = int(math.hypot(w, h)) + 2
    M[0, 2] += diag / 2 - w / 2
    M[1, 2] += diag / 2 - h / 2
    rot = cv2.warpAffine(gray, M, (diag, diag), flags=cv2.INTER_LINEAR, borderValue=255)
    valid = cv2.warpAffine(np.full_like(gray, 255), M, (diag, diag), flags=cv2.INTER_NEAREST, borderValue=0)
    rows = np.where(valid.mean(axis=1) > 60)[0]
    if len(rows) < 6:
        return None, stats
    r0, r1 = rows[0], rows[-1]
    ys = np.linspace(r0 + 0.15 * (r1 - r0), r1 - 0.15 * (r1 - r0), n_lines).astype(int)
    for y in ys:
        stats["scanlines"] += 1
        prof = rot[max(0, y - 1):y + 2].astype(np.float32).mean(axis=0)
        cols = np.where(valid[y] > 0)[0]
        if len(cols) < 40:
            continue
        prof = prof[cols[0]:cols[-1] + 1]
        # 4x linear interpolation -> sub-pixel run lengths (matters at 2-3 px/module)
        up = 4
        prof = np.interp(np.arange(len(prof) * up) / up, np.arange(len(prof)), prof).astype(np.float32)
        win = max(15 * up, len(prof) // 8) | 1
        local = cv2.blur(prof.reshape(1, -1), (win, 1)).ravel()
        span = prof.max() - prof.min()
        if span < 25:
            continue
        bits = (prof < local - 0.02 * span).astype(np.int8)     # 1 = bar
        edges = np.flatnonzero(np.diff(bits)) + 1
        bounds = np.concatenate([[0], edges, [len(bits)]])
        runs = np.diff(bounds).astype(float)
        colors = bits[bounds[:-1]]
        for rr, cc in ((runs, colors), (runs[::-1], colors[::-1])):
            code, err = _decode_runs(rr, cc, max_err)
            if code:
                stats["err"] = err
                return code, stats
    return None, stats


def render(code13, px_per_module, bar_h_modules=60, quiet=11):
    m = modules(code13)
    w = (len(m) + 2 * quiet) * px_per_module
    img = np.full((int(bar_h_modules * px_per_module), int(w)), 255, np.uint8)
    for i, b in enumerate(m):
        if b == '1':
            img[:, int((quiet + i) * px_per_module):int((quiet + i + 1) * px_per_module)] = 0
    return img
