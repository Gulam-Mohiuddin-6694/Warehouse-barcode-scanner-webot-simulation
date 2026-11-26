#!/usr/bin/env python3
"""
Generates the conveyor scan-station world and all textures.

  python tools/generate_world.py

Creates
  worlds/conveyor_scan.wbt
  worlds/textures/labels/*.png      EAN-13 shipping labels (0.8 mm module)
  worlds/textures/art/*.png         printed box artwork (false-positive bait)
  worlds/textures/belt.png
  controllers/p4_scanner/labels.json   label pool (code -> texture)

Requires: pip install pillow numpy opencv-python
"""
import json
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "controllers", "p4_scanner"))
import ean13  # noqa: E402

WORLD = os.path.join(ROOT, "worlds")
TEX = os.path.join(WORLD, "textures")
CTRL = os.path.join(ROOT, "controllers", "p4_scanner")

N_LABELS = 120
MODULE_MM = 0.9          # GS1 logistics X-dimension range is 0.495-1.016 mm
PX_PER_MODULE = 7        # texture resolution
LABEL_PX = (1024, 512)
BELT_LEN, BELT_W, BELT_TOP = 6.0, 0.5, 0.75
CAM_HEIGHT = 0.90        # above the belt surface
CAM_HFOV = 0.448         # rad -> ~0.41 m across the belt at belt level


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def make_label(code, path, rng):
    W, H = LABEL_PX
    img = Image.new("L", (W, H), 255)
    bars = ean13.render(code, PX_PER_MODULE, bar_h_modules=40, quiet=11)
    bh, bw = bars.shape
    x0 = (W - bw) // 2
    y0 = 120
    img.paste(Image.fromarray(bars), (x0, y0))
    d = ImageDraw.Draw(img)
    d.text((40, 18), "SHIP TO: DC-%02d  BAY %d" % (rng.integers(1, 40), rng.integers(1, 9)), fill=0, font=font(34))
    d.text((40, 62), "ORDER #%08d   WT %.1f kg" % (rng.integers(0, 1e8), rng.uniform(0.2, 9)), fill=0, font=font(26))
    d.text((x0 + 30, y0 + bh + 8), f"{code[0]}  {code[1:7]}  {code[7:]}", fill=0, font=font(40))
    d.rectangle([4, 4, W - 5, H - 5], outline=0, width=4)
    img.convert("RGB").save(path)


def make_art(path, k, rng):
    S = 512
    base = np.array([196, 160, 112]) + rng.normal(0, 4, 3)
    arr = np.clip(base + rng.normal(0, 6, (S, S, 3)), 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    d = ImageDraw.Draw(img)
    ink = (40, 30, 20)
    if k == 0:   # brand logo with stripes (strong 1-D gradient: worst-case bait)
        for i in range(9):
            d.rectangle([60 + i * 22, 60, 70 + i * 22, 200], fill=ink)
        d.text((60, 220), "ACME FOODS", fill=ink, font=font(54))
    elif k == 1:
        d.text((40, 40), "THIS SIDE UP", fill=(150, 20, 20), font=font(52))
        for i in range(2):
            x = 120 + i * 220
            d.polygon([(x, 200), (x - 60, 300), (x - 20, 300), (x - 20, 420), (x + 20, 420), (x + 20, 300), (x + 60, 300)], fill=(150, 20, 20))
    elif k == 2:
        d.text((40, 300), "FRAGILE", fill=(150, 20, 20), font=font(80))
        d.ellipse([60, 40, 260, 240], outline=ink, width=10)
    else:
        for i in range(6):
            d.text((30, 30 + i * 75), "Handle with care - recyclable", fill=ink, font=font(36))
    # tape seam
    d.rectangle([S // 2 - 30, 0, S // 2 + 30, S], fill=(214, 190, 150))
    img.save(path)


def make_belt(path):
    S = 256
    arr = np.full((S, S, 3), 38, np.uint8)
    arr[:, ::32] = 22
    arr[:, 1::32] = 22
    noise = np.random.default_rng(3).normal(0, 3, (S, S, 1))
    Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8)).save(path)


def box(name, t, size, color, rough=0.6, metal=0.0):
    return (f'Solid {{ translation {t[0]} {t[1]} {t[2]} name "{name}" children [ Shape {{ '
            f'appearance PBRAppearance {{ baseColor {color[0]} {color[1]} {color[2]} roughness {rough} metalness {metal} }} '
            f'geometry Box {{ size {size[0]} {size[1]} {size[2]} }} }} ] }}\n')


def main():
    for sub in ("labels", "art"):
        os.makedirs(os.path.join(TEX, sub), exist_ok=True)
    os.makedirs(CTRL, exist_ok=True)
    rng = np.random.default_rng(2027)
    labels = []
    for i in range(N_LABELS):
        d12 = "".join(str(x) for x in rng.integers(0, 10, 12))
        code = d12 + ean13.check_digit(d12)
        fn = f"label_{i:03d}.png"
        make_label(code, os.path.join(TEX, "labels", fn), rng)
        labels.append({"code": code, "file": "labels/" + fn})
    for k in range(4):
        make_art(os.path.join(TEX, "art", f"art_{k}.png"), k, rng)
    make_belt(os.path.join(TEX, "belt.png"))
    mm_per_px = MODULE_MM / PX_PER_MODULE
    json.dump({"labels": labels,
               "label_size_m": [LABEL_PX[0] * mm_per_px / 1000, LABEL_PX[1] * mm_per_px / 1000],
               "module_mm": MODULE_MM,
               "belt": {"length": BELT_LEN, "width": BELT_W, "top": BELT_TOP},
               "camera": {"height_above_belt": CAM_HEIGHT, "hfov": CAM_HFOV}},
              open(os.path.join(CTRL, "labels.json"), "w"), indent=1)

    half = BELT_LEN / 2
    frame = ""
    # belt frame, rails, legs
    frame += box("rail_l", (0, BELT_W / 2 + 0.03, BELT_TOP + 0.015), (BELT_LEN, 0.04, 0.09), (0.55, 0.57, 0.6), 0.4, 0.6)
    frame += box("rail_r", (0, -BELT_W / 2 - 0.03, BELT_TOP + 0.015), (BELT_LEN, 0.04, 0.09), (0.55, 0.57, 0.6), 0.4, 0.6)
    for i, x in enumerate(np.linspace(-half + 0.2, half - 0.2, 5)):
        for s in (1, -1):
            frame += box(f"leg_{i}_{s}", (x, s * (BELT_W / 2 + 0.03), (BELT_TOP - 0.05) / 2),
                         (0.05, 0.05, BELT_TOP - 0.05), (0.35, 0.36, 0.38), 0.5, 0.5)
    # scanner gantry
    gz = BELT_TOP + CAM_HEIGHT + 0.06
    for s in (1, -1):
        frame += box(f"gantry_post_{s}", (0, s * 0.42, gz / 2), (0.06, 0.06, gz), (0.1, 0.35, 0.7), 0.5, 0.3)
    frame += box("gantry_beam", (0, 0, gz), (0.08, 0.9, 0.06), (0.1, 0.35, 0.7), 0.5, 0.3)
    # output chutes
    frame += box("chute_ok", (half + 0.45, 0, 0.3), (0.8, 0.9, 0.04), (0.2, 0.6, 0.25))
    frame += box("bin_reject", (half + 0.45, 1.1, 0.25), (0.8, 0.6, 0.5), (0.7, 0.15, 0.15))

    world = f"""#VRML_SIM R2023b utf8
# Generated by tools/generate_world.py -- edit the generator, not this file.

WorldInfo {{
  info [ "ESP32-P4 single-chip barcode scan station over a high-speed conveyor" ]
  title "ESP32-P4 Conveyor Scanner"
  basicTimeStep 5
}}
Viewpoint {{
  orientation 0.1767 0.0789 -0.9811 2.3158
  position 2.4 2.9 2.3
}}
Background {{ skyColor [ 0.16 0.17 0.2 ] }}
DirectionalLight {{ direction 0.2 0.3 -1 intensity 1.1 castShadows FALSE }}
PointLight {{ location 0 0 3.5 intensity 1.5 attenuation 0 0 0.15 castShadows FALSE }}
Solid {{
  name "floor"
  children [ Shape {{ appearance PBRAppearance {{ baseColor 0.55 0.56 0.58 roughness 0.9 metalness 0 }} geometry Plane {{ size 10 8 }} }} ]
}}
DEF BELT Solid {{
  translation 0 0 {BELT_TOP - 0.025}
  name "belt"
  children [
    Shape {{
      appearance PBRAppearance {{
        baseColorMap ImageTexture {{ url [ "textures/belt.png" ] }}
        roughness 0.95
        metalness 0
        textureTransform DEF BELT_TT TextureTransform {{ scale {BELT_LEN / 0.25:.0f} 2 }}
      }}
      geometry Box {{ size {BELT_LEN} {BELT_W} 0.05 }}
    }}
  ]
}}
{frame}
DEF SCANNER Robot {{
  translation 0 0 {BELT_TOP + CAM_HEIGHT}
  name "p4_scanner"
  controller "p4_scanner"
  controllerArgs []
  supervisor TRUE
  children [
    Pose {{
      translation 0 0 0.03
      children [ Shape {{ appearance PBRAppearance {{ baseColor 0.12 0.12 0.14 roughness 0.4 metalness 0.2 }} geometry Box {{ size 0.09 0.07 0.05 }} }} ]
    }}
    Camera {{
      rotation 0 1 0 1.5708
      name "scan_cam"
      fieldOfView {CAM_HFOV}
      width 1280
      height 720
      near 0.05
      far 3
    }}
    SpotLight {{
      location 0 0 -0.02
      direction 0 0 -1
      intensity 0.45
      attenuation 0 0 1
      cutOffAngle 0.6
      beamWidth 0.45
      radius 3
      castShadows FALSE
    }}
    Display {{ name "p4_view" width 400 height 225 }}
  ]
}}
{box("ctrl_box", (0, -0.42, BELT_TOP + 0.25), (0.12, 0.08, 0.16), (0.85, 0.85, 0.85))}
"""
    with open(os.path.join(WORLD, "conveyor_scan.wbt"), "w") as f:
        f.write(world)
    print(f"world written, {N_LABELS} labels, label {LABEL_PX[0]*mm_per_px:.0f}x{LABEL_PX[1]*mm_per_px:.0f} mm, "
          f"floor {2*CAM_HEIGHT*math.tan(CAM_HFOV/2)/1280*1000:.3f} mm/px at belt level")


if __name__ == "__main__":
    main()
