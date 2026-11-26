# ESP32-P4 Single-Chip Barcode Scan Station — Webots simulation

**IIT Bombay Physical AI Hackathon · Track: Warehouse Automation**

> Conveyor scan tunnels use expensive industrial smart cameras or x86/GPU boxes to avoid motion
> blur and missed barcode reads at high belt speeds. We show that **one ESP32-P4** can do it:
> dual 400 MHz RISC-V with PIE SIMD, MIPI-CSI + ISP, and the Pixel Processing Accelerator.
> The approach is a **0.15 ms LED-strobe exposure at 100 FPS**, PPA downscaling and cropping in
> hardware, and EAN-13 decoding **only inside regions of interest**, with belt tracking so each
> label is decoded once.

Packed items of random size, height, yaw, label position and label rotation run on a belt at
1–3.5 m/s under a downward 1280×720 camera. Every frame goes through an **ESP32-P4 pipeline
emulator**. Its compute budget decides which frames and ROIs actually get decoded, so a lack
of compute shows up as no-reads, just as it would on the chip.
Items turn **green** when read and **red** when they leave the scan zone unread (reject).

## What is simulated

| ESP32-P4 block | In the sim (`controllers/p4_scanner/`) |
|---|---|
| MIPI-CSI sensor + LED strobe | Webots camera 1280×720 @ 100 FPS + **per-item motion blur** (box tops sit at different heights, so their image speed differs), brightness and read noise |
| ISP | Y-plane extraction |
| **PPA SRM** (scale/crop, DMA) | ¼ downscale for the ROI search; ROI crop for decode. Costs latency, not CPU |
| Core 0 (PIE SIMD) | ROI gating on 320×180: structure-tensor energy + coherence + **gradient sign-cancellation** (bars alternate, a box edge doesn't), then a belt-encoder tracker |
| Core 1 | **EAN-13 scanline decoder** (`ean13.py`): orientation → 9 scanlines → sub-pixel run lengths → pattern match → checksum. Written the way you would write it in C on the MCU (no OpenCV/zbar barcode module) |
| Dual-core budget | cycles @ 400 MHz from `config.json → compute`. Jobs queue on a core and **must start before the next frame arrives, otherwise they are dropped** |

## Four modes (ablation)

| mode | FPS | exposure | decode | compute |
|---|---|---|---|---|
| `naive_mcu` | 33 | 4 ms (auto-exposure) | full frame | 1 core |
| `p4_fullframe` | 100 | 0.15 ms strobe | full frame | 2 cores |
| **`p4_roi`** (proposed) | 100 | 0.15 ms strobe | PPA + ROI-gated + tracking | 2 cores |
| `ideal_gpu` | 100 | 0.15 ms strobe | full frame | unlimited (smart-camera / x86 reference) |

## Run it

1. `pip install -r requirements.txt` into the Python Webots uses (OpenCV ≥ 4.8).
2. Open `worlds/conveyor_scan.wbt` in Webots (R2023b or newer) and press ▶.
   Use *Overlays → Hide All Camera Overlays* so the **p4_view** overlay is visible. It shows the
   processed frame with ROIs (yellow = candidate, green = decoded/tracked, grey = skipped) and
   live FPS, blur, read rate and core loads.
3. To change mode, belt speed or item count, select the robot `p4_scanner` → `controllerArgs`
   and add `--mode=naive_mcu`, `--speed=3.0` or `--items=60`.
4. Full sweep with plots (headless, one run per point):
   ```
   python tools/run_benchmark.py
   python tools/run_benchmark.py --modes p4_roi naive_mcu --speeds 1.5 2.5 3.5 --items 60
   ```
   Output: `results/benchmark.png`, `results/table.md`, plus raw `summary_*.json` and `items_*.csv`.

To change belt, optics, label size or textures, edit `tools/generate_world.py` and rerun it.

## Key numbers

* Labels: EAN-13, 0.9 mm module (GS1 logistics range 0.495–1.016 mm), 132×66 mm.
* Optics: 0.90 m above the belt, 0.32 mm/px at belt level (2.8 px/module), ~0.41 m across the belt.
* Blur at 2.5 m/s: 0.15 ms strobe → ~1.5 px; 4 ms auto-exposure → ~36 px (unreadable).

## Results (40 items, 2.5 m/s)

| mode | FPS | exposure | read rate | read before diverter | no-reads / misreads | max blur | frames dropped (compute) | decode px saved | latency p95 | core0 / core1 |
|---|---|---|---|---|---|---|---|---|---|---|
| `naive_mcu` | 33 | 4.0 ms | **20%** | 2% | 32 / 0 | 41.14 px | 265/374 | 71% | 132.2 ms | 101% / 0% |
| `p4_fullframe` | 100 | 0.15 ms | **65%** | 30% | 14 / 0 | 1.53 px | 904/1120 | 81% | 113.72 ms | 100% / 100% |
| `p4_roi` | 100 | 0.15 ms | **100%** | 100% | 0 / 0 | 1.53 px | 0/1120 | 95% | 14.18 ms | 20% / 10% |

`ideal_gpu` and the speed sweep: run `python tools/run_benchmark.py`. The full-frame decoder cannot keep up (it drops frames), the naive MCU loses most labels to 36–41 px of blur plus a single overloaded core, and the proposed P4 pipeline reads every item with headroom on both cores.


## Honest limitations

* The cycle constants are **engineering estimates**, kept in one place (`config.json`). Replace them
  with timings measured on a real ESP32-P4: the PPA SRM driver, the ROI kernel with PIE SIMD,
  and the scanline decoder on a crop.
* Whether a given MIPI sensor plus the P4 ISP sustains 1280×720 @ 100 FPS must be confirmed
  on the datasheets and the board. If not, 640-wide ROI windowing at the sensor is the fallback.
* Blur, noise and strobe are modelled in software, because Webots renders sharp frames.
  Rolling-shutter skew is not modelled. A strobe shorter than the line readout is what removes it.
* Labels are always on the top face (a single top-scan camera). Side or bottom labels need
  more cameras, as in any real tunnel.

## Path to hardware

ESP-IDF on the ESP32-P4-Function-EV-Board:
`esp_cam_sensor` (MIPI-CSI) → `esp_driver_isp` → `esp_driver_ppa` SRM (¼ downscale; ROI crop) →
core 0 task (PIE SIMD Sobel + structure tensor + tracker) → core 1 task (scanline EAN-13 decoder)
→ GPIO/RS-485 to the diverter. The LED strobe is fired from the sensor's frame-start/exposure
signal. `p4_pipeline.py` keeps the same stage boundaries, so the code maps across one to one.
