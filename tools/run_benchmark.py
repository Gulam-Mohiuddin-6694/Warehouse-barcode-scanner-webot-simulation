#!/usr/bin/env python3
"""
Belt-speed sweep: runs N items per (mode, speed) in Webots fast mode, then plots.

  python tools/run_benchmark.py
  python tools/run_benchmark.py --modes p4_roi naive_mcu --speeds 1.5 2.5 3.5 --items 60

Webots is found from WEBOTS_HOME or the default install paths.
Output: results/summary_<mode>_v<speed>.json, items_*.csv, benchmark.png, table.md
"""
import argparse
import os
import platform
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORLD = os.path.join(ROOT, "worlds", "conveyor_scan.wbt")


def find_webots():
    home = os.environ.get("WEBOTS_HOME")
    cands = []
    if home:
        cands += [os.path.join(home, "msys64", "mingw64", "bin", "webots.exe"),
                  os.path.join(home, "webots"), os.path.join(home, "Contents", "MacOS", "webots")]
    if platform.system() == "Windows":
        for base in (os.path.expandvars(r"%LOCALAPPDATA%\Programs\Webots"), r"C:\Program Files\Webots"):
            cands.append(os.path.join(base, "msys64", "mingw64", "bin", "webots.exe"))
    cands += ["/usr/local/webots/webots", "/snap/bin/webots", "/Applications/Webots.app/Contents/MacOS/webots"]
    for c in cands:
        if os.path.isfile(c):
            return c
    sys.exit("Webots not found - set WEBOTS_HOME to your Webots install folder.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["naive_mcu", "p4_fullframe", "p4_roi", "ideal_gpu"])
    ap.add_argument("--speeds", nargs="+", type=float, default=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
    ap.add_argument("--items", type=int, default=60)
    ap.add_argument("--show", action="store_true", help="show the Webots window while running")
    a = ap.parse_args()
    exe = find_webots()
    print("Webots:", exe)
    for mode in a.modes:
        for v in a.speeds:
            env = dict(os.environ, P4CV_MODE=mode, P4CV_SPEED=str(v), P4CV_ITEMS=str(a.items),
                       P4CV_QUIT="1", P4CV_DISPLAY="1" if a.show else "0")
            cmd = [exe, "--batch", "--mode=fast", "--stdout", "--stderr"]
            if not a.show:
                cmd.append("--minimize")
            cmd.append(WORLD)
            t0 = time.time()
            print(f"--> {mode} @ {v} m/s ...", flush=True)
            p = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace")
            line = [l for l in p.stdout.splitlines() if "SUMMARY" in l]
            print(f"    {time.time()-t0:.0f}s  {line[-1][:200] if line else 'no summary (see Webots console)'}")
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot_results.py")])


if __name__ == "__main__":
    main()
