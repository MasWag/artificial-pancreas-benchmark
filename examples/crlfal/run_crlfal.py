#!/usr/bin/env python3
"""Run CRLFal's MATLAB DDPG falsifier on the artificial-pancreas benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PROPERTIES = (
    "hypo_54", "hypo_70", "hyper_300", "prolonged_250_120min",
    "recovery_250_to_180_180min", "suspend_below_70",
)


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crlfal-dir", type=Path, required=True,
                        help="CRLFal checkout with EfficientCausationMonitor/Online/{src,include}")
    parser.add_argument("--matlab", default="matlab")
    parser.add_argument("--python", default=sys.executable, help="Python with benchmark dependencies")
    parser.add_argument("--controllers", nargs="+", choices=("rppo", "ppo"), default=("rppo", "ppo"))
    parser.add_argument("--properties", nargs="+", choices=PROPERTIES, default=PROPERTIES)
    parser.add_argument("--seeds", nargs="+", type=int, default=(1, 2, 3))
    parser.add_argument("--episodes", type=int, default=100, help="maximum full-trace simulations per property")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mex-dir", type=Path, default=Path("/tmp/apbench-crlfal-mex"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.mex_dir.mkdir(parents=True, exist_ok=True)
    matlab_pref = Path("/tmp/apbench-crlfal-matlab-pref")
    matlab_pref.mkdir(parents=True, exist_ok=True)

    mex = args.mex_dir / "stl_causation_opt.mexa64"
    if not mex.exists():
        build = [args.matlab, "-batch", (
            f"addpath('{HERE.as_posix()}'); "
            f"build_causation_mex('{args.crlfal_dir.resolve().as_posix()}','{args.mex_dir.resolve().as_posix()}')")]
        subprocess.run(build, check=True, cwd=ROOT, env={**os.environ, "MATLAB_PREFDIR": str(matlab_pref)})

    records = []
    for controller in args.controllers:
        for prop in args.properties:
            for seed in args.seeds:
                label = f"{controller}_{prop}_seed{seed}"
                out = args.output_dir / f"{label}.jsonl"
                log = args.output_dir / f"{label}.log"
                port = free_port()
                bridge_cmd = [args.python, str(HERE / "bridge_server.py"), "--port", str(port),
                              "--controller", controller, "--property", prop, "--seed", str(seed),
                              "--output", str(out)]
                bridge = subprocess.Popen(bridge_cmd, cwd=ROOT, stdout=subprocess.PIPE,
                                          stderr=subprocess.DEVNULL, text=True,
                                          env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
                try:
                    ready = bridge.stdout.readline().strip() if bridge.stdout else ""
                    if not ready.startswith("READY "):
                        raise RuntimeError(f"bridge did not start: {ready}")
                    port = int(ready.split()[1])
                    matlab_expr = (
                        f"addpath('{HERE.as_posix()}'); "
                        f"train_crlfal_apbench('{controller}','{prop}',{seed},{args.episodes},'{args.mex_dir.resolve().as_posix()}')")
                    env = {**os.environ, "MATLAB_PREFDIR": str(matlab_pref),
                           "APBENCH_CRLFAL_PORT": str(port), "APBENCH_CRLFAL_PROPERTY": prop}
                    started = time.monotonic()
                    with log.open("w") as stream:
                        subprocess.run([args.matlab, "-batch", matlab_expr], cwd=ROOT, env=env,
                                       stdout=stream, stderr=subprocess.STDOUT, check=True)
                    elapsed = time.monotonic() - started
                finally:
                    bridge.terminate()
                    try:
                        bridge.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        bridge.kill()
                trials = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
                # Each JSONL row is one completed, full-trace SUT simulation.
                ces = [x for x in trials if x["falsified"]]
                records.append({"controller": controller, "property": prop, "seed": seed,
                                "FR": int(bool(ces)),
                                "simulations": trials.index(ces[0]) + 1 if ces else args.episodes,
                                "robustness": min((x["robustness"] for x in trials), default=None),
                                "wall_seconds": round(elapsed, 1), "episodes": len(trials)})
                print(records[-1], flush=True)
    with (args.output_dir / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    (args.output_dir / "summary.json").write_text(json.dumps(records, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
