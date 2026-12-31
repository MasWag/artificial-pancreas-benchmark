"""Keep a benchmark simulator alive while MATLAB's CRLFal agent chooses meals."""

from __future__ import annotations

import argparse
import json
import socketserver
from pathlib import Path

import numpy as np

from apbench import Benchmark, BenchmarkConfig
from apbench.admissibility import remaining_allowance
from apbench.properties import default_properties, trace_signals


def send_line(stream, value: dict) -> None:
    stream.write((json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n").encode())
    stream.flush()


class Handler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        server = self.server
        benchmark = server.benchmark
        meals: list[float] = []
        previous_minutes = 1
        episode = 0
        properties = {p.name: p for p in default_properties(720)}
        prop = properties[server.property]
        for raw in self.rfile:
            try:
                request = json.loads(raw)
                if request["command"] == "reset":
                    benchmark.reset()
                    meals = []
                    previous_minutes = 1
                    # MATLAB validates an rlFunctionEnv with a partial reset/step
                    # before training; number episodes by completed traces only.
                    episode = server.simulation_count + 1
                    trace = benchmark.trace()
                    send_line(self.wfile, {
                        "ok": True,
                        "episode": episode,
                        "initial_glucose": float(trace.glucose[0]),
                        "initial_cgm": float(trace.cgm_sample[0]),
                    })
                elif request["command"] == "step":
                    unit = float(np.clip(float(request["action"]), 0.0, 1.0))
                    meal = unit * remaining_allowance(meals)
                    summary = benchmark.step(meal)
                    meals.append(float(meal))
                    trace = benchmark.trace()
                    minute_end = len(trace.minute_time)
                    interval_start = previous_minutes - 1
                    complete = len(meals) == 24
                    robustness = float(prop.robustness(trace_signals(trace))) if complete else None
                    falsified = bool(robustness < 0.0) if complete else False
                    response = {
                        "ok": True,
                        "episode": episode,
                        "step": len(meals),
                        "meal": float(meal),
                        "summary": summary.as_list(),
                        "time": [float(x) for x in trace.minute_time[previous_minutes:minute_end]],
                        "glucose": [float(x) for x in trace.glucose[previous_minutes:minute_end]],
                        "meal_signal": [float(x) for x in trace.meal[interval_start:minute_end - 1]],
                        "insulin_rate": [float(x) * 60.0 for x in trace.delivered_rate[interval_start:minute_end - 1]],
                        "complete": complete,
                        "robustness": robustness,
                        "falsified": falsified,
                    }
                    previous_minutes = minute_end
                    if complete:
                        server.simulation_count += 1
                        record = {
                            "episode": episode,
                            "property": prop.name,
                            "controller": server.controller,
                            "seed": server.seed,
                            "simulations": server.simulation_count,
                            "meals": meals,
                            "robustness": robustness,
                            "falsified": falsified,
                        }
                        with server.output_file.open("a") as f:
                            f.write(json.dumps(record, separators=(",", ":")) + "\n")
                    send_line(self.wfile, response)
                elif request["command"] == "close":
                    send_line(self.wfile, {"ok": True})
                    break
                else:
                    raise ValueError(f"unknown command {request['command']!r}")
            except Exception as exc:  # Send a readable error to MATLAB and stop this client.
                send_line(self.wfile, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
                break


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--controller", choices=("rppo", "ppo"), required=True)
    parser.add_argument("--property", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("")
    server = Server(("127.0.0.1", args.port), Handler)
    server.controller = args.controller
    server.property = args.property
    server.seed = args.seed
    server.output_file = args.output
    server.simulation_count = 0
    server.benchmark = Benchmark(BenchmarkConfig(controller=args.controller, sensor_seed=args.seed))
    print(f"READY {server.server_address[1]}", flush=True)
    try:
        server.serve_forever(poll_interval=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
