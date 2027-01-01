"""
Run the benchmark suite: every library on every graph, one at a time.

    python run_suite.py --graph-tool-python ~/miniconda3/envs/edsger-bench-gt/bin/python

The results are saved after each run in results_<os>.json, so that an
interrupted suite can be resumed with --resume. See README.md.
"""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from graphs import DATA_DIR, GRAPHS
from report import report
from sssp import LIBRARIES

HERE = Path(__file__).resolve().parent


def on_battery():
    """Whether a laptop runs on battery (Linux): the processor is then slower."""
    supplies = Path("/sys/class/power_supply").glob("*/online")
    states = [path.read_text().strip() for path in supplies]
    return bool(states) and "1" not in states


def cpu_seconds():
    """CPU time used since the boot by all the processes (Linux), or None."""
    try:
        values = [int(v) for v in Path("/proc/stat").read_text().split()[1:9]]
    except OSError:
        return None
    # user, nice, system, irq, softirq, steal: all but idle and iowait
    return (sum(values) - values[3] - values[4]) / os.sysconf("SC_CLK_TCK")


class OtherProcesses:
    """Mean number of cores used by the other processes in the context."""

    cores = None

    def __enter__(self):
        self.start = time.perf_counter(), cpu_seconds(), self.children()
        return self

    def __exit__(self, *_):
        clock, cpu, children = self.start
        now = cpu_seconds()
        if now is not None:
            used = (now - cpu) - (self.children() - children)
            self.cores = round(used / (time.perf_counter() - clock), 2)

    @staticmethod
    def children():
        times = os.times()
        return times.children_user + times.children_system


def wait_until_quiet(max_busy):
    """Wait until the other processes use less than max_busy cores."""
    waiting = False
    while True:
        with OtherProcesses() as others:
            time.sleep(2)
        if others.cores is None or others.cores <= max_busy:
            return
        if not waiting:
            print(f"  waiting: other processes use {others.cores} cores", flush=True)
            waiting = True
        time.sleep(10)


def cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def run(library, graph, args):
    """Run a library on a graph, again if other processes disturbed the run."""
    for _ in range(args.attempts):
        wait_until_quiet(args.max_busy)
        with OtherProcesses() as others:
            result = run_once(library, graph, args)
        result["other_cores"] = others.cores
        result["disturbed"] = (others.cores or 0) > args.max_busy
        if not result["disturbed"]:
            break
    return result


def run_once(library, graph, args):
    python = args.graph_tool_python if library == "graph-tool" else sys.executable
    command = [python, "sssp.py", library, graph, str(DATA_DIR), str(args.repeat)]
    if args.cpu is not None and shutil.which("taskset"):
        command = ["taskset", "-c", str(args.cpu), *command]
    # a PYTHONPATH could replace the released Edsger by a development build
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["OMP_NUM_THREADS"] = "1"
    try:
        process = subprocess.run(
            command,
            cwd=HERE,
            env=env,
            capture_output=True,
            text=True,
            timeout=args.timeout,
        )
    except subprocess.TimeoutExpired:
        return {"library": library, "graph": graph, "error": "timeout"}
    if process.returncode != 0:
        lines = process.stderr.strip().splitlines() or ["no message"]
        error = f"exit code {process.returncode}: {lines[-1]}"
        return {"library": library, "graph": graph, "error": error}
    return json.loads(process.stdout.splitlines()[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("-g", "--graphs", nargs="+", default=GRAPHS, choices=GRAPHS)
    parser.add_argument(
        "-l", "--libraries", nargs="+", default=list(LIBRARIES), choices=LIBRARIES
    )
    parser.add_argument("-r", "--repeat", type=int, default=3, help="runs per source")
    parser.add_argument("--cpu", type=int, help="pin the runs to this core (Linux)")
    parser.add_argument("--timeout", type=int, default=1800, help="seconds, per run")
    parser.add_argument(
        "--max-busy",
        type=float,
        default=1.5,
        help="wait while the other processes use more cores than this (Linux)",
    )
    parser.add_argument(
        "--attempts", type=int, default=4, help="attempts for a disturbed run"
    )
    parser.add_argument(
        "--graph-tool-python", help="Python of the environment with graph-tool"
    )
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument(
        "--resume", action="store_true", help="keep the results of the output file"
    )
    args = parser.parse_args()
    if not args.graph_tool_python and "graph-tool" in args.libraries:
        args.libraries.remove("graph-tool")
        print("graph-tool skipped: no --graph-tool-python")
    if on_battery():
        sys.exit("The computer runs on battery: the timings would be wrong.")
    missing = [g for g in args.graphs if not (DATA_DIR / f"{g}.json").exists()]
    if missing:
        sys.exit(f"Run graphs.py first. Missing: {', '.join(missing)}")

    system = platform.system().lower()
    output = args.output or HERE / f"results_{system}.json"
    results = []
    if args.resume and output.exists():
        results = json.loads(output.read_text())["results"]
    # the failed and the disturbed runs are made again
    results = [r for r in results if "error" not in r and not r["disturbed"]]
    done = {(r["library"], r["graph"]) for r in results}
    graphs = [
        json.loads((DATA_DIR / f"{g}.json").read_text())
        for g in GRAPHS
        if (DATA_DIR / f"{g}.json").exists()
    ]

    data = json.loads(output.read_text()) if done else {}
    for graph in args.graphs:
        for library in args.libraries:
            if (library, graph) in done:
                continue
            result = run(library, graph, args)
            results.append(result)
            if "error" in result:
                text = result["error"]
            else:
                text = f"{result['time'] * 1000:10.2f} ms"
                text += "" if result["correct"] else "  WRONG PATH LENGTHS"
                text += "  DISTURBED" if result["disturbed"] else ""
            print(f"{graph:20} {library:12} {text}", flush=True)
            data = {
                "date": datetime.now().isoformat(timespec="seconds"),
                "platform": platform.platform(),
                "cpu": cpu_model(),
                "pinned_to": args.cpu,
                "repeat": args.repeat,
                "graphs": graphs,
                "results": results,
            }
            output.write_text(json.dumps(data, indent=1) + "\n")

    print(f"\n{report(data)}\n\nSaved in {output}")


if __name__ == "__main__":
    main()
