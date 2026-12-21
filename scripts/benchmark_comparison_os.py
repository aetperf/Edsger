#!/usr/bin/env python3
"""
Comprehensive benchmarking script for Dijkstra implementations with OS-specific output.

Runs dijkstra_dimacs.py for Edsger, SciPy, graph-tool, NetworKit, igraph and
rustworkx, then saves results to OS-specific JSON files for later comparison.
"""

import importlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from argparse import ArgumentParser
from datetime import datetime

import numpy as np


def get_cpu_model():
    """Return the model name of the processor, e.g. for the plot legend.

    platform.processor() often only gives the architecture ("x86_64") or a
    family number, so the model name is read from the operating system.
    Returns an empty string if it cannot be found.
    """
    system = platform.system()
    try:
        if system == "Linux":
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        elif system == "Windows":
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        elif system == "Darwin":
            result = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
            )
            if result.returncode == 0:
                return result.stdout.strip()
    except (OSError, ImportError):
        pass
    return ""


def get_system_info(graph_tool_python=None):
    """Collect system and package version information.

    graph_tool_python: Python executable of the environment with graph-tool,
    if it is not the current one.
    """
    info = {}

    # Python version
    info["python_version"] = platform.python_version()

    # Platform info
    info["platform"] = platform.platform()
    info["processor"] = platform.processor()
    info["cpu_model"] = get_cpu_model()
    info["os_name"] = platform.system()  # Linux, Windows, Darwin

    # Anaconda/Conda version
    try:
        result = subprocess.run(["conda", "--version"], capture_output=True, text=True)
        if result.returncode == 0:
            info["conda_version"] = result.stdout.strip()
        else:
            info["conda_version"] = "Not available"
    except FileNotFoundError:
        info["conda_version"] = "Not installed"

    # Package versions - check availability first
    packages = [
        "edsger",
        "networkit",
        "graph-tool",
        "scipy",
        "igraph",
        "rustworkx",
        "numpy",
        "pandas",
    ]
    available_packages = []

    for package in packages:
        try:
            if package == "edsger":
                import edsger

                info[f"{package}_version"] = getattr(edsger, "__version__", "dev")
                # where Edsger is imported from: a wheel in site-packages, or
                # a development build in the repository
                info["edsger_location"] = os.path.dirname(edsger.__file__)
                available_packages.append(package)
            elif package == "networkit":
                import networkit as nk

                info[f"{package}_version"] = nk.__version__
                available_packages.append(package)
            elif package == "graph-tool":
                # Graph-tool is not available on Windows
                if platform.system() == "Windows":
                    info[f"{package}_version"] = "Not available on Windows"
                elif graph_tool_python:
                    # graph-tool is not on PyPI: it can be run with the Python
                    # of another (conda) environment
                    result = subprocess.run(
                        [
                            graph_tool_python,
                            "-c",
                            "import graph_tool; print(graph_tool.__version__)",
                        ],
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    info[f"{package}_version"] = result.stdout.strip()
                    info["graph-tool_python"] = graph_tool_python
                    available_packages.append(package)
                else:
                    import graph_tool as gt

                    info[f"{package}_version"] = gt.__version__
                    available_packages.append(package)
            elif package in ("igraph", "rustworkx"):
                module = importlib.import_module(package)
                info[f"{package}_version"] = module.__version__
                available_packages.append(package)
            elif package == "scipy":
                import scipy

                info[f"{package}_version"] = scipy.__version__
                available_packages.append(package)
            elif package == "numpy":
                import numpy as np

                info[f"{package}_version"] = np.__version__
                available_packages.append(package)
            elif package == "pandas":
                import pandas as pd

                info[f"{package}_version"] = pd.__version__
                available_packages.append(package)
        except ImportError:
            info[f"{package}_version"] = "Not installed"
        except Exception as e:
            info[f"{package}_version"] = f"Error: {str(e)}"

    info["available_packages"] = available_packages
    return info


MEMORY_LINE = re.compile(
    r"(?P<name>[\w-]+) memory - (?P<phase>\w+): "
    r"retained\s+(?P<retained>-?[\d.]+) MB, peak\s+(?P<peak>-?[\d.]+) MB"
)
GRAPH_DATA_LINE = re.compile(r"Edsger graph data - (?P<items>.*)")
METHOD_LINE = re.compile(r"memory measurement : (?P<method>\w+)")


def parse_memory(lines, name, memory):
    """Update `memory` with the memory lines of a library: per phase, the
    retained memory of the first measure and the largest peak (MB)."""
    for line in lines:
        match = METHOD_LINE.search(line)
        if match:
            memory["method"] = match["method"]
            continue
        match = MEMORY_LINE.search(line)
        if match and match["name"] == name:
            phase = memory.setdefault(match["phase"], {})
            phase.setdefault("retained_mb", float(match["retained"]))
            phase["peak_mb"] = max(phase.get("peak_mb", 0.0), float(match["peak"]))
            continue
        match = GRAPH_DATA_LINE.search(line)
        if match and name == "Edsger":
            memory["graph_data_mb"] = {
                key.strip(): float(value.split()[0])
                for key, value in (
                    item.split(":") for item in match["items"].split(",")
                )
            }


def run_benchmark(
    library,
    repeat=5,
    data_dir=None,
    network_name="USA",
    python=sys.executable,
    timeout=600,
):
    """Run dijkstra_dimacs.py for a specific library, with the given Python
    executable."""
    print(f"\n[BENCHMARK] Running {library} benchmark ({repeat} iterations)...")

    # Get the project root directory (parent of scripts)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    cmd = [
        python,
        "dijkstra_dimacs.py",
        "-n",
        network_name,
        "-l",
        "S" if library == "SciPy" else library,
        "-r",
        str(repeat),
    ]

    # Add data directory argument if provided
    if data_dir:
        cmd.extend(["-d", data_dir])

    # Set environment to include project root in Python path
    env = os.environ.copy()
    env["PYTHONPATH"] = project_root + ":" + env.get("PYTHONPATH", "")

    try:
        print(f"[DEBUG] Running command: {' '.join(cmd)}")
        print(f"[DEBUG] Working directory: {os.getcwd()}")
        print(f"[DEBUG] Project root: {project_root}")

        times = []
        memory = {}
        total_start_time = time.time()

        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, env=env
        )

        print(f"[DEBUG] Return code: {result.returncode}")
        print(f"[DEBUG] Stdout length: {len(result.stdout)}")
        print(f"[DEBUG] Stderr length: {len(result.stderr)}")

        if result.returncode != 0:
            print(f"[ERROR] {library} benchmark failed!")
            print(f"[ERROR] stderr: {result.stderr}")
            print(f"[DEBUG] stdout: {result.stdout}")
            return None

        # Parse output to extract timing information
        # The output might be in stderr due to logging configuration
        output_text = result.stdout + result.stderr
        lines = output_text.strip().split("\n")

        # Map library codes to full names used in output
        library_names = {
            "E": "Edsger",
            "NK": "NetworKit",
            "GT": "graph-tool",
            "SciPy": "SciPy",
            "IG": "igraph",
            "RX": "rustworkx",
        }

        expected_name = library_names.get(library, library)
        parse_memory(lines, expected_name, memory)

        for line in lines:
            # "Edsger Dijkstra 1/5 - Elapsed time:   2.5410 s"
            if (
                f"{expected_name} Dijkstra" in line
                and "Elapsed time:" in line
                and "/" in line
            ):
                parts = line.split("Elapsed time:")
                if len(parts) > 1:
                    time_str = parts[1].strip().split()[0]
                    try:
                        elapsed_time = float(time_str)
                        times.append(elapsed_time)
                    except ValueError:
                        continue

        total_end_time = time.time()

        if not times:
            print(f"[WARNING] Could not parse timing data for {library}")
            print(f"[DEBUG] Expected pattern: '{expected_name} Dijkstra'")
            return None

        min_time = min(times)
        avg_time = np.mean(times)
        std_time = np.std(times)

        print(
            f"[BENCHMARK] {library} completed: min={min_time:.4f}s, avg={avg_time:.4f}s, std={std_time:.4f}s"
        )
        for phase in ("graph", "run"):
            if phase in memory:
                print(
                    f"[MEMORY] {library} {phase}: "
                    f"retained {memory[phase]['retained_mb']:.1f} MB, "
                    f"peak {memory[phase]['peak_mb']:.1f} MB"
                )

        return {
            "library": library,
            "times": times,
            "min_time": min_time,
            "avg_time": avg_time,
            "std_time": std_time,
            "total_duration": total_end_time - total_start_time,
            "memory": memory,
        }

    except subprocess.TimeoutExpired:
        print(f"[ERROR] {library} benchmark timed out!")
        return None
    except Exception as e:
        print(f"[ERROR] {library} benchmark failed with exception: {e}")
        return None


def save_results_json(results, system_info, network_name="USA"):
    """Save detailed results to OS-specific JSON file."""
    os_name = platform.system().lower()  # linux, windows, darwin
    output_file = f"benchmark_dimacs_{network_name}_{os_name}.json"

    data = {
        "timestamp": datetime.now().isoformat(),
        "os": os_name,
        "network": network_name,
        "system_info": system_info,
        "benchmark_results": [r for r in results if r is not None],
    }

    with open(output_file, "w") as f:
        json.dump(data, f, indent=2)

    print(f"\n[DATA] Saved detailed results to: {output_file}")
    return output_file


def main():
    """Main benchmarking function."""
    # Determine default data directory based on OS
    if platform.system() == "Windows":
        # Check common Windows paths
        if os.path.exists(
            r"C:\Users\fpacu\Documents\Workspace\Edsger\data\DIMACS_road_networks"
        ):
            default_data_dir = (
                r"C:\Users\fpacu\Documents\Workspace\Edsger\data\DIMACS_road_networks"
            )
        else:
            default_data_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "data",
                "DIMACS_road_networks",
            )
    else:
        default_data_dir = "/home/francois/Data/DIMACS_road_networks/"

    # Use environment variable if set, otherwise use OS-specific default
    default_data_dir = os.getenv("DIMACS_DATA_DIR", default_data_dir)

    # Parse command line arguments
    parser = ArgumentParser(
        description="OS-specific benchmark comparison for Dijkstra implementations"
    )
    parser.add_argument(
        "-d",
        "--dir",
        dest="data_dir",
        help="Data folder with network sub-folders",
        metavar="TXT",
        type=str,
        required=False,
        default=default_data_dir,
    )
    parser.add_argument(
        "-n",
        "--network",
        dest="network_name",
        help="network name, must be 'NY', 'BAY', 'COL', 'FLA', 'NW', "
        + "'NE', 'CAL', 'LKS', 'E', 'W', 'CTR', 'USA' (default: USA)",
        metavar="TXT",
        type=str,
        required=False,
        default="USA",
    )
    parser.add_argument(
        "-r",
        "--repeat",
        dest="repeat",
        help="Number of benchmark iterations per library (default: 5)",
        metavar="INT",
        type=int,
        required=False,
        default=5,
    )
    parser.add_argument(
        "-l",
        "--libraries",
        dest="libraries",
        help="Libraries to benchmark, among E, SciPy, GT, NK, IG and RX, "
        "separated by commas (default: all the installed ones)",
        metavar="TXT",
        type=str,
        required=False,
        default=None,
    )
    parser.add_argument(
        "--graph-tool-python",
        dest="graph_tool_python",
        help="Python executable of the environment with graph-tool, if it is "
        "not the current one (graph-tool is not on PyPI)",
        metavar="TXT",
        type=str,
        required=False,
        default=None,
    )
    parser.add_argument(
        "--timeout",
        dest="timeout",
        help="Time limit of the runs of a library, in seconds (default: 1800)",
        metavar="INT",
        type=int,
        required=False,
        default=1800,
    )
    parser.add_argument(
        "--edsger-release",
        dest="edsger_release",
        help="Edsger release with the same code as the measured development "
        "build, shown in the figure instead of the development version "
        "(e.g. 0.3.0)",
        metavar="TXT",
        type=str,
        required=False,
        default=None,
    )

    args = parser.parse_args()

    print("=" * 80)
    print("DIJKSTRA ALGORITHM PERFORMANCE BENCHMARK")
    print(f"OS: {platform.system()}")
    print(f"Network: {args.network_name}")
    print(f"Data directory: {args.data_dir}")
    print(f"Iterations per library: {args.repeat}")
    print("=" * 80)

    # Check if we're in the right directory
    if not os.path.exists("dijkstra_dimacs.py"):
        print(
            "[ERROR] dijkstra_dimacs.py not found. Run this script from the scripts/ directory."
        )
        sys.exit(1)

    # Collect system information
    print("\n[INFO] Collecting system and package information...")
    system_info = get_system_info(args.graph_tool_python)
    if args.edsger_release:
        system_info["edsger_release"] = args.edsger_release

    print(f"[INFO] Python: {system_info['python_version']}")
    print(f"[INFO] Platform: {system_info['platform']}")
    print(f"[INFO] OS: {system_info['os_name']}")
    print(f"[INFO] Conda: {system_info['conda_version']}")

    # Define libraries to benchmark based on what's available
    all_libraries = ["E", "SciPy", "GT", "NK", "IG", "RX"]
    if args.libraries:
        selected = args.libraries.split(",")
        unknown = [lib for lib in selected if lib not in all_libraries]
        if unknown:
            print(f"[ERROR] Unknown libraries: {', '.join(unknown)}")
            sys.exit(1)
        all_libraries = [lib for lib in all_libraries if lib in selected]
    libraries = []

    # Check which libraries are available
    for lib in all_libraries:
        lib_name = {
            "E": "edsger",
            "NK": "networkit",
            "GT": "graph-tool",
            "SciPy": "scipy",
            "IG": "igraph",
            "RX": "rustworkx",
        }[lib]
        if lib_name in system_info["available_packages"]:
            libraries.append(lib)
        else:
            print(f"[INFO] Skipping {lib} - {lib_name} not available")

    if not libraries:
        print("[ERROR] No libraries available for benchmarking!")
        sys.exit(1)

    print(f"\n[INFO] Running benchmarks with {args.repeat} iterations each...")
    print(f"[INFO] Libraries to benchmark: {', '.join(libraries)}")

    # Run benchmarks
    results = []
    failed = []
    for lib in libraries:
        python = sys.executable
        if lib == "GT" and args.graph_tool_python:
            python = args.graph_tool_python
        result = run_benchmark(
            lib, args.repeat, args.data_dir, args.network_name, python, args.timeout
        )
        results.append(result)
        if result is None:
            failed.append(lib)

        # Small delay between benchmarks to let system cool down
        if result:
            time.sleep(2)

    # Filter successful results
    successful_results = [r for r in results if r is not None]

    if not successful_results:
        print("[ERROR] No benchmarks completed successfully!")
        sys.exit(1)

    # Print summary
    print("\n" + "=" * 80)
    print("BENCHMARK SUMMARY")
    print("=" * 80)

    for result in successful_results:
        print(
            f"{result['library']:>10}: {result['min_time']:7.4f}s (min), {result['avg_time']:7.4f}s (avg) ± {result['std_time']:6.4f}s"
        )
    if failed:
        print(f"    failed: {', '.join(failed)}")

    # Save detailed results
    # the libraries that could not be run, e.g. for lack of memory
    system_info["failed_libraries"] = failed
    json_file = save_results_json(successful_results, system_info, args.network_name)

    print("\n" + "=" * 80)
    print("BENCHMARK COMPLETED SUCCESSFULLY")
    print("=" * 80)
    print(f"Results saved to: {json_file}")
    print("\nTo create comparison plots, run:")
    print("  python plot_benchmark_comparison.py")


if __name__ == "__main__":
    main()
