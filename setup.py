"""setup python file for edsger."""

import glob
import os
import platform
import sys
import sysconfig

import numpy as np
from Cython.Build import cythonize
from setuptools import Extension, setup


def is_mingw():
    """Check if we're using MinGW/GCC on Windows."""
    if platform.system() != "Windows":
        return False

    # Check if GCC is mentioned in sys.version (common for MinGW builds)
    if "GCC" in sys.version:
        return True

    # Check platform string for mingw
    platform_str = sysconfig.get_platform()
    if "mingw" in platform_str.lower():
        return True

    return False


def is_portable_build():
    """Check if the binaries are built to be distributed.

    Such binaries must run on any CPU of the target architecture, so they must
    not be tuned for the build machine with -march=native: the 0.1.7 Linux
    wheels were built on an AVX-512 machine and crashed at import time
    (illegal instruction) on the CPUs without AVX-512.

    This is the case of the wheels (cibuildwheel sets CIBUILDWHEEL), of the
    conda packages (conda-build and rattler-build set CONDA_BUILD), and of any
    build with EDSGER_PORTABLE=1, e.g. by a Linux distribution.
    """
    return any(
        os.environ.get(name, "0") == "1"
        for name in ("CIBUILDWHEEL", "CONDA_BUILD", "EDSGER_PORTABLE")
    )


def is_arm64():
    """Check if the target architecture is 64-bit ARM."""
    return platform.machine().lower() in ("arm64", "aarch64")


def is_coverage_build():
    """Check if the extensions are built for the coverage of the Cython code."""
    return os.environ.get("CYTHON_TRACE", "0") == "1"


# Windows macros for better performance
WINDOWS_MACROS = [
    ("WIN32_LEAN_AND_MEAN", None),  # Exclude rarely-used APIs
    ("NOMINMAX", None),  # Prevent min/max macro conflicts
    ("_USE_MATH_DEFINES", None),  # Enable math constants
    ("NDEBUG", None),  # Disable debug assertions
]


def mingw_flags():
    """Flags of MinGW/GCC on Windows: aggressive, matching the Linux ones."""
    print("Building with MinGW/GCC optimizations on Windows (aggressive)")
    compile_args = [
        "-Ofast",  # Maximum optimization with fast-math
        "-flto",  # Link-time optimization
        "-funroll-loops",  # Unroll loops for better performance
        "-ftree-vectorize",  # Enable auto-vectorization
        "-fno-semantic-interposition",  # Allow more aggressive inlining
    ]
    if not is_portable_build():
        # Tune for the CPU of the build machine: local builds only
        compile_args += ["-march=native", "-mtune=native"]
    link_args = [
        "-flto",  # Link-time optimization
        "-Wl,-O1",  # Optimize linker output
    ]
    return compile_args, link_args, WINDOWS_MACROS


def msvc_flags():
    """Flags of MSVC on Windows: aggressive optimizations."""
    print("Building with MSVC optimizations on Windows (aggressive)")
    compile_args = [
        "/O2",  # Maximum speed optimization
        "/Ob2",  # Inline function expansion
        "/Oi",  # Enable intrinsic functions
        "/Ot",  # Favor fast code
        "/Oy",  # Omit frame pointers
        "/GL",  # Whole program optimization
        "/fp:fast",  # Fast floating-point model
        "/GS-",  # Disable security checks for performance
        "/Gw",  # Optimize global data
        "/Qspectre-",  # Disable Spectre mitigations for performance
    ]
    if not is_arm64():
        # x64 only flags, which cl rejects for ARM64
        compile_args.append("/favor:INTEL64")  # Optimize for 64-bit Intel/AMD
        if not is_portable_build():
            # Local builds only: the distributed binaries use the baseline
            # instruction set (SSE2), as the 0.1.7 wheels crashed without AVX2
            compile_args.append("/arch:AVX2")
    link_args = [
        "/LTCG",  # Link-time code generation
        "/OPT:REF",  # Eliminate unreferenced functions/data
        "/OPT:ICF",  # Enable COMDAT folding
    ]
    macros = WINDOWS_MACROS + [("_CRT_SECURE_NO_WARNINGS", None)]
    return compile_args, link_args, macros


def is_universal_macos_build():
    """Check if a universal binary (arm64 and x86_64) is built on macOS."""
    platform_str = sysconfig.get_platform()
    archflags = os.environ.get("ARCHFLAGS", "")
    host_platform = os.environ.get("_PYTHON_HOST_PLATFORM", "")
    print("macOS build detection:")
    print(f"  sysconfig.get_platform(): {platform_str}")
    print(f"  ARCHFLAGS: {archflags or '(not set)'}")
    print(f"  _PYTHON_HOST_PLATFORM: {host_platform or '(not set)'}")
    # sysconfig.get_platform() is the most reliable for pip builds, ARCHFLAGS
    # is used by pip/setuptools, _PYTHON_HOST_PLATFORM by cibuildwheel
    universal = (
        "universal2" in platform_str
        or archflags.count("-arch") > 1
        or "universal2" in archflags
        or "universal2" in host_platform
    )
    print(f"  -> {'Universal' if universal else 'Native'} binary")
    return universal


def is_emscripten():
    """Cross-compilation to WebAssembly for Pyodide: platform.system() is the
    one of the build machine, the target is in the sysconfig platform."""
    targets = (sysconfig.get_platform(), os.environ.get("_PYTHON_HOST_PLATFORM", ""))
    return any("emscripten" in target.lower() for target in targets)


def unix_flags(system):
    """Flags of GCC/Clang on Linux and macOS."""
    compiler_name = "GCC/Clang" if system == "Linux" else "Clang"
    if system == "Darwin" and is_universal_macos_build():
        print(f"Building with {compiler_name} optimizations on {system} (universal)")
        # No -march=native: incompatible with cross-compilation
        return ["-Ofast", "-flto"], ["-flto"], []
    compile_args = [
        "-Ofast",
        "-flto",
        "-fno-plt",  # Avoid PLT indirection for faster calls
        "-fno-semantic-interposition",  # Allow more aggressive inlining
        "-funroll-loops",  # More aggressive loop unrolling
    ]
    link_args = ["-flto"]
    if is_portable_build():
        print(
            f"Building with {compiler_name} optimizations on {system} "
            "(portable binary, baseline instruction set)"
        )
        if system == "Linux":
            # The Python of the manylinux images is configured with -g: without
            # these flags, the debug information makes the binaries 4 times
            # larger (1.2 MB instead of 0.3 MB per module)
            compile_args.append("-g0")
            link_args.append("-s")
    else:
        print(f"Building with {compiler_name} optimizations on {system}")
        # Tune for the CPU of the build machine: local builds only
        compile_args.append("-march=native")
    return compile_args, link_args, []


def get_compiler_flags():
    """Get platform and compiler specific optimization flags."""
    system = platform.system()
    if is_coverage_build():
        print("Building with coverage support (CYTHON_TRACE=1)")
        if system == "Windows" and not is_mingw():
            return ["/Od"], [], []
        return ["-O0", "-g"], [], []  # Debug flags for accurate coverage
    if is_emscripten():
        print("Building for WebAssembly (Pyodide)")
        # no LTO or PLT options for the side modules loaded by Pyodide
        return ["-O3", "-g0"], [], []
    if system == "Windows":
        return mingw_flags() if is_mingw() else msvc_flags()
    if system in ("Linux", "Darwin"):
        return unix_flags(system)
    print(f"Building on unknown platform {system}, using conservative optimizations")
    return ["-O2"], [], []


# Get platform-specific compiler flags
extra_compile_args, extra_link_args, platform_macros = get_compiler_flags()

# -Ofast implies -ffinite-math-only, with which the glibc headers of the
# manylinux images (2.28) redirect the math functions to their *_finite
# variants, e.g. asin to __asin_finite, which recent glibc versions do not
# export anymore: the A* module, which calls asin for the haversine distance,
# then fails to import. MSVC does not use these flags: see make_extension for
# its /fp:fast flag.
no_finite_math_only = (
    ["-fno-finite-math-only"]
    if any(flag in ("-Ofast", "-ffast-math") for flag in extra_compile_args)
    else []
)

# Combine numpy macros with platform-specific macros
# Large Pages / THP support is always enabled
define_macros = [("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")] + platform_macros
define_macros_with_thp = define_macros + [("USE_LARGE_PAGES", None)]
# The Windows large pages allocator enables SeLockMemoryPrivilege (Advapi32)
thp_libraries = ["advapi32"] if platform.system() == "Windows" else []

# The modules with a priority queue use the large pages allocator
THP_MODULES = {
    "pq_4ary_dec_0b",
    "dijkstra",
    "dijkstra_nodec",
    "astar",
    "bidirectional_dijkstra",
}
MODULES = [
    "commons",
    "pq_4ary_dec_0b",
    "dijkstra",
    "dijkstra_nodec",
    "spiess_florian",
    "star",
    "path_tracking",
    "bellman_ford",
    "bfs",
    "dfs",
    "components_core",
    "kruskal",
    "power_iteration",
    "astar",
    "bidirectional_dijkstra",
]
# A* calls asin, see no_finite_math_only.
# The NaN checks of the power iterations, and of the graph arrays in commons, need
# finite math semantics: under -ffinite-math-only, the compiler may assume that
# there is no NaN
NO_FINITE_MATH_MODULES = {"astar", "commons", "power_iteration"}

# The C core, without Python. Each C file is compiled into a single module, so
# that parallel builds do not write the same object file
CORE_SOURCES = {
    "commons": ["core/src/graph.c"],
    "dijkstra": ["core/src/dijkstra_deckey.c"],
    "dijkstra_nodec": ["core/src/dijkstra.c"],
    "bfs": ["core/src/bfs.c"],
    "bellman_ford": ["core/src/bellman_ford.c"],
    "components_core": ["core/src/components.c"],
    "power_iteration": ["core/src/centrality.c"],
    "kruskal": ["core/src/kruskal.c"],
    "astar": ["core/src/astar.c"],
    "bidirectional_dijkstra": ["core/src/bidirectional_dijkstra.c"],
}
CORE_INCLUDE_DIRS = ["core/include", "core/src"]
CORE_HEADERS = sorted(glob.glob("core/include/*.h") + glob.glob("core/src/*.h"))

# The macro of the line tracing of the Cython code, for the coverage
trace_macros = [("CYTHON_TRACE_NOGIL", "1")] if is_coverage_build() else []


def make_extension(name):
    """Extension of the Cython module `name`, with the flags defined above."""
    # WebAssembly has no huge pages, and its mmap is emulated with malloc
    thp = name in THP_MODULES and not is_emscripten()
    compile_args = list(extra_compile_args)
    if name in NO_FINITE_MATH_MODULES:
        # /fp:fast lets MSVC fold the NaN checks (isfinite, x != x) away
        compile_args = [
            "/fp:precise" if arg == "/fp:fast" else arg for arg in compile_args
        ]
        compile_args += no_finite_math_only
    return Extension(
        f"edsger.{name}",
        [f"src/edsger/{name}.pyx", *CORE_SOURCES.get(name, [])],
        include_dirs=CORE_INCLUDE_DIRS,
        depends=CORE_HEADERS,
        extra_compile_args=compile_args,
        extra_link_args=extra_link_args,
        define_macros=(define_macros_with_thp if thp else define_macros) + trace_macros,
        libraries=thp_libraries if thp else [],
    )


extensions = [make_extension(name) for name in MODULES]


def setup_package():
    """Configure and run the package setup with Cython extensions."""
    # The other compiler directives are defined at the top of each .pyx file.
    # The modules hold no global mutable state, and the workspaces of the
    # kernels refuse a concurrent use: they can run without the GIL on the
    # free-threaded builds of CPython.
    directives = {"freethreading_compatible": True}
    if is_coverage_build():
        directives["linetrace"] = True

    setup(
        ext_modules=cythonize(
            extensions,
            include_path=["src/edsger/"],
            compiler_directives=directives,
        ),
        include_dirs=[np.get_include()],
    )


if __name__ == "__main__":
    setup_package()
