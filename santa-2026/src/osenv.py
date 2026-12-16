"""Cross-platform glue (Windows 11 + Linux): paths, compiler detection, on-demand C++ builds, Kaggle auth.

  python src/osenv.py            # print what was detected, build any missing/stale C++ binaries
  python src/osenv.py --rebuild  # force a clean rebuild of every binary

Everything that differs between Windows and Linux lives here, so the run scripts never hardcode
`.exe`, `.venv/Scripts` vs `.venv/bin`, or a compiler path.
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # santa-2026/
REPO = ROOT.parent                                      # kaggle/ (holds the shared .env)
IS_WIN = os.name == "nt"
EXE_SUFFIX = ".exe" if IS_WIN else ""
BUILD_DIR = ROOT / "cpp" / "build"                      # gitignored; per-OS binaries land here
CXXFLAGS = ["-O2", "-std=c++17"]                        # same flags the solvers were tuned with
CPU_COUNT = os.cpu_count() or 4

# compilers that support <bits/stdc++.h> and __int128 (MSVC does not: use MinGW-w64/MSYS2 g++ on Windows)
_CXX_CANDIDATES = ["g++", "clang++", "c++"]
_WIN_EXTRA_DIRS = [r"C:\msys64\ucrt64\bin", r"C:\msys64\mingw64\bin", r"C:\mingw64\bin", r"C:\ProgramData\mingw64\mingw64\bin"]


def default_workers(reserve: int = 0) -> int:
    """Worker count for parallel runs: all logical cores minus `reserve`, at least 1."""
    return max(1, CPU_COUNT - reserve)


# ---------------------------------------------------------------- .env / Kaggle credentials
def load_env() -> list[Path]:
    """Load KEY=VALUE lines from kaggle/.env and santa-2026/.env into os.environ (existing vars win)."""
    loaded = []
    for fn in (REPO / ".env", ROOT / ".env"):
        if not fn.is_file():
            continue
        for line in fn.read_text(encoding="utf-8-sig").splitlines():   # utf-8-sig: tolerate a Windows BOM
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip().removeprefix("export ").strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v
        loaded.append(fn)
    return loaded


def kaggle_auth_source() -> str | None:
    if os.environ.get("KAGGLE_API_TOKEN"):
        return "KAGGLE_API_TOKEN env/.env"
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return "KAGGLE_USERNAME/KAGGLE_KEY env"
    home = Path.home()
    for p in (home / ".kaggle" / "access_token", home / ".kaggle" / "kaggle.json",
              home / ".config" / "kaggle" / "access_token", home / ".config" / "kaggle" / "kaggle.json"):
        if p.is_file():
            return str(p)
    return None


# ---------------------------------------------------------------- venv tools
def venv_dir() -> Path:
    return ROOT / ".venv"


def venv_tool(name: str) -> Path | None:
    """Path to a console script in this project's venv (Scripts\\x.exe on Windows, bin/x on Linux)."""
    d = venv_dir() / ("Scripts" if IS_WIN else "bin")
    for cand in (d / f"{name}{EXE_SUFFIX}", d / name):
        if cand.is_file():
            return cand
    return None


def kaggle_cmd() -> list[str]:
    """Command prefix for the Kaggle CLI. `python -m kaggle` with the current interpreter works on both OSes."""
    load_env()
    return [sys.executable, "-m", "kaggle"]


# ---------------------------------------------------------------- C++ toolchain
def find_cxx() -> str | None:
    env = os.environ.get("CXX")
    if env and shutil.which(env):
        return shutil.which(env)
    for c in _CXX_CANDIDATES:
        p = shutil.which(c)
        if p:
            return p
    if IS_WIN:
        for d in _WIN_EXTRA_DIRS:
            p = Path(d) / "g++.exe"
            if p.is_file():
                return str(p)
    return None


def _install_hint() -> str:
    if IS_WIN:
        return ("install MinGW-w64 g++ (e.g. MSYS2: `pacman -S mingw-w64-ucrt-x86_64-gcc`, "
                "then add C:\\msys64\\ucrt64\\bin to PATH); MSVC cannot build these sources")
    if sys.platform == "darwin":
        return "install a compiler: `xcode-select --install` or `brew install gcc`"
    return "install a compiler: `sudo apt install build-essential` (Ubuntu/Debian)"


def binary(name: str, rebuild: bool = False, quiet: bool = False) -> Path:
    """Path to cpp/build/<name>[.exe], compiling cpp/<name>.cpp first if the binary is missing or older than the source."""
    src = ROOT / "cpp" / f"{name}.cpp"
    out = BUILD_DIR / f"{name}{EXE_SUFFIX}"
    if not rebuild and out.is_file() and (not src.is_file() or out.stat().st_mtime >= src.stat().st_mtime):
        return out
    if not src.is_file():
        raise FileNotFoundError(f"missing source {src}")
    cxx = find_cxx()
    if not cxx:
        raise SystemExit(f"no C++ compiler found to build {src.name}: {_install_hint()}")
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    flags = list(CXXFLAGS)
    if IS_WIN:
        flags += ["-static"]   # no dependency on MinGW runtime DLLs being on PATH
    cmd = [cxx, *flags, "-o", str(out), str(src)]
    if not quiet:
        print(f"building {out.relative_to(ROOT)}: {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"build of {src.name} failed ({r.returncode}):\n{r.stderr[-3000:]}")
    return out


ALL_BINARIES = ("solver", "lns")


def report():
    print(f"os        : {platform.system()} {platform.release()} ({platform.machine()})  cores={CPU_COUNT}")
    print(f"python    : {sys.executable} ({platform.python_version()})")
    inv = Path(sys.prefix).resolve() == venv_dir().resolve() if venv_dir().exists() else False
    print(f"venv      : {venv_dir()} {'(active)' if inv else '(NOT the running interpreter)' if venv_dir().exists() else '(missing)'}")
    cxx = find_cxx()
    ver = subprocess.run([cxx, "--version"], capture_output=True, text=True).stdout.splitlines()[0] if cxx else ""
    print(f"compiler  : {cxx or 'NONE - ' + _install_hint()}  {ver}")
    envs = load_env()
    print(f".env      : {', '.join(map(str, envs)) or 'none found'}")
    print(f"kaggle    : auth via {kaggle_auth_source() or 'NOTHING (set KAGGLE_API_TOKEN in kaggle/.env or run `kaggle auth login`)'}")
    for f in ("puzzles.csv", "practice_puzzles.csv"):
        print(f"data      : {f} {'ok' if (ROOT / f).is_file() else 'MISSING (kaggle competitions download -c santa-2026)'}")


if __name__ == "__main__":
    report()
    rebuild = "--rebuild" in sys.argv
    if find_cxx():
        for n in ALL_BINARIES:
            print(f"binary    : {binary(n, rebuild=rebuild, quiet=True)}")
