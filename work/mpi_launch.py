"""Build `mpirun` command lines that work with Open MPI and MPICH.

Handles the launch problems we actually hit during development:
  * Open MPI refuses to run as root unless --allow-run-as-root is given
    (typical inside Docker containers);
  * Open MPI aborts with "not enough slots" when -n exceeds the CPU/slot count
    unless --oversubscribe is given (e.g. 6 ranks on a 2-core machine).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys


def mpirun_path(launcher: str = "mpirun") -> str | None:
    return shutil.which(launcher) or shutil.which("mpiexec")


def detect_flavor(launcher: str = "mpirun") -> str:
    exe = mpirun_path(launcher)
    if exe is None:
        return "none"
    try:
        out = subprocess.run([exe, "--version"], capture_output=True, text=True,
                             timeout=20)
        text = (out.stdout + out.stderr).lower()
    except Exception:
        return "unknown"
    if "open mpi" in text or "open-mpi" in text:
        return "openmpi"
    if "hydra" in text or "mpich" in text:
        return "mpich"
    return "unknown"


def build_command(n: int, program_args: list[str], hostfile: str | None = None,
                  oversubscribe: bool | None = None, launcher: str = "mpirun",
                  python: str | None = None) -> list[str]:
    """Return the full argv for running `python program_args` on n ranks."""
    flavor = detect_flavor(launcher)
    cmd = [mpirun_path(launcher) or launcher]
    if flavor == "openmpi":
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            cmd.append("--allow-run-as-root")
        if oversubscribe is None:  # auto: only when no hostfile and too few CPUs
            oversubscribe = hostfile is None and n > (os.cpu_count() or 1)
        if oversubscribe:
            cmd.append("--oversubscribe")
        if hostfile:
            cmd += ["--hostfile", hostfile]
    elif flavor == "mpich" and hostfile:
        cmd += ["-f", hostfile]
    cmd += ["-n", str(n), python or sys.executable] + program_args
    return cmd
