"""Run generated cases in the OpenFOAM Docker image, then clean them up."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path

OPENFOAM_BASHRC = "/usr/lib/openfoam/openfoam2112/etc/bashrc"


def docker_available() -> bool:
    return shutil.which("docker") is not None


def _cpu_args(case: Path, cpus=None):
    """``--cpus`` for docker: the case's CPU share (from case.json unless given)."""
    if cpus is None:
        try:
            cpus = json.loads((case / "case.json").read_text()).get("cpus_allotted")
        except (OSError, ValueError):
            cpus = None
    return ["--cpus", str(cpus)] if cpus else []


def run_case(case: Path, image: str, log=print, native: bool = False, cpus=None) -> float:
    """Run ``case/allrun.sh`` (in Docker unless ``native``); return wall time [s]."""
    case = case.resolve()
    t0 = time.time()
    if native:
        cmd = ["bash", str(case / "allrun.sh")]
    else:
        if not docker_available():
            raise RuntimeError("docker not found; install Docker or pass --native with OpenFOAM sourced")
        name = f"nozzleopt_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        cmd = ["docker", "run", "--rm", "--name", name, *_cpu_args(case, cpus), "-u", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
               "-v", f"{case}:/case", "-w", "/case", "--entrypoint", "/bin/bash", image,
               "-c", f"source {OPENFOAM_BASHRC} >/dev/null 2>&1; ./allrun.sh"]
    log(f"    running {case.parent.name} ({'native' if native else image})")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for line in proc.stdout:
            log("      " + line.rstrip())
        rc = proc.wait()
    except BaseException:  # Ctrl-C: do not leave the container running
        if not native:
            subprocess.run(["docker", "kill", name], capture_output=True)
        proc.kill()
        raise
    if rc != 0:
        raise RuntimeError(f"case failed: {case} (see {case / 'logs'})")
    return time.time() - t0


def time_dirs(case: Path):
    out = []
    for d in case.iterdir():
        if d.is_dir():
            try:
                out.append((float(d.name), d))
            except ValueError:
                pass
    return [d for _, d in sorted(out)]


def cleanup(case: Path, log=print):
    """Delete the bulky solution data; keep setup, logs, postProcessing, results."""
    freed = 0
    victims = [d for d in time_dirs(case)] + list(case.glob("processor*")) + [case / "constant" / "polyMesh"]
    for d in victims:
        if d.exists():
            freed += sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
            shutil.rmtree(d)
    for lg in (case / "logs").glob("*.log"):
        if lg.stat().st_size > 1_000_000:  # solver logs print residuals every step
            import gzip
            before = lg.stat().st_size
            with open(lg, "rb") as src, gzip.open(f"{lg}.gz", "wb") as dst:
                shutil.copyfileobj(src, dst)
            lg.unlink()
            freed += before - Path(f"{lg}.gz").stat().st_size
    log(f"    cleanup: freed {freed / 1e6:.1f} MB (0.orig, system, constant, logs, postProcessing kept)")


class Session:
    """A long-lived OpenFOAM environment for multi-step runs (ambient-ramp segments).

    In Docker, one container is started per session and every step is a ``docker exec``,
    so the image start-up cost is paid once. With ``native=True`` the commands run in
    the local shell (OpenFOAM must already be sourced).
    """

    def __init__(self, case: Path, image: str, native: bool = False, log=print, cpus=None):
        self.case, self.image, self.native, self.log = case.resolve(), image, native, log
        self.cpus = cpus
        self.name = None

    def __enter__(self):
        if not self.native:
            if not docker_available():
                raise RuntimeError("docker not found; install Docker or pass --native")
            self.name = f"nozzleopt_ramp_{os.getpid()}_{uuid.uuid4().hex[:8]}"
            subprocess.run(["docker", "run", "-d", "--rm", "--name", self.name, *_cpu_args(self.case, self.cpus),
                            "-u", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
                            "-v", f"{self.case}:/case", "-w", "/case", "--entrypoint", "sleep",
                            self.image, "infinity"], check=True, capture_output=True)
        return self

    def __exit__(self, *exc):
        if self.name:
            subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)
            self.name = None

    def run(self, command: str):
        """Run ``command`` in the case directory; stream output; raise on failure."""
        if self.native:
            cmd = ["bash", "-c", command]
            cwd = self.case
        else:
            cmd = ["docker", "exec", "-w", "/case", self.name, "bash", "-c",
                   f"source {OPENFOAM_BASHRC} >/dev/null 2>&1; {command}"]
            cwd = None
        proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            for line in proc.stdout:
                self.log("      " + line.rstrip())
            rc = proc.wait()
        except BaseException:
            proc.kill()
            if self.name:
                subprocess.run(["docker", "exec", self.name, "pkill", "-f", "rhoCentralFoam"],
                               capture_output=True)
            raise
        if rc != 0:
            raise RuntimeError(f"'{command}' failed in {self.case} (see {self.case / 'logs'})")
