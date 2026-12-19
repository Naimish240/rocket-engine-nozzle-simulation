"""Drive ParaView (pvbatch) and ffmpeg to turn a finished case into a video."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).with_name("paraview_render.py")


def find_pvbatch(cfd: dict) -> str | None:
    exe = cfd.get("paraview") or "pvbatch"
    return shutil.which(exe) or (exe if Path(exe).is_file() else None)


def render_case(case: Path, cfd: dict, log=print) -> Path | None:
    """Render ``case`` into ``<case>/../screenshots/`` and return the mp4 path."""
    video = cfd.get("video", {})
    if not video.get("enabled", True):
        return None
    pv = find_pvbatch(cfd)
    if not pv:
        log("    ParaView's pvbatch not found: skipping render "
            "(install with `sudo apt install paraview`, or set cfd.paraview to the pvbatch path)")
        return None
    shots = case.parent / "screenshots"
    frames = shots / "frames"
    shutil.rmtree(frames, ignore_errors=True)
    W, H = video.get("resolution", [1920, 800])
    cmd = [pv, "--force-offscreen-rendering", str(SCRIPT), str(case), str(shots), str(W), str(H)]
    log("    rendering with ParaView: " + " ".join(cmd[:2]) + " ...")
    r = subprocess.run(cmd, capture_output=True, text=True)
    (case / "logs").mkdir(exist_ok=True)
    (case / "logs" / "paraview.log").write_text(r.stdout + r.stderr)
    if r.returncode != 0 or not any(frames.glob("frame.*.png")):
        log(f"    ParaView render failed, see {case / 'logs' / 'paraview.log'}")
        return None
    out = shots / f"{case.parent.name}.mp4"
    fps = int(video.get("fps", 12))
    ff = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-pattern_type", "glob",
          "-i", str(frames / "frame.*.png"), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
          "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out)]
    if shutil.which("ffmpeg") is None:
        log("    ffmpeg not found: frames kept, no mp4")
        return None
    subprocess.run(ff, check=True)
    if not video.get("keep_frames", False):
        shutil.rmtree(frames, ignore_errors=True)
    log(f"    video: {out}")
    return out
