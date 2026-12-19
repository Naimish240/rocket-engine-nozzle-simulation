"""ParaView batch script (run with ``pvbatch``, NOT imported by nozzleopt).

    pvbatch paraview_render.py <case_dir> <out_dir> [width height]

Slices the axisymmetric wedge on its mid-plane, shows the Mach number in the upper
half and the static temperature mirrored in the lower half (the classic "Mach
diamond" picture), and writes:

    <out_dir>/frames/frame.NNNN.png   one PNG per written time
    <out_dir>/Ma.png, T.png, p.png, U.png   last-time screenshots (full plane)
    <case_dir>/state.pvsm             ParaView state (reload with File > Load State)
"""
import json
import os
import sys

from paraview.simple import (AnnotateTimeFilter, CellDatatoPointData, ColorBy, GetAnimationScene,
                             GetColorTransferFunction, GetScalarBar, Hide, OpenFOAMReader, Reflect,
                             Render, ResetCamera, SaveScreenshot, SaveState, Show,
                             Slice, Text, CreateView)

case_dir = os.path.abspath(sys.argv[1])
out_dir = os.path.abspath(sys.argv[2])
W = int(sys.argv[3]) if len(sys.argv) > 3 else 1920
H = int(sys.argv[4]) if len(sys.argv) > 4 else 800
os.makedirs(os.path.join(out_dir, "frames"), exist_ok=True)
info = json.load(open(os.path.join(case_dir, "case.json")))

reader = OpenFOAMReader(FileName=os.path.join(case_dir, "case.foam"))
reader.MeshRegions = ["internalMesh"]
reader.CellArrays = ["p", "T", "U", "Ma", "rho"]
reader.UpdatePipelineInformation()
times = list(reader.TimestepValues)
times = [t for t in times if t > 0] or times

sl = Slice(Input=reader)
sl.SliceType = "Plane"
sl.SliceType.Origin = [0.0, 0.0, 0.0]
sl.SliceType.Normal = [0.0, 0.0, 1.0]
pts = CellDatatoPointData(Input=sl)
mirror = Reflect(Input=pts)
mirror.Plane = "Y"
mirror.Center = 0.0
mirror.CopyInput = 0

view = CreateView("RenderView")
view.ViewSize = [W, H]
view.OrientationAxesVisibility = 0
view.Background = [0.08, 0.08, 0.1]
try:
    view.UseColorPaletteForBackground = 0
except AttributeError:
    pass
view.CameraParallelProjection = 1

top = Show(pts, view)
bot = Show(mirror, view)


def last_range(name, comp=None):
    reader.UpdatePipeline(times[-1])
    pts.UpdatePipeline(times[-1])
    arr = pts.PointData[name]
    return arr.GetRange(-1 if comp == "Magnitude" else 0)


ColorBy(top, ("POINTS", "Ma"))
lut_m = GetColorTransferFunction("Ma")
lut_m.ApplyPreset("Turbo", True)
lo, hi = last_range("Ma")
lut_m.RescaleTransferFunction(0.0, max(hi, 1.0))
lut_m.AutomaticRescaleRangeMode = "Never"

ColorBy(bot, ("POINTS", "T"))
lut_t = GetColorTransferFunction("T")
lut_t.ApplyPreset("Inferno (matplotlib)", True)
lut_t.RescaleTransferFunction(info.get("ambient", {}).get("temperature_K", 200.0) * 0.8,
                              info["chamber"]["temperature_K"])
lut_t.AutomaticRescaleRangeMode = "Never"

for disp, lut, title, pos in ((top, lut_m, "Mach number", [0.89, 0.52]),
                              (bot, lut_t, "T [K]", [0.89, 0.06])):
    disp.SetScalarBarVisibility(view, True)
    bar = GetScalarBar(lut, view)
    bar.Title = title
    bar.ComponentTitle = ""
    bar.WindowLocation = "Any Location"
    bar.Position = pos
    bar.ScalarBarLength = 0.4
    bar.TitleFontSize = 14
    bar.LabelFontSize = 12

ann = AnnotateTimeFilter(Input=reader)
try:
    ann.Format = "t = {time:.3e} s"
    Show(ann, view)
    Render(view)
except Exception:  # ParaView < 5.10 uses printf formats
    ann.Format = "t = %.3e s"
    Show(ann, view)
amb = info["ambient"]
title = Text(Text=(f"{info['design_id']}   |   p_a = {amb['pressure_Pa'] / 1e3:.2f} kPa"
                   f"   |   Mach (top) / temperature (bottom)"))
tdisp = Show(title, view)
tdisp.WindowLocation = "Upper Center"
tdisp.FontSize = 16

# camera: whole engine + the first part of the plume
x0 = min(-0.2 * info["length_m"], -2.0 * info["Rt_m"] * 3)
x1 = info["x_exit_m"] + 0.55 * (info["x_end_m"] - info["x_exit_m"])
xc = 0.5 * (x0 + x1)
view.CameraPosition = [xc, 0.0, 10.0]
view.CameraFocalPoint = [xc, 0.0, 0.0]
view.CameraViewUp = [0.0, 1.0, 0.0]
view.CameraParallelScale = 0.5 * (x1 - x0) * H / W * 1.05

scene = GetAnimationScene()
scene.UpdateAnimationUsingDataTimeSteps()

# Per-frame labels: for an ambient ramp, show the mission time / altitude / p_a of the
# stage each CFD time belongs to (ramp_state.json written by nozzleopt).
ramp_rows = []
state_file = os.path.join(case_dir, "ramp_state.json")
if os.path.exists(state_file):
    ramp_rows = json.load(open(state_file)).get("rows", [])
base_title = title.Text


def frame_title(t):
    tol = 1e-9 + 1e-6 * abs(t)  # time-folder names are rounded (timePrecision)
    hits = [r for r in ramp_rows if r["tau_start"] - tol <= t <= r["tau_end"] + tol]
    if not hits and ramp_rows:  # outside every stage: use the nearest one
        hits = [min(ramp_rows, key=lambda r: min(abs(t - r["tau_start"]), abs(t - r["tau_end"])))]
    for r in hits[-1:]:
            alt = f"h = {r['h'] / 1e3:.1f} km   |   " if r.get("h") else ""
            return (f"{info['design_id']}   |   mission t = {r['t_mission']:.1f} s   |   {alt}"
                    f"p_a = {r['pa'] / 1e3:.2f} kPa   |   Mach (top) / temperature (bottom)")
    return base_title


for i, t in enumerate(times):
    scene.AnimationTime = t
    title.Text = frame_title(t)
    Render(view)
    SaveScreenshot(os.path.join(out_dir, "frames", f"frame.{i:04d}.png"), view, ImageResolution=[W, H])

scene.AnimationTime = times[-1]
Hide(title, view)
for lut in (lut_m, lut_t):  # the single-field screenshots show one colour bar only
    GetScalarBar(lut, view).Visibility = 0
for name, preset in (("Ma", "Turbo"), ("T", "Inferno (matplotlib)"), ("p", "Viridis (matplotlib)"),
                     ("U", "Jet")):
    comp = "Magnitude" if name == "U" else None
    for d in (top, bot):
        ColorBy(d, ("POINTS", name, comp) if comp else ("POINTS", name))
    lut = GetColorTransferFunction(name)
    lut.ApplyPreset(preset, True)
    lo, hi = last_range(name, comp)
    lut.RescaleTransferFunction(lo, hi)
    bot.SetScalarBarVisibility(view, False)
    top.SetScalarBarVisibility(view, True)
    bar = GetScalarBar(lut, view)
    bar.Title = {"Ma": "Mach", "T": "T [K]", "p": "p [Pa]", "U": "|U| [m/s]"}[name]
    bar.ComponentTitle = ""
    bar.WindowLocation = "Any Location"
    bar.Position = [0.89, 0.25]
    SaveScreenshot(os.path.join(out_dir, f"{name}.png"), view, ImageResolution=[W, H])

SaveState(os.path.join(case_dir, "state.pvsm"))
print("rendered", len(times), "frames")
