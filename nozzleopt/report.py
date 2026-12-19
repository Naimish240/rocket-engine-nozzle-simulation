"""Plots and ranking tables for a mission."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = {"conical": "C0", "rao_bell": "C1", "truncated_ideal": "C2", "dual_bell": "C3", "aerospike": "C4",
          "custom": "C5"}


def screening_plots(m, records, outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    for topo in dict.fromkeys(r["topology"] for r in records):
        rs = [r for r in records if r["topology"] == topo]
        ok = [r for r in rs if r["feasible"]]
        bad = [r for r in rs if not r["feasible"]]
        ax.scatter([r["eps"] for r in ok], [r["score"] for r in ok], c=COLORS.get(topo), label=topo, s=22)
        ax.scatter([r["eps"] for r in bad], [r["score"] for r in bad], facecolors="none",
                   edgecolors=COLORS.get(topo), s=22, alpha=0.6)
    ax.set_xlabel("exit area ratio")
    ax.set_ylabel(m.objective.replace("_", " "))
    ax.set_title(f"{m.name}: 1D screening (hollow = violates constraints)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "screening_score_vs_eps.png", dpi=140)
    plt.close(fig)

    # best design per topology: Isp along the ambient history
    fig, ax = plt.subplots(figsize=(8, 5))
    seen = set()
    for r in records:
        if r["topology"] in seen or not r["feasible"]:
            continue
        seen.add(r["topology"])
        pts = r["points"]
        if m.ambient.mode == "function":
            x = [p["t"] for p in pts]
            ax.set_xlabel("time since ignition [s]")
        else:
            x = [p["pa"] / 1e3 for p in pts]
            ax.set_xlabel("ambient pressure [kPa]")
        ax.plot(x, [p["isp"] for p in pts], "-o" if len(pts) < 15 else "-", ms=4,
                c=COLORS.get(r["topology"]), label=r["id"])
    ax.set_ylabel("Isp [s]")
    ax.set_title("Best feasible design of each topology (1D)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "best_per_topology_isp.png", dpi=140)
    plt.close(fig)

    if m.ambient.mode == "function":
        best = next(r for r in records if r["feasible"])
        pts = best["points"]
        fig, ax = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
        t = [p["t"] for p in pts]
        ax[0].plot(t, [p["pa"] / 1e3 for p in pts]); ax[0].set_ylabel("p_a [kPa]")
        ax[1].plot(t, [p["thrust"] / 1e3 for p in pts]); ax[1].set_ylabel("thrust/chamber [kN]")
        if pts[0].get("h") is not None:
            ax[2].plot(t, [p["h"] / 1e3 for p in pts]); ax[2].set_ylabel("altitude [km]")
        ax[2].set_xlabel("time [s]")
        fig.suptitle(f"Ambient history for the 1D winner {best['id']}")
        fig.tight_layout()
        fig.savefig(outdir / "ambient_history.png", dpi=140)
        plt.close(fig)


def ranking(m, finalists, cfd_results, outdir: Path):
    """Combine 1D scores with CFD/1D Isp correction factors."""
    rows = []
    for r in finalists:
        res = [c for c in cfd_results if c["design_id"] == r["id"]]
        ratio = float(np.mean([c["isp_ratio_cfd_1d"] for c in res])) if res else None
        rows.append({
            "id": r["id"], "topology": r["topology"], "score_1d": r["score"],
            "isp_avg_1d": r["isp_avg"],
            "cfd_runs": len(res),
            "cfd_over_1d_isp": ratio,
            "isp_avg_corrected": r["isp_avg"] * ratio if ratio else None,
            "cfd": res,
        })
    key = (lambda x: -(x["isp_avg_corrected"] or x["isp_avg_1d"])) if m.objective == "average_isp" \
        else (lambda x: -(x["score_1d"] * (x["cfd_over_1d_isp"] or 1.0)))
    rows.sort(key=key)
    (outdir / "ranking.json").write_text(json.dumps(rows, indent=2, default=float))
    lines = [f"# {m.name}: final ranking\n", f"Objective: `{m.objective}`; ambient mode `{m.ambient.mode}`.\n",
             "| # | design | topology | 1D score | Isp avg 1D [s] | CFD/1D | Isp avg corrected [s] | CFD runs |",
             "|---|---|---|---|---|---|---|---|"]
    for i, x in enumerate(rows, 1):
        f = lambda v, fmt: (fmt % v) if v is not None else "-"
        lines.append(f"| {i} | `{x['id']}` | {x['topology']} | {x['score_1d']:.4g} | {x['isp_avg_1d']:.1f} | "
                     f"{f(x['cfd_over_1d_isp'], '%.3f')} | {f(x['isp_avg_corrected'], '%.1f')} | {x['cfd_runs']} |")
    if cfd_results:
        lines += ["", "## CFD runs", "",
                  "| case | p_a [kPa] | thrust [kN] | mdot [kg/s] | Isp CFD [s] | Isp 1D [s] | unsteadiness |",
                  "|---|---|---|---|---|---|---|"]
        for c in cfd_results:
            lines.append(f"| `{c['case']}` | {c['ambient_Pa'] / 1e3:.2f} | {c['thrust_N'] / 1e3:.2f} | "
                         f"{c['mdot_kg_s']:.2f} | {c['isp_cfd_s']:.1f} | {c['isp_1d_s']:.1f} | "
                         f"{100 * c['thrust_unsteadiness']:.2f} % |")
    (outdir / "ranking.md").write_text("\n".join(lines) + "\n")
    return rows
