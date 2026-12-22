#!/usr/bin/env python3
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

CSV_PATH = "results_sweep.csv"
OUT_DIR = "plots"

SOLVERS = [
    ("BGK", "#d62728", "o", "BGK"),
    ("MRT", "#1f77b4", "s", "MRT"),
    ("MRT_GEMM", "#2ca02c", "^", "MRT-GEMM (sm_70)"),
]


def plot_csv(csv_path: str, out_dir: str):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"File non trovato: {csv_path}")

    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(csv_path)

    num_cols = ["lx", "ly", "D", "svisc", "tau", "Re", "itfin", "iter_reached", "diverged"]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    for c in ["mlups", "mlups_solver", "mlups_wall", "mlups_valid"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df["grid_label"] = df["lx"].astype(int).astype(str) + "x" + df["ly"].astype(int).astype(str)
    grids = list(dict.fromkeys(df["grid_label"]))

    plt.rcParams.update({
        "font.size": 11,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "figure.dpi": 150,
    })

    # =========================================================================
    # 1. GRAFICI DI SOPRAVVIVENZA (iter_reached vs tau) PER CIASCUNA GRIGLIA
    # =========================================================================
    for g in grids:
        sub = df[df["grid_label"] == g].copy()
        itfin = int(sub["itfin"].max())

        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.axhline(itfin, color="gray", linestyle="--", linewidth=1.2, label=f"Target ({itfin} iter)")

        for solver, color, marker, label in SOLVERS:
            s_df = sub[sub["solver"] == solver].sort_values("tau", ascending=False)
            if s_df.empty:
                continue

            ax.plot(
                s_df["tau"],
                s_df["iter_reached"],
                color=color,
                linewidth=1.6,
                alpha=0.85,
                label=label,
            )

            stable_pts = s_df[s_df["diverged"] == 0]
            if not stable_pts.empty:
                ax.scatter(
                    stable_pts["tau"],
                    stable_pts["iter_reached"],
                    color=color,
                    marker=marker,
                    s=55,
                    zorder=4,
                )

            div_pts = s_df[s_df["diverged"] == 1]
            if not div_pts.empty:
                ax.scatter(
                    div_pts["tau"],
                    div_pts["iter_reached"],
                    facecolors="white",
                    edgecolors=color,
                    linewidths=1.8,
                    marker=marker,
                    s=55,
                    zorder=5,
                )

        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_xlabel(r"Tempo di rilassamento $\tau$ (decrescente $\rightarrow$ $Re$ crescente)")
        ax.set_ylabel("Iterazioni completate")
        ax.set_title(f"Stabilità numerica vs $\\tau$ — Griglia {g}")
        ax.set_ylim(0, itfin * 1.08)
        ax.legend(loc="lower left")

        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"survival_iterations_vs_tau_{g}.png"))
        plt.close(fig)

    # =========================================================================
    # 2. GRAFICO SOGLIA DI STABILITÀ CONTINUA (Re_max vs Risoluzione)
    # =========================================================================
    summary_rows = []
    for g in grids:
        sub = df[df["grid_label"] == g]
        for solver, _, _, _ in SOLVERS:
            s_df = sub[sub["solver"] == solver].sort_values("tau", ascending=False)
            cont_stable = []
            for _, row in s_df.iterrows():
                if int(row["diverged"]) == 0:
                    cont_stable.append(row)
                else:
                    break

            if cont_stable:
                last_ok = cont_stable[-1]
                tau_min = float(last_ok["tau"])
                re_max = float(last_ok["Re"])
            else:
                tau_min = np.nan
                re_max = 0.0

            summary_rows.append({
                "grid": g,
                "solver": solver,
                "tau_min": tau_min,
                "re_max": re_max,
            })

    sum_df = pd.DataFrame(summary_rows)

    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    x = np.arange(len(grids))
    width = 0.25
    offsets = [-width, 0.0, width]
    max_re = 100.0

    for (solver, color, _, label), offset in zip(SOLVERS, offsets):
        vals = []
        for g in grids:
            match = sum_df[(sum_df["grid"] == g) & (sum_df["solver"] == solver)]["re_max"].values
            vals.append(float(match[0]) if len(match) > 0 else 0.0)
        max_re = max(max_re, max(vals, default=0.0))

        rects = ax.bar(x + offset, vals, width, label=label, color=color, alpha=0.88)
        for rect in rects:
            h = rect.get_height()
            label_txt = f"{h:.0f}" if h > 0 else "Instabile"
            ax.annotate(
                label_txt,
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(grids)
    ax.set_xlabel("Risoluzione griglia ($L_x \\times L_y$)")
    ax.set_ylabel(r"$Re_{\max}$ (stabilità continua)")
    ax.set_title(r"Numero di Reynolds massimo stabile ($Re_{\max}$) per risoluzione")
    ax.set_ylim(0, max_re * 1.18)
    ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "re_max_vs_resolution.png"))
    plt.close(fig)

    # =========================================================================
    # 3. CONFRONTO THROUGHPUT PURO (MLUPS) TRA BGK, MRT E MRT-GEMM PER GRIGLIA
    # =========================================================================
    mlups_col = "mlups_valid" if "mlups_valid" in df.columns else "mlups"

    valid_grids = []
    stats = {solver: ([], []) for solver, _, _, _ in SOLVERS}

    for g in grids:
        has_any = False
        for solver, _, _, _ in SOLVERS:
            s_sub = df[(df["grid_label"] == g) & (df["solver"] == solver)][mlups_col].dropna()
            if len(s_sub) > 0:
                has_any = True
        if not has_any:
            continue

        valid_grids.append(g)
        for solver, _, _, _ in SOLVERS:
            s_sub = df[(df["grid_label"] == g) & (df["solver"] == solver)][mlups_col].dropna()
            stats[solver][0].append(s_sub.mean() if len(s_sub) > 0 else 0.0)
            stats[solver][1].append(s_sub.std(ddof=1) if len(s_sub) > 1 else 0.0)

    if valid_grids:
        fig, ax = plt.subplots(figsize=(8.0, 4.5))
        x_m = np.arange(len(valid_grids))
        width = 0.25
        offsets = [-width, 0.0, width]
        max_mlups = 10.0

        for (solver, color, _, label), offset in zip(SOLVERS, offsets):
            means, stds = stats[solver]
            rects = ax.bar(
                x_m + offset,
                means,
                width,
                yerr=stds,
                capsize=4,
                label=f"{label} (a regime)",
                color=color,
                alpha=0.88,
            )
            for rect, std in zip(rects, stds):
                h = rect.get_height()
                if h > 0:
                    max_mlups = max(max_mlups, h + std)
                    ax.annotate(
                        f"{h:.1f}",
                        xy=(rect.get_x() + rect.get_width() / 2, h + std),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=8.5,
                    )

        ax.set_xticks(x_m)
        ax.set_xticklabels(valid_grids)
        ax.set_xlabel("Risoluzione griglia ($L_x \\times L_y$)")
        ax.set_ylabel("Throughput medio (MLUPS)")
        ax.set_title("Confronto prestazioni su GPU: BGK vs MRT vs MRT-GEMM")
        ax.set_ylim(0, max_mlups * 1.18)
        ax.legend()

        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "mlups_comparison.png"))
        plt.close(fig)

    print(f"Grafici generati in: {out_dir}/")


def main():
    targets = [
        ("results_sweep_single.csv", os.path.join(OUT_DIR, "single")),
        ("results_sweep_double.csv", os.path.join(OUT_DIR, "double")),
    ]
    found = [(c, d) for c, d in targets if os.path.exists(c)]
    if not found and os.path.exists(CSV_PATH):
        found = [(CSV_PATH, OUT_DIR)]
    if not found:
        raise FileNotFoundError("Nessun file CSV trovato (results_sweep_single.csv, results_sweep_double.csv o results_sweep.csv)")

    for csv_path, out_dir in found:
        plot_csv(csv_path, out_dir)


if __name__ == "__main__":
    main()
