#!/usr/bin/env python3
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

CSV_PATH = "results_sweep.csv"
OUT_DIR = "plots"


def main():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"File non trovato: {CSV_PATH}")

    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(CSV_PATH)

    # Normalizza tipi numerici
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

        for solver, color, marker, label in [
            ("BGK", "#d62728", "o", "BGK"),
            ("MRT", "#1f77b4", "s", "MRT"),
        ]:
            s_df = sub[sub["solver"] == solver].sort_values("tau", ascending=False)
            if s_df.empty:
                continue

            # Linea continua su tutti i punti dello sweep
            ax.plot(
                s_df["tau"],
                s_df["iter_reached"],
                color=color,
                linewidth=1.6,
                alpha=0.85,
                label=label,
            )

            # Punti stabili (diverged == 0): marker pieno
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

            # Punti divergenti (diverged == 1): marker vuoto (bordo colorato, interno bianco)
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
        # Inverti asse x così tau decresce (Re cresce) da sinistra verso destra
        ax.invert_xaxis()
        ax.set_xlabel(r"Tempo di rilassamento $\tau$ (decrescente $\rightarrow$ $Re$ crescente)")
        ax.set_ylabel("Iterazioni completate")
        ax.set_title(f"Stabilità numerica vs $\\tau$ — Griglia {g}")
        ax.set_ylim(0, itfin * 1.08)
        ax.legend(loc="lower left")

        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"survival_iterations_vs_tau_{g}.png"))
        plt.close(fig)

    # =========================================================================
    # 2. GRAFICO SOGLIA DI STABILITÀ CONTINUA (tau_min e Re_max vs Risoluzione)
    # =========================================================================
    summary_rows = []
    for g in grids:
        sub = df[df["grid_label"] == g]
        for solver in ["BGK", "MRT"]:
            s_df = sub[sub["solver"] == solver].sort_values("tau", ascending=False)
            # Regione di stabilità continua: prendi i punti consecutivi con diverged == 0
            # partendo dal tau più alto (viscosità maggiore) fino alla prima rottura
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

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(len(grids))
    width = 0.35

    bgk_re = [
        sum_df[(sum_df["grid"] == g) & (sum_df["solver"] == "BGK")]["re_max"].values[0]
        for g in grids
    ]
    mrt_re = [
        sum_df[(sum_df["grid"] == g) & (sum_df["solver"] == "MRT")]["re_max"].values[0]
        for g in grids
    ]

    rects1 = ax.bar(x - width / 2, bgk_re, width, label="BGK", color="#d62728", alpha=0.88)
    rects2 = ax.bar(x + width / 2, mrt_re, width, label="MRT", color="#1f77b4", alpha=0.88)

    for rect in rects1:
        h = rect.get_height()
        label_txt = f"{h:.0f}" if h > 0 else "Instabile"
        ax.annotate(
            label_txt,
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.5,
        )

    for rect in rects2:
        h = rect.get_height()
        label_txt = f"{h:.0f}" if h > 0 else "Instabile"
        ax.annotate(
            label_txt,
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(grids)
    ax.set_xlabel("Risoluzione griglia ($L_x \\times L_y$)")
    ax.set_ylabel(r"$Re_{\max}$ (stabilità continua)")
    ax.set_title(r"Numero di Reynolds massimo stabile ($Re_{\max}$) per risoluzione")
    ax.set_ylim(0, max(max(bgk_re), max(mrt_re), 100) * 1.18)
    ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "re_max_vs_resolution.png"))
    plt.close(fig)

    # =========================================================================
    # 3. CONFRONTO THROUGHPUT PURO (MLUPS) TRA BGK E MRT PER GRIGLIA
    # =========================================================================
    mlups_col = "mlups_valid" if "mlups_valid" in df.columns else "mlups"

    valid_grids = []
    bgk_means, bgk_stds = [], []
    mrt_means, mrt_stds = [], []

    for g in grids:
        b_sub = df[(df["grid_label"] == g) & (df["solver"] == "BGK")][mlups_col].dropna()
        m_sub = df[(df["grid_label"] == g) & (df["solver"] == "MRT")][mlups_col].dropna()

        # Salta le griglie dove nessuna run ha raggiunto il regime completo (es. 200x50)
        if len(b_sub) == 0 and len(m_sub) == 0:
            continue

        valid_grids.append(g)
        bgk_means.append(b_sub.mean() if len(b_sub) > 0 else 0.0)
        bgk_stds.append(b_sub.std(ddof=1) if len(b_sub) > 1 else 0.0)
        mrt_means.append(m_sub.mean() if len(m_sub) > 0 else 0.0)
        mrt_stds.append(m_sub.std(ddof=1) if len(m_sub) > 1 else 0.0)

    if valid_grids:
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        x_m = np.arange(len(valid_grids))
        width = 0.35

        r1 = ax.bar(
            x_m - width / 2,
            bgk_means,
            width,
            yerr=bgk_stds,
            capsize=4,
            label="BGK (a regime)",
            color="#d62728",
            alpha=0.88,
        )
        r2 = ax.bar(
            x_m + width / 2,
            mrt_means,
            width,
            yerr=mrt_stds,
            capsize=4,
            label="MRT (a regime)",
            color="#1f77b4",
            alpha=0.88,
        )

        for rect, std in zip(r1, bgk_stds):
            h = rect.get_height()
            if h > 0:
                ax.annotate(
                    f"{h:.1f}",
                    xy=(rect.get_x() + rect.get_width() / 2, h + std),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=9.5,
                )

        for rect, std in zip(r2, mrt_stds):
            h = rect.get_height()
            if h > 0:
                ax.annotate(
                    f"{h:.1f}",
                    xy=(rect.get_x() + rect.get_width() / 2, h + std),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=9.5,
                )

        ax.set_xticks(x_m)
        ax.set_xticklabels(valid_grids)
        ax.set_xlabel("Risoluzione griglia ($L_x \\times L_y$)")
        ax.set_ylabel("Throughput medio [MLUPS]")
        ax.set_title("Confronto prestazioni pure (MLUPS) su run convergenti")
        top_val = max(
            [m + s for m, s in zip(bgk_means, bgk_stds)]
            + [m + s for m, s in zip(mrt_means, mrt_stds)]
        )
        ax.set_ylim(0, top_val * 1.18)
        ax.legend()

        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "mlups_comparison.png"))
        plt.close(fig)

    print(f"Grafici generati con successo nella cartella '{OUT_DIR}/':")
    for fname in sorted(os.listdir(OUT_DIR)):
        print(" -", fname)


if __name__ == "__main__":
    main()
