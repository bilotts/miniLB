import pandas as pd
import matplotlib.pyplot as plt

# Carica i risultati generati da run_sweep.sh
df = pd.read_csv("results_sweep.csv")

# ==============================================================================
# GRAFICO 1: Limite inferiore di stabilità (tau_min - 0.5) vs Risoluzione (D)
# ==============================================================================
stable = df[df["diverged"] == 0]

if stable.empty:
    raise RuntimeError(
        "Nessuna simulazione stabile trovata nel CSV (diverged == 0).")

tau_min_df = (
    stable.groupby(["solver", "D", "lx", "ly"])
    .agg(
        tau_min=("tau", "min"),
        Re_max=("Re", "max"),
        avg_mlups=("mlups", "mean"),
    )
    .reset_index()
)

fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=300)

for solver, marker, color in [("BGK", "o", "#d62728"), ("MRT", "s", "#1f77b4")]:
    sub = tau_min_df[tau_min_df["solver"] == solver].sort_values("D")
    if sub.empty:
        continue

    ax.plot(
        sub["D"],
        sub["tau_min"] - 0.5,
        marker=marker,
        linewidth=2.2,
        markersize=8,
        color=color,
        label=f"{solver} ($\\tau_{{\\min}} - 0.5$)",
    )

    for _, row in sub.iterrows():
        ax.annotate(
            f"Re={int(row['Re_max'])}",
            (row["D"], row["tau_min"] - 0.5),
            textcoords="offset points",
            xytext=(0, 9 if solver == "BGK" else -15),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color=color,
        )

ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xticks(sorted(df["D"].unique()))
ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
ax.set_xlabel(
    "Risoluzione cilindro $D$ [nodi] (Griglie: 200x50, 400x100, 800x200)")
ax.set_ylabel("Distanza dal limite inviscido ($\\tau_{\\min} - 0.5$)")
ax.set_title(
    "Limite inferiore di stabilità numerica: BGK vs MRT ($Ma = 0.173$)")
ax.grid(True, which="both", linestyle="--", alpha=0.4)
ax.legend(frameon=True)
plt.tight_layout()
plt.savefig("tau_min_vs_resolution.png")
plt.close()

# ==============================================================================
# GRAFICO 2: Iterazioni completate prima della divergenza vs tau (griglia 400x100)
# ==============================================================================
med = df[(df["lx"] == 400) & (df["ly"] == 100)].sort_values("tau")
target_it = int(df["itfin"].max())

fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=300)

for solver, marker, color in [("BGK", "o", "#d62728"), ("MRT", "s", "#1f77b4")]:
    sub = med[med["solver"] == solver]
    if sub.empty:
        continue

    ax.plot(
        sub["tau"],
        sub["iter_reached"],
        marker=marker,
        linewidth=2.2,
        markersize=7,
        color=color,
        label=solver,
    )

ax.axhline(target_it, color="gray", linestyle=":", linewidth=1.5,
           label=f"Target completo ({target_it} iter)")
ax.set_xlabel("Tempo di rilassamento $\\tau$")
ax.set_ylabel("Iterazioni completate prima della divergenza")
ax.set_title("Finestra di stabilità temporale su griglia $400 \\times 100$")
ax.grid(True, linestyle="--", alpha=0.4)
ax.legend(frameon=True)
plt.tight_layout()
plt.gca().invert_xaxis()
plt.savefig("survival_iterations_vs_tau.png")
plt.close()

# ==============================================================================
# TABELLA LATEX PRONTA PER IL REPORT
# ==============================================================================
print("\n=== TABELLA LATEX GENERATA ===\n")
print(r"\begin{table}[h]")
print(r"\centering")
print(rf"\caption{{Confronto quantitativo di stabilità ($\tau_{{\min}}$, $Re_{{\max}}$ su {target_it} iterazioni) e prestazioni (MLUPS) tra BGK e MRT al variare della risoluzione.}}")
print(r"\begin{tabular}{lccccccc}")
print(r"\hline")
print(
    r"Griglia ($L_x \times L_y$) & $D$ & $\tau_{\min}^{\text{BGK}}$ & $Re_{\max}^{\text{BGK}}$ & $\tau_{\min}^{\text{MRT}}$ & $Re_{\max}^{\text{MRT}}$ & $\text{MLUPS}_{\text{BGK}}$ & $\text{MLUPS}_{\text{MRT}}$ \\")
print(r"\hline")

for (lx, ly, D), grp in tau_min_df.groupby(["lx", "ly", "D"]):
    bgk_sub = grp[grp["solver"] == "BGK"]
    mrt_sub = grp[grp["solver"] == "MRT"]

    bgk_tau = f"{bgk_sub.iloc[0]['tau_min']:.4f}" if not bgk_sub.empty else "--"
    bgk_re = f"{int(bgk_sub.iloc[0]['Re_max'])}" if not bgk_sub.empty else "--"
    bgk_mlups = f"{bgk_sub.iloc[0]['avg_mlups']:.1f}" if not bgk_sub.empty else "--"

    mrt_tau = f"{mrt_sub.iloc[0]['tau_min']:.4f}" if not mrt_sub.empty else "--"
    mrt_re = f"{int(mrt_sub.iloc[0]['Re_max'])}" if not mrt_sub.empty else "--"
    mrt_mlups = f"{mrt_sub.iloc[0]['avg_mlups']:.1f}" if not mrt_sub.empty else "--"

    print(
        f"${lx} \\times {ly}$ & {D} & "
        f"{bgk_tau} & {bgk_re} & "
        f"{mrt_tau} & {mrt_re} & "
        f"{bgk_mlups} & {mrt_mlups} \\\\"
    )

print(r"\hline")
print(r"\end{tabular}")
print(r"\end{table}")
print("\nGrafici salvati: tau_min_vs_resolution.png, survival_iterations_vs_tau.png")
