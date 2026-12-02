import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Caricamento e pulizia dati
df = pd.read_csv("results_sweep.csv")

U0 = 0.1
df["D"] = 32
df["Re"] = (U0 * df["D"]) / df["svisc"]
df["grid_label"] = df["lx"].astype(str) + "x" + df["ly"].astype(str)

# Funzione helper per i grafici di stabilità temporale (iter_reached vs tau)
def plot_stability_panel(ax, lx, ly, title):
    sub = df[(df["lx"] == lx) & (df["ly"] == ly)].sort_values("tau", ascending=False)
    bgk = sub[sub["solver"] == "BGK"]
    mrt = sub[sub["solver"] == "MRT"]

    ax.plot(bgk["tau"], bgk["iter_reached"], "o-", color="#d62728", linewidth=2, markersize=7, label="BGK")
    ax.plot(mrt["tau"], mrt["iter_reached"], "s-", color="#1f77b4", linewidth=2, markersize=7, label="MRT")
    ax.axhline(20000, color="gray", linestyle=":", linewidth=1.5, label="Target completo (20000 iter)")

    ax.set_xlim(0.563, 0.499)
    ax.set_ylim(0, 21500)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel(r"Tempo di rilassamento $\tau$ (decrescente $\rightarrow$ $Re$ crescente)")
    ax.grid(True, linestyle="--", alpha=0.5)

# === GRAFICO 1A: Finestra di stabilità su 400x100 ===
fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
plot_stability_panel(ax, 400, 100, r"Finestra di stabilità temporale su griglia $400 \times 100$ ($D = 32$)")
ax.set_ylabel("Iterazioni completate prima della divergenza")
ax.legend(loc="lower left")
plt.tight_layout()
plt.savefig("survival_iterations_vs_tau.png")
plt.close(fig)

# === GRAFICO 1B: Finestra di stabilità su 800x200 ===
fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
plot_stability_panel(ax, 800, 200, r"Finestra di stabilità temporale su griglia $800 \times 200$ ($D = 32$, bloccaggio $16\%$)")
ax.set_ylabel("Iterazioni completate prima della divergenza")
ax.legend(loc="lower left")
plt.tight_layout()
plt.savefig("survival_iterations_vs_tau_800x200.png")
plt.close(fig)

# === GRAFICO 1C: Confronto affiancato 400x100 vs 800x200 ===
fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True, dpi=300)
plot_stability_panel(ax_l, 400, 100, r"Griglia $400 \times 100$ (bloccaggio $32\%$)")
plot_stability_panel(ax_r, 800, 200, r"Griglia $800 \times 200$ (bloccaggio $16\%$)")
ax_l.set_ylabel("Iterazioni completate")
ax_r.legend(loc="lower left")
plt.tight_layout()
plt.savefig("survival_comparison_400_vs_800.png")
plt.close(fig)

# === GRAFICO 2: Limite inferiore tau_min - 0.5 e Re_max vs Risoluzione ===
grids_order = ["200x50", "400x100", "800x200"]
x_pos = np.arange(len(grids_order))

fig, ax = plt.subplots(figsize=(8, 4.8), dpi=300)

for solver, color, marker, offset in [("BGK", "#d62728", "o", -0.06), ("MRT", "#1f77b4", "s", 0.06)]:
    y_vals = []
    re_labels = []
    valid_x = []
    for idx, g in enumerate(grids_order):
        stable = df[(df["grid_label"] == g) & (df["solver"] == solver) & (df["diverged"] == 0)]
        if not stable.empty:
            min_row = stable.loc[stable["tau"].idxmin()]
            valid_x.append(idx + offset)
            y_vals.append(min_row["tau"] - 0.5)
            re_labels.append(int(round(min_row["Re"])))

    ax.plot(valid_x, y_vals, marker=marker, linestyle="-", color=color, linewidth=2, markersize=8, label=solver)
    for x_i, y_i, re_i in zip(valid_x, y_vals, re_labels):
        va = "bottom" if solver == "BGK" else "top"
        dy = 1.15 if solver == "BGK" else 0.82
        ax.annotate(f"$Re_{{max}}={re_i}$", (x_i, y_i * dy), ha="center", va=va, fontsize=9, fontweight="bold", color=color)

ax.set_yscale("log")
ax.set_xticks(x_pos)
ax.set_xticklabels([r"$200 \times 50$" + "\n(bloccaggio 64%)", r"$400 \times 100$" + "\n(bloccaggio 32%)", r"$800 \times 200$" + "\n(bloccaggio 16%)"])
ax.set_ylim(5e-3, 6e-2)
ax.set_ylabel(r"$\tau_{\min} - 0.5 \propto \nu_{\min}$ (scala logaritmica)")
ax.set_title(r"Limite inferiore di stabilità completa ($20\,000$ iter) e $Re_{\max}$", fontsize=11, fontweight="bold")
ax.grid(True, which="both", linestyle="--", alpha=0.5)
ax.legend(loc="upper right")
plt.tight_layout()
plt.savefig("tau_min_vs_resolution.png")
plt.close(fig)

# === GRAFICO 3: Confronto Throughput MLUPS (media e deviazione standard) ===
fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
width = 0.35

bgk_means, bgk_stds = [], []
mrt_means, mrt_stds = [], []

for g in grids_order:
    b_sub = df[(df["grid_label"] == g) & (df["solver"] == "BGK")]["mlups"]
    m_sub = df[(df["grid_label"] == g) & (df["solver"] == "MRT")]["mlups"]
    bgk_means.append(b_sub.mean())
    bgk_stds.append(b_sub.std())
    mrt_means.append(m_sub.mean())
    mrt_stds.append(m_sub.std())

rects1 = ax.bar(x_pos - width/2, bgk_means, width, yerr=bgk_stds, capsize=4, color="#d62728", alpha=0.85, label="BGK")
rects2 = ax.bar(x_pos + width/2, mrt_means, width, yerr=mrt_stds, capsize=4, color="#1f77b4", alpha=0.85, label="MRT")

for r in rects1:
    h = r.get_height()
    ax.annotate(f"{h:.1f}", (r.get_x() + r.get_width()/2, h), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold")
for r in rects2:
    h = r.get_height()
    ax.annotate(f"{h:.1f}", (r.get_x() + r.get_width()/2, h), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold")

ax.set_xticks(x_pos)
ax.set_xticklabels([r"$200 \times 50$", r"$400 \times 100$", r"$800 \times 200$"])
ax.set_ylabel("Throughput medio (MLUPS)")
ax.set_title("Confronto prestazioni computazionali: BGK vs MRT", fontsize=11, fontweight="bold")
ax.set_ylim(0, max(bgk_means) * 1.2)
ax.grid(True, axis="y", linestyle="--", alpha=0.5)
ax.legend(loc="upper left")
plt.tight_layout()
plt.savefig("mlups_comparison.png")
plt.close(fig)

print("Tutti i 5 grafici sono stati generati con successo!")