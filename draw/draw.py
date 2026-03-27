import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Data
# -----------------------------
domains = ["Shopping", "Reddit", "Admin", "GitLab"]

webweaver_acc  = np.array([18.8, 19.8, 12.9,  9.4])
dynamic_acc    = np.array([26.5, 20.9, 13.6, 11.1])

webweaver_step = np.array([32.9, 25.1, 16.7, 23.3])
dynamic_step   = np.array([18.2, 21.1, 17.7, 21.2])

delta_acc  = dynamic_acc  - webweaver_acc
delta_step = dynamic_step - webweaver_step

# -----------------------------
# Style
# -----------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

x = np.arange(len(domains))
w = 0.36

fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), dpi=200)

# ==================================================
# (1) Accuracy
# ==================================================
ax = axes[0]

b1 = ax.bar(x - w/2, webweaver_acc, width=w,
            label="WebDART", edgecolor="black", linewidth=0.8)
b2 = ax.bar(x + w/2, dynamic_acc, width=w,
            label="+ Dynamic Re-planning", edgecolor="black",
            linewidth=0.8, hatch="///")

ax.set_title("Accuracy (↑)")
ax.set_xticks(x, domains)
ax.set_ylabel("Accuracy")
ax.grid(axis="y", linestyle="--", alpha=0.6)
ax.set_axisbelow(True)

# ---- absolute values on each bar ----
for bars in [b1, b2]:
    for rect in bars:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width()/2, h,
                f"{h:.1f}", ha="center", va="bottom", fontsize=9)

# ---- delta per group ----
# for i, d in enumerate(delta_acc):
#     y = max(webweaver_acc[i], dynamic_acc[i]) + 1.2
#     ax.text(x[i], y, f"+{d:.1f}",
#             ha="center", va="bottom", fontsize=10, fontweight="bold")

# ==================================================
# (2) Avg Steps
# ==================================================
ax = axes[1]

b1s = ax.bar(x - w/2, webweaver_step, width=w,
             label="WebDART", edgecolor="black", linewidth=0.8)
b2s = ax.bar(x + w/2, dynamic_step, width=w,
             label="+ Dynamic Re-planning", edgecolor="black",
             linewidth=0.8, hatch="///")

ax.set_title("Avg. Navigation Steps (↓)")
ax.set_xticks(x, domains)
ax.set_ylabel("Avg. Steps")
ax.grid(axis="y", linestyle="--", alpha=0.6)
ax.set_axisbelow(True)

# ---- absolute values on each bar ----
for bars in [b1s, b2s]:
    for rect in bars:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width()/2, h,
                f"{h:.1f}", ha="center", va="bottom", fontsize=9)

# ---- delta per group (negative = improvement) ----
# for i, d in enumerate(delta_step):
#     y = max(webweaver_step[i], dynamic_step[i]) + 2.2
#     ax.text(x[i], y, f"{d:+.1f}",
#             ha="center", va="bottom", fontsize=5, fontweight="bold")

# -----------------------------
# Legend & layout
# -----------------------------
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center",
           ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.10))

for ax in axes:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

fig.tight_layout(pad=0.8)
fig.savefig("webchorearena_efficiency.pdf", bbox_inches="tight")
fig.savefig("webchorearena_efficiency.png", bbox_inches="tight")
plt.show()
