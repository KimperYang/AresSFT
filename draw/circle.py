import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Data
# -----------------------------
labels = ["Massive\nMemory", "Long-term\nMemory", "Calculation", "Other"]
agentoccam = np.array([26.0, 23.7, 26.0, 42.9])
webdart    = np.array([33.6, 28.4, 35.0, 31.0])
delta      = webdart - agentoccam

# -----------------------------
# Radar setup
# -----------------------------
N = len(labels)
angles = np.linspace(0, 2*np.pi, N, endpoint=False)
angles = np.concatenate([angles, angles[:1]])  # close loop

def close(vals):
    return np.concatenate([vals, vals[:1]])

a = close(agentoccam)
w = close(webdart)

# -----------------------------
# Style (paper-ish)
# -----------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlepad": 10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig = plt.figure(figsize=(5.6, 4.4), dpi=200)
ax = plt.subplot(111, polar=True)

# Put first axis at top, clockwise
ax.set_theta_offset(np.pi / 2)
ax.set_theta_direction(-1)

# -----------------------------
# Scale: 0-50 (as you requested)
# -----------------------------
rmax = 50
ax.set_ylim(0, rmax)
ax.set_yticks([10, 20, 30, 40, 50])
# ax.set_yticklabels(["10", "20", "30", "40", "50"])
ax.tick_params(axis='y', pad=6)

# Category labels
ax.set_xticks(angles[:-1])
ax.set_xticklabels(labels, fontsize=8)
ax.tick_params(axis='x', pad=12)  # push labels outward to avoid overlap

# Grid style
ax.grid(True, linestyle="--", linewidth=0.8, alpha=0.55)

# -----------------------------
# Plot two curves (blue/red)
# -----------------------------
blue = "#1f77b4"
red  = "#d62728"

ax.plot(angles, a, color=blue, linewidth=2.2, marker="o", markersize=5, label="AgentOccam")
ax.fill(angles, a, color=blue, alpha=0.10)

ax.plot(angles, w, color=red, linewidth=2.2, marker="s", markersize=5, label="WebDART (ours)")
ax.fill(angles, w, color=red, alpha=0.08)

# -----------------------------
# Annotate: show WebDART absolute + delta once per axis
# Place text slightly outside the max of the two methods for that axis
# -----------------------------
# for ang, base, ours, d in zip(angles[:-1], agentoccam, webdart, delta):
#     rr = min(max(base, ours) + 3.0, rmax - 0.5)  # keep inside plot boundary
#     # format delta with sign
#     ax.text(ang, rr, f"{ours:.1f} ({d:+.1f})",
#             ha="center", va="center", fontsize=10,
#             bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.85))

# Title + legend (avoid overlap)
# ax.set_title("Performance by Task Category (Radar)", fontsize=13, y=1.10)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2, frameon=False)

fig.tight_layout()
fig.savefig("agentoccam_vs_webdart_radar.pdf", bbox_inches="tight")
fig.savefig("agentoccam_vs_webdart_radar.png", bbox_inches="tight")
plt.show()
