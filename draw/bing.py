import matplotlib.pyplot as plt

# -----------------------------
# Data (from Table Q6)
# -----------------------------
labels = [
    "Decomposition",
    "Navigation",
    "Information Extraction",
    "Execution",
]

sizes = [7.8, 59.3, 21.9, 10.9]

# -----------------------------
# Style (paper + PPT safe)
# -----------------------------
plt.rcParams.update({
    "font.family": "serif",
    # "font.serif": ["Liberation Serif"],
    "font.size": 11,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

colors = [
    "#4C72B0",  # blue
    "#C44E52",  # red (navigation, highlight)
    "#55A868",  # green
    "#8172B2",  # purple
]

fig, ax = plt.subplots(figsize=(4.2, 4.2), dpi=200)

wedges, texts, autotexts = ax.pie(
    sizes,
    labels=labels,
    colors=colors,
    startangle=90,
    autopct="%.1f%%",
    wedgeprops=dict(edgecolor="black", linewidth=0.8),
    textprops=dict(color="black"),
)

# emphasize Navigation slice slightly
for i, w in enumerate(wedges):
    if labels[i] == "Navigation":
        w.set_linewidth(1.6)

ax.axis("equal")
ax.set_title("Failure Breakdown by Module", pad=10)

fig.tight_layout()
fig.savefig("failure_breakdown_pie.pdf", bbox_inches="tight")
fig.savefig("failure_breakdown_pie.png", bbox_inches="tight")
plt.show()
