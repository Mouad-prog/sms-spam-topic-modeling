from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

FIGURES_DIR = Path("figures")
RESULTS_DIR = Path("results")

FIGURES_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

topics = pd.DataFrame([
    {
        "topic": 1,
        "keywords": "stop, text, msg, reply, chat, service",
        "interpretation": "Desabonnement et services SMS"
    },
    {
        "topic": 2,
        "keywords": "prize, collect, urgent, cash, claim, holiday",
        "interpretation": "Gains et recompenses"
    },
    {
        "topic": 3,
        "keywords": "free, txt, tone, nokia, mobile, win",
        "interpretation": "Offres mobiles et sonneries"
    },
    {
        "topic": 4,
        "keywords": "claim, award, guarantee, contact, draw",
        "interpretation": "Reclamation de prix"
    },
])

topics.to_csv(RESULTS_DIR / "topic_interpretation.csv", index=False)

steps = [
    "SMS bruts",
    "Compréhension\ndu corpus",
    "Prétraitement\nnettoyage, stopwords,\nstemming",
    "Représentation\nBoW / TF-IDF",
    "Classification\nNB, LR, SVM",
    "Évaluation\nAccuracy, Recall,\nF1-score",
    "Topic Modeling\nLDA sur les spams",
    "Interprétation\net visualisation"
]

fig, ax = plt.subplots(figsize=(16, 5))
ax.set_xlim(0, 16)
ax.set_ylim(0, 5)
ax.axis("off")

box_width = 1.55
box_height = 1.2
y = 2

for i, step in enumerate(steps):
    x = 0.4 + i * 1.9

    box = FancyBboxPatch(
        (x, y),
        box_width,
        box_height,
        boxstyle="round,pad=0.08",
        linewidth=1.5,
        facecolor="white",
        edgecolor="black"
    )

    ax.add_patch(box)
    ax.text(
        x + box_width / 2,
        y + box_height / 2,
        step,
        ha="center",
        va="center",
        fontsize=10
    )

    if i < len(steps) - 1:
        arrow = FancyArrowPatch(
            (x + box_width, y + box_height / 2),
            (x + 1.9, y + box_height / 2),
            arrowstyle="->",
            mutation_scale=15,
            linewidth=1.5
        )
        ax.add_patch(arrow)

ax.set_title("Architecture globale du projet Text Mining", fontsize=16, pad=20)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "15_project_architecture.png", dpi=300)
plt.close()
