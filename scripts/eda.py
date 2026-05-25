from pathlib import Path
from collections import Counter
import re

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

DATA_PATH = Path("data/processed/sms_spam_dataset.csv")
FIG_DIR = Path("figures")
RESULTS_DIR = Path("results")

FIG_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

summary = {
    "n_documents": len(df),
    "n_ham": int((df["label"] == "ham").sum()),
    "n_spam": int((df["label"] == "spam").sum()),
    "missing_values": int(df[["label", "text"]].isna().sum().sum()),
    "duplicates": int(df.duplicated(subset=["text"]).sum()),
    "avg_text_length": round(df["text_length"].mean(), 2),
    "avg_word_count": round(df["word_count"].mean(), 2),
}

pd.DataFrame([summary]).to_csv(RESULTS_DIR / "eda_summary.csv", index=False)

plt.figure(figsize=(6, 4))
df["label"].value_counts().plot(kind="bar")
plt.title("Distribution des classes")
plt.xlabel("Classe")
plt.ylabel("Nombre de messages")
plt.tight_layout()
plt.savefig(FIG_DIR / "01_class_distribution.png", dpi=300)
plt.close()

plt.figure(figsize=(7, 4))
for label in ["ham", "spam"]:
    df.loc[df["label"] == label, "text_length"].plot(kind="hist", alpha=0.5, bins=40, label=label)
plt.title("Distribution de la longueur des SMS")
plt.xlabel("Nombre de caracteres")
plt.ylabel("Frequence")
plt.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "02_text_length_distribution.png", dpi=300)
plt.close()

plt.figure(figsize=(7, 4))
for label in ["ham", "spam"]:
    df.loc[df["label"] == label, "word_count"].plot(kind="hist", alpha=0.5, bins=30, label=label)
plt.title("Distribution du nombre de mots")
plt.xlabel("Nombre de mots")
plt.ylabel("Frequence")
plt.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "03_word_count_distribution.png", dpi=300)
plt.close()

def tokenize(text):
    text = str(text).lower()
    tokens = re.findall(r"[a-z]+", text)
    return [t for t in tokens if t not in ENGLISH_STOP_WORDS and len(t) > 2]

def top_words(texts, n=20):
    counter = Counter()
    for text in texts:
        counter.update(tokenize(text))
    return pd.DataFrame(counter.most_common(n), columns=["word", "count"])

ham_words = top_words(df.loc[df["label"] == "ham", "text"])
spam_words = top_words(df.loc[df["label"] == "spam", "text"])

ham_words.to_csv(RESULTS_DIR / "top_words_ham.csv", index=False)
spam_words.to_csv(RESULTS_DIR / "top_words_spam.csv", index=False)

plt.figure(figsize=(8, 5))
plt.barh(ham_words["word"][::-1], ham_words["count"][::-1])
plt.title("Mots les plus frequents - Ham")
plt.xlabel("Frequence")
plt.tight_layout()
plt.savefig(FIG_DIR / "04_top_words_ham.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
plt.barh(spam_words["word"][::-1], spam_words["count"][::-1])
plt.title("Mots les plus frequents - Spam")
plt.xlabel("Frequence")
plt.tight_layout()
plt.savefig(FIG_DIR / "05_top_words_spam.png", dpi=300)
plt.close()
