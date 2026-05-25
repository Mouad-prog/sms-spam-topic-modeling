from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

DATA_PATH = Path("data/processed/sms_spam_clean.csv")
RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")

df = pd.read_csv(DATA_PATH)
comparison = pd.read_csv(RESULTS_DIR / "model_comparison.csv")

best_model_name = comparison.iloc[0]["model"]

with open(RESULTS_DIR / "best_model_name.txt", "w", encoding="utf-8") as f:
    f.write(str(best_model_name))

plt.figure(figsize=(8, 4))
plt.bar(comparison["model"], comparison["f1_spam"])
plt.title("Comparaison des modèles selon le F1-score spam")
plt.xlabel("Modèle")
plt.ylabel("F1-score spam")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "06_model_comparison_f1.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 4))
plt.bar(comparison["model"], comparison["accuracy"])
plt.title("Comparaison des modèles selon l'accuracy")
plt.xlabel("Modèle")
plt.ylabel("Accuracy")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "07_model_comparison_accuracy.png", dpi=300)
plt.close()

X = df["clean_text"]
y = df["label_num"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = Pipeline([
    ("vectorizer", CountVectorizer()),
    ("classifier", MultinomialNB())
])

model.fit(X_train, y_train)

vectorizer = model.named_steps["vectorizer"]
classifier = model.named_steps["classifier"]

features = np.array(vectorizer.get_feature_names_out())
log_prob = classifier.feature_log_prob_

spam_scores = log_prob[1] - log_prob[0]
ham_scores = log_prob[0] - log_prob[1]

top_spam_idx = np.argsort(spam_scores)[-20:][::-1]
top_ham_idx = np.argsort(ham_scores)[-20:][::-1]

spam_features = pd.DataFrame({
    "word": features[top_spam_idx],
    "score": spam_scores[top_spam_idx],
    "class": "spam"
})

ham_features = pd.DataFrame({
    "word": features[top_ham_idx],
    "score": ham_scores[top_ham_idx],
    "class": "ham"
})

features_df = pd.concat([spam_features, ham_features], ignore_index=True)
features_df.to_csv(RESULTS_DIR / "best_model_features.csv", index=False)

plt.figure(figsize=(8, 5))
plt.barh(spam_features["word"][::-1], spam_features["score"][::-1])
plt.title("Mots les plus discriminants pour la classe spam")
plt.xlabel("Score discriminant")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "08_top_spam_features_bow_nb.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
plt.barh(ham_features["word"][::-1], ham_features["score"][::-1])
plt.title("Mots les plus discriminants pour la classe ham")
plt.xlabel("Score discriminant")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "09_top_ham_features_bow_nb.png", dpi=300)
plt.close()
