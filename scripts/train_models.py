from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

DATA_PATH = Path("data/processed/sms_spam_clean.csv")
RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")

RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)

X = df["clean_text"]
y = df["label_num"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

models = {
    "bow_nb": Pipeline([
        ("vectorizer", CountVectorizer()),
        ("classifier", MultinomialNB())
    ]),
    "bow_logreg": Pipeline([
        ("vectorizer", CountVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ]),
    "bow_svm": Pipeline([
        ("vectorizer", CountVectorizer()),
        ("classifier", LinearSVC(class_weight="balanced"))
    ]),
    "tfidf_nb": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("classifier", MultinomialNB())
    ]),
    "tfidf_logreg": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ]),
    "tfidf_svm": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("classifier", LinearSVC(class_weight="balanced"))
    ]),
}

rows = []

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    rows.append({
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_spam": precision_score(y_test, y_pred, pos_label=1),
        "recall_spam": recall_score(y_test, y_pred, pos_label=1),
        "f1_spam": f1_score(y_test, y_pred, pos_label=1),
    })

    report = classification_report(
        y_test,
        y_pred,
        target_names=["ham", "spam"]
    )

    with open(RESULTS_DIR / f"classification_report_{name}.txt", "w", encoding="utf-8") as f:
        f.write(report)

    disp = ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        display_labels=["ham", "spam"],
        cmap=None
    )

    disp.ax_.set_title(f"Matrice de confusion - {name}")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"confusion_matrix_{name}.png", dpi=300)
    plt.close()

results = pd.DataFrame(rows)
results = results.sort_values(by="f1_spam", ascending=False)
results.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
