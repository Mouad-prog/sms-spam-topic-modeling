from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

DATA_PATH = Path("data/processed/sms_spam_clean.csv")
RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")

RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)
spam_df = df[df["label"] == "spam"].copy()

vectorizer = CountVectorizer(
    max_df=0.90,
    min_df=3,
    stop_words="english"
)

X = vectorizer.fit_transform(spam_df["clean_text"])

n_topics = 4

lda = LatentDirichletAllocation(
    n_components=n_topics,
    random_state=42,
    learning_method="batch",
    max_iter=20
)

topic_matrix = lda.fit_transform(X)
feature_names = vectorizer.get_feature_names_out()

topic_rows = []

for topic_id, topic in enumerate(lda.components_):
    top_indices = topic.argsort()[-15:][::-1]
    for rank, idx in enumerate(top_indices, start=1):
        topic_rows.append({
            "topic": topic_id + 1,
            "rank": rank,
            "word": feature_names[idx],
            "weight": topic[idx]
        })

topics_df = pd.DataFrame(topic_rows)
topics_df.to_csv(RESULTS_DIR / "lda_topics_spam.csv", index=False)

spam_df["topic"] = topic_matrix.argmax(axis=1) + 1
spam_df.to_csv(RESULTS_DIR / "spam_with_topics.csv", index=False)

topic_counts = spam_df["topic"].value_counts().sort_index()

plt.figure(figsize=(6, 4))
plt.bar(topic_counts.index.astype(str), topic_counts.values)
plt.title("Distribution des topics dans les SMS spam")
plt.xlabel("Topic")
plt.ylabel("Nombre de SMS")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "10_lda_topic_distribution_spam.png", dpi=300)
plt.close()

for topic_id in range(1, n_topics + 1):
    data = topics_df[topics_df["topic"] == topic_id].head(10)

    plt.figure(figsize=(8, 5))
    plt.barh(data["word"][::-1], data["weight"][::-1])
    plt.title(f"Mots principaux du topic {topic_id}")
    plt.xlabel("Poids LDA")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{10 + topic_id}_lda_top_words_topic_{topic_id}.png", dpi=300)
    plt.close()
