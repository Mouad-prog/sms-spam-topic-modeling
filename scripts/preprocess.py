from pathlib import Path
import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

INPUT_FILE = Path("data/processed/sms_spam_dataset.csv")
OUTPUT_FILE = Path("data/processed/sms_spam_clean.csv")

nltk.download("stopwords", quiet=True)

stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    tokens = [word for word in tokens if word not in stop_words and len(word) > 2]
    tokens = [stemmer.stem(word) for word in tokens]
    return " ".join(tokens)

df = pd.read_csv(INPUT_FILE)
df["clean_text"] = df["text"].apply(clean_text)
df = df[df["clean_text"].str.len() > 0]

df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")
