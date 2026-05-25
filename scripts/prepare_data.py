from pathlib import Path
import zipfile
import urllib.request
import pandas as pd

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

ZIP_FILE = RAW_DIR / "sms_spam_collection.zip"
RAW_FILE = RAW_DIR / "SMSSpamCollection"
OUTPUT_FILE = PROCESSED_DIR / "sms_spam_dataset.csv"

URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"

if not RAW_FILE.exists():
    if not ZIP_FILE.exists():
        urllib.request.urlretrieve(URL, ZIP_FILE)

    with zipfile.ZipFile(ZIP_FILE, "r") as zip_ref:
        zip_ref.extractall(RAW_DIR)

df = pd.read_csv(
    RAW_FILE,
    sep="\t",
    header=None,
    names=["label", "text"],
    encoding="utf-8"
)

df = df.dropna(subset=["label", "text"])
df = df.drop_duplicates()

df["label_num"] = df["label"].map({"ham": 0, "spam": 1})
df["text_length"] = df["text"].str.len()
df["word_count"] = df["text"].str.split().str.len()

df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

print("Dataset prepared successfully")
print("Output:", OUTPUT_FILE)
print("Shape:", df.shape)
print(df["label"].value_counts())
