# SMS Spam Detection and Topic Modeling

This repository contains a Text Mining project for automatic SMS spam detection and topic extraction.

The objective is to classify SMS messages as spam or ham, then analyze the main topics appearing in spam messages.

## Project overview

The project follows a complete Text Mining pipeline:

1. Load the SMS Spam Collection dataset
2. Explore the dataset
3. Preprocess SMS messages
4. Represent text using Bag of Words and TF-IDF
5. Train classification models
6. Evaluate model performance
7. Interpret the best model
8. Apply topic modeling on spam messages

The dataset and generated outputs are not stored in the repository. They are created locally by running the scripts.

## Dataset

The project uses the SMS Spam Collection dataset.

Each message is labeled as:

- ham: legitimate SMS
- spam: unwanted or promotional SMS

The dataset is downloaded automatically by running:

python scripts/prepare_data.py

## Text preprocessing

The preprocessing step includes:

- lowercasing
- URL removal
- punctuation and digit removal
- tokenization
- stopwords removal
- stemming with PorterStemmer

## Text representation

The project uses classical Text Mining representations:

- Bag of Words
- TF-IDF
- n-grams

## Models

The classification models compared are:

- Naive Bayes
- Logistic Regression
- Linear SVM

## Topic modeling

Latent Dirichlet Allocation is applied to spam messages to identify the main spam themes.

The extracted topics include themes related to prizes, rewards, free mobile offers, SMS services, and promotional claims.

## Main result

The best classification model obtained was Bag of Words + Naive Bayes.

Accuracy: 98.45%
Spam Precision: 93.85%
Spam Recall: 93.85%
Spam F1-score: 93.85%

## Repository structure

```text
sms-spam-topic-modeling/
├── scripts/
│   ├── prepare_data.py
│   ├── eda.py
│   ├── preprocess.py
│   ├── train_models.py
│   ├── interpret_model.py
│   ├── topic_modeling.py
│   └── project_architecture.py
├── requirements.txt
├── README.md
└── .gitignore
```

## How to run

Install dependencies:

pip install -r requirements.txt

Run the full pipeline step by step:

python scripts/prepare_data.py
python scripts/eda.py
python scripts/preprocess.py
python scripts/train_models.py
python scripts/interpret_model.py
python scripts/topic_modeling.py
python scripts/project_architecture.py

## Generated files

The following folders are generated locally and ignored by Git:

- data/
- figures/
- results/
- reports/
- models/
- notebooks/

This keeps the GitHub repository lightweight and focused on the source code.
