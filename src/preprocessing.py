import re
from pathlib import Path

import pandas as pd



DATA_PATH = Path("data/rows.csv")
RESULTS_DIR = Path("results")
TEXT_COLUMN = "Consumer complaint narrative"
SAMPLE_SIZE = 10000
RANDOM_STATE = 42


def load_dataset():
    """Load the complaint dataset and remove rows without complaint text."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH, low_memory=False)

    if TEXT_COLUMN not in df.columns:
        raise ValueError(f"Column '{TEXT_COLUMN}' was not found.")

    df = df.dropna(subset=[TEXT_COLUMN])
    df = df[df[TEXT_COLUMN].astype(str).str.strip() != ""]

    return df


def build_stopwords():
    """Create English stopword list with extra complaint-related words."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    custom_stopwords = {
        "would", "could", "also", "one", "get", "got",
        "said", "told", "asked", "please", "consumer",
        "complaint", "company", "time", "day", "month",
        "year"
    }

    return set(ENGLISH_STOP_WORDS).union(custom_stopwords)


def clean_text(text, stop_words):
    """Clean a single complaint text."""
    text = str(text).lower()

    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"xx+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    words = text.split()
    words = [
        word for word in words
        if word not in stop_words and len(word) > 2
    ]

    return " ".join(words)


def preprocess_dataset():
    """Load, sample, clean, and save complaint texts."""
    RESULTS_DIR.mkdir(exist_ok=True)

    print("Loading dataset...")
    df = load_dataset()

    print(f"Valid complaint records: {len(df)}")

    if len(df) > SAMPLE_SIZE:
        df = df.sample(n=SAMPLE_SIZE, random_state=RANDOM_STATE)

    print(f"Records used for analysis: {len(df)}")

    stop_words = build_stopwords()

    print("Cleaning complaint texts...")
    df["cleaned_text"] = df[TEXT_COLUMN].apply(
        lambda text: clean_text(text, stop_words)
    )

    df = df[df["cleaned_text"].str.strip() != ""]

    output_file = RESULTS_DIR / "cleaned_data.csv"
    df[[TEXT_COLUMN, "cleaned_text"]].to_csv(output_file, index=False)

    print(f"Cleaned data saved to: {output_file}")

    return df["cleaned_text"]
