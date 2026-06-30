from pathlib import Path

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


RESULTS_DIR = Path("results")


def vectorize_texts(cleaned_texts):
    """Convert cleaned complaint texts into numerical matrices."""

    print("Creating CountVectorizer matrix...")
    count_vectorizer = CountVectorizer(
        max_features=1000,
        min_df=5,
        max_df=0.90
    )

    count_matrix = count_vectorizer.fit_transform(cleaned_texts)

    print("Creating TF-IDF matrix...")
    tfidf_vectorizer = TfidfVectorizer(
        max_features=1000,
        min_df=5,
        max_df=0.90
    )

    tfidf_matrix = tfidf_vectorizer.fit_transform(cleaned_texts)

    save_vectorizer_comparison(
        count_matrix,
        tfidf_matrix
    )

    return {
        "count_vectorizer": count_vectorizer,
        "tfidf_vectorizer": tfidf_vectorizer,
        "count_matrix": count_matrix,
        "tfidf_matrix": tfidf_matrix
    }


def save_vectorizer_comparison(count_matrix, tfidf_matrix):
    """Save a short comparison of the two vectorization methods."""

    RESULTS_DIR.mkdir(exist_ok=True)

    comparison_text = f"""
Vectorization Comparison

CountVectorizer:
- Matrix shape: {count_matrix.shape}
- Represents texts using raw word frequencies.
- Useful for LDA topic modeling.

TF-IDF:
- Matrix shape: {tfidf_matrix.shape}
- Gives higher weight to more distinctive words.
- Useful for NMF topic modeling.

Brief Comparison:
CountVectorizer is simple and counts how often words occur in the complaint texts.
TF-IDF is more selective because it reduces the importance of very common words and
highlights more meaningful complaint-related terms.
"""

    output_file = RESULTS_DIR / "vectorizer_comparison.txt"

    with open(output_file, "w", encoding="utf-8") as file:
        file.write(comparison_text)

    print(f"Vectorizer comparison saved to: {output_file}")