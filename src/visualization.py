from pathlib import Path

import matplotlib.pyplot as plt
from wordcloud import WordCloud


RESULTS_DIR = Path("results")


def create_visualizations(cleaned_texts):
    """Create visual outputs from the cleaned complaint texts."""

    RESULTS_DIR.mkdir(exist_ok=True)

    print("Creating word cloud...")
    create_wordcloud(cleaned_texts)

    print("Creating top words bar chart...")
    create_top_words_chart(cleaned_texts)


def create_wordcloud(cleaned_texts):
    """Generate and save a word cloud."""

    combined_text = " ".join(cleaned_texts)

    wordcloud = WordCloud(
        width=1000,
        height=600,
        background_color="white",
        max_words=100
    ).generate(combined_text)

    plt.figure(figsize=(12, 7))
    plt.imshow(wordcloud, interpolation="bilinear")
    plt.axis("off")
    plt.title("Word Cloud of Complaint Texts")

    output_file = RESULTS_DIR / "wordcloud.png"
    plt.savefig(output_file, bbox_inches="tight")
    plt.close()

    print(f"Word cloud saved to: {output_file}")


def create_top_words_chart(cleaned_texts):
    """Create and save a bar chart of the most frequent words."""

    word_frequencies = {}

    for text in cleaned_texts:
        for word in text.split():
            word_frequencies[word] = word_frequencies.get(word, 0) + 1

    top_words = sorted(
        word_frequencies.items(),
        key=lambda item: item[1],
        reverse=True
    )[:20]

    words = [item[0] for item in top_words]
    frequencies = [item[1] for item in top_words]

    plt.figure(figsize=(12, 6))
    plt.bar(words, frequencies)
    plt.xticks(rotation=45, ha="right")
    plt.title("Top 20 Most Frequent Words in Complaint Texts")
    plt.xlabel("Words")
    plt.ylabel("Frequency")
    plt.tight_layout()

    output_file = RESULTS_DIR / "top_words.png"
    plt.savefig(output_file)
    plt.close()

    print(f"Top words chart saved to: {output_file}")