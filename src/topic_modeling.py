from pathlib import Path

import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation, NMF


RESULTS_DIR = Path("results")
NUMBER_OF_TOPICS = 5
WORDS_PER_TOPIC = 10
RANDOM_STATE = 42


def train_topic_models(vector_data):
    """Train LDA and NMF topic models."""

    print("Training LDA model...")
    lda_model = LatentDirichletAllocation(
        n_components=NUMBER_OF_TOPICS,
        random_state=RANDOM_STATE,
        learning_method="batch"
    )

    lda_model.fit(vector_data["count_matrix"])

    print("Training NMF model...")
    nmf_model = NMF(
        n_components=NUMBER_OF_TOPICS,
        random_state=RANDOM_STATE,
        init="nndsvda",
        max_iter=300
    )

    nmf_model.fit(vector_data["tfidf_matrix"])

    lda_topics = extract_topics(
        lda_model,
        vector_data["count_vectorizer"].get_feature_names_out(),
        "LDA"
    )

    nmf_topics = extract_topics(
        nmf_model,
        vector_data["tfidf_vectorizer"].get_feature_names_out(),
        "NMF"
    )

    save_topics(lda_topics, "lda_topics.csv")
    save_topics(nmf_topics, "nmf_topics.csv")

    all_topics = pd.concat([lda_topics, nmf_topics], ignore_index=True)
    save_topics(all_topics, "all_topics.csv")

    print("\nExtracted Topics:")
    print(all_topics)

    return all_topics


def extract_topics(model, feature_names, model_name):
    """Extract top words from each topic model."""

    topic_rows = []

    for topic_number, topic in enumerate(model.components_, start=1):
        top_indices = topic.argsort()[-WORDS_PER_TOPIC:][::-1]
        top_words = [feature_names[i] for i in top_indices]

        topic_rows.append({
            "Model": model_name,
            "Topic Number": topic_number,
            "Top Words": ", ".join(top_words)
        })

    return pd.DataFrame(topic_rows)


def save_topics(topic_df, filename):
    """Save topic results to CSV."""

    RESULTS_DIR.mkdir(exist_ok=True)

    output_file = RESULTS_DIR / filename
    topic_df.to_csv(output_file, index=False)

    print(f"Topic file saved to: {output_file}")