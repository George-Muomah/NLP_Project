from src.preprocessing import preprocess_dataset
from src.vectorization import vectorize_texts
from src.topic_modeling import train_topic_models
from src.visualization import create_visualizations


def main():
    print("Starting NLP Complaint Analysis Project...\n")

    cleaned_texts = preprocess_dataset()

    vector_data = vectorize_texts(cleaned_texts)

    train_topic_models(vector_data)

    create_visualizations(cleaned_texts)

    print("\nProject completed successfully.")
    print("Check the results folder for output files.")


if __name__ == "__main__":
    main()