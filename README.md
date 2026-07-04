# NLP-Based Consumer Complaint Analysis

## Project Overview

This project applies Natural Language Processing (NLP) techniques to analyze a large collection of consumer complaint texts. The goal is to identify the most frequently discussed topics within unstructured complaint narratives and present the results in a clear and reproducible way.

The project was developed as part of the course Project: Data Analysis (DLBDSEDA02) at IU Internationale Hochschule.

## Objective

Large collections of complaint texts are difficult to analyze manually. This project uses NLP methods to clean, transform, and analyze consumer complaint narratives in order to extract recurring themes such as credit reports, loans, mortgages, account issues, payments, and debt collection.

## Dataset

The dataset used for this project is a publicly available consumer complaint dataset from Kaggle.

The main text column used for the analysis is:

```text
Consumer complaint narrative
```

Due to GitHub’s file size limit, the dataset file is not included in this repository. To run the project, download the dataset separately and place it in the following folder:

```text
data/rows.csv
```

## Project Structure

```text
NLP_Project/
│
├── data/
│   └── rows.csv
│
├── results/
│   ├── cleaned_data.csv
│   ├── lda_topics.csv
│   ├── nmf_topics.csv
│   ├── all_topics.csv
│   ├── vectorizer_comparison.txt
│   ├── wordcloud.png
│   └── top_words.png
│
├── src/
│   ├── preprocessing.py
│   ├── vectorization.py
│   ├── topic_modeling.py
│   ├── visualization.py
│   └── utils.py
│
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Methods Used

### 1. Text Preprocessing

The complaint texts were cleaned before analysis. The preprocessing steps included:

* Removing missing complaint narratives
* Converting text to lowercase
* Removing URLs, punctuation, numbers, and unnecessary symbols
* Removing stopwords
* Removing very short words
* Saving the cleaned text for review

### 2. Vectorization

Two vectorization techniques were used to convert the cleaned text into numerical form:

* **CountVectorizer**
  Represents text based on word frequency.

* **TF-IDF**
  Gives higher importance to more distinctive words and reduces the influence of very common terms.

### 3. Topic Modeling

Two topic modeling techniques were applied:

* **Latent Dirichlet Allocation (LDA)**
  Applied to the CountVectorizer matrix.

* **Non-negative Matrix Factorization (NMF)**
  Applied to the TF-IDF matrix.

The models were used to extract the most common complaint topics from the dataset.

### 4. Visualization

To support interpretation, the project also generates:

* A word cloud of common complaint terms
* A bar chart of the most frequent words

## Technologies Used

* Python
* pandas
* scikit-learn
* matplotlib
* wordcloud
* Git and GitHub
* Visual Studio Code

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/George-Muomah/NLP_Project.git
```

### 2. Navigate into the project folder

```bash
cd NLP_Project
```

### 3. Create and activate a virtual environment

```bash
python -m venv venv
```

On Windows PowerShell:

```bash
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Add the dataset

Download the Kaggle consumer complaint dataset and place it in:

```text
data/rows.csv
```

### 6. Run the project

```bash
python main.py
```

## Output Files

After running the project, the following files are created in the `results` folder:

| File                        | Description                              |
| --------------------------- | ---------------------------------------- |
| `cleaned_data.csv`          | Cleaned complaint texts                  |
| `lda_topics.csv`            | Topics extracted using LDA               |
| `nmf_topics.csv`            | Topics extracted using NMF               |
| `all_topics.csv`            | Combined topic modeling results          |
| `vectorizer_comparison.txt` | Comparison of CountVectorizer and TF-IDF |
| `wordcloud.png`             | Word cloud visualization                 |
| `top_words.png`             | Bar chart of frequent words              |

## Results Summary

The analysis showed recurring complaint themes related to:

* Credit reports
* Loans
* Mortgages
* Bank accounts
* Payments
* Debt collection
* Account-related issues

Both LDA and NMF produced meaningful topic groups. In this project, NMF combined with TF-IDF produced slightly clearer and more interpretable topics.

## Reflection

This project helped me understand how important preprocessing is in NLP. I also learned how to organize a Python project into separate modules, manage dependencies with a virtual environment, use GitHub for version control, and generate reproducible analysis outputs.

## Future Improvements

Possible future improvements include:

* Running the analysis on a larger sample or the full dataset
* Adding lemmatization
* Adding sentiment analysis
* Improving topic labels
* Creating more advanced visual dashboards
