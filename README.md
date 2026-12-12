# 💬 Customer Review Sentiment Analyzer

An NLP project that classifies Amazon customer reviews of the **Samsung Galaxy M12** as **Positive**, **Neutral** or **Negative**, and shows *which product aspects* (camera, battery, display, etc.) customers are happy or unhappy about. The results are deployed as an interactive **Streamlit** web app.

> **Live demo:** https://p728-sentiment-analysis-avinashdale.streamlit.app/

---

## Features

- **Single review analysis:** paste a review and get the sentiment, a confidence score and the product aspects mentioned.
- **Batch analysis:** upload a CSV/XLSX of reviews, get predictions for every row, and download the results as CSV.
- **Dataset insights:** rating and class distribution, review length, top words per sentiment, and sentiment by product aspect.
- **Model performance:** comparison of three models, confusion matrix and classification report.

## Dataset

- `P728-Dataset_1.xlsx`: 1,440 Amazon reviews with columns `title`, `rating` (1–5) and `body`.
- Labels are derived from the star rating:

| Rating | Sentiment | Reviews |
|---|---|---|
| 1–2 ★ | Negative | 512 |
| 3 ★ | Neutral | 199 |
| 4–5 ★ | Positive | 729 |

## Approach

1. **Cleaning:** title and body are combined; text is lowercased and URLs, boilerplate text, emojis and non-English (Hindi) characters are removed.
2. **Features:** TF-IDF with unigrams and bigrams (`min_df=2`, sublinear TF).
3. **Models:** Logistic Regression, Linear SVM and Complement Naive Bayes, selected by 5-fold cross-validated macro-F1. Class weights are balanced to handle the skewed classes.
4. **Final model:** Logistic Regression trained on all data and probability-calibrated for confidence scores.
5. **Aspect analysis:** keyword-based tagging of camera, battery, display, performance, connectivity, build/weight and delivery/returns.

## Results (20% held-out test set)

| Model | CV macro-F1 | Test accuracy | Test macro-F1 |
|---|---|---|---|
| **Logistic Regression** | **0.643** | **0.809** | **0.690** |
| Linear SVM | 0.635 | 0.802 | 0.646 |
| Complement NB | 0.583 | 0.795 | 0.569 |

Per-class F1 for the selected model: Negative 0.86, Positive 0.88, Neutral 0.33.

**Limitation:** Neutral (3★) reviews are the hardest class. They mix praise and complaints and are the smallest class. Possible improvements are a fine-tuned transformer (DistilBERT / XLM-R), more neutral data, or a binary positive/negative model.

## Project structure

```
├── app.py                        # Streamlit app
├── train.py                      # EDA + model training (creates model.joblib)
├── P728_Sentiment_Analysis.ipynb # Full analysis notebook (EDA, models, evaluation)
├── P728-Dataset_1.xlsx           # Review dataset
├── model.joblib                  # Trained model used by the app
├── requirements.txt
└── README.md
```

## Run locally

```bash
git clone <your-repo-url>
cd <repo-folder>
pip install -r requirements.txt

python train.py          # optional: retrains the model and regenerates charts
streamlit run app.py
```

The app opens at `http://localhost:8501`. Keep `P728-Dataset_1.xlsx` in the same folder as `app.py`. If `model.joblib` is missing or incompatible with your scikit-learn version, the app retrains it automatically in a few seconds.

## Deploy on Streamlit Community Cloud

1. Push this folder to a GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **Create app**, select the repository and branch, and set **Main file path** to `app.py`.
4. In **Advanced settings** choose Python 3.11 or 3.12, then click **Deploy**.

## Tech stack

Python · pandas · scikit-learn · matplotlib · Streamlit · joblib

## Project info

Built for project **P728 – NLP Sentiment Analysis** (extracting sentiment from customer reviews of a product, deployed as a web app).
