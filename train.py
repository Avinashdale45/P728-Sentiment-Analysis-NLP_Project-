"""EDA + model building for Samsung M12 review sentiment (run: python train.py)."""
import json, re, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np, joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score, ConfusionMatrixDisplay

LABELS = ["Negative", "Neutral", "Positive"]

def to_label(r):
    return "Negative" if r <= 2 else "Neutral" if r == 3 else "Positive"

def clean(t):
    t = str(t).lower()
    t = re.sub(r"http\S+", " ", t)
    t = re.sub(r"the media could not be loaded\.?", " ", t)
    t = re.sub(r"([a-z])([A-Z])", r"\1 \2", t)
    t = re.sub(r"[^a-z0-9\s']", " ", t)       # drops emojis/Devanagari
    return re.sub(r"\s+", " ", t).strip()

def prep(df):
    df = df.copy()
    df["text"] = (df["title"].fillna("") + " . " + df["body"].fillna("")).map(clean)
    df["sentiment"] = df["rating"].map(to_label)
    return df[df["text"].str.len() > 2]

if __name__ == "__main__":
    raw = pd.read_excel("P728-Dataset_1.xlsx")
    df = prep(raw)
    print("rows", len(raw), "->", len(df))

    # ---------- EDA ----------
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    raw.rating.value_counts().sort_index().plot.bar(ax=ax[0], color="#4c78a8"); ax[0].set_title("Rating distribution")
    df.sentiment.value_counts()[LABELS].plot.bar(ax=ax[1], color=["#e45756", "#f2cf5b", "#54a24b"]); ax[1].set_title("Sentiment classes")
    df.text.str.split().str.len().clip(upper=300).plot.hist(bins=40, ax=ax[2], color="#72b7b2"); ax[2].set_title("Review length (words)")
    plt.tight_layout(); plt.savefig("eda_overview.png", dpi=120); plt.close()

    stop = set(TfidfVectorizer(stop_words="english").get_stop_words()) | {"phone", "mobile", "samsung", "m12", "amazon"}
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for a, lab, c in zip(ax, ["Negative", "Positive"], ["#e45756", "#54a24b"]):
        cnt = Counter(w for t in df[df.sentiment == lab].text for w in t.split() if w not in stop and len(w) > 2)
        w, n = zip(*cnt.most_common(15)); a.barh(w[::-1], n[::-1], color=c); a.set_title(f"Top words: {lab}")
    plt.tight_layout(); plt.savefig("eda_top_words.png", dpi=120); plt.close()

    # ---------- Models ----------
    X_tr, X_te, y_tr, y_te = train_test_split(df.text, df.sentiment, test_size=0.2, stratify=df.sentiment, random_state=42)
    vec = lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words=None)
    cands = {
        "LogisticRegression": LogisticRegression(max_iter=2000, C=5, class_weight="balanced"),
        "LinearSVC": LinearSVC(C=0.5, class_weight="balanced"),
        "ComplementNB": ComplementNB(alpha=0.3),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    results = {}
    for name, clf in cands.items():
        pipe = Pipeline([("tfidf", vec()), ("clf", clf)])
        cvf1 = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="f1_macro").mean()
        pipe.fit(X_tr, y_tr); p = pipe.predict(X_te)
        results[name] = dict(cv_macro_f1=round(cvf1, 4), test_acc=round(accuracy_score(y_te, p), 4),
                             test_macro_f1=round(f1_score(y_te, p, average="macro"), 4))
        print(name, results[name])
    best = max(results, key=lambda k: results[k]["cv_macro_f1"])
    print("best:", best)

    pipe = Pipeline([("tfidf", vec()), ("clf", cands[best])]).fit(X_tr, y_tr)
    p = pipe.predict(X_te)
    print(classification_report(y_te, p, labels=LABELS))
    ConfusionMatrixDisplay(confusion_matrix(y_te, p, labels=LABELS), display_labels=LABELS).plot(cmap="Blues")
    plt.title(f"Confusion matrix - {best}"); plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=120); plt.close()
    json.dump(dict(best=best, results=results,
                   report=classification_report(y_te, p, labels=LABELS, output_dict=True)), open("metrics.json", "w"), indent=2)

    # final model on all data, wrapped with probability calibration for confidence scores
    from sklearn.calibration import CalibratedClassifierCV
    final = Pipeline([("tfidf", vec()), ("clf", CalibratedClassifierCV(cands[best], cv=5))]).fit(df.text, df.sentiment)
    joblib.dump(final, "model.joblib")
    print("saved model.joblib")
