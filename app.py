import json, re
import joblib, pandas as pd, streamlit as st
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from train import clean, prep, LABELS

BASE = Path(__file__).resolve().parent   # all files are looked up next to app.py

def find_data():
    for name in ["P728-Dataset_1.xlsx", "P728-Dataset.xlsx"]:
        if (BASE / name).exists():
            return BASE / name
    for p in sorted(BASE.glob("*.xlsx")) + sorted(BASE.glob("*.csv")):
        if not p.name.startswith("~$"):
            return p
    return None

DATA = find_data()
if DATA is None:
    st.set_page_config(page_title="Review Sentiment Analyzer", page_icon="💬")
    st.error(f"Dataset not found. Put the review file (columns: title, rating, body) in this folder: {BASE}")
    up0 = st.file_uploader("...or upload the dataset here (xlsx/csv)", type=["xlsx", "csv"])
    if up0 is not None:
        tmp = pd.read_csv(up0) if up0.name.endswith(".csv") else pd.read_excel(up0)
        tmp.to_excel(BASE / "P728-Dataset_1.xlsx", index=False)
        st.success("Saved as P728-Dataset_1.xlsx. Reloading...")
        st.rerun()
    st.stop()


st.set_page_config(page_title="Review Sentiment Analyzer", page_icon="💬", layout="wide")
COLORS = {"Negative": "#e45756", "Neutral": "#f2cf5b", "Positive": "#54a24b"}
ASPECTS = {
    "Camera": ["camera", "photo", "pic", "picture", "selfie", "megapixel", "mp", "blur"],
    "Battery": ["battery", "charging", "charge", "mah", "backup"],
    "Display": ["display", "screen", "refresh", "resolution", "brightness"],
    "Performance": ["slow", "lag", "lagging", "hang", "hangs", "processor", "speed", "performance", "heating"],
    "Connectivity": ["wifi", "5ghz", "5 ghz", "network", "signal", "bluetooth"],
    "Build & weight": ["weight", "heavy", "build", "design", "body"],
    "Delivery / returns": ["return", "refund", "replacement", "delivery", "seller", "amazon"],
}

@st.cache_resource
def load_model():
    try:
        return joblib.load(str(BASE / "model.joblib"))
    except Exception:  # e.g. scikit-learn version mismatch on the host: retrain quickly
        from sklearn.pipeline import Pipeline
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.calibration import CalibratedClassifierCV
        d = prep(pd.read_excel(str(DATA)))
        return Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                         ("clf", CalibratedClassifierCV(LogisticRegression(max_iter=2000, C=5, class_weight="balanced"), cv=5))]).fit(d.text, d.sentiment)

@st.cache_data
def load_data():
    return prep(pd.read_excel(str(DATA)))

def predict(texts):
    m = load_model()
    cleaned = [clean(t) for t in texts]
    proba = m.predict_proba(cleaned)
    cls = list(m.classes_)
    out = pd.DataFrame(proba, columns=cls)
    out["sentiment"] = out[cls].idxmax(axis=1)
    out["confidence"] = out[cls].max(axis=1).round(3)
    return out

def aspects_in(text):
    t = " " + clean(text) + " "
    return [a for a, kws in ASPECTS.items() if any(f" {k} " in t or (k in ("mp",) and False) for k in kws)]

def aspect_table(df):
    rows = []
    for a in ASPECTS:
        sub = df[df["text"].map(lambda t: a in aspects_in(t))]
        if len(sub):
            vc = sub["sentiment"].value_counts(normalize=True)
            rows.append({"Aspect": a, "Mentions": len(sub), **{l: round(vc.get(l, 0) * 100, 1) for l in LABELS}})
    return pd.DataFrame(rows).sort_values("Mentions", ascending=False)


@st.cache_resource
def eda_figures():
    from collections import Counter
    from sklearn.feature_extraction.text import TfidfVectorizer
    d = load_data()
    f1, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    d.rating.value_counts().sort_index().plot.bar(ax=ax[0], color="#4c78a8"); ax[0].set_title("Rating distribution")
    d.sentiment.value_counts()[LABELS].plot.bar(ax=ax[1], color=[COLORS[l] for l in LABELS]); ax[1].set_title("Sentiment classes")
    d.text.str.split().str.len().clip(upper=300).plot.hist(bins=40, ax=ax[2], color="#72b7b2"); ax[2].set_title("Review length (words)")
    plt.tight_layout()
    stop = set(TfidfVectorizer(stop_words="english").get_stop_words()) | {"phone", "mobile", "samsung", "m12", "amazon"}
    f2, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for a, lab in zip(ax, ["Negative", "Positive"]):
        cnt = Counter(w for t in d[d.sentiment == lab].text for w in t.split() if w not in stop and len(w) > 2)
        w, n = zip(*cnt.most_common(15)); a.barh(w[::-1], n[::-1], color=COLORS[lab]); a.set_title(f"Top words: {lab}")
    plt.tight_layout()
    return f1, f2

@st.cache_resource
def model_report():
    from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
    from sklearn.pipeline import Pipeline
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC
    from sklearn.naive_bayes import ComplementNB
    from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, accuracy_score, f1_score
    d = load_data()
    Xtr, Xte, ytr, yte = train_test_split(d.text, d.sentiment, test_size=0.2, stratify=d.sentiment, random_state=42)
    cands = {"LogisticRegression": LogisticRegression(max_iter=2000, C=5, class_weight="balanced"),
             "LinearSVC": LinearSVC(C=0.5, class_weight="balanced"), "ComplementNB": ComplementNB(alpha=0.3)}
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    rows, preds = {}, {}
    for n, c in cands.items():
        p = Pipeline([("t", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)), ("c", c)])
        cvf = cross_val_score(p, Xtr, ytr, cv=cv, scoring="f1_macro").mean()
        pr = p.fit(Xtr, ytr).predict(Xte); preds[n] = pr
        rows[n] = {"cv_macro_f1": round(cvf, 4), "test_acc": round(accuracy_score(yte, pr), 4),
                   "test_macro_f1": round(f1_score(yte, pr, average="macro"), 4)}
    best = max(rows, key=lambda k: rows[k]["cv_macro_f1"])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay(confusion_matrix(yte, preds[best], labels=LABELS), display_labels=LABELS).plot(ax=ax, cmap="Blues", colorbar=False)
    plt.tight_layout()
    rep = pd.DataFrame(classification_report(yte, preds[best], labels=LABELS, output_dict=True)).T.round(2)
    return best, pd.DataFrame(rows).T, fig, rep

st.title("💬 Customer Review Sentiment Analyzer")
st.caption("Samsung Galaxy M12 reviews from Amazon · TF-IDF + Logistic Regression")
tab1, tab2, tab3, tab4 = st.tabs(["Single review", "Batch analysis", "Dataset insights", "Model performance"])

with tab1:
    txt = st.text_area("Paste a customer review", height=150,
                       placeholder="Battery lasts two days but the camera is very disappointing...")
    if st.button("Analyze", type="primary") and txt.strip():
        r = predict([txt]).iloc[0]
        c1, c2 = st.columns([1, 2])
        c1.metric("Sentiment", r["sentiment"], f"{r['confidence']*100:.0f}% confidence", delta_color="off")
        fig, ax = plt.subplots(figsize=(5, 2))
        ax.barh(LABELS, [r[l] for l in LABELS], color=[COLORS[l] for l in LABELS]); ax.set_xlim(0, 1)
        ax.set_xlabel("Probability"); plt.tight_layout(); c2.pyplot(fig)
        a = aspects_in(txt)
        st.write("**Aspects mentioned:** " + (", ".join(a) if a else "none detected"))

with tab2:
    up = st.file_uploader("Upload CSV/XLSX with a review text column", type=["csv", "xlsx"])
    use_sample = st.checkbox("Or use the bundled M12 dataset")
    df = None
    if up is not None:
        df = pd.read_csv(up) if up.name.endswith(".csv") else pd.read_excel(up)
    elif use_sample:
        df = pd.read_excel(str(DATA))
    if df is not None:
        col = st.selectbox("Review text column", df.columns, index=list(df.columns).index("body") if "body" in df.columns else 0)
        res = predict(df[col].fillna("").astype(str).tolist())
        out = pd.concat([df.reset_index(drop=True), res[["sentiment", "confidence"]]], axis=1)
        counts = out["sentiment"].value_counts().reindex(LABELS).fillna(0)
        c1, c2 = st.columns(2)
        fig, ax = plt.subplots(figsize=(4, 3)); ax.pie(counts, labels=LABELS, autopct="%1.0f%%", colors=[COLORS[l] for l in LABELS]); c1.pyplot(fig)
        c2.metric("Reviews analyzed", len(out)); c2.metric("% Positive", f"{counts['Positive']/len(out)*100:.0f}%")
        st.dataframe(out, width="stretch")
        st.download_button("Download results (CSV)", out.to_csv(index=False).encode(), "sentiment_results.csv", "text/csv")

with tab3:
    d = load_data()
    f1, f2 = eda_figures()
    st.pyplot(f1); st.pyplot(f2)
    st.subheader("Sentiment by product aspect (% of reviews mentioning it)")
    t = aspect_table(d)
    st.dataframe(t, width="stretch", hide_index=True)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    t.set_index("Aspect")[LABELS].plot.barh(stacked=True, ax=ax, color=[COLORS[l] for l in LABELS]); ax.set_xlabel("%")
    plt.tight_layout(); st.pyplot(fig)

with tab4:
    with st.spinner("Evaluating models (first run only)..."):
        best, res, cm, rep = model_report()
    st.write(f"**Selected model:** {best} (chosen by 5-fold CV macro-F1)")
    st.dataframe(res, width="stretch")
    c1, c2 = st.columns(2)
    c1.pyplot(cm); c2.dataframe(rep, width="stretch")
    st.info("Neutral (3★) reviews are the hardest class: they mix praise and complaints and are the smallest class.")
