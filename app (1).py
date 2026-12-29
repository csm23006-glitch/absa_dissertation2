"""Aspect-based sentiment dashboard for medical checkup reviews (Hybrid V3)."""
from pathlib import Path

import html
import re

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, auc, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import label_binarize
from sklearn.svm import LinearSVC

APP_DIR = Path(__file__).parent


def find(name):
    """Look in data/ first, then next to app.py."""
    path = APP_DIR / "data" / name
    return path if path.exists() else APP_DIR / name

# Accept the CSV in data/ or next to app.py
DATA_FILE = next(
    (f for f in (APP_DIR / "data" / "absa_v3.csv", APP_DIR / "absa_v3.csv") if f.exists()),
    None,
)
COLOURS = {"positive": "#1B8A5A", "neutral": "#9AA5AB", "negative": "#C2413B"}
ORDER = ["negative", "neutral", "positive"]
# Change these hex codes to recolour the models
MODEL_COLOURS = {"SVM": "#1F77B4", "KNN": "#FF7F0E", "Naive Bayes": "#9467BD"}

st.set_page_config(page_title="Medical checkup review insights", page_icon="🩺", layout="wide")


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_FILE)
    df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y", errors="coerce")
    df["year"] = df["date"].dt.year.astype("Int64")
    df["ATE_Aspect_Term"] = df["ATE_Aspect_Term"].replace({
        "wait": "waiting", "waiting time": "waiting", "center": "centre",
        "doctors": "doctor", "nurses": "nurse", "results": "result", "reports": "report",
    })
    return df


def summarise(df, by):
    """Mentions, percentage per sentiment and net score for each group."""
    counts = pd.crosstab(df[by], df["ASC_Sentiment"]).reindex(columns=ORDER, fill_value=0)
    total = counts.sum(axis=1)
    out = counts.div(total, axis=0).mul(100).round(1)
    out["mentions"] = total
    out["net score"] = (out["positive"] - out["negative"]).round(1)
    return out.sort_values("net score", ascending=False)


if DATA_FILE is None:
    st.error("absa_v3.csv is not in the repository. Upload it next to app.py or into a data folder.")
    st.write("Files found:", sorted(str(f.relative_to(APP_DIR)) for f in APP_DIR.rglob("*")
                                    if f.is_file() and ".git" not in f.parts))
    st.stop()

def clean(text):
    text = html.unescape(str(text)).replace("<br>", ". ")
    text = re.sub(r"<[^>]+>", " ", text).lower()
    text = re.sub(r"[^a-z0-9'.!?\n ]+", " ", text)   # drops emoji and non-Latin text
    return re.sub(r"[ \t]+", " ", text).strip()


def build(name):
    model = {
        "SVM": LinearSVC(C=0.5, class_weight="balanced"),
        "KNN": KNeighborsClassifier(n_neighbors=15, weights="distance", metric="cosine"),
        "Naive Bayes": MultinomialNB(alpha=0.3),
    }[name]
    # Stop words are kept so that "not" and "no" survive
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), model)


@st.cache_data(show_spinner="Training SVM, KNN and Naive Bayes (first visit only)...")
def train_models(df):
    """5-fold CV on the V3 labels; returns scores, confusion counts and ROC points."""
    train = df.drop_duplicates(["review_id", "sentence_id"]).reset_index(drop=True)
    X = train["sentence"].map(clean).to_numpy()
    groups = train["review_id"].to_numpy()
    results, confusion, curves = [], [], []
    for task, column in [("Category", "ACD_Aspect_Category"), ("Sentiment", "ASC_Sentiment")]:
        y = train[column].to_numpy().astype(object)
        classes = np.unique(y)
        truth = label_binarize(y, classes=classes)
        for name in ["SVM", "KNN", "Naive Bayes"]:
            folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
            pred = np.empty_like(y)
            scores = np.zeros((len(y), len(classes)))
            fold_f1 = []
            for tr, te in folds.split(X, y, groups):
                pipe = build(name).fit(X[tr], y[tr])
                pred[te] = pipe.predict(X[te])
                method = "decision_function" if name == "SVM" else "predict_proba"
                scores[te] = getattr(pipe, method)(X[te])
                fold_f1.append(f1_score(y[te], pred[te], average="macro"))
            results.append({
                "Task": task, "Model": name,
                "Accuracy": accuracy_score(y, pred),
                "Macro F1": f1_score(y, pred, average="macro"),
                "F1 std (folds)": np.std(fold_f1),
                "ROC AUC": roc_auc_score(truth, scores, average="macro"),
            })
            cm = pd.crosstab(pd.Series(y, name="actual"), pd.Series(pred, name="predicted"))
            cm = cm.reindex(index=classes, columns=classes, fill_value=0).stack().reset_index(name="count")
            confusion.append(cm.assign(Task=task, Model=name))
            fpr, tpr, _ = roc_curve(truth.ravel(), scores.ravel())
            curves.append(pd.DataFrame({
                "False positive rate": fpr, "True positive rate": tpr, "Task": task,
                "Model": f"{name} (micro AUC {auc(fpr, tpr):.3f})",
            }))
    return pd.DataFrame(results).round(4), pd.concat(confusion), pd.concat(curves)


df = load_data()

# ---------- Filters ----------
st.sidebar.header("Filters")
years = sorted(df["year"].dropna().unique().tolist())
year_range = st.sidebar.select_slider("Review year", years, value=(years[0], years[-1]))
categories = sorted(df["ACD_Aspect_Category"].unique())
chosen_cats = st.sidebar.multiselect("Aspect category", categories, default=categories)

view = df[
    df["year"].between(*year_range)
    & df["ACD_Aspect_Category"].isin(chosen_cats)
]

st.title("What patients say about their medical checkup")
st.caption("Figures and tabs show LifeCare Bangsar South only (Hybrid V3).")
if view.empty:
    st.info("No reviews match these filters. Select at least one category.")
    st.stop()

# One rating per review, not one per aspect row
reviews = view.drop_duplicates("review_id")
share = view["ASC_Sentiment"].value_counts(normalize=True).mul(100)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Reviews", f"{len(reviews):,}")
c2.metric("Average rating", f"{reviews['Rating'].mean():.2f} / 5")
c3.metric("Positive mentions", f"{share.get('positive', 0):.1f}%")
c4.metric("Negative mentions", f"{share.get('negative', 0):.1f}%")

tab_overview, tab_aspect, tab_trend, tab_reviews, tab_model = st.tabs(
    ["Data overview", "Aspects", "Trend", "Read reviews", "Model accuracy"]
)

with tab_overview:
    # One row per review; uses the year filter only, not the aspect category filter
    ov = df[df["year"].between(*year_range)].drop_duplicates("review_id").copy()
    ov["year"] = ov["year"].astype(str)
    st.caption(f"{len(ov):,} reviews from {ov['date'].min():%d %b %Y} to {ov['date'].max():%d %b %Y}. "
               "The year filter applies here; the category filter does not.")

    st.subheader("Data rating")
    stars = ov["Rating"].value_counts().reindex([1, 2, 3, 4, 5], fill_value=0)
    fig = px.bar(x=[f"{i} star" for i in stars.index], y=stars.values, text=stars.values,
                 labels={"x": "", "y": "Reviews"})
    fig.update_traces(marker_color="#0F6E72")
    st.plotly_chart(fig)

    st.subheader("Data rating over the years")
    counts = ov.groupby(["year", "Rating"]).size().reset_index(name="Reviews")
    counts["Rating"] = counts["Rating"].astype(str)
    fig = px.bar(counts, x="year", y="Reviews", color="Rating",
                 category_orders={"Rating": ["1", "2", "3", "4", "5"]},
                 color_discrete_sequence=["#C2413B", "#E58A6B", "#C9CDD0", "#7FBF9B", "#1B8A5A"])
    fig.update_xaxes(type="category", categoryorder="category ascending")
    st.plotly_chart(fig)

    yearly_rating = ov.groupby("year")["Rating"].agg(reviews="size", average_rating="mean").round(2)
    fig = px.line(yearly_rating.reset_index(), x="year", y="average_rating", markers=True,
                  hover_data=["reviews"], labels={"average_rating": "Average rating", "year": ""})
    fig.update_yaxes(range=[1, 5.1])
    fig.update_xaxes(type="category")
    st.plotly_chart(fig)
    st.dataframe(yearly_rating)

with tab_overview:
    st.subheader("Heatmap: rating by year")
    heat = pd.crosstab(ov["Rating"], ov["year"]).reindex([5, 4, 3, 2, 1], fill_value=0)
    heat.index = [f"{i} star" for i in heat.index]
    fig = px.imshow(heat, text_auto=True, aspect="auto", color_continuous_scale="Teal",
                    labels={"x": "Year", "y": "", "color": "Reviews"})
    st.plotly_chart(fig)

with tab_aspect:
    table = summarise(view, "ACD_Aspect_Category")
    long = table[ORDER].reset_index().melt(
        "ACD_Aspect_Category", var_name="Sentiment", value_name="Percent"
    )
    fig = px.bar(
        long, x="Percent", y="ACD_Aspect_Category", color="Sentiment", orientation="h",
        color_discrete_map=COLOURS,
        category_orders={"ACD_Aspect_Category": table.index.tolist(), "Sentiment": ORDER},
    )
    fig.update_layout(yaxis_title=None, xaxis_title="% of mentions")
    st.plotly_chart(fig)
    st.dataframe(table)
    st.caption("Net score = % positive minus % negative.")

    st.subheader("Heatmap: aspect by sentiment")
    fig = px.imshow(table[ORDER], text_auto=".1f", aspect="auto", color_continuous_scale="Teal",
                    labels={"x": "Sentiment", "y": "", "color": "% of mentions"})
    st.plotly_chart(fig)

    st.subheader("Most mentioned aspect terms")
    sentiment = st.radio("Sentiment", ["negative", "positive", "neutral"], horizontal=True)
    terms = view[
        (view["ASC_Sentiment"] == sentiment) & (view["ATE_Aspect_Term"] != "overall experience")
    ]["ATE_Aspect_Term"].value_counts().head(15)
    if terms.empty:
        st.info("No aspect terms for this selection.")
    else:
        fig = px.bar(x=terms.values, y=terms.index, orientation="h")
        fig.update_traces(marker_color=COLOURS[sentiment])
        fig.update_layout(yaxis={"autorange": "reversed", "title": None}, xaxis_title="Mentions")
        st.plotly_chart(fig)

with tab_aspect:
    named = view[view["ATE_Aspect_Term"] != "overall experience"]
    if not named.empty:
        st.subheader("Heatmap: aspect term by sentiment")
        top = named["ATE_Aspect_Term"].value_counts().head(15).index
        mix = pd.crosstab(named["ATE_Aspect_Term"], named["ASC_Sentiment"], normalize="index")
        mix = mix.reindex(index=top, columns=ORDER, fill_value=0) * 100
        fig = px.imshow(mix, text_auto=".0f", aspect="auto", color_continuous_scale="Teal",
                        labels={"x": "Sentiment", "y": "", "color": "% of term"})
        st.plotly_chart(fig)

        st.subheader("What does a term refer to?")
        term = st.selectbox("Aspect term", top)
        for label in ["positive", "negative"]:
            examples = named[(named["ATE_Aspect_Term"] == term)
                             & (named["ASC_Sentiment"] == label)]["sentence"].drop_duplicates()
            st.markdown(f"**{label.title()} examples** ({len(examples):,} sentences)")
            st.dataframe(examples.head(5), hide_index=True)

with tab_trend:
    yearly = view.groupby(["year", "ASC_Sentiment"]).size().unstack(fill_value=0)
    yearly = yearly.div(yearly.sum(axis=1), axis=0).mul(100).reset_index()
    yearly["year"] = yearly["year"].astype(str)
    long = yearly.melt("year", var_name="Sentiment", value_name="Percent")
    fig = px.line(long, x="year", y="Percent", color="Sentiment", markers=True,
                  color_discrete_map=COLOURS)
    st.plotly_chart(fig)
    st.caption("Years with few reviews can swing sharply.")

with tab_trend:
    st.subheader("Heatmap: net score by aspect and year")
    net = view.groupby(["ACD_Aspect_Category", "year"])["ASC_Sentiment"].agg(
        lambda x: ((x == "positive").mean() - (x == "negative").mean()) * 100
        if len(x) >= 10 else float("nan")
    ).unstack()
    net.columns = net.columns.astype(str)
    fig = px.imshow(net, text_auto=".0f", aspect="auto", color_continuous_scale="RdYlGn",
                    zmin=-100, zmax=100, labels={"x": "Year", "y": "", "color": "Net score"})
    st.plotly_chart(fig)
    st.caption("Blank cells have fewer than 10 mentions.")

with tab_reviews:
    word = st.text_input("Search sentences", placeholder="e.g. waiting")
    picked = st.multiselect("Show sentiment", ORDER, default=ORDER)
    rows = view[view["ASC_Sentiment"].isin(picked)]
    if word:
        rows = rows[rows["sentence"].str.contains(word, case=False, regex=False, na=False)]
    cols = ["date", "Rating", "sentence", "ATE_Aspect_Term", "ACD_Aspect_Category", "ASC_Sentiment"]
    st.dataframe(rows[cols].sort_values("date", ascending=False),
                 hide_index=True)
    st.download_button("Download these rows", rows[cols].to_csv(index=False),
                       "filtered_reviews.csv", "text/csv")

with tab_model:
    accuracy = pd.DataFrame({
        "Task": ["Aspect term extraction", "Aspect category", "Sentiment"],
        "Correct": [284, 260, 291],
        "Checked": [357, 357, 357],
    })
    accuracy["Accuracy (%)"] = (accuracy["Correct"] / accuracy["Checked"] * 100).round(2)
    st.dataframe(accuracy, hide_index=True)
    st.caption("Manual check of 357 rows (second check, hybrid method). "
               "Results in this dashboard are model predictions and contain errors.")

    cv, cm, roc = train_models(df)

    st.subheader("SVM, KNN and Naive Bayes (5-fold)")
    st.dataframe(cv, hide_index=True)
    st.caption("Scores show agreement with the Hybrid V3 labels, not with human labels.")
    measures = ["Accuracy", "Macro F1", "ROC AUC"]
    for task_name, part in cv.groupby("Task"):
        fig = px.imshow(part.set_index("Model")[measures], text_auto=".3f", aspect="auto",
                        color_continuous_scale="Teal", zmin=0, zmax=1, title=task_name)
        st.plotly_chart(fig)

    long = cv.melt(["Task", "Model"], measures, var_name="Measure", value_name="Score")
    fig = px.bar(long, x="Measure", y="Score", color="Model", barmode="group",
                 facet_col="Task", color_discrete_map=MODEL_COLOURS)
    st.plotly_chart(fig)

    st.subheader("ROC curves")
    for task_name, part in roc.groupby("Task"):
        fig = px.line(part, x="False positive rate", y="True positive rate",
                      color="Model", title=task_name,
                      color_discrete_map={m: MODEL_COLOURS[m.split(" (")[0]]
                                          for m in part["Model"].unique()})
        fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line={"dash": "dash"})
        st.plotly_chart(fig)

    st.subheader("Confusion matrix")
    task = st.radio("Task", ["Sentiment", "Category"], horizontal=True)
    model = st.radio("Model", ["SVM", "KNN", "Naive Bayes"], horizontal=True)
    grid = cm[(cm["Task"] == task) & (cm["Model"] == model)].pivot(
        index="actual", columns="predicted", values="count")
    fig = px.imshow(grid, text_auto=True, aspect="auto", color_continuous_scale=["#FFFFFF", MODEL_COLOURS[model]],
                    labels={"x": "Predicted", "y": "V3 label", "color": "Sentences"})
    st.plotly_chart(fig)
