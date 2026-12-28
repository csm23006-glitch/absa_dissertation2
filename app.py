"""Aspect-based sentiment dashboard for medical checkup reviews (Hybrid V3)."""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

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

st.set_page_config(page_title="Medical checkup review insights", page_icon="🩺", layout="wide")


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_FILE)
    df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y", errors="coerce")
    df["year"] = df["date"].dt.year.astype("Int64")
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
st.caption("Figures and tabs show LifeCare Bangsar South (Hybrid V3), except Compare places.")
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

tab_aspect, tab_trend, tab_compare, tab_reviews, tab_model = st.tabs(
    ["Aspects", "Trend", "Compare places", "Read reviews", "Model accuracy"]
)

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

with tab_trend:
    yearly = view.groupby(["year", "ASC_Sentiment"]).size().unstack(fill_value=0)
    yearly = yearly.div(yearly.sum(axis=1), axis=0).mul(100).reset_index()
    yearly["year"] = yearly["year"].astype(str)
    long = yearly.melt("year", var_name="Sentiment", value_name="Percent")
    fig = px.line(long, x="year", y="Percent", color="Sentiment", markers=True,
                  color_discrete_map=COLOURS)
    st.plotly_chart(fig)
    st.caption("Years with few reviews can swing sharply.")

with tab_compare:
    other = pd.read_csv(find("compare_places.csv"))
    other["year"] = pd.to_datetime(other["date"], format="%m/%d/%Y").dt.year
    other = other[other["year"].between(*year_range) & other["category"].isin(chosen_cats)]
    if other.empty:
        st.info("No reviews match these filters.")
    else:
        one = other.drop_duplicates(["Place", "review_id"])
        st.dataframe(one.groupby("Place")["Rating"].agg(reviews="size", average_rating="mean").round(2))
        scores = other.groupby(["category", "Place"])["sentiment"].agg(
            net=lambda s: ((s == "positive").mean() - (s == "negative").mean()) * 100,
            mentions="size",
        ).reset_index()
        fig = px.bar(scores, x="category", y="net", color="Place", barmode="group",
                     hover_data=["mentions"], labels={"net": "Net score", "category": ""})
        st.plotly_chart(fig)
        st.caption("Net score = % positive minus % negative sentences. All places are labelled "
                   "by the same classifier, so LifeCare figures differ slightly from the other tabs.")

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

    st.subheader("SVM, KNN and Naive Bayes (5-fold)")
    st.dataframe(pd.read_csv(find("model_cv.csv")), hide_index=True)
    st.caption("Scores show agreement with the Hybrid V3 labels, not with human labels.")
    for name in ("roc_category.png", "roc_sentiment.png"):
        st.image(str(find(name)))
