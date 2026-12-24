from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

st.set_page_config(
    page_title="LifeCare vs. Clinics — ABSA & ML Decision Dashboard",
    page_icon="🏥",
    layout="wide",
)

CATEGORIES = [
    "Overall Experience",
    "Staff & Service",
    "Medical Service",
    "Waiting Time",
    "Process & Administration",
    "Facility & Environment",
    "Price & Payment",
    "Location & Parking",
]

DEFAULT_RAW_CANDIDATES = [
    Path("LIFECARE_ABSA_HYBRID_V3_RERUN.xlsx"),
    Path("LIFECARE_ABSA_ANALYSIS_OUTPUT.xlsx"),
    Path("LIFECARE_ABSA_DATA.csv"),
]


def _pick_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def normalize_raw_df(df: pd.DataFrame, default_clinic: str = "LifeCare Clinic") -> pd.DataFrame:
    out = df.copy()

    clinic_col = _pick_col(out, ["clinic", "clinic_name", "provider"])
    out["Clinic"] = out[clinic_col].fillna(default_clinic).astype(str) if clinic_col else default_clinic

    review_col = _pick_col(out, ["review_id", "review_no", "id"])
    out["Review_ID"] = out[review_col].astype(str) if review_col else out.index.astype(str)

    date_col = _pick_col(out, ["reviewed_date", "date", "review_date"])
    if date_col:
        dt = pd.to_datetime(out[date_col], errors="coerce")
        out["Reviewed_Date"] = dt
        out["Year"] = dt.dt.year.fillna(2024).astype(int)
    else:
        out["Reviewed_Date"] = pd.NaT
        out["Year"] = 2024

    rating_col = _pick_col(out, ["rating", "stars", "score"])
    if rating_col:
        out["Rating"] = pd.to_numeric(out[rating_col], errors="coerce").fillna(4).clip(1, 5).round().astype(int)
    else:
        out["Rating"] = 4

    text_col = _pick_col(out, ["sentence", "review_text", "text", "review", "comment"])
    out["Sentence"] = out[text_col].fillna("").astype(str) if text_col else ""

    term_col = _pick_col(out, ["ate_aspect_term", "aspect_term", "aspect", "term"])
    out["Aspect_Term"] = out[term_col].fillna("general").astype(str) if term_col else "general"

    cat_col = _pick_col(out, ["acd_aspect_category", "aspect_category", "category"])
    if cat_col:
        out["Aspect_Category"] = out[cat_col].fillna("Overall Experience").astype(str)
    else:
        # Lightweight keyword fallback for raw review files without ACD labels
        def infer_cat(txt: str) -> str:
            t = txt.lower()
            if any(k in t for k in ["wait", "queue", "delay", "slow", "hour"]):
                return "Waiting Time"
            if any(k in t for k in ["price", "cost", "bill", "charge", "expensive", "fee"]):
                return "Price & Payment"
            if any(k in t for k in ["park", "location", "mrt", "lrt", "address", "access"]):
                return "Location & Parking"
            if any(k in t for k in ["doctor", "dentist", "scan", "xray", "blood", "diagnos", "medical"]):
                return "Medical Service"
            if any(k in t for k in ["nurse", "staff", "reception", "counter", "friendly", "rude"]):
                return "Staff & Service"
            if any(k in t for k in ["clean", "room", "toilet", "facility", "comfort", "aircond"]):
                return "Facility & Environment"
            if any(k in t for k in ["register", "admin", "process", "appointment", "system", "form"]):
                return "Process & Administration"
            return "Overall Experience"
        out["Aspect_Category"] = out["Sentence"].map(infer_cat)

    sent_col = _pick_col(out, ["asc_sentiment", "sentiment", "polarity"])
    if sent_col:
        s = out[sent_col].astype(str).str.strip().str.lower()
        out["Sentiment"] = s.map({
            "positive": "Positive", "pos": "Positive",
            "neutral": "Neutral", "neu": "Neutral",
            "negative": "Negative", "neg": "Negative",
        }).fillna("Neutral")
    else:
        out["Sentiment"] = np.where(out["Rating"] >= 4, "Positive", np.where(out["Rating"] == 3, "Neutral", "Negative"))

    pol_col = _pick_col(out, ["polarity_score", "asc_confidence", "confidence"])
    if pol_col:
        out["Polarity_Score"] = pd.to_numeric(out[pol_col], errors="coerce").fillna(0.0)
    else:
        out["Polarity_Score"] = out["Sentiment"].map({"Positive": 1.0, "Neutral": 0.0, "Negative": -1.0})

    return out


@st.cache_data(show_spinner=False)
def load_raw_dataset(uploaded_file, default_clinic: str) -> tuple[pd.DataFrame, str]:
    if uploaded_file is not None:
        name = uploaded_file.name.lower()
        if name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
            src = f"Uploaded CSV ({uploaded_file.name})"
        else:
            xl = pd.ExcelFile(uploaded_file)
            sheet = "Hybrid_V3_ABSA" if "Hybrid_V3_ABSA" in xl.sheet_names else xl.sheet_names[0]
            df = pd.read_excel(uploaded_file, sheet_name=sheet)
            src = f"Uploaded Excel ({uploaded_file.name} / {sheet})"
        return normalize_raw_df(df, default_clinic), src

    for cand in DEFAULT_RAW_CANDIDATES:
        if cand.exists():
            if cand.suffix.lower() == ".csv":
                df = pd.read_csv(cand)
                src = f"Local raw file ({cand.name})"
            else:
                xl = pd.ExcelFile(cand)
                sheet = "Hybrid_V3_ABSA" if "Hybrid_V3_ABSA" in xl.sheet_names else xl.sheet_names[0]
                df = pd.read_excel(cand, sheet_name=sheet)
                src = f"Local raw file ({cand.name} / {sheet})"
            return normalize_raw_df(df, default_clinic), src

    # Fallback sample raw rows only if no file exists in repo/upload
    sample = pd.DataFrame({
        "Review_ID": [f"R{i}" for i in range(1, 25)],
        "Rating": [5, 4, 2, 3, 5, 1, 4, 3] * 3,
        "Sentence": [
            "Friendly nurses and clean clinic", "Good doctor consultation", "Long waiting time at counter",
            "Average registration process", "Very reasonable fee", "Parking is very hard",
            "Smooth follow-up", "Okay overall experience",
        ] * 3,
        "Aspect_Term": ["nurses", "doctor", "waiting time", "registration", "fee", "parking", "follow-up", "overall"] * 3,
        "Aspect_Category": CATEGORIES * 3,
        "Sentiment": ["Positive", "Positive", "Negative", "Neutral", "Positive", "Negative", "Positive", "Neutral"] * 3,
    })
    return normalize_raw_df(sample, default_clinic), "Fallback demo raw sample (upload raw file for real run)"


@st.cache_data(show_spinner=False)
def build_sample_peer_raw() -> pd.DataFrame:
    rows = []
    specs = {
        "Clinic A (Metro Care)": [("Staff & Service", "Positive", 45), ("Waiting Time", "Negative", 35), ("Medical Service", "Positive", 30), ("Price & Payment", "Negative", 25)],
        "Clinic B (Family Health)": [("Staff & Service", "Positive", 55), ("Waiting Time", "Neutral", 30), ("Medical Service", "Positive", 40), ("Price & Payment", "Positive", 28)],
    }
    idx = 0
    for clinic, items in specs.items():
        for cat, sent, n in items:
            for _ in range(n):
                idx += 1
                rows.append({
                    "Clinic": clinic,
                    "Review_ID": f"{clinic[:6]}_{idx}",
                    "Rating": 5 if sent == "Positive" else (3 if sent == "Neutral" else 2),
                    "Year": 2024,
                    "Sentence": f"{cat} feedback at {clinic}",
                    "Aspect_Term": cat.lower(),
                    "Aspect_Category": cat,
                    "Sentiment": sent,
                    "Polarity_Score": 1.0 if sent == "Positive" else (0.0 if sent == "Neutral" else -1.0),
                })
    return pd.DataFrame(rows)


@st.cache_resource(show_spinner=False)
def train_and_eval_models(df_train: pd.DataFrame):
    X = (df_train["Aspect_Category"] + " : " + df_train["Aspect_Term"] + " | " + df_train["Sentence"]).values
    y = df_train["Sentiment"].values
    groups = df_train["Review_ID"].values

    specs = {
        "SVM (LinearSVC)": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=12000, sublinear_tf=True)),
            ("clf", CalibratedClassifierCV(LinearSVC(class_weight="balanced", random_state=42), cv=2)),
        ]),
        "KNN (Cosine)": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=10000, sublinear_tf=True)),
            ("clf", KNeighborsClassifier(n_neighbors=7, metric="cosine", weights="distance")),
        ]),
        "Naive Bayes (ComplementNB)": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=12000, sublinear_tf=True)),
            ("clf", ComplementNB(alpha=0.5)),
        ]),
    }

    metrics = []
    fitted = {}
    unique_classes = np.unique(y)
    can_cv = len(df_train) >= 15 and len(unique_classes) >= 2

    for name, pipe in specs.items():
        if can_cv:
            n_groups = pd.Series(groups).nunique()
            min_cls = pd.Series(y).value_counts().min()
            if n_groups >= 3 and min_cls >= 3:
                splitter = StratifiedGroupKFold(n_splits=min(5, n_groups))
                splits = list(splitter.split(X, y, groups))
            else:
                splitter = StratifiedKFold(n_splits=min(3, int(min_cls)))
                splits = list(splitter.split(X, y))

            oof_pred = np.empty(len(y), dtype=object)
            for tr, va in splits:
                pipe.fit(X[tr], y[tr])
                oof_pred[va] = pipe.predict(X[va])
            acc = accuracy_score(y, oof_pred) * 100
            mf1 = f1_score(y, oof_pred, average="macro", zero_division=0) * 100
        else:
            acc, mf1 = np.nan, np.nan

        pipe.fit(X, y)
        fitted[name] = pipe
        metrics.append({"Model": name, "CV Accuracy (%)": round(acc, 2) if pd.notna(acc) else None, "CV Macro-F1 (%)": round(mf1, 2) if pd.notna(mf1) else None})

    return fitted, pd.DataFrame(metrics)


# ------------------------------------------------------------------------------
# SIDEBAR: RAW DATA & FILTERS
# ------------------------------------------------------------------------------
st.sidebar.header("📂 Raw Data Inputs")
lc_upload = st.sidebar.file_uploader("Upload LifeCare raw file (.xlsx / .csv)", type=["xlsx", "csv"])
peer_upload = st.sidebar.file_uploader("Upload other clinics raw file (.xlsx / .csv)", type=["xlsx", "csv"])

lc_df, lc_src = load_raw_dataset(lc_upload, "LifeCare Clinic")
if peer_upload is not None:
    peer_df, peer_src = load_raw_dataset(peer_upload, "Other Clinic")
    is_sample_peers = False
else:
    peer_df = build_sample_peer_raw()
    peer_src = "Sample comparator raw data (placeholder)"
    is_sample_peers = True

combined_df = pd.concat([lc_df, peer_df], ignore_index=True)

st.sidebar.header("🔍 Filters")
clinic_opts = list(dict.fromkeys(combined_df["Clinic"]))
sel_clinics = st.sidebar.multiselect("Clinics", clinic_opts, default=clinic_opts)

cat_opts = sorted(combined_df["Aspect_Category"].unique())
sel_cats = st.sidebar.multiselect("Categories", cat_opts, default=cat_opts)

yr_min, yr_max = int(combined_df["Year"].min()), int(combined_df["Year"].max())
sel_years = st.sidebar.slider("Year Range", yr_min, yr_max, (yr_min, yr_max)) if yr_min < yr_max else (yr_min, yr_max)

sel_ratings = st.sidebar.pills("Star Ratings", [1, 2, 3, 4, 5], default=[1, 2, 3, 4, 5], selection_mode="multi")

st.sidebar.header("⚖️ Patient Choice Weights")
weights = {c: st.sidebar.slider(c, 0, 5, 3 if c != "Location & Parking" else 1) for c in CATEGORIES}

filtered = combined_df[
    combined_df["Clinic"].isin(sel_clinics)
    & combined_df["Aspect_Category"].isin(sel_cats)
    & combined_df["Year"].between(sel_years[0], sel_years[1])
    & combined_df["Rating"].isin(sel_ratings)
].copy()

# ------------------------------------------------------------------------------
# HEADER & KPIs
# ------------------------------------------------------------------------------
st.title("🏥 LifeCare vs. Other Clinics — Raw-Data ABSA & ML Dashboard")
st.caption(f"LifeCare: {lc_src} | Comparators: {peer_src}")

if filtered.empty:
    st.warning("No rows match the current filters.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Rows", f"{len(filtered):,}")
c2.metric("Unique Reviews", f"{filtered['Review_ID'].nunique():,}")
c3.metric("Positive Share", f"{(filtered['Sentiment'] == 'Positive').mean() * 100:.1f}%")
c4.metric("Negative Share", f"{(filtered['Sentiment'] == 'Negative').mean() * 100:.1f}%")

# ------------------------------------------------------------------------------
# TABS
# ------------------------------------------------------------------------------
tab_pre, tab_post, tab_models, tab_choice = st.tabs([
    "1️⃣ EDA Before ABSA (Raw)",
    "2️⃣ EDA After ABSA (Aspects)",
    "3️⃣ Models (SVM, KNN, NB)",
    "4️⃣ Clinic Choice Conclusion",
])

with tab_pre:
    st.subheader("Raw Review-Level EDA (Before ABSA)")
    raw_reviews = filtered.drop_duplicates(subset=["Clinic", "Review_ID"])
    col_a, col_b = st.columns(2)
    with col_a:
        fig_rat = px.histogram(raw_reviews, x="Rating", color="Clinic", barmode="group", title="Star Rating Distribution by Clinic")
        st.plotly_chart(fig_rat, use_container_width=True)
    with col_b:
        raw_reviews = raw_reviews.copy()
        raw_reviews["Char_Len"] = raw_reviews["Sentence"].str.len()
        fig_len = px.box(raw_reviews, x="Clinic", y="Char_Len", title="Review Text Length (Characters)")
        st.plotly_chart(fig_len, use_container_width=True)

    missing_tbl = pd.DataFrame({
        "Column": filtered.columns,
        "Missing_Rows": [int(filtered[col].isna().sum()) for col in filtered.columns],
    })
    st.dataframe(missing_tbl, use_container_width=True, hide_index=True)

with tab_post:
    st.subheader("Aspect-Level EDA (After ABSA)")
    col_c, col_d = st.columns(2)
    with col_c:
        cat_ct = filtered.groupby(["Aspect_Category", "Sentiment"]).size().reset_index(name="Count")
        fig_cat = px.bar(
            cat_ct, x="Count", y="Aspect_Category", color="Sentiment", orientation="h",
            title="Category × Sentiment Counts",
            color_discrete_map={"Positive": "#2ecc71", "Neutral": "#95a5a6", "Negative": "#e74c3c"},
        )
        fig_cat.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_cat, use_container_width=True)
    with col_d:
        yr_ct = filtered.groupby(["Year", "Sentiment"]).size().reset_index(name="Count")
        fig_yr = px.bar(
            yr_ct, x="Year", y="Count", color="Sentiment",
            title="Annual Aspect Sentiment Trend",
            color_discrete_map={"Positive": "#2ecc71", "Neutral": "#95a5a6", "Negative": "#e74c3c"},
        )
        st.plotly_chart(fig_yr, use_container_width=True)

    terms_tbl = (
        filtered.groupby(["Clinic", "Aspect_Category", "Aspect_Term"])
        .agg(Mentions=("Sentiment", "count"), Avg_Polarity=("Polarity_Score", "mean"))
        .reset_index()
        .sort_values("Mentions", ascending=False)
    )
    st.dataframe(terms_tbl.head(50), use_container_width=True, hide_index=True)

with tab_models:
    st.subheader("SVM, KNN & Naive Bayes Benchmark + Live Predictor")
    models, perf_df = train_and_eval_models(filtered)
    st.dataframe(perf_df, use_container_width=True, hide_index=True)

    with st.form("live_pred_form"):
        p1, p2 = st.columns(2)
        model_choice = p1.selectbox("Model", list(models.keys()))
        cat_choice = p2.selectbox("Category", cat_opts)
        term_input = st.text_input("Aspect Term", value="waiting time")
        text_input = st.text_area("Review Sentence", value="Doctors were thorough, but waiting time was long.")
        go_pred = st.form_submit_button("Predict Sentiment")

    if go_pred and text_input.strip():
        query = f"{cat_choice} : {term_input} | {text_input}"
        pipe = models[model_choice]
        pred = pipe.predict([query])[0]
        st.success(f"**{model_choice}** predicted: **{pred}**")
        if hasattr(pipe, "predict_proba"):
            probs = pipe.predict_proba([query])[0]
            prob_df = pd.DataFrame({"Sentiment": pipe.classes_, "Probability": probs})
            st.plotly_chart(px.bar(prob_df, x="Sentiment", y="Probability", text_auto=".1%"), use_container_width=True)

with tab_choice:
    st.subheader("Clinic Selection Conclusion")
    if is_sample_peers:
        st.info("Comparator clinics currently use placeholder demo rows. Upload real peer clinic files for a thesis-grade external conclusion.")

    w_series = pd.Series(weights)
    summary_rows = []
    for clinic, grp in filtered.groupby("Clinic"):
        pos = (grp["Sentiment"] == "Positive").mean() * 100
        neg = (grp["Sentiment"] == "Negative").mean() * 100
        cat_net = []
        for cat, w in w_series.items():
            sub = grp[grp["Aspect_Category"] == cat]
            if len(sub) > 0:
                net = ((sub["Sentiment"] == "Positive").mean() - (sub["Sentiment"] == "Negative").mean()) * 100
                cat_net.append((net, w))
        denom = sum(w for _, w in cat_net)
        weighted_net = sum(n * w for n, w in cat_net) / denom if denom > 0 else (pos - neg)
        choice_score = round((weighted_net + 100) / 2, 1)
        summary_rows.append({
            "Clinic": clinic,
            "Choice Score (0-100)": choice_score,
            "Weighted Net Sentiment": round(weighted_net, 1),
            "Positive %": round(pos, 1),
            "Negative %": round(neg, 1),
            "Aspect Rows": len(grp),
        })

    rank_df = pd.DataFrame(summary_rows).sort_values("Choice Score (0-100)", ascending=False)
    st.dataframe(rank_df, use_container_width=True, hide_index=True)

    winner = rank_df.iloc[0]
    st.markdown(
        f"### Conclusion: Choose **{winner['Clinic']}** "
        f"(Choice Score **{winner['Choice Score (0-100)']} / 100**, "
        f"Positive **{winner['Positive %']}%**, Negative **{winner['Negative %']}%**)."
    )

    fig_radar = go.Figure()
    for clinic in sel_clinics:
        grp = filtered[filtered["Clinic"] == clinic]
        vals = []
        for cat in CATEGORIES:
            sub = grp[grp["Aspect_Category"] == cat]
            vals.append(((sub["Sentiment"] == "Positive").mean() - (sub["Sentiment"] == "Negative").mean()) * 100 if len(sub) else 0.0)
        fig_radar.add_trace(go.Scatterpolar(r=vals + [vals[0]], theta=CATEGORIES + [CATEGORIES[0]], fill="toself", name=clinic))
    fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[-100, 100])), height=420)
    st.plotly_chart(fig_radar, use_container_width=True)