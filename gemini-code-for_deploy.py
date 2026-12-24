from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="LifeCare vs. Clinics — ABSA Decision Dashboard",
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

LIFECARE_XLSX = Path("LIFECARE_ABSA_HYBRID_V3_RERUN.xlsx")
LIFECARE_SHEET = "Hybrid_V3_ABSA"


@st.cache_data
def load_lifecare_data(uploaded_file=None) -> tuple[pd.DataFrame, str]:
    if uploaded_file is not None:
        name = uploaded_file.name.lower()
        if name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file, sheet_name=LIFECARE_SHEET)
        source = f"Uploaded file ({uploaded_file.name})"
    elif LIFECARE_XLSX.exists():
        df = pd.read_excel(LIFECARE_XLSX, sheet_name=LIFECARE_SHEET)
        source = f"Locked workbook ({LIFECARE_XLSX.name} / {LIFECARE_SHEET})"
    else:
        # Fallback built from your verified Hybrid_V3_ABSA (n = 7,261) category x sentiment counts
        rows = []
        counts = {
            "Location & Parking": (21, 17, 5),
            "Price & Payment": (27, 64, 64),
            "Facility & Environment": (177, 56, 58),
            "Process & Administration": (182, 209, 189),
            "Waiting Time": (86, 237, 296),
            "Medical Service": (216, 526, 294),
            "Staff & Service": (1402, 273, 357),
            "Overall Experience": (989, 889, 627),
        }
        for cat, (pos, neu, neg) in counts.items():
            for sent, n in [("positive", pos), ("neutral", neu), ("negative", neg)]:
                rows.append({"ACD_Aspect_Category": cat, "ASC_Sentiment": sent, "n": n})
        agg = pd.DataFrame(rows)
        expanded = agg.loc[agg.index.repeat(agg["n"])].drop(columns=["n"]).reset_index(drop=True)
        expanded["clinic"] = "LifeCare Clinic"
        return expanded, "Fallback verified counts (n = 7,261)"

    df = df.copy()
    df["clinic"] = "LifeCare Clinic"
    return df, source


@st.cache_data
def build_comparator_df() -> pd.DataFrame:
    # Clearly labeled placeholder peer clinics for demo/deployment until external ABSA sheets are added
    peer_profiles = {
        "Clinic A (Metro Care)": {
            "Overall Experience": (0.48, 0.28, 0.24, 920),
            "Staff & Service": (0.62, 0.19, 0.19, 780),
            "Medical Service": (0.44, 0.36, 0.20, 410),
            "Waiting Time": (0.22, 0.35, 0.43, 300),
            "Process & Administration": (0.38, 0.34, 0.28, 220),
            "Facility & Environment": (0.66, 0.20, 0.14, 160),
            "Price & Payment": (0.25, 0.38, 0.37, 110),
            "Location & Parking": (0.55, 0.28, 0.17, 65),
        },
        "Clinic B (Family Health)": {
            "Overall Experience": (0.55, 0.25, 0.20, 640),
            "Staff & Service": (0.72, 0.15, 0.13, 530),
            "Medical Service": (0.52, 0.30, 0.18, 290),
            "Waiting Time": (0.35, 0.35, 0.30, 180),
            "Process & Administration": (0.45, 0.32, 0.23, 140),
            "Facility & Environment": (0.50, 0.28, 0.22, 95),
            "Price & Payment": (0.42, 0.33, 0.25, 85),
            "Location & Parking": (0.40, 0.35, 0.25, 40),
        },
    }
    records = []
    for clinic, cats in peer_profiles.items():
        for cat, (pos_p, neu_p, neg_p, total) in cats.items():
            pos = int(round(total * pos_p))
            neu = int(round(total * neu_p))
            neg = max(total - pos - neu, 0)
            records.append({
                "clinic": clinic,
                "ACD_Aspect_Category": cat,
                "positive": pos,
                "neutral": neu,
                "negative": neg,
                "total": pos + neu + neg,
                "is_sample_peer": True,
            })
    return pd.DataFrame(records)


def summarize_clinic_df(df: pd.DataFrame, clinic_name: str, is_sample: bool = False) -> pd.DataFrame:
    if "positive" in df.columns and "negative" in df.columns:
        out = df.copy()
        out["clinic"] = clinic_name
        out["total"] = out["positive"] + out["neutral"] + out["negative"]
        out["is_sample_peer"] = is_sample
        return out[["clinic", "ACD_Aspect_Category", "positive", "neutral", "negative", "total", "is_sample_peer"]]

    ct = (
        pd.crosstab(df["ACD_Aspect_Category"], df["ASC_Sentiment"])
        .reindex(CATEGORIES, fill_value=0)
    )
    for col in ["positive", "neutral", "negative"]:
        if col not in ct.columns:
            ct[col] = 0
    ct = ct[["positive", "neutral", "negative"]].reset_index()
    ct["clinic"] = clinic_name
    ct["total"] = ct["positive"] + ct["neutral"] + ct["negative"]
    ct["is_sample_peer"] = is_sample
    return ct[["clinic", "ACD_Aspect_Category", "positive", "neutral", "negative", "total", "is_sample_peer"]]


st.title("🏥 LifeCare Clinic vs. Other Clinics — ABSA Decision Dashboard")
st.caption(
    "Compare aspect-level sentiment (ACD + ASC) to help patients choose a clinic based on personal priorities."
)

with st.sidebar:
    st.header("Data & Filters")
    uploaded_lc = st.file_uploader("Upload LifeCare ABSA (.xlsx or .csv)", type=["xlsx", "csv"])
    uploaded_peers = st.file_uploader(
        "Optional peer clinics summary CSV (clinic, ACD_Aspect_Category, positive, neutral, negative)",
        type=["csv"],
    )

    lc_raw, lc_source = load_lifecare_data(uploaded_lc)
    lc_sum = summarize_clinic_df(lc_raw, "LifeCare Clinic", is_sample=False)

    if uploaded_peers is not None:
        peers_raw = pd.read_csv(uploaded_peers)
        peers_raw["total"] = peers_raw["positive"] + peers_raw["neutral"] + peers_raw["negative"]
        peers_raw["is_sample_peer"] = False
        peer_sum = peers_raw
        peer_note = f"Uploaded peer CSV ({uploaded_peers.name})"
    else:
        peer_sum = build_comparator_df()
        peer_note = "Sample comparator clinics (placeholder data for demo)"

    all_sum = pd.concat([lc_sum, peer_sum], ignore_index=True)
    all_sum["pos_pct"] = np.where(all_sum["total"] > 0, all_sum["positive"] / all_sum["total"] * 100, 0.0)
    all_sum["neg_pct"] = np.where(all_sum["total"] > 0, all_sum["negative"] / all_sum["total"] * 100, 0.0)
    # Net sentiment score (-100 to +100)
    all_sum["net_score"] = all_sum["pos_pct"] - all_sum["neg_pct"]

    available_clinics = list(dict.fromkeys(all_sum["clinic"]))
    selected_clinics = st.multiselect(
        "Select clinics to compare",
        options=available_clinics,
        default=available_clinics,
    )

    st.subheader("Patient Priority Weights")
    weights = {}
    for cat in CATEGORIES:
        weights[cat] = st.slider(cat, 0, 5, 3 if cat != "Location & Parking" else 1)

st.info(f"**LifeCare source:** {lc_source} | **Comparators:** {peer_note}", icon="ℹ️")

if not selected_clinics:
    st.warning("Select at least one clinic in the sidebar.")
    st.stop()

filtered = all_sum[all_sum["clinic"].isin(selected_clinics)].copy()

# Weighted decision score per clinic (0-100 scale from net_score)
w_series = pd.Series(weights)
score_rows = []
for clinic, grp in filtered.groupby("clinic"):
    s = grp.set_index("ACD_Aspect_Category")["net_score"].reindex(CATEGORIES).fillna(0.0)
    w = w_series.reindex(CATEGORIES).fillna(0.0)
    denom = w.sum()
    weighted_net = float((s * w).sum() / denom) if denom > 0 else float(s.mean())
    weighted_0_100 = (weighted_net + 100.0) / 2.0
    total_mentions = int(grp["total"].sum())
    overall_pos = float(grp["positive"].sum() / total_mentions * 100) if total_mentions > 0 else 0.0
    overall_neg = float(grp["negative"].sum() / total_mentions * 100) if total_mentions > 0 else 0.0
    score_rows.append({
        "Clinic": clinic,
        "Weighted Choice Score (0–100)": round(weighted_0_100, 1),
        "Net Sentiment": round(weighted_net, 1),
        "Positive %": round(overall_pos, 1),
        "Negative %": round(overall_neg, 1),
        "Aspect Mentions": total_mentions,
    })

ranking_df = pd.DataFrame(score_rows).sort_values("Weighted Choice Score (0–100)", ascending=False)
best_clinic = ranking_df.iloc[0]["Clinic"]

# KPI cards
k1, k2, k3 = st.columns(3)
k1.metric("Top Recommended Clinic", best_clinic)
k2.metric("Highest Choice Score", f"{ranking_df.iloc[0]['Weighted Choice Score (0–100)']} / 100")
lc_row = ranking_df[ranking_df["Clinic"] == "LifeCare Clinic"]
if not lc_row.empty:
    k3.metric("LifeCare Choice Score", f"{lc_row.iloc[0]['Weighted Choice Score (0–100)']} / 100")
else:
    k3.metric("Clinics Compared", str(len(selected_clinics)))

tab1, tab2, tab3 = st.tabs(["Recommendation & Radar", "Category-by-Category", "Data Table"])

with tab1:
    c_left, c_right = st.columns([1, 1.2])
    with c_left:
        st.subheader("Patient Choice Ranking")
        st.dataframe(ranking_df, use_container_width=True, hide_index=True)

    with c_right:
        st.subheader("Aspect Net Sentiment Profile (-100 to +100)")
        fig = go.Figure()
        for clinic in selected_clinics:
            sub = filtered[filtered["clinic"] == clinic].set_index("ACD_Aspect_Category").reindex(CATEGORIES)
            vals = sub["net_score"].fillna(0).tolist()
            fig.add_trace(go.Scatterpolar(
                r=vals + [vals[0]],
                theta=CATEGORIES + [CATEGORIES[0]],
                fill="toself",
                name=clinic,
            ))
        fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[-100, 100])), height=430)
        st.plotly_chart(fig, use_container_width=True)

with tab2:
    metric_choice = st.radio(
        "Comparison metric",
        ["pos_pct", "neg_pct", "net_score"],
        format_func=lambda m: {
            "pos_pct": "Positive Share (%)",
            "neg_pct": "Negative Share (%)",
            "net_score": "Net Sentiment (Pos% - Neg%)",
        }[m],
        horizontal=True,
    )
    fig_bar = px.bar(
        filtered,
        x="ACD_Aspect_Category",
        y=metric_choice,
        color="clinic",
        barmode="group",
        labels={"ACD_Aspect_Category": "Aspect Category", "clinic": "Clinic"},
        height=440,
    )
    fig_bar.update_layout(xaxis_tickangle=-25)
    st.plotly_chart(fig_bar, use_container_width=True)

with tab3:
    st.dataframe(
        filtered[["clinic", "ACD_Aspect_Category", "positive", "neutral", "negative", "total", "pos_pct", "neg_pct", "net_score"]],
        use_container_width=True,
        hide_index=True,
    )