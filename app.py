"""
House Price Prediction — Streamlit application
Run: streamlit run app.py

Keep House_Price.csv in the same folder as this file.
The model is trained once per Streamlit process from the supplied CSV using
the preprocessing and tuned Random Forest settings documented in the notebook.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------
# Page configuration and visual system
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PALETTE = {
    "bg": "#080D19",
    "panel": "#111B2E",
    "panel_alt": "#16243B",
    "text": "#ff9500d1",
    "muted": "#9AABC4",
    "cyan": "#43D9E8",
    "violet": "#9B8CFF",
    "line": "rgba(151, 181, 220, .16)",
}

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {{
      --bg: {PALETTE["bg"]};
      --panel: {PALETTE["panel"]};
      --text: {PALETTE["text"]};
      --muted: {PALETTE["muted"]};
      --cyan: {PALETTE["cyan"]};
      --violet: {PALETTE["violet"]};
    }}
    html, body, [data-testid="stAppViewContainer"] {{
      background:
        radial-gradient(ellipse at 12% 0%, rgba(67,217,232,.12), transparent 34%),
        radial-gradient(ellipse at 92% 12%, rgba(155,140,255,.13), transparent 30%),
        var(--bg);
      color: var(--text);
      font-family: 'DM Sans', sans-serif;
    }}
    [data-testid="stHeader"] {{ background: rgba(8,13,25,.72); }}
    [data-testid="stMainBlockContainer"] {{
      max-width: 1440px; padding-top: 1.7rem; padding-bottom: 3rem;
    }}
    h1, h2, h3, [data-testid="stMetricValue"] {{
      font-family: 'Space Grotesk', sans-serif !important;
      color: var(--text) !important;
    }}
    p, label, [data-testid="stMarkdownContainer"] {{ color: var(--text); }}
    .hero {{
      position: relative; overflow: hidden; padding: 2.1rem 2.2rem;
      border: 1px solid rgba(67,217,232,.24); border-radius: 24px;
      background: linear-gradient(115deg, rgba(17,27,46,.97), rgba(20,35,59,.88));
      box-shadow: 0 18px 60px rgba(0,0,0,.25);
      margin-bottom: 1.25rem;
    }}
    .hero:after {{
      content: ""; position: absolute; width: 280px; height: 280px;
      right: -75px; top: -145px; border-radius: 50%;
      border: 1px solid rgba(67,217,232,.22);
      box-shadow: 0 0 0 28px rgba(67,217,232,.035), 0 0 0 58px rgba(155,140,255,.035);
    }}
    .eyebrow {{
      color: var(--cyan); text-transform: uppercase; letter-spacing: .18em;
      font-size: .72rem; font-weight: 700;
    }}
    .hero h1 {{ font-size: clamp(2rem, 4vw, 3.25rem); margin: .45rem 0 .3rem; }}
    .hero p {{ color: var(--muted); max-width: 720px; margin: 0; }}
    .section-label {{
      color: var(--cyan); text-transform: uppercase; letter-spacing: .13em;
      font-size: .72rem; font-weight: 700; margin: .4rem 0 .65rem;
    }}
    .glass-card {{
      background: linear-gradient(145deg, rgba(22,36,59,.92), rgba(15,25,42,.96));
      border: 1px solid var(--line); border-radius: 18px;
      padding: 1.1rem 1.25rem; min-height: 105px;
    }}
    .metric-caption {{ color: var(--muted); font-size: .78rem; }}
    .metric-number {{ color: var(--text); font: 700 1.65rem 'Space Grotesk'; margin-top: .25rem; }}
    div[data-testid="stForm"] {{
      background: rgba(17,27,46,.72); border: 1px solid var(--line);
      padding: 1.2rem 1.25rem; border-radius: 20px;
    }}
    div[data-baseweb="input"] > div, div[data-baseweb="select"] > div,
    div[data-baseweb="textarea"] > div {{
      background: #0C1526 !important; border: 1px solid rgba(151,181,220,.25) !important;
      border-radius: 10px !important; color: var(--text) !important;
    }}
    input, textarea {{ color: var(--text) !important; }}
    div[data-testid="stButton"] button, div[data-testid="stFormSubmitButton"] button {{
      background: linear-gradient(100deg, #27BFD2, #7770E8);
      color: #07111F; border: 0; border-radius: 11px;
      font-weight: 700; min-height: 2.8rem; transition: transform .18s ease, filter .18s ease;
    }}
    div[data-testid="stButton"] button:hover, div[data-testid="stFormSubmitButton"] button:hover {{
      filter: brightness(1.12); transform: translateY(-1px);
    }}
    [data-testid="stAlert"] {{ border-radius: 12px; }}
    hr {{ border-color: var(--line); }}
    footer {{ visibility: hidden; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Training data and model — mirrors the notebook's feature preparation
# ---------------------------------------------------------------------
DATA_PATH = Path(__file__).resolve().parent / "House_Price.csv"
REQUIRED_COLUMNS = [
    "POSTED_BY", "UNDER_CONSTRUCTION", "RERA", "BHK_NO.", "BHK_OR_RK",
    "SQUARE_FT", "READY_TO_MOVE", "RESALE", "ADDRESS", "LONGITUDE",
    "LATITUDE", "TARGET(PRICE_IN_LACS)",
]
NUMERIC_TO_SCALE = [
    "SQUARE_FT", "BHK_NO.", "SQUARE_FT_log", "LONGITUDE", "LATITUDE"
]


@st.cache_resource(show_spinner="Preparing the house-price model…")
def train_model(csv_bytes: bytes):
    """Train the notebook's tuned RF once and retain its preprocessing metadata."""
    data = pd.read_csv(BytesIO(csv_bytes))

    missing = [col for col in REQUIRED_COLUMNS if col not in data.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")

    data = data[REQUIRED_COLUMNS].dropna().drop_duplicates().copy()
    if data.empty:
        raise ValueError("The CSV has no usable rows after removing missing/duplicate records.")

    # Create log features before IQR capping, matching the notebook's order.
    data["SQUARE_FT_log"] = np.log1p(data["SQUARE_FT"].clip(lower=0))
    target_log = np.log1p(data["TARGET(PRICE_IN_LACS)"].clip(lower=0))

    # The notebook extracts the city from the final comma-separated address part.
    data["CITY"] = data["ADDRESS"].astype(str).apply(
        lambda address: address.split(",")[-1].strip()
    )
    top_cities = data["CITY"].value_counts().head(15).index.tolist()
    data["CITY"] = data["CITY"].where(data["CITY"].isin(top_cities), "Other")

    # Preserve the notebook's IQR treatment on original area and target columns.
    area_q1, area_q3 = data["SQUARE_FT"].quantile([0.25, 0.75])
    area_iqr = area_q3 - area_q1
    area_bounds = (
        float(area_q1 - 1.5 * area_iqr),
        float(area_q3 + 1.5 * area_iqr),
    )

    for column in ["SQUARE_FT", "TARGET(PRICE_IN_LACS)"]:
        q1, q3 = data[column].quantile([0.25, 0.75])
        iqr = q3 - q1
        data[column] = data[column].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)

    encoded = pd.get_dummies(
        data,
        columns=["POSTED_BY", "BHK_OR_RK", "CITY"],
        drop_first=True,
    )

    scaler = StandardScaler()
    encoded[NUMERIC_TO_SCALE] = scaler.fit_transform(encoded[NUMERIC_TO_SCALE])

    X = encoded.drop(
        columns=["ADDRESS", "TARGET(PRICE_IN_LACS)", "TARGET(PRICE_IN_LACS)_log"],
        errors="ignore",
    )
    feature_columns = X.columns.tolist()

    # Tuned Random Forest parameters recorded in the notebook conclusion.
    model = RandomForestRegressor(
        n_estimators=150,
        max_depth=15,
        max_features=None,
        min_samples_leaf=1,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X, target_log)

    metadata = {
        "model": model,
        "scaler": scaler,
        "feature_columns": feature_columns,
        "top_cities": top_cities,
        "posters": sorted(data["POSTED_BY"].astype(str).unique().tolist()),
        "bhk_types": sorted(data["BHK_OR_RK"].astype(str).unique().tolist()),
        "area_median": float(data["SQUARE_FT"].median()),
        "area_bounds": area_bounds,
        "bhk_median": int(max(1, round(data["BHK_NO."].median()))),
        "longitude_median": float(data["LONGITUDE"].median()),
        "latitude_median": float(data["LATITUDE"].median()),
        "rows": len(data),
        "price_median": float(np.expm1(target_log).median()),
    }
    return metadata


def make_prediction_row(form_values: dict, metadata: dict) -> pd.DataFrame:
    """Build and encode one row, then align it to the model's training columns."""
    # The source CSV appears to store latitude-like values in LONGITUDE and
    # longitude-like values in LATITUDE. This mapping preserves notebook behavior.
    row = {
        "POSTED_BY": form_values["posted_by"],
        "UNDER_CONSTRUCTION": int(form_values["status"] == "Under construction"),
        "RERA": int(form_values["rera"]),
        "BHK_NO.": int(form_values["bhk"]),
        "BHK_OR_RK": form_values["bhk_type"],
        "SQUARE_FT": float(np.clip(
            form_values["area"], *metadata["area_bounds"]
        )),
        "READY_TO_MOVE": int(form_values["status"] == "Ready to move"),
        "RESALE": int(form_values["resale"]),
        "ADDRESS": form_values["city"],
        "LONGITUDE": float(form_values["latitude"]),   # matches source column values
        "LATITUDE": float(form_values["longitude"]),   # matches source column values
        "SQUARE_FT_log": float(np.log1p(max(0, form_values["area"]))),
        "CITY": form_values["city"],
    }

    frame = pd.DataFrame([row])
    frame["CITY"] = frame["CITY"].where(
        frame["CITY"].isin(metadata["top_cities"]), "Other"
    )
    frame = pd.get_dummies(
        frame, columns=["POSTED_BY", "BHK_OR_RK", "CITY"], drop_first=True
    )

    # Apply the exact scaler fitted on the training data.
    for col in NUMERIC_TO_SCALE:
        if col not in frame.columns:
            frame[col] = 0.0
    frame[NUMERIC_TO_SCALE] = metadata["scaler"].transform(frame[NUMERIC_TO_SCALE])

    # Align missing one-hot columns and discard any unexpected columns.
    frame = frame.reindex(columns=metadata["feature_columns"], fill_value=0)
    return frame


# ---------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">House Price Predictor· Property Intelligence</div>
      <h1>Find the value behind every address.</h1>
      <p>A data-driven estimate of residential property value, powered by the
      tuned Random Forest model from your House Price Prediction notebook.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Load the local CSV file directly (Uploader removed).
if DATA_PATH.exists():
    csv_bytes = DATA_PATH.read_bytes()
else:
    st.error("House_Price.csv was not found. Please place it beside app.py.")
    st.stop()

try:
    metadata = train_model(csv_bytes)
except Exception as exc:
    st.error(f"Could not prepare the prediction model: {exc}")
    st.stop()

# Compact dataset context cards.
m1, m2, m3 = st.columns(3)
for col, caption, value in [
    (m1, "TRAINING LISTINGS", f'{metadata["rows"]:,}'),
    (m2, "MEDIAN LIST PRICE", f'₹{metadata["price_median"]:,.1f} L'),
    (m3, "MODEL", "Random Forest"),
]:
    with col:
        st.markdown(
            f'<div class="glass-card"><div class="metric-caption">{caption}</div>'
            f'<div class="metric-number">{value}</div></div>',
            unsafe_allow_html=True,
        )

st.write("")
left, right = st.columns([1.25, 0.85], gap="large")

with left:
    st.markdown('<div class="section-label">01 / Property configuration</div>', unsafe_allow_html=True)
    with st.form("property_prediction_form"):
        c1, c2 = st.columns(2)
        with c1:
            poster = st.selectbox("Listed by", metadata["posters"])
            bhk = st.number_input(
                "Number of BHK", min_value=1, max_value=20,
                value=metadata["bhk_median"], step=1,
            )
            bhk_type = st.selectbox("Configuration", metadata["bhk_types"])
            area = st.number_input(
                "Property area (sq. ft.)", min_value=1.0, max_value=100000000.0,
                value=float(max(1, metadata["area_median"])), step=50.0,
            )
        with c2:
            status = st.radio(
                "Construction status",
                ["Ready to move", "Under construction"],
                horizontal=False,
            )
            rera = st.selectbox("RERA registered", ["Yes", "No"])
            resale = st.selectbox("Property type", ["Resale", "New sale"])

        st.markdown('<div class="section-label">02 / Location coordinates</div>', unsafe_allow_html=True)
        st.caption(
            "Select a city represented in the training data. Coordinate labels follow "
            "the source dataset's apparent column reversal to preserve model compatibility."
        )
        city = st.selectbox(
            "City",
            metadata["top_cities"] + (["Other"] if "Other" not in metadata["top_cities"] else []),
        )
        c3, c4 = st.columns(2)
        with c3:
            latitude = st.number_input(
                "Latitude", value=float(metadata["longitude_median"]),
                format="%.6f", help="Mapped to the dataset's LONGITUDE field, matching its observed values."
            )
        with c4:
            longitude = st.number_input(
                "Longitude", value=float(metadata["latitude_median"]),
                format="%.6f", help="Mapped to the dataset's LATITUDE field, matching its observed values."
            )

        submitted = st.form_submit_button("✦  Estimate property value", use_container_width=True)

with right:
    st.markdown('<div class="section-label">Live estimate</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="glass-card" style="min-height:260px;">
          <div class="metric-caption">YOUR PROPERTY VALUATION</div>
          <div style="font-size:2.2rem;margin:1rem 0 .4rem;">🏙️</div>
          <div style="font:600 1.1rem 'Space Grotesk';">Ready when you are</div>
          <p style="color:#9AABC4;font-size:.9rem;margin-top:.55rem;">
            Complete the property details and run the estimate to see the
            model-generated price in Indian lakhs and crores.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    st.markdown(
        """
        <div class="glass-card">
          <div class="metric-caption">MODEL NOTES</div>
          <p style="font-size:.9rem;margin:.5rem 0 0;">
            Random Forest · 150 trees · max depth 15<br>
            Output is converted back from the notebook's log-price scale.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

if submitted:
    form_values = {
        "posted_by": poster,
        "bhk": bhk,
        "bhk_type": bhk_type,
        "area": area,
        "status": status,
        "rera": rera == "Yes",
        "resale": resale == "Resale",
        "city": city,
        "latitude": latitude,
        "longitude": longitude,
    }

    try:
        input_row = make_prediction_row(form_values, metadata)
        predicted_log_price = float(metadata["model"].predict(input_row)[0])
        predicted_lacs = max(0.0, float(np.expm1(predicted_log_price)))
        predicted_crores = predicted_lacs / 100.0

        st.markdown("---")
        st.markdown('<div class="section-label">03 / Prediction result</div>', unsafe_allow_html=True)
        result_col, detail_col = st.columns([1.2, 1])
        with result_col:
            st.markdown(
                f"""
                <div class="glass-card" style="border-color:rgba(67,217,232,.42);">
                  <div class="metric-caption">ESTIMATED PROPERTY PRICE</div>
                  <div style="font:700 clamp(2rem,4vw,3rem) 'Space Grotesk';
                              color:#43D9E8;margin:.45rem 0;">
                    ₹{predicted_lacs:,.2f} L
                  </div>
                  <div style="color:#9AABC4;">Approximately ₹{predicted_crores:,.2f} crore</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with detail_col:
            st.markdown(
                f"""
                <div class="glass-card">
                  <div class="metric-caption">PROPERTY SUMMARY</div>
                  <div style="font:600 1rem 'Space Grotesk';margin:.45rem 0;">
                    {bhk} {bhk_type} · {area:,.0f} sq. ft.
                  </div>
                  <div style="color:#9AABC4;font-size:.9rem;">
                    {city} · {status}<br>
                    {'RERA registered' if rera == 'Yes' else 'Not RERA registered'} ·
                    {'Resale' if resale == 'Resale' else 'New sale'}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.caption(
            "This is a machine-learning estimate based on patterns in the supplied dataset, "
            "not a certified valuation or a guaranteed market price."
        )
    except Exception as exc:
        st.error(f"Prediction could not be generated: {exc}")

st.markdown("---")
st.markdown(
    '<p style="color:#71839F;text-align:center;font-size:.78rem;">'
    'HOUSE PRICE PREDICTOR · PROPERTY INTELLIGENCE</p>',
    unsafe_allow_html=True,
)