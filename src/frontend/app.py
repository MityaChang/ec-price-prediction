"""
Built with Streamlit for the HDB ML Engineer Assessment.
With AI assistance
"""
import os
import numpy as np
import requests
import matplotlib.pyplot as plt
import streamlit as st
from scipy.stats import norm

API_BASE = os.getenv("API_URL", "http://localhost:8000")

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="EC Price Predictor",
    page_icon="🏠",
    layout="centered",
)

# ── Header ───────────────────────────────────────────────────────────────────
st.title("🏠 EC Price Predictor")
st.markdown(
    "Predict the price of an **Executive Condominium (EC)** unit in Singapore "
    "at **MOP (5 years)** and **Privatisation (10 years)**."
)
st.divider()

# ── API health check ─────────────────────────────────────────────────────────
@st.cache_data(ttl=30)
def check_api_health():
    try:
        r = requests.get(f"{API_BASE}/health", timeout=3)
        return r.status_code == 200
    except Exception:
        return False

@st.cache_data(ttl=60)
def get_model_metrics():
    """Fetch model RMSE and MAPE from API — used for the distribution chart."""
    try:
        r = requests.get(f"{API_BASE}/model/info", timeout=3)
        if r.status_code == 200:
            return r.json().get("metrics", {})
    except Exception:
        pass
    return {}

api_ok = check_api_health()
if not api_ok:
    st.error(
        "⚠️ Cannot reach the prediction API at `http://localhost:8000`. "
        "Please start it first:\n\n"
        "```\nuvicorn src.api.main:app --host 0.0.0.0 --port 8000\n```"
    )
    st.stop()
else:
    st.success("API is online ✓", icon="✅")

# ── Input form ───────────────────────────────────────────────────────────────
st.subheader("Enter Property Details")

col1, col2 = st.columns(2)

with col1:
    area = st.number_input(
        "Floor Area (sqm)",
        min_value=40.0, max_value=300.0, value=100.0, step=5.0,
        help="The unit's floor area in square metres."
    )

    floor_range = st.selectbox(
        "Floor Range",
        options=["01-05", "06-10", "11-15", "16-20", "21-25", "26-30", "31-35", "36-40"],
        index=1,
        help="Which floor range the unit is on."
    )

    district = st.selectbox(
        "Postal District",
        options=list(range(1, 29)),
        index=18,
        format_func=lambda x: f"District {x:02d}",
        help="Postal district of the property."
    )

    tenure = st.selectbox(
        "Tenure",
        options=["99-year Leasehold", "999-year / Freehold"],
        index=0,
        help="ECs are almost always 99-year leasehold."
    )

with col2:
    market_segment = st.selectbox(
        "Market Segment",
        options=["CCR — Core Central Region", "RCR — Rest of Central Region", "OCR — Outside Central Region"],
        index=2,
        help="Most ECs are in OCR (Outside Central Region)."
    )

    sale_type = st.selectbox(
        "Type of Sale",
        options=["New Sale", "Sub Sale", "Resale"],
        index=2,
        help="New Sale = direct from developer. Resale = from previous owner."
    )

    contract_year = st.number_input(
        "Transaction Year",
        min_value=2019, max_value=2030, value=2024, step=1,
        help="The year of the transaction you want to predict."
    )

st.divider()

# ── Encode inputs ─────────────────────────────────────────────────────────────
floor_map = {
    "01-05": 3, "06-10": 8, "11-15": 13,
    "16-20": 18, "21-25": 23, "26-30": 28,
    "31-35": 33, "36-40": 38,
}
segment_map = {
    "CCR — Core Central Region": 1,
    "RCR — Rest of Central Region": 2,
    "OCR — Outside Central Region": 3,
}
sale_map = {"New Sale": 1, "Sub Sale": 2, "Resale": 3}
tenure_map = {"99-year Leasehold": 99, "999-year / Freehold": 999}

payload = {
    "area": area,
    "floor_mid": floor_map[floor_range],
    "district_num": district,
    "market_segment_code": segment_map[market_segment],
    "type_of_sale_num": sale_map[sale_type],
    "tenure_years": tenure_map[tenure],
    "property_age": 5,
    "contract_year": int(contract_year),
}


# ── Distribution chart ────────────────────────────────────────────────────────
def plot_price_distribution(mop_price: float, priv_price: float, rmse: float):
    """
    Draw a probability distribution chart for both predictions.

    We use a normal distribution curve centred on the predicted price.
    The spread (standard deviation) is based on the model's RMSE.

    Why RMSE as spread?
    RMSE measures the average error magnitude.
    Using it as std deviation means:
      - 68% of actual prices likely fall within ±1 RMSE of our prediction
      - 95% of actual prices likely fall within ±2 RMSE
    This is an approximation — it gives a useful sense of uncertainty.
    """
    std = rmse

    fig, ax = plt.subplots(figsize=(9, 4))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")

    colors = {"mop": "#4C9BE8", "priv": "#F4845F"}

    for label, price, color in [
        ("MOP — 5 Years", mop_price, colors["mop"]),
        ("Privatisation — 10 Years", priv_price, colors["priv"]),
    ]:
        x = np.linspace(price - 3.5 * std, price + 3.5 * std, 400)
        y = norm.pdf(x, loc=price, scale=std)

        # Main curve
        ax.plot(x, y, color=color, linewidth=2, label=f"{label}: SGD ${price:,.0f}")

        # 95% confidence band (±2 std)
        x_95 = np.linspace(price - 2 * std, price + 2 * std, 400)
        y_95 = norm.pdf(x_95, loc=price, scale=std)
        ax.fill_between(x_95, y_95, alpha=0.15, color=color)

        # 68% confidence band (±1 std)
        x_68 = np.linspace(price - std, price + std, 400)
        y_68 = norm.pdf(x_68, loc=price, scale=std)
        ax.fill_between(x_68, y_68, alpha=0.25, color=color)

        # Vertical line at prediction
        ax.axvline(price, color=color, linestyle="--", linewidth=1.2, alpha=0.8)

    # Formatting
    ax.set_xlabel("Price (SGD)", color="white", fontsize=11)
    ax.set_ylabel("Probability Density", color="white", fontsize=11)
    ax.set_title(
        "Price Probability Distribution\n"
        "Dark band = 68% confidence  |  Light band = 95% confidence",
        color="white", fontsize=12, pad=12
    )
    ax.tick_params(colors="white")
    ax.xaxis.set_major_formatter(
        plt.FuncFormatter(lambda val, _: f"${val/1_000_000:.1f}M" if val >= 1_000_000 else f"${val/1_000:.0f}K")
    )
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")

    legend = ax.legend(facecolor="#1e2130", labelcolor="white", fontsize=10, loc="upper right")
    plt.tight_layout()
    return fig


# ── Predict button ────────────────────────────────────────────────────────────
if st.button("🔮 Predict Price", use_container_width=True, type="primary"):
    with st.spinner("Predicting..."):
        try:
            r_mop  = requests.post(f"{API_BASE}/predict/mop", json=payload, timeout=10)
            r_priv = requests.post(f"{API_BASE}/predict/privatisation", json=payload, timeout=10)

            if r_mop.status_code == 200 and r_priv.status_code == 200:
                mop_result  = r_mop.json()
                priv_result = r_priv.json()

                mop_price  = mop_result["predicted_price"]
                priv_price = priv_result["predicted_price"]

                # ── Results ──────────────────────────────────────────────────
                st.divider()
                st.subheader("Prediction Results")

                res_col1, res_col2 = st.columns(2)
                with res_col1:
                    st.metric(
                        label="📅 At MOP (5 Years)",
                        value=mop_result["predicted_price_formatted"],
                        help="Predicted price when the EC reaches Minimum Occupancy Period."
                    )
                with res_col2:
                    st.metric(
                        label="🏙️ At Privatisation (10 Years)",
                        value=priv_result["predicted_price_formatted"],
                        help="Predicted price when the EC becomes fully privatised."
                    )

                appreciation = ((priv_price - mop_price) / mop_price) * 100
                st.info(
                    f"Expected appreciation from MOP to Privatisation: "
                    f"**{appreciation:+.1f}%** (+SGD ${priv_price - mop_price:,.0f})"
                )

                # ── Distribution chart ────────────────────────────────────────
                st.divider()
                st.subheader("Price Probability Distribution")
                metrics = get_model_metrics()
                rmse = metrics.get("RMSE", 74695)
                mape = metrics.get("MAPE", 3.76)

                st.caption(
                    f"The spread uses the model's RMSE of **SGD ${rmse:,.0f}**. "
                    f"The model's average error (MAPE) is **{mape:.2f}%**. "
                    "Darker band = 68% of actual prices likely fall here. "
                    "Lighter band = 95% confidence range."
                )

                fig = plot_price_distribution(mop_price, priv_price, rmse)
                st.pyplot(fig)
                plt.close(fig)

                # ── Accuracy context ─────────────────────────────────────────
                st.divider()
                st.subheader("How Accurate Is This Prediction?")

                acc_col1, acc_col2, acc_col3 = st.columns(3)
                with acc_col1:
                    st.metric("Model MAPE", f"{mape:.2f}%", help="Average % error across all test records. Lower is better.")
                with acc_col2:
                    st.metric("Model MAE", f"SGD ${metrics.get('MAE', 52344):,.0f}", help="Average dollar error. Lower is better.")
                with acc_col3:
                    st.metric("R² Score", f"{metrics.get('R2', 0.9491):.4f}", help="How much price variation the model explains. 1.0 = perfect.")

                st.success(
                    f"The model is off by **{mape:.2f}% on average**. "
                    f"For a MOP prediction of {mop_result['predicted_price_formatted']}, "
                    f"the likely actual price is between "
                    f"**SGD ${mop_price - rmse:,.0f}** and **SGD ${mop_price + rmse:,.0f}** (68% confidence)."
                )

                with st.expander("Show raw input features sent to API"):
                    st.json(mop_result["input_features"])

            else:
                st.error(f"API error: {r_mop.text}")

        except requests.exceptions.ConnectionError:
            st.error("Cannot connect to the API. Is it running?")
        except Exception as e:
            st.error(f"Something went wrong: {e}")

# ── Model info sidebar ────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Model Info")
    try:
        r = requests.get(f"{API_BASE}/model/info", timeout=3)
        if r.status_code == 200:
            meta = r.json()
            st.write(f"**Model:** {meta.get('model_name', 'N/A')}")
            st.write(f"**Version:** {meta.get('model_version', 'N/A')}")
            metrics = meta.get("metrics", {})
            if metrics:
                st.write(f"**MAE:** SGD ${metrics.get('MAE', 0):,.0f}")
                st.write(f"**MAPE:** {metrics.get('MAPE', 0):.1f}%")
                st.write(f"**R²:** {metrics.get('R2', 0):.4f}")
            st.divider()
            st.write("**Feature Importance**")
            feat = meta.get("feature_importance", {})
            for f, v in sorted(feat.items(), key=lambda x: -x[1]):
                bar = "█" * max(1, int(v * 20))
                st.caption(f"`{f}` {bar} {v:.3f}")
    except Exception:
        st.write("Model info unavailable.")

    st.divider()
    st.caption("Built for HDB ML Engineer Assessment")
    st.caption("Data: URA Private Residential Property API")
