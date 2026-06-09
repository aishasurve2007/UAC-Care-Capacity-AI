"""
UAC Care Capacity — Monitoring Dashboard
========================================

A current-state MONITORING dashboard for the Unaccompanied Alien Children (UAC) care
population. This is intentionally a *nowcast* (estimate of the current period) plus a
capacity-risk signal — NOT a multi-step forecaster. See notebook 06 for the walk-forward
skill test that motivates this framing.

Run with:
    streamlit run app.py

Expected repo layout (paths are auto-resolved relative to this file):
    app.py
    data/final_uac_features.csv
    models/uac_forecasting_model.pkl
"""

from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import streamlit as st

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
TARGET = "Children in HHS Care"
FEATURES = [
    "Children apprehended and placed in CBP custody*",
    "Children in CBP custody",
    "Children transferred out of CBP custody",
    "Children discharged from HHS Care",
    "hhs_lag_1", "hhs_lag_7", "hhs_lag_30",
    "rolling_7", "rolling_30",
    "month",
]
TEST_FRACTION = 0.20      # most-recent 20% held out (time-ordered)
RECENT_WINDOW = 90        # records used to anchor the capacity-risk thresholds
RISK_BAND = 0.5           # +/- this many std around the recent mean = "Moderate"


# --------------------------------------------------------------------------- #
# Path resolution (works whether app.py sits at repo root or elsewhere)
# --------------------------------------------------------------------------- #
def _resolve(*relative_candidates):
    here = Path(__file__).resolve().parent
    for rel in relative_candidates:
        p = (here / rel).resolve()
        if p.exists():
            return p
    return None


DATA_PATH = _resolve("./data/final_uac_features.csv")
MODEL_PATH = _resolve("./models/uac_forecasting_model.pkl")


# --------------------------------------------------------------------------- #
# Compute layer  (no Streamlit calls in here — pure + testable)
# --------------------------------------------------------------------------- #
def load_data(path):
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values("Date").reset_index(drop=True)


def load_model(path):
    return joblib.load(path)


def metric_row(name, y_true, y_pred, naive_scale):
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot else float("nan")
    return {"Model": name, "MAE": mae, "RMSE": rmse, "R2": r2,
            "MASE": mae / naive_scale}


def build_state(df, model):
    """Return everything the UI needs as a dict. No Streamlit dependency."""
    split = int(len(df) * (1 - TEST_FRACTION))
    X_train = df[FEATURES].iloc[:split]
    X_test = df[FEATURES].iloc[split:].copy()
    y_train = df[TARGET].iloc[:split].to_numpy()
    y_test = df[TARGET].iloc[split:].to_numpy()
    test_dates = df["Date"].iloc[split:].to_numpy()

    # Honour the exact column order the model was trained on
    X_test = X_test[model.feature_names_in_]
    pred = model.predict(X_test)
    baseline_pred = X_test["hhs_lag_1"].to_numpy()

    naive_scale = float(np.mean(np.abs(np.diff(y_train))))
    persistence = metric_row("Persistence (lag_1)", y_test, baseline_pred, naive_scale)
    model_m = metric_row("Deployed model", y_test, pred, naive_scale)
    skill_pct = (persistence["MAE"] - model_m["MAE"]) / persistence["MAE"] * 100

    # Capacity-risk thresholds anchored to the RECENT regime (not all-history)
    recent = df[TARGET].iloc[-RECENT_WINDOW:]
    base, sd = float(recent.mean()), float(recent.std())
    hi, lo = base + RISK_BAND * sd, base - RISK_BAND * sd

    def risk_level(v):
        if v > hi:
            return "High Risk"
        if v < lo:
            return "Low Risk"
        return "Moderate Risk"

    risk_labels = np.array([risk_level(v) for v in pred])

    results = pd.DataFrame([persistence, model_m])
    results["MAE vs baseline %"] = [0.0, skill_pct]

    return {
        "split": split,
        "test_dates": test_dates,
        "y_test": y_test,
        "pred": pred,
        "baseline_pred": baseline_pred,
        "results": results,
        "skill_pct": skill_pct,
        "recent_base": base, "recent_sd": sd, "hi": hi, "lo": lo,
        "risk_labels": risk_labels,
        "risk_level_fn": risk_level,
        "latest_date": pd.Timestamp(df["Date"].iloc[-1]),
        "latest_actual": float(df[TARGET].iloc[-1]),
        "latest_nowcast": float(pred[-1]),
        "history": df[["Date", TARGET]].copy(),
        "coef": pd.DataFrame({"Feature": model.feature_names_in_,
                              "Coefficient": model.coef_}).sort_values("Coefficient"),
    }


# --------------------------------------------------------------------------- #
# UI helpers
# --------------------------------------------------------------------------- #
RISK_RENDER = {
    "High Risk": ("🔴", "error"),
    "Moderate Risk": ("🟠", "warning"),
    "Low Risk": ("🟢", "success"),
}


def render_risk_badge(level):
    emoji, kind = RISK_RENDER[level]
    getattr(st, kind)(f"{emoji}  Current capacity risk: **{level}**")


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
def main():
    st.set_page_config(page_title="UAC Care Capacity Monitor",
                       page_icon="📊", layout="wide")

    st.title("UAC Care Capacity — Monitoring Dashboard")
    st.caption(
        "A current-state nowcast + capacity-risk signal. This is operational monitoring, "
        "not multi-step forecasting (see notebook 06 for the walk-forward skill test)."
    )

    if DATA_PATH is None or MODEL_PATH is None:
        st.error(
            "Could not locate the data or model file. Expected "
            "`data/final_uac_features.csv` and `models/uac_forecasting_model.pkl` "
            "relative to app.py."
        )
        st.stop()

    df = load_data(DATA_PATH)
    model = load_model(MODEL_PATH)
    s = build_state(df, model)

    current_level = s["risk_level_fn"](s["latest_nowcast"])

    tab_now, tab_acc, tab_risk, tab_explain, tab_about = st.tabs(
        ["📊 Current State", "🎯 Nowcast Accuracy", "⚠️ Capacity Risk",
         "🔍 Explainability", "ℹ️ About"]
    )

    # ---- Current State ---------------------------------------------------- #
    with tab_now:
        render_risk_badge(current_level)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Latest actual population", f"{s['latest_actual']:,.0f}")
        c2.metric("Model nowcast (latest)", f"{s['latest_nowcast']:,.0f}",
                  delta=f"{s['latest_nowcast'] - s['latest_actual']:+,.0f}")
        c3.metric("Recent regime mean", f"{s['recent_base']:,.0f}",
                  help=f"Mean of the last {RECENT_WINDOW} records")
        c4.metric("Skill vs persistence", f"{s['skill_pct']:+.1f}%",
                  help="MAE improvement over a naive 'value = previous value' rule")

        st.caption(f"Latest record: {s['latest_date']:%d %b %Y}")
        st.subheader("Children in HHS Care — full history")
        hist = s["history"].rename(columns={TARGET: "Children in HHS Care"})
        st.line_chart(hist, x="Date", y="Children in HHS Care", height=320)

    # ---- Nowcast Accuracy ------------------------------------------------- #
    with tab_acc:
        st.subheader("Performance on the held-out window (vs persistence)")
        st.dataframe(
            s["results"].round(3).set_index("Model"),
            use_container_width=True,
        )
        st.caption(
            "R² is near 1.0 even for the do-nothing baseline because the series is highly "
            "autocorrelated — so the honest metric is **MAE / MASE relative to persistence**."
        )

        comp = pd.DataFrame(
            {"Actual": s["y_test"],
             "Model nowcast": s["pred"],
             "Persistence": s["baseline_pred"]},
            index=pd.to_datetime(s["test_dates"]),
        )
        st.subheader("Actual vs model vs persistence")
        st.line_chart(comp, height=320)

        st.subheader("Residuals (actual − model)")
        resid = pd.Series(s["y_test"] - s["pred"],
                          index=pd.to_datetime(s["test_dates"]), name="Residual")
        st.bar_chart(resid, height=240)

    # ---- Capacity Risk ---------------------------------------------------- #
    with tab_risk:
        render_risk_badge(current_level)
        st.subheader("Risk thresholds (anchored to the recent regime)")
        t1, t2, t3 = st.columns(3)
        t1.metric("Low Risk below", f"{s['lo']:,.0f}")
        t2.metric("Recent mean", f"{s['recent_base']:,.0f}")
        t3.metric("High Risk above", f"{s['hi']:,.0f}")
        st.caption(
            f"Bands = recent mean ± {RISK_BAND}·std over the last {RECENT_WINDOW} records. "
            "In production, replace this statistical anchor with the actual licensed bed "
            "capacity so 'High Risk' means *approaching capacity*."
        )

        st.subheader("Risk distribution across the held-out window")
        dist = pd.Series(s["risk_labels"]).value_counts()
        dist = dist.reindex(["Low Risk", "Moderate Risk", "High Risk"]).fillna(0).astype(int)
        st.bar_chart(dist, height=260)

        st.subheader("Most recent nowcasts")
        recent_tbl = pd.DataFrame({
            "Date": pd.to_datetime(s["test_dates"]),
            "Actual": s["y_test"],
            "Nowcast": np.round(s["pred"], 0),
            "Risk": s["risk_labels"],
        }).tail(15).iloc[::-1].reset_index(drop=True)
        st.dataframe(recent_tbl, use_container_width=True, hide_index=True)

    # ---- Explainability --------------------------------------------------- #
    with tab_explain:
        st.subheader("Linear model coefficients")
        st.caption(
            "Caveat: hhs_lag_1 / rolling_7 / rolling_30 are highly collinear (near-copies of "
            "the target), so read directions, not precise magnitudes."
        )
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.barh(s["coef"]["Feature"], s["coef"]["Coefficient"], color="steelblue")
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Coefficient")
        fig.tight_layout()
        st.pyplot(fig)

        shap_path = _resolve("shap_importance.csv", "notebooks/shap_importance.csv")
        if shap_path is not None:
            st.subheader("SHAP importance (deployed model)")
            st.dataframe(pd.read_csv(shap_path).round(2),
                         use_container_width=True, hide_index=True)

    # ---- About ------------------------------------------------------------ #
    with tab_about:
        st.markdown(
            """
            ### What this is
            A **nowcasting / monitoring** tool: it estimates the *current* UAC care population
            from same-day operational flows and recent history, and converts that into a
            capacity-risk level.

            ### What this is **not**
            A multi-step forecaster. Walk-forward testing (notebook 06) showed the available
            features carry no genuine forecasting skill beyond a persistence baseline. The
            apparent accuracy comes from the target's strong autocorrelation, not from
            predicting the future.

            ### How performance is judged
            Every metric is reported **relative to persistence** (predict that the value equals
            the most recent one). A model only adds value if it beats that baseline.

            ### Limitations
            - Records are irregularly spaced; lags are in *records*, not calendar days.
            - Risk thresholds use a statistical anchor; production should use real bed capacity.
            - For true forecasting, add exogenous lead indicators (e.g. upstream border signals),
              not lagged copies of the target.
            """
        )


if __name__ == "__main__":
    main()