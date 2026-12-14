
import io
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="CyberShield AI",
    page_icon="🛡️",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "model_bundle.joblib"
METRICS_PATH = ROOT / "artifacts" / "test_metrics.json"


@st.cache_resource
def load_bundle():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


bundle = load_bundle()

st.title("🛡️ CyberShield AI")
st.caption(
    "Network Traffic Threat Classification | "
    "What-If Simulation | Explainable Predictions"
)

if bundle is None:
    st.error(
        "Model bundle not found. Please place "
        "model_bundle.joblib inside app/artifacts."
    )
    st.stop()


models = bundle["models"]
feature_names = bundle["feature_names"]
class_names = list(bundle["class_names"])
medians = bundle["medians"]
metadata = bundle.get("metadata", {})

metrics = (
    json.loads(METRICS_PATH.read_text())
    if METRICS_PATH.exists()
    else {}
)


# --------------------------------------------------
# SIDEBAR: FEATURE CONTROLS
# --------------------------------------------------

st.sidebar.header("Traffic Feature Controls")
st.sidebar.caption(
    "Adjust network traffic values to simulate attacks."
)

left, center, right = st.columns([1, 1.35, 1])

with right:
    model_name = st.selectbox(
        "Select Model",
        list(models.keys()),
        index=0
    )

base = {
    f: float(medians.get(f, 0.0))
    for f in feature_names
}

priority = [
    f for f in bundle.get("slider_features", [])
    if f in feature_names
]

ordered = priority + [
    f for f in feature_names
    if f not in priority
]

values = dict(base)

for f in ordered:

    default = float(base[f])

    lo, hi = bundle["ranges"].get(
        f,
        [
            default - abs(default) - 1,
            default + abs(default) + 1
        ]
    )

    if not np.isfinite(lo):
        lo = default - 1

    if not np.isfinite(hi) or hi <= lo:
        hi = lo + 1

    values[f] = st.sidebar.slider(
        f,
        min_value=float(lo),
        max_value=float(hi),
        value=float(np.clip(default, lo, hi)),
        key=f"feature_{f}"
    )


# --------------------------------------------------
# LIVE PREDICTION
# --------------------------------------------------

row = pd.DataFrame(
    [[values[f] for f in feature_names]],
    columns=feature_names
)

model = models[model_name]

pred = int(model.predict(row)[0])

score = None
class_prob = {}

if hasattr(model, "predict_proba"):

    probs = model.predict_proba(row)[0]

    score = float(np.max(probs))

    class_prob = {
        str(c): float(p)
        for c, p in zip(model.classes_, probs)
    }


result = {
    "model": model_name,
    "pred": pred,
    "score": score,
    "probs": class_prob,
    "row": row
}

st.session_state["prediction"] = result


# --------------------------------------------------
# MAIN DASHBOARD
# --------------------------------------------------

with left:

    st.subheader("Input Summary")

    st.metric(
        "Features Supplied",
        len(feature_names)
    )

    st.metric(
        "Edited Features",
        sum(
            not np.isclose(values[f], base[f])
            for f in feature_names
        )
    )

    st.caption(
        "Exact feature order from the training pipeline."
    )


with center:

    st.subheader("Live Prediction")

    if 0 <= result["pred"] < len(class_names):
        label = class_names[result["pred"]]
    else:
        label = str(result["pred"])

    st.metric(
        "Predicted Traffic Class",
        label
    )

    if result["score"] is not None:

        st.metric(
            "Top Class Score",
            f"{result['score']:.1%}"
        )

        st.caption(
            "Model score is not necessarily a calibrated probability."
        )

    if result["probs"]:

        probability_df = pd.DataFrame({
            "Class": list(result["probs"].keys()),
            "Score": list(result["probs"].values())
        }).sort_values(
            "Score",
            ascending=False
        )

        st.dataframe(
            probability_df,
            hide_index=True,
            use_container_width=True
        )


with right:

    st.subheader("Selected Model")

    st.write(f"**{model_name}**")

    st.write(
        metadata.get(
            model_name,
            "Fitted classifier"
        )
    )

    m = metrics.get(model_name, {})

    if m:

        st.metric(
            "Test Macro F1",
            f"{m.get('f1_macro', float('nan')):.4f}"
        )

        st.metric(
            "Test Accuracy",
            f"{m.get('accuracy', float('nan')):.4f}"
        )


# --------------------------------------------------
# BONUS FEATURES
# --------------------------------------------------

st.divider()

tab1, tab2, tab3, tab4 = st.tabs([
    "Model Battle Arena",
    "Performance Charts",
    "Explain My Prediction",
    "Security Insights PDF"
])


# --------------------------------------------------
# 1. MODEL BATTLE ARENA
# --------------------------------------------------

with tab1:

    st.subheader(
        "Same Input, Multiple Model Competition"
    )

    if st.button("Run Model Battle"):

        rows = []

        for name, clf in models.items():

            start = time.perf_counter()

            prediction = int(clf.predict(row)[0])

            elapsed = time.perf_counter() - start

            score = (
                float(np.max(clf.predict_proba(row)[0]))
                if hasattr(clf, "predict_proba")
                else np.nan
            )

            if 0 <= prediction < len(class_names):
                prediction_label = class_names[prediction]
            else:
                prediction_label = str(prediction)

            rows.append({
                "Model": name,
                "Prediction": prediction_label,
                "Top Score": score,
                "Inference Seconds": elapsed
            })

        st.dataframe(
            pd.DataFrame(rows),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "Click Run Model Battle to compare all models "
            "using the same simulated traffic record."
        )


# --------------------------------------------------
# 2. PERFORMANCE CHARTS
# --------------------------------------------------

with tab2:

    st.subheader("Model Performance Comparison")

    if metrics:

        metric_df = pd.DataFrame(metrics).T

        st.dataframe(
            metric_df,
            use_container_width=True
        )

        metric_cols = [
            c for c in [
                "accuracy",
                "f1_macro",
                "precision_macro",
                "recall_macro"
            ]
            if c in metric_df.columns
        ]

        if metric_cols:

            st.bar_chart(
                metric_df[metric_cols]
            )

    else:

        st.warning(
            "Test metrics file is missing."
        )


    # Confusion Matrix

    selected_cm = bundle.get(
        "confusion_matrices", {}
    ).get(model_name)

    if selected_cm is not None:

        st.subheader("Test Confusion Matrix")

        fig, ax = plt.subplots(figsize=(7, 5))

        sns.heatmap(
            selected_cm,
            annot=False,
            cmap="Blues",
            ax=ax
        )

        ax.set_title(
            f"{model_name} - Test Confusion Matrix"
        )

        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

        st.pyplot(fig)

        plt.close(fig)


    # ROC Curve

    roc_data = bundle.get(
        "roc_data", {}
    ).get(model_name)

    if roc_data:

        st.subheader("ROC Curve")

        fig, ax = plt.subplots(figsize=(7, 5))

        for item in roc_data:

            ax.plot(
                item["fpr"],
                item["tpr"],
                label=(
                    f"{item['class']} "
                    f"(AUC={item['auc']:.3f})"
                )
            )

        ax.plot(
            [0, 1],
            [0, 1],
            "--",
            color="grey"
        )

        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(fontsize=8)

        st.pyplot(fig)

        plt.close(fig)


    # Feature Importance

    if bundle.get("feature_importance"):

        st.subheader("Global Feature Importance")

        importance = pd.Series(
            bundle["feature_importance"]
        ).sort_values().tail(20)

        st.bar_chart(importance)


# --------------------------------------------------
# 3. EXPLAIN MY PREDICTION
# --------------------------------------------------

with tab3:

    st.subheader(
        "Why Did the Model Make This Prediction?"
    )

    st.write(
        "Calculate a local SHAP explanation "
        "for the current slider values."
    )

    if st.button("Explain This Live Prediction"):

        try:

            import shap

            pipeline = models[model_name]

            estimator = (
                pipeline.named_steps.get("model", pipeline)
                if hasattr(pipeline, "named_steps")
                else pipeline
            )

            imputer = (
                pipeline.named_steps.get("imputer")
                if hasattr(pipeline, "named_steps")
                else None
            )

            transformed = (
                imputer.transform(result["row"])
                if imputer is not None
                else result["row"]
            )

            if "LogisticRegression" in type(estimator).__name__:

                scaler = pipeline.named_steps.get("scaler")

                background = pd.DataFrame(
                    bundle["shap_background"],
                    columns=feature_names
                )

                background_t = (
                    imputer.transform(background)
                    if imputer is not None
                    else background
                )

                background_t = (
                    scaler.transform(background_t)
                    if scaler is not None
                    else background_t
                )

                transformed = (
                    scaler.transform(transformed)
                    if scaler is not None
                    else transformed
                )

                explainer = shap.LinearExplainer(
                    estimator,
                    background_t
                )

            else:

                explainer = shap.TreeExplainer(
                    estimator
                )

            shap_values = explainer.shap_values(
                transformed
            )

            class_idx = int(result["pred"])

            if isinstance(shap_values, list):

                contribution = np.asarray(
                    shap_values[class_idx]
                )[0]

            else:

                arr = np.asarray(shap_values)

                if arr.ndim == 3:

                    if arr.shape[1] == len(feature_names):
                        contribution = arr[0, :, class_idx]
                    else:
                        contribution = arr[0, class_idx, :]

                elif arr.ndim == 2:

                    contribution = arr[0]

                else:

                    contribution = arr.reshape(-1)

            explanation = pd.DataFrame({
                "Feature": feature_names,
                "SHAP Value": contribution
            })

            explanation["Absolute Value"] = (
                explanation["SHAP Value"].abs()
            )

            explanation = explanation.nlargest(
                15,
                "Absolute Value"
            ).sort_values("SHAP Value")

            st.bar_chart(
                explanation.set_index("Feature")["SHAP Value"]
            )

            st.dataframe(
                explanation[["Feature", "SHAP Value"]],
                hide_index=True,
                use_container_width=True
            )

            st.caption(
                "SHAP values explain model behavior, "
                "not causality."
            )

        except Exception as exc:

            st.warning(
                f"Live SHAP could not be computed: {exc}"
            )

            st.info(
                "Check SHAP compatibility with the saved model."
            )

    else:

        st.info(
            "Click Explain This Live Prediction "
            "to calculate feature contributions."
        )


# --------------------------------------------------
# 4. SECURITY INSIGHTS PDF REPORT
# --------------------------------------------------

with tab4:

    st.subheader(
        "Export Security Insights Report"
    )

    if st.button("Generate PDF Report"):

        from matplotlib.backends.backend_pdf import PdfPages

        buffer = io.BytesIO()

        with PdfPages(buffer) as pdf:

            # Report Summary

            fig, ax = plt.subplots(figsize=(11, 8.5))

            ax.axis("off")

            ax.text(
                0.05,
                0.92,
                "CyberShield AI - Security Insights Report",
                fontsize=20,
                weight="bold"
            )

            ax.text(
                0.05,
                0.82,
                f"Selected Model: {model_name}\n"
                f"Prediction: {label}\n"
                f"Top Model Score: {result['score']}\n"
                f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
                fontsize=12
            )

            ax.text(
                0.05,
                0.55,
                "Model scores should not be interpreted "
                "as calibrated probabilities unless "
                "calibration has been validated.",
                fontsize=10,
                wrap=True
            )

            pdf.savefig(fig)
            plt.close(fig)


            # Performance Comparison

            if metrics:

                fig, ax = plt.subplots(figsize=(9, 5))

                metric_frame = pd.DataFrame(metrics).T

                cols = [
                    c for c in [
                        "accuracy",
                        "f1_macro",
                        "precision_macro",
                        "recall_macro"
                    ]
                    if c in metric_frame.columns
                ]

                if cols:

                    metric_frame[cols].plot(
                        kind="bar",
                        ax=ax
                    )

                ax.set_title(
                    "Model Performance Comparison"
                )

                ax.set_ylabel("Score")

                ax.tick_params(
                    axis="x",
                    rotation=20
                )

                pdf.savefig(fig)
                plt.close(fig)


            # Confusion Matrix

            cm = bundle.get(
                "confusion_matrices", {}
            ).get(model_name)

            if cm is not None:

                fig, ax = plt.subplots(figsize=(8, 6))

                sns.heatmap(
                    cm,
                    cmap="Blues",
                    ax=ax
                )

                ax.set_title("Test Confusion Matrix")

                pdf.savefig(fig)
                plt.close(fig)


            # ROC Curve

            roc = bundle.get(
                "roc_data", {}
            ).get(model_name)

            if roc:

                fig, ax = plt.subplots(figsize=(8, 6))

                for item in roc:

                    ax.plot(
                        item["fpr"],
                        item["tpr"],
                        label=(
                            f"{item['class']} "
                            f"AUC={item['auc']:.3f}"
                        )
                    )

                ax.plot(
                    [0, 1],
                    [0, 1],
                    "--",
                    color="grey"
                )

                ax.set_xlabel("False Positive Rate")
                ax.set_ylabel("True Positive Rate")
                ax.set_title("One-vs-Rest ROC")

                ax.legend(fontsize=7)

                pdf.savefig(fig)
                plt.close(fig)


            # Feature Importance

            if bundle.get("feature_importance"):

                fig, ax = plt.subplots(figsize=(9, 6))

                pd.Series(
                    bundle["feature_importance"]
                ).sort_values().tail(20).plot.barh(ax=ax)

                ax.set_title(
                    "Global Feature Importance"
                )

                pdf.savefig(fig)
                plt.close(fig)


        st.download_button(
            "Download PDF",
            data=buffer.getvalue(),
            file_name="cybershield_security_insights.pdf",
            mime="application/pdf"
        )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.caption(
    "CyberShield AI - Research Prototype. "
    "Validate against operational network telemetry "
    "before production deployment."
)

