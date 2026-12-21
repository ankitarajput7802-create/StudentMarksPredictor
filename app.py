"""
Student Performance Prediction System - Streamlit Web Application.

Provides:
1. Interactive single-student score prediction with personalized recommendations
2. Dataset exploration and visual analytics (Plotly & Seaborn)
3. Model comparison & evaluation metrics (R2, MAE, RMSE, feature importance)
4. Batch prediction via CSV upload
"""

import json
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st

from train_model import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    train_and_evaluate,
)
from ui_theme import (
    ACCENT,
    inject_global_styles,
    render_footer,
    render_header,
    render_kpi_card,
    render_prediction_card,
    style_plotly_chart,
)

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "student_performance.csv"
MODEL_PATH = BASE_DIR / "model.joblib"
METRICS_PATH = BASE_DIR / "metrics.json"
SAVED_PREDICTIONS_PATH = BASE_DIR / "saved_predictions.csv"

st.set_page_config(
    page_title="Student Performance Prediction System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_data
def load_dataset() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model_and_metrics():
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        train_and_evaluate(DATA_PATH, MODEL_PATH, METRICS_PATH)
    model = joblib.load(MODEL_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return model, metrics


def classify_performance(score: float) -> tuple[str, str, str]:
    """Return (tier_label, accent_hex, soft_badge_bg_hex)."""
    if score >= 85:
        return "Excellent · Grade A", "#16A34A", "#DCFCE7"
    if score >= 70:
        return "Good · Grade B", "#2563EB", "#DBEAFE"
    if score >= 55:
        return "Average · Grade C", "#D97706", "#FEF3C7"
    return "Needs Improvement · Grade D", "#DC2626", "#FEE2E2"


def build_recommendations(inputs: dict) -> list[str]:
    tips = []
    if inputs["hours_studied"] < 4.0:
        tips.append("Increase daily study time toward 4–6 hours using focused study blocks.")
    if inputs["attendance_pct"] < 80.0:
        tips.append("Raise class attendance above 85% to avoid missing core lectures.")
    if inputs["sleep_hours"] < 6.5:
        tips.append("Aim for 7–8 hours of sleep per night to improve retention and focus.")
    if inputs["practice_tests_completed"] < 4:
        tips.append("Complete at least 5 practice tests to strengthen exam familiarity.")
    if inputs["tutoring_sessions"] == 0 and inputs["previous_score"] < 65:
        tips.append("Schedule 1–2 tutoring sessions per month to reinforce fundamentals.")
    if not tips:
        tips.append("Strong study routine. Maintain consistency and review weak topics weekly.")
    return tips


def render_predict_view(df: pd.DataFrame, model, best_stats: dict) -> None:
    cohort_avg = float(df["final_score"].mean())

    # Initialize defaults in session_state so Reset works cleanly
    defaults = {
        "student_name": "",
        "student_class": "",
        "student_section": "",
        "student_roll": "",
        "hours_studied": 5.5,
        "attendance_pct": 85.0,
        "previous_score": 72.0,
        "sleep_hours": 7.5,
        "practice_tests": 5,
        "tutoring_sessions": 2,
        "extracurricular": "Yes",
        "internet_access": "Yes",
        "parental_support": "High",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    left_col, right_col = st.columns([1.05, 1.15], gap="large")

    with left_col:
        with st.container(border=True):
            hdr_c1, hdr_c2 = st.columns([3, 1])
            with hdr_c1:
                st.markdown(
                    '<p class="section-heading">Student Profile</p>'
                    '<p class="section-caption">Enter student details and adjust academic indicators.</p>',
                    unsafe_allow_html=True,
                )
            with hdr_c2:
                if st.button("Reset", use_container_width=True):
                    for key, val in defaults.items():
                        st.session_state[key] = val
                    st.rerun()

            id_c1, id_c2, id_c3, id_c4 = st.columns([1.6, 0.9, 0.8, 1.0])
            with id_c1:
                student_name = st.text_input("Student Name", placeholder="e.g. Aarav Sharma", key="student_name")
            with id_c2:
                student_class = st.text_input("Class", placeholder="e.g. 12th", key="student_class")
            with id_c3:
                student_section = st.text_input("Section", placeholder="e.g. A", key="student_section")
            with id_c4:
                student_roll = st.text_input("Roll No.", placeholder="e.g. 104", key="student_roll")

            c1, c2 = st.columns(2)
            with c1:
                hours_studied = st.slider("Hours Studied / Day", 1.0, 10.0, step=0.5, key="hours_studied")
                attendance_pct = st.slider("Attendance (%)", 50.0, 100.0, step=1.0, key="attendance_pct")
                previous_score = st.slider("Previous Exam Score", 35.0, 98.0, step=1.0, key="previous_score")
            with c2:
                sleep_hours = st.slider("Sleep Hours / Night", 4.0, 9.5, step=0.5, key="sleep_hours")
                practice_tests = st.slider("Practice Tests", 0, 10, step=1, key="practice_tests")
                tutoring_sessions = st.slider("Tutoring / Month", 0, 5, step=1, key="tutoring_sessions")

            c3, c4, c5 = st.columns(3)
            with c3:
                extracurricular = st.selectbox("Extracurricular", ["Yes", "No"], key="extracurricular")
            with c4:
                internet_access = st.selectbox("Internet Access", ["Yes", "No"], key="internet_access")
            with c5:
                parental_support = st.selectbox("Parental Support", ["High", "Medium", "Low"], key="parental_support")

    input_data = {
        "hours_studied": hours_studied,
        "attendance_pct": attendance_pct,
        "previous_score": previous_score,
        "sleep_hours": sleep_hours,
        "practice_tests_completed": practice_tests,
        "tutoring_sessions": tutoring_sessions,
        "extracurricular": extracurricular,
        "internet_access": internet_access,
        "parental_support": parental_support,
    }

    input_df = pd.DataFrame([input_data])
    predicted_score = float(max(0.0, min(100.0, model.predict(input_df)[0])))
    tier_label, tier_color, badge_bg = classify_performance(predicted_score)
    recommendations = build_recommendations(input_data)

    with right_col:
        render_prediction_card(
            score=predicted_score,
            tier_label=tier_label,
            tier_color=tier_color,
            badge_bg=badge_bg,
            cohort_avg=cohort_avg,
            mae=best_stats["mae"],
            recommendations=recommendations,
        )

        # Clean Benchmark Comparison Chart
        with st.container(border=True):
            bench_df = pd.DataFrame(
                {
                    "Benchmark": ["Grade B Cutoff", "Cohort Average", "Grade A Cutoff", "Predicted Score"],
                    "Score": [70.0, round(cohort_avg, 1), 85.0, round(predicted_score, 1)],
                    "Color": ["#CBD5E1", "#94A3B8", "#64748B", tier_color],
                }
            )
            fig_bench = go.Figure(
                go.Bar(
                    x=bench_df["Score"],
                    y=bench_df["Benchmark"],
                    orientation="h",
                    marker=dict(color=bench_df["Color"], cornerradius=4),
                    text=bench_df["Score"].map(lambda v: f"{v:.1f}"),
                    textposition="outside",
                )
            )
            fig_bench.update_xaxes(range=[0, 108], title="Score (0–100)")
            fig_bench.update_yaxes(title=None)
            fig_bench.update_layout(title="Cohort & Grade Benchmark", showlegend=False)
            st.plotly_chart(style_plotly_chart(fig_bench, height=220), use_container_width=True)

    # Save & Display Named Student Predictions
    save_col, msg_col = st.columns([1, 3])
    with save_col:
        save_clicked = st.button("Save Prediction", type="primary", use_container_width=True)
    with msg_col:
        if save_clicked:
            if not student_name.strip():
                st.warning("Please enter a Student Name before saving.")
            else:
                new_row = {
                    "student_name": student_name.strip(),
                    "class": student_class.strip() or "—",
                    "section": student_section.strip() or "—",
                    "roll_no": student_roll.strip() or "—",
                    **input_data,
                    "predicted_score": round(predicted_score, 1),
                    "predicted_grade": tier_label,
                    "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                }
                existing = (
                    pd.read_csv(SAVED_PREDICTIONS_PATH)
                    if SAVED_PREDICTIONS_PATH.exists()
                    else pd.DataFrame()
                )
                updated = pd.concat([pd.DataFrame([new_row]), existing], ignore_index=True)
                updated.to_csv(SAVED_PREDICTIONS_PATH, index=False)
                st.success(f"Saved prediction for {student_name.strip()} ({predicted_score:.1f} / 100).")

    if SAVED_PREDICTIONS_PATH.exists():
        saved_df = pd.read_csv(SAVED_PREDICTIONS_PATH)
        if not saved_df.empty:
            with st.container(border=True):
                s_hdr1, s_hdr2, s_hdr3 = st.columns([3, 1, 0.8])
                with s_hdr1:
                    st.markdown(
                        f'<p class="section-heading">Saved Student Predictions ({len(saved_df)})</p>',
                        unsafe_allow_html=True,
                    )
                with s_hdr2:
                    st.download_button(
                        "Export Saved CSV",
                        data=saved_df.to_csv(index=False).encode("utf-8"),
                        file_name="saved_student_predictions.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
                with s_hdr3:
                    if st.button("Clear All", use_container_width=True):
                        SAVED_PREDICTIONS_PATH.unlink(missing_ok=True)
                        st.rerun()
                st.dataframe(saved_df, use_container_width=True, hide_index=True)


def render_analytics_view(df: pd.DataFrame) -> None:
    with st.container(border=True):
        f1, f2, f3 = st.columns([1.2, 1.2, 1.6])
        with f1:
            support_filter = st.multiselect(
                "Parental Support",
                options=["High", "Medium", "Low"],
                default=["High", "Medium", "Low"],
            )
        with f2:
            extra_filter = st.multiselect(
                "Extracurricular",
                options=["Yes", "No"],
                default=["Yes", "No"],
            )
        with f3:
            st.markdown(
                '<div style="padding-top:1.65rem; font-size:0.84rem; color:#64748B;">'
                "Filter the 1,000-student cohort to inspect study patterns and score distributions."
                "</div>",
                unsafe_allow_html=True,
            )

    filtered = df[
        df["parental_support"].isin(support_filter or ["High", "Medium", "Low"])
        & df["extracurricular"].isin(extra_filter or ["Yes", "No"])
    ]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Filtered Students", f"{len(filtered):,}", f"of {len(df):,} total", "anim-fade-1")
    with k2:
        render_kpi_card("Average Final Score", f"{filtered['final_score'].mean():.1f}", "out of 100", "anim-fade-1")
    with k3:
        render_kpi_card("Avg Study Hours", f"{filtered['hours_studied'].mean():.1f} hrs", "per day", "anim-fade-2")
    with k4:
        render_kpi_card("Avg Attendance", f"{filtered['attendance_pct'].mean():.1f}%", "class presence", "anim-fade-2")

    st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            fig_scatter = px.scatter(
                filtered,
                x="hours_studied",
                y="final_score",
                color="parental_support",
                title="Hours Studied vs. Final Score",
                opacity=0.72,
                color_discrete_map={"High": ACCENT, "Medium": "#64748B", "Low": "#CBD5E1"},
                labels={"hours_studied": "Hours Studied / Day", "final_score": "Final Score", "parental_support": "Support"},
            )
            st.plotly_chart(style_plotly_chart(fig_scatter, height=340), use_container_width=True)

    with c2:
        with st.container(border=True):
            fig_hist = px.histogram(
                filtered,
                x="final_score",
                nbins=24,
                title="Distribution of Final Exam Scores",
                color_discrete_sequence=[ACCENT],
                labels={"final_score": "Final Score"},
            )
            fig_hist.update_traces(marker_line_width=1, marker_line_color="#FFFFFF")
            st.plotly_chart(style_plotly_chart(fig_hist, height=340), use_container_width=True)

    c3, c4 = st.columns([1.1, 1], gap="medium")
    with c3:
        with st.container(border=True):
            st.markdown('<p class="section-heading">Feature Correlation Matrix</p>', unsafe_allow_html=True)
            corr = filtered[NUMERIC_FEATURES + ["final_score"]].corr()
            fig_corr, ax = plt.subplots(figsize=(7.5, 4.4))
            fig_corr.patch.set_alpha(0.0)
            sns.heatmap(
                corr,
                annot=True,
                fmt=".2f",
                cmap="Blues",
                linewidths=0.5,
                cbar_kws={"shrink": 0.8},
                ax=ax,
            )
            ax.tick_params(labelsize=8.5)
            plt.tight_layout()
            st.pyplot(fig_corr)

    with c4:
        with st.container(border=True):
            st.markdown('<p class="section-heading">Sample Cohort Records</p>', unsafe_allow_html=True)
            st.caption("Showing first 15 rows matching current filters.")
            st.dataframe(filtered.head(15), use_container_width=True, height=345, hide_index=True)


def render_evaluation_view(metrics: dict) -> None:
    best_name = metrics["best_model"]
    best_stats = metrics["models"][best_name]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Selected Model", best_name, "Highest test R²", "anim-fade-1")
    with k2:
        render_kpi_card("Test R² Score", f"{best_stats['r2']:.4f}", f"{metrics['test_rows']} test samples", "anim-fade-1")
    with k3:
        render_kpi_card("Mean Absolute Error", f"{best_stats['mae']:.2f} pts", "Average prediction error", "anim-fade-2")
    with k4:
        render_kpi_card("Root Mean Sq. Error", f"{best_stats['rmse']:.2f} pts", "Penalizes large errors", "anim-fade-2")

    st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown('<p class="section-heading">Model Comparison (80/20 Train–Test Split)</p>', unsafe_allow_html=True)
        model_rows = [
            {
                "Model": name,
                "R² Score": vals["r2"],
                "MAE (pts)": vals["mae"],
                "RMSE (pts)": vals["rmse"],
                "Status": "Active" if name == best_name else "Evaluated",
            }
            for name, vals in metrics["models"].items()
        ]
        comp_df = pd.DataFrame(model_rows).sort_values("R² Score", ascending=False)
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            fi_df = pd.DataFrame(metrics["feature_importance"]).head(10)
            fig_fi = px.bar(
                fi_df.sort_values("importance"),
                x="importance",
                y="feature",
                orientation="h",
                title=f"Top Feature Importances ({best_name})",
                color_discrete_sequence=[ACCENT],
                labels={"importance": "Relative Weight", "feature": ""},
            )
            fig_fi.update_traces(marker_cornerradius=4)
            st.plotly_chart(style_plotly_chart(fig_fi, height=360), use_container_width=True)

    with c2:
        with st.container(border=True):
            eval_df = pd.DataFrame(
                {
                    "Actual Score": metrics["test_actual"],
                    "Predicted Score": metrics["test_predicted"],
                }
            )
            fig_ap = px.scatter(
                eval_df,
                x="Actual Score",
                y="Predicted Score",
                title="Actual vs. Predicted Scores (Test Set)",
                opacity=0.72,
                color_discrete_sequence=[ACCENT],
            )
            fig_ap.add_trace(
                go.Scatter(
                    x=[35, 100],
                    y=[35, 100],
                    mode="lines",
                    name="Ideal Fit",
                    line=dict(color="#0F172A", dash="dash", width=1.5),
                )
            )
            st.plotly_chart(style_plotly_chart(fig_ap, height=360), use_container_width=True)


def render_batch_view(df: pd.DataFrame, model) -> None:
    required_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    with st.container(border=True):
        st.markdown('<p class="section-heading">Batch Prediction via CSV</p>', unsafe_allow_html=True)
        st.markdown(
            f'<p class="section-caption">Upload a CSV file containing: <code>{", ".join(required_cols)}</code></p>',
            unsafe_allow_html=True,
        )

        sample_csv = df[required_cols].head(10).to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Sample Input CSV (10 rows)",
            data=sample_csv,
            file_name="sample_students.csv",
            mime="text/csv",
        )

        uploaded_file = st.file_uploader("Upload Student CSV", type=["csv"])
        if uploaded_file is not None:
            try:
                batch_df = pd.read_csv(uploaded_file)
            except Exception as exc:
                st.error(f"Could not read CSV file: {exc}")
                return

            missing = [c for c in required_cols if c not in batch_df.columns]
            if missing:
                st.error(f"Missing required columns: {', '.join(missing)}")
                return

            with st.spinner("Running batch inference..."):
                preds = model.predict(batch_df[required_cols])
                result_df = batch_df.copy()
                result_df["predicted_final_score"] = preds.round(1).clip(0, 100)
                result_df["predicted_grade"] = result_df["predicted_final_score"].apply(
                    lambda s: classify_performance(float(s))[0]
                )

            st.success(f"Generated predictions for {len(result_df):,} students.")
            st.dataframe(result_df.head(25), use_container_width=True, hide_index=True)
            st.download_button(
                "Download Predictions CSV",
                data=result_df.to_csv(index=False).encode("utf-8"),
                file_name="student_predictions.csv",
                mime="text/csv",
            )


def main():
    inject_global_styles()
    df = load_dataset()
    model, metrics = load_model_and_metrics()

    best_name = metrics["best_model"]
    best_stats = metrics["models"][best_name]

    render_header(best_name, best_stats["r2"], best_stats["mae"])

    nav_options = ["Predict", "Analytics", "Model Evaluation", "Batch CSV"]
    selected_view = st.segmented_control(
        "Navigation",
        options=nav_options,
        default="Predict",
        label_visibility="collapsed",
    )
    if selected_view is None:
        selected_view = "Predict"

    if selected_view == "Predict":
        render_predict_view(df, model, best_stats)
    elif selected_view == "Analytics":
        render_analytics_view(df)
    elif selected_view == "Model Evaluation":
        render_evaluation_view(metrics)
    elif selected_view == "Batch CSV":
        render_batch_view(df, model)

    render_footer()


if __name__ == "__main__":
    main()
