import altair as alt
import re
import sqlite3
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Industrial Maintenance Intelligence",
    layout="wide"
)

from recommend_from_maintenance import recommend_cases

from recommendation_db_utils import (
    save_query,
    save_result_section,
    save_feedback,
    save_validated_case_to_casebase,
)


DB_PATH = Path("database/cement_rca.db")


# =========================================================
# BASIC HELPERS
# =========================================================

def clean_text(value) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def normalize_text(value) -> str:
    text = clean_text(value).lower()
    text = re.sub(r"[^a-z0-9\s./_-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def derive_equipment_hint(equipment_group: Optional[str]) -> Optional[str]:
    """
    Convert SCADA equipment_group into maintenance equipment hint.
    Example:
        545fn16m01 -> 545fn16
        552sg3m01  -> 552sg3
    """
    if not equipment_group:
        return None

    eq = normalize_text(equipment_group).replace(" ", "")
    eq = re.sub(r"(m|a)\d{2}$", "", eq)

    return eq if eq else None


def clean_area_for_recommendation(area: Optional[str]) -> Optional[str]:
    """
    SCADA area like LocalArea is too generic, so we do not pass it into recommender.
    """
    if not area:
        return None

    area_n = normalize_text(area)

    if area_n in ["localarea", "local area", "unknown"]:
        return None

    return area


def table_exists(table_name: str) -> bool:
    if not DB_PATH.exists():
        return False

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        SELECT name
        FROM sqlite_master
        WHERE type='table' AND name=?
    """, (table_name,))
    exists = cur.fetchone() is not None
    conn.close()
    return exists


def read_sql(query: str, params=None) -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(query, conn, params=params)
    conn.close()
    return df


# =========================================================
# DATA LOADERS
# =========================================================

@st.cache_data(ttl=5)
def load_rca_results() -> pd.DataFrame:
    if not table_exists("rca_results"):
        return pd.DataFrame()

    return read_sql("""
        SELECT
            rca_id,
            incident_id,
            area,
            equipment_group,
            incident_start,
            incident_end,
            duration_minutes,
            probable_root_cause,
            root_cause_category,
            severity_level,
            rca_score,
            evidence_summary,
            recommended_check,
            recommendation_query_text
        FROM rca_results
        ORDER BY incident_id DESC
    """)


@st.cache_data(ttl=5)
def load_case_history() -> pd.DataFrame:
    if not table_exists("rca_results"):
        return pd.DataFrame()

    return read_sql("""
        SELECT
            incident_id,
            incident_start,
            area,
            equipment_group,
            root_cause_category,
            probable_root_cause,
            severity_level,
            rca_score,
            recommendation_query_text
        FROM rca_results
        ORDER BY incident_start DESC
        LIMIT 200
    """)


@st.cache_data(ttl=5)
def load_recommendation_links() -> pd.DataFrame:
    if not table_exists("rca_recommendation_links"):
        return pd.DataFrame()

    return read_sql("""
        SELECT *
        FROM rca_recommendation_links
        ORDER BY created_at DESC
        LIMIT 100
    """)

@st.cache_data(ttl=5)
def load_validated_casebase() -> pd.DataFrame:
    if not table_exists("maintenance_casebase"):
        return pd.DataFrame()

    return read_sql("""
        SELECT
            case_id,
            report_date,
            area,
            equipment_no,
            maintenance_category,
            problem_description,
            action_taken
        FROM maintenance_casebase
        ORDER BY case_id DESC
    """)


# =========================================================
# UI HELPERS
# =========================================================

def show_case_cards(df: pd.DataFrame, title: str):
    st.subheader(title)

    if df is None or df.empty:
        if "Equipment" in title or "Same Equipment" in title:
            st.info(
                "No same-equipment maintenance history was found for this incident. "
                "Please check the Similar Historical Cases tab for related fault cases."
            )
        else:
            st.info(
                "No highly similar historical maintenance case was found. "
                "Engineer validation or a new validated case may be required."
            )
        return

    display_cols = [
        "case_id",
        "area",
        "equipment_no",
        "maintenance_category",
        "problem_description",
        "action_taken",
    ]

    safe_cols = [c for c in display_cols if c in df.columns]

    for i, row in df.head(5).iterrows():
        with st.container(border=True):
            left, right = st.columns([4, 1])

            with left:
                st.markdown(f"**Case ID:** {row.get('case_id', '-')}")
                st.markdown(f"**Area:** {row.get('area', '-')}")
                st.markdown(f"**Equipment:** {row.get('equipment_no', '-')}")
                st.markdown(f"**Category:** {row.get('maintenance_category', '-')}")
                st.markdown(f"**Problem:** {row.get('problem_description', '-')}")
                st.markdown(f"**Recommended Action:** {row.get('action_taken', '-')}")

            with right:
                final_score = row.get("final_score", None)
                
                if final_score >= 0.8:
                    strength = "High"
                    explanation = "Strong similarity with the current fault case."
                elif final_score >= 0.5:
                    strength = "Medium"
                    explanation = "Partially similar case. Engineer review is recommended."
                else:
                    strength = "Low"
                    explanation = "Weak similarity. Use only as supporting reference."

                st.metric("Match", strength)
                st.caption(explanation)

            with st.expander("View technical details"):
                detail_cols = [
                    "problem_similarity",
                    "case_similarity",
                    "final_score",
                    "local_history_score",
                    "equipment_match",
                    "area_match",
                    "category_match",
                    "keyword_overlap",
                    "action_style_overlap",
                    "selected_tier",
                    "semantic_engine",
                ]

                detail_data = {
                    col: row.get(col, "-")
                    for col in detail_cols
                    if col in df.columns
                }

                st.json(detail_data)

def show_rca_summary(rca_row: pd.Series):
    st.subheader("B. RCA Summary")

    with st.container(border=True):
        st.markdown("**Root Cause Category**")
        st.info(pretty_root_cause_category(rca_row.get("root_cause_category", "-")))

    c1, c2, c3 = st.columns(3)
    c1.metric("Severity", rca_row.get("severity_level", "-"))
    c2.metric("RCA Confidence", rca_row.get("rca_score", "-"))
    c3.metric("Equipment", pretty_equipment(rca_row.get("equipment_group", "-")))

    with st.container(border=True):
        st.markdown("**Root Cause Description**")
        st.write(rca_row.get("probable_root_cause", "-"))

        st.markdown("**Evidence Summary**")
        st.write(rca_row.get("evidence_summary", "-"))

        st.markdown("**Recommended Check**")
        st.write(rca_row.get("recommended_check", "-"))

        st.markdown("**Generated Recommendation Query**")
        st.code(rca_row.get("recommendation_query_text", "-"))


def get_case_options(local_df: pd.DataFrame, semantic_df: pd.DataFrame):
    options = ["None"]

    if local_df is not None and not local_df.empty:
        for _, row in local_df.iterrows():
            options.append(
                f"{int(row['case_id'])} | Local | {row.get('problem_description', '')}"
            )

    if semantic_df is not None and not semantic_df.empty:
        for _, row in semantic_df.iterrows():
            options.append(
                f"{int(row['case_id'])} | Similar | {row.get('problem_description', '')}"
            )

    return options


def extract_case_id(selected_option):
    if selected_option is None or selected_option == "None":
        return None

    try:
        return int(str(selected_option).split("|")[0].strip())
    except Exception:
        return None

# =========================================================
# PAGE 1: DASHBOARD
# =========================================================

def pretty_label(value):
    if value is None or pd.isna(value):
        return "-"
    text = str(value).replace("_", " ").strip()
    return text.title()

def pretty_root_cause_category(value):
    if value is None or pd.isna(value):
        return "-"

    text = clean_text(value)

    if text == "manual_unknown":
        return "Insufficient Information"

    return pretty_label(text)

def pretty_equipment(value):
    if value is None or pd.isna(value):
        return "-"
    text = str(value).strip()
    if text.lower() in ["unknown", "none", "nan", ""]:
        return "-"
    return text.upper()

def pretty_query_text(query_text):
    text = clean_text(query_text)

    def replace_equipment(match):
        label = match.group(1)
        equipment_value = match.group(2)
        return label + pretty_equipment(equipment_value)

    text = re.sub(
        r"(equipment:\s*)([A-Za-z0-9_-]+)",
        replace_equipment,
        text,
        flags=re.IGNORECASE
    )

    return text

def get_percentage(count, total):
    if total == 0:
        return "0.0%"
    return f"{(count / total) * 100:.1f}%"


def severity_badge(value):
    value = str(value)

    if value == "High":
        return "🔴 High"
    elif value == "Medium":
        return "🟠 Medium"
    elif value == "Low":
        return "🟢 Low"
    else:
        return value

def build_severity_distribution(df):
    severity_order = ["High", "Medium", "Low"]

    if df.empty or "severity_level" not in df.columns:
        return pd.DataFrame({
            "Severity": ["🔴 High", "🟠 Medium", "🟢 Low"],
            "Count": [0, 0, 0],
            "Percentage": ["0.0%", "0.0%", "0.0%"],
        })

    counts = df["severity_level"].value_counts().reindex(severity_order, fill_value=0)

    severity_df = counts.reset_index()
    severity_df.columns = ["Severity", "Count"]

    total = severity_df["Count"].sum()
    severity_df["Percentage"] = severity_df["Count"].apply(
        lambda x: get_percentage(x, total)
    )

    severity_df["Severity"] = severity_df["Severity"].apply(severity_badge)

    return severity_df


def dashboard_card(title, value, subtitle=None):
    with st.container(border=True):
        st.caption(title)
        st.markdown(f"## {value}")
        if subtitle:
            st.caption(subtitle)


def horizontal_bar_chart(df, label_col, value_col, title, height=300):
    if df is None or df.empty:
        st.info(f"No data available for {title}.")
        return

    chart = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X(f"{value_col}:Q", title="Count"),
            y=alt.Y(
                f"{label_col}:N",
                sort="-x",
                title=None,
                axis=alt.Axis(labelLimit=260)
            ),
            tooltip=[label_col, value_col]
        )
        .properties(height=height)
    )

    st.altair_chart(chart, use_container_width=True)

def trend_line_chart(df, x_col, y_col, title, height=280):
    if df is None or df.empty:
        st.info(f"No data available for {title}.")
        return

    chart = (
        alt.Chart(df)
        .mark_line(point=True)
        .encode(
            x=alt.X(f"{x_col}:N", title=x_col, sort=None),
            y=alt.Y(f"{y_col}:Q", title="Count"),
            tooltip=[x_col, y_col],
        )
        .properties(height=height)
    )

    st.altair_chart(chart, use_container_width=True)

def build_weekly_monthly_alarm_trends(df, date_col="incident_start_dt"):
    empty_weekly = pd.DataFrame(columns=["Week", "Alarm Count"])
    empty_monthly = pd.DataFrame(columns=["Month", "Alarm Count"])

    if df is None or df.empty or date_col not in df.columns:
        return empty_weekly, empty_monthly, 0, 0

    trend_df = df.copy()
    trend_df[date_col] = pd.to_datetime(trend_df[date_col], errors="coerce")
    trend_df = trend_df.dropna(subset=[date_col])

    if trend_df.empty:
        return empty_weekly, empty_monthly, 0, 0

    # Weekly grouping
    trend_df["week_start"] = trend_df[date_col].dt.to_period("W").apply(
        lambda x: x.start_time
    )

    weekly_df = (
        trend_df.groupby("week_start")
        .size()
        .reset_index(name="Alarm Count")
        .sort_values("week_start")
    )

    weekly_df["Week"] = weekly_df["week_start"].dt.strftime("%Y-%m-%d")
    weekly_df = weekly_df[["Week", "Alarm Count"]]

    # Monthly grouping
    trend_df["Month"] = trend_df[date_col].dt.to_period("M").astype(str)

    monthly_df = (
        trend_df.groupby("Month")
        .size()
        .reset_index(name="Alarm Count")
        .sort_values("Month")
    )

    latest_week_count = int(weekly_df["Alarm Count"].iloc[-1]) if not weekly_df.empty else 0
    latest_month_count = int(monthly_df["Alarm Count"].iloc[-1]) if not monthly_df.empty else 0

    return weekly_df, monthly_df, latest_week_count, latest_month_count


def page_dashboard():
    st.title("SCADA Incident and Alarm Trend Dashboard")
    st.caption(
        "Overview of grouped SCADA incidents, RCA results, equipment fault trends, "
        "and RCA-to-recommendation usage."
    )

    rca_df = load_rca_results()
    link_df = load_recommendation_links()

    if rca_df.empty:
        st.warning("No RCA results found. Please run RCA grouping and inference first.")
        return

    # Prepare data
    df = rca_df.copy()
    df["incident_start_dt"] = pd.to_datetime(df["incident_start"], errors="coerce")

    # -----------------------------
    # Dashboard filters
    # -----------------------------
    with st.expander("Dashboard Filters", expanded=False):
        reset_col, _ = st.columns([1, 5])

        with reset_col:
            reset_clicked = st.button("Reset Filters", key="dash_v2_reset")

        if reset_clicked:
            st.session_state["dash_v2_severity"] = "All"
            st.session_state["dash_v2_rca"] = "All"
            st.session_state["dash_v2_equipment"] = "All"
            st.rerun()

        c1, c2, c3 = st.columns(3)

        severity_options = ["All"] + sorted(df["severity_level"].dropna().unique().tolist())
        selected_severity = c1.selectbox(
            "Severity",
            severity_options,
            key="dash_v2_severity"
        )

        rca_options = ["All"] + sorted(df["root_cause_category"].dropna().unique().tolist())
        selected_rca = c2.selectbox(
            "Root Cause Category",
            rca_options,
            key="dash_v2_rca"
        )

        equipment_options = ["All"] + sorted(
            df["equipment_group"].dropna().unique().tolist(),
            key=lambda x: str(x).upper()
        )

        selected_equipment = c3.selectbox(
            "Equipment",
            equipment_options,
            key="dash_v2_equipment",
            format_func=lambda x: "All" if x == "All" else pretty_equipment(x)
        )

    # Apply filters
    filtered_df = df.copy()

    if selected_severity != "All":
        filtered_df = filtered_df[filtered_df["severity_level"] == selected_severity]

    if selected_rca != "All":
        filtered_df = filtered_df[filtered_df["root_cause_category"] == selected_rca]

    if selected_equipment != "All":
        filtered_df = filtered_df[filtered_df["equipment_group"] == selected_equipment]

    # -----------------------------
    # KPI calculations
    # -----------------------------
    total_incidents = len(filtered_df)

    high_severity = len(filtered_df[filtered_df["severity_level"] == "High"])
    high_percentage = get_percentage(high_severity, total_incidents)

    most_common_rca = "-"
    most_common_rca_count = 0
    most_common_rca_percentage = "0.0%"

    if not filtered_df.empty and not filtered_df["root_cause_category"].dropna().empty:
        most_common_rca = filtered_df["root_cause_category"].value_counts().idxmax()
        most_common_rca_count = filtered_df["root_cause_category"].value_counts().max()
        most_common_rca_percentage = get_percentage(most_common_rca_count, total_incidents)

    most_affected_eq = "-"
    most_affected_eq_count = 0
    most_affected_eq_percentage = "0.0%"

    if not filtered_df.empty and not filtered_df["equipment_group"].dropna().empty:
        most_affected_eq = filtered_df["equipment_group"].value_counts().idxmax()
        most_affected_eq_count = filtered_df["equipment_group"].value_counts().max()
        most_affected_eq_percentage = get_percentage(most_affected_eq_count, total_incidents)

    link_count = len(link_df)

    # -----------------------------
    # KPI cards
    # -----------------------------
    st.subheader("Overview")

    c1, c2, c3, c4, c5 = st.columns(5)

    with c1:
        dashboard_card(
            "Total Incidents",
            total_incidents,
            "Grouped SCADA incidents"
        )

    with c2:
        dashboard_card(
            "High Severity",
            high_severity,
            f"{high_percentage} of selected incidents"
        )

    with c3:
        dashboard_card(
            "Most Frequent RCA",
            pretty_label(most_common_rca),
            f"{most_common_rca_count} cases ({most_common_rca_percentage})"
        )

    with c4:
        dashboard_card(
            "Most Affected Equipment",
            pretty_equipment(most_affected_eq),
            f"{most_affected_eq_count} cases ({most_affected_eq_percentage})"
        )

    with c5:
        dashboard_card(
            "RCA-Recommendation Links",
            link_count,
            "Generated recommendation links"
        )

    st.divider()

    # -----------------------------
    # Weekly and Monthly Alarm Trend
    # -----------------------------
    st.subheader("Weekly and Monthly Alarm Trend")

    weekly_alarm_df, monthly_alarm_df, latest_week_count, latest_month_count = (
        build_weekly_monthly_alarm_trends(filtered_df)
    )

    k1, k2, k3 = st.columns(3)

    with k1:
        dashboard_card(
            "Latest Week Alarm-Incidents",
            latest_week_count,
            "Based on selected filters"
        )

    with k2:
        dashboard_card(
            "Latest Month Alarm-Incidents",
            latest_month_count,
            "Based on selected filters"
        )

    with k3:
        if not filtered_df.empty and "incident_start_dt" in filtered_df.columns:
            latest_date = filtered_df["incident_start_dt"].max()
            latest_date_text = latest_date.strftime("%Y-%m-%d") if pd.notna(latest_date) else "-"
        else:
            latest_date_text = "-"

        dashboard_card(
            "Latest Alarm Date",
            latest_date_text,
            "Latest selected record"
        )

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("#### Weekly Alarm Trend")
        trend_line_chart(
            weekly_alarm_df.tail(12),
            x_col="Week",
            y_col="Alarm Count",
            title="Weekly Alarm Trend",
            height=300
        )

    with c2:
        st.markdown("#### Monthly Alarm Trend")
        trend_line_chart(
            monthly_alarm_df.tail(12),
            x_col="Month",
            y_col="Alarm Count",
            title="Monthly Alarm Trend",
            height=300
        )

    with st.expander("View Weekly and Monthly Alarm Data"):
        t1, t2 = st.tabs(["Weekly Data", "Monthly Data"])

        with t1:
            st.dataframe(
                weekly_alarm_df,
                use_container_width=True,
                hide_index=True
            )

        with t2:
            st.dataframe(
                monthly_alarm_df,
                use_container_width=True,
                hide_index=True
            )

    st.divider()

    # -----------------------------
    # Main charts
    # -----------------------------
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Top Root Cause Categories")

        root_df = (
            filtered_df["root_cause_category"]
            .value_counts()
            .reset_index()
        )

        root_df.columns = ["Root Cause", "Count"]

        if not root_df.empty:
            root_df["Root Cause"] = root_df["Root Cause"].apply(pretty_label)

        horizontal_bar_chart(
            root_df,
            label_col="Root Cause",
            value_col="Count",
            title="Top Root Cause Categories",
            height=330
        )

    with c2:
        st.subheader("Top Affected Equipment")

        eq_df = (
            filtered_df["equipment_group"]
            .value_counts()
            .head(10)
            .reset_index()
        )

        eq_df.columns = ["Equipment", "Count"]
        eq_df["Equipment"] = eq_df["Equipment"].apply(pretty_equipment)

        horizontal_bar_chart(
            eq_df,
            label_col="Equipment",
            value_col="Count",
            title="Top Affected Equipment",
            height=330
        )

    st.divider()

    # -----------------------------
    # Severity distribution
    # -----------------------------
    st.subheader("Severity Distribution")

    severity_df = build_severity_distribution(filtered_df)

    c1, c2 = st.columns([1, 1])

    with c1:
        horizontal_bar_chart(
            severity_df,
            label_col="Severity",
            value_col="Count",
            title="Severity Distribution",
            height=220
        )

    with c2:
        st.dataframe(
            severity_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Severity": st.column_config.TextColumn("Severity", width="medium"),
                "Count": st.column_config.NumberColumn("Count", width="small"),
                "Percentage": st.column_config.TextColumn("Percentage", width="small"),
            }
        )

    st.divider()

    # -----------------------------
    # Root cause summary table
    # -----------------------------
    st.subheader("Root Cause Summary")

    if not root_df.empty:
        summary_df = root_df.copy()
        summary_df["Percentage"] = summary_df["Count"].apply(
            lambda x: get_percentage(x, total_incidents)
        )

        st.dataframe(
            summary_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Root Cause": st.column_config.TextColumn("Root Cause", width="large"),
                "Count": st.column_config.NumberColumn("Count", width="small"),
                "Percentage": st.column_config.TextColumn("Percentage", width="small"),
            }
        )
    else:
        st.info("No root cause summary available for the selected filters.")

    st.divider()

    # -----------------------------
    # Recent SCADA incident records
    # -----------------------------
    st.subheader("Recent SCADA Incident Records")

    recent_cols = [
        "incident_id",
        "incident_start",
        "equipment_group",
        "root_cause_category",
        "severity_level",
    ]

    if filtered_df.empty:
        st.info("No recent RCA cases found for the selected filters.")
        return

    recent_df = filtered_df[recent_cols].head(20).copy()

    recent_df = recent_df.rename(columns={
        "incident_id": "Incident ID",
        "incident_start": "Incident Start",
        "equipment_group": "Equipment",
        "root_cause_category": "Root Cause Category",
        "severity_level": "Severity",
    })

    recent_df["Equipment"] = recent_df["Equipment"].apply(pretty_equipment)
    recent_df["Root Cause Category"] = recent_df["Root Cause Category"].apply(pretty_label)
    recent_df["Severity"] = recent_df["Severity"].apply(severity_badge)

    st.dataframe(
        recent_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Incident ID": st.column_config.NumberColumn("Incident ID", width="small"),
            "Incident Start": st.column_config.TextColumn("Incident Start", width="medium"),
            "Equipment": st.column_config.TextColumn("Equipment", width="medium"),
            "Root Cause Category": st.column_config.TextColumn("Root Cause Category", width="large"),
            "Severity": st.column_config.TextColumn("Severity", width="small"),
        }
    )
    
# =========================================================
# PAGE 2: NEW CASE ANALYSIS
# =========================================================

def infer_manual_rca(
    problem_text,
    equipment_no=None,
    area=None,
    duration_minutes=0,
    overload_count=0,
    trip_count=0,
    fault_count=0,
    not_ready_count=0,
    return_fault_count=0,
    local_stop_count=0,
    key_not_auto_count=0,
    dominant_event_type="Auto detect from text",
):
    """
    Manual RCA engine.

    If the engineer enters alarm evidence, it uses structured rule-based RCA.
    If no alarm evidence is entered, it falls back to text-based RCA.
    """

    text = normalize_text(problem_text)

    duration_minutes = float(duration_minutes or 0)
    overload_count = int(overload_count or 0)
    trip_count = int(trip_count or 0)
    fault_count = int(fault_count or 0)
    not_ready_count = int(not_ready_count or 0)
    return_fault_count = int(return_fault_count or 0)
    local_stop_count = int(local_stop_count or 0)
    key_not_auto_count = int(key_not_auto_count or 0)

    structured_used = any([
        duration_minutes > 0,
        overload_count > 0,
        trip_count > 0,
        fault_count > 0,
        not_ready_count > 0,
        return_fault_count > 0,
        local_stop_count > 0,
        key_not_auto_count > 0,
        dominant_event_type != "Auto detect from text",
    ])

    def has_any(keywords):
        return any(k in text for k in keywords)

    def matched_keywords(keywords):
        return [k for k in keywords if k in text]

    def severity_from_evidence(default="Medium"):
        if duration_minutes >= 60:
            return "High"
        if overload_count > 0 or trip_count > 0 or fault_count >= 2:
            return "High"
        if duration_minutes >= 15:
            return "Medium"
        return default

    # =====================================================
    # Structured RCA rules
    # =====================================================

    if overload_count > 0 or trip_count > 0 or fault_count > 0 or dominant_event_type in ["overload", "trip", "fault"]:
        evidence = []
        score = 0.60

        if overload_count > 0:
            evidence.append(f"Overload alarm count = {overload_count}")
            score += 0.08
        if trip_count > 0:
            evidence.append(f"Trip alarm count = {trip_count}")
            score += 0.08
        if fault_count > 0:
            evidence.append(f"Fault alarm count = {fault_count}")
            score += 0.06
        if dominant_event_type in ["overload", "trip", "fault"]:
            evidence.append(f"Dominant event type = {dominant_event_type}")
            score += 0.05
        if duration_minutes > 0:
            evidence.append(f"Duration = {duration_minutes:.1f} minutes")

        return {
            "rca_id": None,
            "incident_id": None,
            "area": area,
            "equipment_group": equipment_no if equipment_no else "-",
            "root_cause_category": "electrical_protection_trip",
            "probable_root_cause": "Motor overload / electrical protection trip condition",
            "severity_level": severity_from_evidence("High"),
            "rca_score": round(min(score, 1.0), 2),
            "evidence_summary": "; ".join(evidence),
            "recommended_check": (
                "Check motor load condition; Check overload relay or protection setting; "
                "Inspect contactor, cable, and motor terminal connection; "
                "Check phase supply condition; Reset protection only after confirming safe condition"
            ),
            "recommendation_query_text": "motor overload trip fault electrical protection",
            "manual_rca_type": "structured_manual_rca" if structured_used else "text_based_rca",
        }

    if not_ready_count > 0 or dominant_event_type == "not_ready":
        evidence = []
        score = 0.55

        if not_ready_count > 0:
            evidence.append(f"Not ready alarm count = {not_ready_count}")
            score += not_ready_count * 0.05
        if dominant_event_type == "not_ready":
            evidence.append("Dominant event type = not_ready")
            score += 0.05
        if duration_minutes > 0:
            evidence.append(f"Duration = {duration_minutes:.1f} minutes")

        return {
            "rca_id": None,
            "incident_id": None,
            "area": area,
            "equipment_group": equipment_no if equipment_no else "-",
            "root_cause_category": "not_ready_interlock",
            "probable_root_cause": "Equipment not ready / permissive interlock issue",
            "severity_level": severity_from_evidence("Medium"),
            "rca_score": round(min(score, 1.0), 2),
            "evidence_summary": "; ".join(evidence),
            "recommended_check": (
                "Check ready permissive conditions; Check interlock status; "
                "Verify local/remote or auto/manual mode; "
                "Inspect limit switch, sensor, or feedback signal"
            ),
            "recommendation_query_text": "equipment not ready interlock permissive sensor limit switch",
            "manual_rca_type": "structured_manual_rca",
        }

    if return_fault_count > 0 or dominant_event_type == "return_fault":
        evidence = []
        score = 0.55

        if return_fault_count > 0:
            evidence.append(f"Return fault alarm count = {return_fault_count}")
            score += return_fault_count * 0.05
        if dominant_event_type == "return_fault":
            evidence.append("Dominant event type = return_fault")
            score += 0.05
        if duration_minutes > 0:
            evidence.append(f"Duration = {duration_minutes:.1f} minutes")

        return {
            "rca_id": None,
            "incident_id": None,
            "area": area,
            "equipment_group": equipment_no if equipment_no else "-",
            "root_cause_category": "return_feedback_fault",
            "probable_root_cause": "Return signal / feedback fault",
            "severity_level": severity_from_evidence("Medium"),
            "rca_score": round(min(score, 1.0), 2),
            "evidence_summary": "; ".join(evidence),
            "recommended_check": (
                "Check return feedback signal; Inspect limit switch or sensor condition; "
                "Check actuator movement or mechanical obstruction; Verify PLC feedback input"
            ),
            "recommendation_query_text": "return fault feedback sensor limit switch actuator",
            "manual_rca_type": "structured_manual_rca",
        }

    if local_stop_count > 0 or dominant_event_type == "local_stop":
        evidence = []
        score = 0.55

        if local_stop_count > 0:
            evidence.append(f"Local stop alarm count = {local_stop_count}")
            score += local_stop_count * 0.05
        if dominant_event_type == "local_stop":
            evidence.append("Dominant event type = local_stop")
            score += 0.05
        if duration_minutes > 0:
            evidence.append(f"Duration = {duration_minutes:.1f} minutes")

        return {
            "rca_id": None,
            "incident_id": None,
            "area": area,
            "equipment_group": equipment_no if equipment_no else "-",
            "root_cause_category": "local_stop_condition",
            "probable_root_cause": "Local stop / stop command condition",
            "severity_level": severity_from_evidence("Medium"),
            "rca_score": round(min(score, 1.0), 2),
            "evidence_summary": "; ".join(evidence),
            "recommended_check": (
                "Check local stop push button or emergency stop status; "
                "Verify whether stop command was operator initiated; "
                "Check local/remote selection; Inspect stop circuit and reset condition"
            ),
            "recommendation_query_text": "local stop emergency stop command reset",
            "manual_rca_type": "structured_manual_rca",
        }

    if key_not_auto_count > 0 or dominant_event_type == "key_not_auto":
        evidence = []
        score = 0.55

        if key_not_auto_count > 0:
            evidence.append(f"Key not auto alarm count = {key_not_auto_count}")
            score += key_not_auto_count * 0.05
        if dominant_event_type == "key_not_auto":
            evidence.append("Dominant event type = key_not_auto")
            score += 0.05
        if duration_minutes > 0:
            evidence.append(f"Duration = {duration_minutes:.1f} minutes")

        return {
            "rca_id": None,
            "incident_id": None,
            "area": area,
            "equipment_group": equipment_no if equipment_no else "-",
            "root_cause_category": "mode_selection_issue",
            "probable_root_cause": "Auto/manual mode selection issue",
            "severity_level": severity_from_evidence("Low"),
            "rca_score": round(min(score, 1.0), 2),
            "evidence_summary": "; ".join(evidence),
            "recommended_check": (
                "Check auto/manual selector switch; Verify equipment is in auto mode; "
                "Check local control panel mode selection"
            ),
            "recommendation_query_text": "key not auto auto manual mode selection",
            "manual_rca_type": "structured_manual_rca",
        }

    # =====================================================
    # Text-based RCA fallback
    # =====================================================

    comm_keywords = [
        "communication",
        "comm",
        "network",
        "modbus",
        "encoder",
        "signal loss",
        "plc communication",
        "drive communication",
        "communication fault",
    ]

    if has_any(comm_keywords):
        matched = matched_keywords(comm_keywords)

        return {
            "rca_id": None,
            "incident_id": None,
            "area": area,
            "equipment_group": equipment_no if equipment_no else "-",
            "root_cause_category": "communication_feedback_issue",
            "probable_root_cause": "Communication / encoder feedback issue",
            "severity_level": "Medium",
            "rca_score": 0.70,
            "evidence_summary": "Matched manual keywords: " + ", ".join(matched),
            "recommended_check": (
                "Check encoder wiring and connector; Check communication cable and power supply; "
                "Verify PLC input or communication module status; Confirm signal restored after correction"
            ),
            "recommendation_query_text": "encoder communication loss feedback wiring connector",
            "manual_rca_type": "text_based_rca",
        }


    return_feedback_keywords = [
        "return fault",
        "return signal",
        "return feedback",
        "feedback fault",
        "feedback signal",
        "signal missing",
        "actuator return",
        "valve return",
        "valve return signal",
        "return signal missing",
        "limit switch not detected",
        "limit switch not return",
        "position feedback",
        "feedback missing",
    ]

    if has_any(return_feedback_keywords):
        matched = matched_keywords(return_feedback_keywords)

        return {
            "rca_id": None,
            "incident_id": None,
            "area": area,
            "equipment_group": equipment_no if equipment_no else "-",
            "root_cause_category": "return_feedback_fault",
            "probable_root_cause": "Return signal / feedback fault",
            "severity_level": "Medium",
            "rca_score": 0.70,
            "evidence_summary": "Matched manual keywords: " + ", ".join(matched),
            "recommended_check": (
                "Check return feedback signal; Inspect limit switch or sensor condition; "
                "Check actuator movement or mechanical obstruction; Verify PLC feedback input"
            ),
            "recommendation_query_text": "return fault feedback sensor limit switch actuator",
            "manual_rca_type": "text_based_rca",
        }


    local_stop_keywords = [
        "local stop",
        "emergency stop",
        "e stop",
        "estop",
        "stop button",
        "stop activated",
        "stop pressed",
        "stop circuit",
        "machine stop",
        "operator stop",
        "stop command",
        "local stop activated",
        "emergency stop pressed",
    ]

    if has_any(local_stop_keywords):
        matched = matched_keywords(local_stop_keywords)

        return {
            "rca_id": None,
            "incident_id": None,
            "area": area,
            "equipment_group": equipment_no if equipment_no else "-",
            "root_cause_category": "local_stop_condition",
            "probable_root_cause": "Local stop / stop command condition",
            "severity_level": "Medium",
            "rca_score": 0.70,
            "evidence_summary": "Matched manual keywords: " + ", ".join(matched),
            "recommended_check": (
                "Check local stop push button or emergency stop status; "
                "Verify whether stop command was operator initiated; "
                "Check local/remote selection; Inspect stop circuit and reset condition"
            ),
            "recommendation_query_text": "local stop emergency stop command reset",
            "manual_rca_type": "text_based_rca",
        }


    mode_selection_keywords = [
        "key not auto",
        "not in auto",
        "selector is manual",
        "selector manual",
        "manual mode",
        "auto mode",
        "auto manual",
        "local mode",
        "remote mode",
        "mode selection",
        "selector switch",
        "machine cannot start because selector is manual",
        "equipment key not in auto mode",
    ]

    if has_any(mode_selection_keywords):
        matched = matched_keywords(mode_selection_keywords)

        return {
            "rca_id": None,
            "incident_id": None,
            "area": area,
            "equipment_group": equipment_no if equipment_no else "-",
            "root_cause_category": "mode_selection_issue",
            "probable_root_cause": "Auto/manual mode selection issue",
            "severity_level": "Low",
            "rca_score": 0.70,
            "evidence_summary": "Matched manual keywords: " + ", ".join(matched),
            "recommended_check": (
                "Check auto/manual selector switch; Verify equipment is in auto mode; "
                "Check local control panel mode selection"
            ),
            "recommendation_query_text": "key not auto auto manual mode selection",
            "manual_rca_type": "text_based_rca",
        }


    electrical_keywords = [
        "overload",
        "trip",
        "protection",
        "breaker",
        "mccb",
        "vcb",
        "relay",
        "contactor",
        "electrical fault",
        "motor fault",
        "motor overload",
        "breaker trip",
        "mcc breaker trip",
    ]

    if has_any(electrical_keywords):
        matched = matched_keywords(electrical_keywords)

        return {
            "rca_id": None,
            "incident_id": None,
            "area": area,
            "equipment_group": equipment_no if equipment_no else "-",
            "root_cause_category": "electrical_protection_trip",
            "probable_root_cause": "Motor overload / electrical protection trip condition",
            "severity_level": "High",
            "rca_score": 0.70,
            "evidence_summary": "Matched manual keywords: " + ", ".join(matched),
            "recommended_check": (
                "Check motor load condition; Check overload relay or protection setting; "
                "Inspect contactor, cable, and motor terminal connection; Check phase supply condition"
            ),
            "recommendation_query_text": "motor overload trip fault electrical protection",
            "manual_rca_type": "text_based_rca",
        }


    interlock_keywords = [
        "not ready",
        "interlock",
        "permissive",
        "ready signal",
        "limit switch",
        "limiter",
        "conveyor not ready",
        "equipment not ready",
        "ready signal missing",
    ]

    if has_any(interlock_keywords):
        matched = matched_keywords(interlock_keywords)

        return {
            "rca_id": None,
            "incident_id": None,
            "area": area,
            "equipment_group": equipment_no if equipment_no else "-",
            "root_cause_category": "not_ready_interlock",
            "probable_root_cause": "Equipment not ready / permissive interlock issue",
            "severity_level": "Medium",
            "rca_score": 0.65,
            "evidence_summary": "Matched manual keywords: " + ", ".join(matched),
            "recommended_check": (
                "Check ready permissive conditions; Check interlock status; "
                "Verify local/remote or auto/manual mode; Inspect limit switch, sensor, or feedback signal"
            ),
            "recommendation_query_text": "equipment not ready interlock permissive sensor limit switch",
            "manual_rca_type": "text_based_rca",
        }

    return {
        "rca_id": None,
        "incident_id": None,
        "area": area,
        "equipment_group": equipment_no if equipment_no else "-",
        "root_cause_category": "manual_unknown",
        "probable_root_cause": "The entered problem does not strongly match existing RCA rules. Engineer validation is required.",
        "severity_level": "Low",
        "rca_score": 0.30,
        "evidence_summary": "No strong RCA keyword or structured alarm pattern detected from manual input",
        "recommended_check": "Review problem description, equipment condition, and maintenance history",
        "recommendation_query_text": problem_text,
        "manual_rca_type": "text_based_rca",
    }

def page_new_case_analysis():
    st.title("Integrated RCA and Maintenance Recommendation")

    rca_df = load_rca_results()

    if rca_df.empty:
        st.warning("No RCA results found. Please run RCA engine first.")
        return

    st.subheader("A. Incident / Problem Input")

    mode = st.radio(
        "Select analysis mode",
        ["Use existing SCADA RCA incident", "Manual problem input"],
        horizontal=True
    )

    problem_text = ""
    area = None
    equipment_no = None
    maintenance_category = "corrective"
    selected_rca_row = None

    # =====================================================
    # Mode 1: SCADA RCA incident
    # =====================================================
    if mode == "Use existing SCADA RCA incident":
        incident_options = rca_df["incident_id"].astype(int).tolist()

        selected_incident = st.selectbox(
            "Select Incident ID",
            options=incident_options,
            index=0
        )

        selected_rca_row = rca_df[rca_df["incident_id"] == selected_incident].iloc[0]

        show_rca_summary(selected_rca_row)

        problem_text = clean_text(selected_rca_row.get("recommendation_query_text"))
        area = clean_area_for_recommendation(selected_rca_row.get("area"))
        equipment_no = derive_equipment_hint(selected_rca_row.get("equipment_group"))
        maintenance_category = "corrective"

        with st.container(border=True):
            st.markdown("**Generated Recommender Input**")
            st.write(f"Problem Text: `{problem_text}`")
            st.write(f"Area: `{area}`")
            st.write(f"Equipment No: `{pretty_equipment(equipment_no)}`")
            st.write(f"Category: `{maintenance_category}`")

    # =====================================================
    # Mode 2: Manual problem input + Manual RCA
    # =====================================================
    else:
        original_problem_text = st.text_area("Problem Description", height=100)

        c1, c2, c3 = st.columns(3)

        area = c1.text_input("Area")
        equipment_no = c2.text_input("Equipment Number")
        maintenance_category = c3.selectbox(
            "Maintenance Category",
            ["corrective", "service", "inspection", "others"]
        )

        area = area.strip() or None
        equipment_no = normalize_text(equipment_no).replace(" ", "") if equipment_no.strip() else None

        st.subheader("B. Manual RCA Input")

        with st.expander("Optional Manual Alarm Evidence", expanded=False):
            st.caption(
                "If SCADA incident data is not available, the engineer can manually enter alarm evidence. "
                "If left as zero, the system will use text-based RCA from the problem description."
            )

            e1, e2, e3 = st.columns(3)

            duration_minutes = e1.number_input(
                "Duration Minutes",
                min_value=0.0,
                value=0.0,
                step=1.0,
                key="manual_duration_minutes"
            )

            dominant_event_type = e2.selectbox(
                "Dominant Event Type",
                [
                    "Auto detect from text",
                    "overload",
                    "trip",
                    "fault",
                    "not_ready",
                    "return_fault",
                    "local_stop",
                    "key_not_auto",
                    "other",
                ],
                key="manual_dominant_event_type"
            )

            e3.info("Enter alarm counts if known.")

            a1, a2, a3, a4 = st.columns(4)

            overload_count = a1.number_input("Overload Count", min_value=0, value=0, step=1, key="manual_overload_count")
            trip_count = a2.number_input("Trip Count", min_value=0, value=0, step=1, key="manual_trip_count")
            fault_count = a3.number_input("Fault Count", min_value=0, value=0, step=1, key="manual_fault_count")
            not_ready_count = a4.number_input("Not Ready Count", min_value=0, value=0, step=1, key="manual_not_ready_count")

            b1, b2, b3 = st.columns(3)

            return_fault_count = b1.number_input("Return Fault Count", min_value=0, value=0, step=1, key="manual_return_fault_count")
            local_stop_count = b2.number_input("Local Stop Count", min_value=0, value=0, step=1, key="manual_local_stop_count")
            key_not_auto_count = b3.number_input("Key Not Auto Count", min_value=0, value=0, step=1, key="manual_key_not_auto_count")

        if original_problem_text.strip():
            manual_rca = infer_manual_rca(
                problem_text=original_problem_text,
                equipment_no=equipment_no,
                area=area,
                duration_minutes=duration_minutes,
                overload_count=overload_count,
                trip_count=trip_count,
                fault_count=fault_count,
                not_ready_count=not_ready_count,
                return_fault_count=return_fault_count,
                local_stop_count=local_stop_count,
                key_not_auto_count=key_not_auto_count,
                dominant_event_type=dominant_event_type,
            )

            selected_rca_row = pd.Series(manual_rca)

            st.subheader("C. Manual RCA Summary")

            if manual_rca.get("manual_rca_type") == "structured_manual_rca":
                st.success("Structured manual RCA was generated from entered alarm evidence.")
            else:
                st.info("Text-based RCA was generated from the manual problem description.")

            show_rca_summary(selected_rca_row)

            if manual_rca.get("manual_rca_type") == "structured_manual_rca":
                 problem_text = manual_rca["recommendation_query_text"]
            else:
                problem_text = (
                    original_problem_text.strip()
                    + " "
                    + manual_rca["recommendation_query_text"]
                ).strip()           

            with st.container(border=True):
                st.markdown("**Generated Recommender Input**")
                st.write(f"Original Problem: `{original_problem_text.strip()}`")
                st.write(f"RCA Query: `{manual_rca['recommendation_query_text']}`")
                st.write(f"Area: `{area}`")
                st.write(f"Equipment No: `{pretty_equipment(equipment_no)}`")
                st.write(f"Category: `{maintenance_category}`")

        else:
            st.info("Enter a problem description to generate manual RCA.")
            problem_text = ""

    st.divider()

    analyze = st.button("Analyze and Generate Recommendation", type="primary")

    if analyze:
        if not problem_text:
            st.error("Problem text is empty.")
            return

        with st.spinner("Running maintenance recommendation engine..."):
            try:
                query_text, local_df, semantic_df = recommend_cases(
                    problem_text=problem_text,
                    area=area,
                    equipment_no=equipment_no,
                    maintenance_category=maintenance_category,
                    persist=False,
                    model_version="STREAMLIT_UI"
                )

                st.session_state["latest_recommendation"] = {
                    "problem_text": problem_text,
                    "area": area,
                    "equipment_no": equipment_no,
                    "maintenance_category": maintenance_category,
                    "query_text": query_text,
                    "local_df": local_df,
                    "semantic_df": semantic_df,
                    "mode": mode,
                    "incident_id": (
                        int(selected_rca_row.get("incident_id"))
                        if selected_rca_row is not None
                        and selected_rca_row.get("incident_id") is not None
                        and pd.notna(selected_rca_row.get("incident_id"))
                        else None
                    ),
                    "rca_id": (
                        int(selected_rca_row.get("rca_id"))
                        if selected_rca_row is not None
                        and selected_rca_row.get("rca_id") is not None
                        and pd.notna(selected_rca_row.get("rca_id"))
                        else None
                    ),
                    "manual_rca_category": (
                        selected_rca_row.get("root_cause_category")
                        if selected_rca_row is not None
                        else None
                    ),
                }

                st.success("Recommendation generated successfully.")

            except Exception as e:
                st.error(f"Recommendation failed: {e}")
                return

    if "latest_recommendation" not in st.session_state:
        return

    rec = st.session_state["latest_recommendation"]

    query_text = rec["query_text"]
    local_df = rec["local_df"]
    semantic_df = rec["semantic_df"]

    st.subheader("Recommendation Query Text")
    st.code(pretty_query_text(query_text))

    st.subheader("D. Historical Maintenance Recommendation")
    st.info(
        "The system retrieves related maintenance cases based on equipment history, "
        "RCA category, fault keywords, and similarity to previous maintenance records."
    )

    tab1, tab2 = st.tabs(
        ["Same Equipment History", "Similar Historical Cases"]
    )

    with tab1:
        show_case_cards(local_df, "Equipment History / Local Context")

    with tab2:
        show_case_cards(semantic_df, "Recommended Historical Actions")

    st.divider()

    st.subheader("E. Engineer Validation and Feedback")
    st.info(
        "The engineer can review the recommended case, accept or reject the suggestion, "
        "enter the actual action taken, and optionally save the result as a new validated case."
    )

    case_options = get_case_options(local_df, semantic_df)

    selected_case_option = st.selectbox(
        "Selected Historical Case for Validation",
        options=case_options
    )

    selected_case_id = extract_case_id(selected_case_option)

    decision = st.selectbox(
        "Engineer Decision",
        ["Pending", "Accepted", "Rejected"]
    )

    final_action = st.text_area("Actual Maintenance Action Taken")
    engineer_comment = st.text_area("Engineer Comment / Observation")

    save_as_new_case = st.checkbox(
        "Save this feedback as a new validated maintenance case"
    )

    save_button = st.button("Save Engineer Feedback", type="primary")

    if save_button:
        if decision == "Pending":
            st.warning("Please choose Accepted or Rejected before saving feedback.")
            return

        if not final_action.strip():
            st.warning("Please enter the final action taken.")
            return

        accepted_flag = 1 if decision == "Accepted" else 0

        try:
            query_id = save_query(
                problem_text=rec["problem_text"],
                area=rec["area"],
                equipment_no=rec["equipment_no"],
                maintenance_category=rec["maintenance_category"],
                query_text=rec["query_text"],
                model_version="STREAMLIT_UI"
            )

            save_result_section(query_id, "ui_local_history", local_df)
            save_result_section(query_id, "ui_semantic_recommendation", semantic_df)

            save_feedback(
                query_id=query_id,
                selected_case_id=selected_case_id,
                accepted_flag=accepted_flag,
                final_action=final_action.strip(),
                engineer_comment=engineer_comment.strip() if engineer_comment.strip() else None
            )

            new_case_id = None

            if save_as_new_case:
                new_case_id = save_validated_case_to_casebase(
                    problem_text=rec["problem_text"],
                    final_action=final_action.strip(),
                    area=rec["area"],
                    equipment_no=rec["equipment_no"],
                    maintenance_category=rec["maintenance_category"],
                    report_date=pd.Timestamp.now().strftime("%Y-%m-%d"),
                    source_label="validated_ui_case",
                )
            
            st.cache_data.clear()

            if new_case_id:
                st.success(
                    f"Feedback saved. New validated case saved into casebase with case_id = {new_case_id}."
                )
            else:
                st.success(f"Feedback saved successfully with query_id = {query_id}.")

        except Exception as e:
            st.error(f"Failed to save feedback: {e}")


# =========================================================
# PAGE 3: CASE HISTORY
# =========================================================

def page_case_history():
    st.title("Historical Case")
    st.caption(
        "Historical SCADA incidents with root cause analysis results, RCA confidence, "
        "and generated recommendation query records."
    )

    tab1, tab2 = st.tabs([
        "SCADA Incident Records",
        "Validated Maintenance Casebase"
    ])

    # =====================================================
    # TAB 1: SCADA INCIDENT RECORDS
    # =====================================================
    with tab1:
        history_df = load_case_history()

        if history_df.empty:
            st.warning("No SCADA incident history found.")
            return

        c1, c2, c3 = st.columns(3)

        area_filter = c1.selectbox(
            "Area",
            ["All"] + sorted(history_df["area"].dropna().unique().tolist()),
            key="history_area_filter"
        )

        equipment_options = ["All"] + sorted(
            history_df["equipment_group"].dropna().unique().tolist(),
            key=lambda x: str(x).upper()
        )

        equipment_filter = c2.selectbox(
            "SCADA Equipment",
            equipment_options,
            key="history_equipment_filter",
            format_func=lambda x: "All" if x == "All" else pretty_equipment(x)
        )

        rca_options = ["All"] + sorted(
            history_df["root_cause_category"].dropna().unique().tolist()
        )

        rca_filter = c3.selectbox(
            "Root Cause",
            rca_options,
            key="history_rca_filter",
            format_func=lambda x: "All" if x == "All" else pretty_root_cause_category(x)
        )

        search = st.text_input(
            "Search by Incident ID or SCADA Equipment",
            key="history_search"
        )

        filtered = history_df.copy()

        if area_filter != "All":
            filtered = filtered[filtered["area"] == area_filter]

        if equipment_filter != "All":
            filtered = filtered[filtered["equipment_group"] == equipment_filter]

        if rca_filter != "All":
            filtered = filtered[filtered["root_cause_category"] == rca_filter]

        if search:
            search_n = search.lower()
            filtered = filtered[
                filtered["incident_id"].astype(str).str.contains(search_n, na=False)
                | filtered["equipment_group"].astype(str).str.lower().str.contains(search_n, na=False)
            ]

        display_df = filtered.copy()

        if "equipment_group" in display_df.columns:
            display_df["equipment_group"] = display_df["equipment_group"].apply(pretty_equipment)

        if "root_cause_category" in display_df.columns:
            display_df["root_cause_category"] = display_df["root_cause_category"].apply(pretty_root_cause_category)

        display_df = display_df.rename(columns={
            "incident_id": "Incident ID",
            "incident_start": "Incident Start",
            "area": "Area",
            "equipment_group": "Equipment",
            "root_cause_category": "Root Cause Category",
            "probable_root_cause": "Root Cause Description",
            "severity_level": "Severity",
            "rca_score": "RCA Confidence",
            "recommendation_query_text": "Recommendation Query"
        })

        st.caption(
            "Note: This table shows processed SCADA incident records. "
            "Recommendation Query represents the generated search text used to retrieve similar maintenance cases."
        )

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )

    # =====================================================
    # TAB 2: VALIDATED MAINTENANCE CASEBASE
    # =====================================================
    with tab2:
        st.subheader("Validated Maintenance Casebase")

        st.caption(
            "This table shows maintenance cases stored in the casebase. "
            "New cases saved from engineer feedback will appear here with a new Case ID."
        )

        casebase_df = load_validated_casebase()

        if casebase_df.empty:
            st.info("No validated maintenance casebase records found.")
            return

        total_cases = len(casebase_df)

        validated_cases = len(casebase_df)

        latest_case_id = int(casebase_df["case_id"].max())

        k1, k2, k3 = st.columns(3)

        with k1:
            dashboard_card(
                "Total Casebase Records",
                total_cases,
                "Maintenance casebase records"
            )

        with k2:
            dashboard_card(
                "Validated UI Cases",
                validated_cases,
                "Saved from engineer feedback"
            )

        with k3:
            dashboard_card(
                "Latest Case ID",
                latest_case_id,
                "Most recently saved case"
            )

        st.divider()

        search_case = st.text_input(
            "Search by Case ID, Equipment, Problem, or Action",
            key="casebase_search"
        )

        filtered_casebase = casebase_df.copy()

        if search_case:
            search_n = search_case.lower()
            filtered_casebase = filtered_casebase[
                filtered_casebase["case_id"].astype(str).str.contains(search_n, na=False)
                | filtered_casebase["equipment_no"].astype(str).str.lower().str.contains(search_n, na=False)
                | filtered_casebase["problem_description"].astype(str).str.lower().str.contains(search_n, na=False)
                | filtered_casebase["action_taken"].astype(str).str.lower().str.contains(search_n, na=False)
            ]

        display_casebase = filtered_casebase.copy()

        if "equipment_no" in display_casebase.columns:
            display_casebase["equipment_no"] = display_casebase["equipment_no"].apply(pretty_equipment)

        display_casebase = display_casebase.rename(columns={
            "case_id": "Case ID",
            "report_date": "Report Date",
            "area": "Area",
            "equipment_no": "Equipment",
            "maintenance_category": "Maintenance Category",
            "problem_description": "Problem Description",
            "action_taken": "Action Taken",
        })

        st.dataframe(
            display_casebase,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "During the casebase update test, a newly saved validated case should appear here "
            "with a new Case ID."
        )


# =========================================================
# MAIN APP
# =========================================================

def main():
    st.sidebar.markdown("## Integrated Intelligent RCA & Recommendation System")

    page = st.sidebar.radio(
        label="",
        options=[
            "Dashboard Scada Alarm",
            "New Case Analysis",
            "Case History"
        ]
    )

    st.sidebar.divider()

    st.sidebar.caption("FYP Prototype")
    st.sidebar.caption("SCADA Alarm Analysis")
    st.sidebar.caption("RCA Recommendation System")

    if page == "Dashboard Scada Alarm":
        page_dashboard()
    elif page == "New Case Analysis":
        page_new_case_analysis()
    elif page == "Case History":
        page_case_history()

if __name__ == "__main__":
    main()