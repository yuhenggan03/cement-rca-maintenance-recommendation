import re
import sqlite3
from pathlib import Path
from typing import Optional

import pandas as pd

# If your recommender file has another name, change this import
from recommend_from_maintenance import recommend_cases, print_section

from recommendation_db_utils import save_query, save_result_section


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
    Convert SCADA equipment_group into a rough maintenance equipment hint.

    Example:
        545fn16m01 -> 545fn16
        552sg3m01  -> 552sg3

    This is not perfect, but helps the recommendation engine match local history.
    """
    if not equipment_group:
        return None

    eq = normalize_text(equipment_group).replace(" ", "")

    # remove common motor suffix like m01, m02, a01
    eq = re.sub(r"(m|a)\d{2}$", "", eq)

    return eq if eq else None


def clean_area_for_recommendation(area: Optional[str]) -> Optional[str]:
    """
    SCADA area may be generic like LocalArea.
    If it is too generic, do not pass it to the recommender.
    """
    if not area:
        return None

    area_n = normalize_text(area)

    if area_n in ["localarea", "local area", "unknown"]:
        return None

    return area


# =========================================================
# DATABASE HELPERS
# =========================================================

def create_link_table(conn: sqlite3.Connection):
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS rca_recommendation_links (
        link_id INTEGER PRIMARY KEY AUTOINCREMENT,
        rca_id INTEGER,
        incident_id INTEGER,
        recommendation_query_id INTEGER,
        rca_category TEXT,
        rca_score REAL,
        rca_query_text TEXT,
        recommender_problem_text TEXT,
        recommender_area TEXT,
        recommender_equipment_no TEXT,
        recommender_category TEXT,
        top_local_case_id INTEGER,
        top_semantic_case_id INTEGER,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    )
    """)

    cur.execute("""
    CREATE INDEX IF NOT EXISTS idx_rca_recommendation_links_incident_id
    ON rca_recommendation_links(incident_id)
    """)

    conn.commit()


def load_rca_result_by_incident(conn: sqlite3.Connection, incident_id: int) -> Optional[pd.Series]:
    df = pd.read_sql_query("""
    SELECT *
    FROM rca_results
    WHERE incident_id = ?
    ORDER BY rca_id DESC
    LIMIT 1
    """, conn, params=(incident_id,))

    if df.empty:
        return None

    return df.iloc[0]


def show_recent_rca_results(conn: sqlite3.Connection, limit: int = 10):
    df = pd.read_sql_query("""
    SELECT
        rca_id,
        incident_id,
        area,
        equipment_group,
        incident_start,
        root_cause_category,
        severity_level,
        rca_score,
        recommendation_query_text
    FROM rca_results
    ORDER BY rca_id DESC
    LIMIT ?
    """, conn, params=(limit,))

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 180)
    pd.set_option("display.max_colwidth", 80)

    print("\n=== Recent RCA Results ===")
    print(df)


def save_rca_recommendation_link(
    conn: sqlite3.Connection,
    rca_row: pd.Series,
    recommendation_query_id: int,
    recommender_problem_text: str,
    recommender_area: Optional[str],
    recommender_equipment_no: Optional[str],
    recommender_category: Optional[str],
    local_df: pd.DataFrame,
    semantic_df: pd.DataFrame,
):
    cur = conn.cursor()

    top_local_case_id = None
    if local_df is not None and not local_df.empty:
        top_local_case_id = int(local_df.iloc[0]["case_id"])

    top_semantic_case_id = None
    if semantic_df is not None and not semantic_df.empty:
        top_semantic_case_id = int(semantic_df.iloc[0]["case_id"])

    cur.execute("""
    INSERT INTO rca_recommendation_links (
        rca_id,
        incident_id,
        recommendation_query_id,
        rca_category,
        rca_score,
        rca_query_text,
        recommender_problem_text,
        recommender_area,
        recommender_equipment_no,
        recommender_category,
        top_local_case_id,
        top_semantic_case_id
    )
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        int(rca_row["rca_id"]),
        int(rca_row["incident_id"]),
        int(recommendation_query_id),
        rca_row.get("root_cause_category"),
        float(rca_row.get("rca_score", 0)),
        rca_row.get("recommendation_query_text"),
        recommender_problem_text,
        recommender_area,
        recommender_equipment_no,
        recommender_category,
        top_local_case_id,
        top_semantic_case_id,
    ))

    conn.commit()


# =========================================================
# RCA → RECOMMENDATION INTEGRATION
# =========================================================

def run_recommendation_from_rca(incident_id: int):
    conn = sqlite3.connect(DB_PATH)

    try:
        create_link_table(conn)

        rca_row = load_rca_result_by_incident(conn, incident_id)

        if rca_row is None:
            print(f"No RCA result found for incident_id = {incident_id}")
            return

        print("\n=== SELECTED RCA RESULT ===")
        print(f"RCA ID               : {rca_row['rca_id']}")
        print(f"Incident ID          : {rca_row['incident_id']}")
        print(f"Area                 : {rca_row.get('area')}")
        print(f"Equipment Group      : {rca_row.get('equipment_group')}")
        print(f"Root Cause Category  : {rca_row.get('root_cause_category')}")
        print(f"Probable Root Cause  : {rca_row.get('probable_root_cause')}")
        print(f"Severity             : {rca_row.get('severity_level')}")
        print(f"RCA Score            : {rca_row.get('rca_score')}")
        print(f"Evidence             : {rca_row.get('evidence_summary')}")
        print(f"Recommended Check    : {rca_row.get('recommended_check')}")
        print(f"RCA Query Text       : {rca_row.get('recommendation_query_text')}")

        # Build input for recommendation engine
        problem_text = clean_text(rca_row.get("recommendation_query_text"))
        area = clean_area_for_recommendation(rca_row.get("area"))
        equipment_no = derive_equipment_hint(rca_row.get("equipment_group"))
        maintenance_category = "corrective"

        print("\n=== GENERATED RECOMMENDER INPUT ===")
        print(f"Problem Text         : {problem_text}")
        print(f"Area                 : {area}")
        print(f"Equipment No         : {equipment_no}")
        print(f"Category             : {maintenance_category}")

        # Run recommendation engine without auto-saving first
        query_text, local_df, semantic_df = recommend_cases(
            problem_text=problem_text,
            area=area,
            equipment_no=equipment_no,
            maintenance_category=maintenance_category,
            persist=False,
            model_version="RCA_TO_RECOMMENDATION"
        )

        # Save query and results manually so we can capture query_id
        recommendation_query_id = save_query(
            problem_text=problem_text,
            area=area,
            equipment_no=equipment_no,
            maintenance_category=maintenance_category,
            query_text=query_text,
            model_version="RCA_TO_RECOMMENDATION"
        )

        save_result_section(recommendation_query_id, "rca_local_history", local_df)
        save_result_section(recommendation_query_id, "rca_semantic_corrective", semantic_df)

        save_rca_recommendation_link(
            conn=conn,
            rca_row=rca_row,
            recommendation_query_id=recommendation_query_id,
            recommender_problem_text=problem_text,
            recommender_area=area,
            recommender_equipment_no=equipment_no,
            recommender_category=maintenance_category,
            local_df=local_df,
            semantic_df=semantic_df,
        )

        print(f"\nRCA-to-recommendation link saved with recommendation_query_id = {recommendation_query_id}")

        print("\n=== RECOMMENDATION QUERY TEXT ===")
        print(query_text)

        print_section("EXACT LOCAL HISTORY FROM RCA QUERY", local_df)
        print_section("BEST SIMILAR CORRECTIVE CASES FROM RCA QUERY", semantic_df)

    finally:
        conn.close()


# =========================================================
# MAIN
# =========================================================

def main():
    print("=== RCA to Maintenance Recommendation Integration ===")
    print("Type an incident_id to generate recommendation.")
    print("Type 'r' to show recent RCA results again.")
    print("Type 'q' to quit.\n")

    # Show recent RCA results at the beginning
    conn = sqlite3.connect(DB_PATH)
    try:
        show_recent_rca_results(conn, limit=10)
    finally:
        conn.close()

    while True:
        user_input = input("\nEnter incident_id / r / q: ").strip().lower()

        if user_input == "q":
            print("Exiting RCA-to-recommendation testing.")
            break

        if user_input == "r":
            conn = sqlite3.connect(DB_PATH)
            try:
                show_recent_rca_results(conn, limit=10)
            finally:
                conn.close()
            continue

        if not user_input:
            print("Please enter an incident_id, 'r', or 'q'.")
            continue

        try:
            incident_id = int(user_input)
        except ValueError:
            print("Invalid input. Please enter a number, 'r', or 'q'.")
            continue

        try:
            run_recommendation_from_rca(incident_id)
        except Exception as e:
            print(f"\nError while processing incident_id={incident_id}: {e}")
            print("You can try another incident_id.")


if __name__ == "__main__":
    main()