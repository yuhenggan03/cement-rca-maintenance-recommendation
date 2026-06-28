import sqlite3
from pathlib import Path
import pandas as pd

DB_PATH = Path("database/cement_rca.db")


def load_maintenance_reports(conn):
    query = """
    SELECT
        report_id,
        source_file,
        source_sheet,
        report_date,
        area,
        equipment_no,
        service_repair,
        maintenance_category,
        problem_description,
        action_taken,
        normalized_area,
        normalized_equipment_no,
        normalized_problem_text,
        normalized_action_text
    FROM maintenance_reports
    ORDER BY report_id
    """
    return pd.read_sql_query(query, conn)


def clear_old_casebase(conn):
    cur = conn.cursor()
    cur.execute("DELETE FROM maintenance_casebase;")
    conn.commit()


def build_case_text(row):
    parts = []

    if pd.notna(row.get("normalized_area")) and row["normalized_area"]:
        parts.append(f"area: {row['normalized_area']}")

    if pd.notna(row.get("normalized_equipment_no")) and row["normalized_equipment_no"]:
        parts.append(f"equipment: {row['normalized_equipment_no']}")

    if pd.notna(row.get("maintenance_category")) and row["maintenance_category"]:
        parts.append(f"category: {row['maintenance_category']}")

    if pd.notna(row.get("normalized_problem_text")) and row["normalized_problem_text"]:
        parts.append(f"problem: {row['normalized_problem_text']}")

    return " | ".join(parts) if parts else None


def filter_useful_cases(df):
    # Keep rows that have both problem and action
    df = df[
        df["normalized_problem_text"].notna() &
        df["normalized_action_text"].notna()
    ].copy()

    # Remove very short problem descriptions
    df = df[df["normalized_problem_text"].str.len() >= 5].copy()

    # Remove very short actions
    df = df[df["normalized_action_text"].str.len() >= 3].copy()

    return df


def remove_duplicates(df):
    # Remove near-duplicate rows using normalized fields
    df = df.drop_duplicates(
        subset=[
            "normalized_area",
            "normalized_equipment_no",
            "maintenance_category",
            "normalized_problem_text",
            "normalized_action_text"
        ]
    ).copy()

    return df


def build_casebase(df):
    df = filter_useful_cases(df)
    df = remove_duplicates(df)

    df["case_text"] = df.apply(build_case_text, axis=1)

    casebase_df = df[[
        "report_id",
        "source_file",
        "source_sheet",
        "report_date",
        "area",
        "equipment_no",
        "service_repair",
        "maintenance_category",
        "problem_description",
        "action_taken",
        "normalized_area",
        "normalized_equipment_no",
        "normalized_problem_text",
        "normalized_action_text",
        "case_text"
    ]].copy()

    return casebase_df


def main():
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found: {DB_PATH}")

    conn = sqlite3.connect(DB_PATH)

    print("Loading maintenance reports...")
    df = load_maintenance_reports(conn)
    print(f"Loaded {len(df)} maintenance rows.")

    if df.empty:
        print("No maintenance reports found.")
        conn.close()
        return

    print("Clearing old maintenance casebase...")
    clear_old_casebase(conn)

    print("Building maintenance casebase...")
    casebase_df = build_casebase(df)

    print(f"Built {len(casebase_df)} casebase rows.")
    print(casebase_df.head())

    print("Saving maintenance casebase to database...")
    casebase_df.to_sql("maintenance_casebase", conn, if_exists="append", index=False)

    conn.close()
    print("Done. maintenance_casebase table updated.")


if __name__ == "__main__":
    main()