import re
import sqlite3
from pathlib import Path
import pandas as pd

DB_PATH = Path("database/cement_rca.db")


def clean_text(value):
    if value is None:
        return ""
    text = str(value).strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def normalize_text(value):
    text = clean_text(value)
    text = re.sub(r"[^a-z0-9\s./_-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_equipment(value):
    text = clean_text(value)
    text = re.sub(r"[^a-z0-9]", "", text)
    return text


def save_query(
    problem_text,
    area=None,
    equipment_no=None,
    maintenance_category=None,
    query_text=None,
    model_version="V5"
):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute("""
    INSERT INTO recommendation_queries (
        problem_text,
        normalized_problem_text,
        area,
        normalized_area,
        equipment_no,
        normalized_equipment_no,
        maintenance_category,
        query_text,
        model_version
    )
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        problem_text,
        normalize_text(problem_text),
        area,
        normalize_text(area) if area else None,
        equipment_no,
        normalize_equipment(equipment_no) if equipment_no else None,
        normalize_text(maintenance_category) if maintenance_category else None,
        query_text,
        model_version
    ))

    query_id = cur.lastrowid
    conn.commit()
    conn.close()
    return query_id


def save_result_section(query_id, section_name, result_df: pd.DataFrame):
    if result_df is None or result_df.empty:
        return

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    for rank, (_, row) in enumerate(result_df.iterrows(), start=1):
        cur.execute("""
        INSERT INTO recommendation_results (
            query_id,
            case_id,
            section_name,
            rank_position,
            report_id,
            report_date,
            area,
            equipment_no,
            maintenance_category,
            problem_description,
            action_taken,
            problem_similarity,
            case_similarity,
            final_score,
            local_history_score,
            equipment_match,
            area_match,
            category_match,
            keyword_overlap,
            action_style_overlap,
            logistics_flag,
            selected_tier
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            query_id,
            int(row["case_id"]),
            section_name,
            rank,
            row.get("report_id"),
            row.get("report_date"),
            row.get("area"),
            row.get("equipment_no"),
            row.get("maintenance_category"),
            row.get("problem_description"),
            row.get("action_taken"),
            float(row.get("problem_similarity", 0)) if pd.notna(row.get("problem_similarity")) else None,
            float(row.get("case_similarity", 0)) if pd.notna(row.get("case_similarity")) else None,
            float(row.get("final_score", 0)) if pd.notna(row.get("final_score")) else None,
            float(row.get("local_history_score", 0)) if pd.notna(row.get("local_history_score")) else None,
            int(row.get("equipment_match", 0)) if pd.notna(row.get("equipment_match")) else None,
            int(row.get("area_match", 0)) if pd.notna(row.get("area_match")) else None,
            int(row.get("category_match", 0)) if pd.notna(row.get("category_match")) else None,
            int(row.get("keyword_overlap", 0)) if pd.notna(row.get("keyword_overlap")) else None,
            int(row.get("action_style_overlap", 0)) if pd.notna(row.get("action_style_overlap")) else None,
            int(row.get("logistics_flag", 0)) if pd.notna(row.get("logistics_flag")) else None,
            row.get("selected_tier"),
        ))

    conn.commit()
    conn.close()


def save_feedback(query_id, selected_case_id=None, accepted_flag=None, final_action=None, engineer_comment=None):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute("""
    INSERT INTO recommendation_feedback (
        query_id,
        selected_case_id,
        accepted_flag,
        final_action,
        engineer_comment
    )
    VALUES (?, ?, ?, ?, ?)
    """, (
        query_id,
        selected_case_id,
        accepted_flag,
        final_action,
        engineer_comment
    ))

    conn.commit()
    conn.close()

def save_validated_case_to_casebase(
    problem_text,
    final_action,
    area=None,
    equipment_no=None,
    maintenance_category=None,
    report_date=None,
    source_label="validated_user_case",
):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    norm_area = normalize_text(area) if area else None
    norm_equipment = normalize_equipment(equipment_no) if equipment_no else None
    norm_problem = normalize_text(problem_text) if problem_text else None
    norm_action = normalize_text(final_action) if final_action else None
    norm_category = normalize_text(maintenance_category) if maintenance_category else None

    case_text_parts = []
    if norm_area:
        case_text_parts.append(f"area: {norm_area}")
    if norm_equipment:
        case_text_parts.append(f"equipment: {norm_equipment}")
    if norm_category:
        case_text_parts.append(f"category: {norm_category}")
    if norm_problem:
        case_text_parts.append(f"problem: {norm_problem}")
    if norm_action:
        case_text_parts.append(f"action: {norm_action}")

    case_text = " | ".join(case_text_parts)

    cur.execute("SELECT COALESCE(MAX(report_id), 0) + 1 FROM maintenance_casebase")
    next_report_id = cur.fetchone()[0]

    cur.execute("""
    INSERT INTO maintenance_casebase (
        report_id,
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
        normalized_action_text,
        case_text
    )
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        next_report_id,
        report_date,
        area,
        equipment_no,
        source_label,
        norm_category,
        problem_text,
        final_action,
        norm_area,
        norm_equipment,
        norm_problem,
        norm_action,
        case_text,
    ))

    case_id = cur.lastrowid
    conn.commit()
    conn.close()
    return case_id