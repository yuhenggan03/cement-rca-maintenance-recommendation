import sqlite3
from pathlib import Path
import pandas as pd

DB_PATH = Path("database/cement_rca.db")


# =========================================================
# BASIC HELPERS
# =========================================================

def safe_num(value, default=0):
    try:
        if pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def safe_text(value, default=""):
    if value is None or pd.isna(value):
        return default
    return str(value)


def get_value(row, col, default=0):
    if col not in row.index:
        return default
    value = row[col]
    if pd.isna(value):
        return default
    return value


# =========================================================
# DATABASE SETUP
# =========================================================

def create_rca_results_table(conn):
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS rca_results (
        rca_id INTEGER PRIMARY KEY AUTOINCREMENT,
        incident_id INTEGER NOT NULL,

        area TEXT,
        equipment_group TEXT,
        incident_start TEXT,
        incident_end TEXT,
        duration_minutes REAL,

        probable_root_cause TEXT,
        root_cause_category TEXT,
        severity_level TEXT,
        rca_score REAL,

        evidence_summary TEXT,
        recommended_check TEXT,
        recommendation_query_text TEXT,

        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    )
    """)

    cur.execute("""
    CREATE INDEX IF NOT EXISTS idx_rca_results_incident_id
    ON rca_results(incident_id)
    """)

    conn.commit()


def clear_old_rca_results(conn):
    cur = conn.cursor()
    cur.execute("DELETE FROM rca_results")
    conn.commit()


# =========================================================
# LOAD INCIDENT FEATURES
# =========================================================

def load_incident_features(conn):
    df = pd.read_sql_query("""
    SELECT *
    FROM incident_features
    ORDER BY incident_id
    """, conn)

    return df


# =========================================================
# SEVERITY CLASSIFICATION
# =========================================================

def classify_severity(row):
    total_alarm_count = safe_num(get_value(row, "total_alarm_count", 0))
    duration_minutes = safe_num(get_value(row, "duration_minutes", 0))

    overload_count = safe_num(get_value(row, "overload_alarm_count", 0))
    trip_count = safe_num(get_value(row, "trip_alarm_count", 0))
    fault_count = safe_num(get_value(row, "fault_alarm_count", 0))

    # High severity: many alarms, long duration, or protection-related pattern
    if total_alarm_count >= 10 or duration_minutes >= 60:
        return "High"

    if overload_count > 0 or trip_count > 0 or fault_count >= 2:
        return "High"

    if total_alarm_count >= 4 or duration_minutes >= 15:
        return "Medium"

    return "Low"


# =========================================================
# RCA RULE ENGINE
# =========================================================

def infer_root_cause(row):
    """
    Rule-based RCA baseline.

    It checks alarm count features and keyword features extracted from SCADA alarms.
    The output is explainable and suitable as a first RCA engine.
    """

    # Alarm type counts
    overload_count = safe_num(get_value(row, "overload_alarm_count", 0))
    trip_count = safe_num(get_value(row, "trip_alarm_count", 0))
    fault_count = safe_num(get_value(row, "fault_alarm_count", 0))

    not_ready_count = safe_num(get_value(row, "not_ready_alarm_count", 0))
    return_fault_count = safe_num(get_value(row, "return_fault_alarm_count", 0))
    stop_related_count = safe_num(get_value(row, "stop_related_alarm_count", 0))
    local_stop_count = safe_num(get_value(row, "local_stop_alarm_count", 0))
    key_not_auto_count = safe_num(get_value(row, "key_not_auto_alarm_count", 0))
    auto_mode_count = safe_num(get_value(row, "auto_mode_selected_alarm_count", 0))

    total_alarm_count = safe_num(get_value(row, "total_alarm_count", 0))
    dominant_event_type = safe_text(get_value(row, "dominant_event_type", "other"))

    # Keyword counts
    motor_kw = safe_num(get_value(row, "motor_keyword_count", 0))
    supply_kw = safe_num(get_value(row, "supply_keyword_count", 0))
    breaker_kw = safe_num(get_value(row, "breaker_keyword_count", 0))
    mccb_kw = safe_num(get_value(row, "mccb_keyword_count", 0))
    vcb_kw = safe_num(get_value(row, "vcb_keyword_count", 0))
    cable_kw = safe_num(get_value(row, "cable_keyword_count", 0))
    contactor_kw = safe_num(get_value(row, "contactor_keyword_count", 0))
    relay_kw = safe_num(get_value(row, "relay_keyword_count", 0))
    communication_kw = safe_num(get_value(row, "communication_keyword_count", 0))
    encoder_kw = safe_num(get_value(row, "encoder_keyword_count", 0))
    sensor_kw = safe_num(get_value(row, "sensor_keyword_count", 0))
    interlock_kw = safe_num(get_value(row, "interlock_keyword_count", 0))
    limit_switch_kw = safe_num(get_value(row, "limit_switch_keyword_count", 0))
    emergency_kw = safe_num(get_value(row, "emergency_keyword_count", 0))
    temperature_kw = safe_num(get_value(row, "temperature_keyword_count", 0))

    evidence = []
    recommended_check = []

    # -----------------------------------------------------
    # Rule 1: electrical protection / motor trip
    # -----------------------------------------------------
    if overload_count > 0 or trip_count > 0 or fault_count > 0:
        score = 0.60

        if overload_count > 0:
            evidence.append(f"Overload alarm count = {int(overload_count)}")
            score += 0.08

        if trip_count > 0:
            evidence.append(f"Trip alarm count = {int(trip_count)}")
            score += 0.08

        if fault_count > 0:
            evidence.append(f"Fault alarm count = {int(fault_count)}")
            score += 0.06

        if motor_kw > 0:
            evidence.append(f"Motor keyword detected = {int(motor_kw)}")
            score += 0.05

        if cable_kw > 0:
            evidence.append(f"Cable keyword detected = {int(cable_kw)}")
            score += 0.03

        if contactor_kw > 0:
            evidence.append(f"Contactor keyword detected = {int(contactor_kw)}")
            score += 0.03

        recommended_check = [
            "Check motor load condition",
            "Check overload relay or protection setting",
            "Inspect contactor, cable, and motor terminal connection",
            "Check phase supply condition",
            "Reset protection only after confirming safe condition"
        ]

        return {
            "probable_root_cause": "Motor overload / electrical protection trip condition",
            "root_cause_category": "electrical_protection_trip",
            "rca_score": round(min(score, 1.0), 3),
            "evidence_summary": "; ".join(evidence),
            "recommended_check": "; ".join(recommended_check),
            "recommendation_query_text": "motor overload trip fault electrical protection"
        }

    # -----------------------------------------------------
    # Rule 2: local stop / operator stop condition
    # -----------------------------------------------------
    if local_stop_count > 0 or dominant_event_type == "local_stop":
        score = 0.55 + min(local_stop_count * 0.05, 0.30)

        evidence.append(f"Local stop alarm count = {int(local_stop_count)}")

        if emergency_kw > 0:
            evidence.append(f"Emergency keyword detected = {int(emergency_kw)}")
            score += 0.05

        recommended_check = [
            "Check local stop push button or emergency stop status",
            "Verify whether stop command was operator initiated",
            "Check control panel local/remote selection",
            "Inspect stop circuit and reset condition"
        ]

        return {
            "probable_root_cause": "Local stop / stop command condition",
            "root_cause_category": "local_stop_condition",
            "rca_score": round(min(score, 1.0), 3),
            "evidence_summary": "; ".join(evidence),
            "recommended_check": "; ".join(recommended_check),
            "recommendation_query_text": "local stop emergency stop command reset"
        }

    # -----------------------------------------------------
    # Rule 3: not ready / interlock issue
    # -----------------------------------------------------
    if not_ready_count > 0 or dominant_event_type == "not_ready":
        score = 0.55 + min(not_ready_count * 0.05, 0.30)

        evidence.append(f"Not ready alarm count = {int(not_ready_count)}")

        if interlock_kw > 0:
            evidence.append(f"Interlock keyword detected = {int(interlock_kw)}")
            score += 0.05

        if limit_switch_kw > 0:
            evidence.append(f"Limit switch keyword detected = {int(limit_switch_kw)}")
            score += 0.05

        recommended_check = [
            "Check ready permissive conditions",
            "Check interlock status",
            "Verify local/remote or auto/manual mode",
            "Inspect limit switch, sensor, or feedback signal",
            "Confirm equipment ready signal to PLC"
        ]

        return {
            "probable_root_cause": "Equipment not ready / permissive interlock issue",
            "root_cause_category": "not_ready_interlock",
            "rca_score": round(min(score, 1.0), 3),
            "evidence_summary": "; ".join(evidence),
            "recommended_check": "; ".join(recommended_check),
            "recommendation_query_text": "equipment not ready interlock permissive sensor limit switch"
        }

    # -----------------------------------------------------
    # Rule 4: return fault / feedback fault
    # -----------------------------------------------------
    if return_fault_count > 0 or dominant_event_type == "return_fault":
        score = 0.55 + min(return_fault_count * 0.05, 0.30)

        evidence.append(f"Return fault alarm count = {int(return_fault_count)}")

        if sensor_kw > 0:
            evidence.append(f"Sensor keyword detected = {int(sensor_kw)}")
            score += 0.05

        if limit_switch_kw > 0:
            evidence.append(f"Limit switch keyword detected = {int(limit_switch_kw)}")
            score += 0.05

        recommended_check = [
            "Check return feedback signal",
            "Inspect limit switch or sensor condition",
            "Check actuator movement or mechanical obstruction",
            "Verify PLC feedback input",
            "Check wiring continuity between field device and PLC"
        ]

        return {
            "probable_root_cause": "Return signal / feedback fault",
            "root_cause_category": "return_feedback_fault",
            "rca_score": round(min(score, 1.0), 3),
            "evidence_summary": "; ".join(evidence),
            "recommended_check": "; ".join(recommended_check),
            "recommendation_query_text": "return fault feedback sensor limit switch actuator"
        }

    # -----------------------------------------------------
    # Rule 5: key not auto / mode selection issue
    # -----------------------------------------------------
    if key_not_auto_count > 0 or dominant_event_type == "key_not_auto":
        score = 0.55 + min(key_not_auto_count * 0.05, 0.30)

        evidence.append(f"Key not auto alarm count = {int(key_not_auto_count)}")

        recommended_check = [
            "Check auto/manual selector switch",
            "Verify equipment is in auto mode",
            "Check local control panel mode selection",
            "Confirm remote start permissive condition"
        ]

        return {
            "probable_root_cause": "Auto/manual mode selection issue",
            "root_cause_category": "mode_selection_issue",
            "rca_score": round(min(score, 1.0), 3),
            "evidence_summary": "; ".join(evidence),
            "recommended_check": "; ".join(recommended_check),
            "recommendation_query_text": "key not auto auto manual mode selection"
        }

    # -----------------------------------------------------
    # Rule 6: communication / encoder / sensor issue
    # -----------------------------------------------------
    if communication_kw > 0 or encoder_kw > 0:
        score = 0.50

        if communication_kw > 0:
            evidence.append(f"Communication keyword detected = {int(communication_kw)}")
            score += 0.10

        if encoder_kw > 0:
            evidence.append(f"Encoder keyword detected = {int(encoder_kw)}")
            score += 0.10

        recommended_check = [
            "Check communication cable and connector",
            "Check encoder wiring and power supply",
            "Verify communication module status",
            "Check PLC input or network communication status",
            "Reset communication only after physical connection is verified"
        ]

        return {
            "probable_root_cause": "Communication / encoder feedback issue",
            "root_cause_category": "communication_feedback_issue",
            "rca_score": round(min(score, 1.0), 3),
            "evidence_summary": "; ".join(evidence),
            "recommended_check": "; ".join(recommended_check),
            "recommendation_query_text": "encoder communication loss feedback wiring connector"
        }

    # -----------------------------------------------------
    # Rule 7: supply / breaker issue
    # -----------------------------------------------------
    if supply_kw > 0 or breaker_kw > 0 or mccb_kw > 0 or vcb_kw > 0:
        score = 0.50

        if supply_kw > 0:
            evidence.append(f"Supply keyword detected = {int(supply_kw)}")
            score += 0.08

        if breaker_kw > 0 or mccb_kw > 0 or vcb_kw > 0:
            evidence.append("Breaker / MCCB / VCB keyword detected")
            score += 0.08

        recommended_check = [
            "Check incoming supply",
            "Check MCCB, VCB, or breaker status",
            "Verify protection relay status",
            "Check voltage supply and control supply",
            "Reset breaker only after confirming fault cleared"
        ]

        return {
            "probable_root_cause": "Power supply / breaker protection issue",
            "root_cause_category": "power_supply_breaker_issue",
            "rca_score": round(min(score, 1.0), 3),
            "evidence_summary": "; ".join(evidence),
            "recommended_check": "; ".join(recommended_check),
            "recommendation_query_text": "incoming supply breaker mccb vcb trip reset"
        }

    # -----------------------------------------------------
    # Rule 8: temperature / overheating issue
    # -----------------------------------------------------
    if temperature_kw > 0:
        score = 0.50 + min(temperature_kw * 0.05, 0.30)

        evidence.append(f"Temperature keyword detected = {int(temperature_kw)}")

        recommended_check = [
            "Check motor or bearing temperature",
            "Inspect cooling fan and ventilation",
            "Check lubrication condition",
            "Verify overload condition and motor current",
            "Monitor temperature after corrective action"
        ]

        return {
            "probable_root_cause": "Temperature / overheating condition",
            "root_cause_category": "temperature_overheating",
            "rca_score": round(min(score, 1.0), 3),
            "evidence_summary": "; ".join(evidence),
            "recommended_check": "; ".join(recommended_check),
            "recommendation_query_text": "temperature overheating motor bearing cooling"
        }

    # -----------------------------------------------------
    # Rule 9: multi-alarm sequence
    # -----------------------------------------------------
    if total_alarm_count >= 5:
        evidence.append(f"Total alarm count = {int(total_alarm_count)}")
        evidence.append(f"Dominant event type = {dominant_event_type}")

        recommended_check = [
            "Review first alarm in the sequence",
            "Check dominant alarm type",
            "Inspect affected equipment group",
            "Compare with historical maintenance cases",
            "Perform manual sequence-of-events review"
        ]

        return {
            "probable_root_cause": "Multiple alarm sequence requiring further review",
            "root_cause_category": "multi_alarm_sequence",
            "rca_score": 0.45,
            "evidence_summary": "; ".join(evidence),
            "recommended_check": "; ".join(recommended_check),
            "recommendation_query_text": f"{dominant_event_type} multiple alarm sequence"
        }

    # -----------------------------------------------------
    # Default fallback
    # -----------------------------------------------------
    evidence.append("No dominant RCA pattern detected")
    evidence.append(f"Dominant event type = {dominant_event_type}")

    return {
        "probable_root_cause": "Unknown / insufficient alarm pattern",
        "root_cause_category": "unknown",
        "rca_score": 0.20,
        "evidence_summary": "; ".join(evidence),
        "recommended_check": "Review raw alarm evidence and compare with maintenance history",
        "recommendation_query_text": f"{dominant_event_type} alarm condition"
    }


# =========================================================
# SAVE RCA RESULTS
# =========================================================

def save_rca_results(conn, results_df):
    cur = conn.cursor()

    for _, row in results_df.iterrows():
        cur.execute("""
        INSERT INTO rca_results (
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
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            int(row["incident_id"]),
            row.get("area"),
            row.get("equipment_group"),
            row.get("incident_start"),
            row.get("incident_end"),
            safe_num(row.get("duration_minutes"), 0),
            row.get("probable_root_cause"),
            row.get("root_cause_category"),
            row.get("severity_level"),
            safe_num(row.get("rca_score"), 0),
            row.get("evidence_summary"),
            row.get("recommended_check"),
            row.get("recommendation_query_text"),
        ))

    conn.commit()


# =========================================================
# MAIN RCA PIPELINE
# =========================================================

def run_rca_inference():
    print("=== RCA Inference Engine ===")
    print(f"Database: {DB_PATH}")

    conn = sqlite3.connect(DB_PATH)

    try:
        create_rca_results_table(conn)
        clear_old_rca_results(conn)

        print("\nLoading incident_features...")
        features_df = load_incident_features(conn)
        print(f"Loaded {len(features_df)} incident feature rows.")

        if features_df.empty:
            print("No incident_features found. Run rca_group_and_extract.py first.")
            return

        print("\nRunning RCA rule inference...")

        results = []

        for _, row in features_df.iterrows():
            rca = infer_root_cause(row)
            severity = classify_severity(row)

            results.append({
                "incident_id": row["incident_id"],
                "area": row.get("area"),
                "equipment_group": row.get("equipment_group"),
                "incident_start": row.get("incident_start"),
                "incident_end": row.get("incident_end"),
                "duration_minutes": row.get("duration_minutes"),

                "probable_root_cause": rca["probable_root_cause"],
                "root_cause_category": rca["root_cause_category"],
                "severity_level": severity,
                "rca_score": rca["rca_score"],
                "evidence_summary": rca["evidence_summary"],
                "recommended_check": rca["recommended_check"],
                "recommendation_query_text": rca["recommendation_query_text"],
            })

        results_df = pd.DataFrame(results)

        print("\nRCA result preview:")
        print(results_df.head(10))

        print("\nRoot cause category distribution:")
        print(results_df["root_cause_category"].value_counts())

        print("\nSeverity distribution:")
        print(results_df["severity_level"].value_counts())

        print("\nSaving RCA results...")
        save_rca_results(conn, results_df)

        print("\nDone. rca_results table updated.")
        print(f"Total RCA results saved: {len(results_df)}")

    finally:
        conn.close()


if __name__ == "__main__":
    run_rca_inference()