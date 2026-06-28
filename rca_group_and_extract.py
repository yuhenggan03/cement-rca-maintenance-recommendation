import re
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd


# =========================================================
# CONFIGURATION
# =========================================================

DB_PATH = Path("database/cement_rca.db")

# Time gap rule:
# If alarms from the same area/equipment group are more than this gap apart,
# they become a new incident.
INCIDENT_GAP_MINUTES = 10

# Rebuild generated RCA tables each time.
# This will NOT delete raw alarm_events.
REBUILD_TABLES = True


# =========================================================
# BASIC TEXT HELPERS
# =========================================================

def clean_text(value) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    text = re.sub(r"\s+", " ", text)
    return text


def normalize_text(value) -> str:
    text = clean_text(value).lower()
    text = re.sub(r"[^a-z0-9\s./_>\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_tag(value) -> str:
    text = normalize_text(value)
    text = text.replace(" ", "")
    return text


def safe_to_datetime(value):
    try:
        return pd.to_datetime(value, errors="coerce")
    except Exception:
        return pd.NaT


def keyword_count(text: str, keywords: List[str]) -> int:
    text = normalize_text(text)
    count = 0
    for kw in keywords:
        kw_n = normalize_text(kw)
        if " " in kw_n:
            if kw_n in text:
                count += 1
        else:
            if re.search(rf"\b{re.escape(kw_n)}\b", text):
                count += 1
    return count


# =========================================================
# EVENT TYPE NORMALIZATION
# =========================================================

def normalize_event_type(event_text) -> str:
    text = normalize_text(event_text)

    if not text:
        return "other"

    if "overload" in text:
        return "overload"
    if "not ready" in text or "not_ready" in text:
        return "not_ready"
    if "return fault" in text:
        return "return_fault"
    if "keynotauto" in text or "key not auto" in text:
        return "key_not_auto"
    if "loc stop" in text or "local stop" in text:
        return "local_stop"
    if "auto mode selected" in text:
        return "auto_mode_selected"
    if "trip" in text:
        return "trip"
    if "fault" in text:
        return "fault"
    if "start" in text:
        return "start_related"
    if "stop" in text or "stopped" in text:
        return "stop_related"

    return "other"


def build_alarm_text(row: pd.Series) -> str:
    parts = []

    for col in [
        "subject",
        "text_raw",
        "tag_name",
        "tag_description",
        "event_text",
        "category",
        "class_name",
        "kind",
        "normalized_event_type",
        "normalized_tag_description",
    ]:
        if col in row.index:
            value = clean_text(row.get(col))
            if value:
                parts.append(value)

    return " | ".join(parts)


def get_equipment_group(row: pd.Series) -> str:
    """
    Create a rough equipment group from tag name.
    Example:
        545.FN.16.MOTOR -> 545_fn
        A1C_RF_05       -> a1c_rf

    If tag is missing, use tag description or subject.
    """
    tag = ""

    for col in ["normalized_tag_name", "tag_name", "tag_description", "subject"]:
        if col in row.index:
            tag = normalize_tag(row.get(col))
            if tag:
                break

    if not tag:
        return "unknown_equipment"

    parts = [p for p in re.split(r"[./_>\-]+", tag) if p]

    if len(parts) >= 2:
        return f"{parts[0]}_{parts[1]}"
    elif len(parts) == 1:
        return parts[0]
    else:
        return "unknown_equipment"


# =========================================================
# DATABASE SETUP
# =========================================================

def table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    cur = conn.cursor()
    cur.execute("""
        SELECT name
        FROM sqlite_master
        WHERE type='table' AND name=?
    """, (table_name,))
    return cur.fetchone() is not None


def ensure_alarm_events_incident_id(conn: sqlite3.Connection):
    cur = conn.cursor()
    cur.execute("PRAGMA table_info(alarm_events)")
    cols = [row[1] for row in cur.fetchall()]

    if "incident_id" not in cols:
        cur.execute("ALTER TABLE alarm_events ADD COLUMN incident_id INTEGER")
        conn.commit()
        print("Added incident_id column to alarm_events.")


def create_generated_tables(conn: sqlite3.Connection):
    cur = conn.cursor()

    if REBUILD_TABLES:
        cur.execute("DROP TABLE IF EXISTS alarm_incidents")
        cur.execute("DROP TABLE IF EXISTS incident_features")

    cur.execute("""
    CREATE TABLE IF NOT EXISTS alarm_incidents (
        incident_id INTEGER PRIMARY KEY AUTOINCREMENT,
        area TEXT,
        equipment_group TEXT,
        incident_start TEXT,
        incident_end TEXT,
        duration_minutes REAL,
        total_alarm_count INTEGER,
        unique_tag_count INTEGER,
        first_event_text TEXT,
        last_event_text TEXT,
        dominant_event_type TEXT,
        source_files TEXT,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS incident_features (
        incident_id INTEGER PRIMARY KEY,
        area TEXT,
        equipment_group TEXT,
        incident_start TEXT,
        incident_end TEXT,
        duration_minutes REAL,

        total_alarm_count INTEGER,
        unique_tag_count INTEGER,
        unique_event_type_count INTEGER,

        first_event_type TEXT,
        last_event_type TEXT,
        dominant_event_type TEXT,

        overload_alarm_count INTEGER,
        trip_alarm_count INTEGER,
        fault_alarm_count INTEGER,
        not_ready_alarm_count INTEGER,
        return_fault_alarm_count INTEGER,
        stop_related_alarm_count INTEGER,
        local_stop_alarm_count INTEGER,
        key_not_auto_alarm_count INTEGER,
        auto_mode_selected_alarm_count INTEGER,
        start_related_alarm_count INTEGER,
        other_alarm_count INTEGER,

        motor_keyword_count INTEGER,
        supply_keyword_count INTEGER,
        breaker_keyword_count INTEGER,
        mccb_keyword_count INTEGER,
        vcb_keyword_count INTEGER,
        cable_keyword_count INTEGER,
        contactor_keyword_count INTEGER,
        relay_keyword_count INTEGER,
        sensor_keyword_count INTEGER,
        communication_keyword_count INTEGER,
        encoder_keyword_count INTEGER,
        temperature_keyword_count INTEGER,
        emergency_keyword_count INTEGER,
        interlock_keyword_count INTEGER,
        limit_switch_keyword_count INTEGER,

        min_priority REAL,
        max_priority REAL,
        mean_priority REAL,

        evidence_text TEXT,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    )
    """)

    conn.commit()


# =========================================================
# LOAD ALARM EVENTS
# =========================================================

def load_alarm_events(conn: sqlite3.Connection) -> pd.DataFrame:
    if not table_exists(conn, "alarm_events"):
        raise RuntimeError("alarm_events table not found. Please import SCADA alarms first.")

    df = pd.read_sql_query("""
        SELECT rowid AS alarm_rowid, *
        FROM alarm_events
        ORDER BY in_time
    """, conn)

    if df.empty:
        raise RuntimeError("alarm_events table is empty.")

    return df


def prepare_alarm_events(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Standardize required columns
    if "area" not in df.columns:
        df["area"] = "Unknown"

    if "event_text" not in df.columns:
        df["event_text"] = ""

    if "normalized_event_type" not in df.columns:
        df["normalized_event_type"] = df["event_text"].apply(normalize_event_type)
    else:
        df["normalized_event_type"] = df["normalized_event_type"].fillna("")
        df.loc[df["normalized_event_type"].eq(""), "normalized_event_type"] = (
            df.loc[df["normalized_event_type"].eq(""), "event_text"].apply(normalize_event_type)
        )

    if "normalized_tag_name" not in df.columns:
        if "tag_name" in df.columns:
            df["normalized_tag_name"] = df["tag_name"].apply(normalize_tag)
        else:
            df["normalized_tag_name"] = ""

    if "normalized_tag_description" not in df.columns:
        if "tag_description" in df.columns:
            df["normalized_tag_description"] = df["tag_description"].apply(normalize_text)
        else:
            df["normalized_tag_description"] = ""

    # Time handling
    df["event_time"] = pd.NaT

    if "in_time" in df.columns:
        df["event_time"] = df["in_time"].apply(safe_to_datetime)

    if "out_time" in df.columns:
        out_time = df["out_time"].apply(safe_to_datetime)
        df["event_time"] = df["event_time"].fillna(out_time)

    df = df.dropna(subset=["event_time"]).copy()

    # End time
    if "out_time" in df.columns:
        df["event_end_time"] = df["out_time"].apply(safe_to_datetime)
    else:
        df["event_end_time"] = pd.NaT

    df["event_end_time"] = df["event_end_time"].fillna(df["event_time"])

    # Area and grouping key
    df["area_clean"] = df["area"].apply(lambda x: clean_text(x) if clean_text(x) else "Unknown")
    df["equipment_group"] = df.apply(get_equipment_group, axis=1)
    df["group_key"] = df["area_clean"].str.lower() + "||" + df["equipment_group"]

    # Combined alarm text
    df["alarm_text"] = df.apply(build_alarm_text, axis=1)

    # Numeric priority
    if "priority" in df.columns:
        df["priority_num"] = pd.to_numeric(df["priority"], errors="coerce")
    else:
        df["priority_num"] = pd.NA

    return df


# =========================================================
# INCIDENT GROUPING
# =========================================================

def assign_temporary_incidents(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # First sorting must use group_key, event_time, alarm_rowid
    # Do NOT use temp_incident_id here because it has not been created yet.
    df = df.sort_values(["group_key", "event_time", "alarm_rowid"]).reset_index(drop=True)

    incident_gap = pd.Timedelta(minutes=INCIDENT_GAP_MINUTES)

    temp_ids = []
    current_temp_id = 0

    for group_key, group_df in df.groupby("group_key", sort=False):
        previous_time = None

        for idx, row in group_df.iterrows():
            current_time = row["event_time"]

            if previous_time is None:
                current_temp_id += 1
            else:
                time_gap = current_time - previous_time
                if time_gap > incident_gap:
                    current_temp_id += 1

            temp_ids.append((idx, current_temp_id))
            previous_time = current_time

    temp_id_series = pd.Series(
        data=[item[1] for item in temp_ids],
        index=[item[0] for item in temp_ids]
    )

    # Create temp_incident_id here
    df["temp_incident_id"] = temp_id_series

    # Now it is safe to sort by temp_incident_id
    df = df.sort_values(["temp_incident_id", "event_time", "alarm_rowid"]).reset_index(drop=True)

    return df


def get_dominant_event_type(types: pd.Series) -> str:
    if types.empty:
        return "other"
    counts = types.value_counts()
    return str(counts.index[0])


def build_incident_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for temp_id, g in df.groupby("temp_incident_id"):
        g = g.sort_values("event_time")

        incident_start = g["event_time"].min()
        incident_end = g["event_end_time"].max()

        if pd.isna(incident_end) or incident_end < incident_start:
            incident_end = g["event_time"].max()

        duration_minutes = round((incident_end - incident_start).total_seconds() / 60, 3)

        source_files = ""
        if "source_file" in g.columns:
            source_files = "; ".join(sorted(g["source_file"].dropna().astype(str).unique()))

        tag_count = 0
        if "normalized_tag_name" in g.columns:
            tag_count = g["normalized_tag_name"].dropna().nunique()

        rows.append({
            "temp_incident_id": temp_id,
            "area": g["area_clean"].iloc[0],
            "equipment_group": g["equipment_group"].iloc[0],
            "incident_start": incident_start.strftime("%Y-%m-%d %H:%M:%S"),
            "incident_end": incident_end.strftime("%Y-%m-%d %H:%M:%S"),
            "duration_minutes": duration_minutes,
            "total_alarm_count": int(len(g)),
            "unique_tag_count": int(tag_count),
            "first_event_text": clean_text(g["event_text"].iloc[0]) if "event_text" in g.columns else "",
            "last_event_text": clean_text(g["event_text"].iloc[-1]) if "event_text" in g.columns else "",
            "dominant_event_type": get_dominant_event_type(g["normalized_event_type"]),
            "source_files": source_files,
        })

    return pd.DataFrame(rows)


def insert_incidents_and_update_events(conn: sqlite3.Connection, df: pd.DataFrame, incidents_df: pd.DataFrame) -> pd.DataFrame:
    cur = conn.cursor()

    temp_to_real: Dict[int, int] = {}

    for _, row in incidents_df.iterrows():
        cur.execute("""
            INSERT INTO alarm_incidents (
                area,
                equipment_group,
                incident_start,
                incident_end,
                duration_minutes,
                total_alarm_count,
                unique_tag_count,
                first_event_text,
                last_event_text,
                dominant_event_type,
                source_files
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            row["area"],
            row["equipment_group"],
            row["incident_start"],
            row["incident_end"],
            float(row["duration_minutes"]),
            int(row["total_alarm_count"]),
            int(row["unique_tag_count"]),
            row["first_event_text"],
            row["last_event_text"],
            row["dominant_event_type"],
            row["source_files"],
        ))

        real_incident_id = cur.lastrowid
        temp_to_real[int(row["temp_incident_id"])] = real_incident_id

    conn.commit()

    df["incident_id"] = df["temp_incident_id"].map(temp_to_real)

    print("Updating alarm_events.incident_id...")
    for _, row in df.iterrows():
        cur.execute("""
            UPDATE alarm_events
            SET incident_id = ?
            WHERE rowid = ?
        """, (
            int(row["incident_id"]),
            int(row["alarm_rowid"]),
        ))

    conn.commit()

    incidents_df["incident_id"] = incidents_df["temp_incident_id"].map(temp_to_real)
    return incidents_df


# =========================================================
# FEATURE EXTRACTION
# =========================================================

def count_event_type(g: pd.DataFrame, event_type: str) -> int:
    return int((g["normalized_event_type"] == event_type).sum())


def count_stop_related(g: pd.DataFrame) -> int:
    return int(g["normalized_event_type"].isin(["stop_related", "local_stop"]).sum())


def build_evidence_text(g: pd.DataFrame, max_lines: int = 5) -> str:
    g = g.sort_values("event_time").head(max_lines)

    lines = []
    for _, row in g.iterrows():
        event_time = row["event_time"].strftime("%Y-%m-%d %H:%M:%S")
        event_type = row.get("normalized_event_type", "other")
        tag = row.get("tag_name", "")
        event_text = row.get("event_text", "")
        desc = row.get("tag_description", "")

        line = f"{event_time} | {event_type} | {tag} | {event_text} | {desc}"
        lines.append(line)

    return "\n".join(lines)


def extract_features(df: pd.DataFrame, incidents_df: pd.DataFrame) -> pd.DataFrame:
    feature_rows = []

    keyword_groups = {
        "motor_keyword_count": ["motor"],
        "supply_keyword_count": ["supply", "incoming supply", "no supply"],
        "breaker_keyword_count": ["breaker", "gcb"],
        "mccb_keyword_count": ["mccb"],
        "vcb_keyword_count": ["vcb"],
        "cable_keyword_count": ["cable"],
        "contactor_keyword_count": ["contactor"],
        "relay_keyword_count": ["relay"],
        "sensor_keyword_count": ["sensor", "probe"],
        "communication_keyword_count": ["communication", "comm", "network", "modbus"],
        "encoder_keyword_count": ["encoder"],
        "temperature_keyword_count": ["temperature", "temp", "hot", "overheat"],
        "emergency_keyword_count": ["emergency", "emg", "e-stop", "estop"],
        "interlock_keyword_count": ["interlock", "permissive"],
        "limit_switch_keyword_count": ["limit switch", "limiter", "limit"],
    }

    incident_lookup = incidents_df.set_index("incident_id").to_dict(orient="index")

    for incident_id, g in df.groupby("incident_id"):
        g = g.sort_values("event_time")

        meta = incident_lookup.get(int(incident_id), {})

        all_text = " ".join(g["alarm_text"].fillna("").astype(str).tolist())

        priority_series = pd.to_numeric(g["priority_num"], errors="coerce")

        row = {
            "incident_id": int(incident_id),
            "area": meta.get("area", g["area_clean"].iloc[0]),
            "equipment_group": meta.get("equipment_group", g["equipment_group"].iloc[0]),
            "incident_start": meta.get("incident_start"),
            "incident_end": meta.get("incident_end"),
            "duration_minutes": meta.get("duration_minutes", 0),

            "total_alarm_count": int(len(g)),
            "unique_tag_count": int(g["normalized_tag_name"].dropna().nunique()),
            "unique_event_type_count": int(g["normalized_event_type"].dropna().nunique()),

            "first_event_type": str(g["normalized_event_type"].iloc[0]),
            "last_event_type": str(g["normalized_event_type"].iloc[-1]),
            "dominant_event_type": get_dominant_event_type(g["normalized_event_type"]),

            "overload_alarm_count": count_event_type(g, "overload"),
            "trip_alarm_count": count_event_type(g, "trip"),
            "fault_alarm_count": count_event_type(g, "fault"),
            "not_ready_alarm_count": count_event_type(g, "not_ready"),
            "return_fault_alarm_count": count_event_type(g, "return_fault"),
            "stop_related_alarm_count": count_stop_related(g),
            "local_stop_alarm_count": count_event_type(g, "local_stop"),
            "key_not_auto_alarm_count": count_event_type(g, "key_not_auto"),
            "auto_mode_selected_alarm_count": count_event_type(g, "auto_mode_selected"),
            "start_related_alarm_count": count_event_type(g, "start_related"),
            "other_alarm_count": count_event_type(g, "other"),

            "min_priority": float(priority_series.min()) if priority_series.notna().any() else None,
            "max_priority": float(priority_series.max()) if priority_series.notna().any() else None,
            "mean_priority": float(priority_series.mean()) if priority_series.notna().any() else None,

            "evidence_text": build_evidence_text(g),
        }

        for feature_name, keywords in keyword_groups.items():
            row[feature_name] = keyword_count(all_text, keywords)

        feature_rows.append(row)

    return pd.DataFrame(feature_rows)


def save_incident_features(conn: sqlite3.Connection, features_df: pd.DataFrame):
    features_df.to_sql("incident_features", conn, if_exists="append", index=False)


# =========================================================
# MAIN PIPELINE
# =========================================================

def run_pipeline():
    print("=== RCA Grouping + Feature Extraction Pipeline ===")
    print(f"Database: {DB_PATH}")
    print(f"Incident gap: {INCIDENT_GAP_MINUTES} minutes")

    conn = sqlite3.connect(DB_PATH)

    try:
        ensure_alarm_events_incident_id(conn)
        create_generated_tables(conn)

        print("\nLoading alarm_events...")
        raw_df = load_alarm_events(conn)
        print(f"Loaded {len(raw_df)} alarm rows.")

        print("\nPreparing alarm events...")
        df = prepare_alarm_events(raw_df)
        print(f"Valid timestamp alarm rows: {len(df)}")

        if df.empty:
            print("No valid alarm rows after timestamp parsing.")
            return

        print("\nGrouping alarms into incidents...")
        df = assign_temporary_incidents(df)
        temp_count = df["temp_incident_id"].nunique()
        print(f"Grouped into {temp_count} temporary incidents.")

        print("\nBuilding incident summary...")
        incidents_df = build_incident_summary(df)

        print("\nSaving incidents and updating alarm_events...")
        incidents_df = insert_incidents_and_update_events(conn, df, incidents_df)

        print("\nExtracting incident features...")
        features_df = extract_features(df, incidents_df)
        print(f"Extracted {len(features_df)} incident feature rows.")

        print("\nSaving incident features...")
        save_incident_features(conn, features_df)

        print("\n=== SUMMARY ===")
        print(f"Alarm rows used              : {len(df)}")
        print(f"Incidents created            : {len(incidents_df)}")
        print(f"Incident features generated  : {len(features_df)}")

        print("\nIncident size statistics:")
        print(df.groupby("incident_id").size().describe())

        print("\nDominant event type distribution:")
        print(features_df["dominant_event_type"].value_counts())

        print("\nDone. alarm_incidents and incident_features updated.")

    finally:
        conn.close()


if __name__ == "__main__":
    run_pipeline()