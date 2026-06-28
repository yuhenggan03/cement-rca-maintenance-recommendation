import re
import csv
import sqlite3
from pathlib import Path
import pandas as pd

DB_PATH = Path("database/cement_rca.db")
SCADA_DIR = Path("scada_data")


def clean_text(value):
    if pd.isna(value):
        return None
    text = str(value).strip()
    text = re.sub(r"\s+", " ", text)
    return text if text else None


def normalize_text(value):
    text = clean_text(value)
    if not text:
        return None
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s./_>-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_tag_name(value):
    text = normalize_text(value)
    if not text:
        return None
    return text.replace(" ", "")


def get_duration_seconds(in_time, out_time):
    if pd.isna(in_time) or pd.isna(out_time):
        return None
    try:
        start = pd.to_datetime(in_time)
        end = pd.to_datetime(out_time)
        return round((end - start).total_seconds(), 3)
    except Exception:
        return None


def normalize_event_type(event_text):
    text = normalize_text(event_text)
    if not text:
        return None

    if "overload" in text:
        return "overload"
    if "not ready" in text:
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


def read_scada_csv(file_path: Path) -> pd.DataFrame:
    # First try normal pandas read
    try:
        df = pd.read_csv(file_path, encoding="utf-16")
        if len(df.columns) > 1:
            return df
    except Exception:
        pass

    # Fallback: use Python csv parser
    rows = []
    with open(file_path, "r", encoding="utf-16", newline="") as f:
        reader = csv.reader(f, delimiter=",", quotechar='"')
        for row in reader:
            rows.append(row)

    if not rows:
        raise ValueError(f"No data found in file: {file_path.name}")

    header = rows[0]
    data = rows[1:]

    fixed_data = []
    for row in data:
        if len(row) < len(header):
            row = row + [None] * (len(header) - len(row))
        elif len(row) > len(header):
            row = row[:len(header)]
        fixed_data.append(row)

    return pd.DataFrame(fixed_data, columns=header)


def import_scada():
    if not SCADA_DIR.exists():
        raise FileNotFoundError(f"SCADA directory not found: {SCADA_DIR}")

    conn = sqlite3.connect(DB_PATH)

    csv_files = sorted(SCADA_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {SCADA_DIR}")

    print(f"Found {len(csv_files)} SCADA files")

    total_rows = 0

    for file_path in csv_files:
        df = read_scada_csv(file_path)
        print(f"{file_path.name} columns: {list(df.columns)}")

        expected_cols = [
            "Severity", "Subject", "Text", "Tag Name", "Tag Description",
            "Priority", "Event Text", "In Time", "Out Time", "Area",
            "Category", "Importance", "Class", "Kind"
        ]

        missing = [c for c in expected_cols if c not in df.columns]
        if missing:
            print(f"Skipping {file_path.name}: missing columns {missing}")
            continue

        cleaned = pd.DataFrame({
            "source_file": file_path.name,
            "severity": df["Severity"].apply(clean_text),
            "subject": df["Subject"].apply(clean_text),
            "text_raw": df["Text"].apply(clean_text),
            "tag_name": df["Tag Name"].apply(clean_text),
            "tag_description": df["Tag Description"].apply(clean_text),
            "priority": pd.to_numeric(df["Priority"], errors="coerce"),
            "event_text": df["Event Text"].apply(clean_text),
            "in_time": pd.to_datetime(df["In Time"], errors="coerce").astype("string"),
            "out_time": pd.to_datetime(df["Out Time"], errors="coerce").astype("string"),
            "area": df["Area"].apply(clean_text),
            "category": df["Category"].apply(clean_text),
            "importance": df["Importance"].apply(clean_text),
            "class_name": df["Class"].apply(clean_text),
            "kind": df["Kind"].apply(clean_text),
        })

        cleaned["duration_seconds"] = cleaned.apply(
            lambda r: get_duration_seconds(r["in_time"], r["out_time"]), axis=1
        )
        cleaned["normalized_event_type"] = cleaned["event_text"].apply(normalize_event_type)
        cleaned["normalized_tag_name"] = cleaned["tag_name"].apply(normalize_tag_name)
        cleaned["normalized_tag_description"] = cleaned["tag_description"].apply(normalize_text)
        cleaned["incident_id"] = None

        cleaned.to_sql("alarm_events", conn, if_exists="append", index=False)
        total_rows += len(cleaned)
        print(f"Imported {len(cleaned)} rows from {file_path.name}")

    conn.close()
    print(f"Total imported SCADA rows: {total_rows}")


if __name__ == "__main__":
    import_scada()