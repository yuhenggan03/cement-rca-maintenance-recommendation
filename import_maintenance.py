import re
import sqlite3
from pathlib import Path
from datetime import datetime
import pandas as pd

DB_PATH = Path("database/cement_rca.db")
EXCEL_PATH = Path("raw_maintainance_data/Electrical E-Report Log 2025.xlsx")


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
    text = re.sub(r"[^a-z0-9\s./_-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_area(value):
    return normalize_text(value)


def normalize_equipment(value):
    text = normalize_text(value)
    if not text:
        return None
    return text.replace(" ", "")


def safe_float(value):
    if pd.isna(value):
        return None
    try:
        return float(value)
    except Exception:
        return None


def safe_str(value):
    if pd.isna(value):
        return None
    try:
        text = str(value).strip()
        return text if text else None
    except Exception:
        return None


def parse_time_to_hhmmss(value):
    if pd.isna(value):
        return None

    raw = str(value).strip().lower().replace(" ", "")

    for fmt in ("%I%p", "%I:%M%p", "%H:%M", "%H%M", "%H:%M:%S"):
        try:
            dt = datetime.strptime(raw, fmt)
            return dt.strftime("%H:%M:%S")
        except ValueError:
            pass

    if raw.isdigit():
        if len(raw) == 3:
            raw = "0" + raw
        if len(raw) == 4:
            try:
                dt = datetime.strptime(raw, "%H%M")
                return dt.strftime("%H:%M:%S")
            except ValueError:
                return None

    return None


def combine_date_and_time(date_value, time_value):
    if pd.isna(date_value):
        return None

    try:
        date_part = pd.to_datetime(date_value).strftime("%Y-%m-%d")
    except Exception:
        return None

    time_part = parse_time_to_hhmmss(time_value)
    if not time_part:
        return None

    return f"{date_part} {time_part}"


def compute_duration_minutes(start_dt, end_dt):
    if not start_dt or not end_dt:
        return None
    try:
        s = pd.to_datetime(start_dt)
        e = pd.to_datetime(end_dt)
        diff = (e - s).total_seconds() / 60.0
        if diff < 0:
            diff += 24 * 60
        return float(round(diff, 2))
    except Exception:
        return None


def map_maintenance_category(service_repair):
    s = normalize_text(service_repair)
    if not s:
        return None

    if "preventive" in s or s == "pm":
        return "preventive"
    if "proactive" in s or s == "pa":
        return "proactive"
    if "repair" in s:
        return "corrective"
    if "service" in s:
        return "service"
    if "monitor" in s:
        return "monitoring"
    if "isolate" in s or "normalize" in s:
        return "isolation_normalization"
    return "other"


def import_maintenance():
    if not EXCEL_PATH.exists():
        raise FileNotFoundError(f"Excel file not found: {EXCEL_PATH}")

    conn = sqlite3.connect(DB_PATH)
    xls = pd.ExcelFile(EXCEL_PATH)

    all_rows = []

    for sheet in xls.sheet_names:
        df = pd.read_excel(EXCEL_PATH, sheet_name=sheet)

        expected_cols = [
            "Date", "Day", "Reported by Shift/Group", "Shift/Normal personnel",
            "Area", "Equipment no.", "Work Order", "Service/Repair",
            "Problem description", "Stock Code", "Quantity", "Action",
            "Time from", "Time to"
        ]

        missing = [c for c in expected_cols if c not in df.columns]
        if missing:
            print(f"Skipping sheet '{sheet}' due to missing columns: {missing}")
            continue

        for _, row in df.iterrows():
            try:
                report_date = None
                if not pd.isna(row["Date"]):
                    report_date = pd.to_datetime(row["Date"]).strftime("%Y-%m-%d")

                datetime_start = combine_date_and_time(row["Date"], row["Time from"])
                datetime_end = combine_date_and_time(row["Date"], row["Time to"])
                duration_minutes = compute_duration_minutes(datetime_start, datetime_end)

                record = {
                    "source_file": EXCEL_PATH.name,
                    "source_sheet": safe_str(sheet),
                    "report_date": safe_str(report_date),
                    "day": safe_str(row["Day"]),
                    "reported_group": safe_str(row["Reported by Shift/Group"]),
                    "personnel": safe_str(row["Shift/Normal personnel"]),
                    "area": safe_str(row["Area"]),
                    "equipment_no": safe_str(row["Equipment no."]),
                    "work_order": safe_str(row["Work Order"]),
                    "service_repair": safe_str(row["Service/Repair"]),
                    "problem_description": safe_str(row["Problem description"]),
                    "stock_code": safe_str(row["Stock Code"]),
                    "quantity": safe_float(row["Quantity"]),
                    "action_taken": safe_str(row["Action"]),
                    "time_from": safe_str(parse_time_to_hhmmss(row["Time from"])),
                    "time_to": safe_str(parse_time_to_hhmmss(row["Time to"])),
                    "datetime_start": safe_str(datetime_start),
                    "datetime_end": safe_str(datetime_end),
                    "duration_minutes": duration_minutes,
                    "normalized_area": safe_str(normalize_area(row["Area"])),
                    "normalized_equipment_no": safe_str(normalize_equipment(row["Equipment no."])),
                    "normalized_problem_text": safe_str(normalize_text(row["Problem description"])),
                    "normalized_action_text": safe_str(normalize_text(row["Action"])),
                    "maintenance_category": safe_str(map_maintenance_category(row["Service/Repair"])),
                }

                if not any([
                    record["report_date"],
                    record["equipment_no"],
                    record["problem_description"],
                    record["action_taken"]
                ]):
                    continue

                all_rows.append(record)

            except Exception as e:
                print(f"Skipping row in sheet '{sheet}' due to error: {e}")

    df_out = pd.DataFrame(all_rows)

    # Final safety conversion for SQLite compatibility
    text_cols = [
        "source_file", "source_sheet", "report_date", "day", "reported_group",
        "personnel", "area", "equipment_no", "work_order", "service_repair",
        "problem_description", "stock_code", "action_taken", "time_from", "time_to",
        "datetime_start", "datetime_end", "normalized_area", "normalized_equipment_no",
        "normalized_problem_text", "normalized_action_text", "maintenance_category"
    ]

    for col in text_cols:
        df_out[col] = df_out[col].apply(safe_str)

    if "quantity" in df_out.columns:
        df_out["quantity"] = df_out["quantity"].apply(safe_float)

    if "duration_minutes" in df_out.columns:
        df_out["duration_minutes"] = df_out["duration_minutes"].apply(safe_float)

    print(df_out.dtypes)
    print(df_out.head())

    df_out.to_sql("maintenance_reports", conn, if_exists="append", index=False)
    conn.close()

    print(f"Imported {len(df_out)} maintenance rows into database.")


if __name__ == "__main__":
    import_maintenance()