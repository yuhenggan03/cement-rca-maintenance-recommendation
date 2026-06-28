import sqlite3
from pathlib import Path

DB_PATH = Path("database/cement_rca.db")


def create_database():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # Better integrity defaults
    cur.execute("PRAGMA foreign_keys = ON;")
    cur.execute("PRAGMA journal_mode = WAL;")

    # =========================
    # 1) Raw/Cleaned SCADA alarm events
    # =========================
    cur.execute("""
    CREATE TABLE IF NOT EXISTS alarm_events (
        alarm_id INTEGER PRIMARY KEY AUTOINCREMENT,
        source_file TEXT NOT NULL,
        severity TEXT,
        subject TEXT,
        text_raw TEXT,
        tag_name TEXT,
        tag_description TEXT,
        priority INTEGER,
        event_text TEXT,
        in_time TEXT,
        out_time TEXT,
        area TEXT,
        category TEXT,
        importance TEXT,
        class_name TEXT,
        kind TEXT,
        duration_seconds REAL,
        normalized_event_type TEXT,
        normalized_tag_name TEXT,
        normalized_tag_description TEXT,
        incident_id INTEGER,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (incident_id) REFERENCES alarm_incidents(incident_id)
    );
    """)

    # =========================
    # 2) Maintenance reports
    # =========================
    cur.execute("""
    CREATE TABLE IF NOT EXISTS maintenance_reports (
        report_id INTEGER PRIMARY KEY AUTOINCREMENT,
        source_file TEXT NOT NULL,
        source_sheet TEXT NOT NULL,
        report_date TEXT,
        day TEXT,
        reported_group TEXT,
        personnel TEXT,
        area TEXT,
        equipment_no TEXT,
        work_order TEXT,
        service_repair TEXT,
        problem_description TEXT,
        stock_code TEXT,
        quantity REAL,
        action_taken TEXT,
        time_from TEXT,
        time_to TEXT,
        datetime_start TEXT,
        datetime_end TEXT,
        duration_minutes REAL,
        normalized_area TEXT,
        normalized_equipment_no TEXT,
        normalized_problem_text TEXT,
        normalized_action_text TEXT,
        maintenance_category TEXT,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    );
    """)

    # =========================
    # 3) Grouped incidents from alarms
    # =========================
    cur.execute("""
    CREATE TABLE IF NOT EXISTS alarm_incidents (
        incident_id INTEGER PRIMARY KEY AUTOINCREMENT,
        area TEXT,
        main_tag TEXT,
        main_equipment TEXT,
        incident_start TEXT,
        incident_end TEXT,
        first_alarm_text TEXT,
        dominant_alarm_text TEXT,
        severity_level TEXT,
        incident_summary TEXT,
        rca_candidate TEXT,
        rca_confidence REAL,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    );
    """)

    # =========================
    # 4) Growing knowledge base / linked cases
    # =========================
    cur.execute("""
    CREATE TABLE IF NOT EXISTS case_library (
        case_id INTEGER PRIMARY KEY AUTOINCREMENT,
        incident_id INTEGER,
        linked_report_id INTEGER,
        area TEXT,
        equipment_no TEXT,
        root_cause TEXT,
        recommended_action TEXT,
        actual_action TEXT,
        validation_status TEXT DEFAULT 'pending',
        case_source TEXT,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP,
        updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (incident_id) REFERENCES alarm_incidents(incident_id),
        FOREIGN KEY (linked_report_id) REFERENCES maintenance_reports(report_id)
    );
    """)

    # Helpful indexes
    cur.execute("CREATE INDEX IF NOT EXISTS idx_alarm_events_tag_name ON alarm_events(tag_name);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_alarm_events_in_time ON alarm_events(in_time);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_alarm_events_area ON alarm_events(area);")

    cur.execute("CREATE INDEX IF NOT EXISTS idx_maintenance_area ON maintenance_reports(area);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_maintenance_equipment_no ON maintenance_reports(equipment_no);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_maintenance_report_date ON maintenance_reports(report_date);")

    cur.execute("CREATE INDEX IF NOT EXISTS idx_case_library_incident_id ON case_library(incident_id);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_case_library_linked_report_id ON case_library(linked_report_id);")

    conn.commit()
    conn.close()
    print(f"Database created at: {DB_PATH.resolve()}")


if __name__ == "__main__":
    create_database()