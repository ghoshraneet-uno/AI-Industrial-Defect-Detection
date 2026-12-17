# ============================================================
# AI INDUSTRIAL DEFECT DETECTION SYSTEM
# DATABASE MANAGEMENT MODULE
# STAGE 8 - SQLITE DATABASE INTEGRATION
# ============================================================

import sqlite3

from pathlib import Path

from contextlib import contextmanager


# ============================================================
# 1. DATABASE CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DB_PATH = BASE_DIR / "inspection.db"


# ============================================================
# 2. DATABASE CONNECTION
# ============================================================

@contextmanager
def get_connection():

    connection = sqlite3.connect(DB_PATH, timeout=20)

    connection.row_factory = sqlite3.Row

    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 20000")

    try:

        with connection:

            yield connection

    finally:

        connection.close()


# ============================================================
# 3. INITIALIZE DATABASE
# ============================================================

def init_db():

    with get_connection() as conn:

        cursor = conn.cursor()

        # ==========================================
        # INSPECTIONS TABLE
        # ==========================================

        cursor.execute("""

            CREATE TABLE IF NOT EXISTS inspections (

                inspection_id TEXT PRIMARY KEY,

                date TEXT NOT NULL,

                filename TEXT NOT NULL,

                total_defects INTEGER NOT NULL,

                status TEXT NOT NULL

            )

        """)


        # ==========================================
        # DEFECT DETAILS TABLE
        # ==========================================

        cursor.execute("""

            CREATE TABLE IF NOT EXISTS defect_details (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                inspection_id TEXT NOT NULL,

                defect_category TEXT NOT NULL,

                confidence REAL NOT NULL,

                x1 INTEGER,

                y1 INTEGER,

                x2 INTEGER,

                y2 INTEGER,

                FOREIGN KEY (inspection_id)

                REFERENCES inspections(inspection_id)

                ON DELETE CASCADE

            )

        """)


        # ==========================================
        # INSPECTION IMAGE STORAGE TABLE
        # ==========================================

        cursor.execute("""

            CREATE TABLE IF NOT EXISTS inspection_assets (

                inspection_id TEXT PRIMARY KEY,

                original_image TEXT,

                annotated_image TEXT,

                FOREIGN KEY (inspection_id)

                REFERENCES inspections(inspection_id)

                ON DELETE CASCADE

            )

        """)


        # ==========================================
        # DATABASE INDEXES
        # ==========================================

        cursor.execute("""

            CREATE INDEX IF NOT EXISTS

            idx_inspection_date

            ON inspections(date)

        """)


        cursor.execute("""

            CREATE INDEX IF NOT EXISTS

            idx_defect_category

            ON defect_details(defect_category)

        """)


        cursor.execute("""

            CREATE INDEX IF NOT EXISTS

            idx_defect_inspection

            ON defect_details(inspection_id)

        """)


# ============================================================
# 4. SAVE INSPECTION RECORD
# ============================================================

def save_inspection(record, detections):
    """Validate and save one inspection and its defect rows atomically."""
    required_record_keys = (
        "Inspection ID", "Date", "Filename", "Total Defects", "Status"
    )
    missing = [key for key in required_record_keys if key not in record]
    if missing:
        raise ValueError(f"Inspection record is missing required fields: {', '.join(missing)}")
    if not isinstance(detections, (list, tuple)):
        raise TypeError("detections must be a list or tuple.")
    if int(record["Total Defects"]) != len(detections):
        raise ValueError("Total Defects must match the number of detection records.")

    for index, defect in enumerate(detections):
        required_defect_keys = (
            "Defect Category", "Confidence", "X1", "Y1", "X2", "Y2"
        )
        missing_defect = [key for key in required_defect_keys if key not in defect]
        if missing_defect:
            raise ValueError(
                f"Detection {index + 1} is missing fields: {', '.join(missing_defect)}"
            )
        confidence = float(defect["Confidence"])
        if not 0 <= confidence <= 100:
            raise ValueError(f"Detection {index + 1} has confidence outside 0–100.")

    with get_connection() as conn:

        cursor = conn.cursor()

        cursor.execute("""

            INSERT INTO inspections (

                inspection_id,

                date,

                filename,

                total_defects,

                status

            )

            VALUES (?, ?, ?, ?, ?)

        """, (

            record["Inspection ID"],

            record["Date"],

            record["Filename"],

            record["Total Defects"],

            record["Status"]

        ))


        # ==========================================
        # SAVE INDIVIDUAL DEFECT INFORMATION
        # ==========================================

        for defect in detections:

            cursor.execute("""

                INSERT INTO defect_details (

                    inspection_id,

                    defect_category,

                    confidence,

                    x1,

                    y1,

                    x2,

                    y2

                )

                VALUES (?, ?, ?, ?, ?, ?, ?)

            """, (

                record["Inspection ID"],

                defect["Defect Category"],

                defect["Confidence"],

                defect["X1"],

                defect["Y1"],

                defect["X2"],

                defect["Y2"]

            ))


# ============================================================
# 5. SAVE ORIGINAL AND ANNOTATED IMAGE PATHS
# ============================================================

def save_inspection_assets(

    inspection_id,

    original_path,

    annotated_path

):

    with get_connection() as conn:

        conn.execute("""

            INSERT INTO inspection_assets (

                inspection_id,

                original_image,

                annotated_image

            )

            VALUES (?, ?, ?)

            ON CONFLICT(inspection_id)

            DO UPDATE SET

                original_image = excluded.original_image,

                annotated_image = excluded.annotated_image

        """, (

            inspection_id,

            str(original_path),

            str(annotated_path)

        ))


# ============================================================
# 6. GET INSPECTION IMAGE PATHS
# ============================================================

def get_inspection_assets(inspection_id):

    with get_connection() as conn:

        row = conn.execute("""

            SELECT *

            FROM inspection_assets

            WHERE inspection_id = ?

        """, (inspection_id,)).fetchone()


        if row:

            return dict(row)

        return None


# ============================================================
# 7. GET ALL INSPECTIONS
# ============================================================

def get_inspections(

    search="",

    status="All",

    limit=None

):

    query = """

        SELECT *

        FROM inspections

        WHERE filename LIKE ?

    """

    params = [

        f"%{search}%"

    ]


    if status != "All":

        query += " AND status = ?"

        params.append(status)


    query += " ORDER BY date DESC"


    if limit is not None:

        query += " LIMIT ?"

        params.append(int(limit))


    with get_connection() as conn:

        rows = conn.execute(

            query,

            params

        ).fetchall()


        return [

            dict(row)

            for row in rows

        ]


# ============================================================
# 8. GET INDIVIDUAL DEFECT RECORDS
# ============================================================

def get_defects(inspection_id=None):

    query = """

        SELECT

            d.id,

            d.inspection_id AS "Inspection ID",

            d.defect_category AS "Defect Category",

            d.confidence AS "Confidence",

            d.x1 AS "X1",

            d.y1 AS "Y1",

            d.x2 AS "X2",

            d.y2 AS "Y2",

            i.filename AS "Filename",

            i.date AS "Date"

        FROM defect_details d

        JOIN inspections i

        ON d.inspection_id = i.inspection_id

    """

    params = []


    if inspection_id:

        query += """

            WHERE d.inspection_id = ?

        """

        params.append(inspection_id)


    query += """

        ORDER BY i.date DESC

    """


    with get_connection() as conn:

        rows = conn.execute(

            query,

            params

        ).fetchall()


        return [

            dict(row)

            for row in rows

        ]


# ============================================================
# 9. DASHBOARD STATISTICS
# ============================================================

def get_dashboard_summary():

    with get_connection() as conn:

        cursor = conn.cursor()


        # TOTAL INSPECTIONS

        total_inspections = cursor.execute("""

            SELECT COUNT(*)

            FROM inspections

        """).fetchone()[0]


        # TOTAL DEFECTS

        total_defects = cursor.execute("""

            SELECT COUNT(*)

            FROM defect_details

        """).fetchone()[0]


        # AVERAGE CONFIDENCE

        average_confidence = cursor.execute("""

            SELECT AVG(confidence)

            FROM defect_details

        """).fetchone()[0]


        # NO DETECTIONS

        no_detections = cursor.execute("""

            SELECT COUNT(*)

            FROM inspections

            WHERE total_defects = 0

        """).fetchone()[0]


        return {

            "total_inspections": total_inspections,

            "total_defects": total_defects,

            "average_confidence": average_confidence or 0,

            "no_detections": no_detections

        }


# ============================================================
# 10. DEFECT CATEGORY STATISTICS
# ============================================================

def get_category_statistics():

    with get_connection() as conn:

        rows = conn.execute("""

            SELECT

                defect_category,

                COUNT(*) AS total,

                AVG(confidence) AS average_confidence

            FROM defect_details

            GROUP BY defect_category

            ORDER BY total DESC

        """).fetchall()


        return [

            dict(row)

            for row in rows

        ]


# ============================================================
# 11. DELETE INSPECTION
# ============================================================

def delete_inspection(inspection_id):
    if not isinstance(inspection_id, str) or not inspection_id.strip():
        raise ValueError("A valid inspection ID is required.")

    with get_connection() as conn:

        conn.execute("""

            DELETE FROM inspections

            WHERE inspection_id = ?

        """, (inspection_id,))


# ============================================================
# 12. DATABASE VERIFICATION
# ============================================================

def verify_database():

    with get_connection() as conn:

        cursor = conn.cursor()


        tables = cursor.execute("""

            SELECT name

            FROM sqlite_master

            WHERE type = 'table'

        """).fetchall()


        print("=" * 55)

        print("INDUSTRIAL DEFECT DATABASE VERIFICATION")

        print("=" * 55)


        for table in tables:

            print("Table:", table["name"])


        summary = get_dashboard_summary()

        print("\nDATABASE STATISTICS")

        print("Total Inspections:",

              summary["total_inspections"])

        print("Total Defects:",

              summary["total_defects"])

        print("Average Confidence:",

              round(summary["average_confidence"], 2))

        print("No Detections:",

              summary["no_detections"])


        print("\nDATABASE VERIFICATION COMPLETED")

        print("=" * 55)


# ============================================================
# 13. MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    init_db()

    verify_database()

    print("\nDatabase Location:")

    print(DB_PATH)
