"""SQLite helper for student records with role filtering."""
import os
import sqlite3
from config import paths


def db_path():
    p, env = paths()
    return os.path.join(p["project_root"], "data", "college_records.db")


def get_conn():
    path = db_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_conn()
    schema = open(os.path.join(os.path.dirname(__file__), "schema", "schema.sql")).read()
    conn.executescript(schema)
    conn.commit()
    conn.close()


def rows_to_sentences(conn, student_id=None):
    """Convert DB rows into text sentences for embedding/search."""
    sentences = []
    cur = conn.cursor()
    # students
    q = "SELECT * FROM students"
    params = ()
    if student_id:
        q += " WHERE student_id=?"
        params = (student_id,)
    for r in cur.execute(q, params).fetchall():
        sentences.append(f"Student {r['name']} (ID {r['student_id']}) is in {r['course']} semester {r['semester']} section {r['section']}.")
    # marks
    q = "SELECT m.*, s.name FROM marks m LEFT JOIN students s ON m.student_id=s.student_id"
    params = ()
    if student_id:
        q += " WHERE m.student_id=?"
        params = (student_id,)
    for r in cur.execute(q, params).fetchall():
        sentences.append(f"{r['name']} scored {r['marks']}/{r['max_marks']} in {r['subject']} ({r['exam_type']}) in {r['year']}.")
    # attendance
    q = "SELECT a.*, s.name FROM attendance a LEFT JOIN students s ON a.student_id=s.student_id"
    params = ()
    if student_id:
        q += " WHERE a.student_id=?"
        params = (student_id,)
    for r in cur.execute(q, params).fetchall():
        pct = round(100.0 * r['present'] / r['total'], 1) if r['total'] else 0
        sentences.append(f"{r['name']} attendance in {r['subject']} for {r['month']} {r['year']}: {r['present']}/{r['total']} ({pct}%).")
    # fees
    q = "SELECT f.*, s.name FROM fees f LEFT JOIN students s ON f.student_id=s.student_id"
    params = ()
    if student_id:
        q += " WHERE f.student_id=?"
        params = (student_id,)
    for r in cur.execute(q, params).fetchall():
        sentences.append(f"{r['name']} fees for {r['year']}: due {r['amount_due']}, paid {r['amount_paid']}, status {r['status']}.")
    return sentences


def get_student_ids_for_user(user_role, user_id):
    """Return list of student_ids visible to this user."""
    conn = get_conn()
    cur = conn.cursor()
    if user_role == "admin" or user_role == "faculty":
        ids = [r[0] for r in cur.execute("SELECT student_id FROM students").fetchall()]
    elif user_id:
        ids = [user_id]
    else:
        ids = []  # no identity -> no access
    conn.close()
    return ids