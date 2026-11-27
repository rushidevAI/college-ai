CREATE TABLE IF NOT EXISTS students (
    student_id TEXT PRIMARY KEY,
    name TEXT,
    course TEXT,
    semester TEXT,
    section TEXT
);

CREATE TABLE IF NOT EXISTS marks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id TEXT,
    subject TEXT,
    exam_type TEXT,
    marks REAL,
    max_marks REAL,
    year TEXT,
    FOREIGN KEY(student_id) REFERENCES students(student_id)
);

CREATE TABLE IF NOT EXISTS attendance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id TEXT,
    subject TEXT,
    present INTEGER,
    total INTEGER,
    month TEXT,
    year TEXT,
    FOREIGN KEY(student_id) REFERENCES students(student_id)
);

CREATE TABLE IF NOT EXISTS fees (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id TEXT,
    year TEXT,
    amount_due REAL,
    amount_paid REAL,
    status TEXT,
    FOREIGN KEY(student_id) REFERENCES students(student_id)
);