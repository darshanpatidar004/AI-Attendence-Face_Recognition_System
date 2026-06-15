import sqlite3


class Database:

    def __init__(self):

        self.conn = sqlite3.connect(
            "attendance.db",
            check_same_thread=False
        )

        self.conn.row_factory = sqlite3.Row
        self.cursor = self.conn.cursor()

        self.cursor.execute("PRAGMA foreign_keys = ON")

        self.create_tables()

    def create_tables(self):

        self.cursor.execute("""
        CREATE TABLE IF NOT EXISTS students(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            mobile TEXT,
            class_section TEXT,
            year TEXT,
            semester TEXT,
            dob TEXT,
            enrollment_no TEXT UNIQUE,
            image_path TEXT,
            approved INTEGER DEFAULT 0
        )
        """)

        self.cursor.execute("""
        CREATE TABLE IF NOT EXISTS face_encodings(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER,
            encoding TEXT,
            FOREIGN KEY(student_id) REFERENCES students(id)
        )
        """)

        self.cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER,
            date TEXT,
            time TEXT,
            FOREIGN KEY(student_id) REFERENCES students(id)
        )
        """)

        self.conn.commit()

    def create(self, query, params=None):
        if params:
            self.cursor.execute(query, params)
        else:
            self.cursor.execute(query)
        self.conn.commit()

    def insert(self, query, params=None):
        if params:
            self.cursor.execute(query, params)
        else:
            self.cursor.execute(query)

        self.conn.commit()
        return self.cursor.lastrowid

    def read(self, query, params=None):

        if params:
            self.cursor.execute(query, params)
        else:
            self.cursor.execute(query)

        rows = self.cursor.fetchall()
        return [dict(row) for row in rows]

    def close(self):
        self.cursor.close()
        self.conn.close()


conn = Database()