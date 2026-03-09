import sqlite3

def init_db():

    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()

    # USERS TABLE
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        username TEXT UNIQUE,
        password TEXT,
        role TEXT
    )
    """)

    # LAB REQUEST TABLE
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS lab_requests (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        food_name TEXT,
        prediction TEXT,
        status TEXT DEFAULT 'Pending',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)

    # LAB RESULTS TABLE
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS lab_results (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        food TEXT,
        method TEXT,
        result TEXT,
        location TEXT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    """)

    # PUBLIC REPORTS TABLE
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS reports (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        food TEXT,
        image_result TEXT,
        audio_result TEXT,
        nlp_result TEXT,
        lab_result TEXT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    """)

    cursor.execute("""
    INSERT OR IGNORE INTO users (id, name, username, password, role)
    VALUES (1, 'Public User', 'public', '1234', 'public')
    """)

    cursor.execute("""
    INSERT OR IGNORE INTO users (id, name, username, password, role)
    VALUES (2, 'Lab Staff', 'lab', '1234', 'lab')
    """)

    cursor.execute("""
    INSERT OR IGNORE INTO users (id, name, username, password, role)
    VALUES (3, 'Food Officer', 'officer', '1234', 'officer')
    """)

    conn.commit()
    conn.close()

    print("✅ Database initialized")


if __name__ == "__main__":
    init_db()