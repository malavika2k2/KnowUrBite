import pandas as pd
import sqlite3

df = pd.read_excel("fssai_contact_with_devices.xlsx")

conn = sqlite3.connect("database.db")
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS labs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    lab_name TEXT,
    state TEXT,
    contact_person TEXT,
    phone TEXT,
    email TEXT,
    ENose TEXT,
    Spectral TEXT,
    Chemical TEXT
)
""")

cursor.execute("DELETE FROM labs")

for _, row in df.iterrows():

    cursor.execute("""
    INSERT INTO labs (
        lab_name,
        state,
        contact_person,
        phone,
        email,
        ENose,
        Spectral,
        Chemical
    )
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (

        row["Lab Name"],
        row["State"],
        row["Contact Person"],
        str(row["Phone"]),
        row["Email"],
        row["ENose"],
        row["Spectral"],
        row["Chemical"]
    ))

conn.commit()
conn.close()

print("Labs loaded successfully")