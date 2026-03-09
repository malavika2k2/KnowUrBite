import sqlite3

def find_best_lab(required_equipment, state):

    conn = sqlite3.connect("database.db")
    c = conn.cursor()

    c.execute("""
    SELECT lab_name, state, contact_person, phone, email
    FROM labs
    WHERE state = ?
    AND {} = 'Yes'
    """.format(required_equipment), (state,))

    labs = c.fetchall()
    conn.close()

    return labs