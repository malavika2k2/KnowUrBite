# fix_database.py
import sqlite3

def fix_database():
    conn = sqlite3.connect('knowurbite.db')
    c = conn.cursor()
    
    print("Checking and updating database schema...")
    
    # Check existing columns in submissions table
    c.execute("PRAGMA table_info(submissions)")
    columns = [column[1] for column in c.fetchall()]
    print("Current columns in submissions:", columns)
    
    # Add missing columns
    missing_columns = []
    
    if 'requested_lab_check' not in columns:
        try:
            c.execute("ALTER TABLE submissions ADD COLUMN requested_lab_check BOOLEAN DEFAULT FALSE")
            missing_columns.append('requested_lab_check')
            print("✓ Added requested_lab_check column")
        except Exception as e:
            print(f"Error adding requested_lab_check: {e}")
    
    if 'vendor_info' not in columns:
        try:
            c.execute("ALTER TABLE submissions ADD COLUMN vendor_info TEXT")
            missing_columns.append('vendor_info')
            print("✓ Added vendor_info column")
        except Exception as e:
            print(f"Error adding vendor_info: {e}")
    
    # Check if lab_tests table exists
    try:
        c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='lab_tests'")
        if not c.fetchone():
            print("Creating lab_tests table...")
            c.execute('''
                CREATE TABLE lab_tests (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    submission_id INTEGER,
                    product_name TEXT,
                    risk_score TEXT,
                    requested_by TEXT,
                    request_type TEXT,
                    test_type TEXT,
                    spectral_data_path TEXT,
                    enose_data_path TEXT,
                    audio_analysis_path TEXT,
                    ingredients_analysis TEXT,
                    results_summary TEXT,
                    health_impact_analysis TEXT,
                    result_file_path TEXT,
                    adulteration_status TEXT,
                    confidence_level TEXT,
                    assigned_lab TEXT,
                    collaborating_labs TEXT,
                    verification_count INTEGER DEFAULT 0,
                    status TEXT DEFAULT 'pending',
                    created_date TEXT DEFAULT CURRENT_TIMESTAMP,
                    completion_date TEXT,
                    FOREIGN KEY (submission_id) REFERENCES submissions (id)
                )
            ''')
            print("✓ Created lab_tests table")
    except Exception as e:
        print(f"Error with lab_tests table: {e}")
    
    # Check if labs table exists
    try:
        c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='labs'")
        if not c.fetchone():
            print("Creating labs table...")
            c.execute('''
                CREATE TABLE labs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    lab_name TEXT,
                    specialization TEXT,
                    location TEXT,
                    contact_email TEXT,
                    active_tests INTEGER DEFAULT 0,
                    status TEXT DEFAULT 'active'
                )
            ''')
            
            # Insert sample labs
            c.execute('''INSERT INTO labs (lab_name, specialization, location, contact_email) 
                         VALUES (?, ?, ?, ?)''', 
                      ('Central Food Lab Mumbai', 'Dairy, Spices', 'Mumbai', 'lab.mumbai@knowurbite.com'))
            
            c.execute('''INSERT INTO labs (lab_name, specialization, location, contact_email) 
                         VALUES (?, ?, ?, ?)''', 
                      ('Kerala Spice Board Lab', 'Spices, Oils', 'Kochi', 'lab.kochi@knowurbite.com'))
            
            c.execute('''INSERT INTO labs (lab_name, specialization, location, contact_email) 
                         VALUES (?, ?, ?, ?)''', 
                      ('North India Honey Research', 'Honey, Sweeteners', 'Delhi', 'lab.delhi@knowurbite.com'))
            print("✓ Created labs table with sample data")
    except Exception as e:
        print(f"Error with labs table: {e}")
    
    conn.commit()
    conn.close()
    
    if missing_columns:
        print(f"\n✅ Successfully added missing columns: {missing_columns}")
    else:
        print("\n✅ Database schema is up to date!")
    
    print("Database fix completed!")

if __name__ == '__main__':
    fix_database()