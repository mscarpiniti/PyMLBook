# -*- coding: utf-8 -*-
"""
This script shows the basic functionalities of the SQLite3 library.

Created on Tue April  28 12:24:38 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

# SQLite3 is a self-contained, serverless, and zero-configuration database engine
# that stores entire databases in a single file. Specifically, it is a lightweight
# relational database management system (DBMS) that stores data and executes SQL
# queries. It is highly popular for local applications, mobile apps, and backend
# development.

# The following example create a database file, create a table containing identifier,
# name and salary of employees, and insert a new record inside the table.
# Then a query is performed and the database is finally closed:

import sqlite3

# 1. Connect to the database (creates the file if it doesn't exist)
conn = sqlite3.connect('../data/mydb.db')
cur  = conn.cursor()

# 2. Create a table
cur.execute('''
    CREATE TABLE IF NOT EXISTS employees (
        id INTEGER PRIMARY KEY,
        name TEXT,
        salary REAL
    )
''')

# 3. Insert a record
cur.execute("INSERT INTO employees (name, salary) VALUES (?, ?)", ('Bob', 55000.0))
conn.commit() # Save changes

# 4. Query data
cur.execute("SELECT * FROM employees")
rows = cur.fetchall()
for row in rows:
    print(row)

# 5. Close the connection
conn.close()
