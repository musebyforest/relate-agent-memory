import tempfile, os
import relate

d = tempfile.mkdtemp(); path = os.path.join(d,"p.rl")
conn = relate.connect(path)
print("autocommit:", conn.autocommit)
cur = conn.cursor()
print("cursor attrs:", [a for a in dir(cur) if not a.startswith("_")])

# fetch styles
c = conn.execute("UNWIND [1,2,3] AS x RETURN x")
print("fetchall:", c.fetchall())
c = conn.execute("UNWIND [1,2,3] AS x RETURN x")
print("single:", c.single())
c = conn.execute("UNWIND [1,2] AS x RETURN x")
print("data:", c.data())

# paramstyle
print("paramstyle:", conn.paramstyle)
try:
    conn.execute("RETURN $1", (5,))
    print("qmark ok")
except Exception as e: print("qmark:", repr(e))
try:
    conn.execute("RETURN %s", (5,))
    print("pyformat ok")
except Exception as e: print("pyformat:", repr(e))

# transaction styles
for stmt in ["START TRANSACTION", "BEGIN TRANSACTION", "BEGIN", "CALL db.beginTransaction()"]:
    try:
        conn.execute(stmt); print("txn ok:", stmt)
        conn.execute("CREATE (:X{id:'x'})")
        conn.commit()
        break
    except Exception as e: print("txn fail:", stmt, repr(e)[:120])

conn.autocommit = False
try:
    conn.execute("CREATE (:Y{id:'y1'})")
    conn.execute("CREATE (:Y{id:'y2'})")
    conn.rollback()
    print("manual txn rollback ok")
except Exception as e: print("manual txn err", repr(e))
c = conn.execute("MATCH (y:Y) RETURN count(y) AS c")
print("Y count after rollback:", c.fetchall())
conn.autocommit = True

# SEARCH / fulltext
try:
    conn.execute("CREATE FULLTEXT INDEX ft IF NOT EXISTS FOR (m:Memory) ON EACH [m.text]")
    print("ft ok")
except Exception as e: print("ft err", repr(e))

# record attribute access
c = conn.execute("CREATE (:N {id:'n1', name:'Bob'}) RETURN 1 AS x")
rows = c.fetchall()
print("row type:", type(rows), type(rows[0]) if rows else None, rows)

conn.close()
