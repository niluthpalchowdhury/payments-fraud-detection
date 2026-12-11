"""Load the raw CSVs into SQLite so the SQL analytics layer works like a real warehouse."""
import sqlite3

import pandas as pd

from .common import PROC, RAW

if __name__ == "__main__":
    db = PROC / "fraud.db"
    if db.exists():
        db.unlink()
    con = sqlite3.connect(db)
    for name in ["customers", "merchants", "transactions"]:
        df = pd.read_csv(RAW / f"{name}.csv")
        df.to_sql(name, con, index=False)
        print(f"{name}: {len(df):,} rows")
    con.executescript("""
        CREATE INDEX ix_raw_txnid ON transactions(txn_id);
        -- de-duplicated, query-friendly table (materialised once instead of a slow view)
        CREATE TABLE txn_clean AS
          SELECT * FROM transactions WHERE rowid IN (SELECT MIN(rowid) FROM transactions GROUP BY txn_id);
        CREATE INDEX ix_txn_cust ON txn_clean(customer_id, txn_ts);
        CREATE INDEX ix_txn_merch ON txn_clean(merchant_id);
        CREATE INDEX ix_txn_ts ON txn_clean(txn_ts);
        CREATE INDEX ix_cust_id ON customers(customer_id);
        CREATE INDEX ix_merch_id ON merchants(merchant_id);
        ANALYZE;
    """)
    con.commit(); con.close(); print("wrote", db)
