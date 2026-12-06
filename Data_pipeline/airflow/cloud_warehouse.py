"""Team 6 cloud warehouse: load the pipeline tables into Snowflake, check them, and read data back.

The local build (Data_pipeline/Scripts/04_build_warehouse.py) validates every stage and writes
data/warehouse/team6.db. This module copies that warehouse to Snowflake, adds the full cleaned
records (text included), re-checks the row counts in Snowflake, and exports a split back to the
JSONL format the harness reads.

Used by the Airflow DAG (dags/team6_warehouse_dag.py), which passes in a connection made from the
Airflow connection `snowflake_team6`. It also runs on its own, reading the login from environment
variables (never from a file in the repo):

    export SNOWFLAKE_ACCOUNT=... SNOWFLAKE_USER=... SNOWFLAKE_PASSWORD=...
    export SNOWFLAKE_WAREHOUSE=COMPUTE_WH SNOWFLAKE_DATABASE=TEAM6 SNOWFLAKE_SCHEMA=LONGBENCH
    python Data_pipeline/airflow/cloud_warehouse.py load
    python Data_pipeline/airflow/cloud_warehouse.py verify
    python Data_pipeline/airflow/cloud_warehouse.py export --split validation --out data/warehouse/export/validation.jsonl

Tables: RAW_RECORDS, CLEAN_RECORDS, SPLITS, RUNS, PIPELINE_LOG (same columns as the local warehouse)
and PROCESSED_RECORDS (one row per cleaned record with its question, document, answers and prompt).
"""

import argparse
import hashlib
import json
import os
import sqlite3
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
SQLITE_DB = REPO / "data" / "warehouse" / "team6.db"
PROCESSED = REPO / "data" / "processed_longbench" / "processed_longbench.jsonl"
EXPECTED = {"RAW_RECORDS": 3750, "CLEAN_RECORDS": 3731, "PROCESSED_RECORDS": 3731,
            "train": 2131, "validation": 800, "test": 800}

DDL = {
    "RAW_RECORDS": "record_id VARCHAR, task VARCHAR, language VARCHAR, length_words INTEGER, "
                   "context_chars INTEGER, context_sha VARCHAR",
    "CLEAN_RECORDS": "record_id VARCHAR, task VARCHAR, category VARCHAR, metric VARCHAR, context_words INTEGER, "
                     "prompt_tokens_before INTEGER, prompt_tokens_after INTEGER, truncated INTEGER, context_sha VARCHAR",
    "SPLITS": "record_id VARCHAR, split VARCHAR",
    "RUNS": "run VARCHAR, method VARCHAR, compression_ratio FLOAT, record_id VARCHAR, task VARCHAR, score FLOAT, "
            "kv_cache_gb FLOAT, peak_gpu_gb FLOAT, seconds FLOAT, oom INTEGER, source_file VARCHAR",
    "PIPELINE_LOG": "run_at VARCHAR, stage VARCHAR, check_name VARCHAR, expected VARCHAR, observed VARCHAR, status VARCHAR",
    "PROCESSED_RECORDS": "load_order INTEGER, record_id VARCHAR, task VARCHAR, category VARCHAR, metric VARCHAR, "
                         "split VARCHAR, language VARCHAR, dataset VARCHAR, input VARCHAR, context VARCHAR, "
                         "answers VARCHAR, all_classes VARCHAR, prompt VARCHAR, source_length_words INTEGER, "
                         "context_words INTEGER, input_words INTEGER, prompt_words INTEGER, "
                         "prompt_tokens_before INTEGER, prompt_tokens_after INTEGER, truncated BOOLEAN, "
                         "truncation_method VARCHAR, pipeline_version VARCHAR",
}
# Columns of PROCESSED_RECORDS that are stored as JSON text and decoded again on export.
JSON_COLUMNS = ("answers", "all_classes")
RECORD_FIELDS = [c.split()[0] for c in DDL["PROCESSED_RECORDS"].split(", ")][1:]
TEXT_CHUNK = 400  # cleaned records per upload (about 100 MB of text each)


def connect_from_env():
    """Open a Snowflake connection from SNOWFLAKE_* environment variables."""
    import snowflake.connector

    missing = [k for k in ("SNOWFLAKE_ACCOUNT", "SNOWFLAKE_USER", "SNOWFLAKE_PASSWORD") if not os.environ.get(k)]
    if missing:
        raise SystemExit(f"set these environment variables first: {', '.join(missing)}")
    return snowflake.connector.connect(
        account=os.environ["SNOWFLAKE_ACCOUNT"], user=os.environ["SNOWFLAKE_USER"],
        password=os.environ["SNOWFLAKE_PASSWORD"], role=os.environ.get("SNOWFLAKE_ROLE"),
        warehouse=os.environ.get("SNOWFLAKE_WAREHOUSE", "COMPUTE_WH"),
        database=os.environ.get("SNOWFLAKE_DATABASE", "TEAM6"), schema=os.environ.get("SNOWFLAKE_SCHEMA", "LONGBENCH"))


def _write(conn, table, frame):
    from snowflake.connector.pandas_tools import write_pandas

    frame = frame.rename(columns=str.upper)
    ok, _, rows, _ = write_pandas(conn, frame, table, quote_identifiers=False)
    if not ok or rows != len(frame):
        raise RuntimeError(f"{table}: wrote {rows} of {len(frame)} rows")
    return rows


def _scalar(conn, sql, params=None):
    cur = conn.cursor()
    try:
        cur.execute(sql, params) if params else cur.execute(sql)
        return cur.fetchone()[0]
    finally:
        cur.close()


def ensure_schema(conn):
    """Create the connection's database and schema if they are not there yet, and switch to them."""
    database, schema = (conn.database or "TEAM6").upper(), (conn.schema or "LONGBENCH").upper()
    cur = conn.cursor()
    cur.execute(f"CREATE DATABASE IF NOT EXISTS {database}")
    cur.execute(f"CREATE SCHEMA IF NOT EXISTS {database}.{schema}")
    cur.execute(f"USE SCHEMA {database}.{schema}")
    cur.close()


def load_tables(conn, sqlite_path=SQLITE_DB):
    """Replace the five warehouse tables in Snowflake with the contents of the local warehouse."""
    ensure_schema(conn)
    local = sqlite3.connect(sqlite_path)
    written = {}
    for table in ("RAW_RECORDS", "CLEAN_RECORDS", "SPLITS", "RUNS", "PIPELINE_LOG"):
        frame = pd.read_sql_query(f"SELECT * FROM {table.lower()}", local)
        conn.cursor().execute(f"CREATE OR REPLACE TABLE {table} ({DDL[table]})")
        written[table] = _write(conn, table, frame)
        print(f"{table}: {written[table]:,} rows")
    local.close()
    return written


def load_text(conn, processed_path=PROCESSED):
    """Replace PROCESSED_RECORDS with every cleaned record, text included, in file order."""
    conn.cursor().execute(f"CREATE OR REPLACE TABLE PROCESSED_RECORDS ({DDL['PROCESSED_RECORDS']})")
    total, chunk = 0, []

    def flush():
        nonlocal total, chunk
        if chunk:
            total += _write(conn, "PROCESSED_RECORDS", pd.DataFrame(chunk, columns=["load_order"] + RECORD_FIELDS))
            print(f"PROCESSED_RECORDS: {total:,} rows uploaded")
            chunk = []

    with open(processed_path, encoding="utf-8") as fh:
        for order, line in enumerate(fh):
            r = json.loads(line)
            row = [order] + [json.dumps(r[f], ensure_ascii=False) if f in JSON_COLUMNS else r[f] for f in RECORD_FIELDS]
            chunk.append(row)
            if len(chunk) == TEXT_CHUNK:
                flush()
    flush()
    return total


def verify(conn, sqlite_path=SQLITE_DB):
    """Check the Snowflake tables against the expected counts and the local warehouse. Raises on any failure."""
    local = sqlite3.connect(sqlite_path)
    checks = []

    def check(name, expected, observed):
        checks.append((name, expected, observed, "PASS" if expected == observed else "FAIL"))

    for table in ("RAW_RECORDS", "CLEAN_RECORDS", "PROCESSED_RECORDS"):
        check(f"{table} rows", EXPECTED[table], _scalar(conn, f"SELECT COUNT(*) FROM {table}"))
    for split in ("train", "validation", "test"):
        check(f"SPLITS rows in {split}", EXPECTED[split], _scalar(conn, "SELECT COUNT(*) FROM SPLITS WHERE split = %s", (split,)))
    for table in ("RUNS", "PIPELINE_LOG"):
        check(f"{table} rows match the local warehouse", local.execute(f"SELECT COUNT(*) FROM {table.lower()}").fetchone()[0],
              _scalar(conn, f"SELECT COUNT(*) FROM {table}"))
    check("record IDs in more than one split", 0,
          _scalar(conn, "SELECT COUNT(*) FROM (SELECT record_id FROM SPLITS GROUP BY record_id HAVING COUNT(*) > 1)"))
    check("split IDs missing from PROCESSED_RECORDS", 0,
          _scalar(conn, "SELECT COUNT(*) FROM SPLITS WHERE record_id NOT IN (SELECT record_id FROM PROCESSED_RECORDS)"))
    check("PROCESSED_RECORDS IDs missing from CLEAN_RECORDS", 0,
          _scalar(conn, "SELECT COUNT(*) FROM PROCESSED_RECORDS WHERE record_id NOT IN (SELECT record_id FROM CLEAN_RECORDS)"))
    check("prompts over the 32,000-token cap", 0, _scalar(conn, "SELECT COUNT(*) FROM PROCESSED_RECORDS WHERE prompt_tokens_after > 32000"))
    check("failed checks in PIPELINE_LOG", 0, _scalar(conn, "SELECT COUNT(*) FROM PIPELINE_LOG WHERE status = 'FAIL'"))
    local.close()

    for name, expected, observed, status in checks:
        print(f"{status}  {name}: expected {expected}, observed {observed}")
    failed = [c for c in checks if c[3] == "FAIL"]
    if failed:
        raise RuntimeError(f"{len(failed)} warehouse checks failed: " + "; ".join(c[0] for c in failed))
    return checks


def export_split(conn, split, out_path):
    """Read one split back from Snowflake and write it as JSONL in the format the harness reads."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cur = conn.cursor()
    cur.execute(f"SELECT {', '.join('p.' + f for f in RECORD_FIELDS)} FROM PROCESSED_RECORDS p "
                "JOIN SPLITS s ON s.record_id = p.record_id WHERE s.split = %s ORDER BY p.load_order", (split,))
    n = 0
    with open(out_path, "w", encoding="utf-8") as fh:
        while True:
            rows = cur.fetchmany(100)
            if not rows:
                break
            for row in rows:
                r = dict(zip(RECORD_FIELDS, row))
                for f in JSON_COLUMNS:
                    r[f] = json.loads(r[f])
                r["truncated"] = bool(r["truncated"])
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                n += 1
    cur.close()
    print(f"{split}: {n:,} records written to {out_path}")
    return n


def compare_with_local(exported_path, local_path):
    """Check that an exported split has the same records, prompts and answers as a local JSONL file."""
    def digest(path):
        out = {}
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            body = json.dumps([r["prompt"], r["input"], r["answers"], r["all_classes"], r["task"]], ensure_ascii=False)
            out[r["record_id"]] = hashlib.sha256(body.encode()).hexdigest()
        return out

    exported, local = digest(exported_path), digest(local_path)
    different = sorted(i for i in exported.keys() & local.keys() if exported[i] != local[i])
    missing, extra = sorted(local.keys() - exported.keys()), sorted(exported.keys() - local.keys())
    print(f"exported {len(exported):,} records, local file {len(local):,}: "
          f"{len(missing)} missing, {len(extra)} extra, {len(different)} with different content")
    if missing or extra or different:
        raise RuntimeError("the split read from the warehouse does not match the local file")
    return len(exported)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["load", "verify", "export"])
    ap.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    ap.add_argument("--out", help="output JSONL for export (default data/warehouse/export/<split>.jsonl)")
    ap.add_argument("--no-text", action="store_true", help="load: skip PROCESSED_RECORDS (the 330 MB of record text)")
    args = ap.parse_args()
    conn = connect_from_env()
    try:
        if args.action == "load":
            load_tables(conn)
            if not args.no_text:
                load_text(conn)
        elif args.action == "verify":
            verify(conn)
        else:
            export_split(conn, args.split, args.out or REPO / "data" / "warehouse" / "export" / f"{args.split}.jsonl")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
