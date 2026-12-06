"""Team 6 data pipeline as an Airflow DAG.

fetch_raw -> check_processed_file -> build_local_warehouse -> validation_gate
          -> load_tables_to_snowflake -> load_text_to_snowflake -> verify_snowflake -> export_validation_split

The first four tasks build and validate the warehouse locally (SQLite). The last four copy it to
Snowflake, check it there, and read the validation split back out of Snowflake to prove that the
data the harness uses can come from the warehouse. A failed check stops the DAG before anything
is loaded.

The Snowflake login comes from the Airflow connection `snowflake_team6` (Admin > Connections).
It is never written in this file or anywhere in the repo.
"""

import os
import sqlite3
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import pendulum
from airflow.decorators import dag, task
from airflow.exceptions import AirflowFailException

REPO = Path(os.environ.get("TEAM6_REPO", "/opt/team6"))
RAW_DIR = REPO / "data" / "raw_longbench"
RAW_URL = "https://huggingface.co/datasets/THUDM/LongBench/resolve/main/data.zip"
PROCESSED = REPO / "data" / "processed_longbench" / "processed_longbench.jsonl"
VALIDATION_FILE = REPO / "data" / "processed_longbench" / "processed_longbench_dev.jsonl"
SQLITE_DB = REPO / "data" / "warehouse" / "team6.db"
EXPORT = REPO / "data" / "warehouse" / "export" / "validation.jsonl"
CONN_ID = "snowflake_team6"


def _cloud():
    sys.path.insert(0, str(REPO / "Data_pipeline" / "airflow"))
    import cloud_warehouse

    return cloud_warehouse


def _snowflake():
    from airflow.providers.snowflake.hooks.snowflake import SnowflakeHook

    return SnowflakeHook(snowflake_conn_id=CONN_ID).get_conn()


@dag(
    dag_id="team6_longbench_warehouse",
    description="LongBench: ingest, validate, load to Snowflake, read back",
    schedule=None,  # the source data is fixed, so the DAG is run by hand after new results are added
    start_date=pendulum.datetime(2026, 12, 1, tz="UTC"),
    catchup=False,
    default_args={"retries": 1, "retry_delay": pendulum.duration(minutes=2)},
    tags=["team6", "longbench"],
)
def team6_longbench_warehouse():
    @task
    def fetch_raw():
        """Ingestion: download the raw LongBench archive from Hugging Face (skipped if already there)."""
        folder = RAW_DIR / "data"
        if (folder / "narrativeqa.jsonl").exists():
            print(f"raw data already in {folder}")
            return str(folder)
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        archive = RAW_DIR / "data.zip"
        print(f"downloading {RAW_URL}")
        urllib.request.urlretrieve(RAW_URL, archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(RAW_DIR)
        archive.unlink()
        return str(folder)

    @task
    def check_processed_file():
        """Cleaning output: the cleaned records come from notebook 02 and must be in place."""
        for path in (PROCESSED, VALIDATION_FILE):
            if not path.exists():
                raise AirflowFailException(f"{path} is missing. Copy the processed_longbench folder into data/ first.")
        size_mb = PROCESSED.stat().st_size / 1e6
        print(f"{PROCESSED.name}: {size_mb:.0f} MB")
        return str(PROCESSED)

    @task
    def build_local_warehouse(raw_folder: str, processed: str):
        """Load every stage into the local warehouse and run the validation checks."""
        script = REPO / "Data_pipeline" / "Scripts" / "04_build_warehouse.py"
        done = subprocess.run([sys.executable, str(script), "--raw", raw_folder], capture_output=True, text=True)
        print(done.stdout)
        if done.returncode != 0:
            raise AirflowFailException(done.stderr[-3000:])
        return str(SQLITE_DB)

    @task
    def validation_gate(db_path: str):
        """Stop the pipeline if any validation check failed."""
        db = sqlite3.connect(db_path)
        total = db.execute("SELECT COUNT(*) FROM pipeline_log").fetchone()[0]
        failed = db.execute("SELECT stage, check_name, expected, observed FROM pipeline_log WHERE status='FAIL'").fetchall()
        db.close()
        print(f"{total - len(failed)} checks passed, {len(failed)} failed")
        if failed:
            raise AirflowFailException("; ".join(f"{s}/{c}: expected {e}, observed {o}" for s, c, e, o in failed))
        return db_path

    @task
    def load_tables_to_snowflake(db_path: str):
        conn = _snowflake()
        try:
            return _cloud().load_tables(conn, db_path)
        finally:
            conn.close()

    @task
    def load_text_to_snowflake(processed: str):
        conn = _snowflake()
        try:
            return _cloud().load_text(conn, processed)
        finally:
            conn.close()

    @task
    def verify_snowflake(db_path: str):
        """Row counts and integrity checks, run inside Snowflake."""
        conn = _snowflake()
        try:
            return [list(map(str, c)) for c in _cloud().verify(conn, db_path)]
        finally:
            conn.close()

    @task
    def export_validation_split():
        """Read the validation split back from Snowflake and compare it with the file the harness used."""
        conn = _snowflake()
        try:
            cloud = _cloud()
            cloud.export_split(conn, "validation", EXPORT)
            return cloud.compare_with_local(EXPORT, VALIDATION_FILE)
        finally:
            conn.close()

    raw = fetch_raw()
    processed = check_processed_file()
    db_path = validation_gate(build_local_warehouse(raw, processed))
    tables = load_tables_to_snowflake(db_path)
    text = load_text_to_snowflake(processed)
    tables >> text
    checked = verify_snowflake(db_path)
    [tables, text] >> checked >> export_validation_split()


team6_longbench_warehouse()
