# Data pipeline on Airflow and Snowflake

The pipeline that prepares LongBench for the experiments, run as an Airflow DAG and stored in a
cloud warehouse (Snowflake) instead of only on a laptop.

## What it does

| Task | Stage | What happens |
|---|---|---|
| `fetch_raw` | Ingestion | Downloads the raw LongBench archive from Hugging Face (3,750 records in the 16 English tasks). |
| `check_processed_file` | Cleaning | Confirms the cleaned records from notebook 02 are in `data/processed_longbench/`. |
| `build_local_warehouse` | Validation | Runs `Scripts/04_build_warehouse.py`: loads every stage into SQLite and runs the checks. |
| `validation_gate` | Validation | Stops the DAG if any check failed, so bad data is never loaded. |
| `load_tables_to_snowflake` | Load | Copies `RAW_RECORDS`, `CLEAN_RECORDS`, `SPLITS`, `RUNS`, `PIPELINE_LOG` to Snowflake. |
| `load_text_to_snowflake` | Load | Loads `PROCESSED_RECORDS`: all 3,731 cleaned records with question, document, answers and prompt. |
| `verify_snowflake` | Monitoring | Re-checks row counts and integrity with SQL inside Snowflake. |
| `export_validation_split` | Serving | Reads the validation split back from Snowflake and confirms it equals the file the harness used. |

Expected rows: raw 3,750, clean 3,731, train 2,131, validation 800, test 800.

After the load, the data can be read from the warehouse instead of from local files:

    python Data_pipeline/airflow/cloud_warehouse.py export --split validation --out data/warehouse/export/validation.jsonl
    python harness/run_longbench.py --data data/warehouse/export/validation.jsonl ...

The experiments in the report were run from the local copy of the same file. The last task shows the
two are identical (same 800 record IDs, prompts and answers). GPU runs keep reading a local file on
purpose: the lab machines must not depend on a network connection during a long run.

## Run it

You need Docker Desktop and a Snowflake account (the free trial is enough).

1. Put the `processed_longbench` folder (with `processed_longbench.jsonl` and
   `processed_longbench_dev.jsonl`) in `data/` at the repo root.
2. In a Snowflake worksheet, run:

       CREATE DATABASE IF NOT EXISTS TEAM6;
       CREATE SCHEMA IF NOT EXISTS TEAM6.LONGBENCH;

3. Start Airflow:

       cd Data_pipeline/airflow
       docker compose up --build

   If port 8080 is taken, use `AIRFLOW_PORT=8090 docker compose up --build`.
4. Open http://localhost:8080. The user is `admin`; print the password with
   `docker compose exec airflow cat /opt/airflow/standalone_admin_password.txt`.
5. Admin > Connections > add a connection:

   | Field | Value |
   |---|---|
   | Connection Id | `snowflake_team6` |
   | Connection Type | Snowflake |
   | Schema | `LONGBENCH` |
   | Login / Password | your Snowflake user and password |
   | Account | the account identifier, for example `abcdefg-xy12345` |
   | Warehouse | `COMPUTE_WH` |
   | Database | `TEAM6` |
   | Role | `ACCOUNTADMIN` |

   The login is stored only inside Airflow on your machine. Do not put it in any file in this repo.
   If Snowflake refuses the password because the account requires multi-factor sign-in, create a
   programmatic access token in Snowsight (your user menu > Settings > Authentication) and paste
   the token in the Password field instead.
6. Open the DAG `team6_longbench_warehouse` and press Trigger. All eight tasks should turn green;
   the text upload (about 330 MB) is the slow one.
7. Run the queries in `queries.sql` in a Snowflake worksheet.
8. `docker compose down` when finished (`down -v` also removes the saved connection).

## Files

- `dags/team6_warehouse_dag.py`: the DAG.
- `cloud_warehouse.py`: load, verify and export functions; also a command-line tool that reads the
  login from `SNOWFLAKE_*` environment variables.
- `queries.sql`: example queries.
- `Dockerfile`, `docker-compose.yml`: Airflow 2.10 with the Snowflake provider.

## What was tested

- The first four tasks ran green in the Airflow container: 94 checks passed, 0 failed.
- The load, verify and export code ran against a local Snowflake emulator (`fakesnow`): all six
  tables loaded, 13 of 13 checks passed, and the exported validation split matched the local file.
- A run against a real Snowflake account still has to be done; add the screenshots here when it is.
