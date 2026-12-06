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
2. Nothing to create in Snowflake: the first load task creates the database `TEAM6` and the schema
   `LONGBENCH` if they are missing.
3. Start Airflow:

       cd Data_pipeline/airflow
       docker compose up --build

   If port 8080 is taken, use `AIRFLOW_PORT=8090 docker compose up --build`.
4. Open http://localhost:8080. The user is `admin`; print the password with
   `docker compose exec airflow cat /opt/airflow/standalone_admin_password.txt`.
5. Save the Snowflake login as the Airflow connection `snowflake_team6`. Either way, the login is
   stored only inside Airflow on your machine. Do not put it in any file in this repo.

   - **Password:** run `bash add_connection.sh`. It asks for the account identifier (for example
     `abcdefg-xy12345`), the user and the password (hidden).
   - **Key pair** (needed if you sign in to Snowflake with Google or another single sign-on, so there
     is no password): create a key inside the container, register its public half in Snowflake, and
     save a connection that points at the private key file.

         docker compose exec airflow bash -c 'mkdir -p /opt/airflow/keys && cd /opt/airflow/keys && \
           openssl genrsa 2048 | openssl pkcs8 -topk8 -inform PEM -out rsa_key.p8 -nocrypt && \
           openssl rsa -in rsa_key.p8 -pubout'

     In a Snowflake worksheet: `ALTER USER "<your user name>" SET RSA_PUBLIC_KEY='<the key body, one line>';`
     Then Admin > Connections > add: Connection Id `snowflake_team6`, type Snowflake, Login = your
     Snowflake login name (for a Google sign-in this is your email), Schema `LONGBENCH`, and Extra
     `{"account": "<identifier>", "warehouse": "COMPUTE_WH", "database": "TEAM6", "role": "ACCOUNTADMIN", "private_key_file": "/opt/airflow/keys/rsa_key.p8"}`.
6. Open the DAG `team6_longbench_warehouse` and press Trigger. All eight tasks should turn green;
   the text upload (about 330 MB) is the slow one.
7. Run the queries in `queries.sql` in a Snowflake worksheet.
8. `docker compose down` when finished (`down -v` also removes the saved connection).

## Files

- `dags/team6_warehouse_dag.py`: the DAG.
- `cloud_warehouse.py`: load, verify and export functions; also a command-line tool that reads the
  login from `SNOWFLAKE_*` environment variables.
- `queries.sql`: example queries.
- `add_connection.sh`: saves the login as an Airflow connection from a hidden prompt.
- `Dockerfile`, `docker-compose.yml`: Airflow 2.10 with the Snowflake provider.

## What was tested

Full run on December 5, 2026 against a Snowflake trial account (AWS us-east-2), Airflow 2.10.5 in Docker:

- All eight tasks succeeded. The local build passed 94 of 94 checks.
- Rows in Snowflake: `RAW_RECORDS` 3,750, `CLEAN_RECORDS` 3,731, `PROCESSED_RECORDS` 3,731 (130 MB stored),
  `SPLITS` 3,731 (train 2,131, validation 800, test 800), `RUNS` 48,800, `PIPELINE_LOG` 94.
- `verify_snowflake`: 13 of 13 checks passed. The text upload took about 2 minutes.
- `export_validation_split`: 800 records read back from Snowflake, 0 missing, 0 extra, 0 with different
  content compared with `processed_longbench_dev.jsonl`.
- The four queries in `queries.sql` ran in Snowflake.

The DAG run in Airflow, all eight tasks successful:

![Airflow graph of the run](screenshots/airflow_dag_graph.png)

![Airflow run summary](screenshots/airflow_run_summary.png)

Row counts per stage, queried in Snowflake (query 1 in `queries.sql`):

![Stage counts in Snowflake](screenshots/snowflake_stage_counts.png)

Log of the `verify_snowflake` task:

```
PASS  RAW_RECORDS rows: expected 3750, observed 3750
PASS  CLEAN_RECORDS rows: expected 3731, observed 3731
PASS  PROCESSED_RECORDS rows: expected 3731, observed 3731
PASS  SPLITS rows in train: expected 2131, observed 2131
PASS  SPLITS rows in validation: expected 800, observed 800
PASS  SPLITS rows in test: expected 800, observed 800
PASS  RUNS rows match the local warehouse: expected 48800, observed 48800
PASS  PIPELINE_LOG rows match the local warehouse: expected 94, observed 94
PASS  record IDs in more than one split: expected 0, observed 0
PASS  split IDs missing from PROCESSED_RECORDS: expected 0, observed 0
PASS  PROCESSED_RECORDS IDs missing from CLEAN_RECORDS: expected 0, observed 0
PASS  prompts over the 32,000-token cap: expected 0, observed 0
PASS  failed checks in PIPELINE_LOG: expected 0, observed 0
```
