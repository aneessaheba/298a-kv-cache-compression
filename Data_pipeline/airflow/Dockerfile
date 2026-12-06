FROM apache/airflow:2.10.5-python3.11
RUN pip install --no-cache-dir \
    "apache-airflow-providers-snowflake" "snowflake-connector-python[pandas]" \
    --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-3.11.txt"
