#!/usr/bin/env bash
# Saves the Snowflake login as the Airflow connection `snowflake_team6`.
# Run it in your own terminal while Airflow is up. It asks for the account, the user and the
# password; the password is not shown, and nothing is written to any file in the repo.
#   bash Data_pipeline/airflow/add_connection.sh
set -euo pipefail
cd "$(dirname "$0")"
read -r -p "Snowflake account identifier (for example abcdefg-xy12345): " SF_ACCOUNT
read -r -p "Snowflake user name: " SF_USER
read -r -s -p "Snowflake password or access token (hidden): " SF_PASSWORD
echo
export SF_ACCOUNT SF_USER SF_PASSWORD
docker compose exec -T -e SF_ACCOUNT -e SF_USER -e SF_PASSWORD airflow bash -c '
  airflow connections delete snowflake_team6 >/dev/null 2>&1 || true
  airflow connections add snowflake_team6 --conn-type snowflake --conn-login "$SF_USER" \
    --conn-password "$SF_PASSWORD" --conn-schema LONGBENCH \
    --conn-extra "{\"account\": \"$SF_ACCOUNT\", \"warehouse\": \"COMPUTE_WH\", \"database\": \"TEAM6\", \"role\": \"ACCOUNTADMIN\"}" >/dev/null
  echo "connection snowflake_team6 saved"'
