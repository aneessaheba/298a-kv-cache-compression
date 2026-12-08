# Appendix A: Code and Data

The code, the result files and the sources of this report are larger than 3 MB, so they are provided as a repository.

| **Item** | **Location** |
|----|----|
| Code, result files, report sources | <https://github.com/samruddhichitnis02/298a-kv-cache-compression> (branch main) |
| Task tracking | <https://linear.app/samruddhi-chitnis/project/kv-cache-optimization-team-6-b53104cbb094> |
| Raw data | LongBench v1, public release on Hugging Face (zai-org/LongBench); downloaded by the scripts in Data_pipeline |
| Processed data and splits | Rebuilt by the scripts in Data_pipeline; split ID lists and checksums are in the repository |
| Cloud warehouse | Snowflake database TEAM6, schema LONGBENCH; loaded by the Airflow DAG in Data_pipeline/airflow |
| Model weights | meta-llama/Llama-3.1-8B-Instruct on Hugging Face, under the Llama 3.1 Community License |

**Where things are in the repository.**

| **Folder** | **Content** |
|----|----|
| Data_pipeline | Extraction, cleaning, transformation, splits, warehouse, Airflow DAG |
| harness | Shared loader, scorer, runners, packed cache store, serving driver, adaptive rule |
| members | Each member's method code, run scripts and logs |
| results | One result file per run, and the scripts that regenerate the comparison tables |
| report | The sections and figures of this report and the script that assembles it |

**To reproduce a table.** Clone the repository and run `python results/comparison/compare_methods.py`; it reads the stored result files and rewrites the comparison tables of Section 4.7. Running a method again needs a GPU with 32 GB and access to the model weights; `harness/TOOLS.md` gives one command per experiment.
