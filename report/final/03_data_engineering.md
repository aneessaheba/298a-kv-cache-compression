# 3 Data Engineering

## 3.1 Data Process

*Written by: Samruddhi Chitnis, Anees Saheba Guddi*

Our project measures how much a large language model loses when its key–value (KV) cache is compressed, so the data must be long documents with questions and reference answers. We use LongBench v1 \[1\], the standard long-context benchmark, and RULER \[2\] as a synthetic stress test. The process has six stages (Figure 1): (1) collect the raw LongBench archive and keep its checksum; (2) validate and clean it with explicit rules, logging how many rows each rule removes; (3) transform each record into the exact prompt the model sees, using the benchmark's official templates, the Llama-3.1 tokenizer and a 32,000-token cap; (4) split the cleaned pool into a fixed train / calibration set and task-balanced validation and test sets with a recorded seed; (5) run every method through one shared harness that separates the compressible document from the protected question; and (6) store each run as one JSONL row per record with its prediction, score and memory measurements.

All five methods compress the cache of the same pretrained model, so no method trains the backbone. The data is therefore split three ways (Section 3.5): a **train / calibration** split of 2,131 records, reserved for calibrating method statistics and never evaluated on (TriAttention's main calibration and the fitting runs of the adaptive rule now use it; see Section 3.5); a **validation** split of 800 records, used for every 298A comparison; and a **test** split of 800 records, held out for the 298B final evaluation. Collection and cleaning are implemented in Data_pipeline/Scripts/01_LongBench_EDA.ipynb and 02_LongBench_Data_Preprocessing.ipynb, the splits in 03_make_test_split.py, and the data warehouse in 04_build_warehouse.py \[81\]. The prepared JSONL files are too large for Git and are shared as a checksummed archive; the repository stores the manifest, cleaning log, quality report and split ID lists.

![](figures/workbook2/fig1_pipeline.png){width=6.25in}

*Figure 1. Data lineage from the raw LongBench archive to stored results. Every arrow is a script or notebook in the repository.*

### Data warehouse, monitoring and management

04_build_warehouse.py loads every stage into one SQLite warehouse (data/warehouse/team6.db) with five tables: raw_records (3,750 rows, with a SHA-256 of each document), clean_records (3,731), splits (2,131 train, 800 validation, 800 test; a primary key makes it impossible for a record to sit in two splits), runs (every stored result row from every method) and pipeline_log. It then runs monitoring checks across ingestion, cleaning, transformation, preparation and results (for example: raw count 3,750; exactly 19 rows removed by cleaning; no prompt above 32,000 tokens; 50 records per task in validation and in test; no record in two splits; every result row belongs to the split it should) and writes a monitoring report with stage counts, per-run record and out-of-memory counts, and every check with its expected and observed value. On the repository as of December 5 all 94 checks pass, with 48,800 result rows from 79 result files (Data_pipeline/processed_longbench/monitoring_report.md). To show that the checks catch real problems, a demo mode (--demo-bad-input) injects three invalid inputs: a record that is not in the raw archive, a 40,000-token prompt and a record placed in both validation and test. The monitor flags all three and the database rejects the duplicate split assignment (monitoring_report_bad_input_demo.md). Rebuilding is idempotent, so the warehouse is refreshed after every new run.

### Cloud warehouse and orchestration

*Written by: Anees Saheba Guddi*

After the review of Workbook 2 asked why the pipeline lived only on a laptop, we moved it to a cloud warehouse and put it under an orchestrator. The pipeline now runs as an Apache Airflow \[78\] DAG of eight tasks (Figure 1a) and loads a Snowflake \[79\] warehouse (database TEAM6, schema LONGBENCH). The code, the Docker setup and the run steps are in Data_pipeline/airflow/.

| **Task** | **Stage** | **What it does** |
|----|----|----|
| fetch_raw | Ingestion | Downloads the raw LongBench archive from Hugging Face |
| check_processed_file | Cleaning | Confirms the cleaned records from notebook 02 are in place |
| build_local_warehouse | Validation | Runs 04_build_warehouse.py: loads every stage into SQLite and runs the checks |
| validation_gate | Validation | Stops the run if any check failed, so invalid data is never loaded |
| load_tables_to_snowflake | Load | Copies raw_records, clean_records, splits, runs and pipeline_log to Snowflake |
| load_text_to_snowflake | Load | Loads all 3,731 cleaned records with question, document, answers and prompt |
| verify_snowflake | Monitoring | Re-checks row counts and integrity with SQL inside Snowflake |
| export_validation_split | Serving | Reads the validation split back from Snowflake and compares it with the file the harness used |

*Table 1a. The eight tasks of the Airflow DAG team6_longbench_warehouse.*

![](../Data_pipeline/airflow/screenshots/airflow_dag_graph.png){width=6.25in}

*Figure 1a. The DAG run of December 5, 2026 in Airflow. All eight tasks succeeded.*

The run of December 5 loaded 3,750 raw records, 3,731 cleaned records (130 MB of text as stored), the three splits (2,131, 800 and 800) and 48,800 result rows. All 94 local checks and all 13 checks inside Snowflake passed. The last task read the 800 validation records back out of Snowflake and compared them with processed_longbench_dev.jsonl: 0 missing, 0 extra and 0 with different content. The data the experiments use can therefore be served from the warehouse. The GPU runs themselves read a local copy of the same file on purpose, so that a long run on a lab machine does not depend on a network connection. No login is stored in the repository; it is held in an Airflow connection on the machine that runs the DAG.

![](../Data_pipeline/airflow/screenshots/snowflake_stage_counts.png){width=6.25in}

*Figure 1b. Rows at each pipeline stage, queried in Snowflake.*

We did not add a streaming system such as Kafka. The dataset is a fixed benchmark that is downloaded once, not a stream of events, so batch orchestration fits it and a stream would have nothing to consume.

## 3.2 Data Collection

*Written by: Samruddhi Chitnis*

**Source and parameters.** The raw data is the LongBench v1 archive published on Hugging Face (zai-org/LongBench, data.zip). We keep the 16 English and code-completion tasks, which span six categories: single-document QA (NarrativeQA, Qasper, MultiFieldQA-en), multi-document QA (HotpotQA, 2WikiMQA, MuSiQue), summarization (GovReport, QMSum, MultiNews), few-shot learning (TREC, TriviaQA, SAMSum), synthetic tasks (PassageCount, PassageRetrieval-en) and code completion (LCC, RepoBench-P). These tasks are drawn from NarrativeQA \[47\], Qasper \[48\], HotpotQA \[49\], 2WikiMultihopQA \[50\], MuSiQue \[51\], GovReport \[52\], QMSum \[53\], Multi-News \[54\], TREC \[55\], TriviaQA \[56\], SAMSum \[57\], LCC \[58\] and RepoBench \[59\], with MultiFieldQA and the synthetic tasks built by the LongBench authors \[1\]. Alternatives include LongBench v2 \[40\], ∞Bench \[41\], L-Eval \[42\], SCROLLS \[43\], ZeroSCROLLS \[44\] and needle-in-a-haystack tests \[46\]. LongBench v1 was chosen because it is widely used to report full-cache and compressed scores in the KV-cache literature, including TurboQuant \[8\], Ada-KV \[11\] and SnapKV \[25\], which makes our baseline checkable against published numbers. The Chinese tasks and the length-balanced "\_e" variants are excluded. Each raw record has eight fields: \_id, dataset, language, input, context, answers, all_classes and length.

**Quantity.** The selected raw data contains **3,750 records**: 200 per task, except MultiFieldQA-en (150) and the two code tasks (500 each). Contexts range from a few hundred words to full novels of more than 150,000 characters, which is what makes the benchmark suitable for stressing a KV cache. LongBench's software is MIT-licensed; the source corpora keep their own terms, and we store no full documents in Git. RULER inputs are generated synthetically by NVIDIA's RULER scripts at chosen lengths (4K, 8K and 16K tokens) and are scored separately from LongBench.

**Samples from the raw dataset** (abbreviated; matched to the archive by \_id):

| **Field** | **Qasper (single-doc QA)** | **TREC (few-shot)** | **LCC (code)** |
|----|----|----|----|
| \_id | 91dd7b7a…c6674b0acf31bd5a5f0 | e55a65ad…7774efbd1408eed | 28ce5cf5…a60d402770d464 |
| language / length | en / 4,212 words | en / 2,621 words | csharp / 5,243 words |
| context | Introduction Since humans amass more and more generally available data in the form of unstructured text… | Question: What botanical marvel did Nebuchadnezzar build ? Type: Other location Question: … | using System; using System.Collections; using System.Collections.Generic; using Server.Commands; … |
| input | How does their ensemble method work? | Question: What is the effect of volcanoes on the climate ? Type: | (empty: the code prefix is the input) |
| answers | simply averaging the predictions from the constituent single models | Description of something | Participant p = (Participant)m_Participants\[i\]; |

*Table 1. Raw records from three task families, showing the eight-field schema.*

## 3.3 Data Pre-processing

*Written by: Samruddhi Chitnis, Manjot Kaur*

Pre-processing is implemented in Python with pandas and NumPy in 02_LongBench_Data_Preprocessing.ipynb; validation uses explicit rule checks with row counts logged to cleaning_log.csv, SHA-256 hashing (hashlib) for duplicate and integrity checks, and a data-quality index computed over completeness, validity, uniqueness, consistency and fitness. It applies seven validation and cleaning rules in order. Text fields are normalized without changing their content: NUL characters are removed, CRLF/CR line endings become LF, outer whitespace is trimmed, empty values become nulls, language labels are standardized and answers become a non-empty list of strings. Interior text is never paraphrased or augmented. Normalization changed the stored context of 1,676 records and the input of 730 records, almost all through whitespace and line endings.

| **Rule** | **Rows before** | **Removed** | **Rows after** | **Reason** |
|----|----|----|----|----|
| Record ID present | 3,750 | 0 | 3,750 | Stable pairing across methods |
| Context present | 3,750 | 0 | 3,750 | Nothing to compress without it |
| At least one answer | 3,750 | 0 | 3,750 | Needed for scoring |
| English or selected code task | 3,750 | 0 | 3,750 | Project scope |
| Task in project registry | 3,750 | 0 | 3,750 | Known metric per task |
| Duplicate record ID | 3,750 | 0 | 3,750 | Keep first occurrence |
| Duplicate task + context + question | 3,750 | 19 | 3,731 | 18 NarrativeQA, 1 MultiFieldQA-en |

*Table 2. Cleaning rules and the rows each removed (Data_pipeline/processed_longbench/cleaning_log.csv).*

**Samples from the pre-processed data, before and after cleaning:**

| **Record (task)** | **Raw value** | **After pre-processing** | **Rule applied** |
|----|----|----|----|
| 7efd1cc4…c01577 (NarrativeQA) | Same document and question as record 67933dc1…6b6f: “Why do the bosses of Wilma's gang believe that Anthony Rogers will be useful…?” | Removed; 67933dc1…6b6f kept | Duplicate task + context + question |
| f9cfda8a…29726 (NarrativeQA) | Context begins with six tab characters, then "Ghostbusters II"; 153,449 characters | The six tabs are removed and the context begins "Ghostbusters II"; 153,443 characters | Trim outer whitespace |
| bee3efb9…c6f5a (Qasper) | Input ends "…empirically evaluated? " (trailing space) | Input ends "…empirically evaluated?" | Trim outer whitespace |
| All 3,731 kept records | Answers stored as given in the archive | Answers are a non-empty list of strings; nulls and NUL characters removed | Answer and null normalization |

*Table 3. Pre-processed samples. Normalization changed the context of 1,676 records and the input of 730 records, almost all through whitespace and line endings. The data-quality index rises from 99.43 to 99.89 out of 100, driven by uniqueness (0.9949 to 1.0); completeness and consistency stay at 1.0.*

## 3.4 Data Transformation

*Written by: Samruddhi Chitnis, Anees Saheba Guddi*

Transformation turns each cleaned record into the exact model input and the metadata needed to score it. It uses the official LongBench prompt templates (dataset2prompt.json), the Llama-3.1 tokenizer from Hugging Face Transformers (AutoTokenizer) for exact token counts and truncation, and pandas for the JSONL export; all of it is scripted in the preprocessing notebook and recorded in manifest.json with the pipeline version. Each step and its reason:

| **Transformation** | **Reason** | **Stored as** |
|----|----|----|
| \_id renamed to record_id | One stable key to pair every method's prediction with the baseline | record_id |
| Task mapped to category and metric | Each task is scored with its own official metric | category, metric |
| Official LongBench prompt template applied | Identical model input for every method, matching the benchmark | prompt |
| Llama-3.1 tokenization, 32,000-token cap, middle truncation | Fits the evaluation budget while keeping the beginning and end of each document | prompt_tokens_before/after, truncated |
| Word counts added | Validation and length statistics | context_words, input_words, prompt_words |
| Export to JSONL with a pipeline version | Streaming loader; reproducible artifact | 21 fields, pipeline_version |

*Table 4. Transformations and why each is applied. No data augmentation is used.*

Truncation affects 88 of 3,731 prompts (79 NarrativeQA, 6 RepoBench-P, 3 GovReport). At run time, the shared harness splits each prompt into the document, which a method may compress, and the question with its instruction, which is never compressed, so every method faces the same task. Five tasks (TREC, TriviaQA, SAMSum, LCC, RepoBench-P) use LongBench's no-chat-template convention.

**Samples from the transformed data:**

| **Record (task)** | **Category / metric** | **Tokens before → after** | **Truncated** | **Transformed prompt (start)** |
|----|----|----|----|----|
| 91dd7b7a…5bd5a5f0 (Qasper) | Single-Doc QA / F1 | 5,321 → 5,321 | No | You are given a scientific article and a question. Answer the question as concisely as you can… |
| 31a2673d…bfdd1298 (NarrativeQA) | Single-Doc QA / F1 | 46,707 → 32,000 | Yes: middle removed, head and tail kept | You are given a story, which can be either a novel or a movie script, and a question… |
| 28ce5cf5…02770d464 (LCC) | Code / edit similarity | 11,436 → 11,436 | No | Please complete the code given below. using System; using System.Collections; … |

*Table 5. Transformed samples with the fields added by transformation.*

## 3.5 Data Preparation

*Written by: Anees Saheba Guddi, Samruddhi Chitnis; calibration pool by Vedant Vilas Vartak*

We prepare three fixed splits from the 3,731 transformed records, all stored as ID lists under version control in Data_pipeline/processed_longbench/ (train_ids.json, dev_ids.json, test_ids.json) \[81\]. Validation and test are stratified by task (50 records per task) with seed 42; the train / calibration split is the remaining 2,131 records in their natural task proportions. The prepared validation file is also pinned by its SHA-256 (fc9d8649…32bb1b7a47c), so any change to it is detectable.

| **Split** | **Rows** | **% of total** | **Stratified on** | **Leakage check and result** |
|----|----|----|----|----|
| Train / calibration | 2,131 | 57.1% | Not stratified (natural task mix) | 0 IDs shared with validation or test (enforced by the warehouse primary key). Reserved for calibration; never evaluated on; the backbone is not trained |
| Validation | 800 | 21.4% | Task (50 each), seed 42 | 800 unique IDs; frozen by SHA-256; used for all 298A comparisons |
| Test | 800 | 21.4% | Task (50 each), seed 42 | 0 record IDs shared with validation. 51 records share a document with validation (all 50 NarrativeQA, 1 QMSum) and are listed in test_ids.json |

*Table 6. Fixed splits. Percentages are of the 3,731 transformed records and sum to 100%.*

**How leakage was checked.** 03_make_test_split.py checks two kinds of leakage between test and validation. Record leakage: no test record ID appears in validation (result: zero). Document leakage: LongBench often asks several questions about the same document, so we hash each whitespace-normalized context and prefer test records whose document is not in validation. This succeeded for 14 of 16 tasks. It is impossible for NarrativeQA, where every book in the pool already appears in validation, and QMSum has only 49 independent meetings left. Those 51 records are listed so that 298B test results can be reported with and without them. The train / calibration split is, by construction, every cleaned record outside validation and test, so it shares no record ID with either; the warehouse enforces this with a primary key on the splits table. The first calibrations did not use the train split: TurboQuant's per-layer bit allocator drew a 32-record calibration pool (2 per task, seed 20260) from validation, and all 32 are excluded when that experiment is scored, leaving 768 held-out records; TriAttention was calibrated on a separate 4,096-token text sample. Two uses of the train split were added after Workbook 2. TriAttention was recalibrated on train-split documents, and this calibration is its main setup in every result of Section 4. The fitting runs of the adaptive rule (Section 4.8.2) use 300 train records. No validation or test record is used for either of these two. Validation records were used in two places, both disclosed: the TurboQuant pool above, and the choice of 24 content types for the adaptive rule, which was made on validation results (Section 4.8.2).

**Samples from each prepared split:**

| **Split** | **Record (task)** | **Tokens** | **Question** | **Reference answer** |
|----|----|----|----|----|
| Train / calibration | 3ac3eef6…dd1e12 (Qasper) | 3,999 | How is the ground truth for fake news established? | Ground truth is not established in the paper |
| Validation | a30caa5d…16e10d (HotpotQA) | 8,740 | For which band, was the female member of Fitz and The Tantrums, the front woman for ten years? | The Rebirth |
| Test | d542fcd4…050aa160 (HotpotQA) | 16,294 | The actor that plays Phileas Fogg in ‘Around the World in 80 Days’, co-starred with Gary Cooper in a 1939 Goldwyn Productions film based on a novel by what author? | Charles L. Clifford |

*Table 7. One prepared record from each split.*

## 3.6 Data Statistics

*Written by: Manjot Kaur, Samruddhi Chitnis*

| **Stage** | **Rows** | **Columns** | **Notes** |
|----|----|----|----|
| Raw | 3,750 | 8 | 16 English and code tasks; 200 per task except MultiFieldQA-en (150) and LCC/RepoBench-P (500) |
| Pre-processed | 3,731 | 8 (normalized) | 19 duplicate document–question pairs removed; no other rule removed rows |
| Transformed | 3,731 | 21 | Official templates; 32,000-token cap; 88 truncated |
| Prepared | 3,731 | 21 | Train 2,131 + validation 800 + test 800; validation and test 50 per task; 21 and 26 truncated |

*Table 8. Rows and columns at each stage.*

| **Prompt tokens** | **Records** | **Mean** | **Median** | **Min** | **Max** | **Truncated** |
|----|----|----|----|----|----|----|
| All cleaned records | 3,731 | 9,888 | 8,784 | 163 | 32,000 | 88 |
| Validation | 800 | 10,356 | 9,475 | 180 | 32,000 | 21 |
| Test | 800 | 10,787 | 10,270 | 163 | 32,000 | 26 |

*Table 9. Summary statistics of prompt length (Llama-3.1 tokens) for the cleaned pool and the two evaluation splits. Category balance in each evaluation split: 150 records each for single-document QA, multi-document QA, summarization and few-shot; 100 each for synthetic and code.*

![](figures/workbook2/fig2_counts.png){width=6.25in}

*Figure 2. Class imbalance: the raw data over-represents code completion (500 records each) and under-represents MultiFieldQA-en (150). Balanced 50-per-task splits stop the large tasks from dominating the average.*

![](figures/workbook2/fig3_lengths.png){width=6.25in}

*Figure 3. Prompt lengths. Validation: mean 10,356 tokens, median 9,475; test: mean 10,787, median 10,270; both range up to the 32,000-token cap.*

![](figures/workbook2/fig4_corr.png){width=4.47917in}

*Figure 4. Context word count against prompt tokens on the validation split (Pearson r = 0.949). Word count is a good proxy for length, but the cap and the templates mean we always use exact token counts.*

**Coverage gaps and who they would disadvantage.** The data is English plus code only, so results say nothing about the Chinese tasks or other languages; a deployed compression method tuned on this data could disadvantage non-English users. Prompts are capped at 32,000 tokens, while Llama-3.1 accepts 128,000, so users with very long legal, medical or technical documents are under-represented, and those are exactly the users whose evidence is most likely to be evicted, especially when it sits in the middle of a long context \[45\]. The balanced split is not the mix of a real service, and code covers only three languages (Python, Java, C#). We disclose these limits rather than generalize beyond them, following the practice of datasheets for datasets \[73\], and will summarize them in a model card \[74\] for the final system.
