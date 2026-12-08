# Appendix C: Individual Contributions

The counts are from Linear (issues marked Done in the project between October 8 and December 6, 2026) and from GitHub (pull requests merged into main). Two notes on reading them. Most result files came back from the lab GPU as archives and were added to the repository in pull requests opened by Anees, so the pull-request count understates the other members; the runs are credited to the member who ran them. Some Linear issues were created and closed on the same day to record work already done.

| **Member** | **Issues closed (semester)** | **Main labels** | **Key artifacts (pull requests)** |
|----|----|----|----|
| Anees Saheba Guddi | 16 | Analysis, Method, Report | [#47](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/47), [#54](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/54), [#115](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/115), [#151](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/151) |
| Samruddhi Chitnis | 10 | Data, Infra | [#155](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/155), [#100](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/100), [#134](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/134) |
| Vedant Vilas Vartak | 5 | Method, Quantization | [#127](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/127), [#84](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/84), [#80](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/80) |
| Manjot Kaur | 31 | Report, Combination, Method (22 unlabelled RDKV and hybrid tasks) | [#63](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/63), [#102](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/102), [#125](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/125), [#149](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/149) |
| Charvee Pragnesh Saraiya | 12 | Baseline, Analysis | [#94](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/94), [#126](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/126), [#129](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/129), [#143](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/143) |

## Member 1: Anees Saheba Guddi

**What I built.** I built the shared evaluation harness ([#47](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/47)): the loader, the LongBench scorer and the runner that every kvpress method plugs into. I reproduced RestoreKV and added 4-bit and 2-bit storage to it ([#54](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/54)), which became the hybrid. For the review questions I built the packed cache store, the serving driver, the many-questions runner and the adaptive rule ([#107](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/107), [#115](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/115)), ran the adaptive experiments, and wrote the comparison scripts with paired bootstrap intervals ([#86](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/86)). I moved the data pipeline into an Airflow DAG that loads Snowflake ([#151](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/151)). I checked every result file against its raw rows before merging and assembled this report.

**What I learned that I could not do in September.** [To be written by Anees.]

**What I would do differently.** [To be written by Anees.]

## Member 2: Samruddhi Chitnis

**What I built.** I built the data pipeline: the LongBench download, the cleaning rules and their log, the data-quality index, prompt building, tokenization and the 800-record validation split, with the exploratory analysis in Section 3. I implemented the TriAttention press with its calibration and self-test scripts under members/samruddhi, ran it in five rounds from a Windows setup without FlashAttention to the lab Docker image, and recalibrated it on train-split documents when the first calibration turned out to break the authors' guidance ([#134](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/134)). I ran all long-document experiments at 32K, 48K and 64K on the lab RTX 5090, including the hybrids, TurboQuant, ResidualKV and a second TriAttention calibration ([#155](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/155)).

**What I learned that I could not do in September.** [To be written by Samruddhi.]

**What I would do differently.** [To be written by Samruddhi.]

## Member 3: Vedant Vilas Vartak

**What I built.** I implemented TurboQuant from the paper as a tested Python package under members/vedant/src/turboquant: the rotation, the Lloyd–Max codebooks, the QJL key residual, mixed bit-widths and the kvpress adapter. I ran nine fixed settings and one adaptive experiment on the RTX 5090 ([#84](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/84)). I built a per-layer bit allocator and found that it chose 3-bit QJL for all 32 layers, so it gave no gain over the uniform setting. For the serving question I ran the timing, unpack-once, hybrid and capacity measurements with a validated driver under members/vedant/serving, and the ResidualKV timing ([#127](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/127)). I also reviewed the final report against the rubric.

**What I learned that I could not do in September.** [To be written by Vedant.]

**What I would do differently.** [To be written by Vedant.]

## Member 4: Manjot Kaur

**What I built.** I re-implemented RDKV as a kvpress press from the paper, because no official code is public, with CPU unit tests and harness flags for smaller and multiple GPUs ([#63](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/63), [#87](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/87)). I ran RDKV on all 800 validation records at four ratios on a rented RTX 5090 ([#102](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/102)). I reviewed the packed storage for RDKV's mixed bit-widths and ran all hybrid experiments at matched bytes, 31 runs at 5%, 10% and 20% budgets, which are the basis of Section 4.8.1 ([#125](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/125), [#149](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/149)). I also worked on the exploratory data analysis, Workbook 1 and the progress presentations, and set up the team's Linear plan.

**What I learned that I could not do in September.** [To be written by Manjot.]

**What I would do differently.** [To be written by Manjot.]

## Member 5: Charvee Pragnesh Saraiya

**What I built.** I ran ResidualKV on the 800 validation records at four ratios with the authors' pipeline, using my configurations and a runner that feeds it the team's records, prompts and scorer ([#94](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/94)). I built and fixed the ResidualKV runner for planted-fact documents, which appends each question token by token as the authors' code requires ([#117](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/117), [#126](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/126)). For the review question on reuse I ran the many-questions experiments: 16 questions per document at 16K and 32K, real LongBench documents with several questions, and smaller budgets down to 2.5% ([#129](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/129), [#141](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/141), [#143](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/143)), which are the basis of Section 4.8.4.

**What I learned that I could not do in September.** [To be written by Charvee.]

**What I would do differently.** [To be written by Charvee.]
