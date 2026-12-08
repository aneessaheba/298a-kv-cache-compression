# Appendix B: Standard Result Tables

These four tables restate results of Section 4 in the standard shapes of the course template. All numbers are from the stored result files.

## B.1 Benchmark table

LongBench v1, 16 English and code tasks, 800 validation records, Llama-3.1-8B-Instruct in BF16 on one NVIDIA RTX 5090 (RDKV on a rented RTX 5090).

| **Model** | **Type** | **LongBench score (± SD)** | **Cache memory** | **Seeds** | **Compute** |
|----|----|----|----|----|----|
| Full cache, Ada-KV paper \[11\] | Published baseline | 49.20 | 100% | Not reported | Not reported |
| Full cache, LKV paper \[77\] | Published baseline | 47.48 | 100% | Not reported | Not reported |
| Full cache, this project | Reproduced baseline | 47.72 ± 1.02 | 100% | 1 | 0.73 GPU-h |
| SnapKV, ratio 0.9 | Baseline, eviction | 32.64 ± 1.05 | 11.4% | 1 | 0.69 GPU-h |
| KVzip, ratio 0.9 | Baseline, eviction | 41.61 ± 1.13 | 11.4% | 1 | 2.15 GPU-h |
| RestoreKV, ratio 0.9 | Model 1 | 43.29 ± 1.11 | 11.4% | 1 | 2.14 GPU-h |
| RestoreKV with 4-bit storage, ratio 0.9 | Model 1 with our extension | 47.34 ± 1.07 | 11.4% | 1 | 2.08 GPU-h |
| RestoreKV with 4-bit storage, ratio 0.95 | Model 1 with our extension | 46.63 ± 1.14 | 6.4% | 1 | 2.25 GPU-h |
| TurboQuant, MSE 3-bit | Model 2 | 47.90 ± 1.03 | 20.8% | 1 | 0.93 GPU-h |
| TriAttention, ratio 0.9, train-split calibration | Model 3 | 29.97 ± 0.94 | 11.4% | 1 | 1.50 GPU-h |
| ResidualKV, ratio 0.9 | Model 4 | 47.59 ± 1.03 | 29.6% | 1 | 0.78 GPU-h |
| RDKV, ratio 0.9 | Model 5 | 42.58 ± 1.07 | 11.6% | 1 | 0.63 GPU-h |
| RDKV, ratio 0.75 | Model 5 | 47.16 ± 1.03 | 26.7% | 1 | 0.62 GPU-h |

- **Seeds and spread.** Every run uses greedy decoding with no sampling, so each configuration was run once and there is no spread over seeds. The ± value is the standard deviation of the score under a bootstrap over the 800 records, resampled within each task. It measures uncertainty from the choice of records, not from repeated runs.
- **One repeated run exists.** The TurboQuant QJL 3-bit configuration was run twice (Section 4.7). The two runs score 44.57 and 44.48, a difference of 0.09 points, and 567 of 800 predictions are identical.
- **Compute** is the run time summed over the 800 records. It excludes model loading.
- Differences from the reproduced baseline, with 95% paired intervals, are in Section 4.7.

## B.2 Ablation table

The full system is RestoreKV eviction with 4-bit storage at 10% of the cache bytes. Scores are on the 400 records of Section 4.8.1, where the full cache scores 48.66.

| **Configuration** | **What was removed** | **Headline metric** | **Delta** | **Interpretation** |
|----|----|----|----|----|
| Full system: RestoreKV, evict + 4-bit, 10% of bytes | Nothing | 48.74 | | |
| RestoreKV, eviction only, 10% of bytes | 4-bit storage (tokens kept at 16 bits, so fewer are kept) | 44.57 | −4.18 | Storage at 4 bits is the component that matters; the interval of the difference excludes zero |
| KVzip, evict + 4-bit, 10% of bytes | The learned restore tokens | 50.00 | +1.26 | No detected difference. With 4-bit storage the restore tokens are not needed at this budget |
| 4-bit storage, nothing dropped | Eviction | 48.61 | −0.13 | Same score, but at 31.3% of the bytes, three times the memory |
| RestoreKV, evict + 2-bit, 10% of bytes | Two of the four bits (more tokens kept) | 47.25 | −1.49 | Too close to call at this budget |
| Full system, unpacked at every decoding step | Holding the unpacked copy during a question | 14.22 tokens/s against 28.02 | −13.80 tokens/s | Unpack-once is needed for speed; the answers are identical |

- **Did the ablation change the conclusion?** Yes. We expected the restore tokens to be the main contribution, since RestoreKV is our first model. With eviction alone they help (43.29 against 41.61 for KVzip on 800 records), but once 4-bit storage is added the difference between RestoreKV and KVzip is no longer detectable. The conclusion became "combine eviction with low-bit storage", not "use RestoreKV".
- At a smaller budget the effect of removing quantization is larger: on 800 records at 6.4% memory, RestoreKV scores 46.63 with 4-bit storage and 36.13 without (−10.50).

## B.3 Failure taxonomy

Configuration studied: RestoreKV with 4-bit storage at 6.4% of the cache, 800 validation records. A failure is a record whose score is at least 0.25 lower (on the 0 to 1 scale) than the full cache's score on the same record. There are 55 such records, and all 55 are classified. The classes are assigned by rules on the task family and the output text, not by hand.

| **Category** | **Count** | **% of failures** | **Example case** | **Proposed fix** |
|----|----|----|----|----|
| Wrong or incomplete fact in question answering | 22 | 40.0% | d2282853 (NarrativeQA): "Journalist." against "A news reporter." | Give multi-document questions a larger budget with the adaptive rule; 19 of the 22 are multi-hop tasks |
| Wrong passage or wrong count | 12 | 21.8% | 20ed2275 (passage count): answers 6, full cache answers 4 | Keep more tokens at 2 bits for retrieval-like content; this is the best setting on these tasks at 6% |
| Code line differs from the reference | 11 | 20.0% | 52b05f3e (LCC): a different next line | Keep the last part of the file at full precision |
| Wrong label or answer in a few-shot task | 9 | 16.4% | e55a65ad (TREC): wrong question class | Protect the few-shot examples closest to the question from eviction |
| States that the answer is not in the document | 1 | 1.8% | 18576b9e (Qasper): "unanswerable" against "22,880 users." | Fall back to the full cache when the model declines to answer |
| **Total** | **55** | **100%** | | |

- **Top three causes:** a fact needed for a multi-hop question was dropped (40%); a passage or item needed for exact retrieval or counting was dropped (22%); and code completion changed (20%).
- **The failures are balanced by gains.** 52 other records score at least 0.25 higher than the full cache, which is why the mean difference of −1.09 is not detected as a loss. Compression changes individual answers in both directions.
- **By task, the largest mean loss is on passage retrieval** (−18.0 points), then TriviaQA (−4.7) and TREC (−4.0).
- **When the system should not be used:** for exact retrieval or counting over a whole document at budgets under 10%; when the first answer must start within about a second, since compression adds about 4 seconds per document; for a document that is asked only one question, where that cost is not shared; and for documents above 64,000 tokens on a 32 GB GPU.

## B.4 Reproducibility checklist

| **Item** | **Where it lives** | **Done** |
|----|----|----|
| Pinned environment or lockfile | requirements.txt (torch 2.7.1, transformers 5.2.0, kvpress 0.5.5); Data_pipeline/airflow/Dockerfile for the pipeline | Partly: three packages are pinned, two are not, and there is no lockfile |
| Seeds recorded for every reported run | Split seed 42 in Data_pipeline/processed_longbench/manifest.json; seeds of the planted-fact documents and of the bootstrap in the scripts; generation is greedy and uses no seed | Yes |
| Experiment tracking: configuration, metrics, artifacts per run | One .jsonl file of per-record rows and one .summary.json with arguments, GPU and scores per run, under results/ and members/*/results/; lab logs under members/*/experiments | Yes, as files; no tracking server is used |
| Dataset versioning | manifest.json with the pipeline version, SHA-256 of the validation file, split ID lists; Snowflake tables loaded by the DAG | Yes |
| Documented hardware and run time | GPU name in every summary file; seconds and peak memory per record; Section 2.4 | Yes |
| README runnable by someone outside the team | README.md, harness/TOOLS.md, Data_pipeline/airflow/README.md | Written; not yet run by anyone outside the team |
| External team run report | None | No: no external team has run the code. Within the team, each member ran the shared tools from the instructions without the author present |
