## 4.6 Baseline Reproduction

*Experiments and text by: Anees Saheba Guddi*

The baseline is Llama-3.1-8B-Instruct with its full cache, run on all 800 validation records on the RTX 5090 through the shared harness.

| **Task group** | **Tasks** | **Score** |
|----|----|----|
| Single-document QA | narrativeqa, qasper, multifieldqa_en | 43.98 |
| Multi-document QA | hotpotqa, 2wikimqa, musique | 41.58 |
| Summarization | gov_report, qmsum, multi_news | 28.65 |
| Few-shot | trec, triviaqa, samsum | 70.84 |
| Synthetic | passage_count, passage_retrieval_en | 52.25 |
| Code | lcc, repobench-p | 51.90 |
| **Average over 16 tasks** | | **47.72** |

The median time per record is 1.78 seconds, the peak GPU memory 24.09 GB and the mean computed cache 1.357 GB.

**Comparison with published numbers.** Two papers report full-cache LongBench scores for Llama-3.1-8B-Instruct on all 16 English tasks.

| **Source** | **Average** | **Difference from ours** |
|----|----|----|
| Ours (800 validation records, 32,000-token cap) | 47.72 (95% interval 45.76 to 49.85) | |
| Ada-KV \[11\], Table 5 | 49.20 | -1.48 |
| LKV \[77\], Table 8 | 47.48 | +0.24 |

Our average is within 2 points of both, and both published averages fall inside our confidence interval, so the baseline passes the gate we set in Workbook 1. Per task, most differences are within our sampling error: with 50 records per task, the 95% interval is about ±10 points on the QA tasks and ±2 on summarization. Three tasks stand out.

- **samsum is higher for us:** 49.31, against 43.57 and 36.99. The likely causes are the whitespace fix below and running samsum without the chat template, as LongBench does.
- **lcc and repobench-p are lower than Ada-KV** (by 8.4 and 7.1) but close to LKV. The two papers differ from each other by 12 points on lcc, so code scores depend heavily on the setup.
- **passage_count is 4.50,** against 9.41 and 7.45. It is near zero for every source, and our interval is ±5.5.

Our validation set has 50 records per task, not the full test set, and prompts are capped at 32,000 tokens. The published numbers use the full set, so differences of a few points on single tasks are expected.

**Scoring note.** trec, triviaqa and samsum are scored on the first line of the output. LongBench's script strips only leading newlines before taking that line. Llama often starts these answers with a space and then a newline, which leaves the first line blank, so we strip all leading whitespace (Section 4.4). On the full cache this changes only triviaqa, from 8.00 to 93.20, and moves the average from 42.39 to 47.72. The same scorer is used for every method.
