# 1 Introduction

## 1.1 Project Background and Executive Summary

*Written by: Anees Saheba Guddi*

**Background.** A decoder-only language model such as Llama 3 \[3\] generates one token at a time. To avoid recomputing the whole prompt for each new token, it keeps a key vector and a value vector for every past token in every attention layer \[14\]. This key-value (KV) cache grows linearly with the length of the prompt. For Llama-3.1-8B-Instruct in 16-bit precision it costs about 0.13 MB per token: about 2 GB for a 16,000-token document and about 4.2 GB for a 32,000-token one, next to 16 GB of model weights. On a 32 GB GPU that leaves room for very few long documents at once, and the surveys of this area identify the cache, not the weights, as the bottleneck for long-context serving \[38,39\].

**Need.** Many methods have been proposed to shrink the cache: some drop tokens judged unimportant \[23,25,26\], some store every token at fewer bits \[7,32\], and some combine ideas. They are hard to compare from their papers, because each uses its own model, datasets, prompt format and way of counting memory. A method that reports "10% of the cache" may count kept tokens, nominal bits, or bytes in memory, and these differ. A team that has to choose a method for a product cannot tell from the literature which one is best at a given memory.

**Target problem.** We compare recent KV-cache compression methods under one protocol: the same model, the same records, the same prompts, the same scorer, and memory counted the same way. The question is how much answer quality each method keeps at a given cache size, and what it costs in time.

**Motivation and goals.** The goals for DATA 298A were to (1) build a reproducible data pipeline and a full-cache baseline that matches published numbers, (2) implement five methods published in 2025 and 2026, one per team member, behind one shared harness, (3) compare them at equal memory with confidence intervals, and (4) after the review of our progress report, answer four further questions: whether eviction and quantization should be combined at matched bytes, whether task types need different strategies, what the methods cost in real serving, and whether a compressed cache can be reused across many questions and longer documents.

**Approach.** We use Llama-3.1-8B-Instruct \[3\] and LongBench v1 \[1\], 16 English and code tasks in six categories, with RULER \[2\] and planted-fact documents as stress tests. Four methods run through one harness built on NVIDIA's kvpress library \[6\]; the fifth runs through its authors' pipeline with a matching runner. For the review questions we built a packed cache store that reports bytes actually stored, a serving driver that times real decoding, and a runner that answers many questions from one cache.

**Expected and delivered outcomes.** The project delivers a versioned data pipeline with a cloud warehouse, a shared evaluation harness, five method implementations, 79 stored result files with 48,800 scored records, and the analysis in Section 4.

**Stakeholders and end users.**

| **Stakeholder** | **Role** | **How the project affects them** |
|----|----|----|
| Platform engineers who serve language models on their own GPUs | Choose and operate the compression method | Learn which method keeps answer quality at a given memory, and how many sessions then fit on one GPU |
| Application developers (document question answering, assistants over long files) | Build on the served model | Learn which methods keep answers unchanged, and which allow follow-up questions without compressing again |
| End users of those applications | Ask questions about long documents | Wait time to the first answer and answer quality; more users served at the same cost |
| Researchers on KV-cache compression | Use and extend the comparison | A reproducible protocol, stored result files and a packed store that counts real bytes |
| Course instructor, teaching assistant and project advisor | Review and grade the work | Evidence for every claim: result files, scripts and tracked issues |
| The project team | Builds and reports | Each member owns one method and one review question |

**Constraints, assumptions and risks.**

- *Constraints.* One shared 32 GB lab GPU, with runs started in person and nothing installed outside the Docker container. No budget for training, so only methods with released checkpoints or no training are used. Prompts are capped at 32,000 tokens in the main comparison. The final report is due on December 7.
- *Assumptions.* LongBench scores with its official metrics represent answer quality. The released RestoreKV adapter and ResidualKV compressor behave as their papers describe. The 16-bit model is the reference for "no loss". Memory means the cache held for the document, not the model weights.

| **Risk** | **Likelihood** | **Impact** | **Response** |
|----|----|----|----|
| A method has no usable public code | Medium | One method missing from the comparison | Happened for RDKV; re-implemented from the paper with unit tests and a fallback method named in advance |
| A method's own pipeline needs different library versions | Medium | Results not comparable | Happened for ResidualKV; run in the authors' pipeline with a runner that uses our records, prompts and scorer |
| A calibration or setup mistake inflates a result | Medium | Wrong conclusion | Happened for TriAttention; redone on the train split, and the lower scores are reported as the main result |
| Long documents exceed GPU memory | High | Missing results | Chunked prefill and a 90% allocator limit; RDKV and TurboQuant at 64,000 tokens still failed with a driver error and are reported as missing |
| Limited lab time | High | Runs not finished | Every run prepared as one command with a smoke test; a rented GPU of the same type for the hybrid runs |
| Choosing configurations on the validation split makes results optimistic | Certain | Overstated scores | Test split of 800 records untouched and reserved for DATA 298B |

**Why the timeline was realistic.** No method needed training, because RestoreKV and ResidualKV come with released weights and the others need none. A full 800-record run takes about two hours on the lab GPU, so one lab session covers several configurations. All methods plug into one harness, so the pipeline, prompts and scorer were built once. The plan had two gates, the baseline within 2 points of published numbers and a results freeze on November 13, and left three and a half weeks before the report. That reserve is what absorbed the four review questions of November 19. The course milestones were met on their dates; three internal dates slipped and are listed in Section 2.5.

**Summary of results.**

- The full-cache baseline scores 47.72 on 800 validation records, within 2 points of two published numbers (Section 4.6).
- RestoreKV \[4\] with 4-bit storage keeps 46.63 at 6.4% of the cache memory. The loss of 1.09 points has a 95% interval of −2.92 to +0.74, so no loss is detected (Section 4.5).
- At equal measured bytes, dropping tokens and storing the rest at 4 bits beats dropping tokens alone for every method tested, by 4 to 10 points at a 10% budget, and by more at 5% (Section 4.8.1).
- Task types differ in what they tolerate, and a per-content-type budget recovers 1 to 3 points at about 11% memory (Section 4.8.2).
- A packed cache fits about eight times as many sessions on one GPU as the full cache, measured by filling the GPU (Section 4.8.3).
- A cache compressed without seeing the question answers 16 questions with no detected difference from the full cache at 10% of the memory (Section 4.8.4). On 64,000-token documents, eviction alone loses 8 to 12 points at a 10% budget, and eviction with 4-bit storage shows no detected difference from the full cache at the same 10% of the bytes (Section 4.8.5).

## 1.2 Project Requirements

*Written by: Anees Saheba Guddi*

**Functional requirements**

| **ID** | **Requirement** | **Status** |
|----|----|----|
| F1 | One command runs any method at any compression ratio or byte budget on the shared records and writes one result row per record | Met: harness/run_longbench.py |
| F2 | Every method receives identical prompts, record IDs and generation settings | Met for four methods in the shared harness; ResidualKV uses the authors' pipeline with the same records, prompts and scorer |
| F3 | Scoring uses the official LongBench metric for each task | Met, with one disclosed change to whitespace handling (Section 4.4) |
| F4 | Cache size is reported for every record | Met: computed size for all runs, and bytes measured from stored tensors for packed runs |
| F5 | A cache can be compressed once and reused for several questions | Met: many-questions runner (Section 4.8.4) |
| F6 | Time to first token and decoding speed can be measured for any configuration | Met: serving driver (Section 4.8.3) |
| F7 | The data pipeline validates its inputs and stops on a failed check | Met: 94 checks and a validation gate in the Airflow DAG (Section 3.1) |

**Nonfunctional requirements**

| **ID** | **Requirement** | **Measure** | **Status** |
|----|----|----|----|
| N1 | Reproducibility | Every table and figure of results is regenerated by a script from stored result files | Met: the generators were re-run on December 7 and no number changed |
| N2 | Memory | Every run fits on one 32 GB GPU with no out-of-memory record | Met up to 32,000 tokens for all methods; at 64,000 tokens RDKV and TurboQuant failed with a CUDA driver error (memory pressure suspected) |
| N3 | Run time | A full 800-record run of one configuration finishes within one lab session | Met: a little over two hours for RestoreKV |
| N4 | Traceability | Each result file records its method, setting and hardware, and each run has a log | Met |
| N5 | Security | No access token or warehouse credential in the repository, logs or report | Met: tokens are entered at a hidden prompt; Snowflake uses a key pair held only in the Airflow connection |
| N6 | Portability | Runs in the lab Docker image with pinned library versions | Met: PyTorch 2.7.1, Transformers 5.2.0, kvpress 0.5.5 |

**Business requirements**

| **ID** | **Stakeholder** | **Requirement, in their words** |
|----|----|----|
| B1 | Platform engineer | "I need to serve more long-document sessions on the GPUs I already have." |
| B2 | Application developer | "Answers from the compressed cache must not be measurably worse than from the full cache." |
| B3 | End user | "After my document is loaded, each answer should start as fast as before, and follow-up questions should work." |
| B4 | Platform engineer | "The memory a method reports must be the memory it really uses." |
| B5 | Researcher, instructor | "I must be able to re-run any number in the report." |

**Success criteria and KPIs**

| **KPI** | **Serves** | **What success means** | **Result** |
|----|----|----|----|
| Sessions per GPU | B1 | Several times more sessions than the full cache at the same document length | 96 to 100 against 12 at 8,000 tokens, about eight times (Section 4.8.3) |
| Score loss at 10% of the cache or less | B2 | No loss detected at 95% confidence, with the interval reported | RestoreKV with 4-bit: −1.09 (−2.92 to +0.74) at 6.4%; a loss of up to 2.92 points is not ruled out (Section 4.5) |
| Decoding speed with a packed cache | B3 | Close to the full cache's tokens per second | 41.39 against 41.43 for 4-bit packing; 28 to 29 for KVzip and RestoreKV (Section 4.8.3) |
| Questions answered from one cache | B3 | No detected loss over 16 questions without compressing again | Met at 10% of the memory for RestoreKV with 4-bit storage (Section 4.8.4) |
| Measured against reported cache size | B4 | Stored bytes within 0.1 points of the budget | 9.99% to 10.00% in the 10% runs, with one exception at 10.32% for RDKV (Section 4.8.1) |
| Baseline reproduction | B5 | Within 2 points of a published score | 47.72 against 49.20 and 47.48 (Section 4.6) |
| Pipeline checks passed | B5 | 100% | 94 of 94 local and 13 of 13 in Snowflake (Section 3.1) |

**AI-powered requirements**

| **ID** | **Requirement** | **Status** |
|----|----|----|
| A1 | The uncompressed baseline reproduces a published LongBench average within the agreed tolerance of 2 points | Met: 47.72 against 49.20 and 47.48 |
| A2 | At least four compression methods are implemented and evaluated; one is fully validated as the first model | Met: five methods; RestoreKV is the first model |
| A3 | Every comparison reports a 95% confidence interval from a paired bootstrap | Met |
| A4 | No method is trained or tuned on test records, and every use of validation records for calibration or selection is disclosed | Met for the test split, which is untouched. Two disclosed uses of validation records: TurboQuant's per-layer allocator was calibrated on a pool of 32 validation records and is scored on the other 768 (Sections 3.5 and 4.7); and the number of content types in the task-adaptive rule (24) was chosen on validation results, with a separate check fitted on training records only (Section 4.8.2). All other calibration uses the train split or released weights |

**Data requirements**

| **ID** | **Requirement** | **Status** |
|----|----|----|
| D1 | Public, licensed long-context data with reference answers | Met: LongBench v1, 16 tasks, 3,750 raw records |
| D2 | Prompts capped at 32,000 tokens with the model's own tokenizer | Met: 88 of 3,731 prompts truncated, none above the cap |
| D3 | Fixed, task-balanced splits with recorded seeds, and no record in two splits | Met: 2,131 train, 800 validation, 800 test |
| D4 | Every stage stored and queryable, with monitoring | Met: SQLite warehouse and Snowflake warehouse |

## 1.3 Project Deliverables

*Written by: Samruddhi Chitnis; updated by Anees Saheba Guddi*

The project produces reports, a baseline, a development application for running and comparing KV-cache methods, and a results dataset with analysis. A production application is out of scope, because the goal is a controlled research comparison and not a deployed service.

| **Deliverable** | **Type** | **Description** | **Delivered** |
|----|----|----|----|
| Workbook 1 | Report | Sections 1 and 2 of the project report | October 7, 2026 |
| Abstract presentation and pipeline demo | Presentation, prototype | Project abstract; notebook that extracts, cleans and explores LongBench | October 8, 2026 |
| Baseline and evaluation harness | Development application | Full-cache inference with per-record logging, validated against published numbers; one entry point for any method | Harness October 22, 2026; baseline gate passed November 7, 2026 |
| Workbook 2 | Report | Sections 3 and 4.1 to 4.4 | November 11, 2026 |
| Method implementations | Development application | RestoreKV, TurboQuant, TriAttention, ResidualKV and RDKV, with SnapKV and KVzip as baselines | November 13, 2026 (results frozen) |
| Review extensions | Development application, data | Packed cache store, serving driver, many-questions runner, adaptive rule; runs for the four review questions | December 4, 2026 |
| Cloud data pipeline | Data system | Airflow DAG and Snowflake warehouse | December 5, 2026 |
| Results dataset and analysis | Data and report | 79 result files with 48,800 scored records; comparison tables and figures regenerated by scripts | December 5, 2026 |
| Code repository | Software | Code, configurations, result files and report sources | Continuous |
| Final report and presentation | Report | This document | December 7, 2026 |

## 1.4 Technology and Solution Survey

*Written by: Samruddhi Chitnis; updated by Anees Saheba Guddi*

Current solutions for reducing KV-cache cost fall into five directions, following the surveys the team reviewed \[38,39\]. Cache eviction keeps only the tokens judged most important and discards the rest. Cache compression keeps every token but stores it more cheaply, with fewer bits (quantization) or in a lower-dimensional space. Memory management moves or pages the cache between GPU memory, CPU memory and disk. New attention mechanisms change the architecture, for example by sharing cache entries across layers. Combination methods apply more than one of these ideas.

Several products and libraries already implement some of these ideas. Serving engines focus on memory management and low-precision caches, because these are safe to apply to any model; research libraries expose more aggressive eviction and compression for experiments.

| **Technology** | **Type** | **KV-cache features** | **Training needed** | **Main application** |
|----|----|----|----|----|
| vLLM \[22\] | Serving engine | PagedAttention block allocation, prefix caching, 8-bit KV cache | No | High-throughput serving |
| SGLang \[82\] | Serving engine | Prefix reuse across requests | No | Multi-turn and agent serving |
| TensorRT-LLM \[83\] | Serving engine | Paged KV cache, KV reuse, 8-bit KV cache | No | Optimized NVIDIA deployment |
| Hugging Face Transformers \[69\] | Library | Dynamic, quantized and offloaded cache classes | No | Research and prototyping |
| NVIDIA kvpress \[6\] | Library | Plug-in "presses" for eviction and compression, with benchmark loaders | No | KV-compression research |

**Comparison of solution approaches**

| **Approach** | **Representative algorithms** | **How memory is saved** | **Training** | **Typical trade-off** |
|----|----|----|----|----|
| Eviction | H2O \[23\], SnapKV \[25\], PyramidKV \[26\], KVzip \[5\], TriAttention \[10\] | Keep a budget of important tokens | No | Large savings; evicted facts are lost |
| Eviction with repair | RestoreKV \[4\] | Evict, then add a few learned tokens that restore full-cache behaviour | Released adapter, no team training | Recovers part of the loss; adapter is model-specific |
| Quantization | KIVI \[7\], KVQuant \[32\], TurboQuant \[8\] | Store keys and values in 2 to 4 bits | No | Predictable savings; accuracy falls at very low bits |
| Low-rank and residual | Palu \[37\], ResidualKV \[12\] | Project or encode tokens against similar kept tokens | Palu: no; ResidualKV: released compressor | Good savings; extra compute |
| Cross-layer sharing | MiniCache \[36\] | Reuse cache entries across layers | No | Architecture-specific |
| Memory management | PagedAttention \[22\] | Remove fragmentation; offload | No | No quality loss; offloading adds latency |
| Joint allocation | RDKV \[13\] | Give each token and channel its own bit-width, including zero | No | Eviction and quantization in one rule; needs a distortion model |

We chose kvpress as the base of the shared harness, because it already separates the compressible document from the protected question and runs each method as a plug-in. The final lineup takes one method from each of the main directions: eviction (TriAttention), eviction with repair (RestoreKV), quantization (TurboQuant), residual coding (ResidualKV) and joint allocation (RDKV).

## 1.5 Literature Survey

*Written by: Anees Saheba Guddi, from the method sections each owner wrote for Workbook 2*

**Eviction.** H2O \[23\] keeps the tokens with the largest accumulated attention. Scissorhands \[27\] and FastGen \[28\] rest on the same observation that a few tokens carry most of the attention mass, and StreamingLLM \[24\] keeps the first tokens and a recent window. SnapKV \[25\] scores tokens by the attention they receive from the end of the prompt, which works well when the question is in the prompt and poorly when it is not. PyramidKV \[26\] varies the budget across layers and Ada-KV \[11\] across heads. KVzip \[5\] removes the dependence on the question: it scores each token by how much the model needs it to reconstruct the document itself, so one compressed cache serves any later question. TriAttention \[10\] scores tokens from calibrated statistics of the queries before the rotary embedding is applied.

**Repair after eviction.** RestoreKV \[4\] starts from KVzip's eviction and appends eight learned tokens, produced with a LoRA adapter \[19\], that are trained to bring the evicted cache's behaviour back to that of the full cache. It reports that the gain grows as more is evicted.

**Quantization.** KIVI \[7\] quantizes keys per channel and values per token to 2 or 4 bits without tuning. KVQuant \[32\], ZipCache \[34\] and GEAR \[35\] add non-uniform codes, saliency or a low-rank error term. PolarQuant \[33\] and QJL \[9\] quantize after a transformation, and TurboQuant \[8\] rotates the vectors randomly and applies near-optimal scalar codes \[64,65\], with distortion close to the information-theoretic bound \[67\].

**Other compression.** Palu \[37\] projects keys and values to a lower rank, MiniCache \[36\] merges entries across layers, and ResidualKV \[12\] stores most tokens as compressed residuals against similar tokens that are kept in full. RDKV \[13\] treats eviction as the zero-bit case of quantization and assigns bits per token and channel by a rate-distortion rule.

**Benchmarks.** LongBench \[1\] covers six task categories with official prompts and metrics and is the benchmark most of these papers report. RULER \[2\] and needle-in-a-haystack tests \[46\] plant facts at controlled positions and lengths, and expose the position effects described in \[45\]. L-Eval \[42\], ZeroSCROLLS \[44\], ∞Bench \[41\] and LongBench v2 \[40\] are alternatives we considered and did not use, to stay comparable with the method papers.

**What the literature leaves open.** Three gaps motivate this project. First, methods are compared at nominal ratios, not at bytes actually stored, and eviction and quantization are rarely compared at the same bytes. Second, results are reported as one average, although task types respond differently. Third, most papers evaluate one question per document and do not measure serving cost. Sections 4.7 and 4.8 address these.

| **Method** | **Year** | **Idea** | **Needs the question** | **Training** | **In this project** |
|----|----|----|----|----|----|
| SnapKV \[25\] | 2024 | Attention from the end of the prompt | Yes | No | Baseline |
| KIVI \[7\] | 2024 | Per-channel and per-token low-bit codes | No | No | Used as the quantizer in the hybrids |
| KVzip \[5\] | 2025 | Reconstruction-based scores | No | No | Baseline |
| TurboQuant \[8\] | 2025 | Random rotation and scalar codes | No | No | Vedant |
| RestoreKV \[4\] | 2026 | KVzip plus learned restore tokens | No | Released adapter | Anees (first model) |
| TriAttention \[10\] | 2026 | Calibrated trigonometric score | No | Calibration only | Samruddhi |
| ResidualKV \[12\] | 2026 | Residuals against kept tokens | No | Released compressor | Charvee |
| RDKV \[13\] | 2026 | Rate-distortion bit allocation | No | No | Manjot |
