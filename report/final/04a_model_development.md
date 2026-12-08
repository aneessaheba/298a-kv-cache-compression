# 4 Model Development

## 4.1 Model Proposals

*Written by: each method's subsection by its owner; introduction and table by Anees Saheba Guddi*

All methods compress the KV cache of the same pretrained model, Llama-3.1-8B-Instruct \[3\], a decoder-only Transformer \[14\] with rotary position embeddings \[15\] and grouped-query attention \[16,17\] that follows Llama 2 \[18\], in BF16. During generation, the model stores a key and a value vector for every past token in every layer; for a 32,000-token document this cache is about 4.2 GB and grows linearly with length. The methods reduce it in four different ways: dropping tokens (eviction), storing tokens at lower precision (quantization), storing tokens as small differences from similar tokens (residual coding), and choosing drop-or-quantize per token (joint allocation). Each team member owns one method. The reproduced baseline, the uncompressed full cache, is the reference point and is not one of the methods. Our choices sit within a broad literature (surveys \[38,39\]): eviction methods such as H2O \[23\], StreamingLLM \[24\], Scissorhands \[27\], FastGen \[28\], TOVA \[29\], SnapKV \[25\], PyramidKV \[26\], Ada-KV \[11\], Quest \[30\] and DuoAttention \[31\]; quantization methods such as KIVI \[7\], KVQuant \[32\], QJL \[9\], PolarQuant \[33\], ZipCache \[34\] and GEAR \[35\]; and cross-layer merging and low-rank projection such as MiniCache \[36\] and Palu \[37\]. We picked one representative per family, plus a joint method.

| **\#** | **Model** | **Concept / architecture** | **Implemented and evaluated in** | **Owner** |
|----|----|----|----|----|
| 1 | RestoreKV | KVzip query-agnostic eviction plus 8 learned restore tokens from a LoRA adapter | 298A | Anees Saheba Guddi |
| 2 | TurboQuant | Random rotation and Lloyd–Max scalar codes; optional 1-bit QJL key residual; 2–4 and mixed 2.5/3.5 bits | 298A | Vedant Vilas Vartak |
| 3 | TriAttention | Eviction by a trigonometric importance score from calibrated pre-RoPE query statistics | 298A | Samruddhi Chitnis |
| 4 | ResidualKV | Tokens stored as compressed residuals against similar kept tokens, via a learned compressor | 298A | Charvee Pragnesh Saraiya |
| 5 | RDKV | Rate-distortion allocation of 0/2/4/8/16 bits per value token and key channel | 298A | Manjot Kaur |
| — | Reproduced baseline: full cache | Llama-3.1-8B-Instruct without compression on LongBench (16 English tasks). Ada-KV \[11\], Table 5, reports a 49.20 average | 298A | Anees Saheba Guddi |

*Table 10. The team's five models and the baseline. We propose five, one per member, which exceeds the required four. All five are implemented and evaluated on the validation split in this report; 298B covers their evaluation on the test split.*

### RestoreKV (Anees Saheba Guddi)

RestoreKV \[4\] builds on KVzip \[5\], which scores each cached token by how well the model can reconstruct the original context from it and evicts the lowest-scoring tokens without knowing the future question (query-agnostic). Eviction loses information, so RestoreKV adds a LoRA-adapted \[19\] pass that writes eight learned “restore” tokens summarizing what was dropped; they occupy slots inside the same budget. Features: the KV vectors of each layer and head. We use the authors' released Llama-3.1-8B adapter through kvpress \[6\]. As a project extension, we combine RestoreKV with KIVI-style \[7\] 4-bit and 2-bit grouped quantization of the kept tokens at equal memory, asking whether more tokens at lower precision beat fewer tokens at full precision.

### TurboQuant (Vedant Vilas Vartak)

TurboQuant \[8\] quantizes every token instead of dropping any. Each key and value vector is multiplied by a random orthogonal rotation, which makes its coordinates nearly independent with a known distribution, so a precomputed Lloyd–Max scalar codebook \[64,65\] is near-optimal for every coordinate. Keys can add a 1-bit QJL residual \[9\], a quantized Johnson–Lindenstrauss projection \[66\], that makes attention scores unbiased. Mixed 2.5- and 3.5-bit settings split channels into a higher- and a lower-precision group by per-head energy. Our implementation is a from-scratch reference package with physical bit packing, the paper's distortion checks and a per-layer bit allocator as an extension.

### TriAttention (Samruddhi Chitnis)

TriAttention \[10\] predicts which keys future queries will attend to without seeing those queries. It removes the rotary position encoding (RoPE) \[15\] from each key, writes it as frequency pairs, and combines it with per-head query statistics calibrated once on text into a trigonometric series that scores each key's expected attention over a range of future distances. The highest-scoring keys are kept with the first sink tokens and a recent window. Our implementation reproduces the authors' scoring code as a kvpress press, with mathematically identical chunked scoring so 32,000-token prompts fit in GPU memory.

### ResidualKV (Charvee Pragnesh Saraiya)

ResidualKV \[12\] (formerly DeltaKV) exploits the similarity between tokens. A small set of reference tokens is kept, and each other token is stored as a compressed residual, its difference from similar kept tokens, produced by a learned compressor, so information is reconstructed rather than discarded. Five layers (0, 1, 2, 8 and 18) stay whole at 4 bits, along with 8 sink and 128 recent tokens. We run the authors' code with their released Llama-3.1-8B compressor through a runner that uses our shared data, prompts and scorer and records the bytes actually held in the cache. Unlike the other methods, ResidualKV compresses the whole prompt, including the question; we report this with its results.

### RDKV (Manjot Kaur)

RDKV \[13\] treats eviction and quantization as one rate-distortion problem \[67,68\]. Every value token and every key channel receives a bit-width from {0, 2, 4, 8, 16}, where 0 means evicted, chosen to minimize attention-weighted reconstruction error under the memory budget, solved by Lagrangian relaxation with bisection. Value tokens are weighted by the attention they receive from the last 32 queries; key channels by query and key norms. No official code exists, so this is our own re-implementation as a kvpress press with unit tests; it computes quantization error exactly online instead of using the paper's calibrated table.

### Project extensions: what is new or improved

Three of our models extend the published methods. (1) **RestoreKV with quantization at equal memory** (Anees): a project extension that combines learned restoration with KIVI-style grouped 4/2-bit quantization, which neither the RestoreKV nor the KIVI paper evaluates; our press sizes the eviction so that the quantized cache, including its scales and zero points, fits exactly the same byte budget as plain RestoreKV, which turns the question “fewer full-precision tokens or more low-precision tokens?” into a controlled experiment. (2) **TurboQuant with a per-layer bit allocator and an explicit mixed-rate design** (Vedant): we add a calibrated allocator that assigns bits per layer by normalized reconstruction error, and replace the paper's inconsistent 2.5/3.5-bit channel example with an explicit equal-split outlier design. (3) **RDKV without its calibration table** (Manjot): our re-implementation computes each unit's quantization error exactly online instead of the paper's offline table, removing the need for calibration data. In addition, TriAttention (Samruddhi) gains a memory-bounded chunked scorer that produces identical scores while allowing 32,000-token prompts on a 32 GB GPU.

## 4.2 Model Supports

*Written by: Anees Saheba Guddi; each method row by its owner*

The kvpress methods (RestoreKV, TurboQuant, TriAttention and RDKV) run through one shared harness, harness/run_longbench.py \[80\], which loads the prepared split, separates document from question, applies the selected compression method, generates the answer greedily, scores it with the shared LongBench metrics and writes one result row per record (Figure 5). It resumes after interruptions by skipping saved records and records out-of-memory failures instead of crashing. ResidualKV runs through the authors' Hugging Face pipeline with a runner that reads the same records, applies the same prompt templates and scorer, and writes results in the same format.

![](figures/workbook2/fig5_arch.png){width=6.25in}

*Figure 5. Platform architecture and data flow. ResidualKV uses the authors' pipeline in place of the kvpress step, with the same inputs, scorer and output format.*

| **Model** | **Entry point and key dependencies** | **Execution environment** |
|----|----|----|
| RestoreKV | harness/run_longbench.py --press restorekv; kvpress RestoreKVPress; released LoRA adapter (PEFT) | Lab RTX 5090 (32 GB), Docker, BF16 |
| TurboQuant | members/vedant/turboquant_press.py; own quantizer package and tests | Lab RTX 5090, Docker, BF16 |
| TriAttention | members/samruddhi/triattention_press.py; calibrated statistics file | RTX 5090 in WSL2 with FlashAttention, BF16 |
| ResidualKV | members/charvee/run_residualkv.py; authors' DeltaKV code (commit 11a837b); released compressor | Lab RTX 5090, Docker, BF16, PyTorch SDPA attention |
| RDKV | harness/run_longbench.py --press rdkv; members/manjot/rdkv_press.py and tests | Colab A100, BF16 (Kaggle T4 FP16 only as a side check) |

*Table 11. Entry point and environment per model.*

![](figures/workbook2/fig6_flow.png){width=6.25in}

*Figure 6. Machine-learning data flow for one record. For the four kvpress methods only step 4 changes; ResidualKV also compresses the question (step 5).*

The software stack is Python 3.11, PyTorch 2.7 \[70\] with CUDA 12.8, Hugging Face Transformers 5.2.0 \[69\], kvpress 0.5.5 \[6\] and PEFT \[71\], pinned so every method sees the same model code. Attention runs through PyTorch's fused SDPA kernels or FlashAttention \[20,21\]; the warehouse uses SQLite \[72\]. At the time of Workbook 2 all methods simulated compression. Since then we built a packed cache store that holds the kept keys and values in bit-packed buffers and frees the originals, so sizes are measured from stored bytes, and a serving driver that times it (Section 4.8.3). Paged allocation across requests, as in vLLM's PagedAttention \[22\], remains 298B work. GitHub holds code and pull requests, with one folder per member and a shared harness; Linear tracks tasks; Google Drive holds data archives and backups of results. Hugging Face tokens and model weights are never stored in Git. Scores are comparable across the three GPUs because model, precision, records, prompts and scorer are the same; peak memory and time are compared only within one hardware setup. One protocol difference remains: the kvpress methods compress only the document, while ResidualKV, run through the authors' pipeline, also compresses the question, so its results carry that caveat.

## 4.3 Model Comparison and Justification

*Written by: Anees Saheba Guddi, Vedant Vilas Vartak, with each method owner*

All five models address the same problem: keeping answer quality on long documents while holding a much smaller KV cache. They are deep-learning inference methods that differ in how they decide what to keep. Two are learned (RestoreKV's adapter, ResidualKV's compressor), two are statistical (TurboQuant's rotation and codebook, TriAttention's calibrated statistics) and one is an optimization method (RDKV).

| **Model** | **Approach** | **Features used** | **Strength** | **Limitation** |
|----|----|----|----|----|
| RestoreKV | Eviction + learned restoration (deep learning) | KV vectors; context-reconstruction scores; LoRA adapter | Recovers dropped information; query-agnostic, so one cache serves many questions | Depends on a released adapter for this backbone; extra construction pass |
| TurboQuant | Quantization (statistics) | Rotated KV coordinates; fixed codebooks | Keeps every token; no training; provable distortion bound | Very low bit-widths can corrupt keys; simulated packing gives no physical memory saving here |
| TriAttention | Eviction by predicted attention (statistics) | Pre-RoPE keys; calibrated query statistics | Predicts future attention without the question; cheap scoring | Designed for decode-time reasoning; evicted evidence is lost |
| ResidualKV | Residual coding (deep learning) | Token similarity; learned compressor | Reconstructs instead of discarding | Uncompressed layers set a memory floor; also compresses the question |
| RDKV | Joint eviction + quantization (optimization) | Attention mass per token; norms per channel | Chooses drop or precision per unit at an exact bit budget | Metadata overhead; online error estimation; no fused kernels |

*Table 12. Comparison of the five models.*

**Justification.** Together the five cover every main family of KV-cache compression, so the comparison can show which family works best at which memory budget, not just which single method wins. RestoreKV is our first model because it addresses the main weakness of eviction, lost information, with a learned component, and its implementation was ready first. TurboQuant is the strongest pure-quantization baseline with a theoretical guarantee; TriAttention represents attention-prediction eviction; ResidualKV represents learned reconstruction; RDKV tests whether choosing between dropping and quantizing per unit beats doing only one. All are compared at the memory each actually achieves, measured in bytes, rather than at nominal ratios.

**When our preferred model would lose.** Our preferred model is RestoreKV. It should lose to TurboQuant or RDKV at moderate budgets (about 20–25% of the full cache), where quantization can keep every token at reduced precision while eviction must drop three quarters of them; this matters most when evidence is spread across the whole document, as in counting and summarization. It can lose to TriAttention when its query-agnostic scores rank a decisive passage low, and to every method if the released adapter does not transfer to a different backbone or budget. Conversely, quantization loses when low precision distorts the few keys that decide attention, and all eviction methods lose when a follow-up question needs a token dropped for the first question.

## 4.4 Model Evaluation Methods

*Written by: Anees Saheba Guddi, Charvee Pragnesh Saraiya, Vedant Vilas Vartak*

The quality metrics below were committed in Workbook 1 and implemented in the shared scorer, harness/longbench.py, in commit 0063a42 on October 22, 2026, and the computed cache size in commit eef2ded the same day \[80\], before any method results existed. The out-of-memory counter was added on November 5 (commit 24b01d3), when the first long-prompt failures appeared; it measures feasibility, not answer quality, and is reported separately. Each task uses its official LongBench metric, and every method is scored by the same code. Records are scored from 0 to 1; per-task means and the macro average are reported on a 0–100 scale.

| **Metric** | **Why this metric** | **Benchmark or split it is measured on** | **Committed on** |
|----|----|----|----|
| Token F1 \[61\] | Partial credit for short free-form answers | LongBench QA tasks and TriviaQA; validation, test | Oct 22, 2026 |
| ROUGE-L \[60\] | Overlap of long generated summaries | GovReport, QMSum, MultiNews, SAMSum | Oct 22, 2026 |
| Classification / retrieval / count accuracy | Exact correctness where one answer is right | TREC, PassageRetrieval-en, PassageCount | Oct 22, 2026 |
| Edit similarity \[75,76\] | Code completion is judged on the first line | LCC, RepoBench-P | Oct 22, 2026 |
| Task-macro average | Each task counts equally despite raw imbalance | All 16 tasks | Oct 22, 2026 |
| Computed KV-cache size (GB) | Compares methods at the memory each actually achieves | Every record | Oct 22, 2026 |
| Peak GPU memory, time per record | Cost of each method | Every record, within one hardware setup | Oct 22, 2026 |
| Out-of-memory count | Feasibility; reported separately from quality | Every record | Nov 5, 2026 |
| RULER string match | Controlled retrieval and aggregation at set lengths | RULER 4K/8K/16K | Oct 22, 2026 |

*Table 13. Committed metrics.*

**Metrics for each model.** Every model is scored with all metrics in Table 13; in addition, each model reports the measurements that matter for its own mechanism:

| **Model** | **Shared metrics** | **Model-specific evaluation** |
|----|----|----|
| RestoreKV | Task metrics and macro average; cache GB; peak GPU; time; OOM | Gain over KVzip at the same budget; quantized variant compared with plain RestoreKV at equal bytes; second-question accuracy on one compressed cache; RULER at 4K/8K/16K |
| TurboQuant | Same | Per-vector reconstruction error against the paper's distortion bound; QJL on/off ablation; adaptive allocator scored on the 768 records outside its calibration pool |
| TriAttention | Same | Score at four eviction budgets; per-task wins and losses against other eviction methods; equivalence test of chunked versus original scoring |
| ResidualKV | Same, with cache GB measured from the bytes actually held | Achieved memory against the nominal ratio (protected layers set a floor) |
| RDKV | Same | Achieved bits including metadata against the target budget; share of tokens kept versus evicted; bit-width histogram |

*Table 14. Evaluation methods for each model.*

**Protocol.** All comparisons pair each method with the full-cache baseline on the same record IDs. Uncertainty is reported as 95% paired bootstrap intervals \[62,63\] that resample records within each task and then macro-average, so each interval matches the score it describes. Decoding is greedy with the official per-task output lengths. A method's memory is the cache it actually holds in bytes, including quantizer metadata, protected layers and the uncompressed question, and methods are compared at matched achieved memory. Out-of-memory records are kept in the result files and reported as a separate rate, not hidden. The 298B final evaluation uses the test split and is reported with and without the 51 records that share a document with validation.

**Disclosed scoring decision.** For TREC, TriviaQA and SAMSum the official script scores the first line of the output. Llama often begins these answers with a space and a newline, which makes the first line blank, so on November 6 we changed the scorer to strip leading whitespace first (commit a72f7c0). The change is dated, applied to every method's saved predictions alike, and is not a model improvement.
