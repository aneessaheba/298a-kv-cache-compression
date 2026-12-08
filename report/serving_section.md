# Serving measurements: speed, memory while answering, and sessions per GPU

Draft section for the final report. It answers the question raised in review: the earlier results counted bytes, so what do these methods cost and save when the model is actually serving? All numbers come from Vedant's runs on the lab RTX 5090 between Nov 30 and Dec 3, stored with their raw files under `members/vedant/results/` (`serving_2026-11-30`, `serving_hybrids_2026-11-30`, `serving_followup_2026-12-01_02`, `serving_capacity_2026-12-03`). Every prediction was rescored and every table value was recomputed from the raw rows.

## Setup

- **Model and hardware.** Llama-3.1-8B-Instruct in BF16 on one RTX 5090 (34.19 GB). Torch 2.7.1, kvpress 0.5.5.
- **Timing records.** 100 fixed LongBench validation records, the same in every timing run. Each record is timed three times and the median is kept; the tables average those medians.
- **What is timed.** Time to first token (TTFT) is compute time from the start of prefill to the first generated token. It excludes loading and tokenization. Decode speed is generated tokens per second after the first token.
- **Memory.** The document cache is counted from the tensors that are stored. Peak memory is the highest amount PyTorch allocated in the process.
- **Scores in this section** are means over the 100 timing records. They are not the task-macro scores on 800 records used in the rest of the report, and should not be compared with them. The full cache scores 48.28 on these 100 records.
- **Sessions.** The timing runs were done in three lab sessions and the capacity runs in a fourth. Each timing session has its own 100-record full-cache run, at 41.7, 42.7 and 41.4 tokens per second. Where a table compares numbers from different sessions, it says so.

## Finding 1: only some methods free memory, and a packed store is what makes the saving real

First session, each method as its library runs it, removal ratio 0.9.

| Method | Score | TTFT (s) | Decode (tokens/s) | Stored document cache (GB) | Peak allocated (GB) |
|---|---|---|---|---|---|
| Full cache | 48.28 | 1.19 | 41.72 | 1.50 | 24.09 |
| SnapKV | 32.43 | 1.20 | 44.43 | 0.15 | 20.31 |
| KVzip | 40.72 | 5.40 | 19.33 | 1.66 | 24.09 |
| RestoreKV | 42.21 | 5.46 | 19.16 | 1.50 | 24.13 |
| RDKV | 47.01 | 2.34 | 28.10 | 1.50 | 24.22 |
| TurboQuant, MSE 3-bit | 52.55 | 1.73 | 43.46 | 1.50 | 24.09 |
| RestoreKV, evict + 4-bit, packed | 50.39 | 5.54 | 14.22 | 0.15 | 24.13 |

- **KVzip and RestoreKV remove 90% of the pairs but free no memory.** They mask the removed pairs and keep the tensors, so the stored cache stays at 1.50 to 1.66 GB. SnapKV physically drops the pairs and stores 0.15 GB.
- **RDKV and TurboQuant, as run here, also keep a full-size cache at decode time.** Their compressed form is rebuilt into BF16 tensors for attention. Their compression is a property of the stored format, not of the memory in use while answering.
- **The packed store is what turns a 10% budget into 10% of the bytes.** RestoreKV with 4-bit packing stores 0.15 GB, the same as SnapKV, at a score of 50.39 against SnapKV's 32.43.
- **Peak memory barely moves.** Building the cache needs the full cache first, so the peak stays at 24 GB for every method except SnapKV. The saving is in what is held between requests, not in the peak of one request.
- **KVzip and RestoreKV take about 5.4 seconds to the first token, against 1.2 for the full cache.** That is the cost of their scoring pass over the document, and it is paid once per document.

## Finding 2: unpacking once per question removes most of the speed cost of packing

The packed store was first unpacked at every decoding step. The follow-up run unpacks it once per question and holds the unpacked copy while that question is answered.

| Configuration | Decode, unpack every step (tokens/s) | Decode, unpack once (tokens/s) | TTFT, unpack once (s) | Stored between requests (GB) | Held while answering (GB) |
|---|---|---|---|---|---|
| Full cache | | 41.43 | 1.19 | 1.50 | 1.50 |
| 4-bit, nothing dropped | 15.42 | 41.39 | 1.33 | 0.47 | 1.97 |
| SnapKV, evict + 2-bit, 10% | 17.63 | 43.14 | 1.34 | 0.15 | 0.95 |
| KVzip, evict + 4-bit, 10% | 14.52 | 29.02 | 5.53 | 0.15 | 1.65 |
| RestoreKV, evict + 4-bit, 10% | 14.22 | 28.02 | 5.60 | 0.15 | 1.65 |

The two decode columns come from different lab sessions. The answers are identical between them for all 500 records, so the change is in speed only.

![Unpack-once latency, decode speed and document memory while answering](../members/vedant/results/serving_followup_2026-12-01_02/unpack_once_tradeoff.png)

- **Unpacking at every step cuts decode speed to about a third**, from 42 tokens per second to 14 to 18.
- **Unpacking once brings 4-bit packing back to full-cache speed**: 41.39 against 41.43 tokens per second, with a stored cache of 0.47 GB in place of 1.50 GB.
- **KVzip and RestoreKV recover to 28 to 29 tokens per second, about 70% of full speed.** The rest of the gap is not from packing: without packing they decode at 19 tokens per second (Finding 1).
- **The cost is memory while the question is being answered.** The unpacked copy is held next to the packed one, so a KVzip or RestoreKV session takes 1.65 GB while it is answering and 0.15 GB while it waits. The 10% budget describes the waiting state.
- **This fits serving with many idle sessions.** A session that is waiting for its next question costs a tenth of the memory, and only the sessions being answered at that moment cost the full amount.

## Finding 3: about eight times more sessions fit on one GPU

Each session is a separately built cache of the same document, prefilled, compressed and kept on the GPU, so every session has the same size. Sessions were added until the next one could not be built. PyTorch was limited to 90% of the GPU (30.77 of 34.19 GB), because running into the physical limit crashed the driver on the lab machine instead of raising an error that could be caught.

| Configuration | Sessions, 8K document | Sessions, 16K document | GB per session, 8K | GB per session, 16K |
|---|---|---|---|---|
| Full cache | 12 | 5 | 1.08 | 2.15 |
| KVzip, removal 0.9, not packed | 8 | 4 | 1.35 | 2.43 |
| KVzip, evict + 4-bit, 10% | 100 | 41 | 0.117 | 0.228 |
| RestoreKV, evict + 4-bit, 10% | 96 | 42 | 0.117 | 0.229 |
| SnapKV, removal 0.9 | 121 | 55 | 0.110 | 0.217 |

The documents were 8,222 and 16,414 tokens. After the last session was built, one question was answered from the first cache while all the others were held. This check ran in eight of the ten runs and produced an answer in all eight. It is skipped by design in the two KVzip runs without packing, because their masks belong to one session at a time. The check shows that an answer can be generated at full occupancy; the answer is not scored. All ten runs stopped at an out-of-memory error while building the next session, and the GPU recovered after each.

- **The packed hybrids hold 8 times as many sessions as the full cache**: 96 to 100 against 12 at 8K, and 41 to 42 against 5 at 16K.
- **These are counts, not calculations.** Each number includes the working memory needed to build a new session while the others are held, which a division of free memory by cache size has to assume.
- **KVzip without packing holds fewer sessions than the full cache**, 8 against 12. It keeps the masked tensors and needs extra working memory to score them. Removal ratio alone says nothing about how many users fit.
- **SnapKV holds the most sessions, 121, but at a much lower score** (32.43 against 50.39 for RestoreKV with 4-bit in Finding 1). The hybrids give up a fifth to a quarter of SnapKV's count to keep the full-cache score.

## Finding 4: ResidualKV is slow to the first token because the question is fed one token at a time

| Records | Score | Prefill (s) | TTFT (s) | Decode (tokens/s) | Mean cache share | Peak allocated (GB) |
|---|---|---|---|---|---|---|
| 100 | 52.39 | 1.29 | 7.85 | 26.53 | 32.06% | 21.96 |

- **Of the 7.85 seconds to the first token, 6.44 are spent feeding the question**, which the authors' runner does one token at a time (165 question tokens on average). Prefill takes 1.29 seconds, close to the full cache's 1.19 seconds to the first token.
- **Decode speed is 26.53 tokens per second, about 64% of the full cache.**
- **The cache share is 32.06% on average, and it is not a guarantee.** It ranges from 26.5% to 104.7%; one short document takes more than the full cache.
- **The score here, 52.39, is not an improvement over the earlier one-pass score of 50.66 on the same records.** The two runs format the prompt differently and only 35 of 100 answers are identical. The quality number for ResidualKV in this report remains the one-pass result.

## Finding 5: where the time goes

Overhead per document, from the 100 timing records. Each row is compared with the full-cache run of its own session.

| Configuration | Prefill and compression (s) | Extra over full cache (s) | Packing (s) |
|---|---|---|---|
| Full cache | 1.12 | | |
| SnapKV | 1.16 | +0.04 | |
| TurboQuant, MSE 3-bit | 1.65 | +0.54 | |
| RDKV | 2.25 | +1.13 | |
| TriAttention, first calibration | 4.82 | +3.70 | |
| KVzip | 5.28 | +4.17 | |
| RestoreKV | 5.35 | +4.23 | |
| KVzip, evict + 4-bit, packed | 5.26 | +4.15 | 0.09 |
| RestoreKV, evict + 4-bit, packed | 5.33 | +4.21 | 0.09 |

Unpacking was profiled separately, on two records (5,267 and 2,125 document tokens) with three repeats. The profiler adds synchronization points, so these numbers are diagnostic and are not comparable with the timings above.

| Step | Cost in the two-record profile |
|---|---|
| Packing a document | 0.05 to 0.13 s, once per document |
| Unpacking at every decoding step | about 1 ms per layer call, 30 to 33 ms per generated token, 49% to 59% of decode time |
| Unpacking once per question | 0.02 to 0.05 s per question (32 calls, one per layer) |
| KVzip or RestoreKV scoring call | about 1.1 s on the longer record and 0.4 to 0.5 s on the shorter one |

- **Compression is the main overhead, and it is paid once per document:** about 4.2 seconds for KVzip and RestoreKV on these records, 3.7 for TriAttention, 1.1 for RDKV and 0.5 for TurboQuant.
- **Packing is cheap:** under 0.1 seconds per document.
- **Unpacking is expensive only when repeated at every step.** Done once per question it costs a few hundredths of a second, which is why Finding 2 recovers the decode speed.

## Limits

- One GPU, one model, and 100 timing records. Timings are medians of three repeats, with no confidence intervals.
- Session counts were measured under a 90% allocator limit, with copies of one document as idle sessions and one question answered at the end. They do not measure many users being answered at once, or a latency target under load.
- The session counts were measured with the store that unpacks at every step. With unpack-once, each session being answered at that moment needs its unpacked copy as well (Finding 2), so fewer sessions can be answered at the same time than can be held.
- Decode speed depends on the answers generated, which differ between methods. The speeds describe these runs and are not a fixed-length benchmark.
- TriAttention was timed only with its first calibration (score 37.88, TTFT 4.86 s, 48.87 tokens/s, 0.15 GB stored) and was not re-timed with the train-split calibration that the rest of the report uses.
- ResidualKV was timed with its authors' runner and the other methods with the shared serving driver, so its timings are not paired with theirs.
