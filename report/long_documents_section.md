# Long documents: 32K and 64K tokens

Draft section for the final report. It answers the first half of the fourth review point: the main results stop at 32,000 tokens, so do the methods still work on longer documents? All numbers come from the result files in `members/samruddhi/experiments/04_lab_docker_long_documents/long/results` (first run, Dec 1) and `results/long_full` (second run, Dec 4 to 7, log in `members/samruddhi/experiments/05_lab_docker_long_full/logs`). Both runs were done by Samruddhi on the lab RTX 5090 on the same documents, and the scores and intervals were recomputed from the raw rows.

## Setup

- **Documents.** A fact is planted in a long document and the model is asked for it. There are four kinds of document: one planted fact (single), several facts with one asked for (multi-key), one key with several values that must all be returned (multi-value), and several facts all asked for (multi-query). 20 documents of each kind, 80 per length.
- **Lengths.** 32,719 and 65,486 tokens. The second is twice the longest prompt in the main results. RDKV was also run at 49,103 tokens.
- **First run: eviction at 10%.** RestoreKV, KVzip, SnapKV, TriAttention and RDKV at compression ratio 0.9, which keeps 10% of the document cache. TriAttention uses the train-split calibration.
- **Second run: the other configurations.** RestoreKV and KVzip with 4-bit storage at a measured budget of 10% of the bytes; RestoreKV keeping 25%; TurboQuant MSE 3-bit; ResidualKV with its authors' pipeline; RDKV at 48K; and TriAttention with two other calibrations.
- **Scoring.** The share of the planted values found in the answer, averaged over the 80 documents. Intervals are 95%, paired over documents.
- **Timing.** Time to the first answer token includes prefilling the document and compressing it.

## Finding 1: with eviction alone, RestoreKV and KVzip hold at 32K and lose 8 to 12 points at 64K

| Length | Method | Score | Minus full cache | Time to first token (s) | Peak GPU (GB) |
|---|---|---|---|---|---|
| 32K | Full cache | 98.8 | | 7.1 | 22.5 |
| 32K | RestoreKV | 97.5 | -1.2 (-5.0 to +2.5) | 22.5 | 22.5 |
| 32K | KVzip | 94.4 | -4.4 (-9.4 to +0.3) | 22.5 | 22.5 |
| 32K | RDKV | 61.9 | -36.9 (-47.2 to -26.9) | 5.4 | 24.4 |
| 32K | SnapKV | 15.6 | -83.1 (-90.0 to -75.3) | 3.9 | 20.4 |
| 32K | TriAttention | 5.3 | -93.4 (-98.4 to -87.5) | 13.3 | 20.4 |
| 64K | Full cache | 99.4 | | 22.2 | 28.7 |
| 64K | RestoreKV | 91.2 | -8.1 (-12.5 to -4.4) | 69.5 | 28.7 |
| 64K | KVzip | 87.5 | -11.9 (-16.9 to -7.5) | 69.3 | 28.7 |
| 64K | SnapKV | 15.9 | -83.4 (-90.0 to -76.6) | 10.3 | 24.7 |
| 64K | TriAttention | 14.7 | -84.7 (-90.0 to -78.4) | 27.6 | 24.7 |

No run had an out-of-memory record. RDKV at 64K is missing: it stopped on its first document with a CUDA driver error, and did so again when run on its own (see Finding 5).

- **At 32K, RestoreKV and KVzip show no detected difference from the full cache at 10% of the document cache.** Both intervals include zero.
- **At 64K both lose, and the loss is real:** 8.1 points for RestoreKV and 11.9 for KVzip, with intervals that exclude zero. The full cache does not lose anything at 64K, so the loss comes from compression and not from the model.
- **RestoreKV scores 3 to 4 points above KVzip at both lengths.** The direction matches the main results, where the restore tokens recover part of what eviction removes; with 80 documents the gap is within the intervals.
- **SnapKV and TriAttention find almost none of the facts at either length.** They choose what to keep before the question is known, from signals that do not single out a fact nobody has asked about. This is the same failure as on passage retrieval in the main results and on the planted facts in the many-questions section.
- **RDKV finds 62% at 32K.** It keeps every token at some bit-width, so it loses fewer facts than SnapKV, but its lowest bit-widths still destroy many of them.

## Finding 2: the loss at 64K is in the documents with several facts

Score by kind of document.

| Length | Method | Single | Multi-key | Multi-value | Multi-query |
|---|---|---|---|---|---|
| 32K | Full cache | 100.0 | 100.0 | 95.0 | 100.0 |
| 32K | RestoreKV | 100.0 | 95.0 | 98.8 | 96.2 |
| 32K | KVzip | 100.0 | 90.0 | 96.2 | 91.2 |
| 64K | Full cache | 100.0 | 100.0 | 98.8 | 98.8 |
| 64K | RestoreKV | 100.0 | 90.0 | 88.8 | 86.2 |
| 64K | KVzip | 100.0 | 85.0 | 81.2 | 83.8 |

- **A single planted fact is always found,** at both lengths and by both methods.
- **The loss is in documents that hold several facts.** At 64K RestoreKV loses 10 to 13 points on them and KVzip 15 to 18. With 10% of the cache kept and several facts competing for it, some are dropped.
- **This points to the budget, not the length, as the limit.** A longer document has more that must survive in the same 10%. Finding 3 tests this directly.

## Finding 3: with 4-bit storage the loss at 64K disappears, at the same 10% of the bytes

The hybrid keeps 32% of the tokens and stores them at 4 bits. Its stored cache was measured at 10.0% of the full cache for every document: 0.43 GB at 32K and 0.86 GB at 64K.

| Length | Method | Eviction only, 10% of tokens | Evict + 4-bit, 10% of bytes | Hybrid minus full cache | Hybrid minus eviction only |
|---|---|---|---|---|---|
| 32K | RestoreKV | 97.5 | 100.0 | +1.2 (0.0 to +3.8) | +2.5 (+0.3 to +5.6) |
| 32K | KVzip | 94.4 | 97.5 | -1.2 (-3.8 to 0.0) | +3.1 (-0.9 to +7.5) |
| 64K | RestoreKV | 91.2 | 99.4 | 0.0 (-1.2 to +1.2) | +8.1 (+4.4 to +12.8) |
| 64K | KVzip | 87.5 | 99.7 | +0.3 (-0.6 to +1.6) | +12.2 (+7.8 to +17.2) |

Score by kind of document at 64K:

| Method | Single | Multi-key | Multi-value | Multi-query |
|---|---|---|---|---|
| Full cache | 100.0 | 100.0 | 98.8 | 98.8 |
| RestoreKV, evict + 4-bit | 100.0 | 100.0 | 98.8 | 98.8 |
| KVzip, evict + 4-bit | 100.0 | 100.0 | 98.8 | 100.0 |
| RestoreKV, keep 25% at 16 bits | 100.0 | 100.0 | 98.8 | 100.0 |

- **Both hybrids show no detected difference from the full cache at 64K.** RestoreKV scores 99.4 and KVzip 99.7 against 99.4, in a tenth of the memory.
- **The gain over eviction alone is 8 to 12 points at 64K,** with intervals that exclude zero. At 32K it is 2.5 to 3 points, because eviction alone loses little there.
- **The documents with several facts are fully recovered.** These are where eviction alone lost 10 to 18 points (Finding 2).
- **This confirms that the budget was the limit.** RestoreKV keeping 25% of the tokens at 16 bits also shows no detected difference from the full cache at both lengths (98.8 at 32K, 99.7 at 64K). Keeping more tokens is what matters, and 4-bit storage keeps three times as many in the same bytes. It is the result of the hybrid section, now at twice the document length.
- **The hybrid adds almost no time.** Packing takes 0.1 to 0.15 seconds per document, and time to the first token is 22.9 seconds at 32K and 70.0 at 64K, the same as eviction alone.

## Finding 4: the other methods on long documents

| Length | Method | Score | Minus full cache | Cache share |
|---|---|---|---|---|
| 32K | TurboQuant, MSE 3-bit | 99.4 | +0.6 (-1.2 to +3.8) | about 21% (calculated) |
| 32K | ResidualKV | 93.8 | -5.0 (-9.7 to -0.6) | 26.6% |
| 64K | ResidualKV | 88.1 | -11.2 (-15.9 to -7.2) | 25.1% |
| 48K | RDKV | 70.9 | -28.4 (-37.8 to -19.7) | about 12% (calculated) |
| 32K | TriAttention, train-split calibration | 5.3 | -93.4 (-98.4 to -87.5) | 10% |
| 32K | TriAttention, second train-split calibration | 1.2 | -97.5 (-100.0 to -93.8) | 10% |
| 32K | TriAttention, original calibration | 33.4 | -65.3 (-74.7 to -55.3) | 10% |
| 64K | TriAttention, train-split calibration | 14.7 | -84.7 (-90.3 to -78.4) | 10% |
| 64K | TriAttention, original calibration | 36.6 | -62.8 (-71.2 to -54.4) | 10% |

The full cache scores 98.8 at 32K, 99.4 at 48K and 99.4 at 64K.

- **TurboQuant 3-bit shows no detected loss at 32K.** It keeps every token, so no fact is dropped. Its run at 64K failed (Finding 5).
- **ResidualKV loses 5 points at 32K and 11 at 64K, at about a quarter of the cache.** The loss is in the multi-value documents: 87.5 at 32K and 72.5 at 64K. The hybrids do better with 10%.
- **RDKV at 48K finds 71% of the facts,** against 62% at 32K. It stays far below the full cache at both lengths where it runs.
- **TriAttention's failure does not depend on which train documents it was calibrated on.** A second calibration on six other train-split documents scores 1.2 at 32K, and 29.01 on the 800 LongBench validation records against 29.97 for the first. The train-split result in the main comparison is therefore not an unlucky draw.
- **TriAttention's original calibration finds a third of the facts,** more than the train-split ones, and still 63 to 65 points below the full cache. That calibration is the one the authors' guide warns against, and it is reported for transparency as in the main comparison.

## Finding 5: what long documents cost on a 32 GB GPU

- **The full cache at 64K takes 8.59 GB, and the run peaks at 28.7 GB of 32.** At 128K the cache alone would be about 17 GB on top of a 16 GB model, which does not fit. That is why 64K is the longest length measured.
- **KVzip and RestoreKV take three times as long to the first token:** 22.5 seconds against 7.1 at 32K, and 69 seconds against 22 at 64K. Their scoring pass reads the document again in chunks. It is paid once per document.
- **Without packing, KVzip, RestoreKV and RDKV free no memory.** They mask what they remove and keep the tensors, so the stored cache stays at the full-cache level. SnapKV and TriAttention drop the tokens and store 10%. With 4-bit packing, KVzip and RestoreKV store a measured 0.86 GB at 64K against 8.58 GB. The peak while building the cache stays at 28.7 GB, because the full cache has to exist first.
- **Two methods failed at 64K.** RDKV and TurboQuant 3-bit both stopped on the first 64K document with a CUDA driver error, each on two attempts, TurboQuant once after a container restart. Both need working memory above the full cache: RDKV peaks at 24.4 GB at 32K and 28.6 GB at 48K, and TurboQuant at 24.3 GB at 32K, against 22.5 GB for the full cache. On the lab machine, running into the physical limit crashes the driver instead of raising an out-of-memory error (the serving section saw the same), so memory pressure is the suspected cause. It is not proven: the error does not name memory, and we could not test the runs on a larger GPU.

## Limits

- The documents are synthetic. A planted number appears once, with nothing else in the text pointing to it; real documents repeat what matters, and the many-questions section finds much smaller gaps between methods on real stories and meetings.
- 80 documents per length. The full cache scores 99 on them, so they can show a loss but cannot separate methods that all score near 99. The hybrids were run at one budget (10%), with 4-bit storage only.
- RDKV and TurboQuant have no result at 64K, and the hybrids of SnapKV, TriAttention and RDKV were not run at these lengths.
- ResidualKV ran in its authors' pipeline and the other methods in the shared harness, so its timing is not compared here.
- 128K was not run, because the full cache does not fit on the 32 GB GPU.
