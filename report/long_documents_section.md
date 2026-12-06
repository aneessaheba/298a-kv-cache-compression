# Long documents: 32K and 64K tokens

Draft section for the final report. It answers the first half of the fourth review point: the main results stop at 32,000 tokens, so do the methods still work on longer documents? All numbers come from the result files in `members/samruddhi/experiments/04_lab_docker_long_documents/long/results`. The runs were done by Samruddhi on the lab RTX 5090 on Dec 1, and the scores and intervals were recomputed from the raw rows.

## Setup

- **Documents.** A fact is planted in a long document and the model is asked for it. There are four kinds of document: one planted fact (single), several facts with one asked for (multi-key), one key with several values that must all be returned (multi-value), and several facts all asked for (multi-query). 20 documents of each kind, 80 per length.
- **Lengths.** 32,719 and 65,486 tokens. The second is twice the longest prompt in the main results.
- **Methods.** RestoreKV, KVzip, SnapKV, TriAttention and RDKV at compression ratio 0.9, which keeps 10% of the document cache. TriAttention uses the train-split calibration.
- **Scoring.** The share of the planted values found in the answer, averaged over the 80 documents. Intervals are 95%, paired over documents.
- **Timing.** Time to the first answer token includes prefilling the document and compressing it.

## Finding 1: RestoreKV and KVzip hold at 32K and lose 8 to 12 points at 64K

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

No run had an out-of-memory record. RDKV at 64K is missing: it stopped on its first document with a CUDA driver error, and did so again when run on its own.

- **At 32K, RestoreKV and KVzip are level with the full cache at 10% of the document cache.** Both intervals include zero.
- **At 64K both lose, and the loss is real:** 8.1 points for RestoreKV and 11.9 for KVzip, with intervals that exclude zero. The full cache does not lose anything at 64K, so the loss comes from compression and not from the model.
- **RestoreKV is ahead of KVzip at both lengths,** by 3 to 4 points. This matches the main results, where the restore tokens recover part of what eviction removes.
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
- **This points to the budget, not the length, as the limit.** A longer document has more that must survive in the same 10%. The hybrid section shows that 4-bit storage keeps three times as many tokens in the same bytes; it has not been run at these lengths.

## Finding 3: what long documents cost on a 32 GB GPU

- **The full cache at 64K takes 8.59 GB, and the run peaks at 28.7 GB of 32.** At 128K the cache alone would be about 17 GB on top of a 16 GB model, which does not fit. That is why 64K is the longest length measured.
- **KVzip and RestoreKV take three times as long to the first token:** 22.5 seconds against 7.1 at 32K, and 69 seconds against 22 at 64K. Their scoring pass reads the document again in chunks. It is paid once per document.
- **KVzip, RestoreKV and RDKV free no memory in this run.** They mask what they remove and keep the tensors, so the stored cache and the peak stay at the full-cache level. SnapKV and TriAttention drop the tokens and store 10%. The serving section shows that the packed store is what turns the 10% budget into 10% of the bytes.

## Limits

- The documents are synthetic. A planted number appears once, with nothing else in the text pointing to it; real documents repeat what matters, and the many-questions section finds much smaller gaps between methods on real stories and meetings.
- 80 documents per length and one compression ratio.
- The hybrids, TurboQuant and ResidualKV were not run at these lengths. The script for them is in the repository (`harness/sprint/run_long_full.sh`) and has not been run.
- RDKV at 64K has no result. The error was not reported as out of memory, so the cause is not established.
- 128K was not run, because the full cache does not fit on the 32 GB GPU.
