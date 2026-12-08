## 4.9 Conclusions, Limitations and Plan for DATA 298B

*Written by: Anees Saheba Guddi*

**Conclusions.**

1. **Combine eviction with low-bit storage.** At the same stored bytes, keeping three times as many tokens at 4 bits beats keeping few tokens at 16 bits for every method tested, and the advantage grows as the budget shrinks: 2 to 3 points at 20%, 4 to 6 at 10% and 12 to 17 at 5% for KVzip and RestoreKV. RestoreKV with 4-bit storage is the strongest configuration in this project. It shows no detected difference from the uncompressed model at 10% of the bytes and loses about one point at 5 to 6%. The same holds on 64,000-token documents, where eviction alone loses 8 to 12 points and the 4-bit hybrid shows no detected loss at 10% of the bytes.
2. **Choose tokens without the question.** Methods that score tokens by how much the model needs them to reproduce the document (KVzip, RestoreKV) produce one cache that serves any later question. Methods that rely on the question or on calibrated statistics lose planted facts almost completely, and a cache compressed for one question loses heavily on the next.
3. **Adapting the budget to the content helps only where a fixed setting loses.** A per-content-type budget recovers 1 to 3 points at about 11% memory and nothing at about 21%. Adding 4-bit storage recovers more at the same memory with one fixed setting.
4. **Removal ratio is not memory.** KVzip, RestoreKV and RDKV, as their libraries run them, mask what they remove and free nothing; without packing, KVzip holds fewer sessions on a GPU than the full cache. With the packed store, the same budget holds about eight times as many sessions.
5. **The cost is time to the first token.** The reconstruction-based methods take about three to five times as long to compress a document as to prefill it. The cost is paid once per document, which suits documents that are asked many questions.

**Limitations.**

- One model and one GPU. Everything is measured on Llama-3.1-8B-Instruct on an RTX 5090.
- The validation split was used for every comparison and for choosing which configurations to report, so its numbers are optimistic for the selected configurations. The test split of 800 records has not been used.
- The review extensions use subsets: 400 records for the hybrid runs, 100 for timing, 50 to 80 documents for the planted-fact tests. Their intervals are wider than those of the 800-record comparison, and differences under 2 to 3 points are not established.
- Sizes are measured from packed buffers for KVzip, RestoreKV, SnapKV, TriAttention and RDKV. For TurboQuant and ResidualKV they are calculated.
- Serving was measured with one question answered at a time. Many users answered at once, and latency under load, were not measured.
- RDKV is our re-implementation, because no official code was available, and TriAttention's timing was measured only with its first calibration.
- The longest documents are 64,000 tokens. RDKV and TurboQuant failed with a CUDA driver error at that length, with memory pressure the suspected cause, and the long documents are synthetic, with planted facts.

**Plan for DATA 298B.**

- Evaluate the selected configurations once on the test split, with and without the 51 records that share a document with validation.
- Run 128,000-token documents, and RDKV and TurboQuant at 64,000, on a GPU with more memory; test the hybrids on long real documents and at budgets below 10%.
- Run the adaptive rule live with RDKV and with the hybrids; so far only RestoreKV has a live adaptive run.
- Measure serving with several sessions answered at the same time, and add paged allocation so that the packed store and the unpacked copies share one memory pool.
- Repeat the central comparison on a second model to see which conclusions carry over.
