## 4.8 Extensions Requested in Review

The review of our progress report on November 19 raised four points. This section answers each with new experiments. Point four has two parts, so there are five subsections.

| **Review point** | **Question** | **Section** | **Runs by** |
|----|----|----|----|
| 1 | At the same actual bytes, is it better to drop tokens, to store them at lower precision, or both? | 4.8.1 | Manjot Kaur |
| 2 | Do summarization, retrieval, QA and code need different cache strategies? | 4.8.2 | Anees Saheba Guddi |
| 3 | What do the methods cost and save in real serving: memory, time to first token, throughput? | 4.8.3 | Vedant Vilas Vartak |
| 4a | Can one compressed cache answer many questions? | 4.8.4 | Charvee Pragnesh Saraiya |
| 4b | Do the methods hold on longer documents? | 4.8.5 | Samruddhi Chitnis |

Three shared tools were built for these experiments. The **packed cache store** writes the kept keys and values into bit-packed buffers and frees the originals, so the cache size is counted from stored bytes, and it sizes the eviction so that the packed cache lands on a byte budget. The **serving driver** times prefill, time to first token and decoding, and a capacity test adds sessions to the GPU until the next one does not fit. The **many-questions runner** compresses a document once and answers a list of questions from that cache. The analysis and text of the five subsections are by Anees Saheba Guddi, and every number in them was recomputed from the raw result files of the owner's runs.
