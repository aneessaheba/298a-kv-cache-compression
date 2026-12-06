# Team 6 pipeline monitoring report

Built 2026-12-06T01:50:27+00:00 from 108 result files.

## Stage counts

| Stage | Rows |
|---|---|
| Raw | 3,750 |
| Cleaned / transformed | 3,731 |
| Train / calibration | 2,131 |
| Validation | 800 |
| Test | 800 |

## Runs

| Run file | Records | OOM | Macro score | Mean KV cache (GB) |
|---|---|---|---|---|
| members/vedant/results/sem1/adaptive/longbench/Llama-3.1-8B-Instruct_turboquant_adaptive_0.0.jsonl | 800 | 0 | 44.57 | 0.288 |
| members/vedant/results/sem1/fixed/Llama-3.1-8B-Instruct_turboquant_2.5bit_0.0.jsonl | 800 | 0 | 39.89 | 0.262 |
| members/vedant/results/sem1/fixed/Llama-3.1-8B-Instruct_turboquant_2bit_0.0.jsonl | 800 | 0 | 14.94 | 0.204 |
| members/vedant/results/sem1/fixed/Llama-3.1-8B-Instruct_turboquant_3.5bit_0.0.jsonl | 800 | 0 | 47.25 | 0.346 |
| members/vedant/results/sem1/fixed/Llama-3.1-8B-Instruct_turboquant_3bit_0.0.jsonl | 800 | 0 | 44.48 | 0.288 |
| members/vedant/results/sem1/fixed/Llama-3.1-8B-Instruct_turboquant_4bit_0.0.jsonl | 800 | 0 | 47.67 | 0.372 |
| members/vedant/results/sem1/fixed/Llama-3.1-8B-Instruct_turboquant_mse_2.5bit_0.0.jsonl | 800 | 0 | 46.44 | 0.251 |
| members/vedant/results/sem1/fixed/Llama-3.1-8B-Instruct_turboquant_mse_3.5bit_0.0.jsonl | 800 | 0 | 47.84 | 0.335 |
| members/vedant/results/sem1/fixed/Llama-3.1-8B-Instruct_turboquant_mse_3bit_0.0.jsonl | 800 | 0 | 47.90 | 0.283 |
| members/vedant/results/sem1/fixed/Llama-3.1-8B-Instruct_turboquant_mse_4bit_0.0.jsonl | 800 | 0 | 47.57 | 0.366 |
| results/hybrid/longbench/Llama-3.1-8B-Instruct_kvzip_budget0.05_pack16.jsonl | 400 | 0 | 28.28 | 0.089 |
| results/hybrid/longbench/Llama-3.1-8B-Instruct_kvzip_budget0.05_pack2.jsonl | 400 | 0 | 46.09 | 0.089 |
| results/hybrid/longbench/Llama-3.1-8B-Instruct_kvzip_budget0.05_pack4.jsonl | 400 | 0 | 45.59 | 0.089 |
| results/hybrid/longbench/Llama-3.1-8B-Instruct_kvzip_budget0.1_pack16.jsonl | 400 | 0 | 43.53 | 0.157 |
| results/hybrid/longbench/Llama-3.1-8B-Instruct_kvzip_budget0.1_pack2.jsonl | 400 | 0 | 45.85 | 0.157 |
| results/hybrid/longbench/Llama-3.1-8B-Instruct_kvzip_budget0.1_pack4.jsonl | 400 | 0 | 50.00 | 0.157 |
| results/hybrid/longbench/Llama-3.1-8B-Instruct_kvzip_budget0.2_pack16.jsonl | 400 | 0 | 46.86 | 0.292 |
| results/hybrid/longbench/Llama-3.1-8B-Instruct_kvzip_budget0.2_pack2.jsonl | 400 | 0 | 46.93 | 0.275 |
| results/hybrid/longbench/Llama-3.1-8B-Instruct_kvzip_budget0.2_pack4.jsonl | 400 | 0 | 49.61 | 0.292 |
| results/hybrid/longbench/Llama-3.1-8B-Instruct_none_0.0_pack2.jsonl | 400 | 0 | 46.93 | 0.275 |
| results/hybrid/longbench/Llama-3.1-8B-Instruct_none_0.0_pack4.jsonl | 400 | 0 | 48.61 | 0.444 |
| results/hybrid/longbench/Llama-3.1-8B-Instruct_rdkv_0.9_bits0-16_packed.jsonl | 400 | 0 | 35.90 | 0.156 |
| results/hybrid/longbench/Llama-3.1-8B-Instruct_rdkv_0.9_packed.jsonl | 400 | 0 | 43.00 | 0.156 |
| results/hybrid/longbench/Llama-3.1-8B-Instruct_restorekv_budget0.05_pack16.jsonl | 400 | 0 | 35.66 | 0.089 |
| results/hybrid/longbench/Llama-3.1-8B-Instruct_restorekv_budget0.05_pack2.jsonl | 400 | 0 | 46.69 | 0.089 |
| results/hybrid/longbench/Llama-3.1-8B-Instruct_restorekv_budget0.05_pack4.jsonl | 400 | 0 | 47.32 | 0.089 |
| results/hybrid/longbench/Llama-3.1-8B-Instruct_restorekv_budget0.1_pack16.jsonl | 400 | 0 | 44.57 | 0.157 |
| results/hybrid/longbench/Llama-3.1-8B-Instruct_restorekv_budget0.1_pack2.jsonl | 400 | 0 | 47.25 | 0.157 |
| results/hybrid/longbench/Llama-3.1-8B-Instruct_restorekv_budget0.1_pack4.jsonl | 400 | 0 | 48.74 | 0.157 |
| results/hybrid/longbench/Llama-3.1-8B-Instruct_restorekv_budget0.2_pack16.jsonl | 400 | 0 | 48.14 | 0.292 |
| results/hybrid/longbench/Llama-3.1-8B-Instruct_restorekv_budget0.2_pack2.jsonl | 400 | 0 | 46.93 | 0.275 |
| results/hybrid/longbench/Llama-3.1-8B-Instruct_restorekv_budget0.2_pack4.jsonl | 400 | 0 | 50.32 | 0.292 |
| results/hybrid/longbench/Llama-3.1-8B-Instruct_snapkv_budget0.1_pack16.jsonl | 400 | 0 | 34.69 | 0.156 |
| results/hybrid/longbench/Llama-3.1-8B-Instruct_snapkv_budget0.1_pack2.jsonl | 400 | 0 | 43.81 | 0.156 |
| results/hybrid/longbench/Llama-3.1-8B-Instruct_snapkv_budget0.1_pack4.jsonl | 400 | 0 | 41.90 | 0.156 |
| results/hybrid/longbench/Llama-3.1-8B-Instruct_triattention_budget0.1_pack16.jsonl | 400 | 0 | 34.98 | 0.156 |
| results/hybrid/longbench/Llama-3.1-8B-Instruct_triattention_budget0.1_pack2.jsonl | 400 | 0 | 41.87 | 0.156 |
| results/hybrid/longbench/Llama-3.1-8B-Instruct_triattention_budget0.1_pack4.jsonl | 400 | 0 | 42.30 | 0.156 |
| results/hybrid/longbench_tri_recal/Llama-3.1-8B-Instruct_triattention_budget0.1_pack16.jsonl | 400 | 0 | 31.68 | 0.156 |
| results/hybrid/longbench_tri_recal/Llama-3.1-8B-Instruct_triattention_budget0.1_pack2.jsonl | 400 | 0 | 41.61 | 0.156 |
| results/hybrid/longbench_tri_recal/Llama-3.1-8B-Instruct_triattention_budget0.1_pack4.jsonl | 400 | 0 | 39.91 | 0.156 |
| results/longbench/Llama-3.1-8B-Instruct_none_0.0.jsonl | 800 | 0 | 47.72 | 1.357 |
| results/rdkv/longbench/Llama-3.1-8B-Instruct_rdkv_0.75.jsonl | 800 | 0 | 47.16 | 0.355 |
| results/rdkv/longbench/Llama-3.1-8B-Instruct_rdkv_0.8.jsonl | 800 | 0 | 46.92 | 0.288 |
| results/rdkv/longbench/Llama-3.1-8B-Instruct_rdkv_0.9.jsonl | 800 | 0 | 42.58 | 0.154 |
| results/rdkv/longbench/Llama-3.1-8B-Instruct_rdkv_0.95.jsonl | 800 | 0 | 38.03 | 0.087 |
| results/residualkv/longbench/Llama-3.1-8B-Instruct_residualkv_0.75.jsonl | 800 | 0 | 47.83 | 0.402 |
| results/residualkv/longbench/Llama-3.1-8B-Instruct_residualkv_0.8.jsonl | 800 | 0 | 47.85 | 0.402 |
| results/residualkv/longbench/Llama-3.1-8B-Instruct_residualkv_0.9.jsonl | 800 | 0 | 47.59 | 0.401 |
| results/residualkv/longbench/Llama-3.1-8B-Instruct_residualkv_0.95.jsonl | 800 | 0 | 47.38 | 0.401 |
| results/restorekv/adaptive/Llama-3.1-8B-Instruct_restorekv_adaptive0.9.jsonl | 800 | 0 | 44.93 | 0.152 |
| results/restorekv/longbench/Llama-3.1-8B-Instruct_kvzip_0.75.jsonl | 800 | 0 | 47.43 | 0.355 |
| results/restorekv/longbench/Llama-3.1-8B-Instruct_kvzip_0.8.jsonl | 800 | 0 | 46.00 | 0.288 |
| results/restorekv/longbench/Llama-3.1-8B-Instruct_kvzip_0.9.jsonl | 800 | 0 | 41.61 | 0.154 |
| results/restorekv/longbench/Llama-3.1-8B-Instruct_kvzip_0.95.jsonl | 800 | 0 | 28.32 | 0.087 |
| results/restorekv/longbench/Llama-3.1-8B-Instruct_restorekv_0.75.jsonl | 800 | 0 | 47.31 | 0.355 |
| results/restorekv/longbench/Llama-3.1-8B-Instruct_restorekv_0.8.jsonl | 800 | 0 | 47.63 | 0.288 |
| results/restorekv/longbench/Llama-3.1-8B-Instruct_restorekv_0.9.jsonl | 800 | 0 | 43.29 | 0.154 |
| results/restorekv/longbench/Llama-3.1-8B-Instruct_restorekv_0.95.jsonl | 800 | 0 | 36.13 | 0.087 |
| results/restorekv/longbench/Llama-3.1-8B-Instruct_restorekv_2bit_0.9.jsonl | 800 | 0 | 44.70 | 0.154 |
| results/restorekv/longbench/Llama-3.1-8B-Instruct_restorekv_2bit_0.95.jsonl | 800 | 0 | 45.01 | 0.087 |
| results/restorekv/longbench/Llama-3.1-8B-Instruct_restorekv_4bit_0.9.jsonl | 800 | 0 | 47.34 | 0.154 |
| results/restorekv/longbench/Llama-3.1-8B-Instruct_restorekv_4bit_0.95.jsonl | 800 | 0 | 46.63 | 0.087 |
| results/restorekv/longbench/Llama-3.1-8B-Instruct_snapkv_0.75.jsonl | 800 | 0 | 39.40 | 0.355 |
| results/restorekv/longbench/Llama-3.1-8B-Instruct_snapkv_0.8.jsonl | 800 | 0 | 38.42 | 0.288 |
| results/restorekv/longbench/Llama-3.1-8B-Instruct_snapkv_0.9.jsonl | 800 | 0 | 32.64 | 0.154 |
| results/restorekv/longbench/Llama-3.1-8B-Instruct_snapkv_0.95.jsonl | 800 | 0 | 27.24 | 0.087 |
| results/restorekv/train_sample/Llama-3.1-8B-Instruct_restorekv_0.75.jsonl | 300 | 0 | 49.83 | 0.367 |
| results/restorekv/train_sample/Llama-3.1-8B-Instruct_restorekv_0.8.jsonl | 300 | 0 | 49.58 | 0.298 |
| results/restorekv/train_sample/Llama-3.1-8B-Instruct_restorekv_0.9.jsonl | 300 | 0 | 44.76 | 0.160 |
| results/restorekv/train_sample/Llama-3.1-8B-Instruct_restorekv_0.95.jsonl | 300 | 0 | 36.93 | 0.090 |
| results/triattention/longbench/Llama-3.1-8B-Instruct_triattention_0.75.jsonl | 800 | 0 | 38.74 | 0.355 |
| results/triattention/longbench/Llama-3.1-8B-Instruct_triattention_0.8.jsonl | 800 | 0 | 37.79 | 0.288 |
| results/triattention/longbench/Llama-3.1-8B-Instruct_triattention_0.9.jsonl | 800 | 0 | 33.10 | 0.154 |
| results/triattention/longbench/Llama-3.1-8B-Instruct_triattention_0.95.jsonl | 800 | 0 | 31.41 | 0.087 |
| results/triattention/longbench_trainsplit_calibration/Llama-3.1-8B-Instruct_triattention_0.75.jsonl | 800 | 0 | 35.69 | 0.355 |
| results/triattention/longbench_trainsplit_calibration/Llama-3.1-8B-Instruct_triattention_0.8.jsonl | 800 | 0 | 34.53 | 0.288 |
| results/triattention/longbench_trainsplit_calibration/Llama-3.1-8B-Instruct_triattention_0.9.jsonl | 800 | 0 | 29.97 | 0.154 |
| results/triattention/longbench_trainsplit_calibration/Llama-3.1-8B-Instruct_triattention_0.95.jsonl | 800 | 0 | 27.40 | 0.087 |

## Checks: 94 passed, 0 failed

| Stage | Check | Expected | Observed | Status |
|---|---|---|---|---|
| ingestion | raw record count | 3750 | 3750 | PASS |
| ingestion | unique raw IDs | 3750 | 3750 | PASS |
| cleaning | clean record count | 3731 | 3731 | PASS |
| cleaning | rows removed by cleaning | 19 | 19 | PASS |
| cleaning | clean IDs all come from raw | 0 | 0 | PASS |
| transformation | prompts over the 32,000-token cap | 0 | 0 | PASS |
| transformation | truncated prompts | 88 | 88 | PASS |
| preparation | record IDs in more than one split | 0 | 0 | PASS |
| preparation | train rows | 2131 | 2131 | PASS |
| preparation | validation rows | 800 | 800 | PASS |
| preparation | test rows | 800 | 800 | PASS |
| preparation | split IDs missing from clean data | 0 | 0 | PASS |
| preparation | records per task in validation | 50 x 16 | 50 x 16 | PASS |
| preparation | records per task in test | 50 x 16 | 50 x 16 | PASS |
| preparation | test records sharing a document with validation (disclosed list) | 51 | 51 | PASS |
| results | members/vedant/results/sem1/adaptive/longbench/Llama-3.1-8B-Instruct_turboquant_adaptive_0.0.jsonl: records outside validation | 0 | 0 | PASS |
| results | members/vedant/results/sem1/fixed/Llama-3.1-8B-Instruct_turboquant_2.5bit_0.0.jsonl: records outside validation | 0 | 0 | PASS |
| results | members/vedant/results/sem1/fixed/Llama-3.1-8B-Instruct_turboquant_2bit_0.0.jsonl: records outside validation | 0 | 0 | PASS |
| results | members/vedant/results/sem1/fixed/Llama-3.1-8B-Instruct_turboquant_3.5bit_0.0.jsonl: records outside validation | 0 | 0 | PASS |
| results | members/vedant/results/sem1/fixed/Llama-3.1-8B-Instruct_turboquant_3bit_0.0.jsonl: records outside validation | 0 | 0 | PASS |
| results | members/vedant/results/sem1/fixed/Llama-3.1-8B-Instruct_turboquant_4bit_0.0.jsonl: records outside validation | 0 | 0 | PASS |
| results | members/vedant/results/sem1/fixed/Llama-3.1-8B-Instruct_turboquant_mse_2.5bit_0.0.jsonl: records outside validation | 0 | 0 | PASS |
| results | members/vedant/results/sem1/fixed/Llama-3.1-8B-Instruct_turboquant_mse_3.5bit_0.0.jsonl: records outside validation | 0 | 0 | PASS |
| results | members/vedant/results/sem1/fixed/Llama-3.1-8B-Instruct_turboquant_mse_3bit_0.0.jsonl: records outside validation | 0 | 0 | PASS |
| results | members/vedant/results/sem1/fixed/Llama-3.1-8B-Instruct_turboquant_mse_4bit_0.0.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/hybrid/longbench/Llama-3.1-8B-Instruct_kvzip_budget0.05_pack16.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/hybrid/longbench/Llama-3.1-8B-Instruct_kvzip_budget0.05_pack2.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/hybrid/longbench/Llama-3.1-8B-Instruct_kvzip_budget0.05_pack4.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/hybrid/longbench/Llama-3.1-8B-Instruct_kvzip_budget0.1_pack16.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/hybrid/longbench/Llama-3.1-8B-Instruct_kvzip_budget0.1_pack2.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/hybrid/longbench/Llama-3.1-8B-Instruct_kvzip_budget0.1_pack4.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/hybrid/longbench/Llama-3.1-8B-Instruct_kvzip_budget0.2_pack16.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/hybrid/longbench/Llama-3.1-8B-Instruct_kvzip_budget0.2_pack2.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/hybrid/longbench/Llama-3.1-8B-Instruct_kvzip_budget0.2_pack4.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/hybrid/longbench/Llama-3.1-8B-Instruct_none_0.0_pack2.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/hybrid/longbench/Llama-3.1-8B-Instruct_none_0.0_pack4.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/hybrid/longbench/Llama-3.1-8B-Instruct_rdkv_0.9_bits0-16_packed.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/hybrid/longbench/Llama-3.1-8B-Instruct_rdkv_0.9_packed.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/hybrid/longbench/Llama-3.1-8B-Instruct_restorekv_budget0.05_pack16.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/hybrid/longbench/Llama-3.1-8B-Instruct_restorekv_budget0.05_pack2.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/hybrid/longbench/Llama-3.1-8B-Instruct_restorekv_budget0.05_pack4.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/hybrid/longbench/Llama-3.1-8B-Instruct_restorekv_budget0.1_pack16.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/hybrid/longbench/Llama-3.1-8B-Instruct_restorekv_budget0.1_pack2.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/hybrid/longbench/Llama-3.1-8B-Instruct_restorekv_budget0.1_pack4.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/hybrid/longbench/Llama-3.1-8B-Instruct_restorekv_budget0.2_pack16.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/hybrid/longbench/Llama-3.1-8B-Instruct_restorekv_budget0.2_pack2.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/hybrid/longbench/Llama-3.1-8B-Instruct_restorekv_budget0.2_pack4.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/hybrid/longbench/Llama-3.1-8B-Instruct_snapkv_budget0.1_pack16.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/hybrid/longbench/Llama-3.1-8B-Instruct_snapkv_budget0.1_pack2.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/hybrid/longbench/Llama-3.1-8B-Instruct_snapkv_budget0.1_pack4.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/hybrid/longbench/Llama-3.1-8B-Instruct_triattention_budget0.1_pack16.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/hybrid/longbench/Llama-3.1-8B-Instruct_triattention_budget0.1_pack2.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/hybrid/longbench/Llama-3.1-8B-Instruct_triattention_budget0.1_pack4.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/hybrid/longbench_tri_recal/Llama-3.1-8B-Instruct_triattention_budget0.1_pack16.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/hybrid/longbench_tri_recal/Llama-3.1-8B-Instruct_triattention_budget0.1_pack2.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/hybrid/longbench_tri_recal/Llama-3.1-8B-Instruct_triattention_budget0.1_pack4.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/longbench/Llama-3.1-8B-Instruct_none_0.0.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/rdkv/longbench/Llama-3.1-8B-Instruct_rdkv_0.75.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/rdkv/longbench/Llama-3.1-8B-Instruct_rdkv_0.8.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/rdkv/longbench/Llama-3.1-8B-Instruct_rdkv_0.9.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/rdkv/longbench/Llama-3.1-8B-Instruct_rdkv_0.95.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/residualkv/longbench/Llama-3.1-8B-Instruct_residualkv_0.75.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/residualkv/longbench/Llama-3.1-8B-Instruct_residualkv_0.8.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/residualkv/longbench/Llama-3.1-8B-Instruct_residualkv_0.9.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/residualkv/longbench/Llama-3.1-8B-Instruct_residualkv_0.95.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/restorekv/adaptive/Llama-3.1-8B-Instruct_restorekv_adaptive0.9.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/restorekv/longbench/Llama-3.1-8B-Instruct_kvzip_0.75.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/restorekv/longbench/Llama-3.1-8B-Instruct_kvzip_0.8.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/restorekv/longbench/Llama-3.1-8B-Instruct_kvzip_0.9.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/restorekv/longbench/Llama-3.1-8B-Instruct_kvzip_0.95.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/restorekv/longbench/Llama-3.1-8B-Instruct_restorekv_0.75.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/restorekv/longbench/Llama-3.1-8B-Instruct_restorekv_0.8.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/restorekv/longbench/Llama-3.1-8B-Instruct_restorekv_0.9.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/restorekv/longbench/Llama-3.1-8B-Instruct_restorekv_0.95.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/restorekv/longbench/Llama-3.1-8B-Instruct_restorekv_2bit_0.9.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/restorekv/longbench/Llama-3.1-8B-Instruct_restorekv_2bit_0.95.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/restorekv/longbench/Llama-3.1-8B-Instruct_restorekv_4bit_0.9.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/restorekv/longbench/Llama-3.1-8B-Instruct_restorekv_4bit_0.95.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/restorekv/longbench/Llama-3.1-8B-Instruct_snapkv_0.75.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/restorekv/longbench/Llama-3.1-8B-Instruct_snapkv_0.8.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/restorekv/longbench/Llama-3.1-8B-Instruct_snapkv_0.9.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/restorekv/longbench/Llama-3.1-8B-Instruct_snapkv_0.95.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/restorekv/train_sample/Llama-3.1-8B-Instruct_restorekv_0.75.jsonl: records outside train | 0 | 0 | PASS |
| results | results/restorekv/train_sample/Llama-3.1-8B-Instruct_restorekv_0.8.jsonl: records outside train | 0 | 0 | PASS |
| results | results/restorekv/train_sample/Llama-3.1-8B-Instruct_restorekv_0.9.jsonl: records outside train | 0 | 0 | PASS |
| results | results/restorekv/train_sample/Llama-3.1-8B-Instruct_restorekv_0.95.jsonl: records outside train | 0 | 0 | PASS |
| results | results/triattention/longbench/Llama-3.1-8B-Instruct_triattention_0.75.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/triattention/longbench/Llama-3.1-8B-Instruct_triattention_0.8.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/triattention/longbench/Llama-3.1-8B-Instruct_triattention_0.9.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/triattention/longbench/Llama-3.1-8B-Instruct_triattention_0.95.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/triattention/longbench_trainsplit_calibration/Llama-3.1-8B-Instruct_triattention_0.75.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/triattention/longbench_trainsplit_calibration/Llama-3.1-8B-Instruct_triattention_0.8.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/triattention/longbench_trainsplit_calibration/Llama-3.1-8B-Instruct_triattention_0.9.jsonl: records outside validation | 0 | 0 | PASS |
| results | results/triattention/longbench_trainsplit_calibration/Llama-3.1-8B-Instruct_triattention_0.95.jsonl: records outside validation | 0 | 0 | PASS |
