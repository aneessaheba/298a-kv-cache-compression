-- Example queries for the Team 6 warehouse (Snowflake, database TEAM6, schema LONGBENCH).

-- 1. Rows at each pipeline stage.
SELECT 'raw' AS stage, COUNT(*) AS n FROM RAW_RECORDS
UNION ALL SELECT 'clean', COUNT(*) FROM CLEAN_RECORDS
UNION ALL SELECT split, COUNT(*) FROM SPLITS GROUP BY split
ORDER BY n DESC;

-- 2. Score of every run: the mean over the 16 tasks of the per-task mean, times 100.
SELECT source_file, method, compression_ratio, COUNT(DISTINCT task) AS tasks,
       ROUND(100 * AVG(task_score), 2) AS macro_score
FROM (SELECT source_file, method, compression_ratio, task, AVG(score) AS task_score
      FROM RUNS GROUP BY source_file, method, compression_ratio, task)
GROUP BY source_file, method, compression_ratio
ORDER BY macro_score DESC;

-- 3. The validation records of one task, with prompt length, as the harness would read them.
SELECT p.record_id, p.task, p.prompt_tokens_after, p.truncated, LENGTH(p.prompt) AS prompt_chars
FROM PROCESSED_RECORDS p JOIN SPLITS s ON s.record_id = p.record_id
WHERE s.split = 'validation' AND p.task = 'narrativeqa'
ORDER BY p.load_order;

-- 4. The validation checks of the last pipeline run.
SELECT stage, status, COUNT(*) AS checks FROM PIPELINE_LOG GROUP BY stage, status ORDER BY stage;
