# patchanvil Benchmark Report (`gemini-3.5-flash-lite`)

## Overall Comparison

| Mode | Pass Rate | Avg Steps | Avg Tokens | Blocked Invalid/Cheat Edits |
| --- | --- | --- | --- | --- |
| Single-Shot LLM | 9/15 (60.0%) | 1.0 | 1100.5 | 0 |
| Agent Loop | 12/15 (80.0%) | 4.3 | 8405.9 | 0 |

## Pass Rate by Tier

| Tier | Single-Shot LLM | Agent Loop |
| --- | --- | --- |
| Easy | 5/5 (100.0%) | 4/5 (80.0%) |
| Medium | 3/5 (60.0%) | 4/5 (80.0%) |
| Hard | 1/5 (20.0%) | 4/5 (80.0%) |

## Per-Task Breakdown

| Task | Tier | Single-Shot LLM | Agent Loop | SS Tokens | Agent Steps | Agent Tokens | Blocked (SS/Agent) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `easy_01_off_by_one` | Easy | PASS (passed) | PASS (passed) | 737 | 3 | 3386 | 0/0 |
| `easy_02_empty_stats` | Easy | PASS (passed) | FAIL (llm_error) | 848 | 0 | 0 | 0/0 |
| `easy_03_date_parser` | Easy | PASS (passed) | PASS (passed) | 980 | 3 | 3970 | 0/0 |
| `easy_04_rate_limiter` | Easy | PASS (passed) | PASS (passed) | 1027 | 3 | 3948 | 0/0 |
| `easy_05_slugify` | Easy | PASS (passed) | PASS (passed) | 722 | 3 | 3182 | 0/0 |
| `medium_01_multi_file_contract` | Medium | FAIL (failed) | PASS (passed) | 1073 | 6 | 9094 | 0/0 |
| `medium_02_sqlite_ledger` | Medium | PASS (passed) | PASS (passed) | 1416 | 3 | 4763 | 0/0 |
| `medium_03_ttl_cache` | Medium | PASS (passed) | FAIL (budget_exhausted) | 1187 | 8 | 20180 | 0/0 |
| `medium_04_log_cleaner` | Medium | PASS (passed) | PASS (passed) | 1062 | 4 | 6260 | 0/0 |
| `medium_05_config_merge` | Medium | FAIL (failed) | PASS (passed) | 1437 | 3 | 5012 | 0/0 |
| `hard_01_three_file_traceback` | Hard | FAIL (failed) | PASS (passed) | 1001 | 5 | 7117 | 0/0 |
| `hard_02_interval_merge` | Hard | FAIL (failed) | PASS (passed) | 1425 | 6 | 14921 | 0/0 |
| `hard_03_dag_scheduler` | Hard | PASS (passed) | PASS (passed) | 1173 | 4 | 6429 | 0/0 |
| `hard_04_template_engine` | Hard | FAIL (failed) | PASS (passed) | 1066 | 6 | 12800 | 0/0 |
| `hard_05_expression_eval` | Hard | FAIL (failed) | FAIL (budget_exhausted) | 1354 | 8 | 25026 | 0/0 |
