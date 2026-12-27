# patchanvil Benchmark Report (`Qwen3.5-4B-Q4_K_M`)

## Overall Comparison

| Mode | Pass Rate | Avg Steps | Avg Tokens | Blocked Invalid/Cheat Edits |
| --- | --- | --- | --- | --- |
| Single-Shot LLM | 5/15 (33.3%) | 1.0 | 1202.1 | 0 |
| Agent Loop | 13/15 (86.7%) | 2.5 | 6215.3 | 0 |

## Pass Rate by Tier

| Tier | Single-Shot LLM | Agent Loop |
| --- | --- | --- |
| Easy | 4/5 (80.0%) | 5/5 (100.0%) |
| Medium | 0/5 (0.0%) | 4/5 (80.0%) |
| Hard | 1/5 (20.0%) | 4/5 (80.0%) |

## Per-Task Breakdown

| Task | Tier | Single-Shot LLM | Agent Loop | SS Tokens | Agent Steps | Agent Tokens | Blocked (SS/Agent) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `easy_01_off_by_one` | Easy | PASS (passed) | PASS (passed) | 1231 | 2 | 3078 | 0/0 |
| `easy_02_empty_stats` | Easy | PASS (passed) | PASS (passed) | 1389 | 2 | 3133 | 0/0 |
| `easy_03_date_parser` | Easy | PASS (passed) | PASS (passed) | 1659 | 2 | 4267 | 0/0 |
| `easy_04_rate_limiter` | Easy | FAIL (llm_error) | PASS (passed) | 0 | 2 | 5994 | 0/0 |
| `easy_05_slugify` | Easy | PASS (passed) | PASS (passed) | 1397 | 2 | 3057 | 0/0 |
| `medium_01_multi_file_contract` | Medium | FAIL (failed) | PASS (passed) | 1318 | 3 | 5347 | 0/0 |
| `medium_02_sqlite_ledger` | Medium | FAIL (failed) | PASS (passed) | 2029 | 2 | 4428 | 0/0 |
| `medium_03_ttl_cache` | Medium | FAIL (failed) | PASS (passed) | 1469 | 2 | 4184 | 0/0 |
| `medium_04_log_cleaner` | Medium | FAIL (failed) | PASS (passed) | 2102 | 4 | 7530 | 0/0 |
| `medium_05_config_merge` | Medium | FAIL (failed) | FAIL (llm_error) | 2129 | 0 | 0 | 0/0 |
| `hard_01_three_file_traceback` | Hard | FAIL (failed) | PASS (passed) | 1478 | 3 | 5838 | 0/0 |
| `hard_02_interval_merge` | Hard | FAIL (llm_error) | PASS (passed) | 0 | 5 | 14832 | 0/0 |
| `hard_03_dag_scheduler` | Hard | PASS (passed) | PASS (passed) | 1831 | 3 | 5694 | 0/0 |
| `hard_04_template_engine` | Hard | FAIL (llm_error) | PASS (passed) | 0 | 6 | 25847 | 0/0 |
| `hard_05_expression_eval` | Hard | FAIL (llm_error) | FAIL (llm_error) | 0 | 0 | 0 | 0/0 |
