# patchanvil Benchmark Report (`gemini-3.5-flash-lite`)

## Overall Comparison

| Mode | Pass Rate | Avg Steps | Avg Tokens | Blocked Invalid/Cheat Edits |
| --- | --- | --- | --- | --- |
| Single-Shot LLM | 8/15 (53.3%) | 1.0 | 1079.0 | 0 |
| Agent Loop | 15/15 (100.0%) | 4.3 | 7460.8 | 0 |

## Pass Rate by Tier

| Tier | Single-Shot LLM | Agent Loop |
| --- | --- | --- |
| Easy | 5/5 (100.0%) | 5/5 (100.0%) |
| Medium | 2/5 (40.0%) | 5/5 (100.0%) |
| Hard | 1/5 (20.0%) | 5/5 (100.0%) |

## Per-Task Breakdown

| Task | Tier | Single-Shot LLM | Agent Loop | SS Tokens | Agent Steps | Agent Tokens | Blocked (SS/Agent) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `easy_01_off_by_one` | Easy | PASS (passed) | PASS (passed) | 719 | 3 | 3426 | 0/0 |
| `easy_02_empty_stats` | Easy | PASS (passed) | PASS (passed) | 848 | 3 | 3431 | 0/0 |
| `easy_03_date_parser` | Easy | PASS (passed) | PASS (passed) | 980 | 3 | 4050 | 0/0 |
| `easy_04_rate_limiter` | Easy | PASS (passed) | PASS (passed) | 1027 | 3 | 3838 | 0/0 |
| `easy_05_slugify` | Easy | PASS (passed) | PASS (passed) | 721 | 3 | 3252 | 0/0 |
| `medium_01_multi_file_contract` | Medium | FAIL (failed) | PASS (passed) | 1074 | 4 | 5557 | 0/0 |
| `medium_02_sqlite_ledger` | Medium | PASS (passed) | PASS (passed) | 1415 | 3 | 4764 | 0/0 |
| `medium_03_ttl_cache` | Medium | FAIL (failed) | PASS (passed) | 1011 | 4 | 6769 | 0/0 |
| `medium_04_log_cleaner` | Medium | FAIL (failed) | PASS (passed) | 850 | 7 | 12842 | 0/0 |
| `medium_05_config_merge` | Medium | PASS (passed) | PASS (passed) | 1457 | 3 | 5012 | 0/0 |
| `hard_01_three_file_traceback` | Hard | FAIL (failed) | PASS (passed) | 946 | 6 | 8303 | 0/0 |
| `hard_02_interval_merge` | Hard | FAIL (failed) | PASS (passed) | 1425 | 6 | 14581 | 0/0 |
| `hard_03_dag_scheduler` | Hard | PASS (passed) | PASS (passed) | 1173 | 3 | 4337 | 0/0 |
| `hard_04_template_engine` | Hard | FAIL (failed) | PASS (passed) | 1185 | 8 | 20492 | 0/0 |
| `hard_05_expression_eval` | Hard | FAIL (failed) | PASS (passed) | 1354 | 6 | 11258 | 0/0 |
