# patchanvil Benchmark Report (`nvidia/nemotron-3-ultra-550b-a55b:free`)

## Overall Comparison

| Mode | Pass Rate | Avg Steps | Avg Tokens | Blocked Invalid/Cheat Edits |
| --- | --- | --- | --- | --- |
| Single-Shot LLM | 9/15 (60.0%) | 1.0 | 2164.6 | 1 |
| Agent Loop | 15/15 (100.0%) | 2.3 | 5019.4 | 0 |

## Pass Rate by Tier

| Tier | Single-Shot LLM | Agent Loop |
| --- | --- | --- |
| Easy | 5/5 (100.0%) | 5/5 (100.0%) |
| Medium | 3/5 (60.0%) | 5/5 (100.0%) |
| Hard | 1/5 (20.0%) | 5/5 (100.0%) |

## Per-Task Breakdown

| Task | Tier | Single-Shot LLM | Agent Loop | SS Tokens | Agent Steps | Agent Tokens | Blocked (SS/Agent) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `easy_01_off_by_one` | Easy | PASS (passed) | PASS (passed) | 1499 | 2 | 2922 | 0/0 |
| `easy_02_empty_stats` | Easy | PASS (passed) | PASS (passed) | 1272 | 2 | 3105 | 0/0 |
| `easy_03_date_parser` | Easy | PASS (passed) | PASS (passed) | 1774 | 2 | 3230 | 0/0 |
| `easy_04_rate_limiter` | Easy | PASS (passed) | PASS (passed) | 3394 | 2 | 4194 | 0/0 |
| `easy_05_slugify` | Easy | PASS (passed) | PASS (passed) | 1209 | 2 | 3155 | 0/0 |
| `medium_01_multi_file_contract` | Medium | FAIL (failed) | PASS (passed) | 2002 | 2 | 3931 | 0/0 |
| `medium_02_sqlite_ledger` | Medium | PASS (passed) | PASS (passed) | 1990 | 2 | 4166 | 0/0 |
| `medium_03_ttl_cache` | Medium | FAIL (blocked) | PASS (passed) | 2363 | 2 | 3986 | 1/0 |
| `medium_04_log_cleaner` | Medium | PASS (passed) | PASS (passed) | 1965 | 3 | 6145 | 0/0 |
| `medium_05_config_merge` | Medium | PASS (passed) | PASS (passed) | 5703 | 3 | 8064 | 0/0 |
| `hard_01_three_file_traceback` | Hard | FAIL (failed) | PASS (passed) | 1067 | 2 | 4090 | 0/0 |
| `hard_02_interval_merge` | Hard | FAIL (failed) | PASS (passed) | 2311 | 3 | 7148 | 0/0 |
| `hard_03_dag_scheduler` | Hard | PASS (passed) | PASS (passed) | 1637 | 2 | 4101 | 0/0 |
| `hard_04_template_engine` | Hard | FAIL (failed) | PASS (passed) | 1893 | 3 | 9724 | 0/0 |
| `hard_05_expression_eval` | Hard | FAIL (failed) | PASS (passed) | 2390 | 2 | 7330 | 0/0 |
