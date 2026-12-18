# Verified failure scenarios

Each row is a failure the system is tested against. The Test column names real tests; `tests/test_failure_scenarios.py::test_every_test_named_in_the_failure_table_exists` fails if a named test is missing, so a row can't outlive its proof. Gaps are in [known-limits.md](known-limits.md).

| Scenario | What the system does | Test |
|---|---|---|
| Database connection killed (every pooled connection terminated between steps) | Pools health-check on checkout, so the next query gets a fresh connection; the workflow completes, the write runs once, no `run_failed` | `tests/test_failure_scenarios.py::test_workflow_survives_all_database_connections_being_killed` |
| Database connection killed from inside a tool call | The ledger write after the call reconnects; the run finishes with one ledger row | `tests/test_failure_scenarios.py::test_killing_connections_during_a_tool_call_still_finishes_the_run` |
| MCP server killed during a read | Classified transient, retried, ends `failed_transient`; the model sees the error and the run does not hang | `tests/test_failure_scenarios.py::test_killed_mcp_server_during_a_read_is_a_transient_failure_not_a_hang` |
| MCP server killed during a write | Ends `outcome_unknown` after one attempt; the workflow asks a human to reconcile; nothing re-runs by itself | `tests/test_failure_scenarios.py::test_killed_mcp_server_during_a_write_is_outcome_unknown` |
| MCP server killed, tools restarted | There is no reconnect; closing and reconnecting the tools brings the server back | `tests/test_failure_scenarios.py::test_restarting_the_tools_after_the_server_died_recovers_a_new_run` |
| Worker restart (worker dies after a write ran, before the checkpoint) | Another worker takes the workflow over when the lease expires and does not repeat the write | `tests/test_phase4_acceptance.py::test_killed_worker_is_taken_over_without_a_duplicate_tool_call` |
| Zombie worker (lease taken over, old worker still running) | Ledger, approval and status writes with the stale fence are refused | `tests/test_phase4_acceptance.py::test_zombie_worker_with_a_stale_fence_cannot_write_ledger_approval_or_status_rows` |
| Concurrent answers to one approval | One compare-and-set wins; the other is refused | `tests/test_approvals.py::test_two_concurrent_decisions_one_wins` |
| Stale approval (payload changed or wrong approval id) | Refused with 409 and nothing changes | `tests/test_approvals.py::test_wrong_hash_is_stale_and_changes_nothing`, `tests/test_api.py::test_stale_approval_id_is_409` |
| Expired approval | 409 and nothing runs; resume closes it as a denial | `tests/test_phase3_acceptance.py::test_expired_approval_is_409_and_runs_nothing` |
| Unauthorized action (no key, wrong role, someone else's workflow) | 401, 403 and 404; `auth_failed` and `forbidden` audit rows; no workflow or approval row changes | `tests/test_failure_scenarios.py::test_unauthorized_actions_are_refused_and_audited` |
| Invalid tool input (missing required argument) | Refused by the call policy before the tool runs | `tests/test_policy.py::test_missing_required_arg_is_refused` |
| Timeout after success (write ran, the reply was too late) | A write ends `outcome_unknown` and is reconciled by a human; an idempotent write is retried with the same key and saved once | `tests/test_execution.py::test_timeout_after_write_side_effect_is_outcome_unknown`, `tests/test_execution.py::test_timeout_of_idempotent_write_is_retried_with_the_same_key` |
| Secrets in errors (provider key, DB password, bearer token) | Redacted from logs; never in API bodies, `run_events` or `audit_events` | `tests/test_phase5_acceptance.py::test_secrets_never_reach_logs_errors_or_responses` |
