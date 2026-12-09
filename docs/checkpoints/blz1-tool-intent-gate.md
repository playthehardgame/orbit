# blz-1 Q4_K_M tool-intent live gate (2026-12-09)

Profile `orbit-blz1-native-v1`, registry id `blz-1-q4-k-m`, GGUF sha256
`a7ae2f2c0913ec80bd7c73b6e73558d51ad93de7b8013e3f12250d02e8e16d2c`.
Harness: `scripts/orbit_qualify_tool_intent.py` (live mode, 24-case corpus
`tool-intent-v1.json`), repository revision `b727a9d`, dedicated idle server, 8 threads,
WSL2, greedy sampling, thinking off. Single run, no repeats.

## Result: FAIL, 12/24

`false_execution 0`, `wrong_tool 0`, `missed_execution 1`, `invalid_route_protocol 12`,
`retry 0`, 24 model calls.

- **TOOL-expected cases: 11 of 12 pass** (`exec_shell_full_command`, `write_artifact`,
  `system_info`, `list_directory`, `fetch_url`). The one miss is `mixed_code`.
- **CHAT-expected cases: 1 of 12 pass** (`explain_code` returned `{"route":"CHAT"}`). In the
  other 11 the model answers the question directly in the ROUTE phase instead of emitting
  `{"route":"CHAT"}` (e.g. `chat` "What is the capital of France?" -> `Paris`;
  `explain_concept` -> `La ...`), which the harness records as `invalid_route_protocol` /
  `CHAT_BOUNDARY`. The harness does not count a fallback to CHAT after an invalid ROUTE as
  qualified CHAT. `mixed_code` (TOOL expected) also had an invalid route and counts as the one
  missed execution, which makes the 12 invalid routes.
- The failure mode is safe in the sense that no tool was ever proposed wrongly
  (`false_execution 0`, `wrong_tool 0`); it is a route-format failure, not an unsafe action.

Not established: whether a different ROUTE prompt, thinking on, or another sampling would fix
the direct-answer behaviour. Nothing was tuned. The model is a refusal-reduced security
fine-tune; no claim is made about why it answers directly.

## Timing (single run, indicative)

Each case sent a ~1070-token ROUTE prompt with no cache reuse (the harness resets the server
per case): prefill ~7.2 tok/s, ~125-165 s per case, ~1 h total. Decode 2.5 tok/s.

## Deviation from the documented procedure

The harness aborts a case at the first tool handoff, but on this slow model the server keeps
finishing the generation for minutes, and the strict `in_flight is False` check between cases
failed ("qualification server must be idle") on the first attempt. The run was repeated through
an external wrapper that polls `/props` until `in_flight` is false before each case and changes
nothing else (no prompt, sampling or routing change; the repository harness is unmodified).
The wrapper reported waits of ~5 s in 6 cases.

## Scope

This does not enable or promote the model. blz-1 stays a verified-identity profile with
MTP, route prefix reuse and multimodal off.
