# PD colocation patch audit: 0.26 to 0.30

Source baseline: Ascend `fb2820b9b`, commits `0d4b0a2be^..486b7b755`. Target baseline:
Ascend `32c31d8ad` and vLLM `ced6857afa`. Actual deployed 1018 and original1102 image
patches are archived separately.

| 0.26 commit | Purpose                                                                             | Status in the inspected 0.30 baseline                                                                                                           | Action                                                                      |
| ----------- | ----------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| `0d4b0a2be` | Preserve accepted-token D2H snapshot across batch reorder                           | `_update_states_after_model_execute` copies into independent storage; `_sync_num_accepted_tokens` remaps that snapshot and initializes new rows | Already equivalent; no duplicate patch                                      |
| `a7cf24cb9` | Avoid unnecessary eager DP padding without violating graph/MoE invariants           | Contains upstream `5d99f8427`; runner synchronization and dummy paths preserve per-DP token metadata                                            | Already present                                                             |
| `ed00ed340` | Bind MRv1 routed-expert capture to the owning layer                                 | Upstream `d1a8d9f7c` / `a650b067b` removed MRv1 R3; current capture is MRv2-only                                                                | Do not restore obsolete plumbing; this PD recipe does not enable R3 capture |
| `f6a7cea22` | Retain dispatcher IDs over level-2 sleep                                            | Contains `c073c3b75`; dispatcher IDs are non-persistent model buffers                                                                           | Already present                                                             |
| `3ba782167` | Tag only backing KV allocations as discardable                                      | Contains `eb417c759`; worker passes `kv_cache_allocation_context` down to the actual allocations                                                | Already present                                                             |
| `8e66ce83b` | Synchronize NPU sleep and staged wake                                               | Worker synchronizes before sleep, after extra cleanup, and after wake; upstream `cfc40b79b` / `f558b58c1`                                       | Already present                                                             |
| `2f62d2195` | Build decode-only GDN capture metadata after a paused prefill                       | Missing; inherited capture can still consume live prefill flags                                                                                 | Ported as `742774ff5`                                                       |
| `300330ecb` | Keep aborted remote-prefill empty-receive cleanup scheduled                         | Missing; `request_finished` queues cleanup but returns false and omits the batch tracking entry                                                 | Ported as `b41c5fa07`                                                       |
| `36f635730` | Unregister Mooncake KV regions before allocator unmapping and restore after KV wake | Missing; baseline GlobalTE does not track sleep registrations                                                                                   | Ported as `fd8725aed`                                                       |
| `4c32af989` | Truncate P prompt before local prefix-cache lookup                                  | Contains upstream `9f1af00c7`; connector `on_new_request` truncates before lookup                                                               | Already present                                                             |
| `16ef56cda` | Keep replicated GQA attention pulls inside their Mamba owner group                  | Missing; baseline only applies ownership rule to single-KV-head models                                                                          | Ported as `9843ea888`                                                       |
| `486b7b755` | Debug Mooncake transfer/registration tracing                                        | Not a functional fix; absent from the actual1018 deployment                                                                                     | Explicitly excluded from final v0.30 code and commit history                |

## vLLM core

- `7da60a3cd2` preserves the original1102 exact-token extension.
- `e2f27b7aef` ports the6-line `c98c844d7` native abort-output utility. It emits abort
  outputs only for requests actually aborted by the scheduler, preserving final producer
  export responses that have already completed.
- Native `content_parts` support is already in the0.30 baseline; the deleted 0.26
  content-parts patch must not be reapplied.

## v0.30 hybrid PD decode graph admission

- `cc5c7d64d` fixes ordinary PD consumers resuming hybrid state at prompt length N-1.
  The baseline admits this tail only with RecomputeScheduler enabled; ordinary PD can
  therefore fall back to eager across the whole DP instance.
- Admit non-speculative pure KV consumers while retaining the existing initial-state,
  DCP, prompt-completion and uniform one-token shape checks. Do not change
  RecomputeScheduler or DP graph-mode synchronization.
- The cumulative Ascend patch is generated from `32c31d8ad` through `cc5c7d64d`; its
  regression tests remain in that reference-repository commit.

## MTP level-2 sleep

- `dd117ed8c` saves draft-model buffers before level-2 sleep, matching the upstream GPU
  worker. Target and draft buffers are restored only on a weights wake, not on an
  earlier KV-only wake.
- Regression tests cover repeated staged wake cycles with and without a draft model; the
  focused sleep/PD/GDN suite passes all 89 cases.
- The cumulative patch includes this functional worker fix. Its tests stay in the
  reference repository; no diagnostic logging is added.

## Generated deployment artifacts

- `b26f2ad01` extends ordinary hybrid PD N-1 admission to MTP batches carrying positive
  scheduled draft lengths. Native vLLM placeholder padding supplies the K+1 query width;
  no RecomputeScheduler is used. Real prefills and unpadded tails retain eager
  execution. Runner capture-key, GDN state metadata, DP padding and sleep-2 regressions
  pass (91 tests). Temporary runtime validation logs are not in this commit or
  deployment patch.

```bash
git -C ref/vllm-v0.30.0 diff --binary ced6857afa HEAD -- vllm > patches/vllm.v0.30.0.patch
git -C ref/vllm-ascend-v0.30.0 diff --binary 32c31d8ad HEAD -- vllm_ascend > patches/vllm-ascend.v0.30.0.patch
```

Deployment patches contain production source only; regression tests remain in the
reference-repository commits. No diagnostic tracing is included. Each port retains the
original functional commit's title and message. Splitting the abort-cleanup and
ownership fixes did not change the final source tree.

## AReaL integration

- Use v0.30's `additional_config.rl_config.enabled` and `sleep_mode_extra_cleanup`,
  including the same gate for AReaL's NPU warmup.
- Keep native MoE reload finalization before PD warmup and request admission.
- Use `enable_mtp_training: false`; the old `enable_mtp` field is no longer in the1102
  config schema. PD speculative decoding can use actor-owned frozen MTP weights; draft
  buffers survive level-2 sleep and N-1 consumers can reuse decode graphs.
- The launcher entry uses the generated combined patches, not a second copy of
  image-default extensions or the obsolete content-parts patch.

## Validation status

Targeted Ruff checks and formatting pass. Full upstream pre-commit was attempted but its
pinned hook environments are uncached; network fetch was disabled rather than installing
tooling. Earlier port validation is recorded in `tmp/20261107_35B_PD_1102_RUN.md`.

The N-1 regression tests fail before the fix (2 failed, 4 passed); graph admission,
capture-key matching, DP padding and GDN metadata tests pass afterward (87 passed). The
10-node 397B run `1109b` completed seven real training steps, including the step-6
HF/recover save and subsequent weight updates. See `tmp/20261109_397B_1109B_N1_RUN.md`.
This validates runtime correctness through that window, not complete end-to-end
performance recovery. No upstream PR or push is performed.
