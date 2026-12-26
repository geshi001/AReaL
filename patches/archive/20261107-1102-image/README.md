# Original 1102 image extension

Captured from node24 / `geshi_areal_dev_1102` using `git diff --binary HEAD` before
applying PD fixes. Base: `ced6857afa0ea7b2e3f0846a62e1394e90f15607`. The image already
validates caller-provided exact prompt tokens, but does not expose
`EngineCoreProc.abort_requests_with_outputs`.

Patch SHA256: `47631ad69d4914fb072a642706748eeee02158b5a3ee24b210ed984045d5173b`. The
extension is preserved in `ref/vllm-v0.30.0` commit `7da60a3cd2`.
