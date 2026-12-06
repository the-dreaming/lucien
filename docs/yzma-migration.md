# Yzma migration inventory

The `v0.4.x` branch is the behavioral reference. Public `model.Generator`, `model.Embedder`, and `model.Decider` contracts and their existing configuration remain unchanged.

The current go-llama integration has these responsibilities:

- Model resolution, download, cache layout, checksum verification, and model loading: `model/llama.go` and `model/decision_llama.go`.
- Backend initialization, model ownership, contexts, tokenization, inference, sampling, metadata, GPU discovery, and unloading: go-llama runtime and sys packages used by those files.
- Laya prompt construction and decision validation: `model/decision_llama.go` and `model/decision_validation.go`.
- Embedding normalization and generation prompt construction: `model/llama.go`.
- Regex-constrained sampling: `model/output_grammar.go`. This must retain its first-complete-match behavior rather than silently switching to GBNF termination.
- Reasoning output processing: `internal/reasoning`.
- Resource budgets, lifecycle, and logging: `resources`, `model/observation.go`, and the lifecycle code in each engine.

The migration must preserve cancellation and synchronization guarantees, model cache paths, configured URI schemes and checksums, GPU layer adjustment, template tokenization, and tests. Library initialization is process-global; native models and contexts require explicit ownership. No production migration is complete merely because an isolated native binding test passes.

`experiments/yzma-laya` is an isolated proof of concept and is not a production backend. The root module's tests do not include it.
