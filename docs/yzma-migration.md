# Yzma migration

## Reference and scope

The behavioral reference is `origin/v0.4.x`, commit `05bc148`. Public `model.Generator`, `model.Embedder`, and `model.Decider` contracts and their configuration remain unchanged. The migration used **yzma v1.34.0** and **llama.cpp b12910**, source commit `6d0716cff4966cb587c758b1c1baec13ee950fcd`. Lucien now uses the published forks `the-dreaming/yzma v1.34.1` and `the-dreaming/ffi v0.8.1` to add optional static loading with the same llama.cpp pin. The measurements below describe the original migration, not the static build.

The migration was committed incrementally: backend initialization, independent cache, Laya, embeddings, generation/regex sampling, lifecycle synchronization, dependency removal, and build/test documentation. No permanent legacy backend is retained.

## Runtime responsibilities

- `internal/llamaruntime`: process-global backend initialization; model ownership; metadata, tokenization, chat-template application, batches, contexts, embeddings, sampling, and GPU discovery through yzma. Native handles do not escape the model implementation's runtime boundary.
- `internal/modelcache`: URI resolution, existing cache layout, atomic downloads, GGUF validation, SHA-256 verification, and progress reporting using the standard library.
- `model/decision_llama.go`: unchanged Laya prompt construction, head limits, temperatures, and decision interpretation, with the new runtime.
- `model/llama.go`: embedding configuration and normalization, generation prompt segmentation, sampling parameters, resource budgets, and observability.
- `model/output_grammar.go`: Lucien's existing byte-wise regex matcher, including position-aware assertions. It stops at the first complete token-boundary match, not native GBNF's eventual EOG. Regexes accepting an empty output return it without sampling.
- `internal/reasoning`: preserves the old output-cleanup contract, including incomplete reasoning blocks. Forty reference cases were captured from the previous parser in `model/testdata/reasoning-v04.json` so tests no longer import go-llama.

Backend initialization is serialized and process-global. In the default dynamic build, set `LUCIEN_LLAMA_LIB` before creating any local engine; the first successful/attempted native load fixes the library path for that process. The optional static build ignores this variable; see the README for its separate requirements. The backend stays loaded until process exit, so closing one engine does not invalidate another. Initialization errors after a load attempt are retained; correct the installation and restart the process.

Each local runtime serializes its operations, creates and frees inference contexts per operation, and retains loaded models until unloading or `Close`. This follows the previous context lifecycle rather than introducing a new context cache. `Close` waits for in-flight operations, is idempotent, and rejects new work. Waiting for an inference slot is context-cancellable. CPU/GPU threads and offload policies remain configured through existing public configuration; GPU backend names retain the case expected by telemetry (`Metal`, `CUDA`).

Cancellation is checked before and after native calls and between batches/tokens/questions. It does **not** interrupt a native encode/decode in progress. Models and contexts are never freed concurrently with inference. `Embed` no longer mutates the caller's input slice while truncating texts.

## Validation performed

Local execution: macOS arm64, Go 1.27.4. Native libraries were built using `scripts/build-native.sh` from the pinned source, then used with `CGO_ENABLED=0`.

- Complete root test suite and Go build passed without cgo.
- Default Laya integration passed, including reference probabilities, score, concurrency, cancellation, lifecycle, context bounds, and invalid metadata checks.
- Eight Laya quality-baseline probabilities matched the saved pre-migration measurements with maximum difference **0**. This reproduces the model's existing errors too; it is not an accuracy improvement claim.
- Default Qwen3-Embedding-0.6B Q8_0: both full 1024-dimensional normalized vectors matched the `v0.4.x` public `Embed` output with maximum component difference **0**. Query equivalence and `ValidateEmbedding` also passed.
- Default Qwen3-4B-Instruct-2507 Q8_0: public `WithOutputGrammar` results matched the branch exactly for anchored choice, JSON, optional suffix, and empty output: `yes`, `{"ok":true}`, `yes`, and an empty string.
- Unconstrained generation completed (`hello`), cancellation and post-close rejection passed. Stochastic generation is a smoke test, not an exact-output guarantee.
- Concurrent embedding operations, repeated close, and two simultaneously live engines passed with the race detector; closing one engine did not invalidate the other. Laya's concurrency/close integration also passed with the race detector.
- Linux amd64/arm64 and Windows amd64 test binaries cross-compiled without cgo. This is **not** native execution validation on those platforms.
- Native source build and installation passed on macOS. Relative runtime library paths were verified by loading the installed shared libraries without `DYLD_LIBRARY_PATH`.

The CI workflow runs unit tests on Ubuntu x64, plus pinned shared-library compilation for native initialization and race tests on Ubuntu x64. The updated hosted jobs have not been verified as part of this local change. Large-model tests remain opt-in.

A single-pass `/usr/bin/time -l` observation compared precompiled test binaries (excluding Go compilation), using the same default model cache, CPU-only model layers, and one inference thread:

| Public-API integration workload | v0.4.x wall time / max RSS | Yzma wall time / max RSS |
| --- | --- | --- |
| Four constrained generations plus one free-form generation | 29.46 s / 8789.3 MiB | 28.41 s / 8744.7 MiB |
| Two document embeddings, query equivalence, and embedding validation | 2.09 s / 1254.9 MiB | 1.20 s / 1251.6 MiB |

These are observations, **not a controlled benchmark or performance guarantee**: each ran once, the reference ran first, filesystem caches may differ, and the legacy static/new shared libraries have different build configurations. Context lifetimes and configured context/batch sizes remain the same. No substantial peak-memory increase was observed in these workloads.

## Dependencies

Compared to `v0.4.x`:

| Metric | Before | After |
| --- | ---: | ---: |
| Direct external modules in go.mod | 1 | 1 |
| Indirect modules in go.mod | 26 | 3 |
| External modules used by root test compilation on macOS | 27 | 4 |

The four compiled external modules are yzma, purego, ffi, and x/sys. `go list -m all` still selects 82 external modules because yzma declares dependencies for other packages; those packages are not imported into Lucien. Linux also needs the system libffi runtime; shared llama.cpp/accelerator libraries remain deployment dependencies, not Go modules.

## Reproduce production integration

Prepare the pinned shared libraries, set `LUCIEN_LLAMA_LIB`, and populate a cache with the default model files:

```text
CACHE/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf
CACHE/Qwen3-4B-Instruct-2507-Q8_0-GGUF/qwen3-4b-instruct-2507-q8_0.gguf
```

```sh
CGO_ENABLED=0 LUCIEN_TEST_CACHE=/path/to/CACHE \
  LAYA_TEST_GGUF=/path/to/Laya-Q8_0.gguf \
  go test -v -count=1 -timeout 10m ./...
```

Default Qwen tests are skipped without `LUCIEN_TEST_CACHE`; the Laya test is skipped without `LAYA_TEST_GGUF`. Constructors verify the configured default checksums. Missing Qwen files may be downloaded; use a populated cache for offline comparison.

To regenerate old-engine references without changing the reference branch, create a detached worktree and copy **only** the public-API integration test:

```sh
git worktree add --detach /tmp/lucien-v04-reference origin/v0.4.x
cp model/yzma_integration_test.go /tmp/lucien-v04-reference/model/
cd /tmp/lucien-v04-reference
# Configure the old go-llama native build and PKG_CONFIG_PATH here.
LUCIEN_TEST_CACHE=/path/to/CACHE LUCIEN_TEST_REFERENCE_OUTPUT=/tmp/embedding-v04.json \
  go test -count=1 -run '^TestDefaultEmbeddingIntegration$' ./model
LUCIEN_TEST_CACHE=/path/to/CACHE LUCIEN_TEST_REFERENCE_OUTPUT=/tmp/generation-v04.json \
  go test -count=1 -run '^TestDefaultGenerationIntegration$' ./model
```

Return to main and compare with the new engine:

```sh
CGO_ENABLED=0 LUCIEN_TEST_CACHE=/path/to/CACHE \
  LUCIEN_TEST_EMBEDDING_REFERENCE=/tmp/embedding-v04.json \
  LUCIEN_TEST_GENERATION_REFERENCE=/tmp/generation-v04.json \
  go test -v -count=1 -timeout 10m -run '^TestDefault' ./model
```

The reference-export mode does not require the old engine to reject generation after `Close`; that legacy runtime could reload a model. The new runtime intentionally prevents this unsafe lifecycle behavior. Exact comparison is required for constrained output, not stochastic free-form output.

## Remaining limits

Arbitrary Jinja templates, new model architectures, all regex/Unicode constructs, native Windows/Linux inference, GPU cancellation, and every accelerator configuration are not established by these tests. Validate deployment-specific shared libraries and accelerator dependencies. The historical long-input accuracy report in `docs/laya-quality.md` remains about the original measured model behavior, not a new benchmark.
