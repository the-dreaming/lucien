# Lucien

A Go library for generation using llama.cpp or the Codex and Claude Code CLIs, local embeddings, and adaptive resource management.

**Reference:** Lucien is the head librarian of the Dreaming and the most loyal advisor to Morpheus. He manages the vast collection in the Library (LLM) containing every book ever dreamed or imagined, including works never written in the waking world.

## Build

Requires Go 1.26+. Lucien uses the `the-dreaming/yzma` fork v1.34.1 to call llama.cpp without cgo in the default dynamic build. Go compilation and the default unit tests do not require a C compiler or installed native libraries:

```sh
CGO_ENABLED=0 go build ./...
CGO_ENABLED=0 go test ./...
```

By default, local inference requires compatible llama.cpp shared libraries **at runtime**. The supported version is **b12910**, commit `6d0716cff4966cb587c758b1c1baec13ee950fcd`. Set `LUCIEN_LLAMA_LIB` to their directory before creating a local engine. No libraries are downloaded automatically; the Codex and Claude CLI adapters do not need them.

To build the pinned native libraries, install Git, CMake, and a C/C++ compiler, then run:

```sh
./scripts/build-native.sh
# Run the LUCIEN_LLAMA_LIB export printed by the script in this session.
```

`LUCIEN_LLAMA_BUILD_DIR` selects the checkout; `LUCIEN_PORTABLE=1` disables machine-specific CPU optimizations, and `BUILD_JOBS` limits build parallelism (default 2). `LUCIEN_CMAKE_ARGS` accepts whitespace-separated additional CMake flags, such as `-DGGML_CUDA=ON`; extra accelerator toolchains may be required. Alternatively, supply trusted prebuilt shared libraries for the same llama.cpp version, platform and accelerator. Distribute the entire required library set together, not only `libllama`; preserve relative library dependencies. Do not mix versions or change the library directory after initialization.

On Linux, the FFI layer also requires the system `libffi` runtime (for example, `libffi8` on Ubuntu), including when running tests; macOS and Windows use the FFI package's embedded library by default. The source-build script is for macOS and Linux. Windows applications may use compatible prebuilt DLLs or build the pinned source with CMake; native Windows execution is not yet validated. Each runtime serializes operations and releases its models/contexts on `Close`, which waits for in-flight operations and is idempotent. The process-global backend stays loaded so closing one runtime cannot invalidate another. Cancellation is checked between native calls and does not interrupt an encode/decode already in progress.

### Optional static build (macOS ARM64)

The `lucien_static` build tag opts into linked llama.cpp and ignores `LUCIEN_LLAMA_LIB`. It requires macOS ARM64 (not iOS), CGO, external linking, and the `ffi_static` tag. Unsupported combinations fail at build time; there is no dynamic fallback. System frameworks and system libraries remain dynamically linked. Initialization is process-global and errors remain cached as in dynamic mode. Do not independently call yzma's global load/init/close APIs concurrently with Lucien or while its engines are active.

Lucien uses the published forks `github.com/the-dreaming/yzma v1.34.1` and `github.com/the-dreaming/ffi v0.8.1`, which add static loading while preserving dynamic builds. No local clones or module replacements are required. Install CMake, Xcode command line tools, and a compatible ARM64 static libffi archive. Prepare a clean llama.cpp checkout at b12910 / `6d0716cff4966cb587c758b1c1baec13ee950fcd`, then:

```sh
LLAMA_SOURCE=/path/to/llama.cpp \
LIBFFI_A=/path/to/libffi.a STATIC_BUILD_DIR=/path/to/separate-build-dir \
OUTPUT=/path/to/lucien ./scripts/build-static.sh
```

The script compiles static archives with Metal embedded and dynamic backends disabled, force-loads and exports the llama/ggml and libffi symbols, and builds with the dependencies pinned in `go.mod`. It leaves the native build directory and executable for reuse; it does not modify the source checkout or `go.mod`. Use a clean build directory dedicated to this configuration to avoid stale CMake settings or installed archives. Archive paths cannot contain spaces or commas. `BUILD_JOBS` defaults to 2. Check the resulting binary with `otool -L` and `DYLD_PRINT_LIBRARIES=1`, including a real inference run; symbol lookup can otherwise resolve a shared library already in the process.

Consumers building their own application inherit these module dependencies from Lucien; no replacements are needed. Build the same native archives and pass `-tags lucien_static,ffi_static -ldflags=-linkmode=external` with `CGO_ENABLED=1`. Set `CGO_LDFLAGS` to `-Wl,-export_dynamic`, `-Wl,-force_load,<archive>` for each of `libllama.a`, `libggml.a`, `libggml-base.a`, `libggml-cpu.a`, `libggml-blas.a`, `libggml-metal.a` and libffi, followed by `-lc++ -framework Accelerate -framework Metal -framework Foundation -framework CoreGraphics`. See the forks' static-linking READMEs for their requirements.

## Versioning

Lucien uses Git tags as Go module versions. To publish a release, open **Actions → Release → Run workflow** on GitHub and select the `main` branch. For the first release, select `explicit` and enter a stable version such as `v0.1.0`. For later releases, select `patch`, `minor`, or `explicit`. The workflow creates an annotated tag for the selected commit on `main` and publishes a GitHub Release with automatically generated notes. It does not run the test suite; validate the commit before publishing.

Consumers can then run:

```sh
go get github.com/the-dreaming/lucien@v0.1.0
```

Use Semantic Versioning when choosing releases. The workflow accepts stable `v0.x.y` and `v1.x.y` tags; Go requires a module path ending in `/v2` for version 2 or later. If release creation fails after the tag is pushed, create the release for that existing tag manually. For private repositories, consumers must configure Git authentication and `GOPRIVATE` appropriately. The version-selection helper can be tested with `./scripts/version_test.sh`.

## Local usage

```go
cfg := config.Default()
generation := config.DefaultGenerationConfig()
generation.AdaptiveResources = true
cfg.Generation = &generation

engine, err := lucien.NewLocal(ctx, modelDirectory, cfg)
if err != nil { return err }
defer engine.Close()

generator, err := lucien.NewGenerator("local", "", "", "", engine)
if err != nil { return err }
answer, err := generator.Generate(ctx, prompt)
```

Imports: `github.com/the-dreaming/lucien` and `github.com/the-dreaming/lucien/config`. `NewLocal` loads both models. To load only one, use `model.NewGenerationLlamaWithConfig(ctx, directory, generation)` or `model.NewEmbeddingLlamaWithConfig(ctx, directory, embedding)`. The caller must close each runtime. The default models are large; GGUF files can be configured using `hf://` or `https://` URIs and SHA-256 checksums. The caller may set `Embedding.QueryInstruction` for query-specific instructions; the default is empty. `engine.Embed` and `engine.EmbedQuery` provide embeddings; `engine.WithOutputGrammar` restricts local output using a regular expression. It retains Lucien's byte-wise matcher and stops at the first complete token-boundary match, including an empty result when allowed; it does not switch to native GBNF termination. Multibyte literal regex semantics are not newly guaranteed by this migration.

### Changing local models

Changing a URI does not guarantee compatibility. Use a GGUF whose architecture is supported by the bundled `llama.cpp` and that is suitable for the intended task; verify its requirements and test it with your application.

For **embeddings**, check the model's vector dimension, pooling, normalization and input format. Models may require different instructions for queries and documents: `QueryInstruction` applies to `EmbedQuery`, not `Embed`. Make sure document inputs meet the model's requirements too. A vector store must use the correct dimension, but matching dimensions alone does not make vectors from different models comparable. When changing embedding models, normally regenerate and reindex all document embeddings before using the new model for queries. The local embedding context is configured for 512 tokens.

For **chat**, use a compatible text-generation model with a chat template that Lucien can apply to a user message; models without one or with an unsupported template return an error. The local generation context is configured for 32,768 tokens, subject to model and runtime constraints. Models also differ in instruction-following, supported languages and output quality, so a successful load does not guarantee equivalent behavior. Validate the replacement and its resource requirements for your use case.

## Local decisions

```go
cfg := config.DefaultDecisionConfig()
engine, err := model.NewLayaDeciderWithConfig(ctx, modelDirectory, cfg)
if err != nil { return err }
defer engine.Close()

result, err := engine.Decide(ctx, model.DecisionRequest{
    State: "I was charged twice for my invoice.",
    Questions: []model.DecisionQuestion{{
        ID: "department", Type: model.DecisionChoice,
        Instructions: "Which department should handle this?",
        Options: []model.DecisionOption{
            {Key: "billing", Description: "invoices and refunds"},
            {Key: "technical", Description: "bugs and crashes"},
        },
    }},
})
```

Import `github.com/the-dreaming/lucien/model`. The default is the English Laya Q8_0 GGUF; the caller owns and closes the runtime. Each question is evaluated separately. Supported types are `DecisionChoice`, `DecisionScore` (2–10 ordered options), and `DecisionBoolean` (no options). `Probabilities` follows option order; for boolean questions it is `[false, true]`. `Choice` is the most probable key, and score questions also return the expected zero-based level in `Score`. These are model probabilities, not guarantees of correctness or calibrated error rates; validate and calibrate on your own data. No abstention or review policy is provided.

The `Decider` interface is model-independent. `LayaDecider` is an adapter specifically for compatible Laya GGUF models; other decision models require their own adapters. Laya inputs exceeding 48 tokens per option or the configured total context size are rejected. `DecisionConfig.ContextSize` defaults to 512 when zero and must not exceed the model's advertised context length; larger contexts use more resources. The total includes the question, options, state and special tokens. The adapter applies the Laya head token budget to the question and options. The implementation currently supports only GGUFs with `modern-bert.decision.type=laya` and the expected Laya prompt format; models containing score bias metadata are rejected during construction. Output dimensions are checked on inference. Adaptive resource control serializes requests and selects inference threads; decision GPU offload remains fixed after load. `Close` waits for in-flight decisions and is safe to call more than once; it does not cancel those decisions. Cancellation is checked between steps but does not interrupt a native encode already in progress.

For routing, prefer a short current request over conversation history. A synthetic audit-detection evaluation suggests keeping the 512-token default and using 1,024 total tokens as a conservative initial application ceiling, not an accuracy guarantee. Errors also occur on short inputs; request position strongly affects results. See [Laya context-length evaluation](docs/laya-quality.md) for the dataset, measured accuracy, limitations and reproduction instructions.

To run the opt-in real-model integration test, set `LUCIEN_LLAMA_LIB`, download the default GGUF and set `LAYA_TEST_GGUF` to its path before running `CGO_ENABLED=0 go test -run TestDecisionLlamaIntegration ./model`. The test copies the model into a temporary cache and verifies its pinned checksum. For the default Qwen embedding and generation tests, set `LUCIEN_TEST_CACHE` to the populated model cache and run `CGO_ENABLED=0 go test -timeout 10m -run '^TestDefault' ./model`. These opt-in tests can download missing configured models; use the documented default cache layout and allow enough memory for the models. See [migration validation](docs/yzma-migration.md) for the comparison with `v0.4.x`.

## Resource configuration

The consuming application configures `config.GenerationConfig` and `config.EmbeddingConfig` and manages its own setup and persistence. Set `AdaptiveResources` on each model that should use the policy; it is disabled by default. For both model types, `Threads` is a CPU thread limit (zero delegates to the runtime in static mode); `GPULayers` is `nil` or `-1` for automatic offload, `0` for CPU-only, or a positive layer count. `MicroBatchSize` controls the generation microbatch (zero uses the default, maximum 2048).

Adaptive model loads and inference calls share one process-wide slot, including across separate local runtimes. Before each load or inference, Lucien samples CPU and memory, waits when available host memory falls below 5%, and uses `Threads` as a ceiling for inference. GPU offload may be reduced or restored between inference requests where compatible telemetry is available; otherwise automatic offload remains conservative. Waiting respects context cancellation. A batch of embedding texts occupies the slot until the entire batch completes.

Local generation and embedding calls emit `event=local_inference_complete` records, whether adaptive mode is enabled or not. Each includes a process-local `request_id`, operation, model, status, batch size, and total `duration_ms`. `acquisition_ms` measures adaptive slot acquisition and host sampling; `inference_ms` measures the inference phase including context creation and model locking. A value of `-1` means the phase was not started. The logs do not contain prompt or embedding text.

For adaptive automatic offload, the first compatible quiet GPU reading (utilization at most 55%, and at least 1024 MiB free dedicated memory when known) selects automatic layers before the first load. Unknown or intermediate readings start at 8 requested layers; a first quiet reading can still promote them. Confirmed pressure selects 4, and subsequent recovery, or recovery after a previously promoted model encounters unknown telemetry, requires three quiet readings at least 10 seconds apart. A quiet GPU does not guarantee sufficient VRAM for a model: this is best effort. Embeddings use the same policy; decision models select once at load and remain fixed. Explicit CPU-only and static configurations are unchanged. There is no background telemetry collection.

When generation and embedding share a model cache name, each retains its own requested layers and adaptive profile; switching roles reloads the shared model between calls if their requests differ. Different source URLs or conflicting checksums for the same cache name are rejected.

The policy emits `event=gpu_telemetry` for each on-demand read, including confirmation reads, and `event=gpu_policy` for each decision, including unchanged decisions. Records identify the operation, model and request ID (0 at load), backend, device, source, duration, status and reason; unavailable metrics are -1. `event=gpu_offload_change`, `event=gpu_offload_unload` and `event=gpu_model_load` report requests and outcomes, not measured offload. Actual layers remain unknown. No raw probe output or model input/output is logged.

The policy emits `event=adaptive_resource_budget` log records for adaptive loads and inference. Inference records share the completion record's `request_id`; load records use ID `0`. They include the operation, model name, thread budget and ceiling, available host memory percentage (`-1` when unavailable), requested GPU layers, slot wait time, and sampling time. `threads_applied=false` for model loads: the thread budget is only applied to inference contexts. GPU layers are the requested offload, not a measurement of actual GPU usage. The values are selected before inference and are not updated during a long-running request.

This is a best-effort policy, **not a hard memory or CPU limit**: non-adaptive calls, other processes, and models already loaded in memory are not governed by the slot. It cannot control the memory, CPU or GPU used by external Codex or Claude processes or their remote providers. See `resources` for platform-specific details.

## Agents

`lucien.NewGenerator("codex", directory, schemaName, schema, nil)` or `"claude"` explicitly selects an installed and authenticated CLI. The directory must exist. To request structured output, supply a JSON Schema; Codex also requires a simple filename for `schemaName`. Pass empty strings for both to generate free-form text. The consumer supplies task instructions as part of the prompt. The CLI adapters run non-interactively with tools disabled and impose output and time limits. Remote model selection is delegated to the CLI; there is no automatic selection or fallback between providers. `model.Generator` allows another implementation to be injected.

## Local test CLI

After providing the native libraries and setting `LUCIEN_LLAMA_LIB` as described above:

```sh
go build -o lucien ./cmd/lucien
./lucien chat "Explain what a language model is."
./lucien embed "A sentence to embed."
```

`chat` prints the response; `embed` prints a JSON array of numbers. The first run downloads the default models to the user cache (the generation model is approximately 4.28 GB). Each command loads only the model it needs. Use `./lucien chat -h` or `./lucien embed -h` to see options for changing the model URIs, checksums, cache directory, pooling, query instruction, and adaptive resources. Enable the latter for either command with `--adaptative` (`--adaptive` is also accepted). A custom URI has no pinned checksum unless one is provided. The CLI is a one-shot local smoke-test tool, not a persistent interactive chat session.
