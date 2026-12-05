# Lucien

A Go library for generation using llama.cpp or the Codex and Claude Code CLIs, local embeddings, and adaptive resource management.

**Reference:** Lucien is the head librarian of the Dreaming and the most loyal advisor to Morpheus. He manages the vast collection in the Library (LLM) containing every book ever dreamed or imagined, including works never written in the waking world.

## Build

Requires Go 1.25.5+, Git, Make, CMake, a C/C++ compiler, and pkg-config. The native llama.cpp library must also be available **to consuming projects**, including when running `go test ./...`:

```sh
./scripts/build-native.sh
# Run the PKG_CONFIG_PATH export printed by the script in this session.
go test ./...
```

The script builds the Lucien go-llama fork v0.1.0 and its pinned llama.cpp revision (b12910). `LUCIEN_LLAMA_BUILD_DIR` selects the checkout; `LUCIEN_PORTABLE=1` disables machine-specific optimizations, and `BUILD_JOBS` limits build parallelism. Additional toolchains and libraries may be required depending on the platform.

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

Imports: `github.com/the-dreaming/lucien` and `github.com/the-dreaming/lucien/config`. `NewLocal` loads both models. To load only one, use `model.NewGenerationLlamaWithConfig(ctx, directory, generation)` or `model.NewEmbeddingLlamaWithConfig(ctx, directory, embedding)`. The caller must close each runtime. The default models are large; GGUF files can be configured using `hf://` or `https://` URIs and SHA-256 checksums. The caller may set `Embedding.QueryInstruction` for query-specific instructions; the default is empty. `engine.Embed` and `engine.EmbedQuery` provide embeddings; `engine.WithOutputGrammar` restricts local output using a regular expression.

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

To run the opt-in real-model integration test, download the default GGUF and set `LAYA_TEST_GGUF` to its path before running `go test -run TestDecisionLlamaIntegration ./model`. The test copies the model into a temporary cache and verifies its pinned checksum.

## Resource configuration

The consuming application configures `config.GenerationConfig` and `config.EmbeddingConfig` and manages its own setup and persistence. Set `AdaptiveResources` on each model that should use the policy; it is disabled by default. For both model types, `Threads` is a CPU thread limit (zero delegates to the runtime in static mode); `GPULayers` is `nil` or `-1` for automatic offload, `0` for CPU-only, or a positive layer count. `MicroBatchSize` controls the generation microbatch (zero uses the default, maximum 2048).

Adaptive model loads and inference calls share one process-wide slot, including across separate local runtimes. Before each load or inference, Lucien samples CPU and memory, waits when available host memory falls below 5%, and uses `Threads` as a ceiling for inference. GPU offload may be reduced or restored between inference requests where compatible telemetry is available; otherwise automatic offload remains conservative. Waiting respects context cancellation. A batch of embedding texts occupies the slot until the entire batch completes.

Local generation and embedding calls emit `event=local_inference_complete` records, whether adaptive mode is enabled or not. Each includes a process-local `request_id`, operation, model, status, batch size, and total `duration_ms`. `acquisition_ms` measures adaptive slot acquisition and host sampling; `inference_ms` measures the inference phase including context creation and model locking. A value of `-1` means the phase was not started. The logs do not contain prompt or embedding text.

The policy emits `event=adaptive_resource_budget` log records for adaptive loads and inference. Inference records share the completion record's `request_id`; load records use ID `0`. They include the operation, model name, thread budget and ceiling, available host memory percentage (`-1` when unavailable), requested GPU layers, slot wait time, and sampling time. `threads_applied=false` for model loads: the thread budget is only applied to inference contexts. GPU layers are the requested offload, not a measurement of actual GPU usage. The values are selected before inference and are not updated during a long-running request.

This is a best-effort policy, **not a hard memory or CPU limit**: non-adaptive calls, other processes, and models already loaded in memory are not governed by the slot. It cannot control the memory, CPU or GPU used by external Codex or Claude processes or their remote providers. See `resources` for platform-specific details.

## Agents

`lucien.NewGenerator("codex", directory, schemaName, schema, nil)` or `"claude"` explicitly selects an installed and authenticated CLI. The directory must exist. To request structured output, supply a JSON Schema; Codex also requires a simple filename for `schemaName`. Pass empty strings for both to generate free-form text. The consumer supplies task instructions as part of the prompt. The CLI adapters run non-interactively with tools disabled and impose output and time limits. Remote model selection is delegated to the CLI; there is no automatic selection or fallback between providers. `model.Generator` allows another implementation to be injected.

## Local test CLI

After building the native dependencies and setting `PKG_CONFIG_PATH` as described above:

```sh
go build -o lucien ./cmd/lucien
./lucien chat "Explain what a language model is."
./lucien embed "A sentence to embed."
```

`chat` prints the response; `embed` prints a JSON array of numbers. The first run downloads the default models to the user cache (the generation model is approximately 4.28 GB). Each command loads only the model it needs. Use `./lucien chat -h` or `./lucien embed -h` to see options for changing the model URIs, checksums, cache directory, pooling, query instruction, and adaptive resources. Enable the latter for either command with `--adaptative` (`--adaptive` is also accepted). A custom URI has no pinned checksum unless one is provided. The CLI is a one-shot local smoke-test tool, not a persistent interactive chat session.
