# Laya context-length evaluation

## Recommendation

For request routing, keep the actual request short and prominent. Keep the default 512-token decision context; consider **1,024 total tokens as an initial application-level ceiling**, not as a guarantee of accuracy. Prefer sending the current request alone instead of filling the context with conversation history. Do not automatically increase the context to 8,192 just because the GGUF supports it.

This experiment does **not** establish a universal accuracy boundary. Errors occurred even on short inputs, and accuracy was not monotonic with length. The proposed ceiling is a conservative operating recommendation from this small synthetic workload, not a model restriction or a calibrated production threshold. Validate it on your application's labeled requests before relying on it.

## Model and method

- Laya Q8_0, SHA-256 `ac6a51fd7a7907bc9dd61e85f7e6b989f57a635e2232a8f0345f5c51ca6cb3ea`.
- Lucien native adapter, go-llama v0.1.0, llama.cpp b12910.
- macOS/ARM64, `GPULayers=0`, adaptive resource management disabled.
- Eight manually labeled requests: four security audits/access-control investigations and four negatives (greeting, definition, translation, documentation spelling). Portuguese and English are both represented, but language-specific accuracy cannot be estimated from these few cases.
- One boolean question: "Is the user asking to audit, review, or investigate security vulnerabilities in a system, rather than merely defining, translating, or mentioning security terms?"
- Prediction is `true` when it has the greater probability. Probabilities are not assumed to be calibrated.
- Baseline: the request alone. Longer inputs: the request at the start, middle or end of repeated neutral project-maintenance background. Each length has 24 decisions: eight requests times three positions. These are correlated variants, not 24 independent examples.
- Padding is tokenized with the actual GGUF tokenizer. State budget is configured context minus 96; complete prompt overhead for this question is 55 tokens. Padding uses complete repeated sentences, so actual lengths are slightly below the budget.
- All 152 evaluated decisions completed successfully. The long-input run took approximately 20 minutes. Timings below are descriptive, not controlled performance benchmarks.

## Observed results

| Context configured | Actual total tokens | Correct | Audit recall | False positives | Median decision time |
|---|---:|---:|---:|---:|---:|
| 512, request only | 61–86 | 7/8 (87.5%) | 3/4 | 0/4 | ~106 ms |
| 256 | 195–214 | 21/24 (87.5%) | 9/12 | 0/12 | ~278 ms |
| 512 | 451–471 | 19/24 (79.2%) | 8/12 | 1/12 | ~636 ms |
| 1,024 | 968–979 | 21/24 (87.5%) | 9/12 | 0/12 | ~1,508 ms |
| 2,048 | 1,987–2,005 | 18/24 (75.0%) | 6/12 | 0/12 | ~3,786 ms |
| 4,096 | 4,036–4,055 | 16/24 (66.7%) | 4/12 | 0/12 | ~10,234 ms |
| 8,192 | 8,131–8,150 | 16/24 (66.7%) | 4/12 | 0/12 | ~32,644 ms |

Request position was especially important:

| Configured context | Start | Middle | End |
|---|---:|---:|---:|
| 256 | 8/8 | 6/8 | 7/8 |
| 512 | 8/8 | 4/8 | 7/8 |
| 1,024 | 8/8 | 5/8 | 8/8 |
| 2,048 | 8/8 | 4/8 | 6/8 |
| 4,096 | 8/8 | 4/8 | 4/8 |
| 8,192 | 8/8 | 4/8 | 4/8 |

At 2,048 configured tokens, aggregate accuracy and audit recall fell below all shorter tested lengths. At 4,096 and 8,192, every audit in the middle or end was missed. However, requests at the start remained correct throughout this dataset. Therefore this is evidence of **length-and-position sensitivity under this padding construction**, not evidence that all long requests fail.

The unpadded baseline already missed the Portuguese indirect access-control investigation. A small input is not sufficient to make a decision reliable. This evaluation is for audit detection only: it does not validate three-tier routing, choice/score quality in general, arbitrary long documents, multilingual performance generally, adversarial inputs, or an application's risk policy.

## Reproduction

The corpus, question and padding construction are in `model/decision_quality_integration_test.go`. Per-decision outputs are in `model/testdata/laya-quality.json`. These saved measurements are observations, not regression expectations.

With the native libraries configured and a populated cache containing `Laya-GGUF/Laya-Q8_0.gguf`:

```sh
LAYA_QUALITY_CACHE=/path/to/cache \
LAYA_QUALITY_OUTPUT=/tmp/laya-quality.json \
go test -v -count=1 -timeout 30m -run '^TestLayaDecisionQuality$' ./model
```

Set `LAYA_QUALITY_BASELINE_ONLY=1` to run only the unpadded eight-request baseline. The benchmark fails on inference errors, but intentionally does not assert a minimum accuracy: accuracy is the measured outcome, and a passing test does not mean that classification is correct. Standard `go test ./...` skips it unless explicitly enabled.
