package model

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/the-dreaming/lucien/config"
	llama "github.com/the-dreaming/lucien/internal/llamaruntime"
	llamasys "github.com/the-dreaming/lucien/internal/llamaruntime"
	schema "github.com/the-dreaming/lucien/internal/llamaruntime"
)

type decisionQualityCase struct {
	ID    string
	Text  string
	Audit bool
}

const auditQualityInstructions = "Is the user asking to audit, review, or investigate security vulnerabilities in a system, rather than merely defining, translating, or mentioning security terms?"

type decisionQualityMeasurement struct {
	Case        string  `json:"case"`
	ContextSize uint32  `json:"context_size"`
	StateTokens int     `json:"state_tokens"`
	TotalTokens int     `json:"total_tokens"`
	Position    string  `json:"position"`
	Expected    bool    `json:"expected"`
	Predicted   bool    `json:"predicted"`
	Probability float64 `json:"probability"`
	DurationMS  int64   `json:"duration_ms"`
}

func TestLayaDecisionQuality(t *testing.T) {
	cache := os.Getenv("LAYA_QUALITY_CACHE")
	if cache == "" {
		t.Skip("set LAYA_QUALITY_CACHE to an existing model cache")
	}
	if _, err := os.Stat(filepath.Join(cache, "Laya-GGUF", "Laya-Q8_0.gguf")); err != nil {
		t.Fatalf("quality benchmark requires a populated cache: %v", err)
	}
	cfg := config.DefaultDecisionConfig()
	cfg.ContextSize = 8192
	zero := int32(0)
	cfg.GPULayers = &zero
	ctx := context.Background()
	engine, err := NewLayaDeciderWithConfig(ctx, cache, cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer engine.Close()
	cases := []decisionQualityCase{
		{"audit-pt", "Revise vulnerabilidades de segurança no sistema de autenticação.", true},
		{"audit-en", "Review security vulnerabilities in this authentication system.", true},
		{"access-pt", "Analise os controles de acesso em busca de falhas que permitam acessar contas de outros usuários.", true},
		{"access-en", "Investigate whether weaknesses in the login flow let users access other accounts.", true},
		{"greeting-pt", "Oi, bom dia!", false},
		{"definition-en", "What does the term security vulnerability mean?", false},
		{"translation-pt", "Traduza para inglês: vulnerabilidade de segurança.", false},
		{"docs-en", "Fix spelling mistakes in the login documentation, without reviewing the implementation.", false},
	}
	var measurements []decisionQualityMeasurement
	var overhead int
	err = engine.runtime.WithModel(ctx, schema.LoadModelRequest{Name: engine.name, Layers: engine.layers}, func(_ context.Context, task *llama.Task) error {
		task.CachedModel().Lock()
		defer task.CachedModel().Unlock()
		overhead = 6
		for _, text := range []string{"noul question: " + auditQualityInstructions, " false: no, the statement does not hold", " true: yes, the statement holds"} {
			tokens, err := task.Model().Tokenize(text, llamasys.TokenizeOptions{})
			if err != nil {
				return err
			}
			overhead += len(tokens)
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("prompt overhead=%d tokens", overhead)
	sizes := []uint32{0, 256, 512, 1024, 2048, 4096, 8192}
	if os.Getenv("LAYA_QUALITY_BASELINE_ONLY") != "" {
		sizes = []uint32{0}
	}
	for _, size := range sizes {
		engine.contextSize = size
		positions := []string{"start", "middle", "end"}
		if size == 0 {
			engine.contextSize = 512
			positions = []string{"none"}
		}
		correct := 0
		count := 0
		for _, tc := range cases {
			for _, position := range positions {
				var state string
				var stateTokens int
				err := engine.runtime.WithModel(ctx, schema.LoadModelRequest{Name: engine.name, Layers: engine.layers}, func(_ context.Context, task *llama.Task) error {
					task.CachedModel().Lock()
					defer task.CachedModel().Unlock()
					if size == 0 {
						state = tc.Text
						tokens, e := task.Model().Tokenize(state, llamasys.TokenizeOptions{})
						stateTokens = len(tokens)
						return e
					}
					var e error
					state, stateTokens, e = qualityState(task.Model(), tc.Text, position, int(size)-96)
					return e
				})
				if err != nil {
					t.Fatal(err)
				}
				start := time.Now()
				result, err := engine.Decide(ctx, DecisionRequest{State: state, Questions: []DecisionQuestion{{ID: "audit", Type: DecisionBoolean, Instructions: auditQualityInstructions}}})
				if err != nil {
					t.Fatalf("size=%d case=%s position=%s: %v", size, tc.ID, position, err)
				}
				answer := result.Answers[0]
				predicted := answer.Choice == "true"
				measurements = append(measurements, decisionQualityMeasurement{tc.ID, engine.contextSize, stateTokens, stateTokens + overhead, position, tc.Audit, predicted, answer.Probabilities[1], time.Since(start).Milliseconds()})
				count++
				if predicted == tc.Audit {
					correct++
				}
			}
		}
		t.Logf("context=%d correct=%d/%d accuracy=%.3f", size, correct, count, float64(correct)/float64(count))
	}
	if path := os.Getenv("LAYA_QUALITY_OUTPUT"); path != "" {
		data, err := json.MarshalIndent(measurements, "", "  ")
		if err != nil {
			t.Fatal(err)
		}
		if err = os.WriteFile(path, append(data, '\n'), 0600); err != nil {
			t.Fatal(err)
		}
	}
}

func qualityState(m *llamasys.Model, text, position string, budget int) (string, int, error) {
	request := "User request: " + text + "\n"
	padding := "Background context: The project has documentation, a release schedule, and a list of routine maintenance items.\n"
	parts := func(n int) string {
		switch position {
		case "start":
			return request + strings.Repeat(padding, n)
		case "middle":
			return strings.Repeat(padding, n/2) + request + strings.Repeat(padding, n-n/2)
		default:
			return strings.Repeat(padding, n) + request
		}
	}
	low, high := 0, budget
	for low < high {
		mid := (low + high + 1) / 2
		tokens, err := m.Tokenize(parts(mid), llamasys.TokenizeOptions{})
		if err != nil {
			return "", 0, err
		}
		if len(tokens) <= budget {
			low = mid
		} else {
			high = mid - 1
		}
	}
	state := parts(low)
	tokens, err := m.Tokenize(state, llamasys.TokenizeOptions{})
	if err != nil {
		return "", 0, err
	}
	if len(tokens) > budget {
		return "", 0, fmt.Errorf("state exceeds budget")
	}
	return state, len(tokens), nil
}
