package model

import (
	"context"
	"errors"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/the-dreaming/lucien/config"
)

func TestDecisionLlamaIntegration(t *testing.T) {
	source := os.Getenv("LAYA_TEST_GGUF")
	if source == "" {
		t.Skip("set LAYA_TEST_GGUF to the Laya GGUF")
	}
	dir := t.TempDir()
	modelDir := filepath.Join(dir, "Laya-GGUF")
	if err := os.MkdirAll(modelDir, 0700); err != nil {
		t.Fatal(err)
	}
	in, err := os.Open(source)
	if err != nil {
		t.Fatal(err)
	}
	defer in.Close()
	out, err := os.Create(filepath.Join(modelDir, "Laya-Q8_0.gguf"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err = io.Copy(out, in); err != nil {
		t.Fatal(err)
	}
	if err = out.Close(); err != nil {
		t.Fatal(err)
	}
	cfg := config.DefaultDecisionConfig()
	zero := int32(0)
	cfg.GPULayers = &zero
	engine, err := NewLayaDeciderWithConfig(context.Background(), dir, cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer engine.Close()
	// References use llama.cpp b12910 with the same Q8_0 GGUF, one question per request.
	for _, tc := range []struct {
		state, choice string
		probability   float64
	}{{"I was charged twice for my invoice. Please issue a refund.", "billing", 0.8967422685}, {"The app crashes whenever I open the settings screen.", "technical", 0.9462478340}} {
		result, err := engine.Decide(context.Background(), DecisionRequest{State: tc.state, Questions: []DecisionQuestion{{ID: "department", Type: DecisionChoice, Instructions: "Which department should handle this?", Options: []DecisionOption{{Key: "billing", Description: "invoices and refunds"}, {Key: "technical", Description: "bugs and crashes"}}}}})
		if err != nil {
			t.Fatal(err)
		}
		if len(result.Answers) != 1 || result.Answers[0].Choice != tc.choice {
			t.Fatalf("unexpected decision: %+v", result)
		}
		probabilityIndex := 0
		if tc.choice == "technical" {
			probabilityIndex = 1
		}
		if got := result.Answers[0].Probabilities[probabilityIndex]; math.Abs(got-tc.probability) > 0.0005 {
			t.Fatalf("expected-option probability = %v, want approximately %v", got, tc.probability)
		}
		t.Logf("%+v", result)
	}
	result, err := engine.Decide(context.Background(), DecisionRequest{
		State: "The service is completely down and our customers cannot access their accounts.",
		Questions: []DecisionQuestion{
			{ID: "outage", Type: DecisionBoolean, Instructions: "Is the service unavailable?"},
			{ID: "urgency", Type: DecisionScore, Instructions: "How urgent is this issue?", Options: []DecisionOption{{Key: "low", Description: "minor issue"}, {Key: "medium", Description: "partial disruption"}, {Key: "high", Description: "service completely unavailable"}}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Answers) != 2 {
		t.Fatalf("expected two answers, got %+v", result)
	}
	for i, answer := range result.Answers {
		if answer.QuestionID != []string{"outage", "urgency"}[i] {
			t.Fatalf("unexpected answer ID: %+v", answer)
		}
		var sum float64
		for _, p := range answer.Probabilities {
			if math.IsNaN(p) || math.IsInf(p, 0) || p < 0 || p > 1 {
				t.Fatalf("invalid probability: %v", p)
			}
			sum += p
		}
		if math.Abs(sum-1) > 1e-9 {
			t.Fatalf("probabilities sum to %v", sum)
		}
	}
	if result.Answers[0].Choice != "true" || len(result.Answers[0].Probabilities) != 2 {
		t.Errorf("unexpected boolean answer: %+v", result.Answers[0])
	}
	if result.Answers[1].Score == nil || len(result.Answers[1].Probabilities) != 3 || *result.Answers[1].Score < 0 || *result.Answers[1].Score > 2 {
		t.Errorf("invalid score answer: %+v", result.Answers[1])
	} else if math.Abs(*result.Answers[1].Score-1.9330166562) > 0.0005 {
		t.Errorf("score = %v, differs from llama.cpp reference", *result.Answers[1].Score)
	}
	if math.Abs(result.Answers[0].Probabilities[1]-0.9999945157) > 0.0005 {
		t.Errorf("boolean probability differs from llama.cpp reference: %+v", result.Answers[0])
	}
	t.Logf("boolean and score: %+v", result)

	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	_, err = engine.Decide(cancelled, DecisionRequest{State: "test", Questions: []DecisionQuestion{{ID: "q", Type: DecisionBoolean, Instructions: "Is this a test?"}}})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled decision: %v", err)
	}

	_, err = engine.Decide(context.Background(), DecisionRequest{State: strings.Repeat("long text ", 600), Questions: []DecisionQuestion{{ID: "q", Type: DecisionBoolean, Instructions: "Is this long?"}}})
	if err == nil || !strings.Contains(err.Error(), "512 token budget") {
		t.Fatalf("oversized decision: %v", err)
	}

	var wg sync.WaitGroup
	for i := 0; i < 3; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			answer, callErr := engine.Decide(context.Background(), DecisionRequest{State: "The server is completely offline.", Questions: []DecisionQuestion{{ID: "q", Type: DecisionBoolean, Instructions: "Is the server offline?"}}})
			if callErr != nil || len(answer.Answers) != 1 || answer.Answers[0].QuestionID != "q" {
				t.Errorf("concurrent decision: %+v, %v", answer, callErr)
			}
		}()
	}
	wg.Wait()

	start := make(chan struct{})
	var closing sync.WaitGroup
	for i := 0; i < 2; i++ {
		closing.Add(1)
		go func() {
			defer closing.Done()
			<-start
			_, callErr := engine.Decide(context.Background(), DecisionRequest{State: "The server is offline.", Questions: []DecisionQuestion{{ID: "q", Type: DecisionBoolean, Instructions: "Is the server offline?"}}})
			if callErr != nil && !strings.Contains(callErr.Error(), "closed") {
				t.Errorf("decision during Close: %v", callErr)
			}
		}()
	}
	close(start)
	if err := engine.Close(); err != nil {
		t.Fatal(err)
	}
	closing.Wait()
	if err := engine.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	_, err = engine.Decide(context.Background(), DecisionRequest{State: "test", Questions: []DecisionQuestion{{ID: "q", Type: DecisionBoolean, Instructions: "Is this a test?"}}})
	if err == nil || !strings.Contains(err.Error(), "closed") {
		t.Fatalf("decision after Close: %v", err)
	}
	cfg.ContextSize = 8193
	if invalid, err := NewLayaDeciderWithConfig(context.Background(), dir, cfg); err == nil {
		invalid.Close()
		t.Fatal("accepted context beyond model limit")
	}
	cfg.ContextSize = 1024
	larger, err := NewLayaDeciderWithConfig(context.Background(), dir, cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer larger.Close()
	_, err = larger.Decide(context.Background(), DecisionRequest{State: strings.Repeat("long text ", 300), Questions: []DecisionQuestion{{ID: "q", Type: DecisionBoolean, Instructions: "Is this long?"}}})
	if err != nil {
		t.Fatalf("larger context: %v", err)
	}
}
