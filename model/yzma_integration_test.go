package model

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"regexp"
	"strings"
	"sync"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/the-dreaming/lucien/config"
)

func TestDefaultGenerationIntegration(t *testing.T) {
	cache := os.Getenv("LUCIEN_TEST_CACHE")
	if cache == "" {
		t.Skip("set LUCIEN_TEST_CACHE to the populated default model cache")
	}
	cfg := config.DefaultGenerationConfig()
	zero := int32(0)
	cfg.GPULayers, cfg.Threads, cfg.AdaptiveResources = &zero, 1, false
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	engine, err := NewGenerationLlamaWithConfig(ctx, cache, cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer engine.Close()
	outputs := make(map[string]string)
	for _, tc := range []struct{ name, prompt, pattern string }{
		{"choice", "Is Paris the capital of France? Reply yes or no.", `^(yes|no)$`},
		{"json", "Return a JSON object with ok=true.", `^\{"ok":(true|false)\}$`},
		{"optional", "Return yes with an optional exclamation mark.", `^yes!?$`},
		{"empty", "Produce no characters.", `^$`},
	} {
		if !t.Run(tc.name, func(t *testing.T) {
			generator, err := engine.WithOutputGrammar(tc.pattern)
			if err != nil {
				t.Fatal(err)
			}
			text, err := generator.Generate(ctx, tc.prompt)
			if err != nil {
				t.Fatal(err)
			}
			if !regexp.MustCompile(tc.pattern).MatchString(text) {
				t.Fatalf("invalid constrained output %q", text)
			}
			outputs[tc.name] = text
			t.Logf("%s output=%q", tc.name, text)
		}) {
			return
		}
	}
	if output := os.Getenv("LUCIEN_TEST_REFERENCE_OUTPUT"); output != "" {
		data, err := json.Marshal(outputs)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(output, data, 0600); err != nil {
			t.Fatal(err)
		}
	}
	if reference := os.Getenv("LUCIEN_TEST_GENERATION_REFERENCE"); reference != "" {
		data, err := os.ReadFile(reference)
		if err != nil {
			t.Fatal(err)
		}
		var expected map[string]string
		if err := json.Unmarshal(data, &expected); err != nil {
			t.Fatal(err)
		}
		for name, text := range outputs {
			if want, ok := expected[name]; !ok || text != want {
				t.Fatalf("%s output=%q, v0.4.x=%q", name, text, want)
			}
		}
	}
	text, err := engine.Generate(ctx, "Reply with only the word hello.")
	if err != nil {
		t.Fatal(err)
	}
	if strings.TrimSpace(text) == "" || !utf8.ValidString(text) {
		t.Fatalf("invalid generation %q", text)
	}
	t.Logf("unconstrained output=%q", text)
	if _, err := engine.WithOutputGrammar("["); err == nil {
		t.Fatal("accepted invalid regex")
	}
	cancelled, stop := context.WithCancel(context.Background())
	stop()
	if _, err := engine.Generate(cancelled, "test"); err != context.Canceled {
		t.Fatalf("cancelled generation: %v", err)
	}
	if err := engine.Close(); err != nil {
		t.Fatal(err)
	}
	if os.Getenv("LUCIEN_TEST_REFERENCE_OUTPUT") == "" {
		if _, err := engine.Generate(context.Background(), "test"); err == nil {
			t.Fatal("generation after Close succeeded")
		}
	}
}

func TestDefaultEmbeddingLifecycle(t *testing.T) {
	cache := os.Getenv("LUCIEN_TEST_CACHE")
	if cache == "" {
		t.Skip("set LUCIEN_TEST_CACHE to the populated default model cache")
	}
	cfg := config.DefaultEmbeddingConfig()
	zero := int32(0)
	cfg.GPULayers, cfg.Threads, cfg.AdaptiveResources = &zero, 1, false
	first, err := NewEmbeddingLlamaWithConfig(context.Background(), cache, cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer first.Close()
	second, err := NewEmbeddingLlamaWithConfig(context.Background(), cache, cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer second.Close()
	var wg sync.WaitGroup
	for range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			vectors, err := first.Embed(context.Background(), []string{"Concurrent embedding lifecycle validation."})
			if err != nil {
				t.Error(err)
				return
			}
			if len(vectors) != 1 || len(vectors[0]) != 1024 {
				t.Error("unexpected dimensions")
			}
		}()
	}
	wg.Wait()
	if err := first.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := first.Embed(context.Background(), []string{"closed"}); err == nil {
		t.Fatal("embedding after Close succeeded")
	}
	if err := second.ValidateEmbedding(context.Background()); err != nil {
		t.Fatalf("closing first engine invalidated second engine: %v", err)
	}
	if err := second.Close(); err != nil {
		t.Fatal(err)
	}
	if err := second.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestDefaultEmbeddingIntegration(t *testing.T) {
	cache := os.Getenv("LUCIEN_TEST_CACHE")
	if cache == "" {
		t.Skip("set LUCIEN_TEST_CACHE to the populated default model cache")
	}
	cfg := config.DefaultEmbeddingConfig()
	zero := int32(0)
	cfg.GPULayers, cfg.Threads, cfg.AdaptiveResources = &zero, 1, false
	engine, err := NewEmbeddingLlamaWithConfig(context.Background(), cache, cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer engine.Close()
	texts := []string{"The cat sits on the mat.", "A database stores application data."}
	vectors, err := engine.Embed(context.Background(), texts)
	if err != nil {
		t.Fatal(err)
	}
	if len(vectors) != 2 {
		t.Fatalf("got %d vectors", len(vectors))
	}
	for _, vector := range vectors {
		if len(vector) != 1024 {
			t.Fatalf("embedding dimension %d", len(vector))
		}
		var norm float64
		for _, value := range vector {
			if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
				t.Fatal("non-finite vector")
			}
			norm += float64(value) * float64(value)
		}
		if math.Abs(norm-1) > 0.00001 {
			t.Fatalf("squared norm %g", norm)
		}
	}
	if output := os.Getenv("LUCIEN_TEST_REFERENCE_OUTPUT"); output != "" {
		data, err := json.Marshal(vectors)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(output, data, 0600); err != nil {
			t.Fatal(err)
		}
	}
	if reference := os.Getenv("LUCIEN_TEST_EMBEDDING_REFERENCE"); reference != "" {
		data, err := os.ReadFile(reference)
		if err != nil {
			t.Fatal(err)
		}
		var expected [][]float32
		if err := json.Unmarshal(data, &expected); err != nil {
			t.Fatal(err)
		}
		if len(expected) != len(vectors) {
			t.Fatal("reference vector count differs")
		}
		var maximum float64
		for i, vector := range vectors {
			if len(expected[i]) != len(vector) {
				t.Fatal("reference dimensions differ")
			}
			for j, value := range vector {
				maximum = math.Max(maximum, math.Abs(float64(value)-float64(expected[i][j])))
			}
		}
		t.Logf("maximum embedding component difference from v0.4.x: %g", maximum)
		if maximum > 0.00001 {
			t.Fatal("embeddings diverge from v0.4.x")
		}
	}
	query, err := engine.EmbedQuery(context.Background(), texts[0])
	if err != nil {
		t.Fatal(err)
	}
	if len(query) != len(vectors[0]) {
		t.Fatal("query dimensions differ")
	}
	for i, value := range query {
		if math.Abs(float64(value)-float64(vectors[0][i])) > 0.00001 {
			t.Fatal("query differs from document for default empty instruction")
		}
	}
	if err := engine.ValidateEmbedding(context.Background()); err != nil {
		t.Fatal(err)
	}
}
