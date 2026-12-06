package model

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"testing"

	"github.com/the-dreaming/lucien/config"
)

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
