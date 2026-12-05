package config

import "testing"

func TestEmbeddingResourceValidation(t *testing.T) {
	cfg := DefaultEmbeddingConfig()
	cfg.AdaptiveResources = true
	cfg.Threads = -1
	if err := cfg.Validate(); err == nil {
		t.Fatal("accepted negative thread count")
	}
	cfg.Threads = 2
	layers := int32(-2)
	cfg.GPULayers = &layers
	if err := cfg.Validate(); err == nil {
		t.Fatal("accepted invalid GPU layer count")
	}
	layers = 0
	if err := cfg.Validate(); err != nil {
		t.Fatal(err)
	}
}

func TestDefaultEmbeddingHasNoApplicationInstruction(t *testing.T) {
	cfg := DefaultEmbeddingConfig()
	if cfg.QueryInstruction != "" {
		t.Fatalf("unexpected default query instruction: %q", cfg.QueryInstruction)
	}
	cfg.QueryInstruction = "application-specific prefix: "
	if err := cfg.Validate(); err != nil {
		t.Fatal(err)
	}
}
