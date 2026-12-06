package model

import (
	"encoding/json"
	"os"
	"testing"

	"github.com/the-dreaming/lucien/internal/reasoning"
)

func TestReasoningContentMatchesReferenceContract(t *testing.T) {
	// Captured from origin/v0.4.x (05bc148) using go-llama v0.1.0.
	data, err := os.ReadFile("testdata/reasoning-v04.json")
	if err != nil {
		t.Fatal(err)
	}
	var fixtures []struct {
		Input   string `json:"input"`
		Content string `json:"content"`
	}
	if err := json.Unmarshal(data, &fixtures); err != nil {
		t.Fatal(err)
	}
	if len(fixtures) != 40 {
		t.Fatalf("expected 40 reference cases, got %d", len(fixtures))
	}
	for _, fixture := range fixtures {
		if got := reasoning.Content(fixture.Input); got != fixture.Content {
			t.Errorf("input=%q: Content=%q, v0.4.x=%q", fixture.Input, got, fixture.Content)
		}
	}
}
