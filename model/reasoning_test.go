package model

import (
	"testing"

	llama "github.com/the-dreaming/go-llama/pkg/llamacpp"
	"github.com/the-dreaming/lucien/internal/reasoning"
)

func TestReasoningContentMatchesPreviousParser(t *testing.T) {
	inputs := []string{"", "  Answer.\n", "hidden</think> Answer", "<custom>hidden</custom>", "<think>outer<reasoning>inner</reasoning></think> Answer"}
	for _, tag := range []string{"think", "reasoning", "scratchpad", "thought", "internal"} {
		open, close := "<"+tag+">", "</"+tag+">"
		inputs = append(inputs,
			open+"hidden"+close+" Answer",
			open+"first\nsecond"+close+"\nOlá! ",
			open+close+" Answer",
			open+"hidden",
			"  "+open+"hidden\n",
			open+"first"+close+" A "+open+"second",
			open+"first"+close+" A "+open+"second"+close+" B",
		)
	}
	for _, input := range inputs {
		if got, want := reasoning.Content(input), llama.ParseReasoning(input).Content; got != want {
			t.Errorf("input=%q: Content=%q, previous parser=%q", input, got, want)
		}
	}
}
