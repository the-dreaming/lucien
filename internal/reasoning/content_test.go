package reasoning

import "testing"

func TestContent(t *testing.T) {
	for _, tc := range []struct{ name, text, want string }{
		{"empty", "", ""},
		{"no-tags", "  Answer.\n", "  Answer.\n"},
		{"think", "<think>Compute.</think>\n4", "4"},
		{"multiline", "<think>First\nsecond</think>\n Answer. ", "Answer."},
		{"reasoning", "<reasoning>hidden</reasoning> Answer", "Answer"},
		{"scratchpad", "<scratchpad>hidden</scratchpad>Answer", "Answer"},
		{"thought", "<thought>hidden</thought>Answer", "Answer"},
		{"internal", "<internal>hidden</internal>Answer", "Answer"},
		{"multiple", "<think>first</think>A<think>second</think>B", "AB"},
		{"mixed", "<internal>one</internal>A<reasoning>two</reasoning>B", "AB"},
		{"only-thinking", " <think>hidden</think> ", ""},
		{"empty-block", "<think></think>Answer", "Answer"},
		{"truncated", "<think>Compute 2 + 2.", "<think>Compute 2 + 2."},
		{"truncated-whitespace", "  <think>hidden\n", "  <think>hidden\n"},
		{"orphan-close", "hidden</think> Answer", "hidden</think> Answer"},
		{"complete-then-truncated", "<think>one</think> A <think>two", "A <think>two"},
		{"unknown-tag", "<custom>hidden</custom> Answer", "<custom>hidden</custom> Answer"},
		{"case-sensitive", "<THINK>hidden</THINK> Answer", "<THINK>hidden</THINK> Answer"},
		{"unicode", "<think>raciocínio</think> Olá!", "Olá!"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := Content(tc.text); got != tc.want {
				t.Fatalf("Content(%q) = %q, want %q", tc.text, got, tc.want)
			}
		})
	}
}
