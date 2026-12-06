package reasoning

import (
	"regexp"
	"strings"
)

var blockPatterns = []*regexp.Regexp{
	regexp.MustCompile(`(?s)<think>.*?</think>`),
	regexp.MustCompile(`(?s)<reasoning>.*?</reasoning>`),
	regexp.MustCompile(`(?s)<scratchpad>.*?</scratchpad>`),
	regexp.MustCompile(`(?s)<thought>.*?</thought>`),
	regexp.MustCompile(`(?s)<internal>.*?</internal>`),
}

// Content removes complete reasoning blocks, preserving incomplete blocks.
// Whitespace is trimmed only when at least one complete block was removed.
func Content(text string) string {
	remaining := text
	for _, pattern := range blockPatterns {
		remaining = pattern.ReplaceAllString(remaining, "")
	}
	if remaining != text {
		return strings.TrimSpace(remaining)
	}
	return text
}
