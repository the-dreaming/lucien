package model

import (
	"regexp/syntax"
	"testing"
)

func TestOutputGrammarAnchors(t *testing.T) {
	for _, tc := range []struct {
		name, pattern string
		pieces        []string
		complete      bool
	}{
		{"anchored", `^(yes|no)$`, []string{"y", "es"}, true},
		{"trailing-text", `^yes$`, []string{"yes", "!"}, false},
		{"leading-text", `^yes$`, []string{" yes"}, false},
		{"begin-not-middle", `a^b`, []string{"a", "b"}, false},
		{"end-not-middle", `a$b`, []string{"ab"}, false},
		{"end-across-tokens", `a$b`, []string{"a", "b"}, false},
		{"empty", `^$`, nil, true},
		{"nonempty-required", `^a$`, nil, false},
		{"text-anchors", `\Ayes\z`, []string{"ye", "s"}, true},
		{"multiline", `(?m)^a$\n^b$`, []string{"a", "\n", "b"}, true},
		{"word-boundary", `\byes\b`, []string{"ye", "s"}, true},
		{"boundary-not-middle", `y\bes`, []string{"y", "es"}, false},
		{"nonword-boundary", `y\Bes`, []string{"y", "es"}, true},
		{"alternative", `(^yes$|^no$)`, []string{"no"}, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			expression, err := syntax.Parse(tc.pattern, syntax.Perl)
			if err != nil {
				t.Fatal(err)
			}
			program, err := syntax.Compile(expression.Simplify())
			if err != nil {
				t.Fatal(err)
			}
			grammar := outputGrammar{program: program}
			cursor := grammar.start()
			for _, piece := range tc.pieces {
				cursor = grammar.advance(cursor, piece)
			}
			if got := grammar.complete(cursor); got != tc.complete {
				t.Fatalf("complete=%t, want %t", got, tc.complete)
			}
		})
	}
}

func TestOutputGrammarTracksTokenPrefixes(t *testing.T) {
	expression, err := syntax.Parse(`\{"text":"[^"]*"\}`, syntax.Perl)
	if err != nil {
		t.Fatal(err)
	}
	program, err := syntax.Compile(expression.Simplify())
	if err != nil {
		t.Fatal(err)
	}
	grammar := outputGrammar{program: program}
	states := grammar.start()
	if next := grammar.advance(states, "Explanation:"); len(next.states) != 0 {
		t.Fatalf("unexpected prose was accepted")
	}
	for _, piece := range []string{"{\"text\"", ":\"\xc3", "\xa7", "\"}"} {
		states = grammar.advance(states, piece)
		if len(states.states) == 0 {
			t.Fatalf("prefix rejected at %q", piece)
		}
	}
	if !grammar.complete(states) || len(grammar.advance(states, "extra").states) != 0 {
		t.Fatal("expected a complete response and rejection of trailing text")
	}
}
