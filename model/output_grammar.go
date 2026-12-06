package model

import (
	"context"
	"fmt"
	"math"
	"regexp/syntax"
	"sort"
	"unicode/utf8"

	llama "github.com/the-dreaming/go-llama/pkg/llamacpp"
	llamasys "github.com/the-dreaming/go-llama/sys/llamacpp"
)

// A flat response schema can be expressed as a regular language over token bytes.
// The grammar runs before token selection and accepts only prefixes that can finish.
type outputGrammar struct {
	program *syntax.Prog
}

type grammarCursor struct {
	states   []uint32
	previous rune
}

type constrainedGenerator struct {
	engine  *Llama
	grammar outputGrammar
}

func (engine *Llama) WithOutputGrammar(pattern string) (Generator, error) {
	expression, err := syntax.Parse(pattern, syntax.Perl)
	if err != nil {
		return nil, err
	}
	program, err := syntax.Compile(expression.Simplify())
	if err != nil {
		return nil, err
	}
	return constrainedGenerator{engine: engine, grammar: outputGrammar{program: program}}, nil
}

func (generator constrainedGenerator) Generate(ctx context.Context, prompt string) (string, error) {
	return generator.engine.generate(ctx, prompt, &generator.grammar)
}

func (grammar outputGrammar) closure(states []uint32) []uint32 {
	var result []uint32
	seen := make(map[uint32]bool)
	for len(states) > 0 {
		state := states[len(states)-1]
		states = states[:len(states)-1]
		if seen[state] {
			continue
		}
		seen[state] = true
		instruction := grammar.program.Inst[state]
		switch instruction.Op {
		case syntax.InstAlt, syntax.InstAltMatch:
			states = append(states, instruction.Out, instruction.Arg)
		case syntax.InstCapture, syntax.InstNop:
			states = append(states, instruction.Out)
		case syntax.InstFail:
		default:
			result = append(result, state)
		}
	}
	return result
}

func (grammar outputGrammar) boundary(states []uint32, before, after rune) []uint32 {
	var result []uint32
	seen := make(map[uint32]bool)
	pending := append([]uint32(nil), states...)
	context := syntax.EmptyOpContext(before, after)
	for len(pending) > 0 {
		state := pending[len(pending)-1]
		pending = pending[:len(pending)-1]
		if seen[state] {
			continue
		}
		seen[state] = true
		instruction := grammar.program.Inst[state]
		switch instruction.Op {
		case syntax.InstAlt, syntax.InstAltMatch:
			pending = append(pending, instruction.Out, instruction.Arg)
		case syntax.InstCapture, syntax.InstNop:
			pending = append(pending, instruction.Out)
		case syntax.InstEmptyWidth:
			required := syntax.EmptyOp(instruction.Arg)
			if context&required == required {
				pending = append(pending, instruction.Out)
			}
		case syntax.InstFail:
		default:
			result = append(result, state)
		}
	}
	return result
}

func (grammar outputGrammar) start() grammarCursor {
	return grammarCursor{states: grammar.closure([]uint32{uint32(grammar.program.Start)}), previous: -1}
}

func (grammar outputGrammar) advance(cursor grammarCursor, piece string) grammarCursor {
	for index := 0; index < len(piece); index++ {
		current := rune(piece[index])
		var next []uint32
		for _, state := range grammar.boundary(cursor.states, cursor.previous, current) {
			instruction := grammar.program.Inst[state]
			if instruction.Op >= syntax.InstRune && instruction.Op <= syntax.InstRuneAnyNotNL && instruction.MatchRune(rune(piece[index])) {
				next = append(next, instruction.Out)
			}
		}
		cursor.states = grammar.closure(next)
		cursor.previous = current
		if len(cursor.states) == 0 {
			break
		}
	}
	return cursor
}

func (grammar outputGrammar) complete(cursor grammarCursor) bool {
	for _, state := range grammar.boundary(cursor.states, cursor.previous, -1) {
		if grammar.program.Inst[state].Op == syntax.InstMatch {
			return true
		}
	}
	return false
}

func (grammar outputGrammar) sample(ctx context.Context, task *llama.Task, states grammarCursor, pieces map[llamasys.Token]string) (llamasys.Token, string, grammarCursor, error) {
	logits, err := task.Context().GetLogits(-1)
	if err != nil {
		return 0, "", grammarCursor{}, err
	}

	best := 0
	for index := range logits {
		if logits[index] > logits[best] {
			best = index
		}
	}
	try := func(index int) (string, grammarCursor) {
		token := llamasys.Token(index)
		if task.Model().IsEOG(token) || math.IsInf(float64(logits[index]), -1) {
			return "", grammarCursor{}
		}
		piece, cached := pieces[token]
		if !cached {
			piece, _ = task.Model().Detokenize([]llamasys.Token{token}, llamasys.DefaultDetokenizeOptions())
			pieces[token] = piece
		}
		if piece == "" {
			return "", grammarCursor{}
		}
		return piece, grammar.advance(states, piece)
	}
	if piece, next := try(best); len(next.states) > 0 {
		return llamasys.Token(best), piece, next, nil
	}
	order := make([]int, len(logits))
	for index := range order {
		order[index] = index
	}
	sort.Slice(order, func(i, j int) bool { return logits[order[i]] > logits[order[j]] })
	for _, index := range order {
		if err := ctx.Err(); err != nil {
			return 0, "", grammarCursor{}, err
		}
		if piece, next := try(index); len(next.states) > 0 {
			return llamasys.Token(index), piece, next, nil
		}
	}
	return 0, "", grammarCursor{}, fmt.Errorf("no token matches the output grammar")
}

func (grammar outputGrammar) generate(ctx context.Context, task *llama.Task, promptTokens int, outputTokens *int64) (string, error) {
	states := grammar.start()
	pieces := make(map[llamasys.Token]string)
	var output []byte
	if grammar.complete(states) {
		return "", nil
	}
	for index := 0; index < chatOutputTokens; index++ {
		if err := ctx.Err(); err != nil {
			return "", err
		}
		token, piece, next, err := grammar.sample(ctx, task, states, pieces)
		if err != nil {
			return "", err
		}
		*outputTokens++
		output = append(output, piece...)
		states = next
		if grammar.complete(states) {
			if !utf8.Valid(output) {
				return "", fmt.Errorf("constrained output is not valid UTF-8")
			}
			return string(output), nil
		}
		batch, err := llamasys.BatchFromTokens([]llamasys.Token{token}, int32(promptTokens+index), 0, true)
		if err != nil {
			return "", err
		}
		err = batch.Decode(task.Context())
		batch.Close()
		if err != nil {
			return "", err
		}
	}
	return "", ErrOutputBudget
}
