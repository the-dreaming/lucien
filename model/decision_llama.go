package model

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"sync"

	llama "github.com/the-dreaming/go-llama/pkg/llamacpp"
	"github.com/the-dreaming/go-llama/pkg/llamacpp/schema"
	"github.com/the-dreaming/go-llama/pkg/llamacpp/store"
	llamasys "github.com/the-dreaming/go-llama/sys/llamacpp"
	"github.com/the-dreaming/lucien/config"
	"github.com/the-dreaming/lucien/resources"
)

type LayaDecider struct {
	lifecycle   sync.RWMutex
	closed      bool
	contextSize uint32
	runtime     *llama.Llama
	name        string
	threads     int32
	layers      *int32
	adaptive    bool
}

var _ Decider = (*LayaDecider)(nil)

func NewLayaDeciderWithConfig(ctx context.Context, directory string, cfg config.DecisionConfig) (*LayaDecider, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if err := os.MkdirAll(directory, 0700); err != nil {
		return nil, err
	}
	client, err := store.NewClient()
	if err != nil {
		return nil, err
	}
	name, err := client.GetDestPath(cfg.URI)
	if err != nil {
		return nil, fmt.Errorf("resolve decision model path: %w", err)
	}
	runtime, err := llama.New(directory)
	if err != nil {
		return nil, err
	}
	layers := cfg.GPULayers
	if cfg.AdaptiveResources && (layers == nil || *layers < 0) {
		n := resources.ConservativeGPULayers
		layers = &n
	}
	if _, err := prepareModel(ctx, runtime, modelSpecification{name: name, url: cfg.URI, sha256: cfg.SHA256, gpuLayers: layers, adaptive: cfg.AdaptiveResources, threads: cfg.Threads}); err != nil {
		runtime.Close()
		return nil, err
	}
	contextSize := cfg.ContextSize
	if contextSize == 0 {
		contextSize = 512
	}
	err = runtime.WithModel(ctx, schema.LoadModelRequest{Name: name, Layers: layers}, func(_ context.Context, task *llama.Task) error {
		task.CachedModel().Lock()
		defer task.CachedModel().Unlock()
		if err := validateLayaModel(task.Model()); err != nil {
			return err
		}
		return validateLayaContextSize(contextSize, task.Model().ContextSize())
	})
	if err != nil {
		runtime.Close()
		return nil, fmt.Errorf("validate decision model: %w", err)
	}
	return &LayaDecider{runtime: runtime, name: name, threads: cfg.Threads, layers: layers, adaptive: cfg.AdaptiveResources, contextSize: contextSize}, nil
}

func (engine *LayaDecider) Close() error {
	engine.lifecycle.Lock()
	defer engine.lifecycle.Unlock()
	if engine.closed {
		return nil
	}
	engine.closed = true
	return engine.runtime.Close()
}

func (engine *LayaDecider) Decide(ctx context.Context, request DecisionRequest) (_ DecisionResult, err error) {
	if err := ctx.Err(); err != nil {
		return DecisionResult{}, err
	}
	if err := validateLayaRequest(request); err != nil {
		return DecisionResult{}, err
	}
	engine.lifecycle.RLock()
	defer engine.lifecycle.RUnlock()
	if engine.closed {
		return DecisionResult{}, errors.New("decision runtime is closed")
	}
	if err := ctx.Err(); err != nil {
		return DecisionResult{}, err
	}
	observation := newOperationObservation("decision", engine.name, len(request.Questions))
	defer func() { observation.finish(err) }()
	threads := engine.threads
	if engine.adaptive {
		observation.startAcquisition()
		budget, release, acquireErr := resources.Acquire(ctx, threads)
		observation.finishAcquisition()
		if acquireErr != nil {
			return DecisionResult{}, acquireErr
		}
		defer release()
		threads = budget.Threads
		logResourceBudget(observation.id, "decision", engine.name, budget, engine.threads, engine.layers, true)
	}
	var threadParam *int32
	if threads > 0 {
		threadParam = &threads
	}
	contextSize := engine.contextSize
	embeddings := true
	observation.startInference()
	defer observation.stopInference()
	var result DecisionResult
	err = engine.runtime.WithContext(ctx, schema.ContextRequest{LoadModelRequest: schema.LoadModelRequest{Name: engine.name, Layers: engine.layers}, ContextSize: &contextSize, BatchSize: &contextSize, UBatchSize: &contextSize, Embeddings: &embeddings, Threads: threadParam}, func(ctx context.Context, task *llama.Task) error {
		task.CachedModel().Lock()
		defer task.CachedModel().Unlock()
		m := task.Model()
		if task.Context().NEmbdOut() != 3 {
			return errors.New("unexpected Laya output dimension")
		}
		for _, question := range request.Questions {
			if e := ctx.Err(); e != nil {
				return e
			}
			answer, e := evaluateLayaQuestion(ctx, m, task.Context(), request.State, question, contextSize)
			if e != nil {
				return fmt.Errorf("decision question %q: %w", question.ID, e)
			}
			result.Answers = append(result.Answers, answer)
		}
		return nil
	})
	if err != nil {
		return DecisionResult{}, err
	}
	return result, nil
}

func validateLayaContextSize(size uint32, modelSize int32) error {
	if modelSize <= 0 {
		return errors.New("decision model has no valid context length")
	}
	if size > uint32(modelSize) {
		return fmt.Errorf("decision context size %d exceeds model limit %d", size, modelSize)
	}
	return nil
}

type layaModelMetadata interface {
	MetaValue(string) (string, error)
	MetaCount() int
	MetaKey(int) (string, error)
}

func validateLayaModel(metadata layaModelMetadata) error {
	kind, err := metadata.MetaValue("modern-bert.decision.type")
	if errors.Is(err, llamasys.ErrKeyNotFound) {
		return errors.New("decision model must be a Laya GGUF")
	}
	if err != nil {
		return fmt.Errorf("read decision model type: %w", err)
	}
	if kind != "laya" {
		return fmt.Errorf("unsupported decision model type %q: expected laya", kind)
	}
	for i := 0; i < metadata.MetaCount(); i++ {
		key, err := metadata.MetaKey(i)
		if err != nil {
			return fmt.Errorf("read decision metadata: %w", err)
		}
		if strings.HasPrefix(key, "modern-bert.decision.score_bias.") {
			return errors.New("Laya score bias metadata is not supported")
		}
	}
	return nil
}

func layaToken(m *llamasys.Model, key string) (llamasys.Token, error) {
	value, err := m.MetaValue("tokenizer.ggml." + key + "_token_id")
	if err != nil {
		return 0, err
	}
	id, err := strconv.ParseInt(value, 10, 32)
	if err != nil || id < 0 {
		return 0, fmt.Errorf("invalid %s token ID", key)
	}
	return llamasys.Token(id), nil
}

func layaTemperature(m *llamasys.Model, typ string, n int) (float64, error) {
	bucket := ""
	switch {
	case n == 2:
		bucket = "2"
	case n <= 5:
		bucket = "3_5"
	case n <= 10:
		bucket = "6_10"
	default:
		bucket = "11"
	}
	base := "modern-bert.decision.temperature." + typ
	value, err := m.MetaValue(base + "." + bucket)
	if err != nil {
		value, err = m.MetaValue(base)
	}
	if errors.Is(err, llamasys.ErrKeyNotFound) {
		return 1, nil
	}
	if err != nil {
		return 0, fmt.Errorf("read temperature for %s: %w", typ, err)
	}
	t, err := strconv.ParseFloat(value, 64)
	if err != nil || t <= 0 || math.IsNaN(t) || math.IsInf(t, 0) {
		return 0, errors.New("invalid decision temperature")
	}
	return t, nil
}

func fitLayaHead(tokens *[]llamasys.Token, markers []int, maxHead int, sep, mask llamasys.Token) error {
	if maxHead < 16 || len(markers) == 0 {
		return errors.New("invalid Laya head budget")
	}
	source := *tokens
	if markers[0] < 2 || markers[0] >= len(source) || source[markers[0]-1] != sep {
		return errors.New("invalid Laya prompt layout")
	}
	for i, marker := range markers {
		if marker < 0 || marker >= len(source) || (i > 0 && marker <= markers[i-1]) || source[marker] != mask {
			return errors.New("invalid Laya option marker")
		}
	}
	end := len(source)
	for i := markers[len(markers)-1] + 1; i < len(source); i++ {
		if source[i] == sep {
			end = i
			break
		}
	}
	options := make([][]llamasys.Token, len(markers))
	totalOptions := 0
	for i, marker := range markers {
		stop := end
		if i+1 < len(markers) {
			stop = markers[i+1]
		}
		options[i] = append([]llamasys.Token(nil), source[marker:stop]...)
		if len(options[i]) == 0 || options[i][0] != mask {
			return errors.New("invalid Laya option marker")
		}
		if len(options[i]) > 49 {
			options[i] = options[i][:49]
		}
		totalOptions += len(options[i])
	}
	setMax := func(max int) {
		totalOptions = 0
		for i := range options {
			if len(options[i]) > max {
				options[i] = options[i][:max]
			}
			totalOptions += len(options[i])
		}
	}
	if totalOptions+16 > maxHead {
		setMax(max(4, (maxHead-min(maxHead, 16))/len(options)))
	}
	questionMax := max(8, maxHead-min(maxHead, totalOptions))
	out := make([]llamasys.Token, 0, len(source))
	out = append(out, source[0])
	questionEnd := min(markers[0]-1, 1+questionMax)
	out = append(out, source[1:questionEnd]...)
	out = append(out, sep)
	newMarkers := make([]int, len(markers))
	for i, option := range options {
		newMarkers[i] = len(out)
		out = append(out, option...)
	}
	out = append(out, source[end:]...)
	copy(markers, newMarkers)
	*tokens = out
	return nil
}

func evaluateLayaQuestion(ctx context.Context, m *llamasys.Model, c *llamasys.Context, state string, q DecisionQuestion, contextSize uint32) (DecisionAnswer, error) {
	bos, err := layaToken(m, "bos")
	if err != nil {
		return DecisionAnswer{}, err
	}
	sep, err := layaToken(m, "eos")
	if err != nil {
		return DecisionAnswer{}, err
	}
	mask, err := layaToken(m, "mask")
	if err != nil {
		return DecisionAnswer{}, err
	}
	typ := string(q.Type)
	column := 0
	options := q.Options
	if q.Type == DecisionScore {
		column = 1
	}
	if q.Type == DecisionBoolean {
		typ = "noul"
		column = 2
		options = []DecisionOption{{Key: "false", Description: "no, the statement does not hold"}, {Key: "true", Description: "yes, the statement holds"}}
	}
	temperature, err := layaTemperature(m, typ, len(options))
	if err != nil {
		return DecisionAnswer{}, err
	}
	var tokens []llamasys.Token
	tokens = append(tokens, bos)
	appendText := func(s string) error {
		t, e := m.Tokenize(s, llamasys.TokenizeOptions{})
		if e == nil {
			tokens = append(tokens, t...)
		}
		return e
	}
	if err = appendText(typ + " question: " + q.Instructions); err != nil {
		return DecisionAnswer{}, err
	}
	tokens = append(tokens, sep)
	markers := make([]int, 0, len(options))
	for i, opt := range options {
		markers = append(markers, len(tokens))
		tokens = append(tokens, mask)
		label := opt.Key
		if q.Type == DecisionScore {
			label = fmt.Sprintf("level %d", i)
		}
		if strings.TrimSpace(opt.Description) != "" {
			label += ": " + opt.Description
		}
		optionStart := len(tokens)
		if err = appendText(" " + label); err != nil {
			return DecisionAnswer{}, err
		}
		if len(tokens)-optionStart > 48 {
			return DecisionAnswer{}, errors.New("decision option exceeds 48 token budget")
		}
	}
	maxHeadText, err := m.MetaValue("modern-bert.decision.max_head_tokens")
	if err != nil {
		return DecisionAnswer{}, err
	}
	maxHead, err := strconv.Atoi(maxHeadText)
	if err != nil || maxHead <= 0 {
		return DecisionAnswer{}, errors.New("invalid Laya head budget")
	}
	if err := fitLayaHead(&tokens, markers, maxHead, sep, mask); err != nil {
		return DecisionAnswer{}, err
	}
	tokens = append(tokens, sep)
	if err = appendText(state); err != nil {
		return DecisionAnswer{}, err
	}
	tokens = append(tokens, sep)
	if uint64(len(tokens)) > uint64(contextSize) {
		return DecisionAnswer{}, fmt.Errorf("decision input exceeds %d token budget", contextSize)
	}
	batch, err := llamasys.NewBatch(int32(len(tokens)), 1)
	if err != nil {
		return DecisionAnswer{}, err
	}
	defer batch.Close()
	for i, tok := range tokens {
		if err = ctx.Err(); err != nil {
			return DecisionAnswer{}, err
		}
		if err = batch.Add(tok, int32(i), 0, true); err != nil {
			return DecisionAnswer{}, err
		}
	}
	if err = batch.Encode(c); err != nil {
		return DecisionAnswer{}, err
	}
	scores := make([]float32, len(markers))
	for i, index := range markers {
		v, e := c.GetEmbeddings(int32(index))
		if e != nil {
			return DecisionAnswer{}, e
		}
		if len(v) != 3 {
			return DecisionAnswer{}, errors.New("unexpected Laya output length")
		}
		scores[i] = v[column]
	}
	prob, err := decisionProbabilities(scores, temperature)
	if err != nil {
		return DecisionAnswer{}, err
	}
	best := 0
	for i := 1; i < len(prob); i++ {
		if prob[i] > prob[best] {
			best = i
		}
	}
	answer := DecisionAnswer{QuestionID: q.ID, Probabilities: prob, Choice: options[best].Key}
	if q.Type == DecisionScore {
		score := 0.0
		for i, p := range prob {
			score += float64(i) * p
		}
		answer.Score = &score
	}
	return answer, nil
}
