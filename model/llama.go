package model

import (
	"context"
	"errors"
	"fmt"
	native "github.com/the-dreaming/lucien/internal/llamaruntime"
	"log"
	"math"
	"os"
	"strings"
	"unicode/utf8"

	appconfig "github.com/the-dreaming/lucien/config"

	"github.com/the-dreaming/lucien/internal/llmusage"
	"github.com/the-dreaming/lucien/internal/modelcache"
	"github.com/the-dreaming/lucien/internal/reasoning"
	"github.com/the-dreaming/lucien/resources"
)

const (
	chatContextSize   = 32768
	chatBatchSize     = appconfig.LocalGenerationBatchSize
	chatOutputTokens  = 4096
	embedContextSize  = 512
	maximumEmbedChars = 1400
)

type generationLayerPolicy interface {
	Layers(context.Context) (int32, error)
}

type Llama struct {
	operation         chan struct{}
	closed            bool
	runtime           *native.Runtime
	chatName          string
	chatSHA256        string
	chatThreads       *int32
	chatLayers        *int32
	gpuProfile        generationLayerPolicy
	adaptiveResources bool
	chatMicroBatch    uint32
	embedName         string
	embedSHA256       string
	pooling           string
	queryInstruction  string
	embedThreads      *int32
	embedLayers       *int32
	embedGPUProfile   generationLayerPolicy
	embedAdaptive     bool
	chatLoadPending   bool
	embedLoadPending  bool
	sharedLayers      *int32
	sharedLoadPending bool
}

var _ Embedder = (*Llama)(nil)
var _ Generator = (*Llama)(nil)

func NewLlama(ctx context.Context, directory string) (*Llama, error) {
	config := appconfig.Default()
	generation := appconfig.DefaultGenerationConfig()
	config.Generation = &generation
	return NewLlamaWithConfig(ctx, directory, config)
}

func NewEmbeddingLlama(ctx context.Context, directory string) (*Llama, error) {
	return NewEmbeddingLlamaWithConfig(ctx, directory, appconfig.DefaultEmbeddingConfig())
}

func NewEmbeddingLlamaWithConfig(ctx context.Context, directory string, config appconfig.EmbeddingConfig) (*Llama, error) {
	if err := config.Validate(); err != nil {
		return nil, err
	}
	return newLlama(ctx, directory, &config, nil)
}

func NewLlamaWithConfig(ctx context.Context, directory string, config appconfig.Config) (*Llama, error) {
	if err := config.Validate(); err != nil {
		return nil, err
	}
	engine, err := newLlama(ctx, directory, &config.Embedding, config.Generation)
	if err != nil {
		return nil, err
	}
	if config.Generation != nil && config.Generation.AdaptiveResources {
		engine.EnableAdaptiveGeneration(ctx, config.Generation.GPULayers)
	}
	return engine, nil
}

func NewGenerationLlamaWithConfig(ctx context.Context, directory string, config appconfig.GenerationConfig) (*Llama, error) {
	if err := config.Validate(); err != nil {
		return nil, err
	}
	engine, err := newLlama(ctx, directory, nil, &config)
	if err != nil {
		return nil, err
	}
	if config.AdaptiveResources {
		engine.EnableAdaptiveGeneration(ctx, config.GPULayers)
	}
	return engine, nil
}

type modelSpecification struct {
	embedding              bool
	name                   string
	url                    string
	sha256                 string
	gpuLayers              *int32
	adaptive               bool
	threads                int32
	profile                generationLayerPolicy
	newProfile             func(context.Context) generationLayerPolicy
	sharedPreviouslyLoaded bool
	previousSharedLayers   *int32
}

func newLlama(ctx context.Context, directory string, embedConfig *appconfig.EmbeddingConfig, generation *appconfig.GenerationConfig) (*Llama, error) {
	if err := os.MkdirAll(directory, 0700); err != nil {
		return nil, err
	}
	runtime, err := native.New(directory)
	if err != nil {
		return nil, err
	}
	engine := &Llama{runtime: runtime, operation: make(chan struct{}, 1)}
	engine.operation <- struct{}{}
	var specifications []modelSpecification
	if embedConfig != nil {
		engine.embedName = embedConfig.Name()
		engine.pooling = embedConfig.Pooling
		engine.queryInstruction = embedConfig.QueryInstruction
		engine.embedAdaptive = embedConfig.AdaptiveResources
		engine.embedLayers = embedConfig.GPULayers
		if embedConfig.Threads > 0 {
			threads := embedConfig.Threads
			engine.embedThreads = &threads
		}
		specifications = append(specifications, modelSpecification{embedding: true, name: engine.embedName, url: embedConfig.URI, sha256: embedConfig.SHA256, gpuLayers: engine.embedLayers, adaptive: embedConfig.AdaptiveResources, threads: embedConfig.Threads, newProfile: func(ctx context.Context) generationLayerPolicy {
			return engine.newGPUProfile(ctx, embedConfig.GPULayers)
		}})
	}
	if generation != nil {
		source, err := modelcache.Resolve(generation.URI)
		if err != nil {
			engine.Close()
			return nil, fmt.Errorf("resolve local generation model path: %w", err)
		}
		engine.chatName = source.Name
		if generation.Threads > 0 {
			threads := generation.Threads
			engine.chatThreads = &threads
		}
		engine.chatMicroBatch = generation.MicroBatchSize
		engine.chatLayers = generation.GPULayers
		if generation.AdaptiveResources {
			engine.adaptiveResources = true
		}
		specifications = append(specifications, modelSpecification{
			name: engine.chatName, url: generation.URI, sha256: generation.SHA256, gpuLayers: engine.chatLayers, adaptive: generation.AdaptiveResources, threads: generation.Threads, newProfile: func(ctx context.Context) generationLayerPolicy {
				return engine.newGPUProfile(ctx, generation.GPULayers)
			},
		})
	}
	if err := engine.loadSpecifications(ctx, runtime, specifications, prepareNativeModel); err != nil {
		engine.Close()
		return nil, err
	}
	log.Println("startup: models loaded")
	return engine, nil
}

func (engine *Llama) loadSpecifications(ctx context.Context, runtime modelLoadRuntime, specifications []modelSpecification, prepare func(context.Context, modelLoadRuntime, *modelSpecification) (string, error)) error {
	if engine.sharedModel() && len(specifications) == 2 {
		first, err := modelcache.Resolve(specifications[0].url)
		if err != nil {
			return err
		}
		second, err := modelcache.Resolve(specifications[1].url)
		if err != nil {
			return err
		}
		a, b := specifications[0].sha256, specifications[1].sha256
		if first.URL != second.URL || (a != "" && b != "" && !strings.EqualFold(a, b)) {
			return fmt.Errorf("embedding and generation model cache name %q refers to different sources or checksums", engine.chatName)
		}
		if a == "" {
			specifications[0].sha256 = b
		} else if b == "" {
			specifications[1].sha256 = a
		}
	}
	for i := range specifications {
		specification := &specifications[i]
		if engine.sharedModel() && i > 0 {
			specification.sharedPreviouslyLoaded = true
			specification.previousSharedLayers = engine.sharedLayers
		}
		checksum, err := prepare(ctx, runtime, specification)
		if err != nil {
			return err
		}
		if specification.embedding {
			engine.embedSHA256 = checksum
			engine.embedLayers, engine.embedGPUProfile = specification.gpuLayers, specification.profile
		} else {
			engine.chatSHA256 = checksum
			engine.chatLayers, engine.gpuProfile = specification.gpuLayers, specification.profile
		}
		if engine.sharedModel() {
			engine.sharedLayers = specification.gpuLayers
		}
	}
	return nil
}

func (engine *Llama) sharedModel() bool {
	return engine.chatName != "" && engine.chatName == engine.embedName
}

func (engine *Llama) Embed(ctx context.Context, texts []string) (_ [][]float32, err error) {
	observation := newOperationObservation("embedding", engine.embedName, len(texts))
	defer func() { observation.finish(err) }()
	if engine.embedName == "" {
		return nil, errors.New("local embedding model is not configured")
	}
	if err := engine.beginOperation(ctx); err != nil {
		return nil, err
	}
	defer engine.endOperation()
	if len(texts) == 0 {
		return nil, nil
	}
	threads := engine.embedThreads
	if engine.embedAdaptive {
		var ceiling int32
		if threads != nil {
			ceiling = *threads
		}
		observation.startAcquisition()
		budget, release, err := resources.Acquire(ctx, ceiling)
		observation.finishAcquisition()
		if err != nil {
			return nil, err
		}
		defer release()
		threads = &budget.Threads
		if engine.embedGPUProfile != nil && !engine.sharedModel() {
			if err := engine.adjustModelLayers(resources.WithGPUObservation(ctx, observation.id, "embedding", engine.embedName), observation.id, "embedding", engine.embedName, &engine.embedLayers, &engine.embedLoadPending, engine.embedGPUProfile); err != nil {
				return nil, err
			}
		}
		if engine.sharedModel() {
			if err := engine.selectSharedLayers(resources.WithGPUObservation(ctx, observation.id, "embedding", engine.embedName), engine.runtime, observation.id, "embedding", &engine.embedLayers, engine.embedGPUProfile); err != nil {
				return nil, err
			}
		}
		logResourceBudget(observation.id, "embedding", engine.embedName, budget, ceiling, engine.embedLayers, true)
	}
	if engine.sharedModel() && !engine.embedAdaptive {
		if err := engine.selectSharedLayers(resources.WithGPUObservation(ctx, observation.id, "embedding", engine.embedName), engine.runtime, observation.id, "embedding", &engine.embedLayers, engine.embedGPUProfile); err != nil {
			return nil, err
		}
	}
	inputs := make([]string, len(texts))
	for index := range texts {
		inputs[index] = truncate(texts[index], maximumEmbedChars)
	}
	embeddings := true
	contextSize := uint32(embedContextSize)
	request := native.ContextRequest{LoadModelRequest: native.LoadModelRequest{Name: engine.embedName, Layers: engine.embedLayers}, ContextSize: &contextSize, BatchSize: &contextSize, UBatchSize: &contextSize, Embeddings: &embeddings, Threads: threads}
	var vectors [][]float32
	observation.startInference()
	defer observation.stopInference()
	for index := range texts {
		err := engine.runtime.WithContext(ctx, request, func(_ context.Context, task *native.Task) error {
			task.CachedModel().Lock()
			defer task.CachedModel().Unlock()
			if pooling := task.Context().PoolingType(); engine.pooling != "" && engine.pooling != "auto" && pooling.String() != engine.pooling {
				return fmt.Errorf("embedding model pooling must be %q, got %s", engine.pooling, pooling)
			}
			vector, err := task.Context().Embedding(inputs[index])
			if err != nil {
				return err
			}
			vectors = append(vectors, vector)
			return nil
		})
		if err != nil {
			return nil, err
		}
	}
	return vectors, nil
}

func (engine *Llama) EmbedQuery(ctx context.Context, query string) ([]float32, error) {
	queryInput := engine.queryInstruction + query
	vectors, err := engine.Embed(ctx, []string{queryInput})
	if err != nil {
		return nil, err
	}
	return vectors[0], nil
}

func (engine *Llama) ValidateEmbedding(ctx context.Context) error {
	vectors, err := engine.Embed(ctx, []string{"Lucien embedding validation.", "Semantic retrieval validation."})
	if err != nil {
		return err
	}
	if len(vectors) != 2 || len(vectors[0]) == 0 || len(vectors[0]) != len(vectors[1]) {
		return errors.New("embedding model returned inconsistent vector dimensions")
	}
	different := false
	for vectorIndex, vector := range vectors {
		norm := 0.0
		for _, value := range vector {
			if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
				return errors.New("embedding model returned non-finite values")
			}
			norm += float64(value) * float64(value)
		}
		if norm == 0 {
			return errors.New("embedding model returned a zero vector")
		}
		if vectorIndex == 1 {
			for index := range vector {
				different = different || vector[index] != vectors[0][index]
			}
		}
	}
	if !different {
		return errors.New("embedding model returned identical vectors for different inputs")
	}
	return nil
}

func (engine *Llama) SHA256() string { return engine.embedSHA256 }

func (engine *Llama) GenerationSHA256() string { return engine.chatSHA256 }

func (engine *Llama) EnableAdaptiveGeneration(ctx context.Context, configuredLayers *int32) {
	if err := engine.beginOperation(ctx); err != nil {
		return
	}
	defer engine.endOperation()
	engine.adaptiveResources = true
	if engine.gpuProfile == nil {
		engine.gpuProfile = engine.newGPUProfile(ctx, configuredLayers)
	}
}

func (engine *Llama) newGPUProfile(ctx context.Context, configuredLayers *int32) generationLayerPolicy {
	if configuredLayers != nil && *configuredLayers == 0 {
		return nil
	}
	return newRuntimeGPUProfile(ctx, engine.runtime, configuredLayers)
}

func newRuntimeGPUProfile(ctx context.Context, runtime *native.Runtime, configuredLayers *int32) generationLayerPolicy {
	if configuredLayers != nil && *configuredLayers == 0 {
		return nil
	}
	info := runtime.GPUInfo(ctx)
	layers := int32(-1)
	if configuredLayers != nil {
		layers = *configuredLayers
	}
	name := ""
	if len(info.Devices) > 0 {
		name = info.Devices[0].Name
	}
	return resources.NewGPUProfile(info.Backend, len(info.Devices), name, layers)
}

var ErrOutputBudget = errors.New("generation output exceeded token budget")

func (engine *Llama) Generate(ctx context.Context, prompt string) (string, error) {
	return engine.generate(ctx, prompt, nil)
}

func (engine *Llama) generate(ctx context.Context, prompt string, grammar *outputGrammar) (_ string, err error) {
	observation := newOperationObservation("generation", engine.chatName, 1)
	defer func() { observation.finish(err) }()
	var usage llmusage.Usage
	defer func() { llmusage.Log("local", llmusage.Request{PromptBytes: len(prompt)}, &usage, err) }()
	if engine.chatName == "" {
		return "", errors.New("local generation model is not configured")
	}
	if err := engine.beginOperation(ctx); err != nil {
		return "", err
	}
	defer engine.endOperation()
	contextSize := uint32(chatContextSize)
	batchSize := uint32(chatBatchSize)
	microBatchSize := engine.chatMicroBatch
	if microBatchSize == 0 {
		microBatchSize = batchSize
	}
	threads := engine.chatThreads
	if engine.adaptiveResources {
		var ceiling int32
		if threads != nil {
			ceiling = *threads
		}
		observation.startAcquisition()
		budget, release, err := resources.Acquire(ctx, ceiling)
		observation.finishAcquisition()
		if err != nil {
			return "", err
		}
		defer release()
		threads = &budget.Threads
		if engine.gpuProfile != nil && !engine.sharedModel() {
			if err := engine.adjustModelLayers(resources.WithGPUObservation(ctx, observation.id, "generation", engine.chatName), observation.id, "generation", engine.chatName, &engine.chatLayers, &engine.chatLoadPending, engine.gpuProfile); err != nil {
				return "", err
			}
		}
		if engine.sharedModel() {
			if err := engine.selectSharedLayers(resources.WithGPUObservation(ctx, observation.id, "generation", engine.chatName), engine.runtime, observation.id, "generation", &engine.chatLayers, engine.gpuProfile); err != nil {
				return "", err
			}
		}
		logResourceBudget(observation.id, "generation", engine.chatName, budget, ceiling, engine.chatLayers, true)
	}
	if engine.sharedModel() && !engine.adaptiveResources {
		if err := engine.selectSharedLayers(resources.WithGPUObservation(ctx, observation.id, "generation", engine.chatName), engine.runtime, observation.id, "generation", &engine.chatLayers, engine.gpuProfile); err != nil {
			return "", err
		}
	}
	generatedText := ""
	observation.startInference()
	defer observation.stopInference()
	err = engine.runtime.WithContext(ctx, native.ContextRequest{
		LoadModelRequest: native.LoadModelRequest{Name: engine.chatName, Layers: engine.chatLayers},
		ContextSize:      &contextSize,
		BatchSize:        &batchSize,
		UBatchSize:       &microBatchSize,
		Threads:          threads,
	}, func(ctx context.Context, task *native.Task) error {
		task.CachedModel().Lock()
		defer task.CachedModel().Unlock()
		tokens, err := tokenizeChatPrompt(task.Model(), prompt)
		if err != nil {
			return err
		}
		if len(tokens)+chatOutputTokens > int(contextSize) {
			return fmt.Errorf("generation prompt exceeds context budget: %d tokens", len(tokens))
		}
		if err := decodePrompt(ctx, task, tokens, int(batchSize), &usage.Input); err != nil {
			return err
		}
		if grammar != nil {
			generatedText, err = grammar.generate(ctx, task, len(tokens), &usage.Output)
		} else {
			generatedText, err = sampleResponse(ctx, task, tokens, &usage.Output)
			generatedText = reasoning.Content(generatedText)
		}
		return err
	})
	return generatedText, err
}

func logResourceBudget(requestID uint64, operation, name string, budget resources.Budget, ceiling int32, layers *int32, threadsApplied bool) {
	gpuLayers := "auto"
	if layers != nil {
		gpuLayers = fmt.Sprint(*layers)
	}
	log.Printf("event=adaptive_resource_budget request_id=%d operation=%s model=%q threads=%d threads_ceiling=%d threads_applied=%t available_memory_pct=%d gpu_layers_requested=%s slot_wait_ms=%d sampling_ms=%d", requestID, operation, name, budget.Threads, ceiling, threadsApplied, budget.AvailableMemoryPercent, gpuLayers, budget.SlotWait.Milliseconds(), budget.SamplingDuration.Milliseconds())
}

func (engine *Llama) adjustModelLayers(ctx context.Context, requestID uint64, operation, name string, current **int32, pending *bool, profile generationLayerPolicy) error {
	return adjustModelLayers(ctx, engine.runtime, requestID, operation, name, current, pending, profile)
}

type selectedLayerPolicy int32

func (p selectedLayerPolicy) Layers(context.Context) (int32, error) { return int32(p), nil }

func (engine *Llama) selectSharedLayers(ctx context.Context, runtime offloadRuntime, requestID uint64, operation string, selected **int32, profile generationLayerPolicy) error {
	layers := int32(-1)
	if *selected != nil {
		layers = **selected
	}
	if profile != nil {
		var err error
		layers, err = profile.Layers(ctx)
		if err != nil {
			return err
		}
	}
	if err := adjustModelLayers(ctx, runtime, requestID, operation, engine.chatName, &engine.sharedLayers, &engine.sharedLoadPending, selectedLayerPolicy(layers)); err != nil {
		return err
	}
	*selected = &layers
	return nil
}

type offloadRuntime interface {
	UnloadModel(context.Context, string) (bool, error)
	LoadModel(context.Context, native.LoadModelRequest) (*native.Model, error)
}

func adjustModelLayers(ctx context.Context, runtime offloadRuntime, requestID uint64, operation, name string, current **int32, pending *bool, profile generationLayerPolicy) error {
	layers, err := profile.Layers(ctx)
	if err != nil {
		return err
	}
	if !*pending && ((*current == nil && layers == -1) || (*current != nil && **current == layers)) {
		return nil
	}
	log.Printf("event=gpu_offload_change request_id=%d operation=%s model=%q selected_layers_requested=%d actual_layers=unknown status=requested", requestID, operation, name, layers)
	unloaded, unloadErr := runtime.UnloadModel(ctx, name)
	if unloadErr != nil {
		*pending = true
		log.Printf("event=gpu_offload_unload request_id=%d operation=%s model=%q status=failure", requestID, operation, name)
		return fmt.Errorf("unload local model for GPU adjustment: %w", unloadErr)
	}
	log.Printf("event=gpu_offload_unload request_id=%d operation=%s model=%q status=success unloaded=%t selected_layers_requested=%d actual_layers=unknown", requestID, operation, name, unloaded, layers)
	*pending = true
	log.Printf("event=gpu_model_load request_id=%d operation=%s model=%q selected_layers_requested=%d actual_layers=unknown status=requested", requestID, operation, name, layers)
	_, err = runtime.LoadModel(ctx, native.LoadModelRequest{Name: name, Layers: &layers})
	status := "success"
	if err != nil {
		status = "failure"
	}
	log.Printf("event=gpu_model_load request_id=%d operation=%s model=%q selected_layers_requested=%d actual_layers=unknown status=%s", requestID, operation, name, layers, status)
	if err != nil {
		return fmt.Errorf("load local model for GPU adjustment: %w", err)
	}
	*current = &layers
	*pending = false
	return nil
}

func tokenizeChatPrompt(chatModel *native.Model, prompt string) ([]native.Token, error) {
	const contentMarker = "LucienPromptContent"
	if !chatModel.HasChatTemplate() {
		return nil, errors.New("local generation model has no chat template")
	}
	template, err := native.ApplyTemplateWithModel(chatModel, "", []native.ChatMessage{{Role: "user", Content: contentMarker}}, true)
	if err != nil {
		return nil, fmt.Errorf("apply local generation chat template: %w", err)
	}
	before, after, ok := strings.Cut(template, contentMarker)
	if !ok || strings.Contains(after, contentMarker) {
		return nil, errors.New("local generation model has an unsupported chat template")
	}
	tokenOptions := native.DefaultTokenizeOptions()
	tokenOptions.AddSpecial = true
	tokenOptions.ParseSpecial = true
	prefix, err := chatModel.Tokenize(before, tokenOptions)
	if err != nil {
		return nil, err
	}
	tokenOptions.AddSpecial = false
	tokenOptions.ParseSpecial = false
	content, err := chatModel.Tokenize(prompt, tokenOptions)
	if err != nil {
		return nil, err
	}
	tokenOptions.ParseSpecial = true
	suffix, err := chatModel.Tokenize(after, tokenOptions)
	if err != nil {
		return nil, err
	}
	return append(append(prefix, content...), suffix...), nil
}

func (engine *Llama) Close() error {
	if engine.runtime == nil {
		return nil
	}
	<-engine.operation
	defer engine.endOperation()
	if engine.closed {
		return nil
	}
	engine.closed = true
	return engine.runtime.Close()
}

func decodePrompt(ctx context.Context, task *native.Task, tokens []native.Token, batchSize int, inputTokens *int64) error {
	for _, bounds := range tokenChunks(len(tokens), batchSize) {
		if err := ctx.Err(); err != nil {
			return err
		}
		lastBatch := bounds[1] == len(tokens)
		batch, err := native.BatchFromTokens(tokens[bounds[0]:bounds[1]], int32(bounds[0]), 0, lastBatch)
		if err != nil {
			return err
		}
		err = batch.Decode(task.Context())
		batch.Close()
		if err != nil {
			return fmt.Errorf("generation prompt decode at token %d: %w", bounds[0], err)
		}
		*inputTokens += int64(bounds[1] - bounds[0])
	}
	return nil
}

func sampleResponse(ctx context.Context, task *native.Task, promptTokens []native.Token, outputTokens *int64) (string, error) {
	parameters := native.DefaultSamplerParams()
	parameters.Temperature, parameters.TopP, parameters.TopK = 0.1, 0.8, 20
	sampler, err := native.NewSampler(task.Model(), parameters)
	if err != nil {
		return "", err
	}
	defer sampler.Close()
	var output strings.Builder
	for index := 0; index < chatOutputTokens; index++ {
		if err := ctx.Err(); err != nil {
			return "", err
		}
		token, err := sampler.Sample(task.Context(), -1)
		if err != nil {
			return "", err
		}
		*outputTokens++
		if task.Model().IsEOG(token) {
			return output.String(), nil
		}
		piece, err := task.Model().Detokenize([]native.Token{token}, native.DefaultDetokenizeOptions())
		if err != nil {
			return "", err
		}
		output.WriteString(piece)
		nextBatch, err := native.BatchFromTokens([]native.Token{token}, int32(len(promptTokens)+index), 0, true)
		if err != nil {
			return "", err
		}
		err = nextBatch.Decode(task.Context())
		nextBatch.Close()
		if err != nil {
			return "", fmt.Errorf("generation token decode: %w", err)
		}
	}
	return "", ErrOutputBudget
}

func tokenChunks(total, size int) [][2]int {
	if total <= 0 || size <= 0 {
		return nil
	}
	chunks := make([][2]int, 0, (total+size-1)/size)
	for start := 0; start < total; start += size {
		chunks = append(chunks, [2]int{start, min(start+size, total)})
	}
	return chunks
}

func verifiedSHA256(path, expectedSHA256 string) (string, error) {
	actualSHA256, err := fileSHA256(path)
	if err != nil {
		return "", err
	}
	if expectedSHA256 != "" && !strings.EqualFold(actualSHA256, expectedSHA256) {
		return "", fmt.Errorf("SHA-256 mismatch: got %s", actualSHA256)
	}
	return actualSHA256, nil
}

func truncate(text string, maximumLength int) string {
	if len(text) <= maximumLength {
		return text
	}
	for maximumLength > 0 && maximumLength < len(text) && !utf8.RuneStart(text[maximumLength]) {
		maximumLength--
	}
	return text[:maximumLength]
}
