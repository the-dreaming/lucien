package model

import (
	"context"
	"errors"
	"fmt"
	"log"
	"math"
	"os"
	"path/filepath"
	"strings"
	"unicode/utf8"

	llama "github.com/the-dreaming/go-llama/pkg/llamacpp"
	"github.com/the-dreaming/go-llama/pkg/llamacpp/schema"
	llamasys "github.com/the-dreaming/go-llama/sys/llamacpp"

	appconfig "github.com/the-dreaming/lucien/config"
	native "github.com/the-dreaming/lucien/internal/llamaruntime"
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
	runtime           *llama.Llama
	embedRuntime      *native.Runtime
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
	name      string
	url       string
	sha256    string
	gpuLayers *int32
	adaptive  bool
	threads   int32
}

func newLlama(ctx context.Context, directory string, embedConfig *appconfig.EmbeddingConfig, generation *appconfig.GenerationConfig) (*Llama, error) {
	if err := os.MkdirAll(directory, 0700); err != nil {
		return nil, err
	}
	runtime, err := llama.New(directory)
	if err != nil {
		return nil, err
	}
	engine := &Llama{runtime: runtime}
	var specifications []modelSpecification
	if embedConfig != nil {
		engine.embedRuntime, err = native.New(directory)
		if err != nil {
			runtime.Close()
			return nil, err
		}
		engine.embedName = embedConfig.Name()
		engine.pooling = embedConfig.Pooling
		engine.queryInstruction = embedConfig.QueryInstruction
		engine.embedAdaptive = embedConfig.AdaptiveResources
		engine.embedLayers = embedConfig.GPULayers
		if embedConfig.Threads > 0 {
			threads := embedConfig.Threads
			engine.embedThreads = &threads
		}
		if embedConfig.AdaptiveResources && (engine.embedLayers == nil || *engine.embedLayers < 0) {
			layers := resources.ConservativeGPULayers
			engine.embedLayers = &layers
		}
		specifications = append(specifications, modelSpecification{name: engine.embedName, url: embedConfig.URI, sha256: embedConfig.SHA256, gpuLayers: engine.embedLayers, adaptive: embedConfig.AdaptiveResources, threads: embedConfig.Threads})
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
		if generation.AdaptiveResources && (generation.GPULayers == nil || *generation.GPULayers < 0) {
			layers := resources.ConservativeGPULayers
			engine.chatLayers = &layers
		}
		specifications = append(specifications, modelSpecification{
			name: engine.chatName, url: generation.URI, sha256: generation.SHA256, gpuLayers: engine.chatLayers, adaptive: generation.AdaptiveResources, threads: generation.Threads,
		})
	}
	for _, specification := range specifications {
		var actualSHA256 string
		if specification.name == engine.embedName {
			actualSHA256, err = prepareNativeModel(ctx, engine.embedRuntime, specification)
		} else {
			actualSHA256, err = prepareModel(ctx, runtime, specification)
		}
		if err != nil {
			engine.Close()
			return nil, err
		}
		if specification.name == engine.embedName {
			engine.embedSHA256 = actualSHA256
		} else {
			engine.chatSHA256 = actualSHA256
		}
	}
	if embedConfig != nil && embedConfig.AdaptiveResources {
		engine.embedGPUProfile = engine.newGPUProfile(ctx, embedConfig.GPULayers)
	}
	log.Println("startup: models loaded")
	return engine, nil
}

func prepareModel(ctx context.Context, runtime *llama.Llama, specification modelSpecification) (string, error) {
	checksum, err := cachedModelChecksum(ctx, runtime, specification)
	if err != nil {
		checksum, err = downloadModel(ctx, runtime, specification)
		if err != nil {
			return "", err
		}
	}
	log.Printf("startup: verified model %s", specification.name)
	if specification.adaptive {
		budget, release, err := resources.Acquire(ctx, specification.threads)
		if err != nil {
			return "", err
		}
		defer release()
		logResourceBudget(0, "load", specification.name, budget, specification.threads, specification.gpuLayers, false)
	}
	log.Printf("startup: loading model %s", specification.name)
	if _, err := runtime.LoadModel(ctx, schema.LoadModelRequest{Name: specification.name, Layers: specification.gpuLayers}); err != nil {
		return "", fmt.Errorf("load %s: %w", specification.name, err)
	}
	return checksum, nil
}

func cachedModelChecksum(ctx context.Context, runtime *llama.Llama, specification modelSpecification) (string, error) {
	modelFile, err := runtime.GetModel(ctx, specification.name)
	if err != nil {
		return "", err
	}
	return verifyModelOrRemove(runtime.Store.Path(), modelFile.Path, specification.sha256)
}

func downloadModel(ctx context.Context, runtime *llama.Llama, specification modelSpecification) (string, error) {
	log.Printf("startup: downloading model %s", specification.name)
	source, err := modelcache.Resolve(specification.url)
	if err != nil {
		return "", fmt.Errorf("resolve %s: %w", specification.name, err)
	}
	if source.Name != specification.name && filepath.Base(source.Name) != specification.name {
		return "", fmt.Errorf("download %s: resolved cache path %q does not match", specification.name, source.Name)
	}
	lastPercentage := -1
	checksum, err := modelcache.Download(ctx, nil, runtime.Store.Path(), source, specification.sha256, func(downloaded, total int64) {
		if total > 0 {
			percentage := int(downloaded * 100 / total)
			if percentage > lastPercentage {
				lastPercentage = percentage
				log.Printf("startup: download %s: %d%%", specification.name, percentage)
			}
		}
	})
	if err != nil {
		return "", fmt.Errorf("download %s: %w", specification.name, err)
	}
	return checksum, nil
}

func verifyModelOrRemove(directory, filename, expectedChecksum string) (string, error) {
	modelPath := filepath.Join(directory, filename)
	checksum, err := verifiedSHA256(modelPath, expectedChecksum)
	if err != nil {
		_ = os.Remove(modelPath)
	}
	return checksum, err
}

func (engine *Llama) Embed(ctx context.Context, texts []string) (_ [][]float32, err error) {
	observation := newOperationObservation("embedding", engine.embedName, len(texts))
	defer func() { observation.finish(err) }()
	if engine.embedName == "" {
		return nil, errors.New("local embedding model is not configured")
	}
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
		if engine.embedGPUProfile != nil {
			if err := engine.adjustModelLayers(ctx, engine.embedName, &engine.embedLayers, engine.embedGPUProfile); err != nil {
				return nil, err
			}
		}
		logResourceBudget(observation.id, "embedding", engine.embedName, budget, ceiling, engine.embedLayers, true)
	}
	for index := range texts {
		texts[index] = truncate(texts[index], maximumEmbedChars)
	}
	embeddings := true
	contextSize := uint32(embedContextSize)
	request := native.ContextRequest{LoadModelRequest: native.LoadModelRequest{Name: engine.embedName, Layers: engine.embedLayers}, ContextSize: &contextSize, BatchSize: &contextSize, UBatchSize: &contextSize, Embeddings: &embeddings, Threads: threads}
	var vectors [][]float32
	observation.startInference()
	defer observation.stopInference()
	for index := range texts {
		err := engine.embedRuntime.WithContext(ctx, request, func(_ context.Context, task *native.Task) error {
			task.CachedModel().Lock()
			defer task.CachedModel().Unlock()
			if pooling := task.Context().PoolingType(); engine.pooling != "" && engine.pooling != "auto" && pooling.String() != engine.pooling {
				return fmt.Errorf("embedding model pooling must be %q, got %s", engine.pooling, pooling)
			}
			vector, err := task.Context().Embedding(texts[index])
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
	engine.adaptiveResources = true
	engine.gpuProfile = engine.newGPUProfile(ctx, configuredLayers)
}

func (engine *Llama) newGPUProfile(ctx context.Context, configuredLayers *int32) generationLayerPolicy {
	if configuredLayers != nil && *configuredLayers == 0 {
		return nil
	}
	info := engine.runtime.GPUInfo(ctx)
	if len(info.Devices) == 0 {
		return nil
	}
	layers := int32(-1)
	if configuredLayers != nil {
		layers = *configuredLayers
	}
	return resources.NewGPUProfile(info.Backend, len(info.Devices), info.Devices[0].Name, layers)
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
		if engine.gpuProfile != nil {
			if err := engine.adjustModelLayers(ctx, engine.chatName, &engine.chatLayers, engine.gpuProfile); err != nil {
				return "", err
			}
		}
		logResourceBudget(observation.id, "generation", engine.chatName, budget, ceiling, engine.chatLayers, true)
	}
	generatedText := ""
	observation.startInference()
	defer observation.stopInference()
	err = engine.runtime.WithContext(ctx, schema.ContextRequest{
		LoadModelRequest: schema.LoadModelRequest{Name: engine.chatName, Layers: engine.chatLayers},
		ContextSize:      &contextSize,
		BatchSize:        &batchSize,
		UBatchSize:       &microBatchSize,
		Threads:          threads,
	}, func(ctx context.Context, task *llama.Task) error {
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

func (engine *Llama) adjustModelLayers(ctx context.Context, name string, current **int32, profile generationLayerPolicy) error {
	layers, err := profile.Layers(ctx)
	if err != nil {
		return err
	}
	if (*current == nil && layers == -1) || (*current != nil && **current == layers) {
		return nil
	}
	var unloadErr error
	if name == engine.embedName {
		_, unloadErr = engine.embedRuntime.UnloadModel(ctx, name)
	} else {
		_, unloadErr = engine.runtime.UnloadModel(ctx, name)
	}
	if unloadErr != nil {
		return fmt.Errorf("unload local model for GPU adjustment: %w", unloadErr)
	}
	*current = &layers
	log.Printf("local model %s: changing GPU offload gpu_layers=%d", name, layers)
	return nil
}

func tokenizeChatPrompt(chatModel *llamasys.Model, prompt string) ([]llamasys.Token, error) {
	const contentMarker = "LucienPromptContent"
	if !chatModel.HasChatTemplate() {
		return nil, errors.New("local generation model has no chat template")
	}
	template, err := llamasys.ApplyTemplateWithModel(chatModel, "", []llamasys.ChatMessage{{Role: "user", Content: contentMarker}}, true)
	if err != nil {
		return nil, fmt.Errorf("apply local generation chat template: %w", err)
	}
	before, after, ok := strings.Cut(template, contentMarker)
	if !ok || strings.Contains(after, contentMarker) {
		return nil, errors.New("local generation model has an unsupported chat template")
	}
	tokenOptions := llamasys.DefaultTokenizeOptions()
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
	var errs []error
	if engine.runtime != nil {
		errs = append(errs, engine.runtime.Close())
	}
	if engine.embedRuntime != nil {
		errs = append(errs, engine.embedRuntime.Close())
	}
	return errors.Join(errs...)
}

func decodePrompt(ctx context.Context, task *llama.Task, tokens []llamasys.Token, batchSize int, inputTokens *int64) error {
	for _, bounds := range tokenChunks(len(tokens), batchSize) {
		if err := ctx.Err(); err != nil {
			return err
		}
		lastBatch := bounds[1] == len(tokens)
		batch, err := llamasys.BatchFromTokens(tokens[bounds[0]:bounds[1]], int32(bounds[0]), 0, lastBatch)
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

func sampleResponse(ctx context.Context, task *llama.Task, promptTokens []llamasys.Token, outputTokens *int64) (string, error) {
	parameters := llamasys.DefaultSamplerParams()
	parameters.Temperature, parameters.TopP, parameters.TopK = 0.1, 0.8, 20
	sampler, err := llamasys.NewSampler(task.Model(), parameters)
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
		piece, err := task.Model().Detokenize([]llamasys.Token{token}, llamasys.DefaultDetokenizeOptions())
		if err != nil {
			return "", err
		}
		output.WriteString(piece)
		nextBatch, err := llamasys.BatchFromTokens([]llamasys.Token{token}, int32(len(promptTokens)+index), 0, true)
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
