package config

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"strings"
)

const (
	CurrentVersion           = 1
	LocalGenerationBatchSize = 2048
	DefaultEmbeddingURI      = "hf://Qwen/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf"
	DefaultEmbeddingSHA256   = "06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439"
	DefaultEmbeddingPooling  = "last"
	DefaultGenerationModel   = "qwen3:4b-instruct-2507-q8_0"
	DefaultGenerationURI     = "hf://ggml-org/Qwen3-4B-Instruct-2507-Q8_0-GGUF/qwen3-4b-instruct-2507-q8_0.gguf"
	DefaultGenerationSHA256  = "ae916ede1c010a26955ee8ae2e908bf8815a3f135ec860439ab924701c69d5f1"
	DefaultDecisionURI       = "hf://ggml-org/Laya-GGUF/Laya-Q8_0.gguf"
	DefaultDecisionSHA256    = "ac6a51fd7a7907bc9dd61e85f7e6b989f57a635e2232a8f0345f5c51ca6cb3ea"
)

var ErrNotConfigured = errors.New("configuration file does not exist")

type EmbeddingConfig struct {
	URI               string `json:"uri"`
	SHA256            string `json:"sha256,omitempty"`
	Pooling           string `json:"pooling,omitempty"`
	QueryInstruction  string `json:"query_instruction,omitempty"`
	Threads           int32  `json:"threads,omitempty"`
	GPULayers         *int32 `json:"gpu_layers,omitempty"`
	AdaptiveResources bool   `json:"adaptive_resources,omitempty"`
}

type Config struct {
	Version    int               `json:"version"`
	Embedding  EmbeddingConfig   `json:"embedding"`
	Generation *GenerationConfig `json:"generation,omitempty"`
}

type DecisionConfig struct {
	ContextSize       uint32 `json:"context_size,omitempty"`
	URI               string `json:"uri"`
	SHA256            string `json:"sha256,omitempty"`
	Threads           int32  `json:"threads,omitempty"`
	GPULayers         *int32 `json:"gpu_layers,omitempty"`
	AdaptiveResources bool   `json:"adaptive_resources,omitempty"`
}

func DefaultDecisionConfig() DecisionConfig {
	return DecisionConfig{URI: DefaultDecisionURI, SHA256: DefaultDecisionSHA256}
}

func (config DecisionConfig) Validate() error {
	if err := validateGGUF(config.URI, config.SHA256); err != nil {
		return fmt.Errorf("local decision model: %w", err)
	}
	if config.Threads < 0 {
		return errors.New("local decision threads must be nonnegative")
	}
	if config.GPULayers != nil && *config.GPULayers < -1 {
		return errors.New("local decision gpu_layers must be -1 or greater")
	}
	return nil
}

type GenerationConfig struct {
	URI               string `json:"uri"`
	SHA256            string `json:"sha256,omitempty"`
	Threads           int32  `json:"threads,omitempty"`
	GPULayers         *int32 `json:"gpu_layers,omitempty"`
	MicroBatchSize    uint32 `json:"microbatch_size,omitempty"`
	AdaptiveResources bool   `json:"adaptive_resources,omitempty"`
}

func DefaultGenerationConfig() GenerationConfig {
	return GenerationConfig{URI: DefaultGenerationURI, SHA256: DefaultGenerationSHA256}
}

func (config GenerationConfig) Name() string {
	return modelName(config.URI)
}

func (config GenerationConfig) Validate() error {
	if err := validateGGUF(config.URI, config.SHA256); err != nil {
		return fmt.Errorf("local generation model: %w", err)
	}
	if config.Threads < 0 {
		return errors.New("local generation threads must be nonnegative")
	}
	if config.GPULayers != nil && *config.GPULayers < -1 {
		return errors.New("local generation gpu_layers must be -1 or greater")
	}
	if config.MicroBatchSize > LocalGenerationBatchSize {
		return fmt.Errorf("local generation microbatch_size must be at most %d", LocalGenerationBatchSize)
	}
	return nil
}

func Default() Config {
	return Config{Version: CurrentVersion, Embedding: DefaultEmbeddingConfig()}
}

func DefaultEmbeddingConfig() EmbeddingConfig {
	return EmbeddingConfig{URI: DefaultEmbeddingURI, SHA256: DefaultEmbeddingSHA256, Pooling: DefaultEmbeddingPooling}
}

func CustomEmbeddingConfig(uri string) EmbeddingConfig {
	return EmbeddingConfig{URI: strings.TrimSpace(uri), Pooling: "auto"}
}

func (config EmbeddingConfig) Validate() error {
	if err := validateGGUF(config.URI, config.SHA256); err != nil {
		return fmt.Errorf("embedding model: %w", err)
	}
	switch config.Pooling {
	case "", "auto", "none", "mean", "cls", "last", "rank":
	default:
		return fmt.Errorf("unsupported embedding pooling %q", config.Pooling)
	}
	if config.Threads < 0 {
		return errors.New("embedding threads must be nonnegative")
	}
	if config.GPULayers != nil && *config.GPULayers < -1 {
		return errors.New("embedding gpu_layers must be -1 or greater")
	}
	return nil
}

func (config EmbeddingConfig) Name() string {
	return modelName(config.URI)
}

func validateGGUF(uri, sha string) error {
	parsed, err := url.Parse(uri)
	if err != nil || parsed.Host == "" || (parsed.Scheme != "hf" && parsed.Scheme != "https") {
		return errors.New("URI must use hf:// or https://")
	}
	if !strings.HasSuffix(strings.ToLower(parsed.Path), ".gguf") {
		return errors.New("URI must point to a .gguf file")
	}
	if sha != "" {
		if _, err := hex.DecodeString(sha); len(sha) != 64 || err != nil {
			return errors.New("SHA-256 must contain 64 hexadecimal characters")
		}
	}
	return nil
}

func modelName(uri string) string {
	parsed, err := url.Parse(uri)
	if err == nil {
		return path.Base(parsed.Path)
	}
	return path.Base(uri)
}

func (config EmbeddingConfig) ModelVersion() string {
	return config.SHA256 + ":" + config.Pooling + ":" + fmt.Sprintf("%x", sha256.Sum256([]byte(config.QueryInstruction)))
}

func Load(path string) (Config, error) {
	contents, err := os.ReadFile(path)
	if os.IsNotExist(err) {
		return Default(), nil
	}
	if err != nil {
		return Config{}, err
	}
	var result Config
	if err := json.Unmarshal(contents, &result); err != nil {
		return Config{}, err
	}
	if err := result.Validate(); err != nil {
		return Config{}, err
	}
	return result, nil
}

func LoadRequired(path string) (Config, error) {
	if _, err := os.Stat(path); os.IsNotExist(err) {
		return Config{}, ErrNotConfigured
	} else if err != nil {
		return Config{}, err
	}
	return Load(path)
}

func Save(path string, value Config) error {
	if err := value.Validate(); err != nil {
		return err
	}
	contents, err := json.MarshalIndent(value, "", "  ")
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		return err
	}
	temporary, err := os.CreateTemp(filepath.Dir(path), ".config-*.json")
	if err != nil {
		return err
	}
	temporaryPath := temporary.Name()
	defer os.Remove(temporaryPath)
	if err := temporary.Chmod(0600); err != nil {
		temporary.Close()
		return err
	}
	if _, err := temporary.Write(append(contents, '\n')); err != nil {
		temporary.Close()
		return err
	}
	if err := temporary.Close(); err != nil {
		return err
	}
	return os.Rename(temporaryPath, path)
}

func (value Config) Validate() error {
	if value.Version != CurrentVersion {
		return errors.New("unsupported configuration version")
	}
	if err := value.Embedding.Validate(); err != nil {
		return err
	}
	if value.Generation != nil {
		if err := value.Generation.Validate(); err != nil {
			return err
		}
		if strings.EqualFold(value.Generation.Name(), value.Embedding.Name()) {
			return errors.New("embedding and generation models must have distinct GGUF filenames")
		}
	}
	return nil
}
