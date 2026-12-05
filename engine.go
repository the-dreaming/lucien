package lucien

import (
	"context"
	"fmt"

	"github.com/the-dreaming/lucien/agent"
	"github.com/the-dreaming/lucien/config"
	"github.com/the-dreaming/lucien/model"
)

type Generator = model.Generator

type Decider = model.Decider

func NewGenerator(backend, directory, schemaName, schema string, local *model.Llama) (Generator, error) {
	if backend == "local" {
		if local == nil {
			return nil, fmt.Errorf("local generation requires a llama runtime")
		}
		return local, nil
	}
	factory, err := agent.Factory(backend, directory)
	if err != nil {
		return nil, err
	}
	return factory(schemaName, schema)
}

// NewLocal initializes the model cache and enables adaptive resource control
// when requested. The caller owns the returned runtime and must close it.
func NewLocal(ctx context.Context, directory string, cfg config.Config) (*model.Llama, error) {
	return model.NewLlamaWithConfig(ctx, directory, cfg)
}
