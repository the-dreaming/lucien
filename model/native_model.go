package model

import (
	"context"
	"fmt"
	"log"
	"path/filepath"

	native "github.com/the-dreaming/lucien/internal/llamaruntime"
	"github.com/the-dreaming/lucien/internal/modelcache"
	"github.com/the-dreaming/lucien/resources"
)

func prepareNativeModel(ctx context.Context, runtime *native.Runtime, specification modelSpecification) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	source, err := modelcache.Resolve(specification.url)
	if err != nil {
		return "", err
	}
	checksum, err := modelcache.Verify(filepath.Join(runtime.Path(), source.Name), specification.sha256)
	if err != nil {
		log.Printf("startup: downloading model %s", specification.name)
		lastPercentage := -1
		checksum, err = modelcache.Download(ctx, nil, runtime.Path(), source, specification.sha256, func(downloaded, total int64) {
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
	if _, err := runtime.LoadModel(ctx, native.LoadModelRequest{Name: specification.name, Layers: specification.gpuLayers}); err != nil {
		return "", fmt.Errorf("load %s: %w", specification.name, err)
	}
	return checksum, nil
}
