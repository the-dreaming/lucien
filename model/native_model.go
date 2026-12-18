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

type modelLoadRuntime interface {
	Path() string
	offloadRuntime
}

func prepareNativeModel(ctx context.Context, runtime modelLoadRuntime, specification *modelSpecification) (string, error) {
	return prepareNativeModelWithAcquire(ctx, runtime, specification, resources.Acquire)
}

func prepareNativeModelWithAcquire(ctx context.Context, runtime modelLoadRuntime, specification *modelSpecification, acquire func(context.Context, int32) (resources.Budget, func(), error)) (string, error) {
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
		budget, release, err := acquire(ctx, specification.threads)
		if err != nil {
			return "", err
		}
		defer release()
		if specification.newProfile != nil {
			specification.profile = specification.newProfile(ctx)
		}
		if specification.profile != nil {
			layers, err := specification.profile.Layers(resources.WithGPUObservation(ctx, 0, "load", specification.name))
			if err != nil {
				return "", err
			}
			specification.gpuLayers = &layers
		}
		logResourceBudget(0, "load", specification.name, budget, specification.threads, specification.gpuLayers, false)
	}
	if specification.sharedPreviouslyLoaded {
		layers := int32(-1)
		if specification.gpuLayers != nil {
			layers = *specification.gpuLayers
		}
		previous := int32(-1)
		if specification.previousSharedLayers != nil {
			previous = *specification.previousSharedLayers
		}
		if previous != layers {
			pending := false
			if err := adjustModelLayers(ctx, runtime, 0, "load", specification.name, &specification.previousSharedLayers, &pending, selectedLayerPolicy(layers)); err != nil {
				return "", fmt.Errorf("load %s: %w", specification.name, err)
			}
			return checksum, nil
		}
	}
	requested := "auto"
	if specification.gpuLayers != nil {
		requested = fmt.Sprint(*specification.gpuLayers)
	}
	log.Printf("event=gpu_model_load request_id=0 operation=load model=%q selected_layers_requested=%s actual_layers=unknown status=requested", specification.name, requested)
	if _, err := runtime.LoadModel(ctx, native.LoadModelRequest{Name: specification.name, Layers: specification.gpuLayers}); err != nil {
		log.Printf("event=gpu_model_load request_id=0 operation=load model=%q selected_layers_requested=%s actual_layers=unknown status=failure", specification.name, requested)
		return "", fmt.Errorf("load %s: %w", specification.name, err)
	}
	log.Printf("event=gpu_model_load request_id=0 operation=load model=%q selected_layers_requested=%s actual_layers=unknown status=success", specification.name, requested)
	return checksum, nil
}
