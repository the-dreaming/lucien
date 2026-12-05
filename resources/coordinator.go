package resources

import (
	"context"
	"runtime"
	"time"
)

var adaptiveSlot = make(chan struct{}, 1)

type Budget struct {
	Threads                int32
	AvailableMemoryPercent int
	SlotWait               time.Duration
	SamplingDuration       time.Duration
}

func Acquire(ctx context.Context, ceiling int32) (Budget, func(), error) {
	started := time.Now()
	select {
	case adaptiveSlot <- struct{}{}:
	case <-ctx.Done():
		return Budget{}, nil, ctx.Err()
	}
	slotWait := time.Since(started)
	release := func() { <-adaptiveSlot }
	samplingStarted := time.Now()
	host, err := generationThreads(ctx, ceiling, runtime.GOMAXPROCS(0), sampleHost, wait)
	if err != nil {
		release()
		return Budget{}, nil, err
	}
	return Budget{Threads: host.threads, AvailableMemoryPercent: host.availableMemoryPercent, SlotWait: slotWait, SamplingDuration: time.Since(samplingStarted)}, release, nil
}
