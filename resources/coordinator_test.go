package resources

import (
	"context"
	"errors"
	"testing"
)

func TestAcquireWaitIsCancellable(t *testing.T) {
	adaptiveSlot <- struct{}{}
	defer func() { <-adaptiveSlot }()
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, _, err := Acquire(ctx, 0)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("Acquire error = %v", err)
	}
}

func TestAcquireReleasesSlotOnSamplingCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, _, err := Acquire(ctx, 0)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("Acquire error = %v", err)
	}
	if len(adaptiveSlot) != 0 {
		t.Fatal("adaptive slot was not released")
	}
}
