package model

import (
	"context"
	"errors"
	"testing"
	"time"
)

func TestEngineOperationCancellation(t *testing.T) {
	engine := &Llama{operation: make(chan struct{}, 1)}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancel()
	if err := engine.beginOperation(ctx); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("waiting operation: %v", err)
	}
	engine.operation <- struct{}{}
	if err := engine.beginOperation(context.Background()); err != nil {
		t.Fatal(err)
	}
	engine.closed = true
	engine.endOperation()
	if err := engine.beginOperation(context.Background()); err == nil {
		t.Fatal("closed engine accepted operation")
	}
}
