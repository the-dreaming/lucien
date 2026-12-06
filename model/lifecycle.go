package model

import (
	"context"
	"errors"
)

func (engine *Llama) beginOperation(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if engine.operation == nil {
		return errors.New("local runtime is not initialized")
	}
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-engine.operation:
	}
	if err := ctx.Err(); err != nil {
		engine.endOperation()
		return err
	}
	if engine.closed {
		engine.endOperation()
		return errors.New("local runtime is closed")
	}
	return nil
}

func (engine *Llama) endOperation() { engine.operation <- struct{}{} }
