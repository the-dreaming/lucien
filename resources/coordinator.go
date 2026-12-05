package resources

import "context"

var adaptiveSlot = make(chan struct{}, 1)

func Acquire(ctx context.Context, ceiling int32) (int32, func(), error) {
	select {
	case adaptiveSlot <- struct{}{}:
	case <-ctx.Done():
		return 0, nil, ctx.Err()
	}
	release := func() { <-adaptiveSlot }
	threads, err := GenerationThreads(ctx, ceiling)
	if err != nil {
		release()
		return 0, nil, err
	}
	return threads, release, nil
}
