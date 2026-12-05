package model

import (
	"log"
	"sync/atomic"
	"time"
)

var nextOperationID atomic.Uint64

type operationObservation struct {
	id               uint64
	operation        string
	model            string
	started          time.Time
	acquisitionStart time.Time
	acquisition      time.Duration
	inferenceStart   time.Time
	inference        time.Duration
	batchSize        int
}

func newOperationObservation(operation, model string, batchSize int) *operationObservation {
	return &operationObservation{id: nextOperationID.Add(1), operation: operation, model: model, started: time.Now(), acquisition: -1, inference: -1, batchSize: batchSize}
}

func (o *operationObservation) startAcquisition() {
	o.acquisitionStart = time.Now()
}

func (o *operationObservation) finishAcquisition() {
	o.acquisition = time.Since(o.acquisitionStart)
}

func (o *operationObservation) startInference() {
	o.inferenceStart = time.Now()
}

func (o *operationObservation) stopInference() {
	o.inference = time.Since(o.inferenceStart)
}

func (o *operationObservation) finish(err error) {
	status := "ok"
	if err != nil {
		status = "error"
	}
	log.Printf("event=local_inference_complete request_id=%d operation=%s model=%q status=%s batch_size=%d duration_ms=%d acquisition_ms=%d inference_ms=%d", o.id, o.operation, o.model, status, o.batchSize, time.Since(o.started).Milliseconds(), durationMilliseconds(o.acquisition), durationMilliseconds(o.inference))
}

func durationMilliseconds(duration time.Duration) int64 {
	if duration < 0 {
		return -1
	}
	return duration.Milliseconds()
}
