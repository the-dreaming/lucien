package model

import (
	"math"
	"testing"
)

func TestDecisionProbabilities(t *testing.T) {
	p, err := decisionProbabilities([]float32{10000, 9999}, 1)
	if err != nil || len(p) != 2 || math.Abs(p[0]+p[1]-1) > 1e-12 || p[0] <= p[1] {
		t.Fatalf("decisionProbabilities: %v, %v", p, err)
	}
	for _, tc := range []struct {
		scores      []float32
		temperature float64
	}{
		{nil, 1}, {[]float32{1}, 0}, {[]float32{float32(math.NaN())}, 1}, {[]float32{1}, math.Inf(1)},
	} {
		if _, err := decisionProbabilities(tc.scores, tc.temperature); err == nil {
			t.Errorf("accepted invalid input: %+v", tc)
		}
	}
}

func TestValidateDecisionRequest(t *testing.T) {
	valid := DecisionQuestion{ID: "category", Type: DecisionChoice, Instructions: "Choose", Options: []DecisionOption{{Key: "one"}, {Key: "two"}}}
	if err := validateLayaRequest(DecisionRequest{State: "test", Questions: []DecisionQuestion{valid}}); err != nil {
		t.Fatal(err)
	}
	for _, req := range []DecisionRequest{
		{},
		{State: "test", Questions: []DecisionQuestion{valid, valid}},
		{State: "test", Questions: []DecisionQuestion{{ID: "q", Type: DecisionChoice, Instructions: "Choose", Options: []DecisionOption{{Key: "x"}, {Key: "x"}}}}},
		{State: "test", Questions: []DecisionQuestion{{ID: "q", Type: DecisionBoolean, Instructions: "Ask", Options: []DecisionOption{{Key: "x"}}}}},
	} {
		if err := validateLayaRequest(req); err == nil {
			t.Errorf("accepted invalid request: %+v", req)
		}
	}
}
