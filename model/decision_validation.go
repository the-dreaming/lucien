package model

import (
	"errors"
	"fmt"
	"math"
	"strings"
)

func validateLayaRequest(request DecisionRequest) error {
	if strings.TrimSpace(request.State) == "" {
		return errors.New("decision state must not be empty")
	}
	if len(request.Questions) == 0 {
		return errors.New("at least one decision question is required")
	}
	ids := make(map[string]struct{}, len(request.Questions))
	for _, question := range request.Questions {
		if strings.TrimSpace(question.ID) == "" || strings.TrimSpace(question.Instructions) == "" {
			return errors.New("decision question ID and instructions must not be empty")
		}
		if _, exists := ids[question.ID]; exists {
			return fmt.Errorf("duplicate decision question ID %q", question.ID)
		}
		ids[question.ID] = struct{}{}
		switch question.Type {
		case DecisionChoice, DecisionScore:
			maxOptions := 26
			if question.Type == DecisionScore {
				maxOptions = 10
			}
			if len(question.Options) < 2 || len(question.Options) > maxOptions {
				return fmt.Errorf("decision question %q must have 2 to %d options", question.ID, maxOptions)
			}
		case DecisionBoolean:
			if len(question.Options) != 0 {
				return fmt.Errorf("boolean question %q must not have options", question.ID)
			}
		default:
			return fmt.Errorf("unsupported decision question type %q", question.Type)
		}
		keys := make(map[string]struct{}, len(question.Options))
		for _, option := range question.Options {
			if strings.TrimSpace(option.Key) == "" {
				return fmt.Errorf("decision question %q has an empty option key", question.ID)
			}
			if _, exists := keys[option.Key]; exists {
				return fmt.Errorf("decision question %q has duplicate option key %q", question.ID, option.Key)
			}
			keys[option.Key] = struct{}{}
		}
	}
	return nil
}

func decisionProbabilities(scores []float32, temperature float64) ([]float64, error) {
	if len(scores) == 0 || math.IsNaN(temperature) || math.IsInf(temperature, 0) || temperature <= 0 {
		return nil, errors.New("invalid decision scores or temperature")
	}
	max := math.Inf(-1)
	for _, score := range scores {
		if math.IsNaN(float64(score)) || math.IsInf(float64(score), 0) {
			return nil, errors.New("non-finite decision score")
		}
		if float64(score) > max {
			max = float64(score)
		}
	}
	probabilities := make([]float64, len(scores))
	var total float64
	for index, score := range scores {
		probabilities[index] = math.Exp((float64(score) - max) / temperature)
		total += probabilities[index]
	}
	for index := range probabilities {
		probabilities[index] /= total
	}
	return probabilities, nil
}
