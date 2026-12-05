package model

import "context"

type Decider interface {
	Decide(context.Context, DecisionRequest) (DecisionResult, error)
}

type DecisionRequest struct {
	State     string
	Questions []DecisionQuestion
}

type DecisionType string

const (
	DecisionChoice  DecisionType = "choice"
	DecisionScore   DecisionType = "score"
	DecisionBoolean DecisionType = "boolean"
)

type DecisionOption struct {
	Key         string
	Description string
}

type DecisionQuestion struct {
	ID           string
	Type         DecisionType
	Instructions string
	Options      []DecisionOption
}

type DecisionResult struct {
	Answers []DecisionAnswer
}

type DecisionAnswer struct {
	QuestionID    string
	Probabilities []float64
	Choice        string
	Score         *float64
}
