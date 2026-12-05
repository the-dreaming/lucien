package main

import (
	"context"
	"errors"
	"flag"
	"strings"
	"testing"
)

func TestRunRejectsInvalidArgumentsBeforeLoadingModels(t *testing.T) {
	for _, args := range [][]string{nil, {"unknown"}, {"chat"}, {"embed", "one", "two"}, {"embed", ""}} {
		if err := run(context.Background(), args); err == nil {
			t.Fatalf("accepted arguments %q", args)
		}
	}
}

func TestAdaptiveFlagForBothCommands(t *testing.T) {
	for _, command := range []string{"chat", "embed"} {
		for _, option := range []string{"--adaptative", "--adaptive"} {
			err := run(context.Background(), []string{command, option, "--model", "invalid", "text"})
			if err == nil || !strings.Contains(err.Error(), "URI must use") {
				t.Fatalf("%s %s: %v", command, option, err)
			}
		}
	}
}

func TestHelp(t *testing.T) {
	for _, command := range []string{"chat", "embed"} {
		if err := run(context.Background(), []string{command, "-h"}); !errors.Is(err, flag.ErrHelp) {
			t.Fatalf("%s help: %v", command, err)
		}
	}
}
