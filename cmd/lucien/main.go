package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"strings"

	"github.com/the-dreaming/lucien/config"
	"github.com/the-dreaming/lucien/model"
)

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	if err := run(ctx, os.Args[1:]); err != nil && !errors.Is(err, flag.ErrHelp) {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func run(ctx context.Context, args []string) error {
	if len(args) == 0 || (args[0] != "chat" && args[0] != "embed") {
		return errors.New("usage: lucien <chat|embed> [options] <text>; use lucien <command> -h for options")
	}
	command := args[0]
	flags := flag.NewFlagSet(command, flag.ContinueOnError)
	cache, err := os.UserCacheDir()
	if err != nil {
		return err
	}
	directory := flags.String("models", filepath.Join(cache, "lucien", "models"), "model cache directory")
	modelURI := flags.String("model", "", "GGUF model URI (hf:// or https://)")
	checksum := flags.String("sha256", "", "model checksum")
	var pooling, queryInstruction *string
	var adaptive bool
	flags.BoolVar(&adaptive, "adaptative", false, "enable adaptive resource controls")
	flags.BoolVar(&adaptive, "adaptive", false, "alias for --adaptative")
	if command == "embed" {
		pooling = flags.String("pooling", "", "embedding pooling (auto, mean, cls, last, none, rank)")
		queryInstruction = flags.String("query-instruction", "", "prefix for embedding queries")
	}
	if err := flags.Parse(args[1:]); err != nil {
		return err
	}
	if flags.NArg() != 1 || strings.TrimSpace(flags.Arg(0)) == "" {
		return errors.New("provide exactly one non-empty text argument")
	}
	if command == "embed" {
		embedding := config.DefaultEmbeddingConfig()
		if *modelURI != "" {
			embedding = config.CustomEmbeddingConfig(*modelURI)
		}
		if *checksum != "" {
			embedding.SHA256 = *checksum
		}
		if *pooling != "" {
			embedding.Pooling = *pooling
		}
		embedding.QueryInstruction = *queryInstruction
		embedding.AdaptiveResources = adaptive
		engine, err := model.NewEmbeddingLlamaWithConfig(ctx, *directory, embedding)
		if err != nil {
			return err
		}
		defer engine.Close()
		vector, err := engine.EmbedQuery(ctx, flags.Arg(0))
		if err != nil {
			return err
		}
		return json.NewEncoder(os.Stdout).Encode(vector)
	}
	generation := config.DefaultGenerationConfig()
	if *modelURI != "" {
		generation.URI, generation.SHA256 = *modelURI, ""
	}
	if *checksum != "" {
		generation.SHA256 = *checksum
	}
	generation.AdaptiveResources = adaptive
	engine, err := model.NewGenerationLlamaWithConfig(ctx, *directory, generation)
	if err != nil {
		return err
	}
	defer engine.Close()
	answer, err := engine.Generate(ctx, flags.Arg(0))
	if err != nil {
		return err
	}
	fmt.Fprintln(os.Stdout, answer)
	return nil
}
