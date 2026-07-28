// Package study runs the tokenizer experiment: train one model per tokenizer
// under matched compute, and compare them by bits per byte.
//
// This is the experiment the project was built to make easy. The tokenizer
// benchmark measures compression, throughput and unknown rates, all of which are
// properties of the tokenizer alone. None of them answers which tokenizer produces
// the better *model*, because compression is necessary but not sufficient: a
// tokenizer can compress well and still produce a sequence that is hard to
// predict. Answering that needs a training run each.
//
// Two methodological points, both easy to get wrong and both fatal to the
// conclusion if you do:
//
//  1. Compare by BITS PER BYTE, never by per-token loss. A tokenizer with larger
//     tokens carries more information per token, so its per-token loss is higher
//     even when it is strictly better. Ranking by raw loss reliably picks the
//     worse tokenizer, which is why the table reports both.
//
//  2. Hold TOTAL TOKENS SEEN constant, not epochs. Better compression means fewer
//     tokens per epoch, so an equal-epoch comparison quietly gives the compressed
//     tokenizer less training and then blames the tokenizer for the result.
package study

import (
	"context"
	"fmt"
	"strings"
	"time"

	"github.com/exploded/llm/internal/data"
	"github.com/exploded/llm/internal/nn"
	"github.com/exploded/llm/internal/tokenizer"
	"github.com/exploded/llm/internal/train"
)

// Variant is one tokenizer configuration under test.
type Variant struct {
	Label string
	Build func(corpus string) tokenizer.Tokenizer
}

// Variants returns the standard sweep.
//
// The pre-tokenization pair at the end is the one variable worth isolating: it is
// the only entry that differs from another by a single setting, so the difference
// between them is attributable.
func Variants() []Variant {
	bpe := func(merges int, pretok bool) func(string) tokenizer.Tokenizer {
		return func(c string) tokenizer.Tokenizer {
			return tokenizer.TrainBPE(c, tokenizer.BPEConfig{NumMerges: merges, PreTokenize: pretok})
		}
	}
	return []Variant{
		{"char", func(c string) tokenizer.Tokenizer { return tokenizer.TrainChar(c, nil) }},
		{"byte", func(string) tokenizer.Tokenizer { return tokenizer.NewByteLevel(nil) }},
		{"bpe-256", bpe(256, true)},
		{"bpe-512", bpe(512, true)},
		{"bpe-1024", bpe(1024, true)},
		{"bpe-2048", bpe(2048, true)},
		{"bpe-1024-nopretok", bpe(1024, false)},
	}
}

// VariantLabels lists the standard variants by name, for a form.
func VariantLabels() []string {
	v := Variants()
	out := make([]string, len(v))
	for i := range v {
		out[i] = v[i].Label
	}
	return out
}

// Spec configures the experiment.
type Spec struct {
	Corpus  string // corpus name, resolved against the corpus directory
	Budget  int    // total training tokens per variant: the matched-compute rule
	Batch   int
	Context int // context length
	NLayer  int
	NEmbd   int
	LR      float64
	Seed    uint64
	Only    []string // subset of variant labels; empty means all
}

// Default returns the standard experiment.
func Default() Spec {
	return Spec{
		Budget:  2_000_000,
		Batch:   16,
		Context: 128,
		NLayer:  4,
		NEmbd:   128,
		LR:      1e-3,
		Seed:    1,
	}
}

const (
	MaxBudget = 200_000_000
	MaxEmbd   = 2048
)

func (s Spec) Validate() error {
	if strings.TrimSpace(s.Corpus) == "" {
		return fmt.Errorf("no corpus selected")
	}
	if s.Budget < 1 || s.Budget > MaxBudget {
		return fmt.Errorf("token budget %d: must be between 1 and %d", s.Budget, MaxBudget)
	}
	if s.Batch < 1 || s.Context < 2 || s.NLayer < 1 {
		return fmt.Errorf("batch, context and layers must all be positive")
	}
	if s.NEmbd < 1 || s.NEmbd > MaxEmbd {
		return fmt.Errorf("embedding width %d: must be between 1 and %d", s.NEmbd, MaxEmbd)
	}
	// Heads are fixed at 4 by this experiment, so the width must divide by 4.
	if s.NEmbd%heads != 0 {
		return fmt.Errorf("embedding width %d must divide evenly by %d heads", s.NEmbd, heads)
	}
	if s.LR <= 0 {
		return fmt.Errorf("learning rate must be above 0")
	}
	// Checked here rather than at the start of Run so that the form is told
	// synchronously. Discovered inside the job, it would already have stopped
	// whatever was training in order to fail.
	if s.Budget/(s.Batch*s.Context) < 1 {
		return fmt.Errorf(
			"a budget of %d tokens is less than one step of %d x %d = %d tokens; raise the budget",
			s.Budget, s.Batch, s.Context, s.Batch*s.Context)
	}
	return nil
}

// heads is not a Spec field. The experiment varies the tokenizer and holds
// everything else fixed; making the head count adjustable would let two runs
// differ in a way the results table does not show.
const heads = 4

// Result is one variant's outcome.
type Result struct {
	Label         string
	Vocab         int
	BytesPerToken float64
	Tokens        int
	Steps         int
	ValLoss       float64
	BitsPerByte   float64
	Params        int
	Elapsed       time.Duration
	TokensPerSec  float64
	Sample        string
	Best          bool
}

// Progress reports where a running experiment has got to.
type Progress struct {
	Variant  string
	Index    int
	Total    int
	Step     int
	Steps    int
	Building bool
}

// Run trains one model per variant and returns the comparison.
//
// Partial results are returned along with ctx.Err() when cancelled, because
// half a table is still worth reading — the variants that finished are as valid
// as they would have been had the rest run.
func Run(ctx context.Context, spec Spec, corpus *data.Corpus, onProgress func(Progress)) ([]Result, error) {
	if err := spec.Validate(); err != nil {
		return nil, err
	}

	variants := Variants()
	if len(spec.Only) > 0 {
		want := make(map[string]bool, len(spec.Only))
		for _, s := range spec.Only {
			want[strings.TrimSpace(s)] = true
		}
		var filtered []Variant
		for _, v := range variants {
			if want[v.Label] {
				filtered = append(filtered, v)
			}
		}
		variants = filtered
	}
	if len(variants) == 0 {
		return nil, fmt.Errorf("no variants selected")
	}

	// Validate has already established this divides to at least one step.
	perStep := spec.Batch * spec.Context
	steps := spec.Budget / perStep

	var results []Result
	for i, v := range variants {
		select {
		case <-ctx.Done():
			return finish(results), ctx.Err()
		default:
		}

		if onProgress != nil {
			onProgress(Progress{Variant: v.Label, Index: i, Total: len(variants), Steps: steps, Building: true})
		}
		tok := v.Build(corpus.Train)
		tokens := data.Tokenize(corpus, tok)

		cfg := nn.Config{
			VocabSize: tok.VocabSize(), BlockSize: spec.Context,
			NLayer: spec.NLayer, NHead: heads, NEmbd: spec.NEmbd,
			Dropout: 0.1, TieWeights: true, Norm: "rms", Activation: "gelu",
		}
		model := nn.NewGPT(cfg, spec.Seed)

		tr := train.New(model, tokens, train.Config{
			Steps: steps, BatchSize: spec.Batch, SeqLen: spec.Context,
			PeakLR: float32(spec.LR), WeightDecay: 0.1, GradClip: 1.0,
			EvalEvery: max(1, steps/4), EvalBatches: 20, Seed: spec.Seed,
		})
		if onProgress != nil {
			idx := i
			tr.Observer = observerFunc(func(p train.Progress) {
				onProgress(Progress{
					Variant: v.Label, Index: idx, Total: len(variants),
					Step: p.Step, Steps: steps,
				})
			})
		}

		start := time.Now()
		err := tr.Run(ctx)
		elapsed := time.Since(start)
		if err != nil {
			return finish(results), err
		}

		valLoss, bpb := tr.Evaluate(0)
		results = append(results, Result{
			Label: v.Label, Vocab: tok.VocabSize(), BytesPerToken: tokens.BytesPerToken(),
			Tokens: len(tokens.Train), Steps: steps, ValLoss: valLoss, BitsPerByte: bpb,
			Params: model.NumParams(), Elapsed: elapsed,
			TokensPerSec: float64(steps*perStep) / elapsed.Seconds(),
			Sample: firstLine(train.Generate(model, tok, train.GenerateConfig{
				Prompt: "\n", MaxTokens: 90, UseCache: true,
			})),
		})
	}
	return finish(results), nil
}

// finish marks the winner: lowest bits per byte, which is the only column here
// that is comparable between tokenizers.
func finish(results []Result) []Result {
	best, bestIdx := 0.0, -1
	for i, r := range results {
		if bestIdx < 0 || r.BitsPerByte < best {
			best, bestIdx = r.BitsPerByte, i
		}
	}
	if bestIdx >= 0 {
		results[bestIdx].Best = true
	}
	return results
}

// TokensSeen is the matched-compute figure the table is built around.
func TokensSeen(spec Spec) int {
	perStep := spec.Batch * spec.Context
	return (spec.Budget / perStep) * perStep
}

type observerFunc func(train.Progress)

func (f observerFunc) OnProgress(p train.Progress) { f(p) }

func firstLine(s string) string {
	s = strings.ReplaceAll(strings.TrimSpace(s), "\n", " / ")
	if len(s) > 100 {
		s = s[:100] + "..."
	}
	return s
}
