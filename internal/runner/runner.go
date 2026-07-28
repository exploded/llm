// Package runner turns a set of run parameters into a model ready to train.
//
// It exists so the command line and the dashboard build a run the same way. The
// two entry points diverging is not a hypothetical risk: they would each need to
// pick a tokenizer, size a model, tokenize a corpus and wire up a sampler, and
// any drift between them makes a UI-started run quietly different from the CLI
// run it is supposed to reproduce.
//
// Nothing here knows about HTTP or about flags. It takes a Spec — plain data,
// with no pointers or interfaces — and returns a built Run.
package runner

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/exploded/llm/internal/data"
	"github.com/exploded/llm/internal/nn"
	"github.com/exploded/llm/internal/sample"
	"github.com/exploded/llm/internal/tokenizer"
	"github.com/exploded/llm/internal/train"
)

// ValFraction is the share of each corpus held out for validation.
//
// Not a Spec field: changing it between runs silently changes what the
// validation loss measures, so two runs would stop being comparable while
// appearing to be. It is one number, fixed for every run in the project.
const ValFraction = 0.1

// Spec is a complete description of a training run.
//
// Deliberately plain data: it can be built from command-line flags, decoded from
// a form, compared, logged and stored in a checkpoint without dragging any
// behaviour along with it.
type Spec struct {
	// Data.
	Corpus string // corpus name, without directory or extension

	// Tokenizer.
	Tokenizer   string // byte, char, word or bpe
	Merges      int    // BPE merge count
	PreTokenize bool   // split on word boundaries before merging (BPE)
	WordVocab   int    // word tokenizer vocabulary cap

	// Model.
	NLayer     int
	NHead      int
	NEmbd      int
	Context    int
	Dropout    float64
	TieWeights bool
	Norm       string // rms or layer
	Activation string // gelu or silu

	// Training.
	Steps       int
	Batch       int
	LR          float64
	WeightDecay float64
	EvalEvery   int
	SampleEvery int
	Seed        uint64
}

// Default returns the run the New run page opens with.
//
// BPE rather than char, and 1e-3 rather than 3e-4. Both were measured on this
// corpus at the default shape and 250 steps, held at matched *steps* because
// that is what the form asks for:
//
//	char, 3e-4    3.6729 bits/byte    2m52s
//	char, 1e-3    3.5350             2m50s
//	bpe,  3e-4    3.1202             3m22s
//	bpe,  1e-3    2.8307             3m21s
//
// A 23% better model for 18% more wall clock, and the two changes compound. The
// ordering agrees with the tokenizer study at matched tokens, so it is not an
// artefact of holding steps constant.
//
// Note that per-token loss ranks these backwards — char looks twice as good on
// it. That is the trap internal/metrics documents, and it is why the figure
// above is bits per byte.
//
// Char remains one dropdown away, and is still the right choice for checking
// against published char-level results, which exist for this corpus and no other.
func Default() Spec {
	return Spec{
		Corpus:      "shakespeare",
		Tokenizer:   "bpe",
		Merges:      1024,
		PreTokenize: true,
		WordVocab:   4096,

		NLayer:     4,
		NHead:      4,
		NEmbd:      128,
		Context:    128,
		Dropout:    0.1,
		TieWeights: true,
		Norm:       "rms",
		Activation: "gelu",

		Steps:       2000,
		Batch:       16,
		LR:          1e-3,
		WeightDecay: 0.1,
		EvalEvery:   100,
		SampleEvery: 250,
		Seed:        1,
	}
}

// Limits are the largest values Validate accepts.
//
// This is a toy trainer running on a CPU, and the constructors below allocate
// eagerly: a mistyped embedding width does not produce a slow run, it produces a
// machine that swaps until it is power-cycled. The ceilings are far above
// anything useful here and exist only to turn a typo into an error message.
const (
	MaxLayers  = 32
	MaxHeads   = 32
	MaxEmbd    = 2048
	MaxContext = 2048
	MaxBatch   = 512
	MaxSteps   = 1_000_000
	MaxMerges  = 50_000
)

// Validate reports why a spec cannot be run, if it cannot.
//
// Every constructor downstream — nn.Config, data.Split, data.NewBatcher —
// signals bad input by panicking, which is right for a programming error and
// wrong for a number typed into a form. This turns the same conditions into an
// error the UI can render next to the field that caused it.
func (s Spec) Validate() error {
	switch s.Tokenizer {
	case "byte", "char", "word", "bpe":
	default:
		return fmt.Errorf("tokenizer %q: must be byte, char, word or bpe", s.Tokenizer)
	}
	if s.Tokenizer == "bpe" && (s.Merges < 1 || s.Merges > MaxMerges) {
		return fmt.Errorf("merges %d: must be between 1 and %d", s.Merges, MaxMerges)
	}
	if s.Tokenizer == "word" && s.WordVocab < 1 {
		return fmt.Errorf("word vocabulary %d: must be at least 1", s.WordVocab)
	}

	switch s.Norm {
	case "rms", "layer":
	default:
		return fmt.Errorf("normalisation %q: must be rms or layer", s.Norm)
	}
	switch s.Activation {
	case "gelu", "silu":
	default:
		return fmt.Errorf("activation %q: must be gelu or silu", s.Activation)
	}

	if err := inRange("layers", s.NLayer, 1, MaxLayers); err != nil {
		return err
	}
	if err := inRange("heads", s.NHead, 1, MaxHeads); err != nil {
		return err
	}
	if err := inRange("embedding width", s.NEmbd, 1, MaxEmbd); err != nil {
		return err
	}
	if err := inRange("context", s.Context, 2, MaxContext); err != nil {
		return err
	}
	if err := inRange("batch size", s.Batch, 1, MaxBatch); err != nil {
		return err
	}
	if err := inRange("steps", s.Steps, 1, MaxSteps); err != nil {
		return err
	}

	// nn.Config panics on this one, and it is the mistake most easily made by
	// hand: heads must divide the width evenly or they cannot have equal size.
	if s.NEmbd%s.NHead != 0 {
		return fmt.Errorf("embedding width %d must divide evenly by %d heads (try %d or %d)",
			s.NEmbd, s.NHead, (s.NEmbd/s.NHead)*s.NHead, ((s.NEmbd/s.NHead)+1)*s.NHead)
	}
	if s.Dropout < 0 || s.Dropout >= 1 {
		return fmt.Errorf("dropout %v: must be at least 0 and below 1", s.Dropout)
	}
	if s.LR <= 0 {
		return fmt.Errorf("learning rate %v: must be above 0", s.LR)
	}
	if s.WeightDecay < 0 {
		return fmt.Errorf("weight decay %v: cannot be negative", s.WeightDecay)
	}
	if s.EvalEvery < 0 || s.SampleEvery < 0 {
		return fmt.Errorf("evaluation and sampling intervals cannot be negative")
	}
	if strings.TrimSpace(s.Corpus) == "" {
		return fmt.Errorf("no corpus selected")
	}
	return nil
}

func inRange(name string, v, lo, hi int) error {
	if v < lo || v > hi {
		return fmt.Errorf("%s %d: must be between %d and %d", name, v, lo, hi)
	}
	return nil
}

// Run is a built, ready-to-train model with everything it needs.
type Run struct {
	Spec    Spec
	Model   *nn.GPT
	Tok     tokenizer.Tokenizer
	Corpus  *data.Corpus
	Tokens  *data.TokenSet
	Trainer *train.Trainer

	// ModelCfg is the resolved model configuration, which the spec alone does not
	// determine — the vocabulary size comes from the trained tokenizer.
	ModelCfg nn.Config

	// Allowed marks, by token id, the ids that occur in the training split. It is
	// handed to the sampler so generation cannot emit a token the model was never
	// trained to produce. See sample.Config.Allowed for why that gap exists and
	// why it is worth closing.
	Allowed []bool
}

// Build resolves a spec into a run: loads the corpus, trains the tokenizer,
// constructs the model and wires up the trainer.
//
// Expensive — training a BPE tokenizer on a megabyte of text takes seconds — so
// callers that must stay responsive should run it off the request path.
func Build(spec Spec, dir string) (_ *Run, err error) {
	// The constructors below panic on input they consider impossible. Validate
	// catches the cases that are reachable from a form, and this converts
	// anything that slips past into an error rather than taking down the process
	// that called us.
	defer func() {
		if r := recover(); r != nil {
			err = fmt.Errorf("building the run: %v", r)
		}
	}()

	if err := spec.Validate(); err != nil {
		return nil, err
	}

	path, err := CorpusPath(dir, spec.Corpus)
	if err != nil {
		return nil, err
	}
	corpus, err := data.LoadFile(path, ValFraction)
	if err != nil {
		return nil, err
	}

	tok, err := buildTokenizer(spec, corpus.Train)
	if err != nil {
		return nil, err
	}
	tokens := data.Tokenize(corpus, tok)

	// A context longer than the corpus cannot produce a single batch, and
	// data.NewBatcher panics rather than returning short. Caught here because the
	// combination — long context, small corpus — is easy to reach from the form.
	if len(tokens.Train) < spec.Context+1 {
		return nil, fmt.Errorf("context %d needs at least %d training tokens but %q tokenized to %d; "+
			"use a shorter context, a bigger corpus, or a tokenizer with smaller tokens",
			spec.Context, spec.Context+1, spec.Corpus, len(tokens.Train))
	}
	if len(tokens.Val) < spec.Context+1 {
		return nil, fmt.Errorf("validation split tokenized to %d tokens, too few for a context of %d",
			len(tokens.Val), spec.Context)
	}

	cfg := nn.Config{
		VocabSize:  tok.VocabSize(),
		BlockSize:  spec.Context,
		NLayer:     spec.NLayer,
		NHead:      spec.NHead,
		NEmbd:      spec.NEmbd,
		Dropout:    float32(spec.Dropout),
		TieWeights: spec.TieWeights,
		Norm:       spec.Norm,
		Activation: spec.Activation,
	}
	model := nn.NewGPT(cfg, spec.Seed)

	tr := train.New(model, tokens, train.Config{
		Steps:       spec.Steps,
		BatchSize:   spec.Batch,
		SeqLen:      spec.Context,
		PeakLR:      float32(spec.LR),
		WeightDecay: float32(spec.WeightDecay),
		GradClip:    1.0,
		EvalEvery:   spec.EvalEvery,
		EvalBatches: 20,
		SampleEvery: spec.SampleEvery,
		Seed:        spec.Seed,
	})

	// Periodic samples during training. Watching these improve is the most
	// informative signal available — far more than the loss number, which cannot
	// distinguish "learning English" from "learning to repeat the most common
	// token".
	allowed := allowedTokens(tokens.Train, tok)

	tr.Sampler = func(m *nn.GPT, maxTokens int) string {
		return train.Generate(m, tok, train.GenerateConfig{
			Prompt:    "\n",
			MaxTokens: maxTokens,
			UseCache:  true,
			Sampling: sample.Config{
				Temperature: 0.8, TopK: 40, TopP: 0.95, Seed: 7,
				Allowed: allowed,
			},
		})
	}

	return &Run{
		Spec: spec, Model: model, Tok: tok, Corpus: corpus,
		Tokens: tokens, Trainer: tr, ModelCfg: cfg, Allowed: allowed,
	}, nil
}

// allowedTokens marks every id the training split contains.
//
// Special tokens are marked too, even when the base corpus never uses one. They
// are not vocabulary the model guesses at — a chat template emits them at fixed
// positions and generation stops on one — so masking them would leave a stop
// token that can never be reached, which is a worse failure than the one being
// prevented.
func allowedTokens(train []int, tok tokenizer.Tokenizer) []bool {
	allowed := make([]bool, tok.VocabSize())
	for _, id := range train {
		if id >= 0 && id < len(allowed) {
			allowed[id] = true
		}
	}
	if sp := tok.Specials(); sp != nil {
		for _, name := range sp.Names() {
			if id, ok := sp.ID(name); ok && id >= 0 && id < len(allowed) {
				allowed[id] = true
			}
		}
	}
	return allowed
}

func buildTokenizer(spec Spec, corpus string) (tokenizer.Tokenizer, error) {
	switch spec.Tokenizer {
	case "byte":
		return tokenizer.NewByteLevel(nil), nil
	case "char":
		return tokenizer.TrainChar(corpus, nil), nil
	case "word":
		return tokenizer.TrainWord(corpus, spec.WordVocab, nil), nil
	case "bpe":
		return tokenizer.TrainBPE(corpus, tokenizer.BPEConfig{
			NumMerges:   spec.Merges,
			PreTokenize: spec.PreTokenize,
		}), nil
	}
	return nil, fmt.Errorf("unknown tokenizer %q", spec.Tokenizer)
}

// ---------------------------------------------------------------------------
// Corpus discovery
// ---------------------------------------------------------------------------

// Corpora lists the corpus names available in dir.
//
// The UI offers these as a fixed list rather than a path field. That is partly
// convenience and mostly not: a free-text path posted to a local server is an
// arbitrary-file-read, and "it is only bound to localhost" is not a reason to
// build one.
func Corpora(dir string) []string {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil
	}
	var out []string
	for _, e := range entries {
		if e.IsDir() || !strings.EqualFold(filepath.Ext(e.Name()), ".txt") {
			continue
		}
		name := strings.TrimSuffix(e.Name(), filepath.Ext(e.Name()))
		if name == "manifest" {
			continue // the fetch manifest, not a corpus
		}
		out = append(out, name)
	}
	sort.Strings(out)
	return out
}

// CorpusPath resolves a corpus name to a file, rejecting anything that is not
// one of the names Corpora reports.
//
// Matching against the listing rather than sanitising the string: a deny-list of
// "..", separators and absolute paths is the kind of check that is one encoding
// away from being wrong, and there is no need for it when the set of valid
// answers is known and small.
func CorpusPath(dir, name string) (string, error) {
	for _, c := range Corpora(dir) {
		if c == name {
			return filepath.Join(dir, name+".txt"), nil
		}
	}
	if name == "" {
		return "", fmt.Errorf("no corpus selected")
	}
	return "", fmt.Errorf("no corpus named %q in %s; fetch or generate one on the Corpora page",
		name, dir)
}
