// Package sft turns a base completion model into a chat model.
//
// It runs both stages — pretrain on the domain text, then supervised fine-tune on
// rendered conversations with the loss masked to assistant turns only — because
// the pair is the point. Fine-tuning from random weights asks the model to learn
// English and turn-taking at once, and at this scale it learns neither; running
// the stages separately makes it easy to compare a checkpoint against one that had
// a different stage 1, which is not a comparison anybody wants to debug.
//
// What the exercise demonstrates is not the facts the model ends up knowing. It is
// that a model which could only continue text learns to (a) recognise where a turn
// begins, (b) answer rather than continue, and (c) stop. Those three behaviours are
// the whole difference between a base model and a chat model.
package sft

import (
	"context"
	"fmt"
	"strings"
	"time"

	"github.com/exploded/llm/internal/autograd"
	"github.com/exploded/llm/internal/chat"
	"github.com/exploded/llm/internal/data"
	"github.com/exploded/llm/internal/metrics"
	"github.com/exploded/llm/internal/nn"
	"github.com/exploded/llm/internal/optim"
	"github.com/exploded/llm/internal/rng"
	"github.com/exploded/llm/internal/sample"
	"github.com/exploded/llm/internal/tokenizer"
	"github.com/exploded/llm/internal/train"
)

// Spec describes a fine-tuning run. Plain data, for the same reason runner.Spec
// is: it can come from a form or from a test, be logged, and be compared.
type Spec struct {
	Conversations int
	PretrainSteps int
	SFTSteps      int
	Batch         int

	NLayer  int
	NHead   int
	NEmbd   int
	Context int
	Merges  int

	PretrainLR float64
	SFTLR      float64
	Seed       uint64
}

// Default returns a spec that produces a working chat model on a CPU.
func Default() Spec {
	return Spec{
		Conversations: 6000,
		PretrainSteps: 1500,
		SFTSteps:      2000,
		Batch:         16,
		NLayer:        4,
		NHead:         4,
		NEmbd:         128,
		Context:       128,
		Merges:        512,
		PretrainLR:    1e-3,
		SFTLR:         2e-4,
		Seed:          1,
	}
}

// Limits mirror runner's, and exist for the same reason: to turn a mistyped
// number in a form into a message rather than a machine that swaps until it is
// power-cycled.
const (
	MaxConversations = 200_000
	MaxSteps         = 200_000
)

func (s Spec) Validate() error {
	if s.Conversations < 1 || s.Conversations > MaxConversations {
		return fmt.Errorf("conversations %d: must be between 1 and %d", s.Conversations, MaxConversations)
	}
	if s.PretrainSteps < 0 || s.PretrainSteps > MaxSteps {
		return fmt.Errorf("pretraining steps %d: must be between 0 and %d", s.PretrainSteps, MaxSteps)
	}
	if s.SFTSteps < 1 || s.SFTSteps > MaxSteps {
		return fmt.Errorf("fine-tuning steps %d: must be between 1 and %d", s.SFTSteps, MaxSteps)
	}
	if s.NEmbd%s.NHead != 0 {
		return fmt.Errorf("embedding width %d must divide evenly by %d heads", s.NEmbd, s.NHead)
	}
	if s.Batch < 1 || s.Context < 2 || s.NLayer < 1 || s.NHead < 1 || s.NEmbd < 1 {
		return fmt.Errorf("layers, heads, width, context and batch must all be positive")
	}
	if s.Merges < 1 {
		return fmt.Errorf("merges %d: must be at least 1", s.Merges)
	}
	if s.PretrainLR <= 0 || s.SFTLR <= 0 {
		return fmt.Errorf("learning rates must be above 0")
	}
	return nil
}

// Stage names, published so the UI can say which half of the run is in progress.
const (
	StagePretrain = "pretraining"
	StageFineTune = "fine-tuning"
	StageEvaluate = "evaluating"
)

// Build is a constructed but untrained fine-tuning run.
type Build struct {
	Spec     Spec
	Model    *nn.GPT
	Tok      tokenizer.Tokenizer
	Template *chat.Template
	Config   nn.Config
	Corpus   *data.Corpus

	conversations []chat.Conversation
	evalQuestions []chat.EvalQuestion
}

// New generates the corpus, trains the tokenizer and constructs the model.
//
// The tokenizer reserves the chat markers before anything is trained. It has to:
// the markers are what the model learns turn structure from, and ids allocated
// afterwards would shift every other token.
func New(spec Spec) (*Build, error) {
	if err := spec.Validate(); err != nil {
		return nil, err
	}

	conversations, evalQs := chat.GenerateCorpus(spec.Conversations, spec.Seed)
	domain := chat.CorpusText(conversations)

	tok := tokenizer.TrainBPE(domain, tokenizer.BPEConfig{
		NumMerges:    spec.Merges,
		PreTokenize:  true,
		SpecialNames: tokenizer.ChatSpecials(),
	})
	tmpl, err := chat.NewTemplate(tok)
	if err != nil {
		return nil, err
	}

	cfg := nn.Config{
		VocabSize: tok.VocabSize(), BlockSize: spec.Context,
		NLayer: spec.NLayer, NHead: spec.NHead, NEmbd: spec.NEmbd,
		Dropout: 0.1, TieWeights: true, Norm: "rms", Activation: "gelu",
	}

	return &Build{
		Spec:          spec,
		Model:         nn.NewGPT(cfg, spec.Seed),
		Tok:           tok,
		Template:      tmpl,
		Config:        cfg,
		Corpus:        data.Split("dialogue", domain, 0.1),
		conversations: conversations,
		evalQuestions: evalQs,
	}, nil
}

// MaskStats reports how much of the fine-tuning data is actually scored.
//
// Worth surfacing rather than assuming. Near 100% means the mask is not being
// applied and the model is being trained to produce the user's turns as well;
// near 0% means it is inverted. Roughly half is what balanced dialogue gives.
type MaskStats struct {
	Examples  int
	Positions int
	Scored    int
	Percent   float64
	Warning   string
}

// Result is what a completed fine-tuning run produced.
type Result struct {
	Mask     MaskStats
	Accuracy metrics.Accuracy
	Answers  []Answer
	Elapsed  time.Duration

	// BaseSample is the model's reply to a question *before* fine-tuning. Kept
	// because it is the most direct evidence of what stage 2 does: the same prompt
	// produces a continuation before and an answer after.
	BaseSample string
}

// Answer is one held-out question and what the model said.
type Answer struct {
	Question string
	Want     string
	Got      string
	Correct  bool
}

// Run executes both stages and evaluates the result.
//
// The observer receives progress from both stages, with TotalSteps spanning the
// whole run rather than resetting between them, so a progress bar does not jump
// backwards halfway through.
func (b *Build) Run(ctx context.Context, obs train.Observer, onStage func(stage string)) (Result, error) {
	start := time.Now()
	var res Result

	total := b.Spec.PretrainSteps + b.Spec.SFTSteps

	// --- stage 1: pretrain on the domain text ---
	if b.Spec.PretrainSteps > 0 {
		if onStage != nil {
			onStage(StagePretrain)
		}
		tokens := data.Tokenize(b.Corpus, b.Tok)
		tr := train.New(b.Model, tokens, train.Config{
			Steps: b.Spec.PretrainSteps, BatchSize: b.Spec.Batch, SeqLen: b.Spec.Context,
			PeakLR: float32(b.Spec.PretrainLR), WeightDecay: 0.1, GradClip: 1.0,
			EvalEvery: 200, EvalBatches: 10, Seed: b.Spec.Seed,
		})
		tr.Observer = offsetObserver{obs: obs, offset: 0, total: total}
		if err := tr.Run(ctx); err != nil {
			return res, err
		}

		res.BaseSample = oneLine(train.Generate(b.Model, b.Tok, train.GenerateConfig{
			Prompt: "what colour is the cat?", MaxTokens: 60, UseCache: true,
			Sampling: sample.Config{Temperature: 0.6, TopK: 40, Seed: 1},
		}))
	}

	// --- stage 2: supervised fine-tuning ---
	if onStage != nil {
		onStage(StageFineTune)
	}
	examples := b.buildExamples()
	if len(examples) == 0 {
		return res, fmt.Errorf(
			"no conversation fits in a context of %d tokens; use a longer context", b.Spec.Context)
	}
	res.Mask = maskStats(examples)

	if err := b.fineTune(ctx, examples, offsetObserver{
		obs: obs, offset: b.Spec.PretrainSteps, total: total,
	}); err != nil {
		return res, err
	}

	// --- evaluation ---
	if onStage != nil {
		onStage(StageEvaluate)
	}
	acc, answers, err := b.Evaluate(ctx, 0)
	if err != nil {
		return res, err
	}
	res.Accuracy, res.Answers = acc, answers
	res.Elapsed = time.Since(start)
	return res, nil
}

// example is one rendered conversation with its loss mask applied.
type example struct {
	inputs  []int
	targets []int
	scored  int
}

func (b *Build) buildExamples() []example {
	var out []example
	for _, c := range b.conversations {
		in, tg := b.Template.Render(c, false)
		if len(in) < 2 || len(in) > b.Spec.Context {
			continue
		}
		scored := 0
		for _, t := range tg {
			if t != autograd.IgnoreIndex {
				scored++
			}
		}
		if scored == 0 {
			continue
		}
		out = append(out, example{inputs: in, targets: tg, scored: scored})
	}
	return out
}

func maskStats(examples []example) MaskStats {
	st := MaskStats{Examples: len(examples)}
	for _, e := range examples {
		st.Positions += len(e.targets)
		st.Scored += e.scored
	}
	if st.Positions > 0 {
		st.Percent = 100 * float64(st.Scored) / float64(st.Positions)
	}
	switch {
	case st.Percent > 90:
		st.Warning = "nearly every position is scored; the mask may not be applied at all"
	case st.Percent < 10:
		st.Warning = "almost nothing is scored; the mask may be inverted"
	}
	return st
}

// fineTune trains on padded batches of rendered conversations.
//
// Two differences from pretraining, both deliberate:
//
//   - A much lower learning rate, and no warmup. The model already works; the aim
//     is to adjust its behaviour, not relearn the language. A pretraining-sized
//     rate here erases what stage 1 taught — catastrophic forgetting — and it shows
//     up as fluent text that ignores the question.
//   - Padding positions are set to IgnoreIndex, so a short conversation batched
//     with long ones contributes nothing from its padding.
func (b *Build) fineTune(ctx context.Context, examples []example, obs train.Observer) error {
	params := optim.ToParams(b.Model.Params())
	opt := optim.New(params, optim.Config{LR: float32(b.Spec.SFTLR), WeightDecay: 0.01})
	r := rng.New(b.Spec.Seed)
	start := time.Now()

	seq := b.Model.Cfg.BlockSize
	batch := b.Spec.Batch

	for step := 0; step < b.Spec.SFTSteps; step++ {
		select {
		case <-ctx.Done():
			return ctx.Err()
		default:
		}

		inputs := make([]int, batch*seq)
		targets := make([]int, batch*seq)
		for i := range targets {
			targets[i] = autograd.IgnoreIndex
		}
		scored := 0
		for bi := 0; bi < batch; bi++ {
			e := examples[r.Intn(len(examples))]
			n := min(len(e.inputs), seq)
			copy(inputs[bi*seq:], e.inputs[:n])
			copy(targets[bi*seq:], e.targets[:n])
			for _, t := range e.targets[:n] {
				if t != autograd.IgnoreIndex {
					scored++
				}
			}
		}
		if scored == 0 {
			continue
		}

		opt.ZeroGrad()
		tp := autograd.NewTape()
		logits := b.Model.Forward(tp, inputs, batch, seq, r)
		loss := tp.CrossEntropy(logits, targets)
		tp.Backward(loss)
		gradNorm := optim.ClipGradNorm(params, 1.0)
		opt.Step(float32(b.Spec.SFTLR))

		if obs != nil && (step%25 == 0 || step == b.Spec.SFTSteps-1) {
			elapsed := time.Since(start)
			obs.OnProgress(train.Progress{
				Step: step + 1, TotalSteps: b.Spec.SFTSteps,
				TrainLoss: float64(loss.Val.Data[0]),
				LR:        float32(b.Spec.SFTLR), GradNorm: gradNorm,
				Elapsed:      elapsed,
				TokensPerSec: float64((step+1)*batch*seq) / elapsed.Seconds(),
			})
		}
	}
	return nil
}

// Evaluate scores the model on held-out questions.
//
// Greedy decoding, deliberately: a factual question has one answer, and sampling
// would make the score depend on the seed. limit caps how many questions are
// asked, since each one is a generation; 0 means all of them.
func (b *Build) Evaluate(ctx context.Context, limit int) (metrics.Accuracy, []Answer, error) {
	var acc metrics.Accuracy
	var out []Answer

	questions := b.evalQuestions
	if limit > 0 && limit < len(questions) {
		questions = questions[:limit]
	}
	for _, q := range questions {
		select {
		case <-ctx.Done():
			return acc, out, ctx.Err()
		default:
		}
		conv := chat.Conversation{{Role: chat.RoleUser, Text: q.Question}}
		prompt := b.Tok.Decode(b.Template.RenderPrompt(conv))
		reply := strings.TrimSpace(train.Generate(b.Model, b.Tok, train.GenerateConfig{
			Prompt: prompt, MaxTokens: 40, UseCache: true,
			StopAt:   []int{b.Template.EndID()},
			Sampling: sample.Config{Temperature: 0, Seed: 1},
		}))
		ok := q.Matches(reply)
		acc.Add(ok)
		out = append(out, Answer{Question: q.Question, Want: q.Fact, Got: oneLine(reply), Correct: ok})
	}
	return acc, out, nil
}

// offsetObserver renumbers a stage's steps into the whole run's timeline.
//
// Without it the progress bar restarts at zero when fine-tuning begins, which
// reads as "the run crashed and started over" rather than "stage 2 of 2".
type offsetObserver struct {
	obs    train.Observer
	offset int
	total  int
}

func (o offsetObserver) OnProgress(p train.Progress) {
	if o.obs == nil {
		return
	}
	p.Step += o.offset
	p.TotalSteps = o.total
	o.obs.OnProgress(p)
}

func oneLine(s string) string {
	s = strings.Join(strings.Fields(strings.ReplaceAll(s, "\n", " ")), " ")
	if len(s) > 80 {
		s = s[:80] + "..."
	}
	return s
}
