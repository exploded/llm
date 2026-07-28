// Package train runs the training loop.
//
// The loop is deliberately free of any presentation concern: it publishes
// structured Progress events to an observer and knows nothing about terminals,
// web servers or SSE. That is what lets the dashboard attach to a run without the
// trainer depending on it, and it keeps the loop testable without a browser.
package train

import (
	"context"
	"fmt"
	"io"
	"time"

	"github.com/exploded/llm/internal/autograd"
	"github.com/exploded/llm/internal/data"
	"github.com/exploded/llm/internal/metrics"
	"github.com/exploded/llm/internal/nn"
	"github.com/exploded/llm/internal/optim"
	"github.com/exploded/llm/internal/rng"
)

// Config configures a training run.
type Config struct {
	Steps       int
	BatchSize   int
	SeqLen      int
	PeakLR      float32
	WeightDecay float32
	GradClip    float32

	EvalEvery       int
	EvalBatches     int
	SampleEvery     int
	CheckpointEvery int

	Seed uint64
}

// DefaultConfig returns settings that train the toy model on Shakespeare in a few
// minutes.
func DefaultConfig() Config {
	return Config{
		Steps:           2000,
		BatchSize:       16,
		SeqLen:          128,
		PeakLR:          3e-4,
		WeightDecay:     0.1,
		GradClip:        1.0,
		EvalEvery:       100,
		EvalBatches:     20,
		SampleEvery:     250,
		CheckpointEvery: 500,
		Seed:            1,
	}
}

// Progress is one training update, published to observers.
type Progress struct {
	Step       int
	TotalSteps int
	TrainLoss  float64
	LR         float32
	GradNorm   float64

	// Validation figures, present only on evaluation steps.
	HasEval       bool
	ValLoss       float64
	ValBitsByte   float64
	ValPerplexity float64

	TokensPerSec float64
	Elapsed      time.Duration
	ETA          time.Duration

	// Sample is generated text, present only on sampling steps.
	Sample string
}

// Observer receives training progress.
//
// An interface rather than a channel so that a no-op observer costs nothing and
// so the console and the web dashboard can both attach without the loop knowing
// how many there are.
type Observer interface {
	OnProgress(Progress)
}

// ObserverFunc adapts a function to the Observer interface.
type ObserverFunc func(Progress)

// OnProgress implements Observer.
func (f ObserverFunc) OnProgress(p Progress) { f(p) }

// MultiObserver fans progress out to several observers.
type MultiObserver []Observer

// OnProgress implements Observer.
func (m MultiObserver) OnProgress(p Progress) {
	for _, o := range m {
		if o != nil {
			o.OnProgress(p)
		}
	}
}

// Sampler generates text for the periodic samples, supplied by the caller so the
// trainer does not depend on the tokenizer or sampling packages.
type Sampler func(model *nn.GPT, maxTokens int) string

// Trainer runs a training loop.
type Trainer struct {
	Model  *nn.GPT
	Cfg    Config
	Tokens *data.TokenSet

	Observer Observer
	Sampler  Sampler

	opt      *optim.AdamW
	params   []optim.Parameter
	schedule optim.Schedule
	rng      *rng.R
}

// New creates a trainer.
func New(model *nn.GPT, tokens *data.TokenSet, cfg Config) *Trainer {
	params := optim.ToParams(model.Params())
	return &Trainer{
		Model:  model,
		Cfg:    cfg,
		Tokens: tokens,
		params: params,
		opt: optim.New(params, optim.Config{
			LR:          cfg.PeakLR,
			WeightDecay: cfg.WeightDecay,
		}),
		schedule: optim.DefaultSchedule(cfg.PeakLR, cfg.Steps),
		rng:      rng.New(cfg.Seed),
	}
}

// Optimizer exposes the optimiser, for checkpointing.
func (t *Trainer) Optimizer() *optim.AdamW { return t.opt }

// Run trains for the configured number of steps, honouring context cancellation.
func (t *Trainer) Run(ctx context.Context) error {
	cfg := t.Cfg
	batcher := data.NewBatcher(t.Tokens.Train, cfg.BatchSize, cfg.SeqLen, t.Tokens.TrainBytes, cfg.Seed)

	start := time.Now()
	tokensSeen := 0

	for step := 0; step < cfg.Steps; step++ {
		select {
		case <-ctx.Done():
			return ctx.Err()
		default:
		}

		lr := t.schedule.LR(step)
		batch := batcher.Next()

		t.opt.ZeroGrad()
		tp := autograd.NewTape() // training mode: dropout active
		logits := t.Model.Forward(tp, batch.Inputs, batch.Batch, batch.Seq, t.rng)
		loss := tp.CrossEntropy(logits, batch.Targets)
		tp.Backward(loss)

		gradNorm := optim.ClipGradNorm(t.params, cfg.GradClip)
		t.opt.Step(lr)

		tokensSeen += batch.Tokens()
		trainLoss := float64(loss.Val.Data[0])

		p := Progress{
			Step:         step + 1,
			TotalSteps:   cfg.Steps,
			TrainLoss:    trainLoss,
			LR:           lr,
			GradNorm:     gradNorm,
			Elapsed:      time.Since(start),
			TokensPerSec: float64(tokensSeen) / time.Since(start).Seconds(),
		}
		if step > 0 {
			perStep := time.Since(start) / time.Duration(step+1)
			p.ETA = perStep * time.Duration(cfg.Steps-step-1)
		}

		if cfg.EvalEvery > 0 && ((step+1)%cfg.EvalEvery == 0 || step == cfg.Steps-1) {
			valLoss, bpb := t.Evaluate(cfg.EvalBatches)
			p.HasEval = true
			p.ValLoss = valLoss
			p.ValBitsByte = bpb
			p.ValPerplexity = metrics.Perplexity(valLoss)
		}

		if t.Sampler != nil && cfg.SampleEvery > 0 && (step+1)%cfg.SampleEvery == 0 {
			p.Sample = t.Sampler(t.Model, 200)
		}

		if t.Observer != nil {
			t.Observer.OnProgress(p)
		}
	}
	return nil
}

// Evaluate measures held-out loss and bits per byte.
//
// Runs on an eval tape so dropout is off — with dropout active the validation
// number would be both worse and noisy, and would not be comparable between runs.
//
// Loss is accumulated token-weighted rather than as a mean of per-batch means,
// because the final batch is usually short. See internal/metrics.
func (t *Trainer) Evaluate(maxBatches int) (meanLoss, bitsPerByte float64) {
	batches := data.SequentialBatches(t.Tokens.Val, t.Cfg.BatchSize, t.Cfg.SeqLen, t.Tokens.ValBytes)
	if len(batches) == 0 {
		return 0, 0
	}
	if maxBatches > 0 && len(batches) > maxBatches {
		batches = batches[:maxBatches]
	}

	var acc metrics.LossAccumulator
	for _, b := range batches {
		tp := autograd.NewEvalTape()
		logits := t.Model.Forward(tp, b.Inputs, b.Batch, b.Seq, t.rng)
		loss, scored := autograd.CrossEntropyStats(logits.Val, b.Targets)
		acc.Add(loss, scored, b.SourceBytes)
	}
	return acc.MeanLoss(), acc.BitsPerByte()
}

// ConsoleObserver prints progress to a writer.
type ConsoleObserver struct {
	W       io.Writer
	Every   int
	lastLen int
}

// OnProgress implements Observer.
func (c *ConsoleObserver) OnProgress(p Progress) {
	every := c.Every
	if every <= 0 {
		every = 10
	}
	if p.HasEval || p.Sample != "" || p.Step%every == 0 || p.Step == p.TotalSteps {
		line := fmt.Sprintf("step %5d/%d  loss %7.4f  lr %.2e  |g| %6.3f  %6.0f tok/s  eta %s",
			p.Step, p.TotalSteps, p.TrainLoss, p.LR, p.GradNorm, p.TokensPerSec, shortDur(p.ETA))
		if p.HasEval {
			line += fmt.Sprintf("\n  val loss %.4f  bits/byte %.4f  perplexity %.1f",
				p.ValLoss, p.ValBitsByte, p.ValPerplexity)
		}
		fmt.Fprintln(c.W, line)
		if p.Sample != "" {
			fmt.Fprintf(c.W, "  --- sample ---\n%s\n  --------------\n", indent(p.Sample))
		}
	}
}

func indent(s string) string {
	out := "  "
	for _, r := range s {
		out += string(r)
		if r == '\n' {
			out += "  "
		}
	}
	return out
}

func shortDur(d time.Duration) string {
	if d <= 0 {
		return "-"
	}
	if d < time.Minute {
		return fmt.Sprintf("%.0fs", d.Seconds())
	}
	if d < time.Hour {
		return fmt.Sprintf("%dm%02ds", int(d.Minutes()), int(d.Seconds())%60)
	}
	return fmt.Sprintf("%dh%02dm", int(d.Hours()), int(d.Minutes())%60)
}
