// Package optim implements the optimiser, gradient clipping and learning-rate
// schedule.
package optim

import (
	"math"

	"github.com/exploded/llm/internal/tensor"
)

// Parameter is the optimiser's view of a trainable tensor.
//
// Deliberately an interface rather than a concrete type from the model package.
// The optimiser has no business knowing what a transformer is, and depending on
// the model package would create an import cycle the moment the model's tests
// wanted to train something. Three methods are all an optimiser actually needs.
type Parameter interface {
	// Val is the parameter tensor, updated in place.
	Val() *tensor.Tensor

	// Grad is the accumulated gradient.
	Grad() *tensor.Tensor

	// Decays reports whether weight decay applies. See the model package for why
	// biases, normalisation gains and embeddings are excluded.
	Decays() bool
}

// ToParams converts a slice of concrete parameters into the interface slice the
// optimiser takes, so callers need not write the loop.
func ToParams[T Parameter](ps []T) []Parameter {
	out := make([]Parameter, len(ps))
	for i, p := range ps {
		out[i] = p
	}
	return out
}

// AdamW is Adam with decoupled weight decay.
//
// # Adam in one paragraph
//
// Adam keeps two running averages per parameter: the mean of recent gradients
// (momentum) and the mean of their squares. It steps in the direction of the
// first, scaled by the reciprocal square root of the second. The effect is that
// each parameter gets its own effective learning rate — parameters with
// consistently large gradients take proportionally smaller steps. That is what
// makes a single global learning rate workable across an embedding table and a
// LayerNorm gain, whose natural gradient scales differ by orders of magnitude.
//
// # Why "decoupled" decay is a separate thing
//
// Original Adam implemented weight decay by adding lambda*w to the gradient. That
// is subtly wrong, because the addition then passes through Adam's per-parameter
// normalisation — so a parameter with large gradients gets its decay divided down,
// and the amount of regularisation a weight receives depends on its gradient
// history rather than on the decay setting. AdamW instead applies decay directly
// to the weight, outside the adaptive step, so it means what it says.
type AdamW struct {
	LR          float32
	Beta1       float32
	Beta2       float32
	Eps         float32
	WeightDecay float32

	params []Parameter
	m      []*tensor.Tensor // first moment
	v      []*tensor.Tensor // second moment
	step   int
}

// Config configures the optimiser.
type Config struct {
	LR          float32
	Beta1       float32
	Beta2       float32
	Eps         float32
	WeightDecay float32
}

// DefaultConfig returns the settings used for transformer training.
//
// Beta2 is 0.95 rather than Adam's usual 0.999. The second-moment average then
// forgets over roughly 20 steps instead of 1000, which suits language modelling
// where gradient scale changes quickly early in training; 0.999 adapts too slowly
// and the first few hundred steps take badly-sized steps.
func DefaultConfig() Config {
	return Config{
		LR:          3e-4,
		Beta1:       0.9,
		Beta2:       0.95,
		Eps:         1e-8,
		WeightDecay: 0.1,
	}
}

// New creates an optimiser over the given parameters.
func New(params []Parameter, cfg Config) *AdamW {
	if cfg.Beta1 == 0 {
		cfg.Beta1 = 0.9
	}
	if cfg.Beta2 == 0 {
		cfg.Beta2 = 0.95
	}
	if cfg.Eps == 0 {
		cfg.Eps = 1e-8
	}
	o := &AdamW{
		LR:          cfg.LR,
		Beta1:       cfg.Beta1,
		Beta2:       cfg.Beta2,
		Eps:         cfg.Eps,
		WeightDecay: cfg.WeightDecay,
		params:      params,
	}
	for _, p := range params {
		o.m = append(o.m, tensor.New(p.Val().Shape...))
		o.v = append(o.v, tensor.New(p.Val().Shape...))
	}
	return o
}

// Step applies one optimiser update at the given learning rate.
func (o *AdamW) Step(lr float32) {
	o.step++

	// Bias correction.
	//
	// Both moment estimates start at zero, so early on they are biased towards
	// zero — after one step the momentum is only (1-beta1) of the true gradient.
	// Dividing by (1-beta^t) removes that exactly. Without it the first few
	// hundred steps take steps far smaller than intended, which looks like a
	// learning rate that is too low and invites the wrong fix.
	bc1 := 1 - float32(math.Pow(float64(o.Beta1), float64(o.step)))
	bc2 := 1 - float32(math.Pow(float64(o.Beta2), float64(o.step)))

	for i, p := range o.params {
		g := p.Grad().Data
		w := p.Val().Data
		m := o.m[i].Data
		v := o.v[i].Data

		decay := float32(0)
		if p.Decays() {
			decay = o.WeightDecay * lr
		}

		tensor.Parallel(len(w), func(lo, hi int) {
			for j := lo; j < hi; j++ {
				gj := g[j]
				m[j] = o.Beta1*m[j] + (1-o.Beta1)*gj
				v[j] = o.Beta2*v[j] + (1-o.Beta2)*gj*gj

				mHat := m[j] / bc1
				vHat := v[j] / bc2

				// Decoupled decay: applied to the weight directly, not folded
				// into the gradient.
				w[j] -= decay * w[j]
				w[j] -= lr * mHat / (float32(math.Sqrt(float64(vHat))) + o.Eps)
			}
		})
	}
}

// ZeroGrad clears every parameter gradient.
func (o *AdamW) ZeroGrad() {
	for _, p := range o.params {
		p.Grad().Zero()
	}
}

// Steps returns how many updates have been applied.
func (o *AdamW) Steps() int { return o.step }

// State returns the optimiser moments, for checkpointing.
//
// Saving these matters: resuming from a checkpoint without them restarts the
// moment estimates at zero, and the first steps after resuming are then badly
// scaled — a visible loss spike that looks like a bug in the checkpoint itself.
func (o *AdamW) State() (m, v []*tensor.Tensor, step int) { return o.m, o.v, o.step }

// LoadState restores optimiser moments from a checkpoint.
func (o *AdamW) LoadState(m, v []*tensor.Tensor, step int) {
	copyInto := func(dst, src []*tensor.Tensor) {
		for i := range dst {
			if i < len(src) && dst[i].Len() == src[i].Len() {
				copy(dst[i].Data, src[i].Data)
			}
		}
	}
	copyInto(o.m, m)
	copyInto(o.v, v)
	o.step = step
}

// ClipGradNorm rescales all gradients so their combined L2 norm is at most
// maxNorm, and returns the norm before clipping.
//
// This is the cheapest insurance in the whole training loop. Language model
// gradients are occasionally enormous — a batch containing an unusual passage can
// produce a gradient many times the typical scale — and a single such step can
// undo thousands of good ones or push weights somewhere that produces NaN. Note
// that clipping rescales the whole gradient uniformly rather than clipping each
// element, so the update direction is preserved and only its length is bounded.
//
// The returned norm is worth logging: a sudden spike is the earliest warning that
// training is about to diverge, visible well before the loss reacts.
func ClipGradNorm(params []Parameter, maxNorm float32) float64 {
	var total float64
	for _, p := range params {
		total += tensor.SumSquares(p.Grad())
	}
	norm := math.Sqrt(total)
	if maxNorm <= 0 || norm <= float64(maxNorm) {
		return norm
	}
	scale := float32(float64(maxNorm) / (norm + 1e-6))
	for _, p := range params {
		tensor.Scale(p.Grad(), scale)
	}
	return norm
}

// Schedule computes the learning rate for a step: linear warmup, then cosine
// decay to a floor.
//
// Warmup exists because Adam's second-moment estimate is meaningless on the first
// few steps — it has seen almost no gradients — so its per-parameter scaling is
// unreliable exactly when the weights are most fragile. Ramping the learning rate
// from zero lets the estimates stabilise before full-size steps are taken.
//
// Cosine decay then spends most of training at a high rate and anneals smoothly at
// the end. The smoothness is the point: a step-function decay causes a visible
// discontinuity in the loss, and the final low-rate phase is where the model
// settles into a minimum rather than bouncing around it.
type Schedule struct {
	PeakLR     float32
	WarmupStep int
	TotalSteps int

	// MinLRFraction is the floor as a fraction of peak. Decaying all the way to
	// zero wastes the final steps, which make no progress at all.
	MinLRFraction float32
}

// DefaultSchedule returns a schedule for the given total step count.
func DefaultSchedule(peakLR float32, totalSteps int) Schedule {
	warmup := totalSteps / 20
	if warmup < 10 {
		warmup = min(10, totalSteps)
	}
	return Schedule{
		PeakLR:        peakLR,
		WarmupStep:    warmup,
		TotalSteps:    totalSteps,
		MinLRFraction: 0.1,
	}
}

// LR returns the learning rate for a zero-based step.
func (s Schedule) LR(step int) float32 {
	minLR := s.PeakLR * s.MinLRFraction
	if s.WarmupStep > 0 && step < s.WarmupStep {
		return s.PeakLR * float32(step+1) / float32(s.WarmupStep)
	}
	if step >= s.TotalSteps {
		return minLR
	}
	progress := float64(step-s.WarmupStep) / float64(max(1, s.TotalSteps-s.WarmupStep))
	cosine := 0.5 * (1 + math.Cos(math.Pi*progress))
	return minLR + (s.PeakLR-minLR)*float32(cosine)
}
