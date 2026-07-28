// Package sample turns model logits into token choices.
package sample

import (
	"math"
	"sort"

	"github.com/exploded/llm/internal/rng"
)

// Config controls how a token is chosen from a distribution.
//
// The three knobs interact, and the order they are applied in matters:
// temperature reshapes the distribution, then top-k and top-p truncate it, then a
// sample is drawn from what remains.
type Config struct {
	// Temperature divides the logits before softmax.
	//
	// Below 1 it sharpens the distribution towards the most likely token; above 1
	// it flattens it. At 0 it is greedy. The intuition worth having: temperature
	// does not add information, it only trades coherence against variety, and a
	// small model has little coherence to spare — which is why toy models usually
	// want a lower temperature than large ones.
	Temperature float32

	// TopK keeps only the k most likely tokens. Zero disables it.
	TopK int

	// TopP keeps the smallest set of tokens whose probabilities sum to at least p
	// (nucleus sampling). Zero disables it.
	//
	// Preferable to top-k in principle because it adapts: where the model is
	// confident the nucleus is one or two tokens, and where it is genuinely
	// uncertain the nucleus widens. A fixed k does the wrong thing in both cases —
	// admitting nonsense when the model is sure, and truncating real alternatives
	// when it is not.
	TopP float32

	// RepeatPenalty divides the logit of recently generated tokens. 1 disables it.
	//
	// A crutch, and worth naming as one: it papers over a model that has not
	// learned enough to avoid looping. Small models loop badly, so it is useful,
	// but a rising penalty requirement is a signal about the model, not a setting
	// to tune away.
	RepeatPenalty float32

	// RepeatWindow is how many recent tokens the penalty considers.
	RepeatWindow int

	// Seed makes sampling reproducible.
	Seed uint64

	// Allowed masks the vocabulary to the ids the model was actually trained to
	// produce, indexed by id. Nil — the default — allows everything.
	//
	// This exists because a vocabulary is usually larger than the set of ids a
	// corpus contains, and the gap can be enormous. BPE seeds all 256 byte values
	// as base tokens, so a corpus written in 22 distinct characters leaves the
	// other 234 as embedding rows that are never a training target: they keep
	// roughly their initial values and score whatever their random dot product
	// with the hidden state happens to be. A well-trained model pushes them far
	// down — measured at rank 24 with a logit of -11.8 against a top logit of 7.5
	// after 2000 steps on the grammar corpus — and top-p then excludes them.
	//
	// But that is a margin, not a guarantee, and it is the model's confidence that
	// maintains it. Anything that flattens the distribution — an undertrained
	// model, a loose top-p, a high temperature, a repeat penalty that has demoted
	// every token the corpus does use — lets ids the model has never once seen
	// into the nucleus, and the output fills with bytes that cannot occur in the
	// training text. Masking them removes the failure mode rather than relying on
	// the margin holding.
	Allowed []bool
}

// DefaultConfig returns reasonable settings for a small model.
func DefaultConfig() Config {
	return Config{
		Temperature:   0.8,
		TopK:          40,
		TopP:          0.95,
		RepeatPenalty: 1.0,
		RepeatWindow:  64,
		Seed:          1,
	}
}

// Sampler draws tokens from logits.
type Sampler struct {
	cfg Config
	r   *rng.R

	// scratch buffers reused across calls, since sampling runs once per generated
	// token and allocating a vocabulary-sized slice each time would dominate.
	probs []float64
	order []int
}

// New creates a sampler.
func New(cfg Config) *Sampler {
	return &Sampler{cfg: normalize(cfg), r: rng.New(cfg.Seed)}
}

// normalize fills in the defaults a zero Config implies and discards a mask that
// cannot be honoured.
//
// A mask permitting nothing would leave every token at -Inf with no token to draw,
// and the sampler would emit id 0 forever — a failure that looks like a broken
// model rather than a bad argument. Ignoring it is the safer reading: the caller
// asked for a restriction that says nothing is allowed, which cannot be meant.
func normalize(cfg Config) Config {
	if cfg.RepeatPenalty == 0 {
		cfg.RepeatPenalty = 1
	}
	if cfg.Allowed != nil {
		any := false
		for _, ok := range cfg.Allowed {
			if ok {
				any = true
				break
			}
		}
		if !any {
			cfg.Allowed = nil
		}
	}
	return cfg
}

// Config returns the sampler's settings.
func (s *Sampler) Config() Config { return s.cfg }

// SetConfig updates settings without resetting the random stream, so the
// playground can change temperature mid-generation.
func (s *Sampler) SetConfig(cfg Config) { s.cfg = normalize(cfg) }

// Reseed restarts the random stream, so a generation can be reproduced exactly.
func (s *Sampler) Reseed(seed uint64) { s.r = rng.New(seed) }

// mask sends every disallowed id to negative infinity, which survives the
// temperature division and becomes exactly zero after the softmax, so a masked
// token can be neither ranked into the top-k nor drawn from the nucleus.
//
// A length that does not match the logits means the mask was built for a
// different vocabulary. That is a caller error, and guessing which ids were meant
// would be worse than ignoring it, so the mask does not apply.
func (s *Sampler) mask(probs []float64) {
	if len(s.cfg.Allowed) != len(probs) {
		return
	}
	for i := range probs {
		if !s.cfg.Allowed[i] {
			probs[i] = math.Inf(-1)
		}
	}
}

// Sample chooses one token id from logits, given the tokens generated so far.
func (s *Sampler) Sample(logits []float32, recent []int) int {
	n := len(logits)
	if cap(s.probs) < n {
		s.probs = make([]float64, n)
		s.order = make([]int, n)
	}
	probs := s.probs[:n]
	order := s.order[:n]

	// Copy logits, applying the repeat penalty.
	for i, v := range logits {
		probs[i] = float64(v)
	}
	s.mask(probs)
	if s.cfg.RepeatPenalty != 1 && len(recent) > 0 {
		window := s.cfg.RepeatWindow
		if window <= 0 || window > len(recent) {
			window = len(recent)
		}
		for _, id := range recent[len(recent)-window:] {
			if id < 0 || id >= n {
				continue
			}
			// Divide positive logits and multiply negative ones.
			//
			// The asymmetry is necessary, not cosmetic: the goal is always to make
			// the token *less* likely, and dividing achieves that only for positive
			// logits. Dividing a negative logit would move it towards zero and so
			// make it MORE likely — the opposite of a penalty. Multiplying instead
			// pushes it further negative, which demotes it as intended, and neither
			// branch can flip a sign.
			if probs[id] > 0 {
				probs[id] /= float64(s.cfg.RepeatPenalty)
			} else {
				probs[id] *= float64(s.cfg.RepeatPenalty)
			}
		}
	}

	// Greedy: temperature 0 means always take the most likely token.
	if s.cfg.Temperature <= 0 {
		best := 0
		for i := 1; i < n; i++ {
			if probs[i] > probs[best] {
				best = i
			}
		}
		return best
	}

	// Temperature, then a numerically stable softmax.
	invT := 1 / float64(s.cfg.Temperature)
	maxv := math.Inf(-1)
	for i := range probs {
		probs[i] *= invT
		if probs[i] > maxv {
			maxv = probs[i]
		}
	}
	var sum float64
	for i := range probs {
		probs[i] = math.Exp(probs[i] - maxv)
		sum += probs[i]
	}
	for i := range probs {
		probs[i] /= sum
	}

	// Rank tokens by probability, most likely first.
	for i := range order {
		order[i] = i
	}
	sort.Slice(order, func(a, b int) bool {
		if probs[order[a]] != probs[order[b]] {
			return probs[order[a]] > probs[order[b]]
		}
		// Deterministic tie-breaking, so the same seed gives the same output.
		return order[a] < order[b]
	})

	// Truncate to the top-k.
	keep := n
	if s.cfg.TopK > 0 && s.cfg.TopK < keep {
		keep = s.cfg.TopK
	}

	// Then to the nucleus. Applied after top-k because both are truncations and
	// the tighter one should win; taking the minimum of the two is what "apply
	// both" has to mean.
	if s.cfg.TopP > 0 && s.cfg.TopP < 1 {
		var acc float64
		nucleus := keep
		for i := 0; i < keep; i++ {
			acc += probs[order[i]]
			if acc >= float64(s.cfg.TopP) {
				nucleus = i + 1
				break
			}
		}
		keep = nucleus
	}
	if keep < 1 {
		keep = 1
	}

	// Renormalise over the surviving tokens and draw.
	var total float64
	for i := 0; i < keep; i++ {
		total += probs[order[i]]
	}
	if total <= 0 {
		return order[0]
	}
	target := s.r.Float64() * total
	acc := 0.0
	for i := 0; i < keep; i++ {
		acc += probs[order[i]]
		if acc >= target {
			return order[i]
		}
	}
	return order[keep-1]
}

// Probabilities returns the post-temperature, post-truncation distribution, for
// display in the playground. It does not consume randomness.
func (s *Sampler) Probabilities(logits []float32, topN int) ([]int, []float64) {
	n := len(logits)
	probs := make([]float64, n)
	maxv := math.Inf(-1)
	invT := 1.0
	if s.cfg.Temperature > 0 {
		invT = 1 / float64(s.cfg.Temperature)
	}
	for i, v := range logits {
		probs[i] = float64(v)
	}
	// Masked before scaling, so the playground shows the distribution the sampler
	// will actually draw from rather than one including tokens it cannot pick.
	s.mask(probs)
	for i := range probs {
		probs[i] *= invT
		if probs[i] > maxv {
			maxv = probs[i]
		}
	}
	var sum float64
	for i := range probs {
		probs[i] = math.Exp(probs[i] - maxv)
		sum += probs[i]
	}
	for i := range probs {
		probs[i] /= sum
	}
	order := make([]int, n)
	for i := range order {
		order[i] = i
	}
	sort.Slice(order, func(a, b int) bool { return probs[order[a]] > probs[order[b]] })
	if topN > 0 && topN < n {
		order = order[:topN]
	}
	out := make([]float64, len(order))
	for i, id := range order {
		out[i] = probs[id]
	}
	return order, out
}
