package sample

import (
	"math"
	"testing"
)

func logits(v ...float32) []float32 { return v }

// TestGreedyPicksArgmax checks temperature 0 is deterministic and correct.
func TestGreedyPicksArgmax(t *testing.T) {
	s := New(Config{Temperature: 0, Seed: 1})
	l := logits(1, 5, 2, 5.5, 0)
	for i := 0; i < 20; i++ {
		if got := s.Sample(l, nil); got != 3 {
			t.Fatalf("greedy returned %d, want 3 (the largest logit)", got)
		}
	}
}

// TestTopKTruncates checks tokens outside the top k are never chosen.
func TestTopKTruncates(t *testing.T) {
	s := New(Config{Temperature: 1, TopK: 2, Seed: 1})
	// Only ids 3 and 1 are in the top 2.
	l := logits(0, 5, 0, 6, 0, 0)
	seen := map[int]bool{}
	for i := 0; i < 500; i++ {
		seen[s.Sample(l, nil)] = true
	}
	for id := range seen {
		if id != 1 && id != 3 {
			t.Errorf("sampled id %d, which is outside the top 2", id)
		}
	}
	if len(seen) < 2 {
		t.Error("top-k sampling was effectively deterministic; expected both candidates")
	}
}

// TestTopPNucleus checks nucleus sampling adapts to the distribution's shape,
// which is the property that makes it preferable to a fixed k.
func TestTopPNucleus(t *testing.T) {
	// A very peaked distribution: one token holds nearly all the mass, so the
	// nucleus should be a single token.
	peaked := logits(20, 0, 0, 0, 0)
	s := New(Config{Temperature: 1, TopP: 0.9, Seed: 1})
	for i := 0; i < 100; i++ {
		if got := s.Sample(peaked, nil); got != 0 {
			t.Fatalf("peaked distribution sampled %d; the nucleus should be one token", got)
		}
	}

	// A flat distribution: the nucleus should widen to admit several tokens.
	flat := logits(0, 0, 0, 0, 0)
	s2 := New(Config{Temperature: 1, TopP: 0.9, Seed: 1})
	seen := map[int]bool{}
	for i := 0; i < 500; i++ {
		seen[s2.Sample(flat, nil)] = true
	}
	if len(seen) < 3 {
		t.Errorf("flat distribution produced only %d distinct tokens; the nucleus should widen "+
			"where the model is uncertain", len(seen))
	}
}

// TestTemperatureSharpensAndFlattens checks the knob does what the UI claims.
func TestTemperatureSharpensAndFlattens(t *testing.T) {
	l := logits(2, 1, 0)

	count := func(temp float32) int {
		s := New(Config{Temperature: temp, Seed: 5})
		seen := map[int]bool{}
		for i := 0; i < 800; i++ {
			seen[s.Sample(l, nil)] = true
		}
		return len(seen)
	}
	low, high := count(0.1), count(3.0)
	t.Logf("distinct tokens: %d at temperature 0.1, %d at temperature 3.0", low, high)
	if high <= low {
		t.Errorf("raising temperature did not increase variety (%d -> %d)", low, high)
	}
}

// TestRepeatPenaltyAlwaysDemotes checks the penalty makes a repeated token less
// likely for both signs of logit.
//
// The negative case is the one worth testing. A naive implementation divides every
// logit by the penalty, which for a negative value moves it *towards zero* and so
// makes it MORE likely — turning the penalty into a bonus for exactly the tokens
// it was meant to suppress. The implementation multiplies instead.
func TestRepeatPenaltyAlwaysDemotes(t *testing.T) {
	// Positive logits: token 0 leads but was used recently, so token 1 should win.
	s := New(Config{Temperature: 0, RepeatPenalty: 2, RepeatWindow: 10, Seed: 1})
	if got := s.Sample(logits(4, 3, 0), []int{0, 0, 0}); got == 0 {
		t.Error("repeat penalty did not demote a recently used token with a positive logit")
	}

	// Negative logits: token 0 leads at -1, token 1 is at -1.5. A correct penalty
	// sends token 0 to -2 so token 1 wins. A naive division would send it to -0.5
	// and it would win by more.
	s2 := New(Config{Temperature: 0, RepeatPenalty: 2, RepeatWindow: 10, Seed: 1})
	if got := s2.Sample(logits(-1, -1.5, -6), []int{0}); got != 1 {
		t.Errorf("with negative logits the penalised token still won (got %d, want 1); "+
			"dividing a negative logit moves it towards zero and acts as a bonus", got)
	}

	// A large lead should survive a small penalty — the penalty biases, it does not
	// veto.
	s3 := New(Config{Temperature: 0, RepeatPenalty: 1.1, RepeatWindow: 10, Seed: 1})
	if got := s3.Sample(logits(10, 1, 0), []int{0}); got != 0 {
		t.Errorf("a small penalty overrode a large logit lead (got %d, want 0)", got)
	}
}

func TestRepeatWindowLimitsLookback(t *testing.T) {
	s := New(Config{Temperature: 0, RepeatPenalty: 10, RepeatWindow: 2, Seed: 1})
	l := logits(10, 1, 1)
	// Token 0 appears only outside the 2-token window, so it should be unpenalised.
	recent := []int{0, 1, 2}
	if got := s.Sample(l, recent); got != 0 {
		t.Errorf("token 0 was penalised despite falling outside the repeat window (got %d)", got)
	}
}

func TestSamplerDeterministic(t *testing.T) {
	l := logits(1, 2, 3, 4, 5)
	run := func(seed uint64) []int {
		s := New(Config{Temperature: 1, TopK: 5, Seed: seed})
		var out []int
		for i := 0; i < 50; i++ {
			out = append(out, s.Sample(l, nil))
		}
		return out
	}
	a, b := run(9), run(9)
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("same seed diverged at draw %d", i)
		}
	}
	c := run(10)
	same := true
	for i := range a {
		if a[i] != c[i] {
			same = false
			break
		}
	}
	if same {
		t.Error("different seeds produced identical sequences")
	}
}

// TestProbabilitiesFormDistribution checks the display helper, which the
// playground uses to show what the model actually believes.
func TestProbabilitiesFormDistribution(t *testing.T) {
	s := New(Config{Temperature: 1, Seed: 1})
	ids, probs := s.Probabilities(logits(1, 2, 3, 0), 0)
	if len(ids) != 4 || len(probs) != 4 {
		t.Fatalf("got %d ids and %d probabilities, want 4 of each", len(ids), len(probs))
	}
	var sum float64
	for _, p := range probs {
		sum += p
	}
	if math.Abs(sum-1) > 1e-9 {
		t.Errorf("probabilities sum to %v, want 1", sum)
	}
	// Must be sorted most-likely first.
	if ids[0] != 2 {
		t.Errorf("most likely id is %d, want 2", ids[0])
	}
	for i := 1; i < len(probs); i++ {
		if probs[i] > probs[i-1] {
			t.Error("probabilities are not sorted descending")
		}
	}
}

func TestProbabilitiesTopN(t *testing.T) {
	s := New(Config{Temperature: 1, Seed: 1})
	ids, probs := s.Probabilities(logits(1, 2, 3, 4, 5), 2)
	if len(ids) != 2 || len(probs) != 2 {
		t.Errorf("topN=2 returned %d entries", len(ids))
	}
}

// TestSampleAlwaysInRange is a safety gate: an out-of-range id would index past
// the embedding table and panic deep inside the model.
func TestSampleAlwaysInRange(t *testing.T) {
	const n = 37
	l := make([]float32, n)
	for i := range l {
		l[i] = float32(i%7) - 3
	}
	for _, cfg := range []Config{
		{Temperature: 0, Seed: 1},
		{Temperature: 1, TopK: 5, Seed: 2},
		{Temperature: 0.5, TopP: 0.5, Seed: 3},
		{Temperature: 2, TopK: 100, TopP: 0.99, RepeatPenalty: 1.5, RepeatWindow: 4, Seed: 4},
		{Temperature: 1, TopK: 1, Seed: 5},
		{Temperature: 1, TopP: 0.0001, Seed: 6},
	} {
		s := New(cfg)
		for i := 0; i < 200; i++ {
			if got := s.Sample(l, []int{1, 2, 3}); got < 0 || got >= n {
				t.Fatalf("config %+v produced out-of-range id %d", cfg, got)
			}
		}
	}
}

// TestTinyTopPStillReturnsSomething checks the degenerate case where the nucleus
// threshold is smaller than any single probability.
func TestTinyTopPStillReturnsSomething(t *testing.T) {
	s := New(Config{Temperature: 1, TopP: 1e-9, Seed: 1})
	l := logits(1, 1, 1, 1)
	got := s.Sample(l, nil)
	if got < 0 || got >= 4 {
		t.Errorf("degenerate top-p returned %d", got)
	}
}

// TestAllowedMaskExcludesUntrainedIds checks that a masked id is never drawn,
// even when it holds the largest logit in the vocabulary.
//
// The largest logit is the case worth testing: a token the model was never
// trained on has no reason to score low, and the whole point of the mask is to
// hold when the model's own confidence does not.
func TestAllowedMaskExcludesUntrainedIds(t *testing.T) {
	// Id 2 outscores everything; only ids 0, 1 and 4 are allowed.
	l := logits(1, 2, 9, 1, 1)
	allowed := []bool{true, true, false, false, true}

	s := New(Config{Temperature: 1, TopK: 40, TopP: 0.95, Seed: 1, Allowed: allowed})
	for i := 0; i < 500; i++ {
		got := s.Sample(l, nil)
		if !allowed[got] {
			t.Fatalf("sampled masked id %d", got)
		}
	}

	// Greedy must skip it too, rather than taking the argmax it was told not to.
	g := New(Config{Temperature: 0, Seed: 1, Allowed: allowed})
	if got := g.Sample(l, nil); got != 1 {
		t.Errorf("greedy returned %d, want 1 (the largest allowed logit)", got)
	}

	// And the playground's view has to agree with what the sampler will do, or it
	// displays probability for a token that cannot be produced.
	ids, ps := s.Probabilities(l, 5)
	for i, id := range ids {
		if !allowed[id] && ps[i] != 0 {
			t.Errorf("masked id %d reported with probability %g, want 0", id, ps[i])
		}
	}
}

// TestAllowedMaskIgnoredWhenUnusable checks the two shapes of mask that cannot be
// honoured are ignored rather than obeyed into a degenerate result.
func TestAllowedMaskIgnoredWhenUnusable(t *testing.T) {
	l := logits(1, 2, 9, 1, 1)

	// Permitting nothing would leave no token to draw.
	none := New(Config{Temperature: 0, Seed: 1, Allowed: make([]bool, 5)})
	if got := none.Sample(l, nil); got != 2 {
		t.Errorf("all-false mask returned %d, want 2 (the mask should be ignored)", got)
	}

	// A mask built for a different vocabulary size cannot be aligned to these ids.
	wrong := New(Config{Temperature: 0, Seed: 1, Allowed: []bool{true, true}})
	if got := wrong.Sample(l, nil); got != 2 {
		t.Errorf("mismatched mask returned %d, want 2 (the mask should be ignored)", got)
	}
}
