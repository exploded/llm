package nn

import (
	"math"
	"testing"

	"github.com/exploded/llm/internal/autograd"
	"github.com/exploded/llm/internal/optim"
	"github.com/exploded/llm/internal/rng"
	"github.com/exploded/llm/internal/tensor"
)

func tinyConfig(vocab int) Config {
	return Config{
		VocabSize: vocab, BlockSize: 8, NLayer: 2, NHead: 2, NEmbd: 8,
		Dropout: 0, TieWeights: true, Norm: "rms", Activation: "gelu",
	}
}

// TestLossAtInitialisation is correctness gate #2 and the cheapest diagnostic in
// the project.
//
// An untrained model knows nothing, so it should assign roughly equal probability
// to every token, giving a loss of ln(vocabSize). A loss far above that means the
// initialisation scale is wrong and the model is starting out confidently wrong;
// far below means something is leaking the answer. Either is caught in one forward
// pass, where the alternative is staring at a loss curve wondering why it plateaus.
func TestLossAtInitialisation(t *testing.T) {
	for _, vocab := range []int{32, 256, 4096} {
		cfg := DefaultConfig(vocab)
		cfg.Dropout = 0
		m := NewGPT(cfg, 1)

		const batch, seq = 4, 16
		r := rng.New(2)
		ids := make([]int, batch*seq)
		targets := make([]int, batch*seq)
		for i := range ids {
			ids[i] = r.Intn(vocab)
			targets[i] = r.Intn(vocab)
		}

		tp := autograd.NewEvalTape()
		logits := m.Forward(tp, ids, batch, seq, r)
		loss := float64(tp.CrossEntropy(logits, targets).Val.Data[0])
		want := autograd.UniformLoss(vocab)

		t.Logf("vocab %5d: initial loss %.4f, ln(vocab) = %.4f (ratio %.3f)", vocab, loss, want, loss/want)
		if math.Abs(loss-want) > 0.15*want {
			t.Errorf("vocab %d: initial loss %.4f differs from ln(%d) = %.4f by more than 15%%; "+
				"initialisation scale is wrong", vocab, loss, vocab, want)
		}
	}
}

// TestForwardShapes checks the plumbing produces the expected shape.
func TestForwardShapes(t *testing.T) {
	cfg := tinyConfig(16)
	m := NewGPT(cfg, 1)
	const batch, seq = 3, 5
	ids := make([]int, batch*seq)
	tp := autograd.NewEvalTape()
	logits := m.Forward(tp, ids, batch, seq, rng.New(1))
	if logits.Val.Rows() != batch*seq || logits.Val.Cols() != cfg.VocabSize {
		t.Errorf("logits shape %v, want [%d, %d]", logits.Val.Shape, batch*seq, cfg.VocabSize)
	}
}

// TestModelGradients gradient-checks the entire model end to end.
//
// The individual ops are already checked in the autograd package. This verifies
// their composition — the shape juggling in attention, the residual paths, weight
// tying — which is exactly what per-op tests cannot cover.
func TestModelGradients(t *testing.T) {
	cfg := tinyConfig(11)
	m := NewGPT(cfg, 3)
	const batch, seq = 2, 4
	ids := []int{1, 2, 3, 4, 5, 6, 7, 8}
	targets := []int{2, 3, 4, 5, 6, 7, 8, 9}

	var params []autograd.GradCheckParam
	for _, p := range m.Params() {
		params = append(params, autograd.GradCheckParam{Name: p.Name, Node: p.Node})
	}

	res := autograd.CheckGradients(params,
		func(tp *autograd.Tape) *autograd.Node {
			return tp.CrossEntropy(m.Forward(tp, ids, batch, seq, rng.New(1)), targets)
		},
		// Sample rather than check exhaustively: the model has thousands of
		// parameters and each element costs two forward passes.
		autograd.GradCheckOpts{MaxElems: 12},
	)
	if !res.OK() {
		t.Errorf("full-model gradient check FAILED\n%s", res)
	} else {
		t.Logf("full model: %s", res)
	}
}

// TestWeightTyingSharesOneTensor confirms tying is real sharing rather than a
// copy, since a copy would train two matrices that then drift apart.
func TestWeightTyingSharesOneTensor(t *testing.T) {
	cfg := tinyConfig(16)
	cfg.TieWeights = true
	tied := NewGPT(cfg, 1)
	if tied.Head != nil {
		t.Fatal("tied model should have no separate head")
	}

	cfg.TieWeights = false
	untied := NewGPT(cfg, 1)
	if untied.Head == nil {
		t.Fatal("untied model should have a separate head")
	}
	if untied.NumParams() <= tied.NumParams() {
		t.Errorf("untying did not add parameters: %d vs %d", untied.NumParams(), tied.NumParams())
	}
	added := untied.NumParams() - tied.NumParams()
	want := cfg.VocabSize * cfg.NEmbd
	if added != want {
		t.Errorf("untying added %d parameters, want %d (vocab x embd)", added, want)
	}
}

// TestCausalityNoFutureLeak is the most important architectural test.
//
// Changing a token must not alter the predictions at any earlier position. If it
// does, the model can see the future, training loss collapses towards zero, and it
// looks like spectacular success right up until generation produces nonsense.
//
// This catches a whole class of bugs — a missing mask, a mask applied to the wrong
// axis, a transposed score matrix — that no shape check would notice.
func TestCausalityNoFutureLeak(t *testing.T) {
	cfg := tinyConfig(20)
	m := NewGPT(cfg, 7)
	const batch, seq = 1, 8

	base := []int{3, 1, 4, 1, 5, 9, 2, 6}
	tp := autograd.NewEvalTape()
	before := m.Forward(tp, base, batch, seq, rng.New(1)).Val.Clone()

	// Change the LAST token only.
	changed := append([]int(nil), base...)
	changed[seq-1] = 11
	tp2 := autograd.NewEvalTape()
	after := m.Forward(tp2, changed, batch, seq, rng.New(1)).Val

	// Every position before the last must be bit-identical.
	for pos := 0; pos < seq-1; pos++ {
		for j := 0; j < cfg.VocabSize; j++ {
			b := before.Data[pos*cfg.VocabSize+j]
			a := after.Data[pos*cfg.VocabSize+j]
			if a != b {
				t.Fatalf("changing the token at position %d altered the logits at position %d "+
					"(%v -> %v); the model can see the future", seq-1, pos, b, a)
			}
		}
	}

	// And the last position MUST change, or the test proves nothing.
	same := true
	for j := 0; j < cfg.VocabSize; j++ {
		if before.Data[(seq-1)*cfg.VocabSize+j] != after.Data[(seq-1)*cfg.VocabSize+j] {
			same = false
			break
		}
	}
	if same {
		t.Error("changing the final token did not change its own prediction; " +
			"this test cannot detect a causality violation")
	}
}

// TestCausalityMiddleToken repeats the check for a token in the middle, which
// catches masks that are correct only at the boundary.
func TestCausalityMiddleToken(t *testing.T) {
	cfg := tinyConfig(20)
	m := NewGPT(cfg, 8)
	const batch, seq = 1, 8
	base := []int{3, 1, 4, 1, 5, 9, 2, 6}

	tp := autograd.NewEvalTape()
	before := m.Forward(tp, base, batch, seq, rng.New(1)).Val.Clone()

	const changeAt = 4
	changed := append([]int(nil), base...)
	changed[changeAt] = 17
	tp2 := autograd.NewEvalTape()
	after := m.Forward(tp2, changed, batch, seq, rng.New(1)).Val

	for pos := 0; pos < changeAt; pos++ {
		for j := 0; j < cfg.VocabSize; j++ {
			if before.Data[pos*cfg.VocabSize+j] != after.Data[pos*cfg.VocabSize+j] {
				t.Fatalf("changing position %d altered predictions at earlier position %d", changeAt, pos)
			}
		}
	}
	// Positions at and after the change must differ.
	differs := false
	for pos := changeAt; pos < seq; pos++ {
		for j := 0; j < cfg.VocabSize; j++ {
			if before.Data[pos*cfg.VocabSize+j] != after.Data[pos*cfg.VocabSize+j] {
				differs = true
			}
		}
	}
	if !differs {
		t.Error("changing a middle token changed nothing downstream")
	}
}

// TestBatchIndependence confirms sequences in a batch do not influence each other.
// A batch axis confused with a sequence or head axis would silently mix them.
func TestBatchIndependence(t *testing.T) {
	cfg := tinyConfig(16)
	m := NewGPT(cfg, 9)
	const seq = 6

	a := []int{1, 2, 3, 4, 5, 6}
	b := []int{7, 8, 9, 10, 11, 12}

	// Run 'a' alone.
	tp := autograd.NewEvalTape()
	alone := m.Forward(tp, a, 1, seq, rng.New(1)).Val.Clone()

	// Run 'a' and 'b' together; 'a' must be unchanged.
	tp2 := autograd.NewEvalTape()
	together := m.Forward(tp2, append(append([]int(nil), a...), b...), 2, seq, rng.New(1)).Val

	for i := 0; i < seq*cfg.VocabSize; i++ {
		if diff := alone.Data[i] - together.Data[i]; diff > 1e-5 || diff < -1e-5 {
			t.Fatalf("sequence 'a' changed when batched with 'b' at element %d (%v vs %v); "+
				"batch entries are not independent", i, alone.Data[i], together.Data[i])
		}
	}
}

func TestRejectsTooLongSequence(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Error("expected panic when the sequence exceeds the context window")
		}
	}()
	cfg := tinyConfig(16) // BlockSize 8
	m := NewGPT(cfg, 1)
	m.Forward(autograd.NewEvalTape(), make([]int, 20), 1, 20, rng.New(1))
}

func TestConfigValidation(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Error("expected panic when NEmbd is not divisible by NHead")
		}
	}()
	NewGPT(Config{VocabSize: 10, BlockSize: 4, NLayer: 1, NHead: 3, NEmbd: 8}, 1)
}

// TestParamDecayClassification checks which parameters receive weight decay.
//
// Decay belongs on transformation matrices, not on biases, normalisation gains or
// embeddings — decaying a LayerNorm gain pulls it away from its natural value of 1
// for no reason, and decaying embeddings shrinks the representation of rare tokens
// towards nothing.
func TestParamDecayClassification(t *testing.T) {
	m := NewGPT(tinyConfig(16), 1)
	var decayed, notDecayed []string
	for _, p := range m.Params() {
		if p.Decays() {
			decayed = append(decayed, p.Name)
		} else {
			notDecayed = append(notDecayed, p.Name)
		}
	}
	for _, name := range notDecayed {
		switch {
		case hasSuffix(name, ".bias"), hasSuffix(name, ".gain"),
			hasSuffix(name, ".embed"), hasSuffix(name, ".pos"):
		default:
			t.Errorf("%q is excluded from weight decay but is not a bias, gain or embedding", name)
		}
	}
	for _, name := range decayed {
		if hasSuffix(name, ".bias") || hasSuffix(name, ".gain") {
			t.Errorf("%q receives weight decay but is a bias or gain", name)
		}
	}
	if len(decayed) == 0 || len(notDecayed) == 0 {
		t.Errorf("decay classification is degenerate: %d decayed, %d not", len(decayed), len(notDecayed))
	}
	t.Logf("%d parameters decay, %d do not", len(decayed), len(notDecayed))
}

func hasSuffix(s, suffix string) bool {
	return len(s) >= len(suffix) && s[len(s)-len(suffix):] == suffix
}

// TestOverfitTinyBatch is correctness gate #3 and the single most valuable smoke
// test for a training stack.
//
// A model with far more parameters than data must be able to memorise it. Reaching
// near-zero loss rules out, in one run, essentially every bug in the gradient, the
// optimiser, the loss, and the data plumbing. Failing here means no amount of
// hyperparameter tuning on the real corpus will help, because something is broken.
func TestOverfitTinyBatch(t *testing.T) {
	cfg := Config{
		VocabSize: 16, BlockSize: 16, NLayer: 2, NHead: 2, NEmbd: 64,
		Dropout: 0, TieWeights: true, Norm: "rms", Activation: "gelu",
	}
	m := NewGPT(cfg, 5)

	const batch, seq = 2, 16
	r := rng.New(11)
	ids := make([]int, batch*seq)
	for i := range ids {
		ids[i] = r.Intn(cfg.VocabSize)
	}
	targets := make([]int, len(ids))
	for i := range targets {
		targets[i] = (ids[i] + 1) % cfg.VocabSize
	}

	params := optim.ToParams(m.Params())
	opt := optim.New(params, optim.Config{LR: 3e-3, WeightDecay: 0})

	initial := 0.0
	last := 0.0
	const steps = 400
	for step := 0; step < steps; step++ {
		opt.ZeroGrad()
		tp := autograd.NewTape()
		tp.Training = false // no dropout: we want deterministic memorisation
		loss := tp.CrossEntropy(m.Forward(tp, ids, batch, seq, r), targets)
		tp.Backward(loss)
		optim.ClipGradNorm(params, 1.0)
		opt.Step(3e-3)

		last = float64(loss.Val.Data[0])
		if step == 0 {
			initial = last
		}
		if math.IsNaN(last) {
			t.Fatalf("loss became NaN at step %d", step)
		}
	}

	t.Logf("overfit: loss %.4f -> %.6f over %d steps", initial, last, steps)
	if last > 0.05 {
		t.Errorf("failed to overfit %d tokens: final loss %.4f. With %d parameters this should reach "+
			"near zero; suspect a gradient, optimiser, loss or data-plumbing bug rather than hyperparameters",
			len(ids), last, m.NumParams())
	}
}

// TestDeterministicForward checks two models with the same seed agree exactly.
func TestDeterministicForward(t *testing.T) {
	cfg := tinyConfig(16)
	a := NewGPT(cfg, 42)
	b := NewGPT(cfg, 42)
	ids := []int{1, 2, 3, 4}

	ta := autograd.NewEvalTape()
	tb := autograd.NewEvalTape()
	la := a.Forward(ta, ids, 1, 4, rng.New(1)).Val
	lb := b.Forward(tb, ids, 1, 4, rng.New(1)).Val
	for i := range la.Data {
		if la.Data[i] != lb.Data[i] {
			t.Fatalf("same seed produced different logits at %d", i)
		}
	}
}

// TestDropoutOffInEval verifies eval mode is deterministic, which generation and
// evaluation both depend on.
func TestDropoutOffInEval(t *testing.T) {
	cfg := DefaultConfig(16)
	cfg.Dropout = 0.5
	m := NewGPT(cfg, 1)
	ids := []int{1, 2, 3, 4}

	run := func() *tensor.Tensor {
		tp := autograd.NewEvalTape()
		return m.Forward(tp, ids, 1, 4, rng.New(99)).Val.Clone()
	}
	a, b := run(), run()
	for i := range a.Data {
		if a.Data[i] != b.Data[i] {
			t.Fatalf("eval-mode forward is not deterministic at element %d", i)
		}
	}
}

func TestDescribe(t *testing.T) {
	m := NewGPT(DefaultConfig(1280), 1)
	desc := m.Describe()
	t.Log("\n" + desc)
	if m.NumParams() == 0 {
		t.Error("model has no parameters")
	}
}

func BenchmarkForwardBackward(b *testing.B) {
	cfg := DefaultConfig(1280)
	m := NewGPT(cfg, 1)
	params := m.Params()
	const batch, seq = 16, 128
	r := rng.New(1)
	ids := make([]int, batch*seq)
	targets := make([]int, batch*seq)
	for i := range ids {
		ids[i] = r.Intn(cfg.VocabSize)
		targets[i] = r.Intn(cfg.VocabSize)
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		for _, p := range params {
			p.Grad().Zero()
		}
		tp := autograd.NewTape()
		loss := tp.CrossEntropy(m.Forward(tp, ids, batch, seq, r), targets)
		tp.Backward(loss)
	}
	b.ReportMetric(float64(batch*seq*b.N)/b.Elapsed().Seconds(), "tok/s")
}
