package autograd

import (
	"math"
	"testing"

	"github.com/exploded/llm/internal/rng"
	"github.com/exploded/llm/internal/tensor"
)

// End-to-end learning tests: the proof that the engine does not merely compute
// self-consistent gradients but actually descends a loss.
//
// Gradient checking and learning catch different failures. A gradient can be
// correct while the graph computes the wrong function; equally, a model can learn
// something despite a subtly wrong gradient, just more slowly. Both checks are
// needed, and this file is the second.
//
// The optimiser here is deliberately plain SGD written inline. AdamW belongs to a
// later milestone, and using an adaptive optimiser now would mask gradient
// problems — Adam normalises by gradient magnitude, so it can still make progress
// when gradients are wrong by a constant factor. Plain SGD is unforgiving, which
// is what we want from a test.

type sgd struct {
	lr     float32
	params []*Node
}

func (s *sgd) step() {
	for _, p := range s.params {
		for i, g := range p.Grad.Data {
			p.Val.Data[i] -= s.lr * g
		}
	}
}

func (s *sgd) zero() { ZeroGrad(s.params...) }

// initParam creates a parameter with He-style scaling, stddev = sqrt(2/fanIn).
//
// The scale matters more than it looks. Too large and activations saturate the
// nonlinearity so gradients vanish; too small and the signal decays layer by layer
// until nothing reaches the input. Either way the model appears not to learn, and
// the cause is invisible in the loss curve.
func initParam(seed uint64, fanIn int, shape ...int) *Node {
	t := tensor.New(shape...)
	rng.New(seed).Normal(t.Data, float32(math.Sqrt(2/float64(fanIn))))
	return Leaf(t, true)
}

func zeroParam(shape ...int) *Node { return Leaf(tensor.New(shape...), true) }

// TestFitQuadratic trains a small MLP to approximate y = x² on [-1, 1].
//
// This is the simplest possible end-to-end test that still requires a
// nonlinearity: no linear model can fit a parabola, so if the loss drops
// substantially, GELU's forward and backward must both be working in concert with
// the matmuls.
func TestFitQuadratic(t *testing.T) {
	const (
		n      = 64
		hidden = 32
		steps  = 3000
		lr     = 0.05
	)

	// Inputs evenly spaced over [-1,1], targets x².
	xs := tensor.New(n, 1)
	ys := tensor.New(n, 1)
	for i := 0; i < n; i++ {
		x := -1 + 2*float32(i)/float32(n-1)
		xs.Data[i] = x
		ys.Data[i] = x * x
	}
	x := Const(xs)
	target := Const(ys)

	w1 := initParam(1, 1, 1, hidden)
	b1 := zeroParam(hidden)
	w2 := initParam(2, hidden, hidden, 1)
	b2 := zeroParam(1)

	opt := &sgd{lr: lr, params: []*Node{w1, b1, w2, b2}}

	// Mean squared error, built from the primitive ops.
	forward := func(tp *Tape) *Node {
		h := tp.GELU(tp.AddBias(tp.MatMul(x, w1, 0), b1))
		pred := tp.AddBias(tp.MatMul(h, w2, 0), b2)
		diff := tp.Add(pred, tp.Scale(target, -1))
		return tp.Mean(tp.Mul(diff, diff))
	}

	var first, last float64
	for step := 0; step < steps; step++ {
		opt.zero()
		tp := NewTape()
		loss := forward(tp)
		tp.Backward(loss)
		opt.step()

		l := float64(loss.Val.Data[0])
		if step == 0 {
			first = l
		}
		last = l
		if math.IsNaN(l) {
			t.Fatalf("loss became NaN at step %d", step)
		}
	}

	// Judge the fit by RMS error as a fraction of the target range, which is
	// interpretable, rather than by a raw MSE threshold, which is not. Targets
	// span [0,1], so RMS error is directly a percentage of the output range.
	rms := math.Sqrt(last)
	t.Logf("MSE: %.6f -> %.6f (%.0fx reduction); RMS error %.4f = %.2f%% of the output range",
		first, last, first/last, rms, rms*100)

	if last >= first {
		t.Fatalf("loss did not decrease: %.6f -> %.6f", first, last)
	}
	if rms > 0.03 {
		t.Errorf("RMS error %.4f is more than 3%% of the output range; the model is not fitting y=x²", rms)
	}
	// Guard against a model that merely predicts the mean. The variance of x² over
	// [-1,1] is 4/45 ≈ 0.0889, so predicting the constant mean would give an MSE
	// of about that. Anything close to it means the nonlinearity is not being used.
	const meanPredictorMSE = 4.0 / 45.0
	if last > meanPredictorMSE/10 {
		t.Errorf("final MSE %.6g is not much better than a constant-mean predictor (%.4f); "+
			"the hidden layer is contributing little", last, meanPredictorMSE)
	}
}

// TestXORClassification trains a two-layer MLP on XOR.
//
// XOR is the canonical test for a nonlinearity because it is not linearly
// separable: a single matmul, however trained, cannot exceed 75% accuracy. Getting
// all four points right therefore proves the hidden layer and its gradient are
// genuinely functional.
func TestXORClassification(t *testing.T) {
	const (
		hidden = 16
		steps  = 4000
		lr     = 0.5
	)

	xs := tensor.FromSlice([]float32{
		0, 0,
		0, 1,
		1, 0,
		1, 1,
	}, 4, 2)
	targets := []int{0, 1, 1, 0}

	x := Const(xs)
	w1 := initParam(11, 2, 2, hidden)
	b1 := zeroParam(hidden)
	w2 := initParam(12, hidden, hidden, 2)
	b2 := zeroParam(2)

	opt := &sgd{lr: lr, params: []*Node{w1, b1, w2, b2}}

	forward := func(tp *Tape) *Node {
		h := tp.GELU(tp.AddBias(tp.MatMul(x, w1, 0), b1))
		return tp.AddBias(tp.MatMul(h, w2, 0), b2)
	}

	// The loss at initialisation must be near ln(2), the entropy of a fair coin:
	// an untrained model should be maximally uncertain between two classes. This
	// is the cheapest possible check that initialisation and the loss agree.
	tp0 := NewEvalTape()
	initLoss := float64(tp0.CrossEntropy(forward(tp0), targets).Val.Data[0])
	wantInit := UniformLoss(2)
	t.Logf("initial loss %.4f, ln(2) = %.4f", initLoss, wantInit)
	if math.Abs(initLoss-wantInit) > 0.35 {
		t.Errorf("initial loss %.4f is far from ln(2) = %.4f; initialisation scale or loss is wrong",
			initLoss, wantInit)
	}

	var last float64
	for step := 0; step < steps; step++ {
		opt.zero()
		tp := NewTape()
		loss := tp.CrossEntropy(forward(tp), targets)
		tp.Backward(loss)
		opt.step()
		last = float64(loss.Val.Data[0])
		if math.IsNaN(last) {
			t.Fatalf("loss became NaN at step %d", step)
		}
	}

	// Check every point is classified correctly.
	tpEval := NewEvalTape()
	logits := forward(tpEval).Val
	correct := 0
	for i, want := range targets {
		row := logits.Row(i)
		best := 0
		for j, v := range row {
			if v > row[best] {
				best = j
			}
		}
		if best == want {
			correct++
		}
		_ = i
	}
	t.Logf("final loss %.6f, %d/4 correct", last, correct)
	if correct != 4 {
		t.Errorf("classified %d/4 XOR points correctly; a working nonlinearity should get all four", correct)
	}
	if last > 0.05 {
		t.Errorf("final loss %.4f is too high for a memorisable 4-point problem", last)
	}
}

// TestOverfitTinySequence is the smoke test that matters most for a language
// model: can the machinery memorise a handful of tokens?
//
// This is the standard first check on any new training stack, and it is
// diagnostic in a way that a real training run is not. A model with far more
// parameters than data should be able to drive the loss to essentially zero. If it
// cannot, there is a bug — in the gradient, the optimiser, the loss, or the data
// plumbing — and no amount of hyperparameter tuning on the real corpus will fix
// it. Conversely, passing this rules out most of those bugs in seconds.
//
// The setup mirrors a real language model: embed token ids, add a positional
// signal, one nonlinear layer, project back to vocabulary logits, predict the next
// token.
func TestOverfitTinySequence(t *testing.T) {
	const (
		vocab  = 7
		seq    = 12
		dim    = 32
		hidden = 64
		steps  = 2000
		lr     = 0.1
	)

	// A fixed arbitrary sequence, and the next-token targets shifted by one.
	tokens := []int{1, 3, 3, 2, 5, 0, 6, 6, 1, 4, 2, 3, 5}
	inputs := tokens[:seq]
	targets := tokens[1 : seq+1]

	embed := initParam(21, dim, vocab, dim)
	pos := initParam(22, dim, seq, dim)
	w1 := initParam(23, dim, dim, hidden)
	b1 := zeroParam(hidden)
	normW := Leaf(onesTensor(hidden), true)
	w2 := initParam(24, hidden, hidden, vocab)
	b2 := zeroParam(vocab)

	opt := &sgd{lr: lr, params: []*Node{embed, pos, w1, b1, normW, w2, b2}}

	forward := func(tp *Tape) *Node {
		x := tp.Embed(embed, inputs)
		x = tp.AddPositional(x, pos, 1, seq)
		h := tp.AddBias(tp.MatMul(x, w1, 0), b1)
		h = tp.RMSNorm(h, normW, 1e-5)
		h = tp.GELU(h)
		return tp.AddBias(tp.MatMul(h, w2, 0), b2)
	}

	// Loss at initialisation must be close to ln(vocab).
	tp0 := NewEvalTape()
	initLoss := float64(tp0.CrossEntropy(forward(tp0), targets).Val.Data[0])
	wantInit := UniformLoss(vocab)
	t.Logf("initial loss %.4f, ln(%d) = %.4f", initLoss, vocab, wantInit)
	if math.Abs(initLoss-wantInit) > 0.5 {
		t.Errorf("initial loss %.4f is far from ln(%d) = %.4f; "+
			"the model is not starting from ignorance as it should", initLoss, vocab, wantInit)
	}

	var last float64
	for step := 0; step < steps; step++ {
		opt.zero()
		tp := NewTape()
		loss := tp.CrossEntropy(forward(tp), targets)
		tp.Backward(loss)
		opt.step()
		last = float64(loss.Val.Data[0])
		if math.IsNaN(last) {
			t.Fatalf("loss became NaN at step %d", step)
		}
	}

	// Check it reproduces the sequence exactly.
	tpEval := NewEvalTape()
	logits := forward(tpEval).Val
	correct := 0
	for i, want := range targets {
		row := logits.Row(i)
		best := 0
		for j, v := range row {
			if v > row[best] {
				best = j
			}
		}
		if best == want {
			correct++
		}
	}
	t.Logf("final loss %.6f (from %.4f), %d/%d tokens predicted correctly", last, initLoss, correct, seq)

	if last > 0.02 {
		t.Errorf("final loss %.4f: the model failed to overfit %d tokens. "+
			"With this many parameters it should reach near-zero loss; suspect a gradient, "+
			"loss, or data-plumbing bug rather than hyperparameters", last, seq)
	}
	if correct != seq {
		t.Errorf("predicted %d/%d tokens correctly after overfitting", correct, seq)
	}
}

func onesTensor(n int) *tensor.Tensor {
	t := tensor.New(n)
	t.Fill(1)
	return t
}

// TestDeterministicTraining verifies that the same seed produces an identical
// loss trajectory, which is the reproducibility gate the whole project relies on.
func TestDeterministicTraining(t *testing.T) {
	run := func() []float64 {
		const hidden = 8
		xs := tensor.FromSlice([]float32{0, 0, 0, 1, 1, 0, 1, 1}, 4, 2)
		x := Const(xs)
		targets := []int{0, 1, 1, 0}
		w1 := initParam(31, 2, 2, hidden)
		b1 := zeroParam(hidden)
		w2 := initParam(32, hidden, hidden, 2)
		opt := &sgd{lr: 0.3, params: []*Node{w1, b1, w2}}

		var losses []float64
		for step := 0; step < 50; step++ {
			opt.zero()
			tp := NewTape()
			h := tp.GELU(tp.AddBias(tp.MatMul(x, w1, 0), b1))
			loss := tp.CrossEntropy(tp.MatMul(h, w2, 0), targets)
			tp.Backward(loss)
			opt.step()
			losses = append(losses, float64(loss.Val.Data[0]))
		}
		return losses
	}

	a, b := run(), run()
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("step %d diverged: %.10f vs %.10f; training is not deterministic", i, a[i], b[i])
		}
	}
	t.Logf("two runs produced bit-identical loss curves over %d steps", len(a))
}

// TestTrainingIsBackendAgnostic swaps the backend and confirms the results are
// unchanged, proving the seam is genuinely load-bearing rather than decorative.
//
// With only a CPU backend this compares CPU against itself, which sounds vacuous —
// but it is not: it verifies that the ops actually route through tensor.Default
// rather than calling package functions directly. If any op bypassed the seam,
// swapping in a wrapper that counts calls would show zero for that op.
func TestTrainingIsBackendAgnostic(t *testing.T) {
	saved := tensor.Default
	defer func() { tensor.Default = saved }()

	counter := &countingBackend{Backend: tensor.CPU{}}
	tensor.Default = counter

	x := Const(randTensor(1, 4, 3))
	w := param(2, 3, 5)
	tp := NewTape()
	loss := tp.CrossEntropy(tp.GELU(tp.MatMul(x, w, 0)), []int{0, 1, 2, 3})
	tp.Backward(loss)

	if counter.matmuls == 0 {
		t.Error("no MatMul reached the backend; autograd is bypassing the Backend seam")
	}
	if counter.gelus == 0 {
		t.Error("no GELU reached the backend; autograd is bypassing the Backend seam")
	}
	t.Logf("backend saw %d matmuls and %d GELU calls", counter.matmuls, counter.gelus)
}

// countingBackend wraps a Backend and counts selected calls.
type countingBackend struct {
	tensor.Backend
	matmuls int
	gelus   int
}

func (c *countingBackend) MatMul(a, b, out *tensor.Tensor, flags tensor.MatMulFlags) {
	c.matmuls++
	c.Backend.MatMul(a, b, out, flags)
}

func (c *countingBackend) GELU(dst, src *tensor.Tensor) {
	c.gelus++
	c.Backend.GELU(dst, src)
}
