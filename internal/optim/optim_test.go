package optim

import (
	"math"
	"testing"

	"github.com/exploded/llm/internal/tensor"
)

// testParam is a minimal Parameter for testing the optimiser in isolation.
type testParam struct {
	val   *tensor.Tensor
	grad  *tensor.Tensor
	decay bool
}

func (p *testParam) Val() *tensor.Tensor  { return p.val }
func (p *testParam) Grad() *tensor.Tensor { return p.grad }
func (p *testParam) Decays() bool         { return p.decay }

func newTestParam(n int, decay bool) *testParam {
	return &testParam{val: tensor.New(n), grad: tensor.New(n), decay: decay}
}

// TestAdamWMinimisesQuadratic checks the optimiser actually descends.
//
// The objective is f(w) = sum((w - target)^2), whose gradient is 2(w - target) and
// whose minimum is exactly at target. If AdamW cannot solve this, nothing built on
// it will work.
//
// The learning rate is decayed by the real Schedule rather than held fixed, and
// that is the point of the test rather than an incidental detail. Adam normalises
// each step by the running gradient magnitude, so as the gradient shrinks near the
// minimum the step size does *not* shrink with it — the optimiser ends up
// oscillating in a neighbourhood set by the learning rate. Measured, a fixed
// lr=0.1 here plateaus about 3e-3 from the target and stays there no matter how
// many steps are taken.
//
// Decaying the rate is what closes that gap, which is precisely why the cosine
// schedule's final low-rate phase exists: it is where the model settles into a
// minimum rather than bouncing around it. TestFixedRateAdamPlateaus below pins the
// contrast.
func TestAdamWMinimisesQuadratic(t *testing.T) {
	const n, steps = 8, 2000
	p := newTestParam(n, false)
	target := make([]float32, n)
	for i := range target {
		target[i] = float32(i) - 4
	}

	sched := Schedule{PeakLR: 0.1, WarmupStep: 20, TotalSteps: steps, MinLRFraction: 1e-4}
	opt := New([]Parameter{p}, Config{LR: 0.1, WeightDecay: 0})
	for step := 0; step < steps; step++ {
		for i := range p.grad.Data {
			p.grad.Data[i] = 2 * (p.val.Data[i] - target[i])
		}
		opt.Step(sched.LR(step))
	}
	for i := range target {
		if diff := math.Abs(float64(p.val.Data[i] - target[i])); diff > 1e-4 {
			t.Errorf("element %d converged to %v, want %v (diff %.2g)", i, p.val.Data[i], target[i], diff)
		}
	}
}

// TestFixedRateAdamPlateaus documents the behaviour the schedule compensates for.
//
// It is not a defect in the implementation — it is what Adam does — but it is
// worth pinning, because "the loss stopped improving" late in a run is far more
// often this than a model that has finished learning.
func TestFixedRateAdamPlateaus(t *testing.T) {
	const n = 4
	p := newTestParam(n, false)
	target := []float32{1, -2, 3, -4}

	const lr = 0.1
	opt := New([]Parameter{p}, Config{LR: lr, WeightDecay: 0})
	run := func(steps int) float64 {
		for step := 0; step < steps; step++ {
			for i := range p.grad.Data {
				p.grad.Data[i] = 2 * (p.val.Data[i] - target[i])
			}
			opt.Step(lr)
		}
		worst := 0.0
		for i := range target {
			worst = math.Max(worst, math.Abs(float64(p.val.Data[i]-target[i])))
		}
		return worst
	}

	at2k := run(2000)
	at10k := run(8000) // 10k total

	t.Logf("fixed lr=%.2f: error %.2e after 2k steps, %.2e after 10k — %.1fx improvement",
		lr, at2k, at10k, at2k/math.Max(at10k, 1e-12))

	if at2k < 1e-4 {
		t.Skip("fixed-rate Adam converged tightly on this problem; the contrast this test " +
			"documents is not visible here")
	}
	// Five times the steps should buy very little, because the residual is set by
	// the learning rate rather than by how long you wait.
	if at10k < at2k/10 {
		t.Errorf("error fell from %.2e to %.2e with 5x more steps; the plateau this test "+
			"documents did not occur, so the rationale for LR decay may need revisiting", at2k, at10k)
	}
}

// TestBiasCorrectionMakesFirstStepFullSize is the test for the correction that is
// easy to omit.
//
// Both moment estimates start at zero, so without bias correction the first step
// is only (1-beta1) = 10% of its intended size, and it takes hundreds of steps to
// recover. That looks exactly like a learning rate set too low, which invites
// exactly the wrong fix.
func TestBiasCorrectionMakesFirstStepFullSize(t *testing.T) {
	p := newTestParam(1, false)
	p.grad.Data[0] = 1.0

	const lr = 0.01
	opt := New([]Parameter{p}, Config{LR: lr, WeightDecay: 0})
	opt.Step(lr)

	// With correct bias correction, the first step is almost exactly lr: mHat is
	// the gradient and vHat is its square, so the ratio is 1.
	moved := -float64(p.val.Data[0])
	if math.Abs(moved-lr) > lr*0.02 {
		t.Errorf("first step moved %.6f, want ~%.6f (the learning rate). "+
			"A step near %.6f would indicate missing bias correction.", moved, lr, lr*0.1)
	}
}

// TestWeightDecayIsDecoupled checks decay is applied to the weight directly rather
// than being folded into the gradient.
//
// Folding it in — as original Adam did — sends it through the adaptive
// normalisation, so a parameter with large gradients receives proportionally less
// regularisation, and the amount of decay a weight gets depends on its gradient
// history instead of on the setting.
func TestWeightDecayIsDecoupled(t *testing.T) {
	const lr, wd = 0.1, 0.5

	// A parameter with zero gradient. With decoupled decay it still shrinks by
	// exactly lr*wd of its value; with coupled decay it would be normalised by the
	// second moment and shrink by a very different amount.
	p := newTestParam(1, true)
	p.val.Data[0] = 1.0
	p.grad.Data[0] = 0

	opt := New([]Parameter{p}, Config{LR: lr, WeightDecay: wd})
	opt.Step(lr)

	want := float32(1.0 - lr*wd)
	if diff := math.Abs(float64(p.val.Data[0] - want)); diff > 1e-6 {
		t.Errorf("after one step the weight is %v, want %v (a plain lr*wd shrink)", p.val.Data[0], want)
	}
}

// TestWeightDecaySkipsExemptParameters confirms the Decays flag is honoured.
func TestWeightDecaySkipsExemptParameters(t *testing.T) {
	decayed := newTestParam(1, true)
	exempt := newTestParam(1, false)
	decayed.val.Data[0], exempt.val.Data[0] = 1, 1

	opt := New([]Parameter{decayed, exempt}, Config{LR: 0.1, WeightDecay: 0.5})
	opt.Step(0.1)

	if decayed.val.Data[0] >= 1 {
		t.Error("a decaying parameter did not shrink")
	}
	if exempt.val.Data[0] != 1 {
		t.Errorf("an exempt parameter changed to %v despite a zero gradient", exempt.val.Data[0])
	}
}

// TestClipGradNormPreservesDirection checks clipping rescales uniformly rather
// than clamping each element, which would change the update direction.
func TestClipGradNormPreservesDirection(t *testing.T) {
	p := newTestParam(3, false)
	p.grad.Data[0], p.grad.Data[1], p.grad.Data[2] = 3, 4, 0 // norm 5

	before := []float32{3, 4, 0}
	norm := ClipGradNorm([]Parameter{p}, 1.0)
	if math.Abs(norm-5) > 1e-5 {
		t.Errorf("reported norm %v, want 5", norm)
	}

	// Now the norm must be 1 and the direction unchanged.
	var after float64
	for _, v := range p.grad.Data {
		after += float64(v) * float64(v)
	}
	if math.Abs(math.Sqrt(after)-1) > 1e-4 {
		t.Errorf("norm after clipping is %v, want 1", math.Sqrt(after))
	}
	// Direction: ratios must be preserved.
	for i := range before[:2] {
		wantRatio := float64(before[i]) / 5
		gotRatio := float64(p.grad.Data[i])
		if math.Abs(gotRatio-wantRatio) > 1e-4 {
			t.Errorf("element %d is %v after clipping, want %v; direction was not preserved",
				i, gotRatio, wantRatio)
		}
	}
}

func TestClipGradNormLeavesSmallGradients(t *testing.T) {
	p := newTestParam(2, false)
	p.grad.Data[0], p.grad.Data[1] = 0.3, 0.4 // norm 0.5
	ClipGradNorm([]Parameter{p}, 1.0)
	if p.grad.Data[0] != 0.3 || p.grad.Data[1] != 0.4 {
		t.Errorf("gradients below the threshold were modified: %v", p.grad.Data)
	}
}

// TestScheduleWarmupThenCosine checks the learning-rate shape.
func TestScheduleWarmupThenCosine(t *testing.T) {
	s := Schedule{PeakLR: 1.0, WarmupStep: 100, TotalSteps: 1000, MinLRFraction: 0.1}

	if lr := s.LR(0); lr > 0.02 {
		t.Errorf("step 0 learning rate is %v, want near zero (warmup)", lr)
	}
	if lr := s.LR(99); math.Abs(float64(lr)-1.0) > 1e-6 {
		t.Errorf("end of warmup learning rate is %v, want the peak 1.0", lr)
	}
	// Monotonically increasing through warmup.
	for i := 1; i < 100; i++ {
		if s.LR(i) <= s.LR(i-1) {
			t.Fatalf("learning rate did not increase during warmup at step %d", i)
		}
	}
	// Monotonically decreasing after.
	for i := 101; i < 1000; i++ {
		if s.LR(i) > s.LR(i-1)+1e-9 {
			t.Fatalf("learning rate increased after warmup at step %d", i)
		}
	}
	// Ends at the floor, not zero: the final steps should still make progress.
	final := s.LR(999)
	if math.Abs(float64(final)-0.1) > 0.01 {
		t.Errorf("final learning rate is %v, want ~0.1 (the floor)", final)
	}
	if s.LR(5000) != 0.1 {
		t.Errorf("past the end the rate is %v, want the floor 0.1", s.LR(5000))
	}
}

func TestScheduleHandlesShortRuns(t *testing.T) {
	// A run shorter than the default warmup must not produce a zero or negative
	// learning rate for its whole duration.
	s := DefaultSchedule(1e-3, 5)
	for i := 0; i < 5; i++ {
		if lr := s.LR(i); lr <= 0 {
			t.Errorf("step %d has non-positive learning rate %v", i, lr)
		}
	}
}

// TestOptimizerStateRoundTrips checks moments survive save and restore, which is
// what keeps a resumed run from spiking.
func TestOptimizerStateRoundTrips(t *testing.T) {
	p := newTestParam(4, false)
	opt := New([]Parameter{p}, Config{LR: 0.1})
	for step := 0; step < 10; step++ {
		for i := range p.grad.Data {
			p.grad.Data[i] = float32(i + 1)
		}
		opt.Step(0.1)
	}
	m, v, step := opt.State()
	if step != 10 {
		t.Errorf("step count %d, want 10", step)
	}

	p2 := newTestParam(4, false)
	opt2 := New([]Parameter{p2}, Config{LR: 0.1})
	opt2.LoadState(m, v, step)
	m2, v2, step2 := opt2.State()
	if step2 != 10 {
		t.Errorf("restored step count %d, want 10", step2)
	}
	for i := range m[0].Data {
		if m2[0].Data[i] != m[0].Data[i] || v2[0].Data[i] != v[0].Data[i] {
			t.Fatalf("moment %d did not round-trip", i)
		}
	}
}

func TestZeroGradClears(t *testing.T) {
	p := newTestParam(4, false)
	p.grad.Fill(3)
	opt := New([]Parameter{p}, Config{LR: 0.1})
	opt.ZeroGrad()
	for i, v := range p.grad.Data {
		if v != 0 {
			t.Fatalf("gradient %d is %v after ZeroGrad", i, v)
		}
	}
}

func TestToParamsConverts(t *testing.T) {
	ps := []*testParam{newTestParam(1, true), newTestParam(1, false)}
	got := ToParams(ps)
	if len(got) != 2 {
		t.Fatalf("converted %d parameters, want 2", len(got))
	}
	if !got[0].Decays() || got[1].Decays() {
		t.Error("conversion lost the decay flags")
	}
}
