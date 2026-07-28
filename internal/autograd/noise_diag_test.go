package autograd

import (
	"math"
	"testing"

	"github.com/exploded/llm/internal/tensor"
)

// TestFiniteDifferenceNoiseScaling is a diagnostic, not a correctness test.
//
// It distinguishes a genuine gradient bug from the float32 precision floor, which
// otherwise look similar in a gradcheck report — both show up as a relative error
// above tolerance.
//
// The discriminator is how the error behaves as the step size h changes.
// Cancellation noise in a central difference scales as ε/h, so it *shrinks* as h
// grows. A logic error in the backward pass is independent of h and stays put.
//
// Matmul is the ideal probe because the loss is exactly linear in each individual
// weight, so the truncation error that would normally grow with h is identically
// zero. Any error that remains must be either noise or a bug, and the scaling
// tells us which.
func TestFiniteDifferenceNoiseScaling(t *testing.T) {
	const m, k, n = 8, 6, 5
	a := param(1, m, k)
	b := param(2, k, n)
	proj := RandomProjection(3, m, n)

	forward := func(tp *Tape) *Node { return tp.Project(tp.MatMul(a, b, 0), proj) }

	type row struct {
		h    float64
		maxE float64
	}
	var rows []row
	for _, h := range []float64{1e-3, 5e-3, 2e-2, 1e-1, 5e-1} {
		res := CheckGradients(
			[]GradCheckParam{{"a", a}, {"b", b}},
			forward,
			// Tolerance set absurdly high so nothing fails; we only want the
			// measured worst error back.
			GradCheckOpts{H: float32(h), RelTol: 1e9, AbsFloor: 1e-30},
		)
		rows = append(rows, row{h, res.MaxRelErr})
		t.Logf("h=%-6g worst relative error %.3g", h, res.MaxRelErr)
	}

	first, last := rows[0].maxE, rows[len(rows)-1].maxE
	if last >= first {
		t.Errorf("error did not shrink as h grew (h=%g gave %.3g, h=%g gave %.3g); "+
			"for a bilinear op with zero truncation error this indicates a REAL gradient bug, "+
			"not float32 noise", rows[0].h, first, rows[len(rows)-1].h, last)
		return
	}
	// Noise scales as 1/h, so a 500x increase in h should reduce the error by
	// roughly that factor. Being within an order of magnitude confirms the model.
	ratio := first / last
	hRatio := rows[len(rows)-1].h / rows[0].h
	t.Logf("increasing h by %.0fx reduced the worst error by %.0fx — consistent with "+
		"1/h cancellation noise, confirming these are precision artifacts and not bugs", hRatio, ratio)
	if ratio < 5 {
		t.Errorf("error shrank only %.1fx for a %.0fx increase in h; weaker than the 1/h "+
			"scaling that pure cancellation noise would predict", ratio, hRatio)
	}
}

// TestFloat32LossQuantisation measures the actual resolution limit directly, so
// the tolerance in gradcheck.go is grounded in a measurement rather than a
// hand-wave.
//
// It perturbs a weight by successively smaller amounts and reports the smallest
// change that moves the float32 loss at all. Below that, finite differences
// return exactly zero and no gradient of any size can be resolved.
func TestFloat32LossQuantisation(t *testing.T) {
	const m, k, n = 8, 6, 5
	a := param(1, m, k)
	b := param(2, k, n)
	proj := RandomProjection(3, m, n)

	lossAt := func() float64 {
		tp := NewEvalTape()
		return float64(tp.Project(tp.MatMul(a, b, 0), proj).Val.Data[0])
	}

	base := lossAt()
	t.Logf("loss magnitude %.4g", math.Abs(base))

	orig := a.Val.Data[0]
	smallest := 0.0
	for _, h := range []float64{1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7} {
		a.Val.Data[0] = orig + float32(h)
		plus := lossAt()
		a.Val.Data[0] = orig - float32(h)
		minus := lossAt()
		a.Val.Data[0] = orig

		diff := plus - minus
		if diff != 0 {
			smallest = h
		}
		t.Logf("h=%-8g loss difference %.4g%s", h, diff, map[bool]string{
			true: "   <-- below resolution, finite differences return exactly 0", false: "",
		}[diff == 0])
	}
	if smallest == 0 {
		t.Fatal("no step size produced a measurable loss change")
	}

	// The theoretical floor: a float32 loss of magnitude L resolves changes of
	// about L*eps, so the smallest resolvable gradient at step h is L*eps/(2h).
	const eps32 = 1.1920929e-7
	floor := math.Abs(base) * eps32 / (2 * 5e-3)
	t.Logf("with the default h=5e-3, gradient components below roughly %.2g cannot be "+
		"resolved by finite differences at all — this is the floor the gradcheck "+
		"tolerance has to respect", floor)
}

var _ = tensor.New
