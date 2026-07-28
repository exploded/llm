package tensor

import (
	"math"
	"testing"

	"github.com/exploded/llm/internal/rng"
)

func TestSoftmaxRowsSumToOne(t *testing.T) {
	r := rng.New(1)
	x := FromSlice(randSlice(r, 12*37), 12, 37)
	Softmax(x)
	for i := 0; i < x.Rows(); i++ {
		var sum float64
		for _, v := range x.Row(i) {
			if v < 0 || v > 1 {
				t.Fatalf("row %d: probability out of [0,1]: %v", i, v)
			}
			sum += float64(v)
		}
		if math.Abs(sum-1) > 1e-5 {
			t.Errorf("row %d sums to %v, want 1", i, sum)
		}
	}
}

// TestSoftmaxOverflow is the test that justifies the max-subtraction in the
// kernel.
//
// exp(1000) is +Inf in both float32 and float64. A softmax implemented without
// the shift produces Inf/Inf = NaN here, and in a real run that NaN silently
// propagates through the whole model and surfaces as a NaN loss hundreds of
// steps later, far from the cause. Attention logits genuinely do reach these
// magnitudes when a model is poorly conditioned early in training, so this is
// not a hypothetical.
func TestSoftmaxOverflow(t *testing.T) {
	x := FromSlice([]float32{1000, 1001, 999, 1000.5}, 1, 4)
	Softmax(x)
	var sum float64
	for i, v := range x.Data {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("element %d is %v: softmax is not numerically stable", i, v)
		}
		sum += float64(v)
	}
	if math.Abs(sum-1) > 1e-5 {
		t.Errorf("sum = %v, want 1", sum)
	}
	// The largest logit must win.
	if x.Data[1] <= x.Data[0] || x.Data[1] <= x.Data[3] {
		t.Errorf("largest logit did not get the largest probability: %v", x.Data)
	}
}

// TestSoftmaxUnderflow checks very negative logits produce zero rather than NaN.
func TestSoftmaxUnderflow(t *testing.T) {
	x := FromSlice([]float32{0, -1000, -2000}, 1, 3)
	Softmax(x)
	if math.Abs(float64(x.Data[0])-1) > 1e-6 {
		t.Errorf("dominant element = %v, want ~1", x.Data[0])
	}
	for _, v := range x.Data[1:] {
		if math.IsNaN(float64(v)) {
			t.Fatal("underflow produced NaN")
		}
	}
}

// TestSoftmaxShiftInvariance verifies the mathematical property the kernel
// relies on: softmax is unchanged by adding a constant to every logit.
func TestSoftmaxShiftInvariance(t *testing.T) {
	r := rng.New(2)
	base := randSlice(r, 64)
	a := FromSlice(append([]float32(nil), base...), 1, 64)
	shifted := make([]float32, 64)
	for i, v := range base {
		shifted[i] = v + 50
	}
	b := FromSlice(shifted, 1, 64)
	Softmax(a)
	Softmax(b)
	closeEnough(t, "shift invariance", b.Data, a.Data)
}

// TestLogSoftmaxMatchesLogOfSoftmax checks agreement with the two-step form in
// the range where the two-step form is still trustworthy.
func TestLogSoftmaxMatchesLogOfSoftmax(t *testing.T) {
	r := rng.New(3)
	base := randSlice(r, 8*33)
	viaLog := FromSlice(append([]float32(nil), base...), 8, 33)
	LogSoftmax(viaLog)

	viaSoftmax := FromSlice(append([]float32(nil), base...), 8, 33)
	Softmax(viaSoftmax)
	for i, v := range viaSoftmax.Data {
		viaSoftmax.Data[i] = float32(math.Log(float64(v)))
	}
	closeEnough(t, "logsoftmax vs log(softmax)", viaLog.Data, viaSoftmax.Data)
}

// TestLogSoftmaxStaysFinite pins the reason log-softmax exists as its own
// kernel. With logits this spread out, softmax underflows the small entries to
// exactly 0, and log(0) is -Inf — which would make the cross-entropy loss
// infinite the moment the model assigns a very low probability to the correct
// token. Computing in log space keeps every value finite.
func TestLogSoftmaxStaysFinite(t *testing.T) {
	x := FromSlice([]float32{0, -200, -400, 100}, 1, 4)
	LogSoftmax(x)
	for i, v := range x.Data {
		if math.IsInf(float64(v), 0) || math.IsNaN(float64(v)) {
			t.Errorf("element %d is %v; log-softmax must stay finite", i, v)
		}
	}
	// exp of the result must still form a distribution.
	var sum float64
	for _, v := range x.Data {
		sum += math.Exp(float64(v))
	}
	if math.Abs(sum-1) > 1e-5 {
		t.Errorf("exp(logsoftmax) sums to %v, want 1", sum)
	}
}

func TestGELUKnownValues(t *testing.T) {
	// GELU(0) = 0 exactly; GELU is ~identity for large positive inputs and
	// ~0 for large negative ones.
	src := FromSlice([]float32{0, 10, -10, 1, -1}, 1, 5)
	dst := New(1, 5)
	GELU(dst, src)

	if dst.Data[0] != 0 {
		t.Errorf("GELU(0) = %v, want 0", dst.Data[0])
	}
	if math.Abs(float64(dst.Data[1])-10) > 1e-4 {
		t.Errorf("GELU(10) = %v, want ~10", dst.Data[1])
	}
	if math.Abs(float64(dst.Data[2])) > 1e-4 {
		t.Errorf("GELU(-10) = %v, want ~0", dst.Data[2])
	}
	// GELU(1) = 0.8411919906082768 for the tanh approximation.
	if math.Abs(float64(dst.Data[3])-0.8411920) > 1e-5 {
		t.Errorf("GELU(1) = %v, want ~0.841192", dst.Data[3])
	}
	// GELU(-1) = -0.15880800939172324.
	if math.Abs(float64(dst.Data[4])+0.1588080) > 1e-5 {
		t.Errorf("GELU(-1) = %v, want ~-0.158808", dst.Data[4])
	}
}

// TestGELUBackwardAgainstFiniteDifferences is a small preview of the gradcheck
// machinery that M2 will apply to every op. Verifying a hand-derived derivative
// against numerical differentiation is the only practical way to be confident it
// is right — the algebra is easy to get subtly wrong, and a subtly wrong
// gradient does not crash, it just makes the model learn worse.
func TestGELUBackwardAgainstFiniteDifferences(t *testing.T) {
	r := rng.New(4)
	const n = 64
	x := FromSlice(randSlice(r, n), 1, n)
	// Upstream gradient of ones, so dx is exactly dGELU/dx.
	dy := New(1, n)
	dy.Fill(1)
	dx := New(1, n)
	GELUBackward(dx, x, dy)

	// Central differences in float64. The step size is a compromise: too large
	// and the truncation error of the difference quotient dominates, too small
	// and float cancellation does. 1e-4 is near the sweet spot for this
	// function's curvature.
	const h = 1e-4
	gelu := func(v float64) float64 {
		inner := geluSqrt2OverPi * (v + geluCoeff*v*v*v)
		return 0.5 * v * (1 + math.Tanh(inner))
	}
	for i := 0; i < n; i++ {
		v := float64(x.Data[i])
		numeric := (gelu(v+h) - gelu(v-h)) / (2 * h)
		analytic := float64(dx.Data[i])
		if diff := math.Abs(numeric - analytic); diff > 1e-4*math.Max(1, math.Abs(numeric)) {
			t.Errorf("x=%.4f: analytic grad %.8f, numeric %.8f (diff %.2g)", v, analytic, numeric, diff)
		}
	}
}

// TestGELUBackwardAccumulates checks that the backward op adds to dx rather than
// overwriting, which is required for correct gradient summation.
func TestGELUBackwardAccumulates(t *testing.T) {
	r := rng.New(5)
	const n = 16
	x := FromSlice(randSlice(r, n), 1, n)
	dy := New(1, n)
	dy.Fill(1)

	once := New(1, n)
	GELUBackward(once, x, dy)

	twice := New(1, n)
	GELUBackward(twice, x, dy)
	GELUBackward(twice, x, dy)

	for i := range once.Data {
		if math.Abs(float64(twice.Data[i]-2*once.Data[i])) > 1e-5 {
			t.Fatalf("element %d: called twice gave %v, want %v; backward must accumulate",
				i, twice.Data[i], 2*once.Data[i])
		}
	}
}

func TestAddRows(t *testing.T) {
	x := FromSlice([]float32{
		1, 2, 3,
		4, 5, 6,
	}, 2, 3)
	bias := FromSlice([]float32{10, 20, 30}, 3)
	AddRows(x, bias)
	want := []float32{11, 22, 33, 14, 25, 36}
	for i, w := range want {
		if x.Data[i] != w {
			t.Errorf("index %d: got %v, want %v", i, x.Data[i], w)
		}
	}
}

func TestAddRowsBroadcastsOver3D(t *testing.T) {
	// [2,2,3] with a [3] bias: the bias applies to the last dimension across
	// all four collapsed rows.
	x := New(2, 2, 3)
	x.Fill(1)
	bias := FromSlice([]float32{1, 2, 3}, 3)
	AddRows(x, bias)
	for i := 0; i < 4; i++ {
		row := x.Row(i)
		if row[0] != 2 || row[1] != 3 || row[2] != 4 {
			t.Fatalf("row %d = %v, want [2 3 4]", i, row)
		}
	}
}

func TestAddRowsWrongLengthPanics(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Error("expected panic for mismatched bias length")
		}
	}()
	AddRows(New(2, 3), New(4))
}

// TestSumUsesFloat64Accumulation demonstrates the concrete failure that float64
// accumulation avoids.
//
// The data is one large value followed by a million ones. In float32 the running
// total sits above 2^24, where the gap between representable values is 2.0, so
// adding 1.0 rounds straight back to where it started and every single one of
// those million additions is discarded. The float32 answer is off by 5%. Loss
// values and gradient norms are computed from sums exactly like this.
func TestSumUsesFloat64Accumulation(t *testing.T) {
	const (
		big  = 2e7
		ones = 1_000_000
	)
	data := make([]float32, 0, ones+1)
	data = append(data, big)
	for i := 0; i < ones; i++ {
		data = append(data, 1)
	}
	x := FromSlice(data, len(data))

	got := Sum(x)
	want := float64(big) + ones
	if math.Abs(got-want) > 1 {
		t.Errorf("Sum = %v, want %v", got, want)
	}

	// Confirm the naive float32 approach really does fail, so this test is
	// demonstrating a real hazard rather than an imagined one.
	var naive float32
	for _, v := range data {
		naive += v
	}
	if math.Abs(float64(naive)-want) < 1000 {
		t.Errorf("float32 accumulation gave %v, close to the true %v; "+
			"this test no longer demonstrates the precision hazard it was written for", naive, want)
	}
}

func TestSumSquares(t *testing.T) {
	x := FromSlice([]float32{1, 2, 3, 4}, 4)
	if got := SumSquares(x); math.Abs(got-30) > 1e-9 {
		t.Errorf("SumSquares = %v, want 30", got)
	}
}

func TestScaleAndAdd(t *testing.T) {
	x := FromSlice([]float32{1, 2, 3}, 3)
	Scale(x, 2)
	if x.Data[0] != 2 || x.Data[1] != 4 || x.Data[2] != 6 {
		t.Errorf("Scale gave %v", x.Data)
	}
	Add(x, FromSlice([]float32{1, 1, 1}, 3))
	if x.Data[0] != 3 || x.Data[1] != 5 || x.Data[2] != 7 {
		t.Errorf("Add gave %v", x.Data)
	}
}

// TestOpsAcrossWorkerCounts checks the parallel elementwise kernels produce
// identical results however the work is split, including sizes that straddle
// the parallelisation threshold.
func TestOpsAcrossWorkerCounts(t *testing.T) {
	saved := Workers
	defer func() { Workers = saved }()

	r := rng.New(6)
	for _, size := range []int{1, 511, 1024, 4097} {
		base := randSlice(r, size)

		Workers = 1
		serial := FromSlice(append([]float32(nil), base...), 1, size)
		Softmax(serial)

		for _, w := range []int{2, 5, 16} {
			Workers = w
			par := FromSlice(append([]float32(nil), base...), 1, size)
			Softmax(par)
			// Identical work split identically must be bit-exact: the row
			// partitioning does not change the order of any individual row's
			// arithmetic.
			for i := range par.Data {
				if par.Data[i] != serial.Data[i] {
					t.Fatalf("size %d workers %d: element %d differs (%v vs %v)",
						size, w, i, par.Data[i], serial.Data[i])
				}
			}
		}
	}
}

func BenchmarkSoftmax(b *testing.B) {
	r := rng.New(1)
	x := FromSlice(randSlice(r, 4096*512), 4096, 512)
	for i := 0; i < b.N; i++ {
		Softmax(x)
	}
}

func BenchmarkGELU(b *testing.B) {
	r := rng.New(1)
	src := FromSlice(randSlice(r, 4096*512), 4096, 512)
	dst := New(4096, 512)
	b.SetBytes(int64(8 * src.Len()))
	for i := 0; i < b.N; i++ {
		GELU(dst, src)
	}
}
