package autograd

import (
	"fmt"
	"testing"

	"github.com/exploded/llm/internal/rng"
	"github.com/exploded/llm/internal/tensor"
)

// This file gradient-checks every op. If one of these fails, the corresponding
// backward pass is wrong, and no amount of hyperparameter tuning later will
// compensate.

func randTensor(seed uint64, shape ...int) *tensor.Tensor {
	t := tensor.New(shape...)
	rng.New(seed).Normal(t.Data, 1)
	return t
}

// param builds a leaf that requires gradients.
func param(seed uint64, shape ...int) *Node { return Leaf(randTensor(seed, shape...), true) }

// check runs a gradient check and fails the test with a readable report.
func check(t *testing.T, name string, params []GradCheckParam, forward func(tp *Tape) *Node, opts GradCheckOpts) {
	t.Helper()
	res := CheckGradients(params, forward, opts)
	if !res.OK() {
		t.Errorf("%s: gradient check FAILED\n%s", name, res)
		return
	}
	t.Logf("%s: %s", name, res)
}

// TestMatMulGradients covers all four transposition cases.
//
// Each case has a distinct backward derivation, so a bug in one is invisible in
// the others. This is exactly the sort of thing that is easy to get right for the
// untransposed case and wrong for the rest.
func TestMatMulGradients(t *testing.T) {
	const m, k, n = 5, 4, 3
	cases := []struct {
		name         string
		flags        tensor.MatMulFlags
		aShape       []int
		bShape       []int
		outRows, out int
	}{
		{"NN", 0, []int{m, k}, []int{k, n}, m, n},
		{"NT", tensor.TransB, []int{m, k}, []int{n, k}, m, n},
		{"TN", tensor.TransA, []int{k, m}, []int{k, n}, m, n},
		{"TT", tensor.TransA | tensor.TransB, []int{k, m}, []int{n, k}, m, n},
	}
	for _, tc := range cases {
		a := param(1, tc.aShape...)
		b := param(2, tc.bShape...)
		proj := RandomProjection(3, tc.outRows, tc.out)
		check(t, "MatMul/"+tc.name,
			[]GradCheckParam{{"a", a}, {"b", b}},
			func(tp *Tape) *Node {
				return tp.Project(tp.MatMul(a, b, tc.flags), proj)
			}, GradCheckOpts{})
	}
}

// TestMatMulPreservesLeadingDims checks the [batch, seq, feat] @ [feat, out] path
// that every Linear layer takes.
func TestMatMulPreservesLeadingDims(t *testing.T) {
	const batch, seq, in, out = 2, 3, 4, 5
	x := param(1, batch, seq, in)
	w := param(2, in, out)
	proj := RandomProjection(3, batch, seq, out)
	check(t, "MatMul/3D",
		[]GradCheckParam{{"x", x}, {"w", w}},
		func(tp *Tape) *Node {
			y := tp.MatMul(x, w, 0)
			if y.Val.Dims() != 3 || y.Val.Shape[0] != batch || y.Val.Shape[1] != seq {
				t.Fatalf("expected [%d %d %d], got %v", batch, seq, out, y.Val.Shape)
			}
			return tp.Project(y, proj)
		}, GradCheckOpts{})
}

func TestBatchMatMulGradients(t *testing.T) {
	const b, h, m, k, n = 2, 3, 4, 5, 3
	cases := []struct {
		name   string
		flags  tensor.MatMulFlags
		aShape []int
		bShape []int
	}{
		{"NN", 0, []int{b, h, m, k}, []int{b, h, k, n}},
		{"NT", tensor.TransB, []int{b, h, m, k}, []int{b, h, n, k}},
		{"TN", tensor.TransA, []int{b, h, k, m}, []int{b, h, k, n}},
		{"TT", tensor.TransA | tensor.TransB, []int{b, h, k, m}, []int{b, h, n, k}},
	}
	for _, tc := range cases {
		x := param(1, tc.aShape...)
		y := param(2, tc.bShape...)
		proj := RandomProjection(3, b, h, m, n)
		check(t, "BatchMatMul/"+tc.name,
			[]GradCheckParam{{"a", x}, {"b", y}},
			func(tp *Tape) *Node {
				return tp.Project(tp.BatchMatMul(x, y, tc.flags), proj)
			}, GradCheckOpts{})
	}
}

func TestAddGradients(t *testing.T) {
	a := param(1, 4, 5)
	b := param(2, 4, 5)
	proj := RandomProjection(3, 4, 5)
	check(t, "Add", []GradCheckParam{{"a", a}, {"b", b}},
		func(tp *Tape) *Node { return tp.Project(tp.Add(a, b), proj) }, GradCheckOpts{})
}

// TestAddSharedInputAccumulates is the test for gradient accumulation.
//
// Feeding the same node into both sides of an Add means its gradient must be the
// sum of two contributions — here exactly 2x the projection weights. An
// implementation that assigned instead of accumulating would return 1x and pass
// every single-use test.
func TestAddSharedInputAccumulates(t *testing.T) {
	x := param(1, 3, 3)
	proj := RandomProjection(2, 3, 3)
	check(t, "Add/shared", []GradCheckParam{{"x", x}},
		func(tp *Tape) *Node { return tp.Project(tp.Add(x, x), proj) }, GradCheckOpts{})

	// And verify the factor of two explicitly, since gradcheck alone would also
	// pass if both the forward and backward were consistently halved.
	ZeroGrad(x)
	tp := NewEvalTape()
	loss := tp.Project(tp.Add(x, x), proj)
	tp.Backward(loss)
	for i := range x.Grad.Data {
		want := 2 * proj.Data[i]
		if diff := x.Grad.Data[i] - want; diff > 1e-5 || diff < -1e-5 {
			t.Fatalf("element %d: gradient %v, want %v (2x projection); accumulation is broken",
				i, x.Grad.Data[i], want)
		}
	}
}

func TestAddBiasGradients(t *testing.T) {
	x := param(1, 6, 4)
	bias := param(2, 4)
	proj := RandomProjection(3, 6, 4)
	check(t, "AddBias", []GradCheckParam{{"x", x}, {"bias", bias}},
		func(tp *Tape) *Node { return tp.Project(tp.AddBias(x, bias), proj) }, GradCheckOpts{})
}

func TestMulGradients(t *testing.T) {
	a := param(1, 4, 4)
	b := param(2, 4, 4)
	proj := RandomProjection(3, 4, 4)
	check(t, "Mul", []GradCheckParam{{"a", a}, {"b", b}},
		func(tp *Tape) *Node { return tp.Project(tp.Mul(a, b), proj) }, GradCheckOpts{})
}

func TestScaleGradients(t *testing.T) {
	x := param(1, 4, 4)
	proj := RandomProjection(2, 4, 4)
	check(t, "Scale", []GradCheckParam{{"x", x}},
		func(tp *Tape) *Node { return tp.Project(tp.Scale(x, 0.125), proj) }, GradCheckOpts{})
}

func TestReshapeGradients(t *testing.T) {
	x := param(1, 2, 6)
	proj := RandomProjection(2, 3, 4)
	check(t, "Reshape", []GradCheckParam{{"x", x}},
		func(tp *Tape) *Node { return tp.Project(tp.Reshape(x, 3, 4), proj) }, GradCheckOpts{})
}

// TestSwapAxesGradients checks the attention head reshuffle.
//
// This is where a random projection earns its keep: with a plain Sum reduction,
// swapping axes would not change the loss at all, so *any* backward — including
// doing nothing — would pass.
func TestSwapAxesGradients(t *testing.T) {
	const b, s, h, d = 2, 4, 3, 2
	x := param(1, b, s, h, d)
	proj := RandomProjection(2, b, h, s, d)
	check(t, "SwapAxes", []GradCheckParam{{"x", x}},
		func(tp *Tape) *Node { return tp.Project(tp.SwapAxes(x, 1, 2), proj) }, GradCheckOpts{})
}

// TestSlice0Gradients covers the op attention uses to split the fused QKV
// projection.
//
// The gradient must land in exactly the sliced region and nowhere else. A wrong
// offset here would send Q's gradient into K's slice — which does not change any
// shape, does not error, and produces a model that trains to a worse optimum for
// no visible reason.
func TestSlice0Gradients(t *testing.T) {
	const n, rows, cols = 3, 4, 5
	x := param(1, n, rows, cols)
	for i := 0; i < n; i++ {
		proj := RandomProjection(uint64(10+i), rows, cols)
		idx := i
		check(t, fmt.Sprintf("Slice0[%d]", idx), []GradCheckParam{{"x", x}},
			func(tp *Tape) *Node { return tp.Project(tp.Slice0(x, idx), proj) }, GradCheckOpts{})
	}
}

// TestSlice0GradientIsolation asserts directly that only the selected slice
// receives gradient, which gradcheck's sampling might miss.
func TestSlice0GradientIsolation(t *testing.T) {
	const n, rows, cols = 3, 4, 5
	x := param(2, n, rows, cols)
	stride := rows * cols

	for pick := 0; pick < n; pick++ {
		ZeroGrad(x)
		tp := NewEvalTape()
		tp.Backward(tp.Sum(tp.Slice0(x, pick)))

		for slice := 0; slice < n; slice++ {
			var mag float32
			for _, g := range x.Grad.Data[slice*stride : (slice+1)*stride] {
				if g < 0 {
					mag -= g
				} else {
					mag += g
				}
			}
			if slice == pick && mag == 0 {
				t.Errorf("slicing index %d produced no gradient in that slice", pick)
			}
			if slice != pick && mag != 0 {
				t.Errorf("slicing index %d leaked gradient magnitude %v into slice %d; "+
					"in attention this would send Q's gradient into K", pick, mag, slice)
			}
		}
	}
}

// TestSlice0MultipleConsumersAccumulate covers the shape attention actually
// produces: one tensor sliced three ways, all three feeding the loss.
func TestSlice0MultipleConsumersAccumulate(t *testing.T) {
	const n, rows, cols = 3, 3, 4
	x := param(3, n, rows, cols)
	pq := RandomProjection(21, rows, cols)
	pk := RandomProjection(22, rows, cols)
	pv := RandomProjection(23, rows, cols)

	check(t, "Slice0/QKV", []GradCheckParam{{"x", x}},
		func(tp *Tape) *Node {
			q := tp.Project(tp.Slice0(x, 0), pq)
			k := tp.Project(tp.Slice0(x, 1), pk)
			v := tp.Project(tp.Slice0(x, 2), pv)
			return tp.Add(tp.Add(q, k), v)
		}, GradCheckOpts{})
}

func TestGELUGradients(t *testing.T) {
	x := param(1, 8, 8)
	proj := RandomProjection(2, 8, 8)
	check(t, "GELU", []GradCheckParam{{"x", x}},
		func(tp *Tape) *Node { return tp.Project(tp.GELU(x), proj) }, GradCheckOpts{})
}

func TestSiLUGradients(t *testing.T) {
	x := param(1, 8, 8)
	proj := RandomProjection(2, 8, 8)
	check(t, "SiLU", []GradCheckParam{{"x", x}},
		func(tp *Tape) *Node { return tp.Project(tp.SiLU(x), proj) }, GradCheckOpts{})
}

func TestSoftmaxGradients(t *testing.T) {
	x := param(1, 5, 7)
	proj := RandomProjection(2, 5, 7)
	check(t, "Softmax", []GradCheckParam{{"x", x}},
		func(tp *Tape) *Node { return tp.Project(tp.Softmax(x), proj) }, GradCheckOpts{})
}

func TestRMSNormGradients(t *testing.T) {
	x := param(1, 6, 8)
	w := param(2, 8)
	proj := RandomProjection(3, 6, 8)
	check(t, "RMSNorm", []GradCheckParam{{"x", x}, {"weight", w}},
		func(tp *Tape) *Node { return tp.Project(tp.RMSNorm(x, w, 1e-5), proj) }, GradCheckOpts{})
}

func TestLayerNormGradients(t *testing.T) {
	x := param(1, 6, 8)
	w := param(2, 8)
	b := param(3, 8)
	proj := RandomProjection(4, 6, 8)
	check(t, "LayerNorm", []GradCheckParam{{"x", x}, {"weight", w}, {"bias", b}},
		func(tp *Tape) *Node { return tp.Project(tp.LayerNorm(x, w, b, 1e-5), proj) }, GradCheckOpts{})
}

func TestLayerNormNoBiasGradients(t *testing.T) {
	x := param(1, 6, 8)
	w := param(2, 8)
	proj := RandomProjection(4, 6, 8)
	check(t, "LayerNorm/nobias", []GradCheckParam{{"x", x}, {"weight", w}},
		func(tp *Tape) *Node { return tp.Project(tp.LayerNorm(x, w, nil, 1e-5), proj) }, GradCheckOpts{})
}

func TestEmbedGradients(t *testing.T) {
	// Deliberately repeat ids so the scatter-add path is exercised.
	ids := []int{3, 0, 3, 1, 3}
	table := param(1, 5, 4)
	proj := RandomProjection(2, len(ids), 4)
	check(t, "Embed", []GradCheckParam{{"table", table}},
		func(tp *Tape) *Node { return tp.Project(tp.Embed(table, ids), proj) }, GradCheckOpts{})
}

func TestAddPositionalGradients(t *testing.T) {
	const batch, seq, dim = 3, 4, 5
	x := param(1, batch*seq, dim)
	table := param(2, seq, dim)
	proj := RandomProjection(3, batch*seq, dim)
	check(t, "AddPositional", []GradCheckParam{{"x", x}, {"table", table}},
		func(tp *Tape) *Node { return tp.Project(tp.AddPositional(x, table, batch, seq), proj) },
		GradCheckOpts{})
}

func TestCausalMaskGradients(t *testing.T) {
	const b, T = 2, 5
	x := param(1, b, T, T)
	proj := RandomProjection(2, b, T, T)
	check(t, "CausalMask", []GradCheckParam{{"x", x}},
		func(tp *Tape) *Node { return tp.Project(tp.CausalMask(x), proj) }, GradCheckOpts{})
}

func TestSumAndMeanGradients(t *testing.T) {
	x := param(1, 4, 5)
	check(t, "Sum", []GradCheckParam{{"x", x}},
		func(tp *Tape) *Node { return tp.Sum(x) }, GradCheckOpts{})
	check(t, "Mean", []GradCheckParam{{"x", x}},
		func(tp *Tape) *Node { return tp.Mean(x) }, GradCheckOpts{})
}

// TestCrossEntropyGradients checks the fused loss, where the whole softmax
// Jacobian cancels against the log.
func TestCrossEntropyGradients(t *testing.T) {
	const rows, vocab = 6, 9
	logits := param(1, rows, vocab)
	targets := []int{0, 3, 8, 1, 3, 0}
	check(t, "CrossEntropy", []GradCheckParam{{"logits", logits}},
		func(tp *Tape) *Node { return tp.CrossEntropy(logits, targets) }, GradCheckOpts{})
}

// TestCrossEntropyIgnoreIndexGradients verifies masked positions receive exactly
// zero gradient — the property SFT depends on.
func TestCrossEntropyIgnoreIndexGradients(t *testing.T) {
	const rows, vocab = 6, 7
	logits := param(1, rows, vocab)
	targets := []int{2, IgnoreIndex, 5, IgnoreIndex, IgnoreIndex, 1}

	check(t, "CrossEntropy/ignore", []GradCheckParam{{"logits", logits}},
		func(tp *Tape) *Node { return tp.CrossEntropy(logits, targets) }, GradCheckOpts{})

	// Explicitly assert the masked rows are untouched. Gradcheck would also pass
	// if the mask were applied consistently in both forward and backward but at
	// the wrong offset, so this checks the alignment directly.
	ZeroGrad(logits)
	tp := NewEvalTape()
	tp.Backward(tp.CrossEntropy(logits, targets))
	for i, target := range targets {
		row := logits.Grad.Row(i)
		var sumAbs float32
		for _, g := range row {
			if g < 0 {
				sumAbs -= g
			} else {
				sumAbs += g
			}
		}
		if target == IgnoreIndex && sumAbs != 0 {
			t.Errorf("row %d is IgnoreIndex but has gradient magnitude %v; loss masking is misaligned", i, sumAbs)
		}
		if target != IgnoreIndex && sumAbs == 0 {
			t.Errorf("row %d has target %d but zero gradient; it was masked when it should not be", i, target)
		}
	}
}

// TestGradCheckDetectsABrokenGradient is the meta-test: it verifies the gradient
// checker actually catches a wrong gradient.
//
// Without this, a gradcheck implementation that silently always passed would give
// false confidence across the entire project — the worst possible outcome, since
// every other test in this file would then be meaningless.
func TestGradCheckDetectsABrokenGradient(t *testing.T) {
	x := param(1, 4, 4)
	proj := RandomProjection(2, 4, 4)

	// A deliberately wrong op: forward doubles, backward claims a gradient of 1
	// instead of 2.
	broken := func(tp *Tape, in *Node) *Node {
		out := in.Val.Clone()
		tensor.Scale(out, 2)
		return tp.recordSimple("broken", out, []*Node{in}, func(dOut *tensor.Tensor) {
			for i, g := range dOut.Data {
				in.Grad.Data[i] += g // should be g*2
			}
		})
	}
	res := CheckGradients([]GradCheckParam{{"x", x}},
		func(tp *Tape) *Node { return tp.Project(broken(tp, x), proj) },
		GradCheckOpts{})
	if res.OK() {
		t.Fatal("gradcheck passed an op whose backward is wrong by a factor of 2; " +
			"the checker itself is broken and every other test in this file is meaningless")
	}
	// The error should be ~50%, i.e. enormous compared to the 1e-3 tolerance.
	if res.MaxRelErr < 0.1 {
		t.Errorf("worst relative error was only %.3g for a 2x gradient error; "+
			"the checker is not sensitive enough", res.MaxRelErr)
	}
}

// TestGradCheckDetectsTransposedGradient is the second meta-test, and the reason
// Project exists rather than Sum.
//
// A backward pass that transposes its output is a classic attention bug. With a
// Sum reduction the upstream gradient is all ones, which is symmetric under
// transposition, so the bug is undetectable. This confirms that the random
// projection makes it detectable.
func TestGradCheckDetectsTransposedGradient(t *testing.T) {
	const n = 4
	x := param(1, n, n)

	transposedBackward := func(tp *Tape, in *Node) *Node {
		out := in.Val.Clone()
		return tp.recordSimple("transposed", out, []*Node{in}, func(dOut *tensor.Tensor) {
			for i := 0; i < n; i++ {
				for j := 0; j < n; j++ {
					in.Grad.Data[i*n+j] += dOut.Data[j*n+i] // transposed: wrong
				}
			}
		})
	}

	// With a random projection: must be caught.
	proj := RandomProjection(2, n, n)
	res := CheckGradients([]GradCheckParam{{"x", x}},
		func(tp *Tape) *Node { return tp.Project(transposedBackward(tp, x), proj) },
		GradCheckOpts{})
	if res.OK() {
		t.Error("a transposed gradient passed the check under a random projection")
	}

	// With a plain Sum: silently passes, which is precisely the trap.
	ZeroGrad(x)
	resSum := CheckGradients([]GradCheckParam{{"x", x}},
		func(tp *Tape) *Node { return tp.Sum(transposedBackward(tp, x)) },
		GradCheckOpts{})
	if !resSum.OK() {
		t.Log("note: Sum reduction happened to catch the transposition; " +
			"it is not guaranteed to, which is why Project is the default")
	} else {
		t.Log("confirmed: a Sum reduction does NOT catch a transposed gradient — " +
			"this is why gradcheck uses a random projection")
	}
}

// TestComposedGraphGradients checks a multi-layer composition, which exercises
// the tape ordering rather than any single op.
func TestComposedGraphGradients(t *testing.T) {
	const rows, in, hidden, out = 4, 5, 7, 3
	x := param(1, rows, in)
	w1 := param(2, in, hidden)
	b1 := param(3, hidden)
	g1 := param(4, hidden)
	w2 := param(5, hidden, out)
	proj := RandomProjection(6, rows, out)

	check(t, "composed MLP",
		[]GradCheckParam{{"x", x}, {"w1", w1}, {"b1", b1}, {"g1", g1}, {"w2", w2}},
		func(tp *Tape) *Node {
			h := tp.MatMul(x, w1, 0)
			h = tp.AddBias(h, b1)
			h = tp.RMSNorm(h, g1, 1e-5)
			h = tp.GELU(h)
			y := tp.MatMul(h, w2, 0)
			return tp.Project(y, proj)
		}, GradCheckOpts{})
}

// TestResidualGraphGradients checks a residual branch, where one node feeds two
// consumers and its gradient must be the sum of both paths.
func TestResidualGraphGradients(t *testing.T) {
	const rows, dim = 4, 6
	x := param(1, rows, dim)
	w := param(2, dim, dim)
	proj := RandomProjection(3, rows, dim)

	check(t, "residual",
		[]GradCheckParam{{"x", x}, {"w", w}},
		func(tp *Tape) *Node {
			branch := tp.GELU(tp.MatMul(x, w, 0))
			return tp.Project(tp.Add(x, branch), proj)
		}, GradCheckOpts{})
}

// TestAttentionGradients gradient-checks a full single-head causal attention
// block composed from the primitive ops.
//
// This is the most valuable single check in the file. Attention is where the
// shapes are most confusing and where transposed or head-permuted gradients are
// most likely, and it is composed of six ops whose interaction is exactly what
// unit-testing each op separately cannot verify.
func TestAttentionGradients(t *testing.T) {
	const batch, heads, seq, dim = 2, 2, 4, 3
	q := param(1, batch, seq, heads, dim)
	k := param(2, batch, seq, heads, dim)
	v := param(3, batch, seq, heads, dim)
	proj := RandomProjection(4, batch, heads, seq, dim)
	scale := float32(1 / float64(dim))

	check(t, "attention",
		[]GradCheckParam{{"q", q}, {"k", k}, {"v", v}},
		func(tp *Tape) *Node {
			// [batch, seq, heads, dim] -> [batch, heads, seq, dim]
			qh := tp.SwapAxes(q, 1, 2)
			kh := tp.SwapAxes(k, 1, 2)
			vh := tp.SwapAxes(v, 1, 2)

			scores := tp.BatchMatMul(qh, kh, tensor.TransB) // [b,h,seq,seq]
			scores = tp.Scale(scores, scale)
			scores = tp.CausalMask(scores)
			probs := tp.Softmax(scores)
			out := tp.BatchMatMul(probs, vh, 0) // [b,h,seq,dim]
			return tp.Project(out, proj)
		}, GradCheckOpts{})
}

// TestNoGradWhenNothingRequiresIt verifies the inference path records nothing,
// which is what makes generation cheap.
func TestNoGradWhenNothingRequiresIt(t *testing.T) {
	x := Const(randTensor(1, 4, 4))
	w := Const(randTensor(2, 4, 4))
	tp := NewEvalTape()
	y := tp.MatMul(x, w, 0)
	y = tp.GELU(y)
	if tp.Len() != 0 {
		t.Errorf("tape recorded %d ops for a graph with no gradients; inference should record nothing", tp.Len())
	}
	if y.RequiresGrad() {
		t.Error("output requires grad even though no input did")
	}
	if y.Val == nil {
		t.Error("forward value was not computed")
	}
}

// TestBackwardRejectsNonScalar confirms the scalar-loss precondition is enforced.
func TestBackwardRejectsNonScalar(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Error("expected panic when calling Backward on a non-scalar")
		}
	}()
	x := param(1, 3, 3)
	tp := NewEvalTape()
	tp.Backward(tp.GELU(x))
}

// TestZeroGradClears guards the classic bug of gradients silently accumulating
// across training steps.
func TestZeroGradClears(t *testing.T) {
	x := param(1, 3, 3)
	proj := RandomProjection(2, 3, 3)

	run := func() float32 {
		tp := NewEvalTape()
		tp.Backward(tp.Project(x, proj))
		return x.Grad.Data[0]
	}
	first := run()
	second := run() // without zeroing: accumulates
	if second == first {
		t.Fatal("gradients did not accumulate across passes; this test cannot detect the bug it targets")
	}
	ZeroGrad(x)
	third := run()
	if diff := third - first; diff > 1e-6 || diff < -1e-6 {
		t.Errorf("after ZeroGrad the gradient was %v, want %v", third, first)
	}
}

// TestDropoutIsIdentityInEval checks that eval mode leaves activations untouched,
// so that inverted dropout needs no rescaling at inference.
func TestDropoutIsIdentityInEval(t *testing.T) {
	x := param(1, 8, 8)
	tp := NewEvalTape()
	y := tp.Dropout(x, 0.5, rng.New(1))
	for i := range x.Val.Data {
		if y.Val.Data[i] != x.Val.Data[i] {
			t.Fatalf("eval-mode dropout changed element %d (%v -> %v)", i, x.Val.Data[i], y.Val.Data[i])
		}
	}
}

// TestDropoutPreservesExpectation checks the 1/(1-p) rescaling: the mean absolute
// activation should be roughly unchanged, which is what makes eval mode a no-op.
func TestDropoutPreservesExpectation(t *testing.T) {
	x := Leaf(randTensor(1, 200, 200), true)
	tp := NewTape() // training mode
	y := tp.Dropout(x, 0.5, rng.New(7))

	absMean := func(t *tensor.Tensor) float64 {
		var s float64
		for _, v := range t.Data {
			if v < 0 {
				s -= float64(v)
			} else {
				s += float64(v)
			}
		}
		return s / float64(t.Len())
	}
	in, out := absMean(x.Val), absMean(y.Val)
	if ratio := out / in; ratio < 0.9 || ratio > 1.1 {
		t.Errorf("dropout changed mean magnitude by %.3fx, want ~1.0; the 1/(1-p) rescaling is wrong", ratio)
	}

	zeros := 0
	for _, v := range y.Val.Data {
		if v == 0 {
			zeros++
		}
	}
	if frac := float64(zeros) / float64(y.Val.Len()); frac < 0.45 || frac > 0.55 {
		t.Errorf("dropped %.1f%% of activations, want ~50%%", frac*100)
	}
}

func TestDropoutGradients(t *testing.T) {
	// Gradcheck in eval mode, where dropout is deterministic. Checking it in
	// training mode is impossible by construction: the forward pass would draw a
	// different mask on each of the many evaluations, so the finite differences
	// would measure noise rather than a derivative.
	x := param(1, 6, 6)
	proj := RandomProjection(2, 6, 6)
	check(t, "Dropout/eval", []GradCheckParam{{"x", x}},
		func(tp *Tape) *Node { return tp.Project(tp.Dropout(x, 0.5, rng.New(1)), proj) },
		GradCheckOpts{})
}

// TestUniformLossMatchesRandomLogits verifies the sanity-check constant: a model
// producing all-equal logits must have loss exactly ln(vocab).
func TestUniformLossMatchesRandomLogits(t *testing.T) {
	const rows, vocab = 8, 50
	logits := tensor.New(rows, vocab) // all zeros: a uniform distribution
	targets := make([]int, rows)
	for i := range targets {
		targets[i] = i % vocab
	}
	got, scored := CrossEntropyStats(logits, targets)
	if scored != rows {
		t.Errorf("scored %d rows, want %d", scored, rows)
	}
	want := UniformLoss(vocab)
	if diff := got - want; diff > 1e-5 || diff < -1e-5 {
		t.Errorf("uniform logits gave loss %v, want ln(%d) = %v", got, vocab, want)
	}
}

func TestCrossEntropyStatsIgnoresMaskedRows(t *testing.T) {
	const rows, vocab = 4, 10
	logits := tensor.New(rows, vocab)
	targets := []int{1, IgnoreIndex, 2, IgnoreIndex}
	_, scored := CrossEntropyStats(logits, targets)
	if scored != 2 {
		t.Errorf("scored %d positions, want 2", scored)
	}
}

func TestCrossEntropyAllMaskedPanics(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Error("expected panic when every target is IgnoreIndex")
		}
	}()
	logits := param(1, 3, 4)
	tp := NewEvalTape()
	tp.CrossEntropy(logits, []int{IgnoreIndex, IgnoreIndex, IgnoreIndex})
}

func TestTapeGraphDump(t *testing.T) {
	x := param(1, 2, 3)
	w := param(2, 3, 3)
	tp := NewEvalTape()
	tp.Project(tp.GELU(tp.MatMul(x, w, 0)), RandomProjection(3, 2, 3))
	dump := tp.Graph()
	for _, want := range []string{"matmul", "gelu", "project"} {
		if !contains(dump, want) {
			t.Errorf("graph dump missing %q:\n%s", want, dump)
		}
	}
}

func contains(s, sub string) bool {
	return len(s) >= len(sub) && (len(sub) == 0 || indexOf(s, sub) >= 0)
}

func indexOf(s, sub string) int {
	for i := 0; i+len(sub) <= len(s); i++ {
		if s[i:i+len(sub)] == sub {
			return i
		}
	}
	return -1
}

var _ = fmt.Sprintf
