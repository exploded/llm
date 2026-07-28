package tensor

import (
	"fmt"
	"math"
	"testing"

	"github.com/exploded/llm/internal/rng"
)

// refMatMul is an independent, deliberately naive reference. It accumulates in
// float64, which makes it the most numerically accurate of all our
// implementations, so it is the thing everything else is measured against.
//
// It is written to be obviously correct rather than fast. Do not optimise it —
// its only job is to be trustworthy.
func refMatMul(m, n, k int, a, b []float32) []float32 {
	c := make([]float32, m*n)
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			var s float64
			for p := 0; p < k; p++ {
				s += float64(a[i*k+p]) * float64(b[p*n+j])
			}
			c[i*n+j] = float32(s)
		}
	}
	return c
}

// closeEnough compares float32 results with a combined absolute and relative
// tolerance.
//
// An exact comparison would be wrong to demand: the implementations sum in
// different orders, and float32 addition is not associative, so they legitimately
// differ in the last bits. The error grows roughly as sqrt(k) * eps, so for our
// sizes a relative tolerance of 1e-4 is generous but still tight enough to catch
// any real indexing bug — those produce errors of order 1, not 1e-6.
func closeEnough(t *testing.T, name string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: length %d, want %d", name, len(got), len(want))
	}
	const relTol, absTol = 1e-4, 1e-5
	worst, worstIdx := 0.0, -1
	for i := range got {
		g, w := float64(got[i]), float64(want[i])
		diff := math.Abs(g - w)
		if diff <= absTol {
			continue
		}
		rel := diff / math.Max(math.Abs(w), 1e-30)
		if rel > worst {
			worst, worstIdx = rel, i
		}
	}
	if worstIdx >= 0 && worst > relTol {
		t.Errorf("%s: worst relative error %.3g at index %d (got %v, want %v)",
			name, worst, worstIdx, got[worstIdx], want[worstIdx])
	}
}

func randSlice(r *rng.R, n int) []float32 {
	s := make([]float32, n)
	r.Normal(s, 1)
	return s
}

// ladderRungs is every implementation of plain C = A@B. Keeping them in a table
// means a new rung is automatically covered by every test below.
var ladderRungs = []struct {
	name string
	fn   func(m, n, k int, a, b, c []float32)
}{
	{"naive", MatMulNaive},
	{"reordered", MatMulReordered},
	{"tiled", MatMulTiled},
	{"parallel", MatMulParallel},
	{"blocked", MatMulBlocked},
}

// testShapes deliberately includes awkward sizes.
//
// The dangerous cases are not the round ones. Sizes that are not multiples of
// the 4-row blocking or the 64-wide tiling exercise the remainder paths, which
// is where off-by-one errors live. 1-sized and prime dimensions catch degenerate
// loop bounds. A round-numbers-only test suite would pass on genuinely broken
// remainder handling.
var testShapes = []struct{ m, n, k int }{
	{1, 1, 1},
	{1, 1, 64},
	{1, 32, 1},
	{3, 5, 7},   // all prime, all below the blocking width
	{4, 4, 4},   // exactly one block
	{5, 5, 5},   // one block plus a remainder of one
	{7, 13, 11}, // remainders everywhere
	{8, 8, 8},
	{16, 64, 32},
	{64, 64, 64}, // exactly one tile
	{65, 67, 63}, // one tile plus remainders, k below a tile
	{67, 1, 129}, // single output column
	{128, 96, 80},
	{130, 130, 130},
}

// TestLadderAgreesWithReference is the core correctness test for M1: every rung
// must compute the same thing, at every awkward shape.
func TestLadderAgreesWithReference(t *testing.T) {
	r := rng.New(1)
	for _, s := range testShapes {
		a := randSlice(r, s.m*s.k)
		b := randSlice(r, s.k*s.n)
		want := refMatMul(s.m, s.n, s.k, a, b)
		for _, rung := range ladderRungs {
			// Prefill with a sentinel so a kernel that fails to write some
			// output is caught, rather than passing because the buffer happened
			// to be zero where the answer was zero.
			c := make([]float32, s.m*s.n)
			for i := range c {
				c[i] = -12345
			}
			rung.fn(s.m, s.n, s.k, a, b, c)
			closeEnough(t, fmt.Sprintf("%s %dx%dx%d", rung.name, s.m, s.n, s.k), c, want)
		}
	}
}

// TestLadderIsIdempotent checks the rungs fully overwrite C rather than
// accumulating into it. Running twice must give the same answer; a kernel that
// forgot to zero C would double.
func TestLadderIsIdempotent(t *testing.T) {
	r := rng.New(2)
	const m, n, k = 37, 41, 29
	a, b := randSlice(r, m*k), randSlice(r, k*n)
	want := refMatMul(m, n, k, a, b)
	for _, rung := range ladderRungs {
		c := make([]float32, m*n)
		rung.fn(m, n, k, a, b, c)
		rung.fn(m, n, k, a, b, c)
		closeEnough(t, rung.name+" run twice", c, want)
	}
}

// TestLadderWorkerCounts verifies the parallel rungs are correct regardless of
// how the work is divided — including the single-worker path, and a worker count
// that does not divide the row count evenly.
func TestLadderWorkerCounts(t *testing.T) {
	saved := Workers
	defer func() { Workers = saved }()

	r := rng.New(3)
	const m, n, k = 100, 48, 33
	a, b := randSlice(r, m*k), randSlice(r, k*n)
	want := refMatMul(m, n, k, a, b)

	for _, w := range []int{1, 2, 3, 7, 16, 64, 256} {
		Workers = w
		for _, rung := range ladderRungs {
			c := make([]float32, m*n)
			rung.fn(m, n, k, a, b, c)
			closeEnough(t, fmt.Sprintf("%s workers=%d", rung.name, w), c, want)
		}
	}
}

// transpose returns the transpose of an r-by-c row-major matrix, used to build
// expected values for the transposed kernels from the plain reference.
func transpose(rows, cols int, x []float32) []float32 {
	out := make([]float32, len(x))
	for i := 0; i < rows; i++ {
		for j := 0; j < cols; j++ {
			out[j*rows+i] = x[i*cols+j]
		}
	}
	return out
}

// TestMatMulFlags checks all four transposition cases of the production kernel.
//
// The approach is to compute the expected result with the plain reference on
// explicitly transposed inputs, then confirm the fused kernel gets the same
// answer without materialising those transposes. That is precisely the property
// we care about: fusing transposition must not change the result.
func TestMatMulFlags(t *testing.T) {
	r := rng.New(4)
	for _, s := range testShapes {
		aPlain := randSlice(r, s.m*s.k) // [m,k]
		bPlain := randSlice(r, s.k*s.n) // [k,n]
		want := refMatMul(s.m, s.n, s.k, aPlain, bPlain)

		cases := []struct {
			name  string
			flags MatMulFlags
			a     *Tensor
			b     *Tensor
		}{
			{
				"NN", 0,
				FromSlice(append([]float32(nil), aPlain...), s.m, s.k),
				FromSlice(append([]float32(nil), bPlain...), s.k, s.n),
			},
			{
				// b stored as [n,k], read transposed.
				"NT", TransB,
				FromSlice(append([]float32(nil), aPlain...), s.m, s.k),
				FromSlice(transpose(s.k, s.n, bPlain), s.n, s.k),
			},
			{
				// a stored as [k,m], read transposed.
				"TN", TransA,
				FromSlice(transpose(s.m, s.k, aPlain), s.k, s.m),
				FromSlice(append([]float32(nil), bPlain...), s.k, s.n),
			},
			{
				"TT", TransA | TransB,
				FromSlice(transpose(s.m, s.k, aPlain), s.k, s.m),
				FromSlice(transpose(s.k, s.n, bPlain), s.n, s.k),
			},
		}

		for _, tc := range cases {
			c := New(s.m, s.n)
			for i := range c.Data {
				c.Data[i] = -12345
			}
			MatMul(tc.a, tc.b, c, tc.flags)
			closeEnough(t, fmt.Sprintf("%s %dx%dx%d", tc.name, s.m, s.n, s.k), c.Data, want)
		}
	}
}

// TestMatMulAccumulate checks that the Accumulate flag adds to C rather than
// overwriting it, for every transposition case.
//
// This matters because accumulation is the norm in the backward pass: when a
// tensor feeds several consumers, their gradients must sum. A kernel that
// overwrote instead would silently keep only the last contribution, producing a
// model that trains but learns the wrong thing.
func TestMatMulAccumulate(t *testing.T) {
	r := rng.New(5)
	const m, n, k = 19, 23, 17
	aPlain := randSlice(r, m*k)
	bPlain := randSlice(r, k*n)
	prod := refMatMul(m, n, k, aPlain, bPlain)
	initial := randSlice(r, m*n)

	want := make([]float32, m*n)
	for i := range want {
		want[i] = initial[i] + prod[i]
	}

	variants := []struct {
		name  string
		flags MatMulFlags
		a, b  *Tensor
	}{
		{"NN", Accumulate,
			FromSlice(append([]float32(nil), aPlain...), m, k),
			FromSlice(append([]float32(nil), bPlain...), k, n)},
		{"NT", Accumulate | TransB,
			FromSlice(append([]float32(nil), aPlain...), m, k),
			FromSlice(transpose(k, n, bPlain), n, k)},
		{"TN", Accumulate | TransA,
			FromSlice(transpose(m, k, aPlain), k, m),
			FromSlice(append([]float32(nil), bPlain...), k, n)},
		{"TT", Accumulate | TransA | TransB,
			FromSlice(transpose(m, k, aPlain), k, m),
			FromSlice(transpose(k, n, bPlain), n, k)},
	}
	for _, v := range variants {
		c := FromSlice(append([]float32(nil), initial...), m, n)
		MatMul(v.a, v.b, c, v.flags)
		closeEnough(t, v.name+" accumulate", c.Data, want)
	}
}

// TestMatMulCollapsesLeadingDims checks that a 3D activation is handled as a 2D
// matrix of shape [product-of-leading, last], which is what lets one kernel
// serve both Linear layers and batched activations.
func TestMatMulCollapsesLeadingDims(t *testing.T) {
	r := rng.New(6)
	const batch, seq, in, out = 2, 5, 7, 11
	x := FromSlice(randSlice(r, batch*seq*in), batch, seq, in)
	w := FromSlice(randSlice(r, in*out), in, out)
	c := New(batch, seq, out)
	MatMul(x, w, c, 0)

	want := refMatMul(batch*seq, out, in, x.Data, w.Data)
	closeEnough(t, "3D collapsed", c.Data, want)
}

// TestMatMulShapeMismatchPanics confirms bad shapes fail loudly. A silent
// mismatch would produce plausible numbers and a model that just learns badly,
// which is far more expensive to find than a panic.
func TestMatMulShapeMismatchPanics(t *testing.T) {
	cases := []struct {
		name  string
		a, b  *Tensor
		c     *Tensor
		flags MatMulFlags
	}{
		{"inner mismatch", New(4, 5), New(6, 7), New(4, 7), 0},
		{"output rows", New(4, 5), New(5, 7), New(3, 7), 0},
		{"output cols", New(4, 5), New(5, 7), New(4, 8), 0},
		{"transB inner", New(4, 5), New(7, 6), New(4, 7), TransB},
	}
	for _, tc := range cases {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("%s: expected panic, got none", tc.name)
				}
			}()
			MatMul(tc.a, tc.b, tc.c, tc.flags)
		}()
	}
}

// ---------------------------------------------------------------------------
// Benchmarks: the ladder. Run with
//   go test -bench=Ladder -benchmem ./internal/tensor
// ---------------------------------------------------------------------------

// benchShapes span the range that actually matters for us.
//
// "toy" is the real shape of a Linear layer in the default model config
// (batch 32 x seq 128 rows, 128 features, 512-wide MLP). The larger square
// shapes are there to show how the ranking between rungs changes with size —
// tiling in particular does nothing at small sizes and matters at large ones.
var benchShapes = []struct {
	name    string
	m, n, k int
}{
	{"toy_4096x512x128", 4096, 512, 128},
	{"square_256", 256, 256, 256},
	{"square_512", 512, 512, 512},
}

func BenchmarkLadder(b *testing.B) {
	r := rng.New(7)
	for _, s := range benchShapes {
		a := randSlice(r, s.m*s.k)
		bm := randSlice(r, s.k*s.n)
		c := make([]float32, s.m*s.n)
		// 2 FLOPs per multiply-add.
		flops := 2 * float64(s.m) * float64(s.n) * float64(s.k)
		for _, rung := range ladderRungs {
			// The naive rung is thousands of times slower at the large shapes;
			// skip it there so the benchmark suite finishes in reasonable time.
			if rung.name == "naive" && s.m*s.n*s.k > 40_000_000 {
				continue
			}
			b.Run(s.name+"/"+rung.name, func(b *testing.B) {
				b.SetBytes(int64(4 * (s.m*s.k + s.k*s.n + s.m*s.n)))
				for i := 0; i < b.N; i++ {
					rung.fn(s.m, s.n, s.k, a, bm, c)
				}
				// Report throughput directly, so the output is comparable
				// across shapes rather than only within one.
				b.ReportMetric(flops*float64(b.N)/b.Elapsed().Seconds()/1e9, "GFLOP/s")
			})
		}
	}
}

// BenchmarkMatMulFlags measures the four transposition cases. The NT case
// should be fastest — both operands are contiguous in the reduction dimension,
// so it is a pure dot product with the accumulator in a register.
func BenchmarkMatMulFlags(b *testing.B) {
	r := rng.New(8)
	const m, n, k = 4096, 512, 128
	flops := 2 * float64(m) * float64(n) * float64(k)
	variants := []struct {
		name  string
		flags MatMulFlags
		a, b  *Tensor
	}{
		{"NN", 0, FromSlice(randSlice(r, m*k), m, k), FromSlice(randSlice(r, k*n), k, n)},
		{"NT", TransB, FromSlice(randSlice(r, m*k), m, k), FromSlice(randSlice(r, n*k), n, k)},
		{"TN", TransA, FromSlice(randSlice(r, k*m), k, m), FromSlice(randSlice(r, k*n), k, n)},
		{"TT", TransA | TransB, FromSlice(randSlice(r, k*m), k, m), FromSlice(randSlice(r, n*k), n, k)},
	}
	for _, v := range variants {
		c := New(m, n)
		b.Run(v.name, func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				MatMul(v.a, v.b, c, v.flags)
			}
			b.ReportMetric(flops*float64(b.N)/b.Elapsed().Seconds()/1e9, "GFLOP/s")
		})
	}
}

// BenchmarkMatMulScaling shows how throughput varies with core count, which is
// what reveals the memory-bandwidth ceiling: past a certain worker count the
// GFLOP/s stops improving because the cores are all waiting on the same bus.
func BenchmarkMatMulScaling(b *testing.B) {
	saved := Workers
	defer func() { Workers = saved }()

	r := rng.New(9)
	const m, n, k = 4096, 512, 128
	a, bm := randSlice(r, m*k), randSlice(r, k*n)
	c := make([]float32, m*n)
	flops := 2 * float64(m) * float64(n) * float64(k)

	for _, w := range []int{1, 2, 4, 8, 16} {
		b.Run(fmt.Sprintf("workers=%d", w), func(b *testing.B) {
			Workers = w
			for i := 0; i < b.N; i++ {
				MatMulBlocked(m, n, k, a, bm, c)
			}
			b.ReportMetric(flops*float64(b.N)/b.Elapsed().Seconds()/1e9, "GFLOP/s")
		})
	}
}
