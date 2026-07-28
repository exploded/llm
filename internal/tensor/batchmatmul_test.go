package tensor

import (
	"math"
	"testing"

	"github.com/exploded/llm/internal/rng"
)

// TestBatchMatMulPerBatch checks each batch item is multiplied independently,
// against a per-item reference.
func TestBatchMatMulPerBatch(t *testing.T) {
	r := rng.New(1)
	// Attention-like shape: [batch, heads, seq, dim].
	const batch, heads, m, k, n = 3, 4, 7, 5, 6
	a := FromSlice(randSlice(r, batch*heads*m*k), batch, heads, m, k)
	b := FromSlice(randSlice(r, batch*heads*k*n), batch, heads, k, n)
	c := New(batch, heads, m, n)
	BatchMatMul(a, b, c, 0)

	for i := 0; i < batch*heads; i++ {
		want := refMatMul(m, n, k, a.Data[i*m*k:(i+1)*m*k], b.Data[i*k*n:(i+1)*k*n])
		got := c.Data[i*m*n : (i+1)*m*n]
		closeEnough(t, "batch item", got, want)
	}
}

// TestBatchMatMulDoesNotCollapseBatch is the test that guards the actual hazard.
//
// The plain 2D matmul collapses all leading dimensions into rows, which is right
// for a Linear layer and catastrophically wrong for attention — it would mix
// information across heads. Because both interpretations produce a
// correctly-shaped result for some shapes, the mistake would not error; it would
// just quietly compute the wrong thing and still train. So we assert the two
// genuinely differ.
func TestBatchMatMulDoesNotCollapseBatch(t *testing.T) {
	r := rng.New(2)
	// Square per-item matrices so the collapsed interpretation is also valid,
	// which is exactly when the bug would go unnoticed.
	const batch, d = 4, 5
	a := FromSlice(randSlice(r, batch*d*d), batch, d, d)
	b := FromSlice(randSlice(r, batch*d*d), batch, d, d)

	batched := New(batch, d, d)
	BatchMatMul(a, b, batched, 0)

	// The collapsed 2D view: [batch*d, d] @ ... would not even have matching
	// inner dimensions here, so instead compare against multiplying the whole
	// stacked A by only the first B block, which is the shape of the mistake.
	collapsed := New(batch*d, d)
	MatMul(a.Reshape(batch*d, d), FromSlice(b.Data[:d*d], d, d), collapsed, 0)

	same := true
	for i := range batched.Data {
		if math.Abs(float64(batched.Data[i]-collapsed.Data[i])) > 1e-5 {
			same = false
			break
		}
	}
	if same {
		t.Error("batched and collapsed results are identical; this test cannot detect the batch-mixing bug")
	}
}

func TestBatchMatMulTransposed(t *testing.T) {
	r := rng.New(3)
	const batch, m, k, n = 2, 5, 4, 6
	aPlain := randSlice(r, batch*m*k)
	bPlain := randSlice(r, batch*k*n)

	a := FromSlice(append([]float32(nil), aPlain...), batch, m, k)
	// b transposed per item: [batch, n, k].
	bT := make([]float32, len(bPlain))
	for i := 0; i < batch; i++ {
		copy(bT[i*k*n:(i+1)*k*n], transpose(k, n, bPlain[i*k*n:(i+1)*k*n]))
	}
	bNT := FromSlice(bT, batch, n, k)

	c := New(batch, m, n)
	BatchMatMul(a, bNT, c, TransB)

	for i := 0; i < batch; i++ {
		want := refMatMul(m, n, k, aPlain[i*m*k:(i+1)*m*k], bPlain[i*k*n:(i+1)*k*n])
		closeEnough(t, "batch TransB", c.Data[i*m*n:(i+1)*m*n], want)
	}
}

// TestBatchMatMulAttentionShapes walks the exact sequence attention performs, to
// confirm the shapes compose: scores = Q@Kᵀ then out = P@V.
func TestBatchMatMulAttentionShapes(t *testing.T) {
	r := rng.New(4)
	const b, h, seq, dim = 2, 4, 9, 8
	q := FromSlice(randSlice(r, b*h*seq*dim), b, h, seq, dim)
	k := FromSlice(randSlice(r, b*h*seq*dim), b, h, seq, dim)
	v := FromSlice(randSlice(r, b*h*seq*dim), b, h, seq, dim)

	// Q @ Kᵀ -> [b, h, seq, seq]
	scores := New(b, h, seq, seq)
	BatchMatMul(q, k, scores, TransB)
	CausalMask(scores)
	Softmax(scores)

	// Every row must still be a distribution after masking.
	for i := 0; i < scores.Rows(); i++ {
		var sum float64
		for _, p := range scores.Row(i) {
			if math.IsNaN(float64(p)) {
				t.Fatalf("row %d contains NaN after causal mask + softmax", i)
			}
			sum += float64(p)
		}
		if math.Abs(sum-1) > 1e-5 {
			t.Fatalf("row %d sums to %v after mask+softmax, want 1", i, sum)
		}
	}

	// P @ V -> [b, h, seq, dim]
	out := New(b, h, seq, dim)
	BatchMatMul(scores, v, out, 0)
	if out.Dim(-1) != dim || out.Dim(-2) != seq {
		t.Errorf("attention output shape %v is wrong", out.Shape)
	}
}

func TestBatchMatMulShapeMismatchPanics(t *testing.T) {
	cases := []struct {
		name    string
		a, b, c *Tensor
	}{
		{"batch size differs", New(2, 3, 4), New(3, 4, 5), New(2, 3, 5)},
		{"batch rank differs", New(2, 3, 4), New(4, 5), New(2, 3, 5)},
		{"inner dimension", New(2, 3, 4), New(2, 5, 6), New(2, 3, 6)},
		{"output shape", New(2, 3, 4), New(2, 4, 5), New(2, 3, 6)},
	}
	for _, tc := range cases {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("%s: expected panic", tc.name)
				}
			}()
			BatchMatMul(tc.a, tc.b, tc.c, 0)
		}()
	}
}

// TestCausalMaskShape verifies the mask is strictly upper-triangular: the
// diagonal must survive, or softmax would face an all-masked row.
func TestCausalMaskShape(t *testing.T) {
	const T = 5
	x := New(1, T, T)
	x.Fill(1)
	CausalMask(x)
	for i := 0; i < T; i++ {
		for j := 0; j < T; j++ {
			v := float64(x.At(0, i, j))
			masked := math.IsInf(v, -1)
			if j > i && !masked {
				t.Errorf("position (%d,%d) is in the future but was not masked (%v)", i, j, v)
			}
			if j <= i && masked {
				t.Errorf("position (%d,%d) is in the past or present but was masked", i, j)
			}
		}
	}
}

// TestCausalMaskDiagonalAlwaysSurvives is the precondition that makes using
// -Inf safe. If any row were fully masked, its softmax would be 0/0 = NaN.
func TestCausalMaskDiagonalAlwaysSurvives(t *testing.T) {
	for _, T := range []int{1, 2, 8, 33} {
		x := New(1, T, T)
		x.Fill(1)
		CausalMask(x)
		Softmax(x)
		for i := 0; i < T; i++ {
			var sum float64
			for j := 0; j < T; j++ {
				v := float64(x.At(0, i, j))
				if math.IsNaN(v) {
					t.Fatalf("T=%d row %d: NaN after mask+softmax; a row was fully masked", T, i)
				}
				sum += v
			}
			if math.Abs(sum-1) > 1e-5 {
				t.Errorf("T=%d row %d sums to %v", T, i, sum)
			}
		}
		// Row 0 attends only to itself, so its first probability must be 1.
		if got := float64(x.At(0, 0, 0)); math.Abs(got-1) > 1e-6 {
			t.Errorf("T=%d: position 0 must attend fully to itself, got %v", T, got)
		}
	}
}

func TestCausalMaskBackwardZeroesFuture(t *testing.T) {
	const T = 6
	g := New(2, T, T)
	g.Fill(1)
	CausalMaskBackward(g)
	for b := 0; b < 2; b++ {
		for i := 0; i < T; i++ {
			for j := 0; j < T; j++ {
				got := g.At(b, i, j)
				if j > i && got != 0 {
					t.Errorf("batch %d (%d,%d): future gradient is %v, must be exactly 0", b, i, j, got)
				}
				if j <= i && got != 1 {
					t.Errorf("batch %d (%d,%d): past gradient was altered to %v", b, i, j, got)
				}
			}
		}
	}
}

func TestCausalMaskNonSquarePanics(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Error("expected panic for non-square trailing dimensions")
		}
	}()
	CausalMask(New(2, 3, 4))
}

func BenchmarkBatchMatMulAttention(b *testing.B) {
	r := rng.New(1)
	// batch 32, 4 heads, seq 128, head dim 32 — the default model config.
	const bs, h, seq, dim = 32, 4, 128, 32
	q := FromSlice(randSlice(r, bs*h*seq*dim), bs, h, seq, dim)
	k := FromSlice(randSlice(r, bs*h*seq*dim), bs, h, seq, dim)
	scores := New(bs, h, seq, seq)
	flops := 2 * float64(bs) * float64(h) * float64(seq) * float64(seq) * float64(dim)
	for i := 0; i < b.N; i++ {
		BatchMatMul(q, k, scores, TransB)
	}
	b.ReportMetric(flops*float64(b.N)/b.Elapsed().Seconds()/1e9, "GFLOP/s")
}
