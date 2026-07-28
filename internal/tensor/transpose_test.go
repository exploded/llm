package tensor

import (
	"testing"

	"github.com/exploded/llm/internal/rng"
)

// refSwapAxes is an obviously-correct reference using explicit nested index
// arithmetic, against which the optimised implementation is checked.
func refSwapAxes(x *Tensor, i, j int) *Tensor {
	shape := append([]int(nil), x.Shape...)
	shape[i], shape[j] = shape[j], shape[i]
	out := New(shape...)

	srcStride := strides(x.Shape)
	dstStride := strides(shape)
	rank := len(shape)
	idx := make([]int, rank)

	for flat := 0; flat < out.Len(); flat++ {
		// Decompose the destination flat index.
		rem := flat
		for d := 0; d < rank; d++ {
			idx[d] = rem / dstStride[d]
			rem %= dstStride[d]
		}
		// Destination axis d came from source axis (i<->j swapped).
		src := 0
		for d := 0; d < rank; d++ {
			sd := d
			if d == i {
				sd = j
			} else if d == j {
				sd = i
			}
			src += idx[d] * srcStride[sd]
		}
		out.Data[flat] = x.Data[src]
	}
	return out
}

func TestSwapAxes2D(t *testing.T) {
	x := FromSlice([]float32{
		1, 2, 3,
		4, 5, 6,
	}, 2, 3)
	y := SwapAxes(x, 0, 1)
	if y.Shape[0] != 3 || y.Shape[1] != 2 {
		t.Fatalf("shape %v, want [3 2]", y.Shape)
	}
	want := []float32{1, 4, 2, 5, 3, 6}
	for i, w := range want {
		if y.Data[i] != w {
			t.Errorf("Data[%d] = %v, want %v", i, y.Data[i], w)
		}
	}
}

// TestSwapAxesAgainstReference covers the shapes and axis pairs that attention
// actually uses, plus enough others to catch generic index bugs.
func TestSwapAxesAgainstReference(t *testing.T) {
	r := rng.New(1)
	cases := []struct {
		shape []int
		i, j  int
	}{
		{[]int{2, 3}, 0, 1},
		{[]int{4, 1}, 0, 1},
		{[]int{2, 3, 4}, 0, 1},
		{[]int{2, 3, 4}, 1, 2},
		{[]int{2, 3, 4}, 0, 2},
		// The attention reshuffle: [batch, seq, heads, dim] -> [batch, heads, seq, dim].
		{[]int{2, 5, 4, 3}, 1, 2},
		{[]int{3, 7, 2, 5}, 1, 2},
		{[]int{2, 3, 4, 5}, 0, 3},
		{[]int{2, 3, 4, 5}, 2, 3},
		{[]int{1, 1, 1, 6}, 1, 2},
		{[]int{7, 11, 5}, 0, 2},
	}
	for _, tc := range cases {
		n := 1
		for _, d := range tc.shape {
			n *= d
		}
		x := FromSlice(randSlice(r, n), tc.shape...)
		got := SwapAxes(x, tc.i, tc.j)
		want := refSwapAxes(x, tc.i, tc.j)
		if !got.SameShape(want) {
			t.Errorf("shape %v swap(%d,%d): got shape %v, want %v", tc.shape, tc.i, tc.j, got.Shape, want.Shape)
			continue
		}
		for idx := range want.Data {
			if got.Data[idx] != want.Data[idx] {
				t.Errorf("shape %v swap(%d,%d): element %d = %v, want %v",
					tc.shape, tc.i, tc.j, idx, got.Data[idx], want.Data[idx])
				break
			}
		}
	}
}

// TestSwapAxesIsInvolution checks that swapping the same pair twice returns the
// original, which is a strong end-to-end property.
func TestSwapAxesIsInvolution(t *testing.T) {
	r := rng.New(2)
	x := FromSlice(randSlice(r, 2*5*4*3), 2, 5, 4, 3)
	back := SwapAxes(SwapAxes(x, 1, 2), 1, 2)
	if !back.SameShape(x) {
		t.Fatalf("double swap gave shape %v, want %v", back.Shape, x.Shape)
	}
	for i := range x.Data {
		if back.Data[i] != x.Data[i] {
			t.Fatalf("double swap changed element %d: %v vs %v", i, back.Data[i], x.Data[i])
		}
	}
}

// TestSwapAxesPreservesHeadContiguity checks the property attention relies on:
// after the swap, each head's [seq, dim] block is contiguous in memory.
func TestSwapAxesPreservesHeadContiguity(t *testing.T) {
	const batch, seq, heads, dim = 2, 4, 3, 2
	// Fill with a value encoding its own position so we can verify placement.
	x := New(batch, seq, heads, dim)
	for b := 0; b < batch; b++ {
		for s := 0; s < seq; s++ {
			for h := 0; h < heads; h++ {
				for d := 0; d < dim; d++ {
					x.Set(float32(b*1000+s*100+h*10+d), b, s, h, d)
				}
			}
		}
	}
	y := SwapAxes(x, 1, 2) // -> [batch, heads, seq, dim]

	for b := 0; b < batch; b++ {
		for h := 0; h < heads; h++ {
			// This head's block must be seq*dim contiguous elements.
			base := (b*heads + h) * seq * dim
			for s := 0; s < seq; s++ {
				for d := 0; d < dim; d++ {
					want := float32(b*1000 + s*100 + h*10 + d)
					got := y.Data[base+s*dim+d]
					if got != want {
						t.Fatalf("b=%d h=%d s=%d d=%d: got %v, want %v", b, h, s, d, got, want)
					}
				}
			}
		}
	}
}

func TestSwapAxesSameAxis(t *testing.T) {
	r := rng.New(3)
	x := FromSlice(randSlice(r, 24), 2, 3, 4)
	y := SwapAxes(x, 1, 1)
	for i := range x.Data {
		if y.Data[i] != x.Data[i] {
			t.Fatalf("swapping an axis with itself changed element %d", i)
		}
	}
}

func TestSwapAxesNegativeIndices(t *testing.T) {
	r := rng.New(4)
	x := FromSlice(randSlice(r, 2*3*4), 2, 3, 4)
	a := SwapAxes(x, -2, -1)
	b := SwapAxes(x, 1, 2)
	if !a.SameShape(b) {
		t.Fatalf("negative axes gave shape %v, positive gave %v", a.Shape, b.Shape)
	}
	for i := range a.Data {
		if a.Data[i] != b.Data[i] {
			t.Fatalf("negative and positive axis indexing disagree at %d", i)
		}
	}
}

func TestSwapAxesOutOfRangePanics(t *testing.T) {
	for _, axes := range [][2]int{{0, 3}, {5, 1}, {-4, 0}} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("axes %v: expected panic", axes)
				}
			}()
			SwapAxes(New(2, 3, 4), axes[0], axes[1])
		}()
	}
}

func TestSwapAxesWorkerCounts(t *testing.T) {
	saved := Workers
	defer func() { Workers = saved }()

	r := rng.New(5)
	x := FromSlice(randSlice(r, 3*7*5*4), 3, 7, 5, 4)
	want := refSwapAxes(x, 1, 2)
	for _, w := range []int{1, 2, 3, 16, 128} {
		Workers = w
		got := SwapAxes(x, 1, 2)
		for i := range want.Data {
			if got.Data[i] != want.Data[i] {
				t.Fatalf("workers=%d: element %d differs", w, i)
			}
		}
	}
}

func TestEmbedGathersRows(t *testing.T) {
	table := FromSlice([]float32{
		0, 0,
		1, 10,
		2, 20,
	}, 3, 2)
	dst := New(4, 2)
	Embed(dst, table, []int{2, 0, 1, 2})
	want := []float32{2, 20, 0, 0, 1, 10, 2, 20}
	for i, w := range want {
		if dst.Data[i] != w {
			t.Errorf("Data[%d] = %v, want %v", i, dst.Data[i], w)
		}
	}
}

// TestEmbedBackwardAccumulatesDuplicates is the important embedding test.
//
// Repeated token ids must have their gradients summed, not overwritten. Common
// tokens repeat constantly in real batches, so a scatter that assigned instead of
// accumulating would systematically under-train exactly the most frequent tokens.
func TestEmbedBackwardAccumulatesDuplicates(t *testing.T) {
	dTable := New(3, 2)
	dOut := FromSlice([]float32{
		1, 1,
		2, 2,
		3, 3,
		4, 4,
	}, 4, 2)
	// Token 1 appears three times, token 0 once, token 2 never.
	EmbedBackward(dTable, dOut, []int{1, 1, 0, 1})

	// Row 1 must be 1+2+4 = 7.
	if dTable.At(1, 0) != 7 || dTable.At(1, 1) != 7 {
		t.Errorf("row 1 = [%v %v], want [7 7]; duplicate ids are not accumulating",
			dTable.At(1, 0), dTable.At(1, 1))
	}
	if dTable.At(0, 0) != 3 {
		t.Errorf("row 0 = %v, want 3", dTable.At(0, 0))
	}
	if dTable.At(2, 0) != 0 {
		t.Errorf("row 2 = %v, want 0 (token never used)", dTable.At(2, 0))
	}
}

func TestEmbedOutOfRangePanics(t *testing.T) {
	for _, ids := range [][]int{{3}, {-1}} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("ids %v: expected panic", ids)
				}
			}()
			Embed(New(1, 2), New(3, 2), ids)
		}()
	}
}

// TestAddPositionalSharesAcrossBatch verifies the positional encoding broadcasts
// over the batch: every sequence's position s gets the same vector.
func TestAddPositionalSharesAcrossBatch(t *testing.T) {
	const batch, seq, dim = 3, 2, 2
	x := New(batch*seq, dim)
	table := FromSlice([]float32{
		1, 2, // position 0
		3, 4, // position 1
	}, 2, dim)
	AddPositional(x, table, batch, seq)
	for b := 0; b < batch; b++ {
		if got := x.Row(b*seq + 0); got[0] != 1 || got[1] != 2 {
			t.Errorf("batch %d position 0 = %v, want [1 2]", b, got)
		}
		if got := x.Row(b*seq + 1); got[0] != 3 || got[1] != 4 {
			t.Errorf("batch %d position 1 = %v, want [3 4]", b, got)
		}
	}
}

// TestAddPositionalBackwardSumsBatch checks each position's gradient sums over
// the batch, since the same vector was used by every sequence.
func TestAddPositionalBackwardSumsBatch(t *testing.T) {
	const batch, seq, dim = 4, 2, 2
	dOut := New(batch*seq, dim)
	dOut.Fill(1)
	dTable := New(seq, dim)
	AddPositionalBackward(dTable, dOut, batch, seq)
	for s := 0; s < seq; s++ {
		for d := 0; d < dim; d++ {
			if got := dTable.At(s, d); got != float32(batch) {
				t.Errorf("position %d dim %d = %v, want %v (sum over batch)", s, d, got, batch)
			}
		}
	}
}

// TestAddPositionalRejectsTooLongSequence checks the context-window guard fires
// with a comprehensible message rather than reading past the table.
func TestAddPositionalRejectsTooLongSequence(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Error("expected panic when the sequence exceeds the positional table")
		}
	}()
	AddPositional(New(10, 2), New(4, 2), 1, 10)
}
