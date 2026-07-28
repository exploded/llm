package tensor

import (
	"sync"
	"testing"
)

func TestNewAndShape(t *testing.T) {
	x := New(2, 3, 4)
	if x.Len() != 24 {
		t.Errorf("Len = %d, want 24", x.Len())
	}
	if x.Dims() != 3 {
		t.Errorf("Dims = %d, want 3", x.Dims())
	}
	if x.Rows() != 6 {
		t.Errorf("Rows = %d, want 6 (2*3)", x.Rows())
	}
	if x.Cols() != 4 {
		t.Errorf("Cols = %d, want 4", x.Cols())
	}
	for _, v := range x.Data {
		if v != 0 {
			t.Fatal("New must return a zeroed tensor")
		}
	}
}

// TestDimNegativeIndexing covers the "last dimension" idiom, which is how
// callers refer to the feature axis without knowing how many batch axes precede
// it.
func TestDimNegativeIndexing(t *testing.T) {
	x := New(2, 3, 4)
	if got := x.Dim(-1); got != 4 {
		t.Errorf("Dim(-1) = %d, want 4", got)
	}
	if got := x.Dim(-3); got != 2 {
		t.Errorf("Dim(-3) = %d, want 2", got)
	}
	if got := x.Dim(0); got != 2 {
		t.Errorf("Dim(0) = %d, want 2", got)
	}
}

// TestAtSetRowMajor verifies the index arithmetic against hand-computed
// offsets. Row-major means the last index varies fastest.
func TestAtSetRowMajor(t *testing.T) {
	x := New(2, 3)
	for i := 0; i < 2; i++ {
		for j := 0; j < 3; j++ {
			x.Set(float32(i*10+j), i, j)
		}
	}
	// Flat layout must be row 0 then row 1.
	want := []float32{0, 1, 2, 10, 11, 12}
	for i, w := range want {
		if x.Data[i] != w {
			t.Errorf("Data[%d] = %v, want %v (layout is not row-major)", i, x.Data[i], w)
		}
	}
	if got := x.At(1, 2); got != 12 {
		t.Errorf("At(1,2) = %v, want 12", got)
	}
}

func TestAtSet3D(t *testing.T) {
	x := New(2, 3, 4)
	x.Set(7, 1, 2, 3)
	// Offset should be 1*12 + 2*4 + 3 = 23, the final element.
	if x.Data[23] != 7 {
		t.Errorf("3D offset wrong: Data[23] = %v, want 7", x.Data[23])
	}
	if got := x.At(1, 2, 3); got != 7 {
		t.Errorf("At(1,2,3) = %v, want 7", got)
	}
}

func TestReshape(t *testing.T) {
	x := New(2, 6)
	y := x.Reshape(3, 4)
	if y.Rows() != 3 || y.Cols() != 4 {
		t.Errorf("reshaped to %v, want [3 4]", y.Shape)
	}
	if y.Len() != x.Len() {
		t.Error("reshape changed the element count")
	}
}

// TestReshapeSharesData documents the aliasing behaviour explicitly, since it is
// the sharp edge of a free reshape.
func TestReshapeSharesData(t *testing.T) {
	x := New(2, 6)
	y := x.Reshape(12)
	y.Data[5] = 42
	if x.Data[5] != 42 {
		t.Error("Reshape must share the backing array, not copy it")
	}
}

func TestReshapeInferredDimension(t *testing.T) {
	x := New(2, 3, 4)
	// The heads-splitting idiom: [batch*seq, features] -> [batch*seq, heads, dim].
	y := x.Reshape(6, -1)
	if y.Shape[0] != 6 || y.Shape[1] != 4 {
		t.Errorf("Reshape(6,-1) gave %v, want [6 4]", y.Shape)
	}
	z := x.Reshape(-1)
	if len(z.Shape) != 1 || z.Shape[0] != 24 {
		t.Errorf("Reshape(-1) gave %v, want [24]", z.Shape)
	}
}

func TestReshapePanics(t *testing.T) {
	cases := []struct {
		name  string
		shape []int
	}{
		{"element count mismatch", []int{5, 5}},
		{"two inferred dimensions", []int{-1, -1}},
		{"not divisible", []int{5, -1}},
	}
	for _, tc := range cases {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("%s: expected panic", tc.name)
				}
			}()
			New(2, 6).Reshape(tc.shape...)
		}()
	}
}

func TestCloneIsDeep(t *testing.T) {
	x := New(2, 3)
	x.Fill(1)
	y := x.Clone()
	y.Data[0] = 99
	y.Shape[0] = 99
	if x.Data[0] != 1 {
		t.Error("Clone shared the data array")
	}
	if x.Shape[0] != 2 {
		t.Error("Clone shared the shape slice")
	}
}

func TestRowAliases(t *testing.T) {
	x := New(3, 4)
	row := x.Row(1)
	if len(row) != 4 {
		t.Fatalf("Row length = %d, want 4", len(row))
	}
	row[0] = 5
	if x.Data[4] != 5 {
		t.Error("Row must alias the tensor's data")
	}
}

func TestSameShape(t *testing.T) {
	if !New(2, 3).SameShape(New(2, 3)) {
		t.Error("identical shapes reported as different")
	}
	if New(2, 3).SameShape(New(3, 2)) {
		t.Error("[2 3] and [3 2] must not be the same shape")
	}
	// Same element count, different rank: must still differ.
	if New(6).SameShape(New(2, 3)) {
		t.Error("[6] and [2 3] must not be the same shape")
	}
}

func TestZeroAndFill(t *testing.T) {
	x := New(4)
	x.Fill(3)
	for _, v := range x.Data {
		if v != 3 {
			t.Fatalf("Fill gave %v", x.Data)
		}
	}
	x.Zero()
	for _, v := range x.Data {
		if v != 0 {
			t.Fatalf("Zero gave %v", x.Data)
		}
	}
}

func TestFromSliceValidatesShape(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Error("expected panic when shape does not match slice length")
		}
	}()
	FromSlice([]float32{1, 2, 3}, 2, 2)
}

func TestOffsetBoundsPanic(t *testing.T) {
	cases := []struct {
		name string
		idx  []int
	}{
		{"index too large", []int{2, 0}},
		{"negative index", []int{-1, 0}},
		{"wrong number of indices", []int{1}},
	}
	for _, tc := range cases {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("%s: expected panic", tc.name)
				}
			}()
			New(2, 3).At(tc.idx...)
		}()
	}
}

// ---------------------------------------------------------------------------
// Parallel
// ---------------------------------------------------------------------------

// TestParallelPartitionsExactly is the critical property: the chunks handed to
// fn must cover [0, n) with no gaps and no overlaps.
//
// A gap means some elements are silently never computed — which in a kernel
// shows up as stale or zero values in part of the output. An overlap means two
// goroutines write the same element, which is both a data race and wrong. This
// test checks every worker count against every awkward size.
func TestParallelPartitionsExactly(t *testing.T) {
	saved := Workers
	defer func() { Workers = saved }()

	for _, n := range []int{1, 2, 3, 7, 100, 1023, 1024, 1025, 10007} {
		for _, w := range []int{1, 2, 3, 4, 16, 17, 1000} {
			Workers = w
			covered := make([]int, n)
			var mu sync.Mutex
			ParallelChunk(n, 1, func(lo, hi int) {
				mu.Lock()
				defer mu.Unlock()
				if lo < 0 || hi > n || lo > hi {
					t.Fatalf("n=%d w=%d: invalid range [%d,%d)", n, w, lo, hi)
				}
				for i := lo; i < hi; i++ {
					covered[i]++
				}
			})
			for i, c := range covered {
				if c != 1 {
					t.Fatalf("n=%d w=%d: index %d covered %d times, want exactly 1", n, w, i, c)
				}
			}
		}
	}
}

// TestParallelChunksAreContiguous verifies chunks are contiguous ranges rather
// than a stride pattern. Contiguity is what makes the kernels cache-friendly, so
// it is a load-bearing property, not an implementation detail.
func TestParallelChunksAreContiguous(t *testing.T) {
	saved := Workers
	defer func() { Workers = saved }()
	Workers = 4

	const n = 1000
	var mu sync.Mutex
	var ranges [][2]int
	ParallelChunk(n, 1, func(lo, hi int) {
		mu.Lock()
		ranges = append(ranges, [2]int{lo, hi})
		mu.Unlock()
	})
	// Sort by lo and check they abut.
	for i := range ranges {
		for j := i + 1; j < len(ranges); j++ {
			if ranges[j][0] < ranges[i][0] {
				ranges[i], ranges[j] = ranges[j], ranges[i]
			}
		}
	}
	if ranges[0][0] != 0 {
		t.Errorf("first chunk starts at %d, want 0", ranges[0][0])
	}
	for i := 1; i < len(ranges); i++ {
		if ranges[i][0] != ranges[i-1][1] {
			t.Errorf("chunk %d starts at %d but previous ended at %d; ranges are not contiguous",
				i, ranges[i][0], ranges[i-1][1])
		}
	}
	if last := ranges[len(ranges)-1][1]; last != n {
		t.Errorf("last chunk ends at %d, want %d", last, n)
	}
}

// TestParallelBalancesRemainder checks chunk sizes differ by at most one, so no
// single goroutine straggles with all the leftover work.
func TestParallelBalancesRemainder(t *testing.T) {
	saved := Workers
	defer func() { Workers = saved }()
	Workers = 4

	// 1003 = 4*250 + 3, so three chunks get 251 and one gets 250.
	const n = 1003
	var mu sync.Mutex
	var sizes []int
	ParallelChunk(n, 1, func(lo, hi int) {
		mu.Lock()
		sizes = append(sizes, hi-lo)
		mu.Unlock()
	})
	minSize, maxSize := sizes[0], sizes[0]
	for _, s := range sizes {
		minSize = min(minSize, s)
		maxSize = max(maxSize, s)
	}
	if maxSize-minSize > 1 {
		t.Errorf("chunk sizes range from %d to %d; remainder is not balanced (%v)", minSize, maxSize, sizes)
	}
}

func TestParallelZeroAndNegative(t *testing.T) {
	called := false
	Parallel(0, func(lo, hi int) { called = true })
	ParallelChunk(-5, 1, func(lo, hi int) { called = true })
	if called {
		t.Error("Parallel must not invoke fn for a non-positive range")
	}
}

// TestParallelRespectsMinChunk verifies the threshold actually suppresses
// parallelism for small ranges, which is what keeps the goroutine overhead from
// dominating on the small tensors a toy model is full of.
func TestParallelRespectsMinChunk(t *testing.T) {
	saved := Workers
	defer func() { Workers = saved }()
	Workers = 16

	var mu sync.Mutex
	count := 0
	// 100 units with a 512 minimum: well below the threshold, so this must run
	// as a single chunk.
	ParallelChunk(100, 512, func(lo, hi int) {
		mu.Lock()
		count++
		mu.Unlock()
	})
	if count != 1 {
		t.Errorf("got %d chunks for 100 units with minChunk 512, want 1", count)
	}
}

func TestParallelSerialCoversRange(t *testing.T) {
	got := [2]int{-1, -1}
	ParallelSerial(42, func(lo, hi int) { got = [2]int{lo, hi} })
	if got != [2]int{0, 42} {
		t.Errorf("ParallelSerial gave range %v, want [0 42]", got)
	}
}

func TestBackendName(t *testing.T) {
	if Default.Name() != "cpu" {
		t.Errorf("default backend is %q, want %q", Default.Name(), "cpu")
	}
}

func TestMatMulFlagsString(t *testing.T) {
	cases := map[MatMulFlags]string{
		0:                            "none",
		TransA:                       "TransA",
		TransB:                       "TransB",
		TransA | Accumulate:          "TransA|Accumulate",
		TransA | TransB | Accumulate: "TransA|TransB|Accumulate",
	}
	for f, want := range cases {
		if got := f.String(); got != want {
			t.Errorf("flags %d: got %q, want %q", f, got, want)
		}
	}
}
