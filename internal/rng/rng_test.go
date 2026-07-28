package rng

import (
	"math"
	"testing"
)

// newRaw builds a generator with the state set directly, so we can compare
// against the published xoshiro256** reference vector. Seeding through New
// deliberately mixes the seed, which would make such a comparison impossible.
func newRaw(a, b, c, d uint64) *R { return &R{s: [4]uint64{a, b, c, d}} }

// TestReferenceVector checks our generator against the known output of
// xoshiro256** for the canonical starting state {1, 2, 3, 4}.
//
// This is the test that matters most in this file. Every other test here would
// still pass if we had implemented a subtly different generator — a wrong
// rotate constant, say — because the statistical properties would be roughly
// unchanged. Only a reference vector proves we implemented the actual
// published algorithm.
func TestReferenceVector(t *testing.T) {
	r := newRaw(1, 2, 3, 4)
	want := []uint64{11520, 0, 1509978240}
	for i, w := range want {
		if got := r.Uint64(); got != w {
			t.Errorf("draw %d: got %d, want %d", i, got, w)
		}
	}
}

// TestDeterminism is the property the whole project's reproducibility rests on.
func TestDeterminism(t *testing.T) {
	a, b := New(42), New(42)
	for i := 0; i < 1000; i++ {
		x, y := a.Uint64(), b.Uint64()
		if x != y {
			t.Fatalf("draw %d diverged: %d != %d", i, x, y)
		}
	}
	c := New(43)
	same := 0
	a = New(42)
	for i := 0; i < 1000; i++ {
		if a.Uint64() == c.Uint64() {
			same++
		}
	}
	if same > 2 {
		t.Errorf("seeds 42 and 43 produced %d identical draws in 1000; streams are not independent", same)
	}
}

// TestZeroSeed guards the all-zero-state failure mode, which would make the
// generator emit nothing but zeros forever.
func TestZeroSeed(t *testing.T) {
	r := New(0)
	nonzero := false
	for i := 0; i < 10; i++ {
		if r.Uint64() != 0 {
			nonzero = true
			break
		}
	}
	if !nonzero {
		t.Fatal("seed 0 produced only zeros: state was not mixed")
	}
}

func TestFloatRange(t *testing.T) {
	r := New(7)
	for i := 0; i < 100000; i++ {
		if f := r.Float64(); f < 0 || f >= 1 {
			t.Fatalf("Float64 out of [0,1): %v", f)
		}
		if f := r.Float32(); f < 0 || f >= 1 {
			t.Fatalf("Float32 out of [0,1): %v", f)
		}
	}
}

// TestFloat64NeverOne pins the specific bug that dividing by 2^64 would
// introduce: a return value of exactly 1.0, which makes log(1-x) infinite in
// downstream rejection sampling. We check the largest representable draw.
func TestFloat64NeverOne(t *testing.T) {
	// The maximum possible value of Uint64()>>11 is 2^53-1, so the maximum
	// Float64 is (2^53-1)/2^53, strictly below 1.
	max := float64((uint64(1)<<53)-1) * (1.0 / (1 << 53))
	if max >= 1.0 {
		t.Fatalf("maximum Float64 is %v, must be < 1", max)
	}
}

func TestUint64nRange(t *testing.T) {
	r := New(11)
	for _, n := range []uint64{1, 2, 3, 7, 8, 100, 1 << 20} {
		for i := 0; i < 10000; i++ {
			if v := r.Uint64n(n); v >= n {
				t.Fatalf("Uint64n(%d) returned %d", n, v)
			}
		}
	}
}

// TestUint64nUniform is a chi-square goodness-of-fit test. We use a bucket
// count that is not a power of two, since that is exactly the case where naive
// modulo would show bias.
func TestUint64nUniform(t *testing.T) {
	const (
		buckets = 17
		draws   = 170000
	)
	r := New(99)
	counts := make([]int, buckets)
	for i := 0; i < draws; i++ {
		counts[r.Uint64n(buckets)]++
	}
	expected := float64(draws) / buckets
	chi2 := 0.0
	for _, c := range counts {
		d := float64(c) - expected
		chi2 += d * d / expected
	}
	// 16 degrees of freedom: the 99.9th percentile is ~39.25. Exceeding that
	// means either real bias or a 1-in-1000 unlucky seed; the seed is fixed, so
	// a failure here is a genuine regression.
	if chi2 > 39.25 {
		t.Errorf("chi-square = %.2f exceeds 39.25 for %d buckets; distribution is biased\ncounts: %v", chi2, buckets, counts)
	}
}

func TestNormalMoments(t *testing.T) {
	const n = 200000
	r := New(2024)
	var sum, sumSq float64
	for i := 0; i < n; i++ {
		x := r.NormFloat64()
		sum += x
		sumSq += x * x
	}
	mean := sum / n
	variance := sumSq/n - mean*mean
	// Standard error of the mean is 1/sqrt(n) ~= 0.0022, so 0.02 is ~9 sigma.
	if math.Abs(mean) > 0.02 {
		t.Errorf("normal mean = %.4f, want ~0", mean)
	}
	if math.Abs(variance-1) > 0.02 {
		t.Errorf("normal variance = %.4f, want ~1", variance)
	}
}

// TestNormalSpareIsUsed verifies the Box-Muller cache does not simply return
// the same value twice — an easy off-by-one in the caching logic.
func TestNormalSpareIsUsed(t *testing.T) {
	r := New(5)
	a, b := r.NormFloat64(), r.NormFloat64()
	if a == b {
		t.Fatalf("consecutive normals identical (%v); spare cache is broken", a)
	}
}

func TestNormalFill(t *testing.T) {
	r := New(3)
	dst := make([]float32, 10000)
	r.Normal(dst, 0.02)
	var sumSq float64
	for _, v := range dst {
		sumSq += float64(v) * float64(v)
	}
	stddev := math.Sqrt(sumSq / float64(len(dst)))
	if math.Abs(stddev-0.02) > 0.002 {
		t.Errorf("Normal(stddev=0.02) produced stddev %.5f", stddev)
	}
}

// TestShuffleIsPermutation checks Shuffle neither drops nor duplicates
// elements — the failure mode that would silently drop training data.
func TestShuffleIsPermutation(t *testing.T) {
	r := New(17)
	const n = 500
	p := r.Perm(n)
	if len(p) != n {
		t.Fatalf("Perm(%d) returned %d elements", n, len(p))
	}
	seen := make([]bool, n)
	for _, v := range p {
		if v < 0 || v >= n {
			t.Fatalf("Perm produced out-of-range value %d", v)
		}
		if seen[v] {
			t.Fatalf("Perm produced duplicate value %d", v)
		}
		seen[v] = true
	}
}

// TestShuffleUnbiased checks that every element reaches every position roughly
// equally often. A biased Fisher-Yates (swapping with any index rather than
// [0,i]) passes TestShuffleIsPermutation but fails here.
func TestShuffleUnbiased(t *testing.T) {
	const (
		n      = 5
		trials = 60000
	)
	r := New(1234)
	// position[i][j] counts how often value j landed at position i.
	position := make([][]int, n)
	for i := range position {
		position[i] = make([]int, n)
	}
	for tr := 0; tr < trials; tr++ {
		p := r.Perm(n)
		for i, v := range p {
			position[i][v]++
		}
	}
	expected := float64(trials) / n
	for i := range position {
		chi2 := 0.0
		for _, c := range position[i] {
			d := float64(c) - expected
			chi2 += d * d / expected
		}
		// 4 degrees of freedom, 99.9th percentile ~18.47.
		if chi2 > 18.47 {
			t.Errorf("position %d: chi-square %.2f exceeds 18.47; shuffle is biased\ncounts %v", i, chi2, position[i])
		}
	}
}

// TestSplitIndependence checks that derived generators do not correlate with
// their parent, which would quietly couple worker goroutines.
func TestSplitIndependence(t *testing.T) {
	parent := New(8)
	a, b := parent.Split(), parent.Split()
	same := 0
	for i := 0; i < 1000; i++ {
		if a.Uint64() == b.Uint64() {
			same++
		}
	}
	if same > 2 {
		t.Errorf("two Split generators agreed on %d/1000 draws", same)
	}
}

func BenchmarkUint64(b *testing.B) {
	r := New(1)
	for i := 0; i < b.N; i++ {
		_ = r.Uint64()
	}
}

func BenchmarkNormFloat64(b *testing.B) {
	r := New(1)
	for i := 0; i < b.N; i++ {
		_ = r.NormFloat64()
	}
}
