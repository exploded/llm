// Package rng provides a small, fast, fully deterministic pseudo-random number
// generator.
//
// We do not use math/rand. Two reasons: we want the exact bit-for-bit sequence
// to be stable across Go versions (math/rand's global source and algorithm are
// not contractually frozen, and math/rand/v2 differs again), and we want cheap
// per-goroutine generators with no locking. Reproducibility is a hard
// requirement here — "same seed produces the same loss curve" is one of our
// correctness gates, and it is worthless if the RNG can drift underneath us.
//
// The generator is xoshiro256** by Blackman and Vigna: 256 bits of state, four
// xors and two rotates per draw, and it passes BigCrush. Seeding runs the seed
// through splitmix64 so that even a poor seed such as 1 produces well-mixed
// initial state.
package rng

import (
	"math"
	"math/bits"
)

// R is a xoshiro256** generator. It is NOT safe for concurrent use; give each
// goroutine its own via Split.
type R struct {
	s [4]uint64

	// Box-Muller produces two normal deviates per pair of uniforms, so we keep
	// the spare rather than throwing half the work away.
	haveSpare bool
	spare     float64
}

// splitmix64 is used only for seeding. It is a full-period generator over 2^64
// with good avalanche, which is what lets us expand a single small seed into
// four well-distributed state words.
type splitmix64 uint64

func (x *splitmix64) next() uint64 {
	*x += 0x9e3779b97f4a7c15
	z := uint64(*x)
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}

// New returns a generator seeded deterministically from seed.
func New(seed uint64) *R {
	sm := splitmix64(seed)
	r := &R{}
	for i := range r.s {
		r.s[i] = sm.next()
	}
	// xoshiro requires at least one non-zero state word. splitmix64 cannot
	// return four zeros in a row from any seed, but assert cheaply rather than
	// rely on that: an all-zero state would silently produce only zeros
	// forever, which is the sort of bug that looks like a broken model.
	if r.s[0]|r.s[1]|r.s[2]|r.s[3] == 0 {
		r.s[0] = 0x9e3779b97f4a7c15
	}
	return r
}

// Split returns a new independent generator derived from r. Use this to hand
// each worker goroutine its own stream while keeping the whole run
// reproducible — sharing one *R across goroutines would both race and destroy
// determinism, since the interleaving of draws would vary run to run.
func (r *R) Split() *R {
	return New(r.Uint64() ^ 0x2545f4914f6cdd1d)
}

// Uint64 returns the next 64 random bits.
func (r *R) Uint64() uint64 {
	result := bits.RotateLeft64(r.s[1]*5, 7) * 9
	t := r.s[1] << 17
	r.s[2] ^= r.s[0]
	r.s[3] ^= r.s[1]
	r.s[1] ^= r.s[2]
	r.s[0] ^= r.s[3]
	r.s[2] ^= t
	r.s[3] = bits.RotateLeft64(r.s[3], 45)
	return result
}

// Float64 returns a uniform value in [0, 1).
//
// We take the top 53 bits, which is exactly float64's significand width. The
// obvious alternative — dividing by 2^64 — is subtly wrong: it can round up to
// 1.0, and callers that feed the result into a log (as rejection sampling and
// Box-Muller do) then produce Inf.
func (r *R) Float64() float64 {
	return float64(r.Uint64()>>11) * (1.0 / (1 << 53))
}

// Float32 returns a uniform value in [0, 1), using the top 24 bits to match
// float32's significand width.
func (r *R) Float32() float32 {
	return float32(r.Uint64()>>40) * (1.0 / (1 << 24))
}

// Uint64n returns a uniform value in [0, n) without modulo bias.
//
// The naive Uint64()%n is biased whenever n does not divide 2^64: the low
// residues occur once more often than the high ones. For weight init the bias
// is irrelevant, but for shuffling training data across many epochs it is a
// real, if small, systematic distortion — so we reject the unfair tail. This is
// Lemire's method: the rejection branch is taken with probability under n/2^64,
// i.e. essentially never for our n.
func (r *R) Uint64n(n uint64) uint64 {
	if n == 0 {
		panic("rng: Uint64n with n == 0")
	}
	if n&(n-1) == 0 { // power of two: masking is already unbiased
		return r.Uint64() & (n - 1)
	}
	hi, lo := bits.Mul64(r.Uint64(), n)
	if lo < n {
		// Rejection threshold, (2^64 - n) mod n. Unary minus on an unsigned
		// value is defined in Go as wrapping, so -n is exactly 2^64 - n.
		thresh := -n % n
		for lo < thresh {
			hi, lo = bits.Mul64(r.Uint64(), n)
		}
	}
	return hi
}

// Intn returns a uniform value in [0, n).
func (r *R) Intn(n int) int {
	if n <= 0 {
		panic("rng: Intn with n <= 0")
	}
	return int(r.Uint64n(uint64(n)))
}

// NormFloat64 returns a standard normal deviate (mean 0, stddev 1).
//
// This is the polar (Marsaglia) form of Box-Muller: sample points in the unit
// square, reject those outside the unit circle, then transform. We prefer it
// over the trigonometric form because it needs no sin/cos, and over Ziggurat
// because Ziggurat's tables would have to be generated and verified for a gain
// we do not need — weight init happens once per run.
func (r *R) NormFloat64() float64 {
	if r.haveSpare {
		r.haveSpare = false
		return r.spare
	}
	var u, v, s float64
	for {
		u = 2*r.Float64() - 1
		v = 2*r.Float64() - 1
		s = u*u + v*v
		// s == 0 would divide by zero below; s >= 1 is outside the unit circle.
		if s < 1 && s != 0 {
			break
		}
	}
	mul := math.Sqrt(-2 * math.Log(s) / s)
	r.spare = v * mul
	r.haveSpare = true
	return u * mul
}

// NormFloat32 returns a standard normal deviate as a float32.
func (r *R) NormFloat32() float32 { return float32(r.NormFloat64()) }

// Normal fills dst with normal deviates scaled to the given standard
// deviation. This is the hot path for weight initialisation.
func (r *R) Normal(dst []float32, stddev float32) {
	for i := range dst {
		dst[i] = r.NormFloat32() * stddev
	}
}

// Uniform fills dst with uniform values in [lo, hi).
func (r *R) Uniform(dst []float32, lo, hi float32) {
	span := hi - lo
	for i := range dst {
		dst[i] = lo + r.Float32()*span
	}
}

// Perm returns a random permutation of [0, n), used to shuffle the order in
// which training examples are visited.
func (r *R) Perm(n int) []int {
	p := make([]int, n)
	for i := range p {
		p[i] = i
	}
	r.Shuffle(p)
	return p
}

// Shuffle permutes p in place using an unbiased Fisher-Yates.
func (r *R) Shuffle(p []int) {
	// Iterating downward and swapping with an index in [0, i] is the correct
	// form. The common "swap with any index in [0, n)" variant is biased: it
	// can produce n^n equally likely outcomes, which does not divide n!.
	for i := len(p) - 1; i > 0; i-- {
		j := r.Intn(i + 1)
		p[i], p[j] = p[j], p[i]
	}
}
