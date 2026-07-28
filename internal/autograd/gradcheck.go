package autograd

import (
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/exploded/llm/internal/rng"
	"github.com/exploded/llm/internal/tensor"
)

// Gradient checking by finite differences.
//
// This is the most valuable file in the project. Hand-derived backward passes do
// not fail loudly — a wrong gradient produces a model that trains, just worse,
// and the symptom (a loss curve that plateaus a bit too high) is
// indistinguishable from a bad learning rate, an unlucky initialisation, or a
// model that is simply too small. Without a gradient check, days disappear into
// tuning hyperparameters to compensate for a sign error.
//
// The method: for each parameter element in turn, nudge it by ±h, measure how the
// scalar loss actually changes, and compare that to what the analytic gradient
// claimed. Concretely,
//
//	numeric ≈ (L(x+h) − L(x−h)) / 2h
//
// Central differences rather than forward differences, because the leading error
// term is O(h²) rather than O(h) — for the same h that is roughly four orders of
// magnitude more accurate, at the cost of one extra forward pass.
//
// # Choosing h, and the hard precision floor
//
// There are two competing errors. Truncation error grows as h² and wants h small.
// Cancellation error grows as ε/h — subtracting two nearly-equal numbers destroys
// significant digits — and wants h large.
//
// Our forward pass runs in float32, where ε ≈ 1.2e-7. That imposes a floor which
// is worth stating precisely, because it is not a detail: a loss of magnitude L is
// only representable to about L·ε, so the measured difference L(x+h) − L(x−h)
// carries an absolute error of that order, and dividing by 2h gives a noise floor
// on the numeric gradient of
//
//	L·ε / 2h
//
// TestFloat32LossQuantisation measures this directly. For a loss of magnitude 0.83
// at h = 5e-3 it comes out at about 1e-5 — meaning **gradient components smaller
// than roughly 1e-5 cannot be resolved by finite differences at all**, no matter
// how correct the analytic gradient is. Push h small enough and the loss
// difference underflows to exactly zero, and the "numeric gradient" becomes 0.
//
// This is why the pass criterion below is an allclose test with a *computed*
// absolute floor rather than a pure relative tolerance. A pure relative tolerance
// reports a 100% error when the true gradient is 1e-7 and the measurement floor is
// 1e-5, which is not a bug, it is arithmetic.
//
// TestFiniteDifferenceNoiseScaling distinguishes the two cases empirically:
// cancellation noise scales as 1/h and so shrinks as h grows, while a genuine
// backward-pass bug is independent of h. Measured, the error falls 187x for a 500x
// increase in h — clean 1/h behaviour. Use that diagnostic when a check fails and
// it is unclear which you are looking at.
//
// A genuine gradient bug is wrong by a factor of 2, a sign, or a transposition —
// errors of order 1, not 1e-5 — so this criterion still separates the two cleanly.
// TestGradCheckDetectsABrokenGradient verifies that it does.

// float32Eps is the machine epsilon of float32, the source of the noise floor.
const float32Eps = 1.1920929e-7

// GradCheckOpts configures a gradient check.
//
// The pass criterion is the allclose form
//
//	|analytic − numeric| <= atol + RelTol·max(|analytic|, |numeric|)
//
// where atol is AbsTol plus the measurement noise floor
// NoiseSigma·L·ε/2h described in the package comment.
type GradCheckOpts struct {
	// H is the finite-difference step. Zero selects the default.
	H float32

	// RelTol is the relative tolerance for gradients large enough to resolve.
	// Zero selects the default.
	RelTol float64

	// AbsTol is an additional absolute tolerance, added to the computed noise
	// floor. Usually left at zero.
	AbsTol float64

	// NoiseSigma multiplies the theoretical noise floor L·ε/2h to give the
	// absolute tolerance. The theoretical floor assumes a single rounding; a real
	// forward pass rounds at every one of many operations and sums over hundreds
	// of terms, so the practical floor is larger. Zero selects the default.
	NoiseSigma float64

	// MaxElems caps how many elements of each parameter are checked. Zero means
	// check all of them. Each element costs two full forward passes, so for a
	// large embedding table an exhaustive check is impractically slow; sampling a
	// few hundred elements finds systematic errors just as reliably.
	MaxElems int

	// Seed controls which elements get sampled.
	Seed uint64

	// AbsFloor is the denominator floor used only when *reporting* relative
	// error, so that a division by ~0 does not produce a meaningless headline
	// number. It does not affect pass or fail.
	AbsFloor float64
}

func (o GradCheckOpts) withDefaults() GradCheckOpts {
	if o.H == 0 {
		o.H = 5e-3
	}
	if o.RelTol == 0 {
		o.RelTol = 2e-3
	}
	if o.NoiseSigma == 0 {
		// 32 is empirical, not derived. It is what covers the observed spread
		// across the deepest graph we check (composed attention, seven ops with
		// reductions over hundreds of terms) while still failing a 2x gradient
		// error by three orders of magnitude.
		o.NoiseSigma = 32
	}
	if o.AbsFloor == 0 {
		o.AbsFloor = 1e-6
	}
	if o.Seed == 0 {
		o.Seed = 0x9e3779b97f4a7c15
	}
	return o
}

// GradCheckParam names a parameter to check.
type GradCheckParam struct {
	Name string
	Node *Node
}

// GradCheckFailure records one element whose gradient disagreed.
type GradCheckFailure struct {
	Param    string
	Index    int
	Analytic float64
	Numeric  float64
	RelErr   float64
	AbsErr   float64
	Tol      float64
}

func (f GradCheckFailure) String() string {
	return fmt.Sprintf("%s[%d]: analytic %+.6g, numeric %+.6g (abs err %.3g > tol %.3g, rel %.3g)",
		f.Param, f.Index, f.Analytic, f.Numeric, f.AbsErr, f.Tol, f.RelErr)
}

// GradCheckResult is the outcome of a gradient check.
type GradCheckResult struct {
	Checked   int
	MaxRelErr float64
	WorstAt   string

	// NoiseFloor is the largest per-element measurement noise floor encountered.
	// Analytic gradients smaller than this simply cannot be verified by finite
	// differences in float32, so it is reported to make the limit visible rather
	// than leaving it implicit.
	NoiseFloor float64

	Failures []GradCheckFailure
}

// OK reports whether every checked element was within tolerance.
func (r GradCheckResult) OK() bool { return len(r.Failures) == 0 }

func (r GradCheckResult) String() string {
	var b strings.Builder
	fmt.Fprintf(&b, "checked %d elements, worst relative error %.3g", r.Checked, r.MaxRelErr)
	if r.WorstAt != "" {
		fmt.Fprintf(&b, " at %s", r.WorstAt)
	}
	fmt.Fprintf(&b, ", noise floor %.2g", r.NoiseFloor)
	if len(r.Failures) > 0 {
		fmt.Fprintf(&b, "\n%d failure(s):", len(r.Failures))
		// Report the worst offenders first: a systematic bug usually shows up as
		// many similar failures, and the largest is the most diagnostic.
		sorted := append([]GradCheckFailure(nil), r.Failures...)
		sort.Slice(sorted, func(i, j int) bool { return sorted[i].RelErr > sorted[j].RelErr })
		for i, f := range sorted {
			if i >= 10 {
				fmt.Fprintf(&b, "\n  ... and %d more", len(sorted)-10)
				break
			}
			fmt.Fprintf(&b, "\n  %s", f)
		}
	}
	return b.String()
}

// CheckGradients verifies analytic gradients against finite differences.
//
// forward must rebuild the graph from scratch on the supplied tape and return a
// scalar loss node, reading its parameters from the same param nodes each time.
// It is called many times — twice per checked element — so it must be a pure
// function of the parameter values.
//
// The scalar reduction inside forward should be a *random projection*, not a
// plain sum. Reducing with Sum gives every output element an upstream gradient of
// exactly 1, and an all-ones vector is invariant under permutation and
// transposition — so a backward pass that transposed its result, or permuted
// heads, would produce identical gradients and pass. Use tape.Project with random
// weights, or the RandomProjection helper below, to break that symmetry. This is
// not a theoretical concern: transposed-gradient bugs are among the most common
// in hand-written attention.
func CheckGradients(params []GradCheckParam, forward func(tp *Tape) *Node, opts GradCheckOpts) GradCheckResult {
	opts = opts.withDefaults()
	r := rng.New(opts.Seed)

	// Evaluate the analytic gradients once.
	for _, p := range params {
		if p.Node.Grad == nil {
			panic(fmt.Sprintf("autograd: gradcheck parameter %q does not require gradients", p.Name))
		}
		p.Node.Grad.Zero()
	}
	tp := NewEvalTape() // eval mode: dropout must be deterministic or the check is meaningless
	loss := forward(tp)
	tp.Backward(loss)

	analytic := make([]*tensor.Tensor, len(params))
	for i, p := range params {
		analytic[i] = p.Node.Grad.Clone()
	}

	// lossAt recomputes the scalar loss for the current parameter values.
	lossAt := func() float64 {
		t := NewEvalTape()
		return float64(forward(t).Val.Data[0])
	}

	result := GradCheckResult{}
	for pi, p := range params {
		data := p.Node.Val.Data
		indices := selectIndices(len(data), opts.MaxElems, r)
		for _, idx := range indices {
			orig := data[idx]

			data[idx] = orig + opts.H
			plus := lossAt()

			data[idx] = orig - opts.H
			minus := lossAt()

			data[idx] = orig

			twoH := 2 * float64(opts.H)
			numeric := (plus - minus) / twoH
			got := float64(analytic[pi].Data[idx])

			diff := math.Abs(numeric - got)
			scale := math.Max(math.Abs(got), math.Abs(numeric))

			// The noise floor for this element, from the magnitude of the losses
			// actually evaluated. Using the observed loss rather than a global
			// constant means the floor adapts when different ops produce very
			// different loss scales.
			lossMag := math.Max(math.Abs(plus), math.Abs(minus))
			noise := opts.NoiseSigma * lossMag * float32Eps / twoH
			atol := opts.AbsTol + noise

			result.Checked++
			if noise > result.NoiseFloor {
				result.NoiseFloor = noise
			}
			if rel := diff / math.Max(scale, opts.AbsFloor); rel > result.MaxRelErr {
				result.MaxRelErr = rel
				result.WorstAt = fmt.Sprintf("%s[%d]", p.Name, idx)
			}
			if diff > atol+opts.RelTol*scale {
				result.Failures = append(result.Failures, GradCheckFailure{
					Param: p.Name, Index: idx, Analytic: got, Numeric: numeric,
					RelErr: diff / math.Max(scale, opts.AbsFloor),
					AbsErr: diff, Tol: atol + opts.RelTol*scale,
				})
			}
		}
	}
	return result
}

// selectIndices returns which element indices to check: all of them when the
// tensor is small or no cap is set, otherwise a random sample without
// replacement.
//
// Random sampling rather than the first N elements matters. Taking a prefix would
// only ever examine the first row of a matrix, and several plausible bugs — a
// stride error, a missing final row, a wrong batch offset — are invisible there.
func selectIndices(n, maxElems int, r *rng.R) []int {
	if maxElems <= 0 || n <= maxElems {
		idx := make([]int, n)
		for i := range idx {
			idx[i] = i
		}
		return idx
	}
	perm := r.Perm(n)
	return perm[:maxElems]
}

// RandomProjection returns a deterministic random tensor of the given shape, for
// use as the weights of a Project reduction.
//
// Values are standard normal rather than uniform in [0,1) so that the projection
// weights have mixed signs. All-positive weights would let a sign error in one
// part of a gradient be masked by cancellation elsewhere.
func RandomProjection(seed uint64, shape ...int) *tensor.Tensor {
	t := tensor.New(shape...)
	rng.New(seed).Normal(t.Data, 1)
	return t
}
