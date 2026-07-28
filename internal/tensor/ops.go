package tensor

import "math"

// Elementwise and row-wise kernels.
//
// These are all memory-bandwidth bound rather than arithmetic bound: they touch
// each element once or twice and do a handful of operations on it. There is
// consequently much less to gain here than in matmul, and the main thing to get
// right is numerical behaviour, not speed. The exceptions are Softmax and GELU,
// which call transcendental functions and end up costing more than their memory
// traffic suggests — see the notes on each.

// AddRows adds a per-column bias vector to every row of x, in place.
//
// This is the broadcast that a Linear layer's bias needs: x is [rows, cols] and
// bias is [cols].
func AddRows(x, bias *Tensor) {
	cols := x.Cols()
	if bias.Len() != cols {
		panic("tensor: AddRows bias length must equal x's last dimension")
	}
	b := bias.Data
	ParallelChunk(x.Rows(), 64, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			row := x.Data[i*cols : i*cols+cols]
			for j, bv := range b {
				row[j] += bv
			}
		}
	})
}

// Softmax applies a row-wise softmax to x in place, over the last dimension.
//
// The max subtraction is not an optimisation, it is what makes this usable.
// Attention logits routinely reach magnitudes where exp overflows float32
// (exp(89) is already +Inf), and a single Inf poisons the row into NaN, which
// then propagates through the whole model and shows up as a loss of NaN several
// hundred steps later. Subtracting the row max leaves the result mathematically
// unchanged — softmax is invariant to a constant shift — while guaranteeing the
// largest argument to exp is exactly 0.
//
// The sum accumulates in float64: for a vocabulary-sized row of tens of
// thousands of terms, float32 summation loses enough precision to visibly
// perturb the resulting distribution.
func Softmax(x *Tensor) {
	cols := x.Cols()
	if cols == 0 {
		return
	}
	ParallelChunk(x.Rows(), 16, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			row := x.Data[i*cols : i*cols+cols]
			maxv := row[0]
			for _, v := range row[1:] {
				if v > maxv {
					maxv = v
				}
			}
			var sum float64
			for j, v := range row {
				e := math.Exp(float64(v - maxv))
				row[j] = float32(e)
				sum += e
			}
			// sum is at least 1, since the max element contributes exp(0), so
			// this division can never be by zero.
			inv := float32(1 / sum)
			for j := range row {
				row[j] *= inv
			}
		}
	})
}

// LogSoftmax applies a row-wise log-softmax to x in place.
//
// Computing log(softmax(x)) as two steps loses precision badly for small
// probabilities: softmax underflows to 0 and log then returns -Inf. Using the
// identity log(softmax(x)_i) = x_i - max - log(sum(exp(x - max))) keeps
// everything in log space and stays finite for any input. This is why the
// cross-entropy loss is built on log-softmax rather than on Softmax followed by
// a log.
func LogSoftmax(x *Tensor) {
	cols := x.Cols()
	if cols == 0 {
		return
	}
	ParallelChunk(x.Rows(), 16, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			row := x.Data[i*cols : i*cols+cols]
			maxv := row[0]
			for _, v := range row[1:] {
				if v > maxv {
					maxv = v
				}
			}
			var sum float64
			for _, v := range row {
				sum += math.Exp(float64(v - maxv))
			}
			logSum := float32(math.Log(sum))
			for j := range row {
				row[j] -= maxv + logSum
			}
		}
	})
}

// GELU constants for the tanh approximation.
const (
	geluSqrt2OverPi = 0.7978845608028654 // sqrt(2/pi)
	geluCoeff       = 0.044715
)

// GELU writes the GELU activation of src into dst.
//
// We use the tanh approximation rather than the exact form
// x*Phi(x) = 0.5x(1+erf(x/sqrt2)), because erf is substantially more expensive
// and the two agree to well within float32 precision across the range that
// matters. GPT-2 and most implementations since use this same approximation, so
// matching it also keeps our numbers comparable to published results.
//
// GELU is not free: math.Tanh is a float64 library call per element, which makes
// this cost far more than its memory traffic would suggest. Replacing it with a
// float32 rational approximation is a worthwhile later experiment.
func GELU(dst, src *Tensor) {
	dst.MustSameShape(src, "GELU")
	s, d := src.Data, dst.Data
	Parallel(len(s), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			x := float64(s[i])
			inner := geluSqrt2OverPi * (x + geluCoeff*x*x*x)
			d[i] = float32(0.5 * x * (1 + math.Tanh(inner)))
		}
	})
}

// GELUBackward accumulates dGELU/dx * dy into dx, given the pre-activation x.
//
// Note that this takes the *input* x, not the output. GELU is not invertible in
// a form that helps here, so unlike ReLU we cannot recover what we need from the
// output alone — the forward activations must be kept for the backward pass.
// That is a real memory cost and the reason activation memory dominates in
// transformers.
func GELUBackward(dx, x, dy *Tensor) {
	dx.MustSameShape(x, "GELUBackward")
	dx.MustSameShape(dy, "GELUBackward")
	gx, xs, gy := dx.Data, x.Data, dy.Data
	Parallel(len(gx), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			v := float64(xs[i])
			inner := geluSqrt2OverPi * (v + geluCoeff*v*v*v)
			t := math.Tanh(inner)
			// d/dx [0.5x(1+tanh(inner))]
			//   = 0.5(1+tanh) + 0.5x*(1-tanh^2)*d(inner)/dx
			dInner := geluSqrt2OverPi * (1 + 3*geluCoeff*v*v)
			grad := 0.5*(1+t) + 0.5*v*(1-t*t)*dInner
			gx[i] += float32(grad) * gy[i]
		}
	})
}

// Scale multiplies every element of x by s, in place.
func Scale(x *Tensor, s float32) {
	d := x.Data
	Parallel(len(d), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			d[i] *= s
		}
	})
}

// Add accumulates src into dst, in place.
func Add(dst, src *Tensor) {
	dst.MustSameShape(src, "Add")
	d, s := dst.Data, src.Data
	Parallel(len(d), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			d[i] += s[i]
		}
	})
}

// Sum returns the total of every element, accumulated in float64.
//
// float64 accumulation is the whole point. Summing a million float32 values in
// float32 loses roughly the low 20 bits of the result, because once the running
// total is large, each new small addend rounds away entirely. Gradient norms and
// losses are computed from sums like this, and silently-wrong-in-the-third-digit
// metrics are miserable to debug.
func Sum(x *Tensor) float64 {
	var s float64
	for _, v := range x.Data {
		s += float64(v)
	}
	return s
}

// SumSquares returns the sum of squared elements, accumulated in float64. Used
// for gradient-norm clipping.
func SumSquares(x *Tensor) float64 {
	var s float64
	for _, v := range x.Data {
		f := float64(v)
		s += f * f
	}
	return s
}
