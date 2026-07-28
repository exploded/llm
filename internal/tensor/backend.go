package tensor

import "fmt"

// MatMulFlags selects transposition and accumulation behaviour for MatMul.
//
// Fusing transposition into the kernel rather than materialising a transposed
// copy matters a lot in the backward pass. For C = A@B the gradients are
// dA = dC@Bᵀ and dB = Aᵀ@dC, so a naive implementation would allocate and copy
// a transpose on every single backward step of every layer. Reading the operand
// in transposed order inside the kernel costs nothing extra.
type MatMulFlags uint8

const (
	// TransA treats a as transposed: its logical shape is [K, M].
	TransA MatMulFlags = 1 << iota
	// TransB treats b as transposed: its logical shape is [N, K].
	TransB
	// Accumulate adds into c rather than overwriting it. Gradients from
	// multiple consumers of the same tensor must sum, so accumulation is the
	// common case in backward.
	Accumulate
)

func (f MatMulFlags) String() string {
	if f == 0 {
		return "none"
	}
	s := ""
	for _, e := range []struct {
		f MatMulFlags
		n string
	}{{TransA, "TransA"}, {TransB, "TransB"}, {Accumulate, "Accumulate"}} {
		if f&e.f != 0 {
			if s != "" {
				s += "|"
			}
			s += e.n
		}
	}
	return s
}

// Backend is the seam that compute kernels live behind.
//
// Only one implementation exists today (CPU, in this package). The interface
// exists anyway so that a GPU backend can later be an addition rather than a
// rewrite — nothing in autograd, nn, or optim names a backend, they all go
// through Default. The cost of the seam now is one interface; the cost of
// retrofitting it later would be every call site.
//
// This interface is expected to grow as later milestones add ops. That is fine:
// it has exactly one implementation, so widening it is a local change.
type Backend interface {
	// Name identifies the backend in logs and benchmark output.
	Name() string

	// MatMul computes c = op(a) @ op(b), or adds to c if Accumulate is set,
	// where op applies transposition per flags.
	//
	// Shapes are taken from the tensors' collapsed [Rows, Cols] view, so a
	// [batch, seq, features] activation is handled as [batch*seq, features]
	// with no special case. This is why we need no separate batched matmul for
	// linear layers.
	MatMul(a, b, c *Tensor, flags MatMulFlags)

	// BatchMatMul multiplies stacks of matrices, treating the last two
	// dimensions as the matrix and all leading dimensions as an independent
	// batch. Attention needs this; a Linear layer does not.
	BatchMatMul(a, b, c *Tensor, flags MatMulFlags)

	// AddRows adds a per-column bias vector to every row of x, in place.
	AddRows(x, bias *Tensor)

	// Softmax applies a numerically stable row-wise softmax to x, in place.
	Softmax(x *Tensor)

	// SoftmaxBackward accumulates the softmax gradient into dx, given the
	// softmax output y and the incoming gradient dy.
	SoftmaxBackward(dx, y, dy *Tensor)

	// LogSoftmax applies a row-wise log-softmax to x, in place.
	LogSoftmax(x *Tensor)

	// GELU writes the GELU activation of src into dst.
	GELU(dst, src *Tensor)

	// GELUBackward accumulates the gradient of GELU into dx, given the
	// pre-activation x and the incoming gradient dy.
	GELUBackward(dx, x, dy *Tensor)

	// SiLU writes the SiLU activation of src into dst.
	SiLU(dst, src *Tensor)

	// SiLUBackward accumulates the gradient of SiLU into dx.
	SiLUBackward(dx, x, dy *Tensor)

	// RMSNorm normalises rows of src by their root-mean-square and scales by
	// weight. invRMS, if non-nil, receives the per-row reciprocal for reuse in
	// the backward pass.
	RMSNorm(dst, src, weight *Tensor, eps float32, invRMS []float32)

	// RMSNormBackward accumulates gradients into dx and dWeight.
	RMSNormBackward(dx, dWeight, x, weight, dy *Tensor, invRMS []float32)

	// LayerNorm normalises rows of src to zero mean and unit variance, then
	// scales by weight and shifts by bias (which may be nil).
	LayerNorm(dst, src, weight, bias *Tensor, eps float32, mean, invStd []float32)

	// LayerNormBackward accumulates gradients into dx, dWeight and dBias
	// (dBias may be nil).
	LayerNormBackward(dx, dWeight, dBias, x, weight, dy *Tensor, mean, invStd []float32)

	// Embed gathers table rows selected by ids into dst.
	Embed(dst, table *Tensor, ids []int)

	// EmbedBackward scatter-accumulates gradients back into the table.
	EmbedBackward(dTable, dOut *Tensor, ids []int)

	// AddPositional adds positional vectors to x, broadcasting over the batch.
	AddPositional(x, table *Tensor, batch, seq int)

	// AddPositionalBackward accumulates positional gradients, summing over the
	// batch.
	AddPositionalBackward(dTable, dOut *Tensor, batch, seq int)

	// CausalMask sets everything strictly above the diagonal of each trailing
	// [T,T] matrix to negative infinity.
	CausalMask(x *Tensor)

	// CausalMaskBackward zeroes gradients at masked positions.
	CausalMaskBackward(grad *Tensor)

	// SwapAxesInto writes x with axes i and j exchanged into dst.
	SwapAxesInto(dst, x *Tensor, i, j int)

	// Scale multiplies x by s, in place.
	Scale(x *Tensor, s float32)

	// Add accumulates src into dst, in place.
	Add(dst, src *Tensor)

	// Sum returns the total of all elements, accumulated in float64.
	Sum(x *Tensor) float64

	// SumSquares returns the sum of squared elements, for gradient clipping.
	SumSquares(x *Tensor) float64
}

// Default is the backend all higher layers use. Replace it to swap kernels
// (for example to compare CPU against a future GPU implementation); do so
// during setup, before any goroutines are running.
var Default Backend = CPU{}

// matMulDims resolves and validates the M, N, K of a matmul given the operand
// shapes and flags, returning the logical dimensions.
//
// Getting these checks right is worth the verbosity: a silently wrong K
// produces plausible-looking numbers and a model that simply learns badly,
// which is far more expensive to debug than a panic.
func matMulDims(a, b, c *Tensor, flags MatMulFlags) (m, n, k int) {
	aRows, aCols := a.Rows(), a.Cols()
	bRows, bCols := b.Rows(), b.Cols()

	if flags&TransA != 0 {
		m, k = aCols, aRows
	} else {
		m, k = aRows, aCols
	}
	var kb int
	if flags&TransB != 0 {
		kb, n = bCols, bRows
	} else {
		kb, n = bRows, bCols
	}
	if k != kb {
		panic(fmt.Sprintf("tensor: MatMul inner dimensions disagree: a%v (%s) gives K=%d, b%v gives K=%d",
			a.Shape, flags, k, b.Shape, kb))
	}
	if c.Rows() != m || c.Cols() != n {
		panic(fmt.Sprintf("tensor: MatMul output shape mismatch: expected [%d,%d], got c%v", m, n, c.Shape))
	}
	return m, n, k
}
