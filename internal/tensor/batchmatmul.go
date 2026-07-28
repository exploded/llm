package tensor

import "fmt"

// BatchMatMul multiplies stacks of matrices: the last two dimensions of a and b
// are treated as matrices and multiplied pairwise, with all leading dimensions
// treated as a batch that must match.
//
//	a [..., M, K] @ b [..., K, N] -> c [..., M, N]
//
// This exists because attention cannot be expressed with the plain 2D matmul.
// The plain kernel collapses all leading dimensions into rows, which is exactly
// right for a Linear layer — [batch, seq, features] @ [features, out] is one big
// matrix product. But attention needs Q@Kᵀ *per head*: with Q as
// [batch, heads, seq, dim], each (batch, head) pair gets its own independent
// matrix product, and collapsing them would multiply across heads and mix
// information between them. That would not error, it would just compute
// something wrong that still trains, which is the worst failure mode.
//
// Parallelism goes over the batch here, and the per-matrix kernels are called in
// their serial form. Attention's individual matrices are small (seq × dim, so
// perhaps 128×32) but there are many of them (batch × heads, so hundreds), which
// is exactly the opposite balance from a Linear layer and the reason the split
// has to be over the batch rather than over rows.
func BatchMatMul(a, b, c *Tensor, flags MatMulFlags) {
	if a.Dims() < 2 || b.Dims() < 2 || c.Dims() < 2 {
		panic(fmt.Sprintf("tensor: BatchMatMul needs at least 2 dimensions, got a%v b%v c%v",
			a.Shape, b.Shape, c.Shape))
	}
	batch := batchCount(a, b, c)

	// Resolve the per-matrix dimensions from the trailing two axes.
	aRows, aCols := a.Dim(-2), a.Dim(-1)
	bRows, bCols := b.Dim(-2), b.Dim(-1)

	var m, k int
	if flags&TransA != 0 {
		m, k = aCols, aRows
	} else {
		m, k = aRows, aCols
	}
	var kb, n int
	if flags&TransB != 0 {
		kb, n = bCols, bRows
	} else {
		kb, n = bRows, bCols
	}
	if k != kb {
		panic(fmt.Sprintf("tensor: BatchMatMul inner dimensions disagree: a%v (%s) gives K=%d, b%v gives K=%d",
			a.Shape, flags, k, b.Shape, kb))
	}
	if c.Dim(-2) != m || c.Dim(-1) != n {
		panic(fmt.Sprintf("tensor: BatchMatMul output shape mismatch: expected [...,%d,%d], got c%v",
			m, n, c.Shape))
	}

	aStride := aRows * aCols
	bStride := bRows * bCols
	cStride := m * n

	if k == 0 {
		if flags&Accumulate == 0 {
			c.Zero()
		}
		return
	}

	// One batch item is m*n*k multiply-adds, so even a single item is ample work
	// for a goroutine; the minimum chunk is 1.
	ParallelChunk(batch, 1, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			matMulSerial(m, n, k,
				a.Data[i*aStride:(i+1)*aStride],
				b.Data[i*bStride:(i+1)*bStride],
				c.Data[i*cStride:(i+1)*cStride],
				flags)
		}
	})
}

// batchCount validates that the leading dimensions of the three tensors agree
// and returns their product.
//
// We require exact agreement rather than implementing broadcasting. Broadcasting
// is convenient but it silently accepts shape mistakes — a [1, H, T, D] where a
// [B, H, T, D] was meant produces a plausible result rather than an error. In a
// model where the batch and head axes are easy to transpose by accident, a strict
// check is worth more than the convenience.
func batchCount(a, b, c *Tensor) int {
	lead := func(t *Tensor) []int { return t.Shape[:len(t.Shape)-2] }
	la, lb, lc := lead(a), lead(b), lead(c)
	if len(la) != len(lb) || len(la) != len(lc) {
		panic(fmt.Sprintf("tensor: BatchMatMul batch ranks differ: a%v b%v c%v", a.Shape, b.Shape, c.Shape))
	}
	n := 1
	for i := range la {
		if la[i] != lb[i] || la[i] != lc[i] {
			panic(fmt.Sprintf("tensor: BatchMatMul batch dimensions differ at axis %d: a%v b%v c%v",
				i, a.Shape, b.Shape, c.Shape))
		}
		n *= la[i]
	}
	return n
}

// SoftmaxRows applies softmax over the last dimension of x, in place, treating
// all leading dimensions as independent rows. It is a synonym for Softmax and
// exists only to make attention code read clearly about which axis normalises.
func SoftmaxRows(x *Tensor) { Softmax(x) }

// CausalMask sets, for each [..., T, T] matrix in x, every element strictly
// above the diagonal to negative infinity.
//
// This is what makes the model autoregressive: position i may attend to
// positions 0..i but not to anything later, so the prediction at each position
// depends only on what precedes it. Without it the model trivially "predicts"
// the next token by reading it, training loss collapses towards zero, and
// generation produces nonsense — a failure that looks like spectacular success
// right up until you sample from it.
//
// Negative infinity rather than a large finite negative is safe here, and worth
// justifying since -Inf usually invites NaN. Softmax subtracts the row max
// before exponentiating, so a masked entry becomes exp(-Inf) = 0 exactly, with
// no NaN — provided the row max is finite, i.e. provided every row retains at
// least one unmasked entry. A causal mask always leaves the diagonal, so row i
// keeps at least position i. That precondition is what makes this safe; a mask
// that could blank an entire row would need a finite sentinel instead.
func CausalMask(x *Tensor) {
	if x.Dims() < 2 {
		panic(fmt.Sprintf("tensor: CausalMask needs at least 2 dimensions, got %v", x.Shape))
	}
	rows, cols := x.Dim(-2), x.Dim(-1)
	if rows != cols {
		panic(fmt.Sprintf("tensor: CausalMask needs square trailing dimensions, got %v", x.Shape))
	}
	mats := x.Len() / (rows * cols)
	negInf := float32(negativeInfinity())
	ParallelChunk(mats, 1, func(lo, hi int) {
		for b := lo; b < hi; b++ {
			mat := x.Data[b*rows*cols : (b+1)*rows*cols]
			for i := 0; i < rows; i++ {
				row := mat[i*cols : (i+1)*cols]
				for j := i + 1; j < cols; j++ {
					row[j] = negInf
				}
			}
		}
	})
}

// CausalMaskBackward zeroes the gradient at every masked position.
//
// The masked entries of the forward pass were replaced by a constant, so they
// have no dependence on the input and their gradient contribution must be
// exactly zero. Softmax already assigns them probability zero, so their
// gradients would be near zero anyway — but "near" is not "exactly", and letting
// tiny nonzero values through would slowly leak information from the future into
// the gradient, which is precisely what the mask exists to prevent.
func CausalMaskBackward(grad *Tensor) {
	rows, cols := grad.Dim(-2), grad.Dim(-1)
	mats := grad.Len() / (rows * cols)
	ParallelChunk(mats, 1, func(lo, hi int) {
		for b := lo; b < hi; b++ {
			mat := grad.Data[b*rows*cols : (b+1)*rows*cols]
			for i := 0; i < rows; i++ {
				row := mat[i*cols : (i+1)*cols]
				for j := i + 1; j < cols; j++ {
					row[j] = 0
				}
			}
		}
	})
}

func negativeInfinity() float64 {
	// Written as a function rather than a constant because Go rejects a
	// constant expression that overflows float64.
	var zero float64
	return -1 / zero
}
