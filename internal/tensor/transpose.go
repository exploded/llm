package tensor

import "fmt"

// SwapAxes returns a new tensor with axes i and j exchanged.
//
// This is the operation attention needs between the projection and the attention
// computation. Q, K and V come out of their Linear layers shaped
// [batch, seq, heads, dim] — because the projection produces heads*dim features
// which we then split — but the attention matmul needs [batch, heads, seq, dim],
// so that each head's [seq, dim] matrix is contiguous and can be multiplied
// independently. Swapping axes 1 and 2 is that reshuffle.
//
// It genuinely copies. We could avoid the copy with strided views, but as the
// package comment explains, strides would force every kernel to carry a slow
// path. Paying one pass over the activations here keeps the matmuls operating on
// contiguous memory, which is where the time actually goes.
func SwapAxes(x *Tensor, i, j int) *Tensor {
	shape := swappedShape(x, i, j)
	out := New(shape...)
	SwapAxesInto(out, x, i, j)
	return out
}

func swappedShape(x *Tensor, i, j int) []int {
	rank := len(x.Shape)
	if i < 0 {
		i += rank
	}
	if j < 0 {
		j += rank
	}
	if i < 0 || i >= rank || j < 0 || j >= rank {
		panic(fmt.Sprintf("tensor: SwapAxes axes (%d,%d) out of range for shape %v", i, j, x.Shape))
	}
	shape := append([]int(nil), x.Shape...)
	shape[i], shape[j] = shape[j], shape[i]
	return shape
}

// SwapAxesInto writes the axis-swapped x into a preallocated dst, avoiding the
// allocation when this runs every layer of every step.
func SwapAxesInto(dst, x *Tensor, i, j int) {
	rank := len(x.Shape)
	if i < 0 {
		i += rank
	}
	if j < 0 {
		j += rank
	}
	want := swappedShape(x, i, j)
	if len(dst.Shape) != len(want) {
		panic(fmt.Sprintf("tensor: SwapAxesInto destination %v does not match expected %v", dst.Shape, want))
	}
	for d := range want {
		if dst.Shape[d] != want[d] {
			panic(fmt.Sprintf("tensor: SwapAxesInto destination %v does not match expected %v", dst.Shape, want))
		}
	}
	if i == j {
		copy(dst.Data, x.Data)
		return
	}

	srcStride := strides(x.Shape)
	dstShape := want

	// Walk the destination in order so writes are sequential, and compute the
	// scattered source offset for each. Sequential writes matter more than
	// sequential reads here: writes that miss cache cost a read-for-ownership as
	// well, so making the write side contiguous is the better half to optimise.
	//
	// The innermost destination axis is handled as a tight inner loop rather than
	// through the generic index machinery, which is what keeps this from being
	// dominated by index arithmetic.
	inner := rank - 1
	innerLen := dstShape[inner]
	innerSrcStride := srcStride[axisAfterSwap(inner, i, j)]
	outer := dst.Len() / max(innerLen, 1)

	ParallelChunk(outer, 64, func(lo, hi int) {
		idx := make([]int, rank)
		for o := lo; o < hi; o++ {
			// Decompose the outer counter into destination indices, excluding
			// the innermost axis.
			rem := o
			for d := rank - 2; d >= 0; d-- {
				idx[d] = rem % dstShape[d]
				rem /= dstShape[d]
			}
			// Map destination indices to a source offset.
			srcBase := 0
			for d := 0; d < rank-1; d++ {
				srcBase += idx[d] * srcStride[axisAfterSwap(d, i, j)]
			}
			dstBase := o * innerLen
			for t := 0; t < innerLen; t++ {
				dst.Data[dstBase+t] = x.Data[srcBase+t*innerSrcStride]
			}
		}
	})
}

// axisAfterSwap maps a destination axis back to the source axis it came from.
func axisAfterSwap(d, i, j int) int {
	switch d {
	case i:
		return j
	case j:
		return i
	}
	return d
}

// strides returns the row-major stride of each axis, in elements.
func strides(shape []int) []int {
	s := make([]int, len(shape))
	acc := 1
	for d := len(shape) - 1; d >= 0; d-- {
		s[d] = acc
		acc *= shape[d]
	}
	return s
}
