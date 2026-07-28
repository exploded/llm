// Package tensor provides the dense float32 array type that everything else in
// the project is built on, plus the Backend seam that kernels live behind.
//
// Design choices worth stating up front, because they shape every file above
// this one:
//
// Row-major, flat backing slice, no strides. A strided view type would let
// Transpose be free, but every kernel then needs an index-arithmetic slow path,
// and the fast paths silently stop applying when a caller passes a view. We
// pay an explicit copy on transpose instead and keep every kernel operating on
// contiguous memory. This matters more than it sounds: contiguity is what makes
// the inner loops vectorisable-ish and cache-friendly.
//
// float32 for data, float64 for accumulation. Parameters and activations are
// float32 because that halves memory traffic and memory traffic is our binding
// constraint. But sums — losses, norms, statistics — accumulate in float64,
// because summing tens of thousands of float32 values in float32 loses
// meaningful precision, and a loss curve that is quietly wrong in the third
// decimal place is very hard to debug.
//
// Shape errors panic rather than returning errors. This is deliberate: a shape
// mismatch is always a programming bug, never a runtime condition to recover
// from, and threading `error` through every op would make the autograd and
// model code substantially harder to read for no benefit.
package tensor

import (
	"fmt"
	"strings"
)

// Tensor is a dense row-major float32 array.
//
// Shape and Data are exported for convenience in kernels, but treat them as
// read-only from outside this package except through the provided methods —
// in particular, len(Data) must always equal the product of Shape.
type Tensor struct {
	Shape []int
	Data  []float32
}

// New allocates a zeroed tensor with the given shape.
func New(shape ...int) *Tensor {
	n := 1
	for _, d := range shape {
		if d < 0 {
			panic(fmt.Sprintf("tensor: negative dimension in shape %v", shape))
		}
		n *= d
	}
	return &Tensor{
		Shape: append([]int(nil), shape...),
		Data:  make([]float32, n),
	}
}

// FromSlice wraps data in a tensor with the given shape. The slice is used
// directly, not copied, so the caller must not retain and mutate it
// independently.
func FromSlice(data []float32, shape ...int) *Tensor {
	n := 1
	for _, d := range shape {
		n *= d
	}
	if n != len(data) {
		panic(fmt.Sprintf("tensor: shape %v implies %d elements but got %d", shape, n, len(data)))
	}
	return &Tensor{Shape: append([]int(nil), shape...), Data: data}
}

// Len returns the total number of elements.
func (t *Tensor) Len() int { return len(t.Data) }

// Dims returns the number of dimensions.
func (t *Tensor) Dims() int { return len(t.Shape) }

// Dim returns the size of dimension i, counting from the right if i is
// negative (so Dim(-1) is the last, innermost dimension). Negative indexing is
// worth having because "the feature dimension" is almost always the last one,
// regardless of how many batch dimensions precede it.
func (t *Tensor) Dim(i int) int {
	if i < 0 {
		i += len(t.Shape)
	}
	if i < 0 || i >= len(t.Shape) {
		panic(fmt.Sprintf("tensor: dimension %d out of range for shape %v", i, t.Shape))
	}
	return t.Shape[i]
}

// Rows returns the product of all dimensions except the last, i.e. how many
// rows the tensor has when viewed as a 2D matrix of shape [Rows, Cols].
//
// This "collapse the leading dimensions" view is used constantly: a Linear
// layer applied to [batch, seq, features] is exactly a matmul over
// [batch*seq, features], and treating it that way means we need only one
// matmul kernel rather than a batched variant.
func (t *Tensor) Rows() int {
	if len(t.Shape) == 0 {
		return 0
	}
	n := 1
	for _, d := range t.Shape[:len(t.Shape)-1] {
		n *= d
	}
	return n
}

// Cols returns the size of the last dimension.
func (t *Tensor) Cols() int {
	if len(t.Shape) == 0 {
		return 0
	}
	return t.Shape[len(t.Shape)-1]
}

// Row returns the i'th row as a slice aliasing the tensor's data, where rows
// are counted in the collapsed [Rows, Cols] view. Mutating it mutates the
// tensor.
func (t *Tensor) Row(i int) []float32 {
	c := t.Cols()
	return t.Data[i*c : (i+1)*c]
}

// SameShape reports whether t and u have identical shapes.
func (t *Tensor) SameShape(u *Tensor) bool {
	if len(t.Shape) != len(u.Shape) {
		return false
	}
	for i := range t.Shape {
		if t.Shape[i] != u.Shape[i] {
			return false
		}
	}
	return true
}

// MustSameShape panics unless t and u have identical shapes.
func (t *Tensor) MustSameShape(u *Tensor, op string) {
	if !t.SameShape(u) {
		panic(fmt.Sprintf("tensor: %s requires matching shapes, got %v and %v", op, t.Shape, u.Shape))
	}
}

// Reshape returns a tensor sharing t's data with a new shape.
//
// This is free — no copy — which is precisely why it is dangerous: writes
// through the result are visible through t. That is fine and intended for the
// reshapes we actually do (splitting a feature dimension into heads, and
// merging it back), all of which are pure reinterpretations of contiguous
// memory. Exactly one dimension may be -1, and is inferred.
func (t *Tensor) Reshape(shape ...int) *Tensor {
	out := append([]int(nil), shape...)
	infer, known := -1, 1
	for i, d := range out {
		if d == -1 {
			if infer >= 0 {
				panic(fmt.Sprintf("tensor: at most one inferred dimension allowed, got %v", shape))
			}
			infer = i
			continue
		}
		known *= d
	}
	if infer >= 0 {
		if known == 0 || len(t.Data)%known != 0 {
			panic(fmt.Sprintf("tensor: cannot infer dimension for shape %v from %d elements", shape, len(t.Data)))
		}
		out[infer] = len(t.Data) / known
		known *= out[infer]
	}
	if known != len(t.Data) {
		panic(fmt.Sprintf("tensor: reshape to %v implies %d elements but tensor has %d", shape, known, len(t.Data)))
	}
	return &Tensor{Shape: out, Data: t.Data}
}

// Clone returns a deep copy.
func (t *Tensor) Clone() *Tensor {
	return &Tensor{
		Shape: append([]int(nil), t.Shape...),
		Data:  append([]float32(nil), t.Data...),
	}
}

// CopyFrom copies u's data into t. Shapes must match.
func (t *Tensor) CopyFrom(u *Tensor) {
	t.MustSameShape(u, "CopyFrom")
	copy(t.Data, u.Data)
}

// Zero sets every element to zero. Used every step to clear gradients.
func (t *Tensor) Zero() {
	// The compiler recognises this idiom and lowers it to a memclr, which is
	// far faster than an explicit assignment loop.
	for i := range t.Data {
		t.Data[i] = 0
	}
}

// Fill sets every element to v.
func (t *Tensor) Fill(v float32) {
	for i := range t.Data {
		t.Data[i] = v
	}
}

// At returns the element at the given multi-dimensional index.
func (t *Tensor) At(idx ...int) float32 { return t.Data[t.offset(idx)] }

// Set writes v at the given multi-dimensional index.
func (t *Tensor) Set(v float32, idx ...int) { t.Data[t.offset(idx)] = v }

func (t *Tensor) offset(idx []int) int {
	if len(idx) != len(t.Shape) {
		panic(fmt.Sprintf("tensor: got %d indices for shape %v", len(idx), t.Shape))
	}
	off := 0
	for i, ix := range idx {
		if ix < 0 || ix >= t.Shape[i] {
			panic(fmt.Sprintf("tensor: index %v out of range for shape %v", idx, t.Shape))
		}
		off = off*t.Shape[i] + ix
	}
	return off
}

// String renders shape and a truncated preview of the data, for debugging.
func (t *Tensor) String() string {
	var b strings.Builder
	fmt.Fprintf(&b, "Tensor%v[", t.Shape)
	const preview = 8
	for i, v := range t.Data {
		if i >= preview {
			fmt.Fprintf(&b, " ...+%d", len(t.Data)-preview)
			break
		}
		if i > 0 {
			b.WriteByte(' ')
		}
		fmt.Fprintf(&b, "%.4g", v)
	}
	b.WriteByte(']')
	return b.String()
}
