package autograd

import (
	"fmt"

	"github.com/exploded/llm/internal/tensor"
)

// be returns the active kernel backend.
//
// It is a function rather than a captured variable so that replacing
// tensor.Default actually takes effect. A package-level `var be = tensor.Default`
// would snapshot the CPU backend at init and silently ignore any later swap,
// which would make the whole Backend seam decorative.
func be() tensor.Backend { return tensor.Default }

// MatMul records c = op(a) @ op(b) with the given transposition flags.
//
// The backward pass is the one piece of matrix calculus in the project worth
// writing out in full, because all four transposition cases are needed and each
// is easy to get wrong in a way that still produces plausible numbers.
//
// For the untransposed C = A@B:
//
//	dA = dC @ Bᵀ        dB = Aᵀ @ dC
//
// The shapes force this: dA must match A's [M,K], and the only way to build [M,K]
// from dC [M,N] and B [K,N] is dC@Bᵀ. That shape argument is a reliable way to
// re-derive these when in doubt.
//
// The other three cases follow from substituting the transposed operand and
// simplifying. All four are verified against finite differences in the tests.
//
// Note every backward matmul sets Accumulate. A tensor used by several
// operations receives a gradient contribution from each, and they must sum; a
// kernel that overwrote would keep only the last contribution and silently train
// the wrong model.
func (tp *Tape) MatMul(a, b *Node, flags tensor.MatMulFlags) *Node {
	if flags&tensor.Accumulate != 0 {
		panic("autograd: Accumulate is meaningless for a recorded MatMul; the output is a fresh tensor")
	}
	out := tensor.New(matMulOutShape(a.Val, b.Val, flags)...)
	be().MatMul(a.Val, b.Val, out, flags)

	transA := flags&tensor.TransA != 0
	transB := flags&tensor.TransB != 0

	return tp.recordSimple("matmul", out, []*Node{a, b}, func(dOut *tensor.Tensor) {
		const acc = tensor.Accumulate
		switch {
		case !transA && !transB:
			// C = A@B
			if a.Grad != nil { // dA = dC @ Bᵀ
				be().MatMul(dOut, b.Val, a.Grad, tensor.TransB|acc)
			}
			if b.Grad != nil { // dB = Aᵀ @ dC
				be().MatMul(a.Val, dOut, b.Grad, tensor.TransA|acc)
			}
		case !transA && transB:
			// C = A@Bᵀ, B stored [N,K]
			if a.Grad != nil { // dA = dC @ B
				be().MatMul(dOut, b.Val, a.Grad, acc)
			}
			if b.Grad != nil { // dB = dCᵀ @ A
				be().MatMul(dOut, a.Val, b.Grad, tensor.TransA|acc)
			}
		case transA && !transB:
			// C = Aᵀ@B, A stored [K,M]
			if a.Grad != nil { // dA = B @ dCᵀ
				be().MatMul(b.Val, dOut, a.Grad, tensor.TransB|acc)
			}
			if b.Grad != nil { // dB = A @ dC
				be().MatMul(a.Val, dOut, b.Grad, acc)
			}
		default:
			// C = Aᵀ@Bᵀ
			if a.Grad != nil { // dA = Bᵀ @ dCᵀ
				be().MatMul(b.Val, dOut, a.Grad, tensor.TransA|tensor.TransB|acc)
			}
			if b.Grad != nil { // dB = dCᵀ @ Aᵀ
				be().MatMul(dOut, a.Val, b.Grad, tensor.TransA|tensor.TransB|acc)
			}
		}
	})
}

// matMulOutShape computes the output shape, preserving leading batch dimensions
// when the left operand is not transposed.
//
// This is what lets a Linear layer take [batch, seq, features] and return
// [batch, seq, out] rather than collapsing to 2D and forcing the caller to
// reshape back. When A is transposed its leading dimensions are being contracted
// over, so the result is genuinely 2D.
func matMulOutShape(a, b *tensor.Tensor, flags tensor.MatMulFlags) []int {
	var n int
	if flags&tensor.TransB != 0 {
		n = b.Rows()
	} else {
		n = b.Cols()
	}
	if flags&tensor.TransA != 0 {
		return []int{a.Cols(), n}
	}
	shape := append([]int(nil), a.Shape[:len(a.Shape)-1]...)
	return append(shape, n)
}

// BatchMatMul records a batched matrix product, treating the last two dimensions
// as the matrix and all leading dimensions as an independent batch.
//
// The gradient rules are identical in form to MatMul's — they are the same
// algebra applied per batch item — which is why this delegates the shape logic
// but repeats the case analysis against the batched kernel.
func (tp *Tape) BatchMatMul(a, b *Node, flags tensor.MatMulFlags) *Node {
	out := tensor.New(batchMatMulOutShape(a.Val, b.Val, flags)...)
	be().BatchMatMul(a.Val, b.Val, out, flags)

	transA := flags&tensor.TransA != 0
	transB := flags&tensor.TransB != 0

	return tp.recordSimple("batchmatmul", out, []*Node{a, b}, func(dOut *tensor.Tensor) {
		const acc = tensor.Accumulate
		switch {
		case !transA && !transB:
			if a.Grad != nil {
				be().BatchMatMul(dOut, b.Val, a.Grad, tensor.TransB|acc)
			}
			if b.Grad != nil {
				be().BatchMatMul(a.Val, dOut, b.Grad, tensor.TransA|acc)
			}
		case !transA && transB:
			if a.Grad != nil {
				be().BatchMatMul(dOut, b.Val, a.Grad, acc)
			}
			if b.Grad != nil {
				be().BatchMatMul(dOut, a.Val, b.Grad, tensor.TransA|acc)
			}
		case transA && !transB:
			if a.Grad != nil {
				be().BatchMatMul(b.Val, dOut, a.Grad, tensor.TransB|acc)
			}
			if b.Grad != nil {
				be().BatchMatMul(a.Val, dOut, b.Grad, acc)
			}
		default:
			if a.Grad != nil {
				be().BatchMatMul(b.Val, dOut, a.Grad, tensor.TransA|tensor.TransB|acc)
			}
			if b.Grad != nil {
				be().BatchMatMul(dOut, a.Val, b.Grad, tensor.TransA|tensor.TransB|acc)
			}
		}
	})
}

func batchMatMulOutShape(a, b *tensor.Tensor, flags tensor.MatMulFlags) []int {
	shape := append([]int(nil), a.Shape...)
	rank := len(shape)
	var m int
	if flags&tensor.TransA != 0 {
		m = a.Dim(-1)
	} else {
		m = a.Dim(-2)
	}
	var n int
	if flags&tensor.TransB != 0 {
		n = b.Dim(-2)
	} else {
		n = b.Dim(-1)
	}
	shape[rank-2], shape[rank-1] = m, n
	return shape
}

// Add records elementwise addition of two same-shaped tensors.
//
// The gradient of a sum is the identity, so both inputs receive dOut unchanged.
// This is the residual connection's op, and the fact that it passes gradients
// through untouched is precisely why residual connections make deep networks
// trainable: there is always a path from the loss to every layer that suffers no
// attenuation at all.
func (tp *Tape) Add(a, b *Node) *Node {
	a.Val.MustSameShape(b.Val, "Add")
	out := a.Val.Clone()
	be().Add(out, b.Val)
	return tp.recordSimple("add", out, []*Node{a, b}, func(dOut *tensor.Tensor) {
		if a.Grad != nil {
			be().Add(a.Grad, dOut)
		}
		if b.Grad != nil {
			be().Add(b.Grad, dOut)
		}
	})
}

// AddBias records adding a per-feature bias vector, broadcast over all rows.
//
// The bias gradient is the sum of dOut over every row, which is the general rule
// for broadcasting: a forward broadcast becomes a backward reduction over exactly
// the axes that were broadcast. Forgetting to reduce (and instead assigning a
// single row's gradient) is a common bug that makes the bias learn from only one
// example per batch.
func (tp *Tape) AddBias(x, bias *Node) *Node {
	out := x.Val.Clone()
	be().AddRows(out, bias.Val)
	return tp.recordSimple("addbias", out, []*Node{x, bias}, func(dOut *tensor.Tensor) {
		if x.Grad != nil {
			be().Add(x.Grad, dOut)
		}
		if bias.Grad != nil {
			db := bias.Grad.Data
			// Serial: every row accumulates into the same C-wide vector, so
			// parallel workers would race. It is one pass over the activations,
			// negligible beside the matmuls.
			for i := 0; i < dOut.Rows(); i++ {
				row := dOut.Row(i)
				for j, v := range row {
					db[j] += v
				}
			}
		}
	})
}

// Mul records elementwise multiplication.
//
// Each input's gradient is scaled by the *other* input's value, which is why both
// forward values must be kept alive until backward runs.
func (tp *Tape) Mul(a, b *Node) *Node {
	a.Val.MustSameShape(b.Val, "Mul")
	out := tensor.New(a.Val.Shape...)
	for i, av := range a.Val.Data {
		out.Data[i] = av * b.Val.Data[i]
	}
	return tp.recordSimple("mul", out, []*Node{a, b}, func(dOut *tensor.Tensor) {
		if a.Grad != nil {
			for i, g := range dOut.Data {
				a.Grad.Data[i] += g * b.Val.Data[i]
			}
		}
		if b.Grad != nil {
			for i, g := range dOut.Data {
				b.Grad.Data[i] += g * a.Val.Data[i]
			}
		}
	})
}

// Scale records multiplication by a constant. The constant is not a graph node,
// so it receives no gradient.
//
// Attention needs this for the 1/sqrt(head_dim) factor.
func (tp *Tape) Scale(x *Node, s float32) *Node {
	out := x.Val.Clone()
	be().Scale(out, s)
	return tp.recordSimple("scale", out, []*Node{x}, func(dOut *tensor.Tensor) {
		if x.Grad == nil {
			return
		}
		for i, g := range dOut.Data {
			x.Grad.Data[i] += g * s
		}
	})
}

// Reshape records a reinterpretation of the same data under a new shape.
//
// Reshape moves no data, so its gradient moves no data either: dx is dOut read
// under the original shape. The element count is unchanged by construction, so
// the flat copy is always valid.
func (tp *Tape) Reshape(x *Node, shape ...int) *Node {
	out := x.Val.Reshape(shape...)
	// Clone so that the output owns its storage. Sharing would be free, but then
	// an in-place op downstream would silently corrupt x's forward value, which
	// backward still needs.
	out = out.Clone()
	return tp.recordSimple("reshape", out, []*Node{x}, func(dOut *tensor.Tensor) {
		if x.Grad == nil {
			return
		}
		for i, g := range dOut.Data {
			x.Grad.Data[i] += g
		}
	})
}

// SwapAxes records exchanging two axes. Attention uses it to move from
// [batch, seq, heads, dim] to [batch, heads, seq, dim].
//
// The gradient of a permutation is the inverse permutation, and swapping two axes
// is its own inverse — so backward performs the identical swap on dOut.
func (tp *Tape) SwapAxes(x *Node, i, j int) *Node {
	out := tensor.SwapAxes(x.Val, i, j)
	return tp.recordSimple("swapaxes", out, []*Node{x}, func(dOut *tensor.Tensor) {
		if x.Grad == nil {
			return
		}
		// Swap the gradient back, then accumulate. A scratch tensor is needed
		// because the swap cannot be done in place.
		back := tensor.SwapAxes(dOut, i, j)
		be().Add(x.Grad, back)
	})
}

// Slice0 records selecting index i along the outermost axis, returning a tensor
// with that axis dropped.
//
// Attention uses it to split the fused QKV projection into its three parts. The
// outermost axis is the only one that can be sliced this cheaply: a slice along
// axis 0 of a row-major tensor is a contiguous block of memory, so both the
// forward copy and the backward scatter are single memcpy-shaped operations. A
// slice along any inner axis would be strided and need real index arithmetic —
// which is why the QKV layout is arranged to put the 3-way split outermost.
func (tp *Tape) Slice0(x *Node, i int) *Node {
	if x.Val.Dims() < 2 {
		panic("autograd: Slice0 needs at least 2 dimensions")
	}
	n := x.Val.Shape[0]
	if i < 0 || i >= n {
		panic(fmt.Sprintf("autograd: Slice0 index %d out of range for axis of length %d", i, n))
	}
	stride := x.Val.Len() / n
	out := tensor.New(x.Val.Shape[1:]...)
	copy(out.Data, x.Val.Data[i*stride:(i+1)*stride])

	return tp.recordSimple("slice0", out, []*Node{x}, func(dOut *tensor.Tensor) {
		if x.Grad == nil {
			return
		}
		dst := x.Grad.Data[i*stride : (i+1)*stride]
		for j, g := range dOut.Data {
			dst[j] += g
		}
	})
}

// Embed records gathering rows of a table by token id.
func (tp *Tape) Embed(table *Node, ids []int) *Node {
	out := tensor.New(len(ids), table.Val.Cols())
	be().Embed(out, table.Val, ids)
	return tp.recordSimple("embed", out, []*Node{table}, func(dOut *tensor.Tensor) {
		if table.Grad == nil {
			return
		}
		be().EmbedBackward(table.Grad, dOut, ids)
	})
}

// AddPositional records adding learned positional vectors, broadcast over the
// batch.
func (tp *Tape) AddPositional(x, table *Node, batch, seq int) *Node {
	out := x.Val.Clone()
	be().AddPositional(out, table.Val, batch, seq)
	return tp.recordSimple("addpos", out, []*Node{x, table}, func(dOut *tensor.Tensor) {
		if x.Grad != nil {
			be().Add(x.Grad, dOut)
		}
		if table.Grad != nil {
			be().AddPositionalBackward(table.Grad, dOut, batch, seq)
		}
	})
}

// GELU records the GELU activation.
func (tp *Tape) GELU(x *Node) *Node {
	out := tensor.New(x.Val.Shape...)
	be().GELU(out, x.Val)
	return tp.recordSimple("gelu", out, []*Node{x}, func(dOut *tensor.Tensor) {
		if x.Grad == nil {
			return
		}
		be().GELUBackward(x.Grad, x.Val, dOut)
	})
}

// SiLU records the SiLU activation.
func (tp *Tape) SiLU(x *Node) *Node {
	out := tensor.New(x.Val.Shape...)
	be().SiLU(out, x.Val)
	return tp.recordSimple("silu", out, []*Node{x}, func(dOut *tensor.Tensor) {
		if x.Grad == nil {
			return
		}
		be().SiLUBackward(x.Grad, x.Val, dOut)
	})
}

// Softmax records a row-wise softmax over the last dimension.
//
// The backward pass needs the softmax *output*, not its input, so the output
// tensor is what gets captured. Since it is also this node's Val, no extra
// retention is needed.
func (tp *Tape) Softmax(x *Node) *Node {
	out := x.Val.Clone()
	be().Softmax(out)
	return tp.recordSimple("softmax", out, []*Node{x}, func(dOut *tensor.Tensor) {
		if x.Grad == nil {
			return
		}
		be().SoftmaxBackward(x.Grad, out, dOut)
	})
}

// CausalMask records masking of future positions.
func (tp *Tape) CausalMask(x *Node) *Node {
	out := x.Val.Clone()
	be().CausalMask(out)
	return tp.recordSimple("causalmask", out, []*Node{x}, func(dOut *tensor.Tensor) {
		if x.Grad == nil {
			return
		}
		// Zero the future entries of a copy, then accumulate. Mutating dOut
		// directly would be cheaper but this node's gradient buffer may be
		// inspected by tests and gradcheck, so leave it intact.
		masked := dOut.Clone()
		be().CausalMaskBackward(masked)
		be().Add(x.Grad, masked)
	})
}

// RMSNorm records RMS normalisation scaled by a learned per-feature weight.
func (tp *Tape) RMSNorm(x, weight *Node, eps float32) *Node {
	out := tensor.New(x.Val.Shape...)
	invRMS := make([]float32, x.Val.Rows())
	be().RMSNorm(out, x.Val, weight.Val, eps, invRMS)
	return tp.recordSimple("rmsnorm", out, []*Node{x, weight}, func(dOut *tensor.Tensor) {
		dx, dw := x.Grad, weight.Grad
		if dx == nil && dw == nil {
			return
		}
		// The kernel writes both gradients together because they share the same
		// per-row scan. Supply scratch buffers for whichever is not wanted.
		if dx == nil {
			dx = tensor.New(x.Val.Shape...)
		}
		if dw == nil {
			dw = tensor.New(weight.Val.Shape...)
		}
		be().RMSNormBackward(dx, dw, x.Val, weight.Val, dOut, invRMS)
	})
}

// LayerNorm records mean-and-variance normalisation. bias may be nil.
func (tp *Tape) LayerNorm(x, weight, bias *Node, eps float32) *Node {
	out := tensor.New(x.Val.Shape...)
	rows := x.Val.Rows()
	mean := make([]float32, rows)
	invStd := make([]float32, rows)
	var biasVal *tensor.Tensor
	if bias != nil {
		biasVal = bias.Val
	}
	be().LayerNorm(out, x.Val, weight.Val, biasVal, eps, mean, invStd)

	inputs := []*Node{x, weight}
	if bias != nil {
		inputs = append(inputs, bias)
	}
	return tp.recordSimple("layernorm", out, inputs, func(dOut *tensor.Tensor) {
		dx, dw := x.Grad, weight.Grad
		var db *tensor.Tensor
		if bias != nil {
			db = bias.Grad
		}
		if dx == nil {
			dx = tensor.New(x.Val.Shape...)
		}
		if dw == nil {
			dw = tensor.New(weight.Val.Shape...)
		}
		be().LayerNormBackward(dx, dw, db, x.Val, weight.Val, dOut, mean, invStd)
	})
}

// Sum records a reduction of every element to a scalar.
func (tp *Tape) Sum(x *Node) *Node {
	out := tensor.New(1)
	out.Data[0] = float32(be().Sum(x.Val))
	return tp.recordSimple("sum", out, []*Node{x}, func(dOut *tensor.Tensor) {
		if x.Grad == nil {
			return
		}
		g := dOut.Data[0]
		for i := range x.Grad.Data {
			x.Grad.Data[i] += g
		}
	})
}

// Mean records the arithmetic mean of every element, as a scalar.
func (tp *Tape) Mean(x *Node) *Node {
	n := x.Val.Len()
	out := tensor.New(1)
	out.Data[0] = float32(be().Sum(x.Val) / float64(n))
	return tp.recordSimple("mean", out, []*Node{x}, func(dOut *tensor.Tensor) {
		if x.Grad == nil {
			return
		}
		g := dOut.Data[0] / float32(n)
		for i := range x.Grad.Data {
			x.Grad.Data[i] += g
		}
	})
}

// Project records the inner product of x with a fixed weight tensor, reducing to
// a scalar.
//
// This exists for gradient checking. Reducing with a plain Sum would give every
// element an upstream gradient of exactly 1, and an all-ones vector is invariant
// under permutation and transposition — so a backward pass that scrambled or
// transposed its output would still pass. Projecting onto random weights breaks
// that symmetry and makes such bugs visible.
func (tp *Tape) Project(x *Node, weights *tensor.Tensor) *Node {
	x.Val.MustSameShape(weights, "Project")
	var acc float64
	for i, v := range x.Val.Data {
		acc += float64(v) * float64(weights.Data[i])
	}
	out := tensor.New(1)
	out.Data[0] = float32(acc)
	return tp.recordSimple("project", out, []*Node{x}, func(dOut *tensor.Tensor) {
		if x.Grad == nil {
			return
		}
		g := dOut.Data[0]
		for i := range x.Grad.Data {
			x.Grad.Data[i] += g * weights.Data[i]
		}
	})
}

// Dropout records inverted dropout: during training a random fraction p of
// elements is zeroed and the rest scaled up by 1/(1-p).
//
// The scaling is what makes it "inverted", and it is the right choice because it
// keeps the expected activation magnitude unchanged, so evaluation needs no
// adjustment at all — Dropout simply becomes the identity. The alternative
// (scale at eval time) means the two paths differ, and forgetting to switch modes
// silently changes every activation.
func (tp *Tape) Dropout(x *Node, p float32, r RandSource) *Node {
	if !tp.Training || p <= 0 {
		// Not the identity node itself — we still return a distinct node so the
		// graph shape does not change between train and eval, which keeps
		// gradcheck and debugging consistent.
		out := x.Val.Clone()
		return tp.recordSimple("dropout(off)", out, []*Node{x}, func(dOut *tensor.Tensor) {
			if x.Grad != nil {
				be().Add(x.Grad, dOut)
			}
		})
	}
	if p >= 1 {
		panic("autograd: Dropout probability must be below 1; p=1 would discard the entire signal")
	}
	keep := 1 - p
	scale := 1 / keep
	mask := tensor.New(x.Val.Shape...)
	out := tensor.New(x.Val.Shape...)
	for i, v := range x.Val.Data {
		if r.Float32() < keep {
			mask.Data[i] = scale
			out.Data[i] = v * scale
		}
	}
	tp.retain(mask)
	return tp.recordSimple("dropout", out, []*Node{x}, func(dOut *tensor.Tensor) {
		if x.Grad == nil {
			return
		}
		for i, g := range dOut.Data {
			x.Grad.Data[i] += g * mask.Data[i]
		}
	})
}

// RandSource is the randomness Dropout needs. It is an interface so that tests
// can supply a deterministic or degenerate source, and so autograd does not
// depend on a concrete RNG type.
type RandSource interface {
	Float32() float32
}

// recordSimple wraps record for the common case where the backward closure only
// needs the output gradient.
func (tp *Tape) recordSimple(op string, val *tensor.Tensor, inputs []*Node, backward func(dOut *tensor.Tensor)) *Node {
	n := &Node{Val: val, Op: op, inputs: inputs}
	needsGrad := false
	for _, in := range inputs {
		if in != nil && in.RequiresGrad() {
			needsGrad = true
			break
		}
	}
	if needsGrad {
		n.Grad = tensor.New(val.Shape...)
		n.backward = func() { backward(n.Grad) }
		tp.nodes = append(tp.nodes, n)
	}
	return n
}
