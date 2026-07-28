// Package autograd implements reverse-mode automatic differentiation over
// tensors.
//
// The central design decision is that the tape records whole-tensor operations,
// not individual scalars. A micrograd-style engine with one node per element is
// wonderfully simple to explain, but a single forward pass of even our toy model
// would allocate tens of millions of nodes and be unusably slow. Recording at
// tensor granularity means one node per operation — a few hundred per step —
// while the actual arithmetic stays inside the kernels from the tensor package,
// where it can be blocked and parallelised.
//
// The second decision is that a tape is per-forward-pass, cheap, and thrown
// away. Parameters live outside it as long-lived leaves, so their gradients
// accumulate into persistent buffers that the optimiser reads.
//
// # Why no topological sort
//
// Textbook reverse-mode AD builds a graph and topologically sorts it before
// traversing. We do not need to: operations are appended to the tape in the
// order they execute, and an operation cannot execute before its inputs exist.
// So the tape is *already* in topological order, and walking it backwards is a
// valid reverse topological order by construction. This is not a shortcut with
// caveats — it is exact, and it removes a whole category of graph-traversal bugs.
package autograd

import (
	"fmt"

	"github.com/exploded/llm/internal/tensor"
)

// Node is a value in the computation graph.
//
// A node is either a leaf (a parameter or an input, created by Leaf) or the
// result of an operation (created by a Tape method).
type Node struct {
	// Val is the forward value.
	Val *tensor.Tensor

	// Grad accumulates the derivative of the final scalar with respect to Val.
	// It is nil when the node does not require gradients.
	Grad *tensor.Tensor

	// Op names the producing operation, for debugging and graph dumps.
	Op string

	// inputs are the nodes this one was computed from. Held so that Backward
	// can reach them and so that a graph dump can be produced.
	inputs []*Node

	// backward propagates this node's Grad into its inputs' Grads. It must
	// *accumulate* (+=) rather than assign, because a node feeding several
	// consumers receives a contribution from each. It is nil for leaves and for
	// nodes that do not require gradients.
	backward func()

	// leaf marks parameters and inputs, whose Grad the optimiser reads and
	// which Tape.Backward must never attempt to propagate through.
	leaf bool
}

// RequiresGrad reports whether this node participates in the backward pass.
func (n *Node) RequiresGrad() bool { return n.Grad != nil }

// Shape returns the shape of the node's value.
func (n *Node) Shape() []int { return n.Val.Shape }

func (n *Node) String() string {
	return fmt.Sprintf("Node(%s, shape=%v, grad=%t)", n.Op, n.Val.Shape, n.RequiresGrad())
}

// Leaf creates a graph leaf from a tensor.
//
// Pass requiresGrad true for trainable parameters, false for inputs and
// constants. Leaves are created once and reused across many forward passes;
// their Grad buffers persist so the optimiser has somewhere to read from, which
// is also why ZeroGrad exists.
func Leaf(val *tensor.Tensor, requiresGrad bool) *Node {
	n := &Node{Val: val, Op: "leaf", leaf: true}
	if requiresGrad {
		n.Grad = tensor.New(val.Shape...)
	}
	return n
}

// Const is shorthand for a leaf that does not require gradients.
func Const(val *tensor.Tensor) *Node { return Leaf(val, false) }

// ZeroGrad clears the gradient buffers of the given nodes.
//
// This must be called before each backward pass. Forgetting it is one of the
// classic training bugs: gradients silently accumulate across steps, so the
// optimiser applies the sum of every gradient seen so far. The model still
// trains — badly, and in a way that looks like a bad learning rate rather than
// a bug.
func ZeroGrad(nodes ...*Node) {
	for _, n := range nodes {
		if n.Grad != nil {
			n.Grad.Zero()
		}
	}
}

// Tape records the operations of one forward pass.
type Tape struct {
	// nodes holds only non-leaf nodes, in execution order.
	nodes []*Node

	// Training controls train-versus-eval behaviour of ops that differ between
	// the two — currently Dropout. It is on the tape rather than being a global
	// so that evaluating the validation set mid-training cannot accidentally
	// leave the model in the wrong mode.
	Training bool

	// retained holds tensors that backward closures need but that are not the
	// Val of any node, such as the softmax probabilities saved by CrossEntropy.
	// Keeping them here documents that activation memory is a real cost, and
	// keeps them alive until Backward has run.
	retained []*tensor.Tensor
}

// NewTape returns an empty tape in training mode.
func NewTape() *Tape { return &Tape{Training: true} }

// NewEvalTape returns an empty tape in evaluation mode, where Dropout is a
// no-op.
func NewEvalTape() *Tape { return &Tape{Training: false} }

// Len returns the number of recorded operations, useful for asserting in tests
// that an op did or did not record anything.
func (tp *Tape) Len() int { return len(tp.nodes) }

// retain keeps a tensor alive for the backward pass.
func (tp *Tape) retain(t *tensor.Tensor) *tensor.Tensor {
	tp.retained = append(tp.retained, t)
	return t
}

// Backward computes the gradient of loss with respect to every leaf that
// requires one.
//
// loss must be a single scalar. This is not an arbitrary restriction: the
// derivative of a non-scalar with respect to a parameter is a Jacobian, not a
// gradient, and reverse-mode AD gets its efficiency precisely from starting at
// a scalar and propagating one vector backwards. If you want gradients of
// something vector-valued, reduce it to a scalar first — which is exactly what
// gradcheck's random projection does.
func (tp *Tape) Backward(loss *Node) {
	if loss.Val.Len() != 1 {
		panic(fmt.Sprintf("autograd: Backward requires a scalar loss, got shape %v with %d elements",
			loss.Val.Shape, loss.Val.Len()))
	}
	if loss.Grad == nil {
		panic("autograd: Backward called on a loss that does not require gradients; " +
			"no input to the graph had requiresGrad set")
	}

	// Seed: d(loss)/d(loss) = 1.
	loss.Grad.Data[0] = 1

	// Walk the tape in reverse. As explained in the package comment, tape order
	// is execution order, so this is already a valid reverse topological order
	// and every node's Grad is fully accumulated before we reach it.
	for i := len(tp.nodes) - 1; i >= 0; i-- {
		if fn := tp.nodes[i].backward; fn != nil {
			fn()
		}
	}
}

// Graph returns a human-readable dump of the recorded operations, for
// debugging an unexpected graph shape.
func (tp *Tape) Graph() string {
	s := fmt.Sprintf("Tape(%d ops, training=%t):\n", len(tp.nodes), tp.Training)
	for i, n := range tp.nodes {
		s += fmt.Sprintf("  %3d %-14s %v <-", i, n.Op, n.Val.Shape)
		for _, in := range n.inputs {
			if in == nil {
				s += " nil"
				continue
			}
			s += fmt.Sprintf(" %s%v", in.Op, in.Val.Shape)
		}
		s += "\n"
	}
	return s
}
