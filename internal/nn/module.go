// Package nn builds transformer components on top of the autograd engine.
//
// Every layer here is composed from the primitive ops in internal/autograd, which
// means every layer is covered by the gradient checks in that package plus the
// composed checks here. Nothing in this package computes a derivative by hand.
package nn

import (
	"fmt"
	"math"

	"github.com/exploded/llm/internal/autograd"
	"github.com/exploded/llm/internal/rng"
	"github.com/exploded/llm/internal/tensor"
)

// Param is a named trainable tensor.
//
// Naming matters more than it looks: the optimiser applies weight decay to some
// parameters and not others, checkpoints are keyed by name, and a gradient-norm
// report is unreadable without them. Deriving behaviour from a name is fragile in
// general, but here the alternative — threading flags through every constructor —
// is worse, so the naming convention is documented and tested instead.
type Param struct {
	Name string
	Node *autograd.Node
}

// Val returns the parameter's value tensor.
func (p Param) Val() *tensor.Tensor { return p.Node.Val }

// Grad returns the parameter's gradient tensor.
func (p Param) Grad() *tensor.Tensor { return p.Node.Grad }

// Size returns the number of scalars in the parameter.
func (p Param) Size() int { return p.Node.Val.Len() }

// Decays reports whether weight decay should apply to this parameter.
//
// Decay belongs on matrices that transform representations, and not on biases,
// normalisation gains, or embeddings. The reason is that decay expresses a prior
// that a transformation should be small unless the data says otherwise — which is
// sensible for a projection matrix, and actively wrong for a LayerNorm gain whose
// natural value is 1, or for an embedding whose magnitude carries meaning. Decaying
// everything is a common shortcut and it measurably hurts.
func (p Param) Decays() bool {
	switch {
	case endsWith(p.Name, ".bias"):
		return false
	case endsWith(p.Name, ".gain"):
		return false
	case endsWith(p.Name, ".embed"), endsWith(p.Name, ".pos"):
		return false
	}
	return true
}

func endsWith(s, suffix string) bool {
	return len(s) >= len(suffix) && s[len(s)-len(suffix):] == suffix
}

// Module is anything with trainable parameters.
type Module interface {
	Params() []Param
}

// CountParams totals the scalars across a parameter list.
func CountParams(ps []Param) int {
	n := 0
	for _, p := range ps {
		n += p.Size()
	}
	return n
}

// newParam allocates a parameter initialised from a normal distribution.
func newParam(name string, r *rng.R, stddev float32, shape ...int) Param {
	t := tensor.New(shape...)
	if stddev > 0 {
		r.Normal(t.Data, stddev)
	}
	return Param{Name: name, Node: autograd.Leaf(t, true)}
}

// newOnes allocates a parameter filled with ones, for normalisation gains.
func newOnes(name string, n int) Param {
	t := tensor.New(n)
	t.Fill(1)
	return Param{Name: name, Node: autograd.Leaf(t, true)}
}

// newZeros allocates a zeroed parameter, for biases.
func newZeros(name string, n int) Param {
	return Param{Name: name, Node: autograd.Leaf(tensor.New(n), true)}
}

// Linear is a matrix multiply with an optional bias.
//
// Weights are stored as [out, in] and applied with the transposed-B matmul rather
// than as [in, out] with a plain one. Both are correct; the layout matters because
// it decides which kernel runs. See the note in internal/tensor on why the
// transposed case is competitive — the point is that the choice is deliberate and
// measured rather than incidental.
type Linear struct {
	W    Param
	B    *Param // nil when the layer has no bias
	name string
}

// NewLinear creates a linear layer.
//
// stddev controls initialisation. Passing 0 selects 1/sqrt(in), which keeps the
// variance of activations roughly constant through the layer — too large and
// activations grow layer by layer until the softmax saturates, too small and the
// signal decays to nothing before it reaches the output.
func NewLinear(name string, in, out int, bias bool, stddev float32, r *rng.R) *Linear {
	if stddev == 0 {
		stddev = float32(1 / math.Sqrt(float64(in)))
	}
	l := &Linear{name: name, W: newParam(name+".weight", r, stddev, out, in)}
	if bias {
		b := newZeros(name+".bias", out)
		l.B = &b
	}
	return l
}

// Forward applies the layer, preserving any leading batch dimensions.
func (l *Linear) Forward(tp *autograd.Tape, x *autograd.Node) *autograd.Node {
	y := tp.MatMul(x, l.W.Node, tensor.TransB)
	if l.B != nil {
		y = tp.AddBias(y, l.B.Node)
	}
	return y
}

func (l *Linear) Params() []Param {
	if l.B == nil {
		return []Param{l.W}
	}
	return []Param{l.W, *l.B}
}

// RMSNorm normalises rows by their root-mean-square and applies a learned gain.
type RMSNorm struct {
	Gain Param
	Eps  float32
}

// NewRMSNorm creates an RMS normalisation layer.
func NewRMSNorm(name string, dim int) *RMSNorm {
	return &RMSNorm{Gain: newOnes(name+".gain", dim), Eps: 1e-5}
}

func (n *RMSNorm) Forward(tp *autograd.Tape, x *autograd.Node) *autograd.Node {
	return tp.RMSNorm(x, n.Gain.Node, n.Eps)
}

func (n *RMSNorm) Params() []Param { return []Param{n.Gain} }

// LayerNorm normalises rows to zero mean and unit variance, with a learned gain
// and bias. Kept alongside RMSNorm so the two can be compared by experiment.
type LayerNorm struct {
	Gain Param
	Bias Param
	Eps  float32
}

// NewLayerNorm creates a layer normalisation layer.
func NewLayerNorm(name string, dim int) *LayerNorm {
	return &LayerNorm{
		Gain: newOnes(name+".gain", dim),
		Bias: newZeros(name+".bias", dim),
		Eps:  1e-5,
	}
}

func (n *LayerNorm) Forward(tp *autograd.Tape, x *autograd.Node) *autograd.Node {
	return tp.LayerNorm(x, n.Gain.Node, n.Bias.Node, n.Eps)
}

func (n *LayerNorm) Params() []Param { return []Param{n.Gain, n.Bias} }

// Norm is either normalisation variant, selected by config.
type Norm interface {
	Module
	Forward(tp *autograd.Tape, x *autograd.Node) *autograd.Node
}

func newNorm(kind, name string, dim int) Norm {
	switch kind {
	case "", "rms":
		return NewRMSNorm(name, dim)
	case "layer":
		return NewLayerNorm(name, dim)
	default:
		panic(fmt.Sprintf("nn: unknown normalisation %q (want rms or layer)", kind))
	}
}
