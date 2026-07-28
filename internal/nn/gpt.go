package nn

import (
	"fmt"
	"math"

	"github.com/exploded/llm/internal/autograd"
	"github.com/exploded/llm/internal/rng"
	"github.com/exploded/llm/internal/tensor"
)

// Config describes a model.
type Config struct {
	VocabSize int
	BlockSize int // context length
	NLayer    int
	NHead     int
	NEmbd     int

	Dropout float32

	// TieWeights shares the token embedding table with the output projection.
	//
	// The two are the same shape — [vocab, embd] — and there is a real argument
	// they should be the same matrix: the embedding maps a token to a vector, the
	// output projection scores a vector against every token, and a token's
	// "meaning" ought to be one thing. Practically it removes vocab*embd
	// parameters, which for a small model with a large vocabulary is most of the
	// model. Worth measuring both ways.
	TieWeights bool

	// Norm selects "rms" or "layer".
	Norm string

	// Activation selects "gelu" or "silu".
	Activation string
}

// DefaultConfig returns the toy configuration: ~1.2M parameters excluding
// embeddings, which trains on Shakespeare in minutes on a CPU.
func DefaultConfig(vocabSize int) Config {
	return Config{
		VocabSize:  vocabSize,
		BlockSize:  128,
		NLayer:     4,
		NHead:      4,
		NEmbd:      128,
		Dropout:    0.1,
		TieWeights: true,
		Norm:       "rms",
		Activation: "gelu",
	}
}

func (c Config) validate() {
	if c.NEmbd%c.NHead != 0 {
		panic(fmt.Sprintf("nn: NEmbd %d must be divisible by NHead %d so heads have equal width",
			c.NEmbd, c.NHead))
	}
	if c.VocabSize <= 0 || c.BlockSize <= 0 || c.NLayer <= 0 {
		panic(fmt.Sprintf("nn: invalid config %+v", c))
	}
}

// HeadDim is the width of a single attention head.
func (c Config) HeadDim() int { return c.NEmbd / c.NHead }

// Attention is multi-head causal self-attention.
//
// The whole operation, for one head:
//
//	scores = Q·Kᵀ / sqrt(head_dim)     [seq, seq]
//	scores = causal_mask(scores)
//	probs  = softmax(scores)
//	out    = probs·V                   [seq, head_dim]
//
// It is composed from primitive autograd ops rather than written as one fused
// kernel. That is slower, and it is the right first choice: every intermediate is
// separately gradient-checkable, and TestAttentionGradients verifies the whole
// composition. A fused kernel is a later optimisation to be validated against
// this one.
type Attention struct {
	QKV  *Linear // one projection producing Q, K and V together
	Proj *Linear
	cfg  Config
	name string
}

// NewAttention creates an attention block.
//
// Q, K and V come from a single [3*NEmbd, NEmbd] projection rather than three
// separate ones. Mathematically identical, but it turns three thin matmuls into
// one wide one — and matmul throughput improves substantially with width, since
// the fixed costs of the kernel are amortised over more work.
func NewAttention(name string, cfg Config, r *rng.R) *Attention {
	// Residual projections are initialised smaller, scaled by 1/sqrt(2*NLayer).
	//
	// Every layer adds its output into the residual stream, so without this the
	// stream's variance grows linearly with depth and the final activations are
	// large enough to saturate the output softmax before training starts. The GPT-2
	// scheme scales down the layers that write into the residual so the sum stays
	// well-conditioned at any depth.
	residualStd := float32(0.02 / math.Sqrt(2*float64(cfg.NLayer)))
	return &Attention{
		QKV:  NewLinear(name+".qkv", cfg.NEmbd, 3*cfg.NEmbd, true, 0.02, r),
		Proj: NewLinear(name+".proj", cfg.NEmbd, cfg.NEmbd, true, residualStd, r),
		cfg:  cfg,
		name: name,
	}
}

// Forward runs attention over x, shaped [batch, seq, embd].
func (a *Attention) Forward(tp *autograd.Tape, x *autograd.Node, batch, seq int, r autograd.RandSource) *autograd.Node {
	cfg := a.cfg
	head := cfg.HeadDim()

	qkv := a.QKV.Forward(tp, x) // [batch*seq, 3*embd]

	// Split into Q, K and V.
	//
	// The projection emits them concatenated along the feature axis, so features
	// [0,embd) are Q, [embd,2embd) are K, and the rest V. Slicing that directly
	// would be strided and awkward; instead reshape so the 3-way split becomes an
	// axis, move it outermost, and take contiguous slices.
	qkv = tp.Reshape(qkv, batch*seq, 3, cfg.NEmbd)
	qkv = tp.SwapAxes(qkv, 0, 1) // [3, batch*seq, embd]

	// Reshape each part to [batch, heads, seq, head] so that one head's
	// [seq, head] matrix is contiguous and can be multiplied independently.
	prepare := func(i int) *autograd.Node {
		t := tp.Slice0(qkv, i) // [batch*seq, embd]
		t = tp.Reshape(t, batch, seq, cfg.NHead, head)
		return tp.SwapAxes(t, 1, 2) // [batch, heads, seq, head]
	}
	q, k, v := prepare(0), prepare(1), prepare(2)

	// Scale by 1/sqrt(head_dim).
	//
	// Without it, the dot product of two random head-dim vectors has variance
	// proportional to head_dim, so scores grow with head width, softmax saturates,
	// and its gradient vanishes. The scaling makes score variance independent of
	// head size — which is what allows head width to be a free hyperparameter.
	scale := float32(1 / math.Sqrt(float64(head)))

	scores := tp.BatchMatMul(q, k, tensor.TransB) // [batch, heads, seq, seq]
	scores = tp.Scale(scores, scale)
	scores = tp.CausalMask(scores)
	probs := tp.Softmax(scores)
	probs = tp.Dropout(probs, cfg.Dropout, r)

	out := tp.BatchMatMul(probs, v, 0) // [batch, heads, seq, head]
	out = tp.SwapAxes(out, 1, 2)       // [batch, seq, heads, head]
	out = tp.Reshape(out, batch*seq, cfg.NEmbd)

	out = a.Proj.Forward(tp, out)
	return tp.Dropout(out, cfg.Dropout, r)
}

func (a *Attention) Params() []Param {
	return append(a.QKV.Params(), a.Proj.Params()...)
}

// MLP is the position-wise feed-forward network: expand 4x, apply a
// nonlinearity, project back.
//
// The 4x expansion is conventional rather than derived. It is where most of a
// transformer's parameters live — two [4d, d] matrices against attention's
// four [d, d] — so it is a natural place to experiment with the ratio.
type MLP struct {
	Up   *Linear
	Down *Linear
	cfg  Config
}

// NewMLP creates the feed-forward block.
func NewMLP(name string, cfg Config, r *rng.R) *MLP {
	residualStd := float32(0.02 / math.Sqrt(2*float64(cfg.NLayer)))
	hidden := 4 * cfg.NEmbd
	return &MLP{
		Up:   NewLinear(name+".up", cfg.NEmbd, hidden, true, 0.02, r),
		Down: NewLinear(name+".down", hidden, cfg.NEmbd, true, residualStd, r),
		cfg:  cfg,
	}
}

func (m *MLP) Forward(tp *autograd.Tape, x *autograd.Node, r autograd.RandSource) *autograd.Node {
	h := m.Up.Forward(tp, x)
	switch m.cfg.Activation {
	case "", "gelu":
		h = tp.GELU(h)
	case "silu":
		h = tp.SiLU(h)
	default:
		panic(fmt.Sprintf("nn: unknown activation %q", m.cfg.Activation))
	}
	h = m.Down.Forward(tp, h)
	return tp.Dropout(h, m.cfg.Dropout, r)
}

func (m *MLP) Params() []Param { return append(m.Up.Params(), m.Down.Params()...) }

// Block is one transformer layer: pre-norm attention and MLP, each with a
// residual connection.
//
// Pre-norm — normalising the input to each sublayer rather than the output of the
// residual sum — is the arrangement that makes deep transformers trainable without
// a learning-rate warmup gymnastics. It leaves an unnormalised path from input to
// output through the residual adds, so gradients reach early layers undiminished.
// The original post-norm arrangement puts a normalisation on that path, which
// attenuates the gradient at every layer.
type Block struct {
	Norm1 Norm
	Attn  *Attention
	Norm2 Norm
	MLP   *MLP
}

// NewBlock creates a transformer block.
func NewBlock(name string, cfg Config, r *rng.R) *Block {
	return &Block{
		Norm1: newNorm(cfg.Norm, name+".norm1", cfg.NEmbd),
		Attn:  NewAttention(name+".attn", cfg, r),
		Norm2: newNorm(cfg.Norm, name+".norm2", cfg.NEmbd),
		MLP:   NewMLP(name+".mlp", cfg, r),
	}
}

func (b *Block) Forward(tp *autograd.Tape, x *autograd.Node, batch, seq int, r autograd.RandSource) *autograd.Node {
	x = tp.Add(x, b.Attn.Forward(tp, b.Norm1.Forward(tp, x), batch, seq, r))
	x = tp.Add(x, b.MLP.Forward(tp, b.Norm2.Forward(tp, x), r))
	return x
}

func (b *Block) Params() []Param {
	var ps []Param
	ps = append(ps, b.Norm1.Params()...)
	ps = append(ps, b.Attn.Params()...)
	ps = append(ps, b.Norm2.Params()...)
	ps = append(ps, b.MLP.Params()...)
	return ps
}

// GPT is the full decoder-only transformer.
type GPT struct {
	Cfg Config

	Embed     Param // [vocab, embd]
	Pos       Param // [blockSize, embd]
	Blocks    []*Block
	FinalNorm Norm
	Head      *Linear // nil when weights are tied
}

// NewGPT builds a model with deterministic initialisation.
func NewGPT(cfg Config, seed uint64) *GPT {
	cfg.validate()
	r := rng.New(seed)

	m := &GPT{
		Cfg:   cfg,
		Embed: newParam("tok.embed", r, 0.02, cfg.VocabSize, cfg.NEmbd),
		Pos:   newParam("pos.pos", r, 0.02, cfg.BlockSize, cfg.NEmbd),
	}
	for i := 0; i < cfg.NLayer; i++ {
		m.Blocks = append(m.Blocks, NewBlock(fmt.Sprintf("block%d", i), cfg, r))
	}
	m.FinalNorm = newNorm(cfg.Norm, "final", cfg.NEmbd)
	if !cfg.TieWeights {
		m.Head = NewLinear("head", cfg.NEmbd, cfg.VocabSize, false, 0.02, r)
	}
	return m
}

// Forward runs the model over a batch of token ids and returns logits shaped
// [batch*seq, vocab].
//
// ids must contain batch*seq entries in row-major order.
func (m *GPT) Forward(tp *autograd.Tape, ids []int, batch, seq int, r autograd.RandSource) *autograd.Node {
	if len(ids) != batch*seq {
		panic(fmt.Sprintf("nn: got %d ids for batch %d x seq %d", len(ids), batch, seq))
	}
	if seq > m.Cfg.BlockSize {
		panic(fmt.Sprintf("nn: sequence length %d exceeds the context window %d", seq, m.Cfg.BlockSize))
	}

	x := tp.Embed(m.Embed.Node, ids)
	x = tp.AddPositional(x, m.Pos.Node, batch, seq)
	x = tp.Dropout(x, m.Cfg.Dropout, r)

	for _, b := range m.Blocks {
		x = b.Forward(tp, x, batch, seq, r)
	}
	x = m.FinalNorm.Forward(tp, x)

	if m.Head != nil {
		return m.Head.Forward(tp, x)
	}
	// Tied weights: score against the embedding table itself.
	return tp.MatMul(x, m.Embed.Node, tensor.TransB)
}

// Params returns every trainable parameter.
func (m *GPT) Params() []Param {
	ps := []Param{m.Embed, m.Pos}
	for _, b := range m.Blocks {
		ps = append(ps, b.Params()...)
	}
	ps = append(ps, m.FinalNorm.Params()...)
	if m.Head != nil {
		ps = append(ps, m.Head.Params()...)
	}
	return ps
}

// NumParams returns the total trainable scalar count.
func (m *GPT) NumParams() int { return CountParams(m.Params()) }

// Describe returns a human-readable parameter breakdown.
func (m *GPT) Describe() string {
	ps := m.Params()
	total := CountParams(ps)
	embed := m.Embed.Size() + m.Pos.Size()
	s := fmt.Sprintf("GPT: %d layers, %d heads, %d embd, %d context, vocab %d\n",
		m.Cfg.NLayer, m.Cfg.NHead, m.Cfg.NEmbd, m.Cfg.BlockSize, m.Cfg.VocabSize)
	s += fmt.Sprintf("  parameters      %s total\n", humanCount(total))
	s += fmt.Sprintf("  embeddings      %s (%.0f%%)\n", humanCount(embed), 100*float64(embed)/float64(total))
	s += fmt.Sprintf("  transformer     %s\n", humanCount(total-embed))
	s += fmt.Sprintf("  weight tying    %v\n", m.Cfg.TieWeights)
	s += fmt.Sprintf("  normalisation   %s\n", orDefault(m.Cfg.Norm, "rms"))
	s += fmt.Sprintf("  activation      %s\n", orDefault(m.Cfg.Activation, "gelu"))
	return s
}

func orDefault(s, d string) string {
	if s == "" {
		return d
	}
	return s
}

func humanCount(n int) string {
	switch {
	case n >= 1_000_000:
		return fmt.Sprintf("%.2fM", float64(n)/1e6)
	case n >= 1_000:
		return fmt.Sprintf("%.1fk", float64(n)/1e3)
	}
	return fmt.Sprintf("%d", n)
}
