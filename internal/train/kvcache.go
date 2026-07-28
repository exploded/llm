package train

import (
	"math"

	"github.com/exploded/llm/internal/autograd"
	"github.com/exploded/llm/internal/nn"
	"github.com/exploded/llm/internal/rng"
	"github.com/exploded/llm/internal/tensor"
)

// KVCache makes generation roughly constant-time per token instead of quadratic.
//
// # The problem it solves
//
// Without a cache, producing token N means running the whole model over all N
// preceding tokens — even though the keys and values for those positions were
// already computed when they were generated and have not changed since. Cost per
// token therefore grows linearly, and generating a full context costs O(N²).
// Concretely, at a 128-token context that is roughly 64x more work than necessary,
// which is the difference between a playground that feels instant and one that
// feels broken.
//
// The observation the cache exploits is that in a *causal* model, position i's key
// and value never depend on anything after i. So they can be computed once and
// kept. Only the query for the new token is fresh, and it attends over the stored
// keys and values.
//
// # Why this bypasses the autograd tape
//
// Generation needs no gradients, so this code works directly on tensors with plain
// loops rather than recording operations. Doing it through the tape would work but
// would allocate a graph per token for nothing. The cost is that this is a *second
// implementation* of the forward pass, which could drift from the first — hence
// TestKVCacheMatchesUncached, which asserts the two produce identical output. That
// test is not optional: a cache that silently diverges poisons every generation
// while the model itself looks fine.
//
// # The context-window wrinkle
//
// The model uses absolute learned positional embeddings, so a token's
// representation depends on where it sits in the window. When generation runs past
// the context length, the oldest token must be dropped — and every remaining token
// shifts down one position, invalidating its cached key and value. There is no
// cheap fix with absolute positions; this implementation rebuilds the cache at that
// boundary. Rotary embeddings would avoid it, which is a good argument for trying
// them, and is why PosEnc is a config option rather than baked in.
type KVCache struct {
	cfg nn.Config

	// k and v are per layer, laid out [head][position][headDim] so that one
	// head's history is contiguous and the attention dot products walk memory
	// sequentially.
	k [][]float32
	v [][]float32

	// pos is how many positions are cached.
	pos int

	// consumed is how many of the caller's ids have been folded into the cache.
	consumed int
}

// NewKVCache allocates a cache for a model configuration.
func NewKVCache(cfg nn.Config) *KVCache {
	c := &KVCache{cfg: cfg}
	perLayer := cfg.NHead * cfg.BlockSize * cfg.HeadDim()
	for i := 0; i < cfg.NLayer; i++ {
		c.k = append(c.k, make([]float32, perLayer))
		c.v = append(c.v, make([]float32, perLayer))
	}
	return c
}

// Reset clears the cache.
func (c *KVCache) Reset() {
	c.pos = 0
	c.consumed = 0
	for i := range c.k {
		for j := range c.k[i] {
			c.k[i][j] = 0
			c.v[i][j] = 0
		}
	}
}

// Next folds any unprocessed tokens from ids into the cache and returns the
// logits predicting the token after the last one.
func (c *KVCache) Next(m *nn.GPT, ids []int, r *rng.R) []float32 {
	// If the window has filled, rebuild from the most recent BlockSize tokens.
	// See the type comment: absolute positions make incremental eviction wrong.
	if c.pos >= c.cfg.BlockSize || c.consumed > len(ids) {
		c.Reset()
		start := 0
		if len(ids) > c.cfg.BlockSize {
			start = len(ids) - c.cfg.BlockSize
		}
		c.consumed = start
	}

	var logits []float32
	for c.consumed < len(ids) {
		if c.pos >= c.cfg.BlockSize {
			// Rebuilding mid-loop would be a bug; guard rather than corrupt.
			c.Reset()
			c.consumed = len(ids) - c.cfg.BlockSize
			if c.consumed < 0 {
				c.consumed = 0
			}
		}
		logits = c.step(m, ids[c.consumed])
		c.consumed++
		c.pos++
	}
	return logits
}

// step processes one token at the current position and returns its logits.
func (c *KVCache) step(m *nn.GPT, tokenID int) []float32 {
	cfg := c.cfg
	d := cfg.NEmbd
	head := cfg.HeadDim()
	p := c.pos

	// Token embedding plus the positional vector for this absolute position.
	x := make([]float32, d)
	copy(x, m.Embed.Val().Data[tokenID*d:(tokenID+1)*d])
	posRow := m.Pos.Val().Data[p*d : (p+1)*d]
	for i := range x {
		x[i] += posRow[i]
	}
	// Dropout is inactive during generation, so nothing to apply here.

	qkv := make([]float32, 3*d)
	scores := make([]float32, cfg.BlockSize)
	attnOut := make([]float32, d)
	normBuf := make([]float32, d)
	hidden := make([]float32, 4*d)

	for li, block := range m.Blocks {
		// --- attention sublayer ---
		applyNorm(normBuf, x, block.Norm1)
		linear(qkv, normBuf, block.Attn.QKV)

		kLayer, vLayer := c.k[li], c.v[li]
		scale := float32(1 / math.Sqrt(float64(head)))

		for h := 0; h < cfg.NHead; h++ {
			// The fused projection emits Q, then K, then V, each [heads, headDim].
			qOff := h * head
			kOff := d + h*head
			vOff := 2*d + h*head

			// Store this position's key and value.
			base := (h*cfg.BlockSize + p) * head
			copy(kLayer[base:base+head], qkv[kOff:kOff+head])
			copy(vLayer[base:base+head], qkv[vOff:vOff+head])

			// Attend over positions 0..p. Causality is automatic here: there is
			// nothing after p in the cache to attend to, so no mask is needed —
			// which is a nice property of incremental decoding and also why a bug
			// in the training-time mask would not show up in generation.
			headStart := h * cfg.BlockSize * head
			q := qkv[qOff : qOff+head]
			for j := 0; j <= p; j++ {
				kj := kLayer[headStart+j*head : headStart+(j+1)*head]
				var dot float32
				for t, qv := range q {
					dot += qv * kj[t]
				}
				scores[j] = dot * scale
			}
			softmaxInPlace(scores[:p+1])

			out := attnOut[h*head : (h+1)*head]
			for t := range out {
				out[t] = 0
			}
			for j := 0; j <= p; j++ {
				w := scores[j]
				vj := vLayer[headStart+j*head : headStart+(j+1)*head]
				for t, vv := range vj {
					out[t] += w * vv
				}
			}
		}

		proj := make([]float32, d)
		linear(proj, attnOut, block.Attn.Proj)
		for i := range x {
			x[i] += proj[i]
		}

		// --- feed-forward sublayer ---
		applyNorm(normBuf, x, block.Norm2)
		linear(hidden, normBuf, block.MLP.Up)
		switch cfg.Activation {
		case "silu":
			siluInPlace(hidden)
		default:
			geluInPlace(hidden)
		}
		down := make([]float32, d)
		linear(down, hidden, block.MLP.Down)
		for i := range x {
			x[i] += down[i]
		}
	}

	applyNorm(normBuf, x, m.FinalNorm)

	// Output projection: tied weights score against the embedding table itself.
	vocab := cfg.VocabSize
	logits := make([]float32, vocab)
	if m.Head != nil {
		linear(logits, normBuf, m.Head)
	} else {
		table := m.Embed.Val().Data
		for t := 0; t < vocab; t++ {
			row := table[t*d : (t+1)*d]
			var s float32
			for i, hv := range normBuf {
				s += hv * row[i]
			}
			logits[t] = s
		}
	}
	return logits
}

// linear computes out = W·x + b for a [out, in] weight.
func linear(out, x []float32, l *nn.Linear) {
	w := l.W.Val()
	in := w.Cols()
	rows := w.Rows()
	for o := 0; o < rows; o++ {
		row := w.Data[o*in : (o+1)*in]
		var s float32
		for i, xv := range x {
			s += xv * row[i]
		}
		out[o] = s
	}
	if l.B != nil {
		b := l.B.Val().Data
		for o := 0; o < rows; o++ {
			out[o] += b[o]
		}
	}
}

// applyNorm normalises a single row.
func applyNorm(dst, x []float32, n nn.Norm) {
	switch v := n.(type) {
	case *nn.RMSNorm:
		g := v.Gain.Val().Data
		var ss float64
		for _, f := range x {
			ss += float64(f) * float64(f)
		}
		inv := float32(1 / math.Sqrt(ss/float64(len(x))+float64(v.Eps)))
		for i, f := range x {
			dst[i] = f * inv * g[i]
		}
	case *nn.LayerNorm:
		g := v.Gain.Val().Data
		b := v.Bias.Val().Data
		var sum float64
		for _, f := range x {
			sum += float64(f)
		}
		mean := sum / float64(len(x))
		var ss float64
		for _, f := range x {
			dd := float64(f) - mean
			ss += dd * dd
		}
		inv := float32(1 / math.Sqrt(ss/float64(len(x))+float64(v.Eps)))
		mf := float32(mean)
		for i, f := range x {
			dst[i] = (f-mf)*inv*g[i] + b[i]
		}
	default:
		panic("train: unknown normalisation in KV cache")
	}
}

func softmaxInPlace(row []float32) {
	maxv := row[0]
	for _, v := range row[1:] {
		if v > maxv {
			maxv = v
		}
	}
	var sum float64
	for i, v := range row {
		e := math.Exp(float64(v - maxv))
		row[i] = float32(e)
		sum += e
	}
	inv := float32(1 / sum)
	for i := range row {
		row[i] *= inv
	}
}

func geluInPlace(x []float32) {
	const (
		sqrt2OverPi = 0.7978845608028654
		coeff       = 0.044715
	)
	for i, f := range x {
		v := float64(f)
		x[i] = float32(0.5 * v * (1 + math.Tanh(sqrt2OverPi*(v+coeff*v*v*v))))
	}
}

func siluInPlace(x []float32) {
	for i, f := range x {
		v := float64(f)
		x[i] = float32(v / (1 + math.Exp(-v)))
	}
}

// LogitsUncached computes the final-position logits by running the ordinary
// forward pass. Used by the equivalence test and as the fallback path.
func LogitsUncached(m *nn.GPT, ids []int, r *rng.R) []float32 {
	ctx := ids
	if len(ctx) > m.Cfg.BlockSize {
		ctx = ctx[len(ctx)-m.Cfg.BlockSize:]
	}
	tp := autograd.NewEvalTape()
	out := m.Forward(tp, ctx, 1, len(ctx), r)
	vocab := out.Val.Cols()
	return append([]float32(nil), out.Val.Data[(len(ctx)-1)*vocab:]...)
}

var _ = tensor.New
