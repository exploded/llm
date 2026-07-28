package train

import (
	"strings"

	"github.com/exploded/llm/internal/autograd"
	"github.com/exploded/llm/internal/nn"
	"github.com/exploded/llm/internal/rng"
	"github.com/exploded/llm/internal/sample"
	"github.com/exploded/llm/internal/tokenizer"
)

// GenerateConfig configures text generation.
type GenerateConfig struct {
	Prompt    string
	MaxTokens int
	Sampling  sample.Config

	// StopAt ends generation when any of these token ids is produced. Used by the
	// chat stage so a reply stops at the end-of-turn marker rather than rambling
	// on to fabricate the user's next message.
	StopAt []int

	// UseCache selects the KV-cached generation path.
	UseCache bool
}

// Generate produces text from a model.
//
// It returns the generated continuation only, not the prompt, so callers can
// display them differently.
func Generate(m *nn.GPT, tok tokenizer.Tokenizer, cfg GenerateConfig) string {
	var sb strings.Builder
	Stream(m, tok, cfg, func(piece string, id int) bool {
		sb.WriteString(piece)
		return true
	})
	return sb.String()
}

// Stream generates tokens one at a time, calling emit for each. Returning false
// from emit stops generation.
//
// Streaming is the primitive rather than an add-on because the playground and
// chat UI both want tokens as they appear — waiting for a whole response before
// showing anything makes a slow model feel broken. Generate is written in terms
// of this, not the other way round.
func Stream(m *nn.GPT, tok tokenizer.Tokenizer, cfg GenerateConfig, emit func(piece string, id int) bool) {
	if cfg.MaxTokens <= 0 {
		cfg.MaxTokens = 200
	}
	sampler := sample.New(cfg.Sampling)

	ids := tok.Encode(cfg.Prompt)
	if len(ids) == 0 {
		// An empty prompt still needs a starting token, or there is nothing to
		// condition on. Byte 10 is a newline, a natural sentence start.
		ids = []int{'\n'}
	}

	stop := make(map[int]bool, len(cfg.StopAt))
	for _, s := range cfg.StopAt {
		stop[s] = true
	}

	r := rng.New(cfg.Sampling.Seed)
	generated := make([]int, 0, cfg.MaxTokens)

	var cache *KVCache
	if cfg.UseCache {
		cache = NewKVCache(m.Cfg)
	}

	for i := 0; i < cfg.MaxTokens; i++ {
		// Context window: keep only the most recent BlockSize tokens.
		//
		// This is what lets generation continue past the context length at all. The
		// model simply cannot see further back, so the oldest tokens are dropped —
		// which is also why a long conversation eventually forgets its own opening.
		ctx := ids
		if len(ctx) > m.Cfg.BlockSize {
			ctx = ctx[len(ctx)-m.Cfg.BlockSize:]
		}

		var logits []float32
		if cache != nil {
			logits = cache.Next(m, ids, r)
		} else {
			tp := autograd.NewEvalTape()
			out := m.Forward(tp, ctx, 1, len(ctx), r)
			// Only the final position's logits predict the next token.
			vocab := out.Val.Cols()
			logits = out.Val.Data[(len(ctx)-1)*vocab:]
		}

		next := sampler.Sample(logits, generated)
		if stop[next] {
			return
		}

		ids = append(ids, next)
		generated = append(generated, next)

		// Decode incrementally.
		//
		// One token at a time is not always right: a multi-byte UTF-8 character can
		// span several BPE tokens, and decoding each alone yields replacement
		// characters. Decoding the whole generated run and emitting only what is
		// new is slightly wasteful but always correct.
		full := tok.Decode(generated)
		prev := tok.Decode(generated[:len(generated)-1])
		piece := strings.TrimPrefix(full, prev)

		if !emit(piece, next) {
			return
		}
	}
}
