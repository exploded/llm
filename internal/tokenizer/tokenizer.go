// Package tokenizer converts text to integer token ids and back.
//
// This is the layer the project is most designed to experiment with, so the
// interface is deliberately small and every implementation is interchangeable.
// Swapping a byte-level tokenizer for a 4096-merge BPE should be a one-line
// change, and the effect on compression, throughput and final model quality
// should be measurable rather than assumed.
//
// # The thing to understand about comparing tokenizers
//
// Cross-entropy loss per token is NOT comparable across tokenizers. A tokenizer
// with larger tokens carries more information per token, so it shows a higher
// per-token loss while being strictly better. Comparing raw losses produces
// confident and backwards conclusions.
//
// Everything must be normalised to bits per byte — see internal/metrics. This is
// the single most important fact in this package and the reason the benchmark
// command reports what it does.
package tokenizer

import (
	"fmt"
	"io"
	"sort"
	"strings"
)

// Tokenizer converts between text and token ids.
//
// Implementations must satisfy Decode(Encode(s)) == s for any input they claim to
// be lossless on. Byte-level and BPE are lossless; char-level is lossless over
// the alphabet it was trained on; word-level is explicitly lossy and reports so.
type Tokenizer interface {
	// Encode converts text to token ids.
	Encode(s string) []int

	// Decode converts token ids back to text.
	Decode(ids []int) string

	// VocabSize is the number of distinct ids, so ids are always in [0, VocabSize).
	VocabSize() int

	// Name identifies the tokenizer in benchmark output and checkpoints.
	Name() string

	// Lossless reports whether Decode(Encode(s)) == s for arbitrary input.
	Lossless() bool

	// TokenString renders one token for display, used by the tokenizer explorer.
	TokenString(id int) string

	// Specials returns the reserved special tokens.
	Specials() *SpecialTokens

	// Save writes the tokenizer so it can be reloaded with the model. A
	// checkpoint without its tokenizer is useless, since the ids would mean
	// something different.
	Save(w io.Writer) error
}

// Loader reconstructs a tokenizer from the bytes written by Save.
type Loader interface {
	Load(r io.Reader) error
}

// Special token names. These are reserved ids that never arise from ordinary
// text, which is what makes them usable as structural markers.
//
// The chat milestone depends on these: a conversation is rendered as
// <|user|>...<|end|><|assistant|>...<|end|>, and the model learns the structure
// from the markers. They must be excluded from BPE merges, or the trainer would
// happily merge parts of the marker text with surrounding characters and the
// marker would stop being atomic.
const (
	SpecialPad       = "<|pad|>"
	SpecialUnknown   = "<|unk|>"
	SpecialBOS       = "<|bos|>"
	SpecialEOS       = "<|eos|>"
	SpecialUser      = "<|user|>"
	SpecialAssistant = "<|assistant|>"
	SpecialEndTurn   = "<|end|>"
)

// ChatSpecials are the tokens the supervised fine-tuning stage needs.
func ChatSpecials() []string {
	return []string{SpecialUser, SpecialAssistant, SpecialEndTurn, SpecialBOS, SpecialEOS}
}

// SpecialTokens maps reserved marker strings to ids.
//
// Special ids are allocated at the *end* of the vocabulary rather than the start.
// That ordering is deliberate: it means adding chat markers to an existing
// tokenizer does not renumber any ordinary token, so a model pretrained without
// them can be fine-tuned with them by growing the embedding table rather than
// retraining from scratch.
type SpecialTokens struct {
	byName map[string]int
	byID   map[int]string
	base   int // first special id
}

// NewSpecialTokens allocates ids for names starting at base.
func NewSpecialTokens(base int, names []string) *SpecialTokens {
	s := &SpecialTokens{
		byName: make(map[string]int, len(names)),
		byID:   make(map[int]string, len(names)),
		base:   base,
	}
	for i, n := range names {
		s.byName[n] = base + i
		s.byID[base+i] = n
	}
	return s
}

// ID returns the id of a special token.
func (s *SpecialTokens) ID(name string) (int, bool) {
	if s == nil {
		return 0, false
	}
	id, ok := s.byName[name]
	return id, ok
}

// MustID returns the id of a special token, panicking if absent. Use where the
// token's presence is a precondition, such as rendering a chat template.
func (s *SpecialTokens) MustID(name string) int {
	id, ok := s.ID(name)
	if !ok {
		panic(fmt.Sprintf("tokenizer: special token %q is not present in this tokenizer; "+
			"it must be declared when the tokenizer is built", name))
	}
	return id
}

// Name returns the marker string for an id.
func (s *SpecialTokens) Name(id int) (string, bool) {
	if s == nil {
		return "", false
	}
	n, ok := s.byID[id]
	return n, ok
}

// IsSpecial reports whether an id is a special token.
func (s *SpecialTokens) IsSpecial(id int) bool {
	if s == nil {
		return false
	}
	_, ok := s.byID[id]
	return ok
}

// Count returns how many special tokens are defined.
func (s *SpecialTokens) Count() int {
	if s == nil {
		return 0
	}
	return len(s.byName)
}

// Names returns the special token names in id order.
func (s *SpecialTokens) Names() []string {
	if s == nil {
		return nil
	}
	out := make([]string, 0, len(s.byName))
	for n := range s.byName {
		out = append(out, n)
	}
	sort.Slice(out, func(i, j int) bool { return s.byName[out[i]] < s.byName[out[j]] })
	return out
}

// splitSpecials splits text around any special-token markers, returning
// alternating literal text and special ids.
//
// This runs before the tokenizer's own encoding so that a marker is always
// emitted as exactly one atomic id, never merged with neighbouring characters.
// Without it, "<|user|>Hi" would be byte-encoded and the marker would dissolve
// into ordinary tokens, destroying the structure the chat model relies on.
type specialSpan struct {
	text string // literal text, when id < 0
	id   int
}

func splitSpecials(s string, specials *SpecialTokens) []specialSpan {
	if specials == nil || specials.Count() == 0 {
		return []specialSpan{{text: s, id: -1}}
	}
	// Longest markers first, so that a marker which is a prefix of another cannot
	// shadow it.
	names := specials.Names()
	sort.Slice(names, func(i, j int) bool { return len(names[i]) > len(names[j]) })

	var out []specialSpan
	for len(s) > 0 {
		best, bestName := -1, ""
		for _, n := range names {
			if idx := strings.Index(s, n); idx >= 0 && (best < 0 || idx < best) {
				best, bestName = idx, n
			}
		}
		if best < 0 {
			out = append(out, specialSpan{text: s, id: -1})
			break
		}
		if best > 0 {
			out = append(out, specialSpan{text: s[:best], id: -1})
		}
		id, _ := specials.ID(bestName)
		out = append(out, specialSpan{id: id})
		s = s[best+len(bestName):]
	}
	return out
}

// Stats summarises a tokenizer's behaviour on a sample of text. This is what the
// benchmark table is built from.
type Stats struct {
	Name       string
	VocabSize  int
	Tokens     int
	Bytes      int
	Runes      int
	UnknownIDs int
	Lossless   bool
	Roundtrips bool
}

// BytesPerToken is the compression ratio: how many bytes of source text each
// token carries. Higher is better — it means fewer tokens for the same text, so
// a shorter sequence and less compute per unit of content.
func (s Stats) BytesPerToken() float64 {
	if s.Tokens == 0 {
		return 0
	}
	return float64(s.Bytes) / float64(s.Tokens)
}

// UnknownRate is the fraction of emitted tokens that were the unknown marker.
// Any nonzero value means information was destroyed at encode time, placing a
// hard floor on achievable loss that no amount of training can lower.
func (s Stats) UnknownRate() float64 {
	if s.Tokens == 0 {
		return 0
	}
	return float64(s.UnknownIDs) / float64(s.Tokens)
}

// Measure computes statistics for a tokenizer on a sample of text.
func Measure(t Tokenizer, text string) Stats {
	ids := t.Encode(text)
	st := Stats{
		Name:      t.Name(),
		VocabSize: t.VocabSize(),
		Tokens:    len(ids),
		Bytes:     len(text),
		Runes:     len([]rune(text)),
		Lossless:  t.Lossless(),
	}
	if unkID, ok := t.Specials().ID(SpecialUnknown); ok {
		for _, id := range ids {
			if id == unkID {
				st.UnknownIDs++
			}
		}
	}
	st.Roundtrips = t.Decode(ids) == text
	return st
}
