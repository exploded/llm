package tokenizer

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"sort"
	"strings"
	"unicode/utf8"
)

// ---------------------------------------------------------------------------
// Byte level
// ---------------------------------------------------------------------------

// ByteLevel maps each byte to its own id. Vocabulary 256, plus any specials.
//
// This is the floor everything else is measured against. It needs no training, it
// is exactly lossless for any input including invalid UTF-8, and it never emits an
// unknown token — no text can surprise it.
//
// The cost is compression: one token per byte means the model must spend context
// and compute on characters rather than words, so a 128-token window holds only
// 128 characters. Every other tokenizer in this package is an attempt to buy
// compression, and the question is always what it costs in vocabulary size and
// unknown-token risk.
type ByteLevel struct {
	specials *SpecialTokens
}

// NewByteLevel returns a byte-level tokenizer with the given special tokens.
func NewByteLevel(specialNames []string) *ByteLevel {
	return &ByteLevel{specials: NewSpecialTokens(256, specialNames)}
}

func (b *ByteLevel) Name() string             { return "byte" }
func (b *ByteLevel) VocabSize() int           { return 256 + b.specials.Count() }
func (b *ByteLevel) Lossless() bool           { return true }
func (b *ByteLevel) Specials() *SpecialTokens { return b.specials }

func (b *ByteLevel) Encode(s string) []int {
	var out []int
	for _, span := range splitSpecials(s, b.specials) {
		if span.id >= 0 {
			out = append(out, span.id)
			continue
		}
		for i := 0; i < len(span.text); i++ {
			out = append(out, int(span.text[i]))
		}
	}
	return out
}

func (b *ByteLevel) Decode(ids []int) string {
	var sb strings.Builder
	for _, id := range ids {
		if name, ok := b.specials.Name(id); ok {
			sb.WriteString(name)
			continue
		}
		if id >= 0 && id < 256 {
			sb.WriteByte(byte(id))
		}
	}
	return sb.String()
}

func (b *ByteLevel) TokenString(id int) string {
	if name, ok := b.specials.Name(id); ok {
		return name
	}
	return renderByte(byte(id))
}

func (b *ByteLevel) Save(w io.Writer) error {
	return writeHeader(w, "byte", b.specials.Names())
}

// ---------------------------------------------------------------------------
// Character level
// ---------------------------------------------------------------------------

// Char maps each distinct Unicode rune observed during training to an id.
//
// This is the classic Shakespeare-model tokenizer, and it is a genuinely useful
// baseline because published char-level results give us an external number to
// check against. Its vocabulary is tiny (~65 for Shakespeare), which makes the
// output projection cheap.
//
// Unlike byte level it can fail: a rune not seen in training becomes unknown, and
// that information is gone for good. Whether that matters depends entirely on the
// corpus — for Shakespeare it never happens, for Wikipedia it happens constantly.
type Char struct {
	runes    []rune
	index    map[rune]int
	unkID    int
	specials *SpecialTokens
}

// TrainChar builds a character tokenizer from a corpus.
func TrainChar(corpus string, specialNames []string) *Char {
	seen := make(map[rune]bool)
	for _, r := range corpus {
		seen[r] = true
	}
	runes := make([]rune, 0, len(seen))
	for r := range seen {
		runes = append(runes, r)
	}
	// Sorted so the vocabulary is deterministic: map iteration order is random in
	// Go, and an id assignment that varied run to run would make checkpoints
	// incompatible with themselves.
	sort.Slice(runes, func(i, j int) bool { return runes[i] < runes[j] })

	c := &Char{runes: runes, index: make(map[rune]int, len(runes))}
	for i, r := range runes {
		c.index[r] = i
	}
	c.unkID = len(runes)
	names := append([]string{SpecialUnknown}, specialNames...)
	c.specials = NewSpecialTokens(len(runes), names)
	return c
}

func (c *Char) Name() string             { return "char" }
func (c *Char) VocabSize() int           { return len(c.runes) + c.specials.Count() }
func (c *Char) Lossless() bool           { return false }
func (c *Char) Specials() *SpecialTokens { return c.specials }

func (c *Char) Encode(s string) []int {
	var out []int
	for _, span := range splitSpecials(s, c.specials) {
		if span.id >= 0 {
			out = append(out, span.id)
			continue
		}
		for _, r := range span.text {
			if id, ok := c.index[r]; ok {
				out = append(out, id)
			} else {
				out = append(out, c.unkID)
			}
		}
	}
	return out
}

func (c *Char) Decode(ids []int) string {
	var sb strings.Builder
	for _, id := range ids {
		switch {
		case id >= 0 && id < len(c.runes):
			sb.WriteRune(c.runes[id])
		default:
			if name, ok := c.specials.Name(id); ok {
				sb.WriteString(name)
			}
		}
	}
	return sb.String()
}

func (c *Char) TokenString(id int) string {
	if id >= 0 && id < len(c.runes) {
		return string(c.runes[id])
	}
	if name, ok := c.specials.Name(id); ok {
		return name
	}
	return "?"
}

func (c *Char) Save(w io.Writer) error {
	if err := writeHeader(w, "char", c.specials.Names()); err != nil {
		return err
	}
	bw := bufio.NewWriter(w)
	if err := binary.Write(bw, binary.LittleEndian, int32(len(c.runes))); err != nil {
		return err
	}
	for _, r := range c.runes {
		if err := binary.Write(bw, binary.LittleEndian, int32(r)); err != nil {
			return err
		}
	}
	return bw.Flush()
}

// ---------------------------------------------------------------------------
// Word level
// ---------------------------------------------------------------------------

// Word maps the most frequent whole words to ids, with everything else unknown.
//
// This is included precisely because it fails in an instructive way. Word-level
// tokenization gives the best compression of any scheme here — several bytes per
// token — but it is fundamentally broken for language modelling:
//
//   - The vocabulary must be enormous to cover a real corpus, and the embedding
//     table and output projection both scale with it.
//   - Whatever the size, the tail is infinite. Rare words, names, numbers and
//     typos all collapse to a single unknown token, and that information is
//     destroyed at encode time. No amount of training recovers it.
//   - It cannot generate a word it has never seen, ever.
//
// Running the benchmark with this alongside BPE makes the trade concrete: watch
// the unknown rate climb as the vocabulary shrinks, and note that the resulting
// bits-per-byte figure is not even comparable, because the tokenizer has already
// thrown away part of the text it was asked to model.
type Word struct {
	words    []string
	index    map[string]int
	unkID    int
	specials *SpecialTokens
}

// TrainWord builds a word tokenizer keeping the maxVocab most frequent words.
func TrainWord(corpus string, maxVocab int, specialNames []string) *Word {
	counts := make(map[string]int)
	for _, tok := range splitWords(corpus) {
		counts[tok]++
	}
	type wc struct {
		w string
		c int
	}
	all := make([]wc, 0, len(counts))
	for w, c := range counts {
		all = append(all, wc{w, c})
	}
	// Sort by frequency, then lexically to break ties deterministically.
	sort.Slice(all, func(i, j int) bool {
		if all[i].c != all[j].c {
			return all[i].c > all[j].c
		}
		return all[i].w < all[j].w
	})
	if maxVocab > 0 && len(all) > maxVocab {
		all = all[:maxVocab]
	}

	w := &Word{index: make(map[string]int, len(all))}
	for i, e := range all {
		w.words = append(w.words, e.w)
		w.index[e.w] = i
	}
	w.unkID = len(w.words)
	names := append([]string{SpecialUnknown}, specialNames...)
	w.specials = NewSpecialTokens(len(w.words), names)
	return w
}

func (w *Word) Name() string             { return "word" }
func (w *Word) VocabSize() int           { return len(w.words) + w.specials.Count() }
func (w *Word) Lossless() bool           { return false }
func (w *Word) Specials() *SpecialTokens { return w.specials }

func (w *Word) Encode(s string) []int {
	var out []int
	for _, span := range splitSpecials(s, w.specials) {
		if span.id >= 0 {
			out = append(out, span.id)
			continue
		}
		for _, tok := range splitWords(span.text) {
			if id, ok := w.index[tok]; ok {
				out = append(out, id)
			} else {
				out = append(out, w.unkID)
			}
		}
	}
	return out
}

func (w *Word) Decode(ids []int) string {
	var sb strings.Builder
	for _, id := range ids {
		switch {
		case id >= 0 && id < len(w.words):
			sb.WriteString(w.words[id])
		case id == w.unkID:
			sb.WriteString(SpecialUnknown)
		default:
			if name, ok := w.specials.Name(id); ok {
				sb.WriteString(name)
			}
		}
	}
	return sb.String()
}

func (w *Word) TokenString(id int) string {
	if id >= 0 && id < len(w.words) {
		return w.words[id]
	}
	if name, ok := w.specials.Name(id); ok {
		return name
	}
	return SpecialUnknown
}

func (w *Word) Save(wr io.Writer) error {
	if err := writeHeader(wr, "word", w.specials.Names()); err != nil {
		return err
	}
	bw := bufio.NewWriter(wr)
	if err := binary.Write(bw, binary.LittleEndian, int32(len(w.words))); err != nil {
		return err
	}
	for _, s := range w.words {
		if err := writeString(bw, s); err != nil {
			return err
		}
	}
	return bw.Flush()
}

// splitWords splits text into word and non-word runs, keeping every character so
// that decoding can concatenate the pieces back together.
//
// Whitespace is attached to the *front* of the following word rather than emitted
// separately. That single decision is what makes the scheme reversible by plain
// concatenation: "the cat" becomes ["the", " cat"], and joining them restores the
// space. Emitting " " as its own token would work too but doubles the sequence
// length for no benefit.
func splitWords(s string) []string {
	var out []string
	i := 0
	for i < len(s) {
		start := i
		// Consume leading whitespace.
		for i < len(s) && isSpaceByte(s[i]) {
			i++
		}
		// A run of whitespace at the very end is its own token.
		if i >= len(s) {
			out = append(out, s[start:i])
			break
		}
		r, size := utf8.DecodeRuneInString(s[i:])
		switch {
		case isWordRune(r):
			for i < len(s) {
				r2, sz := utf8.DecodeRuneInString(s[i:])
				if !isWordRune(r2) {
					break
				}
				i += sz
			}
		default:
			// Punctuation and symbols: one token each, so that a run like "!!!"
			// does not become a single rare token.
			i += size
		}
		out = append(out, s[start:i])
	}
	return out
}

func isSpaceByte(b byte) bool {
	return b == ' ' || b == '\t' || b == '\n' || b == '\r' || b == '\v' || b == '\f'
}

func isWordRune(r rune) bool {
	return r == '\'' ||
		(r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') ||
		(r >= '0' && r <= '9') ||
		r > 127 // treat all non-ASCII as word characters
}

// ---------------------------------------------------------------------------
// Serialisation helpers
// ---------------------------------------------------------------------------

const magic = "LLMTOK01"

func writeHeader(w io.Writer, kind string, specials []string) error {
	if _, err := io.WriteString(w, magic); err != nil {
		return err
	}
	if err := writeString(w, kind); err != nil {
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, int32(len(specials))); err != nil {
		return err
	}
	for _, s := range specials {
		if err := writeString(w, s); err != nil {
			return err
		}
	}
	return nil
}

func writeString(w io.Writer, s string) error {
	if err := binary.Write(w, binary.LittleEndian, int32(len(s))); err != nil {
		return err
	}
	_, err := io.WriteString(w, s)
	return err
}

func readString(r io.Reader) (string, error) {
	var n int32
	if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
		return "", err
	}
	if n < 0 || n > 1<<20 {
		return "", fmt.Errorf("tokenizer: implausible string length %d in file", n)
	}
	buf := make([]byte, n)
	if _, err := io.ReadFull(r, buf); err != nil {
		return "", err
	}
	return string(buf), nil
}

// renderByte shows a byte readably, for the tokenizer explorer.
func renderByte(b byte) string {
	switch b {
	case '\n':
		return "\\n"
	case '\t':
		return "\\t"
	case '\r':
		return "\\r"
	case ' ':
		return "␣"
	}
	if b < 32 || b >= 127 {
		return fmt.Sprintf("\\x%02x", b)
	}
	return string(rune(b))
}
