package tokenizer

import (
	"bufio"
	"container/heap"
	"encoding/binary"
	"fmt"
	"io"
	"sort"
	"strings"
)

// Byte-pair encoding.
//
// BPE starts from raw bytes and repeatedly merges the most frequent adjacent
// pair into a new symbol. After N merges the vocabulary is 256 + N, and common
// sequences ("the", " and", "ing") have become single tokens while anything
// unusual still decomposes to bytes. That is the property that makes it the right
// answer: it gets word-level compression on common text without word-level's
// fatal unknown-token problem, because there is always a byte-level fallback.
//
// # Why the training loop is written this way
//
// The naive implementation — recount every adjacent pair in the whole corpus,
// pick the best, merge, repeat — is O(merges × corpus). For 1 MB and 1024 merges
// that is a billion operations per run, which makes the experiment we actually
// want to run (sweep the merge count, compare the results) impractically slow.
//
// Three things make it fast enough to iterate on:
//
//  1. Work on unique words with counts, not on the corpus. Shakespeare is 1.1 MB
//     but has only about 25k distinct words, so this alone is a ~40x reduction
//     and it is exact, not an approximation.
//  2. Maintain pair counts incrementally. Merging a pair only changes the counts
//     of pairs adjacent to the merged positions, so there is no reason to rescan.
//  3. Keep the best pair in a heap with lazy invalidation, rather than scanning
//     the count map each round.
type BPE struct {
	// merges in application order. Rank is the index, and lower rank means the
	// merge was learned earlier and therefore applies first.
	merges []Merge

	// rank maps a symbol pair to its merge order, for fast encoding.
	rank map[[2]int]int

	// vocab maps a token id to the literal bytes it expands to.
	vocab [][]byte

	preTokenize bool
	specials    *SpecialTokens

	// cache memoises encoding of individual pre-tokens. Real text repeats words
	// constantly, so this turns most of encoding into a map lookup.
	cache map[string][]int
}

// Merge records that pair (A, B) becomes token New.
type Merge struct {
	A, B, New int
}

// BPEConfig configures training.
type BPEConfig struct {
	// NumMerges is how many merge rules to learn. Vocabulary is 256 + NumMerges
	// plus specials.
	NumMerges int

	// PreTokenize splits text on word boundaries before training, so a merge can
	// never span a word boundary.
	//
	// This is one of the most interesting knobs in the project. With it off, BPE
	// will happily learn a token for "e t" or ". T" — merges that cross word
	// boundaries and encode nothing linguistically meaningful, wasting vocabulary
	// on sequences that only pay off in the exact contexts seen in training. With
	// it on, every token stays within a word, and the vocabulary is spent on
	// morphology instead. Try both and compare bits-per-byte.
	PreTokenize bool

	// SpecialNames are reserved markers, excluded from merges.
	SpecialNames []string

	// MinPairCount stops merging when the best remaining pair is rarer than this.
	// Merging a pair that occurs twice creates a token that will essentially never
	// be used again, wasting an embedding row.
	MinPairCount int

	// Verbose prints merge progress.
	Verbose io.Writer
}

// TrainBPE learns merge rules from a corpus.
func TrainBPE(corpus string, cfg BPEConfig) *BPE {
	if cfg.MinPairCount <= 0 {
		cfg.MinPairCount = 2
	}

	b := &BPE{
		rank:        make(map[[2]int]int, cfg.NumMerges),
		preTokenize: cfg.PreTokenize,
		cache:       make(map[string][]int),
	}
	// Base vocabulary: one token per byte value.
	b.vocab = make([][]byte, 256)
	for i := range b.vocab {
		b.vocab[i] = []byte{byte(i)}
	}

	words := buildWordList(corpus, cfg.PreTokenize)
	counts, index := initialPairCounts(words)

	// A max-heap over pair counts, with lazy invalidation: entries are pushed on
	// every update and stale ones are discarded when popped. This is far simpler
	// than keeping the heap exactly in sync, and the memory cost is bounded
	// because each merge only touches pairs adjacent to it.
	h := &pairHeap{}
	heap.Init(h)
	for p, c := range counts {
		heap.Push(h, pairCount{pair: p, count: c})
	}

	for len(b.merges) < cfg.NumMerges {
		best, ok := popBest(h, counts)
		if !ok || best.count < cfg.MinPairCount {
			if cfg.Verbose != nil {
				fmt.Fprintf(cfg.Verbose, "stopping after %d merges: no pair occurs at least %d times\n",
					len(b.merges), cfg.MinPairCount)
			}
			break
		}

		newID := len(b.vocab)
		b.vocab = append(b.vocab, append(append([]byte{}, b.vocab[best.pair[0]]...), b.vocab[best.pair[1]]...))
		b.rank[best.pair] = len(b.merges)
		b.merges = append(b.merges, Merge{A: best.pair[0], B: best.pair[1], New: newID})

		if cfg.Verbose != nil && len(b.merges)%256 == 0 {
			fmt.Fprintf(cfg.Verbose, "merge %d: %q + %q -> %q (count %d)\n",
				len(b.merges), b.vocab[best.pair[0]], b.vocab[best.pair[1]], b.vocab[newID], best.count)
		}

		applyMerge(words, best.pair, newID, counts, index, h)
	}

	b.specials = NewSpecialTokens(len(b.vocab), cfg.SpecialNames)
	return b
}

func (b *BPE) Name() string {
	if b.preTokenize {
		return fmt.Sprintf("bpe-%d-pretok", len(b.merges))
	}
	return fmt.Sprintf("bpe-%d", len(b.merges))
}

func (b *BPE) VocabSize() int           { return len(b.vocab) + b.specials.Count() }
func (b *BPE) Lossless() bool           { return true }
func (b *BPE) Specials() *SpecialTokens { return b.specials }
func (b *BPE) NumMerges() int           { return len(b.merges) }

// Merges exposes the learned rules, for inspection in the tokenizer explorer.
func (b *BPE) Merges() []Merge { return b.merges }

// ResetCache clears the memoised piece encodings.
//
// Needed for honest benchmarking. Encoding a corpus for training is a cold-cache
// operation done once, but any measurement taken after the tokenizer has already
// seen that text is measuring map lookups instead, which overstates throughput by
// orders of magnitude and makes tokenizers look identical when they are not.
func (b *BPE) ResetCache() { b.cache = make(map[string][]int) }

// TokenBytes returns the literal bytes a token expands to.
func (b *BPE) TokenBytes(id int) []byte {
	if id >= 0 && id < len(b.vocab) {
		return b.vocab[id]
	}
	return nil
}

func (b *BPE) Encode(s string) []int {
	var out []int
	for _, span := range splitSpecials(s, b.specials) {
		if span.id >= 0 {
			out = append(out, span.id)
			continue
		}
		for _, piece := range b.pieces(span.text) {
			if cached, ok := b.cache[piece]; ok {
				out = append(out, cached...)
				continue
			}
			ids := b.encodePiece(piece)
			// Bound the cache so a pathological corpus of unique pieces cannot
			// grow it without limit.
			if len(b.cache) < 1<<20 {
				b.cache[piece] = ids
			}
			out = append(out, ids...)
		}
	}
	return out
}

// pieces splits text into the units that merges may not cross.
func (b *BPE) pieces(s string) []string {
	if !b.preTokenize {
		return []string{s}
	}
	return splitPreTokens(s)
}

// encodePiece applies merge rules to one piece.
//
// The algorithm is: start from bytes, then repeatedly find the adjacent pair with
// the *lowest merge rank* and apply it, until no pair is mergeable. Order matters
// and greedy left-to-right is wrong — applying merges in learned order is what
// makes encoding reproduce exactly the segmentation training produced.
func (b *BPE) encodePiece(s string) []int {
	if len(s) == 0 {
		return nil
	}
	syms := make([]int, len(s))
	for i := 0; i < len(s); i++ {
		syms[i] = int(s[i])
	}

	for len(syms) >= 2 {
		bestRank, bestAt := -1, -1
		for i := 0; i+1 < len(syms); i++ {
			if r, ok := b.rank[[2]int{syms[i], syms[i+1]}]; ok && (bestRank < 0 || r < bestRank) {
				bestRank, bestAt = r, i
			}
		}
		if bestAt < 0 {
			break
		}
		m := b.merges[bestRank]
		// Rewrite in place, collapsing every occurrence of this pair in one pass.
		out := syms[:0]
		i := 0
		for i < len(syms) {
			if i+1 < len(syms) && syms[i] == m.A && syms[i+1] == m.B {
				out = append(out, m.New)
				i += 2
				continue
			}
			out = append(out, syms[i])
			i++
		}
		syms = out
	}
	return syms
}

func (b *BPE) Decode(ids []int) string {
	var sb strings.Builder
	for _, id := range ids {
		if name, ok := b.specials.Name(id); ok {
			sb.WriteString(name)
			continue
		}
		if id >= 0 && id < len(b.vocab) {
			sb.Write(b.vocab[id])
		}
	}
	return sb.String()
}

func (b *BPE) TokenString(id int) string {
	if name, ok := b.specials.Name(id); ok {
		return name
	}
	if id < 0 || id >= len(b.vocab) {
		return "?"
	}
	var sb strings.Builder
	for _, by := range b.vocab[id] {
		sb.WriteString(renderByte(by))
	}
	return sb.String()
}

func (b *BPE) Save(w io.Writer) error {
	if err := writeHeader(w, "bpe", b.specials.Names()); err != nil {
		return err
	}
	bw := bufio.NewWriter(w)
	pre := int32(0)
	if b.preTokenize {
		pre = 1
	}
	if err := binary.Write(bw, binary.LittleEndian, pre); err != nil {
		return err
	}
	if err := binary.Write(bw, binary.LittleEndian, int32(len(b.merges))); err != nil {
		return err
	}
	for _, m := range b.merges {
		if err := binary.Write(bw, binary.LittleEndian, [3]int32{int32(m.A), int32(m.B), int32(m.New)}); err != nil {
			return err
		}
	}
	return bw.Flush()
}

// LoadBPE reconstructs a BPE tokenizer from Save's output.
//
// Only the merge rules are stored, not the vocabulary: the byte expansions are
// fully determined by the rules, so rebuilding them is both smaller on disk and
// impossible to get inconsistent with the rules.
func LoadBPE(r io.Reader) (*BPE, error) {
	kind, specials, err := readHeader(r)
	if err != nil {
		return nil, err
	}
	if kind != "bpe" {
		return nil, fmt.Errorf("tokenizer: file contains a %q tokenizer, not bpe", kind)
	}
	return loadBPEBody(r, specials)
}

// loadBPEBody reads everything after the header, so both LoadBPE and the generic
// Load can use it without one of them re-reading a header the other consumed.
func loadBPEBody(r io.Reader, specials []string) (*BPE, error) {
	var pre, n int32
	if err := binary.Read(r, binary.LittleEndian, &pre); err != nil {
		return nil, err
	}
	if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
		return nil, err
	}
	b := &BPE{
		rank:        make(map[[2]int]int, n),
		preTokenize: pre == 1,
		cache:       make(map[string][]int),
	}
	b.vocab = make([][]byte, 256)
	for i := range b.vocab {
		b.vocab[i] = []byte{byte(i)}
	}
	for i := int32(0); i < n; i++ {
		var m [3]int32
		if err := binary.Read(r, binary.LittleEndian, &m); err != nil {
			return nil, err
		}
		mg := Merge{A: int(m[0]), B: int(m[1]), New: int(m[2])}
		if mg.A >= len(b.vocab) || mg.B >= len(b.vocab) {
			return nil, fmt.Errorf("tokenizer: merge %d references undefined symbols (%d,%d)", i, mg.A, mg.B)
		}
		b.vocab = append(b.vocab, append(append([]byte{}, b.vocab[mg.A]...), b.vocab[mg.B]...))
		b.rank[[2]int{mg.A, mg.B}] = len(b.merges)
		b.merges = append(b.merges, mg)
	}
	b.specials = NewSpecialTokens(len(b.vocab), specials)
	return b, nil
}

func readHeader(r io.Reader) (kind string, specials []string, err error) {
	buf := make([]byte, len(magic))
	if _, err = io.ReadFull(r, buf); err != nil {
		return "", nil, err
	}
	if string(buf) != magic {
		return "", nil, fmt.Errorf("tokenizer: bad magic %q; not a tokenizer file", buf)
	}
	if kind, err = readString(r); err != nil {
		return "", nil, err
	}
	var n int32
	if err = binary.Read(r, binary.LittleEndian, &n); err != nil {
		return "", nil, err
	}
	for i := int32(0); i < n; i++ {
		s, err := readString(r)
		if err != nil {
			return "", nil, err
		}
		specials = append(specials, s)
	}
	return kind, specials, nil
}

// ---------------------------------------------------------------------------
// Training internals
// ---------------------------------------------------------------------------

// word is one distinct pre-token, its symbol sequence, and how often it occurs.
type word struct {
	syms  []int
	count int
}

// buildWordList collapses the corpus into distinct pieces with counts.
//
// This is the optimisation that makes BPE training practical: the corpus is
// replaced by its distinct pieces, and every subsequent count is weighted by
// frequency. It is exact — the resulting pair counts are identical to scanning
// the whole corpus — but proportional to vocabulary rather than corpus size.
func buildWordList(corpus string, preTokenize bool) []*word {
	counts := make(map[string]int)
	if preTokenize {
		for _, p := range splitPreTokens(corpus) {
			counts[p]++
		}
	} else {
		// Without pre-tokenization merges may cross any boundary, so the corpus
		// cannot be split into independent pieces. Chunk it at newlines purely to
		// bound memory; merges may still cross word and space boundaries within a
		// line, which is the behaviour being tested.
		for _, line := range strings.SplitAfter(corpus, "\n") {
			if line != "" {
				counts[line]++
			}
		}
	}
	words := make([]*word, 0, len(counts))
	keys := make([]string, 0, len(counts))
	for k := range counts {
		keys = append(keys, k)
	}
	// Deterministic order, so training is reproducible.
	sort.Strings(keys)
	for _, k := range keys {
		syms := make([]int, len(k))
		for i := 0; i < len(k); i++ {
			syms[i] = int(k[i])
		}
		words = append(words, &word{syms: syms, count: counts[k]})
	}
	return words
}

// initialPairCounts counts every adjacent symbol pair, weighted by word
// frequency, and records which words contain each pair.
func initialPairCounts(words []*word) (map[[2]int]int, map[[2]int]map[int]bool) {
	counts := make(map[[2]int]int)
	index := make(map[[2]int]map[int]bool)
	for wi, w := range words {
		for i := 0; i+1 < len(w.syms); i++ {
			p := [2]int{w.syms[i], w.syms[i+1]}
			counts[p] += w.count
			if index[p] == nil {
				index[p] = make(map[int]bool)
			}
			index[p][wi] = true
		}
	}
	return counts, index
}

// applyMerge rewrites every word containing pair, and updates the affected pair
// counts incrementally.
//
// Only words known to contain the pair are touched, and within them only the
// counts of pairs adjacent to a merge site change. This is what turns each round
// from a full corpus scan into work proportional to the number of occurrences.
func applyMerge(words []*word, pair [2]int, newID int,
	counts map[[2]int]int, index map[[2]int]map[int]bool, h *pairHeap) {

	affected := index[pair]
	delete(index, pair)
	delete(counts, pair)

	touched := make(map[[2]int]bool)

	for wi := range affected {
		w := words[wi]
		syms := w.syms

		// Remove this word's contribution to every pair it currently has. This is
		// simpler and less error-prone than trying to patch only the neighbours
		// of each merge site, and the word is short, so the cost is trivial.
		for i := 0; i+1 < len(syms); i++ {
			p := [2]int{syms[i], syms[i+1]}
			counts[p] -= w.count
			if counts[p] <= 0 {
				delete(counts, p)
			}
			if s := index[p]; s != nil {
				delete(s, wi)
			}
			touched[p] = true
		}

		// Rewrite the symbol sequence.
		out := make([]int, 0, len(syms))
		i := 0
		merged := false
		for i < len(syms) {
			if i+1 < len(syms) && syms[i] == pair[0] && syms[i+1] == pair[1] {
				out = append(out, newID)
				i += 2
				merged = true
				continue
			}
			out = append(out, syms[i])
			i++
		}
		if !merged {
			// The index can hold stale entries after earlier merges rewrote this
			// word. Re-add its contributions unchanged and move on.
			out = syms
		}
		w.syms = out

		// Add the word's contribution back under the new sequence.
		for i := 0; i+1 < len(w.syms); i++ {
			p := [2]int{w.syms[i], w.syms[i+1]}
			counts[p] += w.count
			if index[p] == nil {
				index[p] = make(map[int]bool)
			}
			index[p][wi] = true
			touched[p] = true
		}
	}

	// Push updated counts. Stale heap entries are filtered at pop time.
	for p := range touched {
		if c, ok := counts[p]; ok && c > 0 {
			heap.Push(h, pairCount{pair: p, count: c})
		}
	}
}

// popBest returns the highest-count pair, discarding stale heap entries.
func popBest(h *pairHeap, counts map[[2]int]int) (pairCount, bool) {
	for h.Len() > 0 {
		top := heap.Pop(h).(pairCount)
		// An entry is stale if the map no longer agrees with it, which happens
		// whenever a later merge changed this pair's count.
		if c, ok := counts[top.pair]; ok && c == top.count {
			return top, true
		}
	}
	return pairCount{}, false
}

type pairCount struct {
	pair  [2]int
	count int
}

type pairHeap []pairCount

func (h pairHeap) Len() int { return len(h) }
func (h pairHeap) Less(i, j int) bool {
	if h[i].count != h[j].count {
		return h[i].count > h[j].count // max-heap
	}
	// Deterministic tie-breaking. Without this, two pairs with equal counts would
	// be ordered by heap internals, and training would not be reproducible.
	if h[i].pair[0] != h[j].pair[0] {
		return h[i].pair[0] < h[j].pair[0]
	}
	return h[i].pair[1] < h[j].pair[1]
}
func (h pairHeap) Swap(i, j int)       { h[i], h[j] = h[j], h[i] }
func (h *pairHeap) Push(x interface{}) { *h = append(*h, x.(pairCount)) }
func (h *pairHeap) Pop() interface{} {
	old := *h
	n := len(old)
	x := old[n-1]
	*h = old[:n-1]
	return x
}
