package data

import (
	"fmt"
	"sort"
	"strings"

	"github.com/exploded/llm/internal/rng"
)

// Synthetic corpora with known ground truth.
//
// These exist because a loss curve is a poor debugging instrument. A loss of 0.42
// tells you almost nothing: is the model working? partly? is the remaining loss
// irreducible noise or a bug? On a task with a definite right answer you can
// instead measure "94% of sums exactly correct", which is unambiguous, and you can
// look at the failures.
//
// They also train fast enough to iterate on in seconds, and they have a knowable
// entropy floor — an ideal model on a task whose answer is fully determined by the
// prompt reaches zero loss on the answer tokens, so any residual loss is real
// error rather than inherent ambiguity. Neither property is available on natural
// text.
//
// Every generator takes a seed and is fully deterministic.

// SyntheticKind names a generated task.
type SyntheticKind string

const (
	// KindAddition produces lines like "37+45=82".
	KindAddition SyntheticKind = "addition"

	// KindSort produces lines like "sort 5 2 9 1 = 1 2 5 9".
	KindSort SyntheticKind = "sort"

	// KindGrammar produces sentences from a small context-free grammar.
	KindGrammar SyntheticKind = "grammar"

	// KindCopy produces lines like "copy a b c = a b c", the simplest possible
	// test that attention can look back at all.
	KindCopy SyntheticKind = "copy"

	// KindReverse produces lines like "reverse a b c = c b a".
	//
	// The control that makes copy interpretable. Copy can be solved by a positional
	// shortcut — attend to the token this many places back — and a model that has
	// learned only that scores perfectly on it. Reverse cannot be solved that way,
	// so the pair together separates "attention works" from "attention is
	// content-addressed".
	KindReverse SyntheticKind = "reverse"

	// KindInduction produces a random token sequence containing one repeated
	// bigram, ending at the second occurrence of its first token.
	//
	// This is the induction-head probe: given "... A B ... A", predict B. It is
	// the mechanism behind in-context learning, and it appears abruptly during
	// training rather than gradually, so accuracy on this task is a far sharper
	// instrument than the loss curve for detecting that the transition happened.
	KindInduction SyntheticKind = "induction"

	// KindModAdd produces lines like "a+b mod 97 = c".
	//
	// The grokking task. The answer space is finite and small enough to memorise
	// entirely, so training accuracy saturates long before the model generalises;
	// validation accuracy then jumps from chance to near-perfect, often thousands
	// of steps after the training loss has flattened. It is the clearest available
	// demonstration that memorisation and generalisation are separate events.
	KindModAdd SyntheticKind = "modadd"
)

// Kinds lists every synthetic task, in the order they are worth trying.
//
// Ordered as a curriculum rather than alphabetically: copy and reverse check the
// machinery works at all, the arithmetic and sort tasks give exact accuracy on a
// computed answer, induction probes a specific mechanism, modadd exhibits a
// training dynamic, and grammar bridges to natural text with a known entropy.
func Kinds() []SyntheticKind {
	return []SyntheticKind{
		KindCopy, KindReverse, KindAddition, KindSort,
		KindInduction, KindModAdd, KindGrammar,
	}
}

// ValidKind reports whether k names a generator.
func ValidKind(k SyntheticKind) bool {
	for _, v := range Kinds() {
		if v == k {
			return true
		}
	}
	return false
}

// Describe returns a one-line summary of what a task teaches, for the UI.
func Describe(k SyntheticKind) string {
	switch k {
	case KindCopy:
		return "copy a b c = a b c — the simplest test that attention looks back at all"
	case KindReverse:
		return "reverse a b c = c b a — copy's control: defeats a purely positional shortcut"
	case KindAddition:
		return "37+45=82 — exact accuracy measurable, not just loss"
	case KindSort:
		return "sort 5 2 9 = 2 5 9 — ordering, with a definite right answer"
	case KindInduction:
		return "… A B … A → B — the induction-head probe behind in-context learning"
	case KindModAdd:
		return "a+b mod 97 — grokking: watch validation snap long after training flatlines"
	case KindGrammar:
		return "sentences from a small context-free grammar, with known entropy"
	}
	return ""
}

// SyntheticConfig configures generation.
type SyntheticConfig struct {
	Kind    SyntheticKind
	Lines   int
	Seed    uint64
	MaxTerm int // largest operand for arithmetic
	Items   int // sequence length for sort, copy and reverse

	// Modulus is the base for the modular-arithmetic task. Prime by default:
	// a composite modulus makes the group decompose, and the model can then solve
	// it piecewise without ever learning the whole structure — which is precisely
	// the transition the task exists to display.
	Modulus int

	// SeqLen is the number of tokens in an induction sequence.
	SeqLen int
}

func (c SyntheticConfig) withDefaults() SyntheticConfig {
	if c.Lines == 0 {
		c.Lines = 20000
	}
	if c.Seed == 0 {
		c.Seed = 1
	}
	if c.MaxTerm == 0 {
		c.MaxTerm = 99
	}
	if c.Items == 0 {
		c.Items = 5
	}
	if c.Modulus == 0 {
		c.Modulus = 97
	}
	if c.SeqLen == 0 {
		c.SeqLen = 24
	}
	return c
}

// Example is one generated item, with the prompt and the answer separated so
// accuracy can be measured on the answer alone.
//
// This separation is the whole point. Measuring accuracy over the full line would
// reward the model for reproducing the prompt, which it can do trivially by
// copying, and would mask complete failure on the part that requires computation.
type Example struct {
	Prompt string // includes the trailing "=" or separator
	Answer string
	Full   string
}

// GenerateSynthetic produces a corpus and the individual examples.
func GenerateSynthetic(cfg SyntheticConfig) (string, []Example) {
	cfg = cfg.withDefaults()
	r := rng.New(cfg.Seed)

	var examples []Example
	switch cfg.Kind {
	case KindAddition:
		examples = genAddition(r, cfg)
	case KindSort:
		examples = genSort(r, cfg)
	case KindGrammar:
		examples = genGrammar(r, cfg)
	case KindCopy:
		examples = genCopy(r, cfg)
	case KindReverse:
		examples = genReverse(r, cfg)
	case KindInduction:
		examples = genInduction(r, cfg)
	case KindModAdd:
		examples = genModAdd(r, cfg)
	default:
		panic(fmt.Sprintf("data: unknown synthetic kind %q", cfg.Kind))
	}

	var sb strings.Builder
	for _, e := range examples {
		sb.WriteString(e.Full)
		sb.WriteByte('\n')
	}
	return sb.String(), examples
}

func genAddition(r *rng.R, cfg SyntheticConfig) []Example {
	out := make([]Example, 0, cfg.Lines)
	for i := 0; i < cfg.Lines; i++ {
		a := r.Intn(cfg.MaxTerm + 1)
		b := r.Intn(cfg.MaxTerm + 1)
		prompt := fmt.Sprintf("%d+%d=", a, b)
		answer := fmt.Sprintf("%d", a+b)
		out = append(out, Example{Prompt: prompt, Answer: answer, Full: prompt + answer})
	}
	return out
}

func genSort(r *rng.R, cfg SyntheticConfig) []Example {
	out := make([]Example, 0, cfg.Lines)
	for i := 0; i < cfg.Lines; i++ {
		nums := make([]int, cfg.Items)
		for j := range nums {
			nums[j] = r.Intn(10)
		}
		var p strings.Builder
		p.WriteString("sort")
		for _, n := range nums {
			fmt.Fprintf(&p, " %d", n)
		}
		p.WriteString(" =")

		sorted := append([]int(nil), nums...)
		sort.Ints(sorted)
		var a strings.Builder
		for _, n := range sorted {
			fmt.Fprintf(&a, " %d", n)
		}
		out = append(out, Example{Prompt: p.String(), Answer: a.String(), Full: p.String() + a.String()})
	}
	return out
}

// genCopy is the simplest possible sequence task: repeat the input.
//
// Worth having as the very first thing to try on a new model, because it isolates
// one capability — can attention look back at earlier positions at all? A model
// that cannot solve copy has a broken attention path, and no amount of training on
// harder tasks will reveal that as clearly.
func genCopy(r *rng.R, cfg SyntheticConfig) []Example {
	letters := "abcdefghij"
	out := make([]Example, 0, cfg.Lines)
	for i := 0; i < cfg.Lines; i++ {
		var items []string
		for j := 0; j < cfg.Items; j++ {
			items = append(items, string(letters[r.Intn(len(letters))]))
		}
		body := strings.Join(items, " ")
		prompt := "copy " + body + " ="
		answer := " " + body
		out = append(out, Example{Prompt: prompt, Answer: answer, Full: prompt + answer})
	}
	return out
}

// genReverse is copy with the answer inverted.
//
// Run alongside copy on the same model. Copy solved and reverse at chance means
// attention has learned a fixed offset and nothing more; both solved means it is
// genuinely addressing content. Neither result is visible in a loss curve.
func genReverse(r *rng.R, cfg SyntheticConfig) []Example {
	letters := "abcdefghij"
	out := make([]Example, 0, cfg.Lines)
	for i := 0; i < cfg.Lines; i++ {
		items := make([]string, cfg.Items)
		for j := range items {
			items[j] = string(letters[r.Intn(len(letters))])
		}
		prompt := "reverse " + strings.Join(items, " ") + " ="

		reversed := make([]string, len(items))
		for j, s := range items {
			reversed[len(items)-1-j] = s
		}
		answer := " " + strings.Join(reversed, " ")
		out = append(out, Example{Prompt: prompt, Answer: answer, Full: prompt + answer})
	}
	return out
}

// genInduction builds sequences that can only be continued by matching on content.
//
// Each line is random tokens with one bigram A B planted twice, and the line stops
// immediately after the second A. Predicting B requires finding the earlier A and
// reading what followed it — there is no other information in the sequence, by
// construction, because every other token is independently random.
//
// The vocabulary is deliberately small enough to tokenize one symbol per token
// under a char tokenizer, so the measurement is about the model rather than about
// how the input happened to be segmented.
func genInduction(r *rng.R, cfg SyntheticConfig) []Example {
	const symbols = "abcdefghijklmnopqrstuvwxyz"
	out := make([]Example, 0, cfg.Lines)

	// Room for the planted pair, some filler, and the repeat. Below this the task
	// degenerates into "the answer is two tokens back".
	n := cfg.SeqLen
	if n < 8 {
		n = 8
	}

	for i := 0; i < cfg.Lines; i++ {
		// The cue and its continuation. They must differ: if B were A, planting the
		// pair would put a third A in the sequence and the answer would stop being
		// well defined.
		a := symbols[r.Intn(len(symbols))]
		b := a
		for b == a {
			b = symbols[r.Intn(len(symbols))]
		}

		// Fill with anything except the cue, so that after planting there are
		// exactly two occurrences of A anywhere in the line. Filtering the filler up
		// front rather than repairing it afterwards is what makes that exact: a
		// repair pass has to know every position it must not touch, and the earlier
		// version of this got that wrong for the positions before the planted pair.
		seq := make([]byte, n)
		for j := range seq {
			c := a
			for c == a {
				c = symbols[r.Intn(len(symbols))]
			}
			seq[j] = c
		}

		// Plant A B early and repeat A at the end, far enough apart that the two
		// occurrences cannot be confused for a local pattern.
		last := n - 1
		first := r.Intn(n/3) + 1
		seq[first] = a
		seq[first+1] = b
		seq[last] = a

		var p strings.Builder
		for j, c := range seq {
			if j > 0 {
				p.WriteByte(' ')
			}
			p.WriteByte(byte(c))
		}
		prompt := p.String() + " "
		answer := string(b)
		out = append(out, Example{Prompt: prompt, Answer: answer, Full: prompt + answer})
	}
	return out
}

// genModAdd produces modular addition over a prime.
//
// Every possible question is enumerated and shuffled rather than sampled with
// replacement. That matters here in a way it does not for the other tasks: the
// question space is only Modulus^2 items, and grokking is a statement about the
// split between what the model saw and what it did not. Sampling with replacement
// would leak most of the validation set into training and the transition would
// never appear.
func genModAdd(r *rng.R, cfg SyntheticConfig) []Example {
	m := cfg.Modulus
	all := make([]Example, 0, m*m)
	for a := 0; a < m; a++ {
		for b := 0; b < m; b++ {
			prompt := fmt.Sprintf("%d+%d mod %d=", a, b, m)
			answer := fmt.Sprintf("%d", (a+b)%m)
			all = append(all, Example{Prompt: prompt, Answer: answer, Full: prompt + answer})
		}
	}
	// Fisher-Yates with the seeded generator, so the split is reproducible.
	for i := len(all) - 1; i > 0; i-- {
		j := r.Intn(i + 1)
		all[i], all[j] = all[j], all[i]
	}

	// Lines is a request, not a guarantee: the task has exactly m*m distinct
	// questions and repeating them would only inflate the file.
	if cfg.Lines < len(all) {
		return all[:cfg.Lines]
	}
	return all
}

// grammar is a small context-free grammar producing simple English-like
// sentences.
//
// Unlike the arithmetic tasks this has no single right answer, which makes it the
// bridge between the fully-determined synthetic tasks and real text: the model
// must learn a distribution rather than a function. Its value is that the
// distribution is exactly known, so the theoretical minimum loss can be computed
// and compared against what the model achieves.
var grammar = map[string][][]string{
	"S":    {{"NP", "VP", "."}},
	"NP":   {{"DET", "N"}, {"DET", "ADJ", "N"}, {"NAME"}},
	"VP":   {{"V", "NP"}, {"V"}},
	"DET":  {{"the"}, {"a"}},
	"ADJ":  {{"small"}, {"red"}, {"quiet"}, {"tall"}},
	"N":    {{"cat"}, {"dog"}, {"bird"}, {"house"}, {"tree"}},
	"NAME": {{"alice"}, {"bob"}, {"carol"}},
	"V":    {{"sees"}, {"likes"}, {"finds"}, {"watches"}},
}

func genGrammar(r *rng.R, cfg SyntheticConfig) []Example {
	out := make([]Example, 0, cfg.Lines)
	for i := 0; i < cfg.Lines; i++ {
		var words []string
		expand(r, "S", &words)
		s := strings.Join(words, " ")
		// Tidy the space before the full stop.
		s = strings.ReplaceAll(s, " .", ".")
		out = append(out, Example{Prompt: "", Answer: s, Full: s})
	}
	return out
}

func expand(r *rng.R, symbol string, out *[]string) {
	rules, ok := grammar[symbol]
	if !ok {
		*out = append(*out, symbol) // terminal
		return
	}
	rule := rules[r.Intn(len(rules))]
	for _, s := range rule {
		expand(r, s, out)
	}
}

// SyntheticCorpus generates a corpus and splits it, returning the validation
// examples so accuracy can be measured on held-out items.
func SyntheticCorpus(cfg SyntheticConfig, valFraction float64) (*Corpus, []Example) {
	cfg = cfg.withDefaults()
	text, examples := GenerateSynthetic(cfg)
	c := Split(string(cfg.Kind), text, valFraction)

	// Return the examples that fall in the validation portion. Measuring accuracy
	// on training examples would report memorisation, not learning — and on a
	// synthetic task with a finite answer space, memorisation is entirely
	// achievable, so the distinction is not academic.
	cut := len(c.Train)
	var valExamples []Example
	pos := 0
	for _, e := range examples {
		if pos >= cut {
			valExamples = append(valExamples, e)
		}
		pos += len(e.Full) + 1
	}
	return c, valExamples
}
