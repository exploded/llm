package data

import (
	"fmt"
	"strconv"
	"strings"
	"testing"
)

// TestEveryKindGenerates guards the registry against a kind that is listed but
// not wired into the switch — which would panic at generation time rather than
// failing here.
func TestEveryKindGenerates(t *testing.T) {
	for _, k := range Kinds() {
		text, ex := GenerateSynthetic(SyntheticConfig{Kind: k, Lines: 50, Seed: 2})
		if len(ex) == 0 || text == "" {
			t.Errorf("%s: generated nothing", k)
		}
		if Describe(k) == "" {
			t.Errorf("%s: no description for the UI", k)
		}
		if !ValidKind(k) {
			t.Errorf("%s: listed by Kinds but rejected by ValidKind", k)
		}
	}
}

func TestReverseInvertsItsInput(t *testing.T) {
	_, examples := GenerateSynthetic(SyntheticConfig{Kind: KindReverse, Lines: 100, Seed: 1, Items: 4})
	for _, e := range examples {
		in := strings.Fields(strings.TrimSuffix(strings.TrimPrefix(e.Prompt, "reverse "), " ="))
		out := strings.Fields(e.Answer)
		if len(in) != len(out) {
			t.Fatalf("%q -> %q: length mismatch", e.Prompt, e.Answer)
		}
		for i := range in {
			if in[i] != out[len(out)-1-i] {
				t.Fatalf("%q -> %q: not reversed", e.Prompt, e.Answer)
			}
		}
	}
}

// TestInductionIsUnambiguous is the property the task depends on. If the cue
// appears more than twice, more than one continuation is defensible and a correct
// model gets marked wrong — so the measurement would be reporting noise rather
// than whether induction heads formed.
func TestInductionIsUnambiguous(t *testing.T) {
	_, examples := GenerateSynthetic(SyntheticConfig{Kind: KindInduction, Lines: 2000, Seed: 7})
	for _, e := range examples {
		toks := strings.Fields(e.Prompt)
		cue := toks[len(toks)-1]

		count, firstAt := 0, -1
		for i, tk := range toks {
			if tk == cue {
				count++
				if firstAt < 0 {
					firstAt = i
				}
			}
		}
		if count != 2 {
			t.Fatalf("cue %q occurs %d times, want exactly 2: %q", cue, count, e.Prompt)
		}
		if got := toks[firstAt+1]; got != e.Answer {
			t.Fatalf("answer %q but the token after the first cue is %q: %q", e.Answer, got, e.Prompt)
		}
	}
}

// TestModAddEnumeratesWithoutRepeats matters because grokking is a claim about
// held-out data. Sampling with replacement would put most validation questions in
// the training set too, and the transition the task exists to show would never
// appear.
func TestModAddEnumeratesWithoutRepeats(t *testing.T) {
	const m = 97
	_, examples := GenerateSynthetic(SyntheticConfig{
		Kind: KindModAdd, Lines: 1 << 20, Seed: 1, Modulus: m,
	})
	if len(examples) != m*m {
		t.Fatalf("got %d examples, want every one of the %d questions", len(examples), m*m)
	}

	seen := make(map[string]bool, len(examples))
	for _, e := range examples {
		if seen[e.Prompt] {
			t.Fatalf("duplicate question %q", e.Prompt)
		}
		seen[e.Prompt] = true

		var a, b, mod int
		if _, err := fmt.Sscanf(e.Prompt, "%d+%d mod %d=", &a, &b, &mod); err != nil {
			t.Fatalf("parsing %q: %v", e.Prompt, err)
		}
		if want := strconv.Itoa((a + b) % mod); e.Answer != want {
			t.Fatalf("%q -> %q, want %q", e.Prompt, e.Answer, want)
		}
	}
}

// TestModAddIsShuffled checks the enumeration is not handed out in lexical order.
// A truncated in-order list would make Lines act as "only small operands", which
// is a different task with a much easier answer.
func TestModAddIsShuffled(t *testing.T) {
	_, examples := GenerateSynthetic(SyntheticConfig{Kind: KindModAdd, Lines: 200, Seed: 1, Modulus: 97})
	firstOperand := func(e Example) int {
		var a, b, m int
		fmt.Sscanf(e.Prompt, "%d+%d mod %d=", &a, &b, &m)
		return a
	}
	distinct := map[int]bool{}
	for _, e := range examples {
		distinct[firstOperand(e)] = true
	}
	// In-order enumeration of 200 items would touch only 3 distinct values of a.
	if len(distinct) < 20 {
		t.Fatalf("only %d distinct first operands in 200 examples; the shuffle is not working", len(distinct))
	}
}

func TestGeneratorsAreDeterministic(t *testing.T) {
	for _, k := range Kinds() {
		a, _ := GenerateSynthetic(SyntheticConfig{Kind: k, Lines: 40, Seed: 5})
		b, _ := GenerateSynthetic(SyntheticConfig{Kind: k, Lines: 40, Seed: 5})
		if a != b {
			t.Errorf("%s: same seed produced different corpora", k)
		}
	}
}
