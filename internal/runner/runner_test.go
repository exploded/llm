package runner

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// tinyCorpusDir writes a corpus small enough to build a run from quickly.
func tinyCorpusDir(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	text := strings.Repeat("to be or not to be, that is the question.\n", 200)
	if err := os.WriteFile(filepath.Join(dir, "tiny.txt"), []byte(text), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "manifest.txt"), []byte("ignored"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "notes.md"), []byte("not a corpus"), 0o600); err != nil {
		t.Fatal(err)
	}
	return dir
}

func tinySpec() Spec {
	s := Default()
	s.Corpus = "tiny"
	s.NLayer, s.NHead, s.NEmbd, s.Context = 1, 2, 16, 16
	s.Steps, s.Batch = 2, 2
	return s
}

func TestCorporaListsOnlyCorpora(t *testing.T) {
	got := Corpora(tinyCorpusDir(t))
	if len(got) != 1 || got[0] != "tiny" {
		t.Errorf("Corpora() = %v, want [tiny]; the manifest and non-.txt files must not be offered", got)
	}
}

// TestCorpusPathRejectsTraversal is the property that keeps a name posted from a
// form from addressing files outside the corpus directory.
func TestCorpusPathRejectsTraversal(t *testing.T) {
	dir := tinyCorpusDir(t)
	for _, name := range []string{
		"../../../../etc/passwd",
		`..\..\windows\win.ini`,
		"/etc/passwd",
		"C:\\Windows\\win.ini",
		"tiny/../tiny",
		"",
	} {
		if got, err := CorpusPath(dir, name); err == nil {
			t.Errorf("CorpusPath(%q) resolved to %q; only names from Corpora may resolve", name, got)
		}
	}
	if _, err := CorpusPath(dir, "tiny"); err != nil {
		t.Errorf("CorpusPath rejected a real corpus: %v", err)
	}
}

// TestValidateCatchesWhatWouldPanic covers the inputs that reach a panicking
// constructor downstream. Each of these is typeable into the run form.
func TestValidateCatchesWhatWouldPanic(t *testing.T) {
	cases := map[string]func(*Spec){
		"heads do not divide width": func(s *Spec) { s.NEmbd, s.NHead = 100, 3 },
		"zero layers":               func(s *Spec) { s.NLayer = 0 },
		"zero heads":                func(s *Spec) { s.NHead = 0 },
		"zero context":              func(s *Spec) { s.Context = 0 },
		"zero batch":                func(s *Spec) { s.Batch = 0 },
		"zero steps":                func(s *Spec) { s.Steps = 0 },
		"negative learning rate":    func(s *Spec) { s.LR = -1 },
		"dropout of 1":              func(s *Spec) { s.Dropout = 1 },
		"unknown tokenizer":         func(s *Spec) { s.Tokenizer = "sentencepiece" },
		"unknown norm":              func(s *Spec) { s.Norm = "batch" },
		"unknown activation":        func(s *Spec) { s.Activation = "relu" },
		"absurd width":              func(s *Spec) { s.NEmbd = 1 << 20 },
		"absurd context":            func(s *Spec) { s.Context = 1 << 20 },
		"no corpus":                 func(s *Spec) { s.Corpus = "" },
	}
	for name, mutate := range cases {
		s := tinySpec()
		mutate(&s)
		if err := s.Validate(); err == nil {
			t.Errorf("%s: Validate accepted it; this reaches a panic downstream", name)
		}
	}
	if err := tinySpec().Validate(); err != nil {
		t.Errorf("Validate rejected a good spec: %v", err)
	}
}

// TestBuildNeverPanics is the backstop: whatever Validate misses must still come
// back as an error, because Build runs on a goroutine serving a web request.
func TestBuildNeverPanics(t *testing.T) {
	dir := tinyCorpusDir(t)
	specs := []Spec{
		func() Spec { s := tinySpec(); s.NEmbd, s.NHead = 100, 3; return s }(),
		func() Spec { s := tinySpec(); s.Context = 100000; return s }(),
		func() Spec { s := tinySpec(); s.Corpus = "nope"; return s }(),
		func() Spec { s := tinySpec(); s.Tokenizer = "???"; return s }(),
		{}, // entirely zero
	}
	for i, s := range specs {
		run, err := Build(s, dir)
		if err == nil {
			t.Errorf("spec %d built successfully; expected an error", i)
		}
		if run != nil {
			t.Errorf("spec %d returned a run alongside an error", i)
		}
	}
}

// TestBuildRejectsContextLongerThanCorpus covers the combination that panics
// inside data.NewBatcher and is easy to reach: a long context on a small corpus.
func TestBuildRejectsContextLongerThanCorpus(t *testing.T) {
	s := tinySpec()
	s.Context = 2000 // the corpus is ~8k characters, the val split much smaller
	_, err := Build(s, tinyCorpusDir(t))
	if err == nil {
		t.Fatal("built a run whose context exceeds the corpus")
	}
	if !strings.Contains(err.Error(), "context") {
		t.Errorf("error does not mention the context: %v", err)
	}
}

func TestBuildProducesATrainableRun(t *testing.T) {
	run, err := Build(tinySpec(), tinyCorpusDir(t))
	if err != nil {
		t.Fatal(err)
	}
	if run.Model == nil || run.Tok == nil || run.Trainer == nil || run.Corpus == nil {
		t.Fatal("Build returned an incomplete run")
	}
	if run.ModelCfg.VocabSize != run.Tok.VocabSize() {
		t.Errorf("model vocab %d does not match the tokenizer's %d",
			run.ModelCfg.VocabSize, run.Tok.VocabSize())
	}
	if run.Trainer.Sampler == nil {
		t.Error("no sampler wired up; the samples panel would stay empty")
	}
	if err := run.Trainer.Run(t.Context()); err != nil {
		t.Errorf("training the built run failed: %v", err)
	}
}

// TestEveryTokenizerBuilds guards the switch in buildTokenizer against a name
// that Validate accepts but Build does not handle.
func TestEveryTokenizerBuilds(t *testing.T) {
	dir := tinyCorpusDir(t)
	for _, kind := range []string{"byte", "char", "word", "bpe"} {
		s := tinySpec()
		s.Tokenizer = kind
		s.Merges = 32
		s.WordVocab = 64
		run, err := Build(s, dir)
		if err != nil {
			t.Errorf("%s: %v", kind, err)
			continue
		}
		if run.Tok.VocabSize() <= 0 {
			t.Errorf("%s: empty vocabulary", kind)
		}
	}
}

// TestAllowedMasksIdsTheCorpusNeverUses checks the sampler mask a run hands to
// generation covers exactly the ids its training text contains.
//
// BPE seeds all 256 byte values, so most of the vocabulary of a small corpus is
// tokens that are never a training target. The mask is what stops generation
// emitting them; if it were wrong in the permissive direction the failure would
// only show up as junk in a sample hundreds of steps later.
func TestAllowedMasksIdsTheCorpusNeverUses(t *testing.T) {
	dir := tinyCorpusDir(t)
	run, err := Build(tinySpec(), dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(run.Allowed) != run.Tok.VocabSize() {
		t.Fatalf("mask covers %d ids, want one per vocabulary entry (%d)",
			len(run.Allowed), run.Tok.VocabSize())
	}

	for _, id := range run.Tokens.Train {
		if !run.Allowed[id] {
			t.Fatalf("id %d occurs in training but is masked", id)
		}
	}

	present := make(map[int]bool, len(run.Tokens.Train))
	for _, id := range run.Tokens.Train {
		present[id] = true
	}
	allowed := 0
	for id, ok := range run.Allowed {
		if ok {
			allowed++
			if !present[id] {
				t.Errorf("id %d is allowed but never occurs in training", id)
			}
		}
	}
	// The corpus is one repeated sentence, so the gap should be dramatic. A mask
	// that allowed most of the vocabulary would pass every check above while
	// masking nothing that matters.
	if allowed*4 > run.Tok.VocabSize() {
		t.Errorf("mask allows %d of %d ids; expected the corpus to use far less of the vocabulary",
			allowed, run.Tok.VocabSize())
	}
	t.Logf("corpus uses %d of %d ids; %d masked", allowed, run.Tok.VocabSize(),
		run.Tok.VocabSize()-allowed)
}
