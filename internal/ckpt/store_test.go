package ckpt

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/exploded/llm/internal/nn"
	"github.com/exploded/llm/internal/tokenizer"
)

func testBundle(t *testing.T, dir, name string) (*nn.GPT, tokenizer.Tokenizer, Meta) {
	t.Helper()
	tok := tokenizer.TrainChar("the quick brown fox jumps over the lazy dog\n", nil)
	cfg := nn.Config{
		VocabSize: tok.VocabSize(), BlockSize: 16,
		NLayer: 1, NHead: 2, NEmbd: 8,
		TieWeights: true, Norm: "rms", Activation: "gelu",
	}
	model := nn.NewGPT(cfg, 1)
	meta := Meta{Config: cfg, Step: 42, TokenizerName: tok.Name(), ValBitsByte: 1.25}
	if err := SaveBundle(filepath.Join(dir, name), model, nil, tok, meta); err != nil {
		t.Fatalf("SaveBundle: %v", err)
	}
	return model, tok, meta
}

func TestSaveAndLoadBundle(t *testing.T) {
	dir := t.TempDir()
	_, tok, meta := testBundle(t, dir, "a.ckpt")

	got, err := LoadBundle(filepath.Join(dir, "a.ckpt"))
	if err != nil {
		t.Fatalf("LoadBundle: %v", err)
	}
	if got.Meta.Step != meta.Step || got.Meta.ValBitsByte != meta.ValBitsByte {
		t.Errorf("meta = %+v, want step %d bpb %v", got.Meta, meta.Step, meta.ValBitsByte)
	}
	if got.Tok.Name() != tok.Name() || got.Tok.VocabSize() != tok.VocabSize() {
		t.Errorf("tokenizer = %s/%d, want %s/%d",
			got.Tok.Name(), got.Tok.VocabSize(), tok.Name(), tok.VocabSize())
	}
}

// A char-level checkpoint is the default the project produces, and until the
// generic tokenizer loader existed it was the one kind that could be written and
// never read back. This is the regression test for that.
func TestLoadBundleHandlesNonBPETokenizers(t *testing.T) {
	dir := t.TempDir()
	testBundle(t, dir, "char.ckpt")
	b, err := LoadBundle(filepath.Join(dir, "char.ckpt"))
	if err != nil {
		t.Fatalf("LoadBundle: %v", err)
	}
	if b.Tok.Name() != "char" {
		t.Fatalf("tokenizer = %q, want char", b.Tok.Name())
	}
}

func TestListReportsMissingTokenizer(t *testing.T) {
	dir := t.TempDir()
	testBundle(t, dir, "a.ckpt")
	if err := os.Remove(filepath.Join(dir, "a.ckpt.tok")); err != nil {
		t.Fatal(err)
	}

	list := List(dir)
	if len(list) != 1 {
		t.Fatalf("got %d entries, want 1", len(list))
	}
	if list[0].HasTokenizer || list[0].Usable() {
		t.Error("entry claims to be usable with no tokenizer beside it")
	}
	// And loading must fail rather than inventing a tokenizer.
	if _, err := LoadBundle(list[0].Path); err == nil {
		t.Error("LoadBundle succeeded without a tokenizer file")
	}
}

// Loading a model against a tokenizer from a different run would generate
// confident nonsense, which is worse than any error message.
func TestLoadBundleRejectsMismatchedTokenizer(t *testing.T) {
	dir := t.TempDir()
	testBundle(t, dir, "a.ckpt")

	// Byte level, so the vocabulary is 256+ rather than the ~29 the model was
	// built around. Another char tokenizer would not do: two different alphabets
	// can easily contain the same number of distinct runes, and the test would
	// then pass or fail on a coincidence.
	other := tokenizer.NewByteLevel(nil)
	f, err := os.Create(filepath.Join(dir, "a.ckpt.tok"))
	if err != nil {
		t.Fatal(err)
	}
	if err := other.Save(f); err != nil {
		t.Fatal(err)
	}
	f.Close()

	if _, err := LoadBundle(filepath.Join(dir, "a.ckpt")); err == nil {
		t.Fatal("LoadBundle accepted a tokenizer with the wrong vocabulary size")
	}
}

func TestRemoveDeletesBothFiles(t *testing.T) {
	dir := t.TempDir()
	testBundle(t, dir, "a.ckpt")
	if err := Remove(dir, "a.ckpt"); err != nil {
		t.Fatalf("Remove: %v", err)
	}
	for _, p := range []string{"a.ckpt", "a.ckpt.tok"} {
		if _, err := os.Stat(filepath.Join(dir, p)); !os.IsNotExist(err) {
			t.Errorf("%s still present", p)
		}
	}
}

func TestResolveRejectsUnknownNames(t *testing.T) {
	dir := t.TempDir()
	testBundle(t, dir, "a.ckpt")
	for _, name := range []string{"b.ckpt", "../a.ckpt", `..\a.ckpt`, ""} {
		if _, err := Resolve(dir, name); err == nil {
			t.Errorf("Resolve(%q) succeeded, want rejection", name)
		}
	}
}

func TestSafeName(t *testing.T) {
	ok := map[string]string{
		"run1":       "run1.ckpt",
		"run1.ckpt":  "run1.ckpt",
		"  spaced  ": "spaced.ckpt",
	}
	for in, want := range ok {
		got, err := SafeName(in)
		if err != nil || got != want {
			t.Errorf("SafeName(%q) = %q, %v; want %q", in, got, err, want)
		}
	}
	for _, in := range []string{"", "   ", "../escape", `sub\dir`, "a/b", "..", "x/../y"} {
		if got, err := SafeName(in); err == nil {
			t.Errorf("SafeName(%q) = %q, want rejection", in, got)
		}
	}
}

func TestReadMetaRejectsNonCheckpoint(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "bogus.ckpt")
	if err := os.WriteFile(path, []byte("this is not a checkpoint"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := ReadMeta(path); err == nil {
		t.Fatal("ReadMeta accepted a non-checkpoint file")
	}
	// It must still appear in the listing, flagged, rather than vanishing.
	list := List(dir)
	if len(list) != 1 || list[0].Err == "" || list[0].Usable() {
		t.Fatalf("listing = %+v; want one entry carrying an error", list)
	}
}
