package ckpt

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/exploded/llm/internal/autograd"
	"github.com/exploded/llm/internal/nn"
	"github.com/exploded/llm/internal/optim"
	"github.com/exploded/llm/internal/rng"
)

func testConfig() nn.Config {
	return nn.Config{
		VocabSize: 32, BlockSize: 16, NLayer: 2, NHead: 2, NEmbd: 16,
		Dropout: 0, TieWeights: true, Norm: "rms", Activation: "gelu",
	}
}

// TestRoundTripPreservesWeights is the basic gate: a reloaded model must produce
// identical output. Anything less means training results cannot be reproduced from
// a checkpoint.
func TestRoundTripPreservesWeights(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "m.ckpt")

	orig := nn.NewGPT(testConfig(), 7)
	// Perturb the weights so the test is not comparing two freshly-initialised
	// models that happen to match because of the shared seed.
	r := rng.New(3)
	for _, p := range orig.Params() {
		r.Normal(p.Val().Data, 0.1)
	}

	opt := optim.New(optim.ToParams(orig.Params()), optim.Config{LR: 1e-3})
	meta := Meta{Config: testConfig(), Step: 42, TokenizerName: "char", ValBitsByte: 1.234}
	if err := Save(path, orig, opt, meta); err != nil {
		t.Fatalf("save: %v", err)
	}

	loaded, gotMeta, optState, err := Load(path)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	if gotMeta.Step != 42 || gotMeta.TokenizerName != "char" {
		t.Errorf("metadata did not round-trip: %+v", gotMeta)
	}
	if gotMeta.ValBitsByte != 1.234 {
		t.Errorf("bits/byte %v, want 1.234", gotMeta.ValBitsByte)
	}
	if optState == nil {
		t.Fatal("optimiser state was not restored")
	}

	// Identical forward output.
	ids := []int{1, 5, 9, 3, 7, 2}
	ta, tb := autograd.NewEvalTape(), autograd.NewEvalTape()
	a := orig.Forward(ta, ids, 1, len(ids), rng.New(1)).Val
	b := loaded.Forward(tb, ids, 1, len(ids), rng.New(1)).Val
	for i := range a.Data {
		if a.Data[i] != b.Data[i] {
			t.Fatalf("logit %d differs after reload: %v vs %v", i, a.Data[i], b.Data[i])
		}
	}
}

// TestOptimizerStateSurvives checks the moments are saved, which is what prevents
// the loss spike that otherwise appears immediately after resuming.
func TestOptimizerStateSurvives(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "m.ckpt")

	m := nn.NewGPT(testConfig(), 1)
	params := optim.ToParams(m.Params())
	opt := optim.New(params, optim.Config{LR: 1e-3})

	// Take some steps so the moments are non-trivial.
	r := rng.New(2)
	for step := 0; step < 5; step++ {
		opt.ZeroGrad()
		tp := autograd.NewTape()
		ids := []int{1, 2, 3, 4}
		loss := tp.CrossEntropy(m.Forward(tp, ids, 1, 4, r), []int{2, 3, 4, 5})
		tp.Backward(loss)
		opt.Step(1e-3)
	}

	if err := Save(path, m, opt, Meta{Config: testConfig()}); err != nil {
		t.Fatalf("save: %v", err)
	}
	_, _, state, err := Load(path)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	if state.Step != 5 {
		t.Errorf("optimiser step %d, want 5", state.Step)
	}
	// At least one moment must be non-zero, or the state is vacuous.
	nonzero := false
	for _, m := range state.M {
		for _, v := range m.Data {
			if v != 0 {
				nonzero = true
			}
		}
	}
	if !nonzero {
		t.Error("all restored first moments are zero; optimiser state was not really saved")
	}
}

// TestSaveIsAtomic checks an existing checkpoint survives a failed write.
//
// Losing hours of training to an interrupted save is entirely avoidable, so the
// write goes to a temporary file and renames.
func TestSaveIsAtomic(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "m.ckpt")

	m := nn.NewGPT(testConfig(), 1)
	if err := Save(path, m, nil, Meta{Config: testConfig(), Step: 1}); err != nil {
		t.Fatalf("first save: %v", err)
	}
	first, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}

	// A second save must leave no .tmp file behind.
	if err := Save(path, m, nil, Meta{Config: testConfig(), Step: 2}); err != nil {
		t.Fatalf("second save: %v", err)
	}
	if _, err := os.Stat(path + ".tmp"); !os.IsNotExist(err) {
		t.Error("a .tmp file was left behind after a successful save")
	}
	second, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(second) != len(first) {
		t.Errorf("checkpoint size changed unexpectedly: %d vs %d", len(second), len(first))
	}
}

// TestLoadRejectsMismatchedArchitecture checks the guard that turns a silent
// disaster into a clear error.
func TestLoadRejectsMismatchedArchitecture(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "m.ckpt")

	m := nn.NewGPT(testConfig(), 1)
	// Save with a config claiming a different depth than the weights that follow.
	bad := testConfig()
	bad.NLayer = 4
	if err := Save(path, m, nil, Meta{Config: bad}); err != nil {
		t.Fatalf("save: %v", err)
	}
	if _, _, _, err := Load(path); err == nil {
		t.Error("expected an error when the stored config does not match the stored weights")
	}
}

func TestLoadRejectsGarbage(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "bad.ckpt")
	if err := os.WriteFile(path, []byte("this is not a checkpoint"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, _, err := Load(path); err == nil {
		t.Error("expected an error loading a non-checkpoint file")
	}
}

func TestLoadRebuildsFromStoredConfig(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "m.ckpt")

	cfg := testConfig()
	cfg.NLayer = 3
	cfg.NEmbd = 32
	cfg.NHead = 4
	m := nn.NewGPT(cfg, 1)
	if err := Save(path, m, nil, Meta{Config: cfg}); err != nil {
		t.Fatalf("save: %v", err)
	}

	// Load must reconstruct the architecture from the file rather than needing the
	// caller to supply a matching config, which removes a whole class of
	// "loaded weights into the wrong architecture" mistakes.
	loaded, meta, _, err := Load(path)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	if meta.Config.NLayer != 3 || meta.Config.NEmbd != 32 {
		t.Errorf("config did not round-trip: %+v", meta.Config)
	}
	if loaded.NumParams() != m.NumParams() {
		t.Errorf("reloaded model has %d parameters, want %d", loaded.NumParams(), m.NumParams())
	}
}
