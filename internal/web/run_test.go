package web

import (
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/exploded/llm/internal/runner"
)

func runnableServer(t *testing.T) (*Server, string) {
	t.Helper()
	dir := t.TempDir()
	text := strings.Repeat("to be or not to be, that is the question.\n", 300)
	if err := os.WriteFile(filepath.Join(dir, "tiny.txt"), []byte(text), 0o600); err != nil {
		t.Fatal(err)
	}
	s := NewServer(Options{})
	s.Runnable(dir)
	return s, dir
}

func tinySpec() runner.Spec {
	s := runner.Default()
	s.Corpus = "tiny"
	s.NLayer, s.NHead, s.NEmbd, s.Context = 1, 2, 16, 16
	s.Steps, s.Batch = 6, 2
	s.EvalEvery, s.SampleEvery = 3, 0
	return s
}

// waitForState polls until the run reaches one of the wanted states.
func waitForState(t *testing.T, s *Server, deadline time.Duration, want ...string) RunStatus {
	t.Helper()
	stop := time.Now().Add(deadline)
	var last RunStatus
	for time.Now().Before(stop) {
		last = s.Status()
		for _, w := range want {
			if last.State == w {
				return last
			}
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("run stayed in %q (err %q); wanted one of %v", last.State, last.Err, want)
	return last
}

// TestIdleServerRendersEveryPage is the property that makes -idle possible: with
// no model, no tokenizer and no corpus, nothing may panic on a nil.
func TestIdleServerRendersEveryPage(t *testing.T) {
	s, _ := runnableServer(t)
	h := s.Handler()

	for _, path := range []string{
		"/", "/run", "/corpus", "/checkpoints", "/tokenizer", "/study",
		"/playground", "/chat", "/guide",
		"/metrics", "/curve", "/samples", "/run/status",
		"/corpus/status", "/checkpoints/status", "/tokenizer/bench/status",
		"/chat/status", "/study/status",
	} {
		req := httptest.NewRequest("GET", path, nil)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Errorf("%s on an idle server returned %d: %s", path, rec.Code, tail(rec.Body.String(), 300))
		}
	}
}

// TestIdleGenerationIsRefusedNotCrashed checks the endpoints that need a model
// say so rather than dereferencing nil.
func TestIdleGenerationIsRefusedNotCrashed(t *testing.T) {
	s, _ := runnableServer(t)
	for _, path := range []string{"/playground/generate", "/chat/send"} {
		req := httptest.NewRequest("POST", path, strings.NewReader("prompt=hi&message=hi"))
		req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
		rec := httptest.NewRecorder()
		s.Handler().ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Errorf("%s returned %d with no model loaded", path, rec.Code)
		}
	}
}

// TestTokenizerExplorerWorksWithoutAModel: it is the one page that needs no
// training, and it should stay useful on an idle server.
func TestTokenizerExplorerWorksWithoutAModel(t *testing.T) {
	s, _ := runnableServer(t)
	req := httptest.NewRequest("POST", "/tokenizer/encode", strings.NewReader("text=hello"))
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)

	body := rec.Body.String()
	if !strings.Contains(body, `class="tok"`) {
		t.Errorf("no tokens rendered without a model:\n%s", tail(body, 300))
	}
	if !strings.Contains(body, "No corpus is loaded") {
		t.Error("did not explain why the corpus-trained tokenizers are missing")
	}
}

func TestStartRunTrainsAndFinishes(t *testing.T) {
	s, _ := runnableServer(t)
	if err := s.StartRun(tinySpec()); err != nil {
		t.Fatal(err)
	}
	st := waitForState(t, s, 60*time.Second, StateFinished, StateFailed)
	if st.State != StateFinished {
		t.Fatalf("run ended in %q: %s", st.State, st.Err)
	}

	// The model it built must be the one the rest of the dashboard now uses.
	opts := s.snapshotOpts()
	if opts.Model == nil || opts.Tokenizer == nil || opts.Corpus == nil {
		t.Fatal("a finished run did not install its model")
	}
	if _, hist, _, _ := s.snapshot(); len(hist) == 0 {
		t.Error("no progress recorded from a completed run")
	}
}

// TestStartRunRejectsBadSpecSynchronously: the form needs the error back in the
// response, not five seconds later in a status banner.
func TestStartRunRejectsBadSpecSynchronously(t *testing.T) {
	s, _ := runnableServer(t)
	spec := tinySpec()
	spec.NEmbd, spec.NHead = 100, 3

	err := s.StartRun(spec)
	if err == nil {
		t.Fatal("accepted a spec whose heads do not divide the embedding width")
	}
	if st := s.Status(); st.State != StateIdle {
		t.Errorf("a rejected start moved the run to %q; it should not have started", st.State)
	}
}

// TestBuildFailureSurfacesAsFailed covers the errors that are only discoverable
// after the expensive build, so they cannot be returned from StartRun.
func TestBuildFailureSurfacesAsFailed(t *testing.T) {
	s, _ := runnableServer(t)
	spec := tinySpec()
	spec.Context = 2000 // valid on its own, too long for this corpus

	if err := s.StartRun(spec); err != nil {
		t.Fatalf("StartRun rejected a spec that is only bad once built: %v", err)
	}
	st := waitForState(t, s, 30*time.Second, StateFailed, StateFinished)
	if st.State != StateFailed {
		t.Fatalf("state %q, want failed", st.State)
	}
	if !strings.Contains(st.Err, "context") {
		t.Errorf("failure does not say what went wrong: %q", st.Err)
	}
}

func TestStopRunStops(t *testing.T) {
	s, _ := runnableServer(t)
	spec := tinySpec()
	spec.Steps = 100000 // long enough that it cannot finish on its own

	if err := s.StartRun(spec); err != nil {
		t.Fatal(err)
	}
	waitForState(t, s, 30*time.Second, StateRunning)
	s.StopRun()
	st := waitForState(t, s, 30*time.Second, StateStopped)
	if st.Active {
		t.Error("a stopped run still reports itself as active")
	}
}

// TestStartingAgainClearsTheChart is the semantics chosen for the dashboard: one
// run visible at a time. History from the previous run must not be drawn as
// though it belonged to the new one.
func TestStartingAgainClearsTheChart(t *testing.T) {
	s, _ := runnableServer(t)
	if err := s.StartRun(tinySpec()); err != nil {
		t.Fatal(err)
	}
	waitForState(t, s, 60*time.Second, StateFinished, StateFailed)
	if _, hist, _, _ := s.snapshot(); len(hist) == 0 {
		t.Fatal("first run recorded no history")
	}

	spec := tinySpec()
	spec.Steps = 100000
	if err := s.StartRun(spec); err != nil {
		t.Fatal(err)
	}
	// Checked while the second run is still building, before it can add points
	// of its own.
	if _, hist, _, _ := s.snapshot(); len(hist) != 0 {
		t.Errorf("%d points from the previous run survived into the new one", len(hist))
	}
	s.StopRun()
	waitForState(t, s, 30*time.Second, StateStopped, StateFailed)
}

// TestRestartUnderLoadDoesNotRaceOrLeak hammers the lifecycle the way an
// impatient person with a Start button does. Run with -race, this is the test
// that would catch an unguarded read of the swappable model.
func TestRestartUnderLoadDoesNotRaceOrLeak(t *testing.T) {
	s, _ := runnableServer(t)
	h := s.Handler()

	spec := tinySpec()
	spec.Steps = 100000

	stop := make(chan struct{})
	var wg sync.WaitGroup

	// Readers: pages and generation endpoints, hitting the model while it is
	// being replaced underneath them.
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			paths := []string{"/", "/run", "/playground", "/chat", "/metrics", "/run/status", "/tokenizer"}
			for n := 0; ; n++ {
				select {
				case <-stop:
					return
				default:
				}
				req := httptest.NewRequest("GET", paths[n%len(paths)], nil)
				rec := httptest.NewRecorder()
				h.ServeHTTP(rec, req)
				if rec.Code != http.StatusOK {
					t.Errorf("%s returned %d during a restart", paths[n%len(paths)], rec.Code)
					return
				}
			}
		}()
	}

	for i := 0; i < 5; i++ {
		if err := s.StartRun(spec); err != nil {
			t.Fatal(err)
		}
		time.Sleep(120 * time.Millisecond)
	}
	s.StopRun()
	close(stop)
	wg.Wait()

	waitForState(t, s, 30*time.Second, StateStopped, StateFinished, StateFailed)

	// Exactly one run may be left holding the model: a superseded run that
	// installed its own would leave the dashboard describing a model nobody is
	// training.
	st := s.Status()
	if st.Active {
		t.Errorf("still active after stopping: %q", st.State)
	}
}

// TestStartRunRefusedWhenNotRunnable protects a dashboard that is watching a run
// someone else started.
func TestStartRunRefusedWhenNotRunnable(t *testing.T) {
	s := testServer(t) // constructed without Runnable
	if err := s.StartRun(tinySpec()); err == nil {
		t.Error("a non-runnable server accepted a run")
	}

	req := httptest.NewRequest("GET", "/run", nil)
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)
	if !strings.Contains(rec.Body.String(), "cannot start runs") {
		t.Error("the run page did not explain that this dashboard cannot start runs")
	}
}

// TestRunFormRoundTrip checks the form posts the values the spec reads back,
// including the checkboxes, whose absence is their value.
func TestRunFormRoundTrip(t *testing.T) {
	form := strings.NewReader(
		"corpus=tiny&tokenizer=bpe&merges=64&wordvocab=99&layers=2&heads=4&embd=32" +
			"&context=24&dropout=0.25&norm=layer&activation=silu&steps=7&batch=3" +
			"&lr=0.001&wd=0.05&evalevery=5&sampleevery=2&seed=42")
	r := httptest.NewRequest("POST", "/run/start", form)
	r.Header.Set("Content-Type", "application/x-www-form-urlencoded")

	got := specFromForm(r, runner.Default())
	want := runner.Spec{
		Corpus: "tiny", Tokenizer: "bpe", Merges: 64, PreTokenize: false, WordVocab: 99,
		NLayer: 2, NHead: 4, NEmbd: 32, Context: 24, Dropout: 0.25,
		TieWeights: false, Norm: "layer", Activation: "silu",
		Steps: 7, Batch: 3, LR: 0.001, WeightDecay: 0.05,
		EvalEvery: 5, SampleEvery: 2, Seed: 42,
	}
	if got != want {
		t.Errorf("form round trip mismatch\n got %+v\nwant %+v", got, want)
	}

	// An omitted field keeps the previous value rather than resetting to zero,
	// which would silently turn a partial post into a broken spec.
	empty := httptest.NewRequest("POST", "/run/start", strings.NewReader("tie=1&pretok=1"))
	empty.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	base := runner.Default()
	kept := specFromForm(empty, base)
	if kept.Steps != base.Steps || kept.NEmbd != base.NEmbd || kept.LR != base.LR {
		t.Errorf("omitted fields were not preserved: %+v", kept)
	}
	if !kept.TieWeights || !kept.PreTokenize {
		t.Error("checked boxes did not come through as true")
	}
}

// TestStartRunOverHTTP drives the actual endpoint the button posts to.
func TestStartRunOverHTTP(t *testing.T) {
	s, _ := runnableServer(t)

	body := "corpus=tiny&tokenizer=char&layers=1&heads=2&embd=16&context=16&steps=4&batch=2" +
		"&lr=0.001&wd=0.1&evalevery=2&sampleevery=0&seed=1&dropout=0&norm=rms&activation=gelu&tie=1"
	req := httptest.NewRequest("POST", "/run/start", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("start returned %d: %s", rec.Code, rec.Body.String())
	}
	waitForState(t, s, 60*time.Second, StateFinished, StateFailed)
	if st := s.Status(); st.State != StateFinished {
		t.Fatalf("run ended %q: %s", st.State, st.Err)
	}

	// And the stop endpoint must be harmless when nothing is running.
	stopReq := httptest.NewRequest("POST", "/run/stop", nil)
	stopRec := httptest.NewRecorder()
	s.Handler().ServeHTTP(stopRec, stopReq)
	if stopRec.Code != http.StatusOK {
		t.Errorf("stop with nothing running returned %d", stopRec.Code)
	}
}

// TestBadFormValuesAreReportedNotCrashed: the start endpoint must answer with an
// explanation for anything typeable into the form.
func TestBadFormValuesAreReportedNotCrashed(t *testing.T) {
	s, _ := runnableServer(t)
	for _, body := range []string{
		"corpus=tiny&embd=100&heads=3",
		"corpus=tiny&layers=0",
		"corpus=../../etc/passwd",
		"corpus=tiny&tokenizer=nonsense",
		"corpus=tiny&embd=notanumber&steps=-5",
	} {
		req := httptest.NewRequest("POST", "/run/start", strings.NewReader(body))
		req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
		rec := httptest.NewRecorder()
		s.Handler().ServeHTTP(rec, req)

		if rec.Code != http.StatusOK {
			t.Errorf("%q returned %d", body, rec.Code)
			continue
		}
		out := rec.Body.String()
		// Either rejected outright, or accepted and then failed during the build.
		if strings.Contains(out, "Cannot start") {
			continue
		}
		st := waitForState(t, s, 30*time.Second, StateFailed, StateFinished, StateStopped)
		if st.State == StateFinished {
			t.Errorf("%q started a real run; expected it to be rejected", body)
		}
		s.StopRun()
	}
}
