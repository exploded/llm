package web

import (
	"bytes"
	"math"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/exploded/llm/internal/ckpt"
)

// post drives a form endpoint the way HTMX does and returns the fragment.
func post(t *testing.T, s *Server, path string, form url.Values) string {
	t.Helper()
	req := httptest.NewRequest("POST", path, strings.NewReader(form.Encode()))
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("POST %s returned %d: %s", path, rec.Code, tail(rec.Body.String(), 300))
	}
	return rec.Body.String()
}

// postMultipart submits the way the browser does.
//
// The bundled hx- shim sends a FormData, which is multipart/form-data — not the
// urlencoded body that post() above sends and that every handler test used. The
// two are parsed by different code paths in net/http, and a handler can work
// perfectly under one and read every field as empty under the other. So at least
// one test per form-heavy endpoint goes through this instead.
func postMultipart(t *testing.T, s *Server, path string, form url.Values) string {
	t.Helper()
	var body bytes.Buffer
	mw := multipart.NewWriter(&body)
	for k, vs := range form {
		for _, v := range vs {
			if err := mw.WriteField(k, v); err != nil {
				t.Fatal(err)
			}
		}
	}
	if err := mw.Close(); err != nil {
		t.Fatal(err)
	}

	req := httptest.NewRequest("POST", path, &body)
	req.Header.Set("Content-Type", mw.FormDataContentType())
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("POST %s (multipart) returned %d: %s", path, rec.Code, tail(rec.Body.String(), 300))
	}
	return rec.Body.String()
}

func get(t *testing.T, s *Server, path string) string {
	t.Helper()
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, httptest.NewRequest("GET", path, nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("GET %s returned %d: %s", path, rec.Code, tail(rec.Body.String(), 300))
	}
	return rec.Body.String()
}

// waitForTask polls until a background task finishes, then returns its state.
func waitForTask(t *testing.T, s *Server, name string, deadline time.Duration) task {
	t.Helper()
	stop := time.Now().Add(deadline)
	for time.Now().Before(stop) {
		if st := s.taskState(name); st.Done {
			return st
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("task %q did not finish within %s", name, deadline)
	return task{}
}

// ---------------------------------------------------------------------------
// Corpora
// ---------------------------------------------------------------------------

// The corpus page must offer everything the project can produce. The failure this
// guards against is the one the page was built to fix: capabilities that exist in
// the code but are invisible in the UI.
func TestCorpusPageOffersEverySourceAndTask(t *testing.T) {
	s, _ := runnableServer(t)
	body := get(t, s, "/corpus")

	for _, want := range []string{
		"shakespeare", "tinystories", // downloadable
		"copy", "reverse", "addition", "sort", "induction", "modadd", "grammar", // synthetic
	} {
		if !strings.Contains(body, ">"+want+"<") {
			t.Errorf("corpus page does not offer %q", want)
		}
	}
}

func TestGenerateCorpusFromTheUI(t *testing.T) {
	s, dir := runnableServer(t)

	post(t, s, "/corpus/generate", url.Values{
		"kind": {"addition"}, "lines": {"200"}, "seed": {"5"}, "maxterm": {"9"},
	})
	st := waitForTask(t, s, taskCorpus, 20*time.Second)
	if st.Err != "" {
		t.Fatalf("generate failed: %s", st.Err)
	}

	if _, err := os.Stat(filepath.Join(dir, "addition.txt")); err != nil {
		t.Fatalf("addition.txt was not written: %v", err)
	}
	// And it must now be selectable on the run form, which is the whole point.
	if !strings.Contains(get(t, s, "/run"), `value="addition"`) {
		t.Error("the generated corpus is not offered on the run form")
	}
}

func TestGenerateRejectsUnknownTask(t *testing.T) {
	s, _ := runnableServer(t)
	post(t, s, "/corpus/generate", url.Values{"kind": {"nonsense"}, "lines": {"10"}})
	st := waitForTask(t, s, taskCorpus, 10*time.Second)
	if st.Err == "" {
		t.Fatal("generating an unknown task reported success")
	}
}

func TestDeleteCorpusIsRefusedWhileTrainingOnIt(t *testing.T) {
	s, _ := runnableServer(t)
	spec := tinySpec()
	spec.Steps = 100000 // long enough to still be running
	if err := s.StartRun(spec); err != nil {
		t.Fatal(err)
	}
	waitForState(t, s, 20*time.Second, StateRunning)
	defer s.StopRun()

	body := post(t, s, "/corpus/delete", url.Values{"name": {"tiny"}})
	if !strings.Contains(body, "training on") {
		t.Errorf("deleting the in-use corpus was not refused:\n%s", tail(body, 300))
	}
	if _, err := os.Stat(filepath.Join(s.CorpusDir(), "tiny.txt")); err != nil {
		t.Error("the corpus was deleted out from under the run")
	}
}

// ---------------------------------------------------------------------------
// Checkpoints
// ---------------------------------------------------------------------------

// The round trip that did not exist before: train, save, load, and have the model
// still work. Previously a UI-started run threw its weights away.
func TestCheckpointSaveLoadRoundTrip(t *testing.T) {
	s, _ := runnableServer(t)
	runs := t.TempDir()
	s.SetCheckpointDir(runs)

	if err := s.StartRun(tinySpec()); err != nil {
		t.Fatal(err)
	}
	waitForState(t, s, 60*time.Second, StateFinished)

	post(t, s, "/checkpoints/save", url.Values{"name": {"round-trip"}})

	entries := ckpt.List(runs)
	if len(entries) != 1 {
		t.Fatalf("got %d checkpoints, want 1", len(entries))
	}
	if !entries[0].Usable() {
		t.Fatalf("saved checkpoint is not usable: err=%q tokenizer=%v",
			entries[0].Err, entries[0].HasTokenizer)
	}

	// Replace the live model with nothing, then load it back.
	s.installBundle("", &ckpt.Bundle{})
	s.runMu.Lock()
	s.opts.Model, s.opts.Tokenizer = nil, nil
	s.runMu.Unlock()

	body := post(t, s, "/checkpoints/load", url.Values{"name": {"round-trip.ckpt"}})
	if strings.Contains(body, "Cannot do that") {
		t.Fatalf("load was refused:\n%s", tail(body, 400))
	}
	if s.snapshotOpts().Model == nil {
		t.Fatal("no model installed after loading a checkpoint")
	}
	if s.loadedName() != "round-trip.ckpt" {
		t.Errorf("loaded name = %q", s.loadedName())
	}

	// Generation must work from the loaded model, which is what makes it useful.
	gen := post(t, s, "/playground/generate", url.Values{"prompt": {"to be"}, "max": {"5"}})
	if strings.Contains(gen, "No model") {
		t.Errorf("playground still reports no model after loading:\n%s", tail(gen, 300))
	}
}

// hx-include takes a CSS selector, so an id built from a file name is a trap:
// "#evalcorpus-shakespeare-char.ckpt" parses as id "evalcorpus-shakespeare-char"
// with class "ckpt" and matches nothing, so the select is silently never
// included and the request goes out without the corpus it needs. Nothing in Go
// catches that — the handler tests post their own form values — so it is checked
// on the markup directly.
func TestGeneratedIDsAreSelectorSafe(t *testing.T) {
	s, dir := runnableServer(t)
	runs := t.TempDir()
	s.SetCheckpointDir(runs)

	// A corpus whose name contains a dot too, since nothing stops one existing.
	if err := os.WriteFile(filepath.Join(dir, "my.data.txt"),
		[]byte(strings.Repeat("abcdef\n", 200)), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := s.StartRun(tinySpec()); err != nil {
		t.Fatal(err)
	}
	waitForState(t, s, 60*time.Second, StateFinished)
	post(t, s, "/checkpoints/save", url.Values{"name": {"dotted.name"}})

	for _, page := range []string{"/corpus", "/checkpoints"} {
		for _, sel := range hxIncludeSelectors(get(t, s, page)) {
			id, ok := strings.CutPrefix(sel, "#")
			if !ok {
				t.Errorf("%s: hx-include %q is not a plain id selector", page, sel)
				continue
			}
			// Anything beyond these turns the rest of the id into a class,
			// attribute or combinator as far as a CSS parser is concerned.
			if i := strings.IndexFunc(id, func(r rune) bool {
				return !(r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' ||
					r >= '0' && r <= '9' || r == '-' || r == '_')
			}); i >= 0 {
				t.Errorf("%s: hx-include %q contains %q at %d, which a CSS parser will not read as part of the id",
					page, sel, id[i:i+1], i)
			}
		}
	}
}

// hxIncludeSelectors pulls every hx-include="..." value out of rendered markup.
func hxIncludeSelectors(body string) []string {
	var out []string
	rest := body
	for {
		i := strings.Index(rest, `hx-include="`)
		if i < 0 {
			return out
		}
		rest = rest[i+len(`hx-include="`):]
		j := strings.IndexByte(rest, '"')
		if j < 0 {
			return out
		}
		out = append(out, rest[:j])
		rest = rest[j:]
	}
}

// And the ids those selectors point at must actually be present, or the same
// silent-omission bug reappears from the other end.
func TestHxIncludeTargetsExist(t *testing.T) {
	s, _ := runnableServer(t)
	runs := t.TempDir()
	s.SetCheckpointDir(runs)
	if err := s.StartRun(tinySpec()); err != nil {
		t.Fatal(err)
	}
	waitForState(t, s, 60*time.Second, StateFinished)
	post(t, s, "/checkpoints/save", url.Values{"name": {"dotted.name"}})

	for _, page := range []string{"/corpus", "/checkpoints"} {
		body := get(t, s, page)
		for _, sel := range hxIncludeSelectors(body) {
			id := strings.TrimPrefix(sel, "#")
			if !strings.Contains(body, `id="`+id+`"`) {
				t.Errorf("%s: hx-include %q points at an id that is not on the page", page, sel)
			}
		}
	}
}

// A form wired to anything but submit is broken in a way that is easy to miss:
// the bundled hx- shim binds the trigger to the form element, so clicking a
// field posts the form while the real submit button falls through to a native
// submission that navigates away. The shim now defaults forms to submit, and
// this keeps the markup honest as well.
func TestEveryFormSubmitsOnSubmit(t *testing.T) {
	s, _ := runnableServer(t)
	for _, page := range []string{
		"/run", "/corpus", "/checkpoints", "/tokenizer", "/study", "/playground", "/chat",
	} {
		body := get(t, s, page)
		for _, tag := range formTags(body) {
			if !strings.Contains(tag, "hx-post") && !strings.Contains(tag, "hx-get") {
				continue
			}
			if !strings.Contains(tag, `hx-trigger="submit"`) {
				t.Errorf("%s: form is not triggered on submit: %s", page, tag)
			}
		}
	}
}

// A number input with both min and step only accepts min + n*step. Set them
// carelessly and the field rejects the very value the page put in it — at which
// point the browser refuses to submit, the submit event never fires, and the
// button appears to do nothing at all. No server-side test can see this, because
// the request is never made.
//
// The fields here are all ones where any sensible value is legitimate and the
// server validates properly, so step exists only to make the spinner arrows
// useful. It must not also be a filter.
func TestNumberInputsAcceptTheirOwnDefaults(t *testing.T) {
	s, _ := runnableServer(t)
	if err := s.StartRun(tinySpec()); err != nil {
		t.Fatal(err)
	}
	waitForState(t, s, 60*time.Second, StateFinished)

	for _, page := range []string{"/run", "/corpus", "/checkpoints", "/tokenizer", "/study", "/playground", "/chat"} {
		for _, in := range numberInputs(get(t, s, page)) {
			if in.step == "" || in.step == "any" || in.value == "" {
				continue
			}
			value, ok1 := parseNum(in.value)
			step, ok2 := parseNum(in.step)
			if !ok1 || !ok2 || step == 0 {
				continue
			}
			base := 0.0
			if in.min != "" {
				if m, ok := parseNum(in.min); ok {
					base = m
				}
			}
			// Compared on a scaled integer so that 0.0002 against a step of 0.00005
			// is not judged by floating-point luck.
			n := (value - base) / step
			if math.Abs(n-math.Round(n)) > 1e-6 {
				t.Errorf("%s: input %q has value=%s but min=%s step=%s, which only permits %s+n*%s — "+
					"the browser will refuse to submit this form",
					page, in.name, in.value, in.min, in.step, in.min, in.step)
			}
			if in.min != "" && value < base {
				t.Errorf("%s: input %q value=%s is below its own min=%s", page, in.name, in.value, in.min)
			}
			if in.max != "" {
				if mx, ok := parseNum(in.max); ok && value > mx {
					t.Errorf("%s: input %q value=%s is above its own max=%s", page, in.name, in.value, in.max)
				}
			}
		}
	}
}

type numInput struct{ name, value, min, max, step string }

func numberInputs(body string) []numInput {
	var out []numInput
	for _, tag := range tagsNamed(body, "<input") {
		if !strings.Contains(tag, `type="number"`) {
			continue
		}
		out = append(out, numInput{
			name:  attr(tag, "name"),
			value: attr(tag, "value"),
			min:   attr(tag, "min"),
			max:   attr(tag, "max"),
			step:  attr(tag, "step"),
		})
	}
	return out
}

func attr(tag, name string) string {
	i := strings.Index(tag, name+`="`)
	if i < 0 {
		return ""
	}
	rest := tag[i+len(name)+2:]
	j := strings.IndexByte(rest, '"')
	if j < 0 {
		return ""
	}
	return rest[:j]
}

func parseNum(s string) (float64, bool) {
	v, err := strconv.ParseFloat(strings.TrimSpace(s), 64)
	return v, err == nil
}

func tagsNamed(body, open string) []string {
	var out []string
	rest := body
	for {
		i := strings.Index(rest, open)
		if i < 0 {
			return out
		}
		rest = rest[i:]
		j := strings.IndexByte(rest, '>')
		if j < 0 {
			return out
		}
		out = append(out, rest[:j+1])
		rest = rest[j:]
	}
}

func formTags(body string) []string {
	var out []string
	rest := body
	for {
		i := strings.Index(rest, "<form")
		if i < 0 {
			return out
		}
		rest = rest[i:]
		j := strings.IndexByte(rest, '>')
		if j < 0 {
			return out
		}
		out = append(out, rest[:j+1])
		rest = rest[j:]
	}
}

func TestCheckpointSaveRejectsBadNames(t *testing.T) {
	s, _ := runnableServer(t)
	s.SetCheckpointDir(t.TempDir())
	if err := s.StartRun(tinySpec()); err != nil {
		t.Fatal(err)
	}
	waitForState(t, s, 60*time.Second, StateFinished)

	for _, bad := range []string{"", "  ", "../escape", `sub\dir`, "a/b"} {
		body := post(t, s, "/checkpoints/save", url.Values{"name": {bad}})
		if !strings.Contains(body, "Cannot do that") {
			t.Errorf("save accepted %q", bad)
		}
	}
}

func TestCheckpointSaveRefusedWithNoModel(t *testing.T) {
	s, _ := runnableServer(t)
	s.SetCheckpointDir(t.TempDir())
	body := post(t, s, "/checkpoints/save", url.Values{"name": {"nothing"}})
	if !strings.Contains(body, "no model to save") {
		t.Errorf("expected a refusal, got:\n%s", tail(body, 300))
	}
}

func TestCheckpointEvalProducesBitsPerByte(t *testing.T) {
	s, _ := runnableServer(t)
	runs := t.TempDir()
	s.SetCheckpointDir(runs)

	if err := s.StartRun(tinySpec()); err != nil {
		t.Fatal(err)
	}
	waitForState(t, s, 60*time.Second, StateFinished)
	post(t, s, "/checkpoints/save", url.Values{"name": {"scored"}})

	post(t, s, "/checkpoints/eval", url.Values{
		"name": {"scored.ckpt"}, "corpus": {"tiny"}, "batch": {"2"},
	})
	st := waitForTask(t, s, taskCkpt, 90*time.Second)
	if st.Err != "" {
		t.Fatalf("eval failed: %s", st.Err)
	}
	for _, want := range []string{"bits/byte", "perplexity", "compression"} {
		if !strings.Contains(st.Result, want) {
			t.Errorf("eval result is missing %q:\n%s", want, tail(st.Result, 400))
		}
	}
}

func TestCheckpointLoadRefusedWhileTraining(t *testing.T) {
	s, _ := runnableServer(t)
	runs := t.TempDir()
	s.SetCheckpointDir(runs)

	if err := s.StartRun(tinySpec()); err != nil {
		t.Fatal(err)
	}
	waitForState(t, s, 60*time.Second, StateFinished)
	post(t, s, "/checkpoints/save", url.Values{"name": {"a"}})

	long := tinySpec()
	long.Steps = 100000
	if err := s.StartRun(long); err != nil {
		t.Fatal(err)
	}
	waitForState(t, s, 20*time.Second, StateRunning)
	defer s.StopRun()

	body := post(t, s, "/checkpoints/load", url.Values{"name": {"a.ckpt"}})
	if !strings.Contains(body, "stop it before") {
		t.Errorf("loading during a run was not refused:\n%s", tail(body, 300))
	}
}

func TestCheckpointDeleteRemovesBothFiles(t *testing.T) {
	s, _ := runnableServer(t)
	runs := t.TempDir()
	s.SetCheckpointDir(runs)

	if err := s.StartRun(tinySpec()); err != nil {
		t.Fatal(err)
	}
	waitForState(t, s, 60*time.Second, StateFinished)
	post(t, s, "/checkpoints/save", url.Values{"name": {"doomed"}})
	post(t, s, "/checkpoints/delete", url.Values{"name": {"doomed.ckpt"}})

	if len(ckpt.List(runs)) != 0 {
		t.Error("checkpoint survived deletion")
	}
	if _, err := os.Stat(filepath.Join(runs, "doomed.ckpt.tok")); !os.IsNotExist(err) {
		t.Error("tokenizer file was left behind")
	}
}

// ---------------------------------------------------------------------------
// Tokenizer benchmark
// ---------------------------------------------------------------------------

func TestTokenizerBenchProducesATable(t *testing.T) {
	s, _ := runnableServer(t)
	post(t, s, "/tokenizer/bench", url.Values{
		"corpus": {"tiny"}, "merges": {"16,32"}, "wordvocab": {"64"}, "embed": {"16"},
	})
	st := waitForTask(t, s, taskBench, 120*time.Second)
	if st.Err != "" {
		t.Fatalf("bench failed: %s", st.Err)
	}
	for _, want := range []string{"bytes/tok", "unk%", "embed params", "byte", "char", "word", "bpe"} {
		if !strings.Contains(st.Result, want) {
			t.Errorf("bench table is missing %q", want)
		}
	}
}

func TestTokenizerBenchRejectsUnknownCorpus(t *testing.T) {
	s, _ := runnableServer(t)
	post(t, s, "/tokenizer/bench", url.Values{"corpus": {"../etc/passwd"}, "merges": {"8"}})
	st := waitForTask(t, s, taskBench, 30*time.Second)
	if st.Err == "" {
		t.Fatal("bench accepted a corpus outside the corpus directory")
	}
}

// ---------------------------------------------------------------------------
// One job at a time
// ---------------------------------------------------------------------------

// Training, fine-tuning and the study all want the same CPU. Starting one while
// another runs must replace it rather than run both at half speed into one chart.
func TestStartingAStudyStopsATrainingRun(t *testing.T) {
	s, _ := runnableServer(t)
	long := tinySpec()
	long.Steps = 100000
	if err := s.StartRun(long); err != nil {
		t.Fatal(err)
	}
	waitForState(t, s, 20*time.Second, StateRunning)

	// Multipart deliberately: this is the endpoint that reads a repeated field
	// (the variant checkboxes) out of r.Form, so it is the one that has to parse
	// the body itself, and the one where getting that wrong reads every field as
	// empty rather than failing.
	postMultipart(t, s, "/study/start", url.Values{
		"corpus": {"tiny"}, "budget": {"128"}, "batch": {"2"}, "context": {"16"},
		"layers": {"1"}, "embd": {"16"}, "lr": {"0.001"}, "seed": {"1"},
		"variant": {"char"},
	})

	if st := s.Status(); st.Kind != JobStudy {
		t.Fatalf("job kind = %q, want %q", st.Kind, JobStudy)
	}
	waitForState(t, s, 90*time.Second, StateFinished, StateStopped, StateFailed)

	if st := s.Status(); st.State == StateFailed {
		t.Fatalf("study failed: %s", st.Err)
	}
	body := get(t, s, "/study/status")
	if !strings.Contains(body, "BITS/BYTE") {
		t.Errorf("study produced no results table:\n%s", tail(body, 400))
	}
}

func TestStudyRejectsBadSpec(t *testing.T) {
	s, _ := runnableServer(t)
	// A budget below one step cannot produce a single training step, and saying so
	// is better than running zero steps and reporting a number.
	body := post(t, s, "/study/start", url.Values{
		"corpus": {"tiny"}, "budget": {"1"}, "batch": {"16"}, "context": {"128"},
		"layers": {"1"}, "embd": {"16"}, "lr": {"0.001"}, "variant": {"char"},
	})
	if !strings.Contains(body, "Cannot start") {
		t.Errorf("an impossible budget was accepted:\n%s", tail(body, 300))
	}
}

func TestStudyRejectsUnknownCorpus(t *testing.T) {
	s, _ := runnableServer(t)
	body := post(t, s, "/study/start", url.Values{
		"corpus": {"../secrets"}, "budget": {"1000"}, "batch": {"2"}, "context": {"16"},
		"layers": {"1"}, "embd": {"16"}, "lr": {"0.001"}, "variant": {"char"},
	})
	if !strings.Contains(body, "Cannot start") {
		t.Errorf("study accepted a corpus outside the corpus directory:\n%s", tail(body, 300))
	}
}

// ---------------------------------------------------------------------------
// Fine-tuning
// ---------------------------------------------------------------------------

// The full base-to-chat pipeline, at the smallest size that still exercises both
// stages. It is slow, so it checks the shape of the result rather than its
// quality — accuracy at this size is not meaningful.
func TestFineTuningProducesAChatModel(t *testing.T) {
	if testing.Short() {
		t.Skip("fine-tuning runs two training stages")
	}
	s, _ := runnableServer(t)
	runs := t.TempDir()
	s.SetCheckpointDir(runs)

	post(t, s, "/chat/train", url.Values{
		"conversations": {"120"}, "pretrainsteps": {"4"}, "steps": {"4"},
		"batch": {"2"}, "layers": {"1"}, "heads": {"2"}, "embd": {"16"},
		"context": {"64"}, "merges": {"32"},
		"pretrainlr": {"0.001"}, "lr": {"0.0002"}, "seed": {"1"},
		"save": {"chat-test"},
	})
	waitForState(t, s, 180*time.Second, StateFinished, StateFailed, StateStopped)

	if st := s.Status(); st.State != StateFinished {
		t.Fatalf("fine-tuning ended in %q: %s", st.State, st.Err)
	}

	// The chat page must now be live, which it was not before.
	s.mu.RLock()
	ready := s.chatTmpl != nil
	s.mu.RUnlock()
	if !ready {
		t.Error("the chat template was not attached after fine-tuning")
	}
	if !strings.Contains(get(t, s, "/chat"), "Conversation") {
		t.Error("the chat page did not become available")
	}

	// And it must have saved, with a loadable tokenizer beside it.
	entries := ckpt.List(runs)
	if len(entries) != 1 || !entries[0].Usable() {
		t.Fatalf("chat checkpoint not saved usably: %+v", entries)
	}

	body := get(t, s, "/chat/status")
	if !strings.Contains(body, "held-out accuracy") || !strings.Contains(body, "loss mask") {
		t.Errorf("the result panel is missing its headline figures:\n%s", tail(body, 400))
	}
}

func TestFineTuningRejectsBadSpec(t *testing.T) {
	s, _ := runnableServer(t)
	// Width must divide by the head count, which is the mistake most easily made
	// by hand.
	body := post(t, s, "/chat/train", url.Values{
		"conversations": {"100"}, "steps": {"1"}, "pretrainsteps": {"1"},
		"layers": {"1"}, "heads": {"3"}, "embd": {"16"}, "context": {"32"},
		"merges": {"16"}, "batch": {"2"},
		"pretrainlr": {"0.001"}, "lr": {"0.0002"},
	})
	if !strings.Contains(body, "Cannot start") {
		t.Errorf("an invalid model shape was accepted:\n%s", tail(body, 300))
	}
}

func TestFineTuningRejectsBadSaveNameBeforeTraining(t *testing.T) {
	s, _ := runnableServer(t)
	// The name is checked up front rather than after two training stages, which
	// is the difference between a message and a wasted quarter of an hour.
	body := post(t, s, "/chat/train", url.Values{
		"conversations": {"100"}, "steps": {"1"}, "pretrainsteps": {"1"},
		"layers": {"1"}, "heads": {"2"}, "embd": {"16"}, "context": {"32"},
		"merges": {"16"}, "batch": {"2"},
		"pretrainlr": {"0.001"}, "lr": {"0.0002"},
		"save": {"../escape"},
	})
	if !strings.Contains(body, "Cannot start") {
		t.Errorf("a bad save name was accepted:\n%s", tail(body, 300))
	}
	if s.Status().Active {
		t.Error("training started despite the bad save name")
	}
}
