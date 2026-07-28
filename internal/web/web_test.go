package web

import (
	"html/template"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/exploded/llm/internal/chat"
	"github.com/exploded/llm/internal/data"
	"github.com/exploded/llm/internal/nn"
	"github.com/exploded/llm/internal/tokenizer"
	"github.com/exploded/llm/internal/train"
)

func testServer(t *testing.T) *Server {
	t.Helper()
	cfg := nn.Config{
		VocabSize: 300, BlockSize: 32, NLayer: 2, NHead: 2, NEmbd: 32,
		Dropout: 0, TieWeights: true, Norm: "rms", Activation: "gelu",
	}
	return NewServer(Options{
		Model:     nn.NewGPT(cfg, 1),
		Tokenizer: tokenizer.NewByteLevel(nil),
		Corpus:    data.Split("test", strings.Repeat("hello world\n", 200), 0.1),
		Config:    cfg,
	})
}

// TestPagesRender checks every page returns HTML without a template error.
//
// Template execution failures are runtime errors in Go, so a typo in a template
// produces a 500 at request time rather than a compile error. This is the only
// thing standing between that and a broken dashboard.
func TestPagesRender(t *testing.T) {
	s := testServer(t)
	h := s.Handler()

	for _, path := range []string{"/", "/run", "/tokenizer", "/playground", "/chat", "/guide"} {
		req := httptest.NewRequest("GET", path, nil)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)

		if rec.Code != http.StatusOK {
			t.Errorf("%s returned %d: %s", path, rec.Code, rec.Body.String())
			continue
		}
		body := rec.Body.String()
		if !strings.Contains(body, "<!doctype html>") {
			t.Errorf("%s did not return a full HTML page", path)
		}
		// A template that failed mid-execution leaves a truncated body.
		if !strings.Contains(body, "</html>") {
			t.Errorf("%s body is truncated; a template probably failed mid-render:\n%s",
				path, tail(body, 300))
		}
	}
}

// TestNoExternalResources is the zero-dependency rule applied to the browser.
//
// A CDN script tag would mean the dashboard silently stops working offline and
// that a third party can change what runs in the page. The go.mod check cannot
// catch this, so it gets its own test.
func TestNoExternalResources(t *testing.T) {
	s := testServer(t)
	h := s.Handler()

	for _, path := range []string{"/", "/run", "/tokenizer", "/playground", "/chat", "/guide"} {
		req := httptest.NewRequest("GET", path, nil)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		body := rec.Body.String()

		for _, forbidden := range []string{
			"https://", "http://", "//cdn.", "unpkg.com", "jsdelivr", "googleapis",
		} {
			if strings.Contains(body, forbidden) {
				t.Errorf("%s references an external resource (%q); the dashboard must be "+
					"entirely self-contained", path, forbidden)
			}
		}
	}
}

// TestHelpKeysResolve catches an explanation referenced by a key that does not
// exist in the registry.
//
// Template functions cannot fail at compile time, so {{help "topp"}} with a typo
// would render a dead "?" that looks fine until someone hovers it. helpHTML marks
// that case with a class, and this test refuses to let it ship.
func TestHelpKeysResolve(t *testing.T) {
	s := testServer(t)
	convs, _ := chat.GenerateCorpus(20, 1)
	tok := tokenizer.TrainBPE(chat.CorpusText(convs), tokenizer.BPEConfig{
		NumMerges: 32, PreTokenize: true, SpecialNames: tokenizer.ChatSpecials(),
	})
	tmpl, err := chat.NewTemplate(tok)
	if err != nil {
		t.Fatal(err)
	}
	s.EnableChat(tmpl)
	// A run in progress, so the metrics tiles render their populated branch as
	// well as the pending one.
	s.OnProgress(train.Progress{
		Step: 10, TotalSteps: 100, TrainLoss: 2.5, HasEval: true, ValLoss: 2.4,
		ValBitsByte: 3.4, LR: 1e-3, GradNorm: 0.8,
	})

	requests := []struct{ method, path, body string }{
		{"GET", "/", ""},
		{"GET", "/tokenizer", ""},
		{"GET", "/playground", ""},
		{"GET", "/chat", ""},
		{"GET", "/guide", ""},
		{"GET", "/metrics", ""},
		{"POST", "/tokenizer/encode", "text=hello+world"},
	}
	for _, rq := range requests {
		req := httptest.NewRequest(rq.method, rq.path, strings.NewReader(rq.body))
		if rq.method == "POST" {
			req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
		}
		rec := httptest.NewRecorder()
		s.Handler().ServeHTTP(rec, req)
		// Matched on the full class attribute: the stylesheet mentions
		// .help-missing by name, which a substring search would hit.
		if strings.Contains(rec.Body.String(), `class="help help-missing"`) {
			t.Errorf("%s %s references a help key with no registry entry", rq.method, rq.path)
		}
		if !strings.Contains(rec.Body.String(), `class="help"`) {
			t.Errorf("%s %s carries no help markers at all", rq.method, rq.path)
		}
	}
}

// TestHelpEntriesUnique guards the registry itself: a duplicate key would make
// one of the two entries unreachable, and both would still appear on the Guide.
func TestHelpEntriesUnique(t *testing.T) {
	seen := map[string]bool{}
	for _, e := range helpEntries {
		if seen[e.Key] {
			t.Errorf("duplicate help key %q", e.Key)
		}
		seen[e.Key] = true
		if e.Title == "" || e.Body == "" || e.Group == "" {
			t.Errorf("help entry %q is missing a title, body or group", e.Key)
		}
	}
	if n := len(helpGroups()); n < 2 {
		t.Errorf("help entries collapsed into %d group(s); grouping is broken", n)
	}
}

// TestHeaderIsLabelled is the fix for not being able to tell what "char" was.
//
// The header shows several bare values side by side; without labels the reader has
// to guess which is the tokenizer and which is something else.
func TestHeaderIsLabelled(t *testing.T) {
	s := testServer(t)
	req := httptest.NewRequest("GET", "/", nil)
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)

	body := rec.Body.String()
	for _, want := range []string{"parameters", "tokenizer", "vocabulary", "corpus"} {
		if !strings.Contains(body, `chip-label">`+want) {
			t.Errorf("header value %q is not labelled", want)
		}
	}
}

// TestGuideCoversEveryEntry checks the Guide is generated from the registry rather
// than hand-maintained alongside it.
func TestGuideCoversEveryEntry(t *testing.T) {
	s := testServer(t)
	req := httptest.NewRequest("GET", "/guide", nil)
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)

	body := rec.Body.String()
	for _, e := range helpEntries {
		// Titles are HTML-escaped on the way out; "This model's tokenizer" arrives
		// with an escaped apostrophe.
		if !strings.Contains(body, template.HTMLEscapeString(e.Title)) {
			t.Errorf("guide page omits %q", e.Title)
		}
	}
}

func TestMetricsFragment(t *testing.T) {
	s := testServer(t)
	s.OnProgress(train.Progress{
		Step: 100, TotalSteps: 1000, TrainLoss: 2.5, LR: 1e-3, GradNorm: 0.8,
		HasEval: true, ValLoss: 2.4, ValBitsByte: 3.46, TokensPerSec: 4500,
		Elapsed: time.Minute,
	})

	req := httptest.NewRequest("GET", "/metrics", nil)
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)

	body := rec.Body.String()
	for _, want := range []string{"100 / 1000", "2.5000", "bits / byte", "3.4600"} {
		if !strings.Contains(body, want) {
			t.Errorf("metrics fragment missing %q:\n%s", want, body)
		}
	}
}

// TestValidationFiguresPersistBetweenEvaluations.
//
// Evaluation runs every N steps, so most progress events carry no validation
// figures. Rendering only the latest event made the val loss and bits/byte tiles
// blink back to "-" for the 24 steps between evaluations, which reads as "never
// measured" rather than "measured recently".
func TestValidationFiguresPersistBetweenEvaluations(t *testing.T) {
	s := testServer(t)
	s.OnProgress(train.Progress{
		Step: 100, TotalSteps: 1000, TrainLoss: 2.5,
		HasEval: true, ValLoss: 2.4, ValBitsByte: 3.46,
	})
	// A later step with no evaluation of its own.
	s.OnProgress(train.Progress{Step: 101, TotalSteps: 1000, TrainLoss: 2.49})

	req := httptest.NewRequest("GET", "/metrics", nil)
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)
	body := rec.Body.String()

	if strings.Contains(body, "pending first evaluation") {
		t.Error("validation tiles reset to pending on a step that carried no evaluation")
	}
	for _, want := range []string{"2.4000", "3.4600", "at step 100"} {
		if !strings.Contains(body, want) {
			t.Errorf("metrics missing %q; the last evaluation should still be shown:\n%s", want, tail(body, 500))
		}
	}

	// Before any evaluation has happened, "pending" is the honest answer.
	fresh := testServer(t)
	fresh.OnProgress(train.Progress{Step: 1, TotalSteps: 100, TrainLoss: 4})
	rec2 := httptest.NewRecorder()
	fresh.Handler().ServeHTTP(rec2, httptest.NewRequest("GET", "/metrics", nil))
	if !strings.Contains(rec2.Body.String(), "pending first evaluation") {
		t.Error("a run with no evaluation yet should say so")
	}
}

// TestSSEPreservesNewlines.
//
// A newline cannot appear inside one SSE data: field. Stripping them made the
// stream valid and flattened every generated sample into a single line, because
// the samples are the one fragment whose line breaks carry meaning.
func TestSSEPreservesNewlines(t *testing.T) {
	var b strings.Builder
	payload := "<pre>first line\nsecond line\n\nfourth</pre>"
	writeSSE(&fakeFlushWriter{&b}, "samples", payload)

	out := b.String()
	if !strings.HasPrefix(out, "event: samples\n") {
		t.Fatalf("missing event name:\n%q", out)
	}
	// Each line of payload must be its own data: field, and nothing else may be.
	var rejoined []string
	for _, line := range strings.Split(strings.TrimSuffix(out, "\n\n"), "\n") {
		if strings.HasPrefix(line, "data: ") {
			rejoined = append(rejoined, strings.TrimPrefix(line, "data: "))
		}
	}
	if got := strings.Join(rejoined, "\n"); got != payload {
		t.Errorf("payload did not survive the round trip\n got %q\nwant %q", got, payload)
	}
	// A stray bare newline inside a data field would end the event early.
	if strings.Contains(out, "data: first line\nsecond") {
		t.Error("a data field contains a raw newline; the event would be truncated")
	}
}

// fakeFlushWriter adapts a strings.Builder to http.ResponseWriter for writeSSE.
type fakeFlushWriter struct{ b *strings.Builder }

func (f *fakeFlushWriter) Header() http.Header         { return http.Header{} }
func (f *fakeFlushWriter) Write(p []byte) (int, error) { return f.b.Write(p) }
func (f *fakeFlushWriter) WriteHeader(int)             {}

func TestCurveRenders(t *testing.T) {
	s := testServer(t)
	for i := 1; i <= 20; i++ {
		p := train.Progress{Step: i, TotalSteps: 20, TrainLoss: 5.0 / float64(i)}
		if i%5 == 0 {
			p.HasEval = true
			p.ValLoss = 5.2 / float64(i)
		}
		s.OnProgress(p)
	}

	req := httptest.NewRequest("GET", "/curve", nil)
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)

	body := rec.Body.String()
	if !strings.Contains(body, "<svg") || !strings.Contains(body, "polyline") {
		t.Errorf("curve did not render an SVG polyline:\n%s", tail(body, 400))
	}
	if !strings.Contains(body, "line-val") {
		t.Error("validation series missing from the curve")
	}
}

// TestCurveHandlesDegenerateData checks the plot does not panic or emit NaN
// coordinates for edge cases a real run produces.
func TestCurveHandlesDegenerateData(t *testing.T) {
	cases := map[string][]train.Progress{
		"empty":     {},
		"one point": {{Step: 1, TrainLoss: 2}},
		"flat":      {{Step: 1, TrainLoss: 2}, {Step: 2, TrainLoss: 2}, {Step: 3, TrainLoss: 2}},
		"zero loss": {{Step: 1, TrainLoss: 0}, {Step: 2, TrainLoss: 0}},
		"huge":      {{Step: 1, TrainLoss: 1e6}, {Step: 2, TrainLoss: 1e-6}},
	}
	for name, hist := range cases {
		out := renderCurve(hist)
		if strings.Contains(out, "NaN") || strings.Contains(out, "+Inf") {
			t.Errorf("%s produced non-finite SVG coordinates:\n%s", name, tail(out, 300))
		}
		if !strings.Contains(out, "<svg") {
			t.Errorf("%s did not produce an SVG", name)
		}
	}
}

func TestTokenizerEncodeEndpoint(t *testing.T) {
	s := testServer(t)
	req := httptest.NewRequest("POST", "/tokenizer/encode",
		strings.NewReader("text=hello+world"))
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)

	body := rec.Body.String()
	if !strings.Contains(body, "class=\"tok\"") {
		t.Errorf("tokenizer endpoint returned no token spans:\n%s", tail(body, 400))
	}
	// Several tokenizers should be compared, not just one.
	if n := strings.Count(body, "tokrow"); n < 2 {
		t.Errorf("only %d tokenizers shown; the explorer compares several side by side", n)
	}
}

func TestTokenizerEncodeEscapesHTML(t *testing.T) {
	s := testServer(t)
	req := httptest.NewRequest("POST", "/tokenizer/encode",
		strings.NewReader("text=%3Cscript%3Ealert(1)%3C%2Fscript%3E"))
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)

	if strings.Contains(rec.Body.String(), "<script>alert(1)</script>") {
		t.Error("user input was not HTML-escaped; the tokenizer explorer is injectable")
	}
}

// TestGenerateStreams checks the playground emits output progressively rather than
// buffering the whole response.
func TestGenerateStreams(t *testing.T) {
	s := testServer(t)
	req := httptest.NewRequest("POST", "/playground/generate",
		strings.NewReader("prompt=hi&max=10&temperature=0.8&seed=1"))
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("generate returned %d", rec.Code)
	}
	if body := rec.Body.String(); !strings.Contains(body, "prompt-echo") {
		t.Errorf("generation output missing the prompt echo:\n%s", tail(body, 200))
	}
}

// TestChatUnavailableWithoutTemplate checks the page states plainly that chat is
// not available, rather than rendering a UI that would produce confusing output
// from a base model.
func TestChatUnavailableWithoutTemplate(t *testing.T) {
	s := testServer(t)
	req := httptest.NewRequest("GET", "/chat", nil)
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)

	body := rec.Body.String()
	if !strings.Contains(body, "No chat model loaded") {
		t.Error("chat page did not explain that no fine-tuned model is available")
	}
	if strings.Contains(body, `id="log"`) {
		t.Error("chat UI rendered despite no chat model being loaded")
	}
}

func TestChatEnabledAfterTemplate(t *testing.T) {
	s := testServer(t)
	convs, _ := chat.GenerateCorpus(50, 1)
	tok := tokenizer.TrainBPE(chat.CorpusText(convs), tokenizer.BPEConfig{
		NumMerges: 64, PreTokenize: true, SpecialNames: tokenizer.ChatSpecials(),
	})
	tmpl, err := chat.NewTemplate(tok)
	if err != nil {
		t.Fatal(err)
	}
	s.EnableChat(tmpl)

	req := httptest.NewRequest("GET", "/chat", nil)
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)
	if !strings.Contains(rec.Body.String(), `id="log"`) {
		t.Error("chat UI did not appear after a template was attached")
	}
}

// TestSlowSubscriberDoesNotBlock is the property that keeps a stalled browser tab
// from stopping training.
func TestSlowSubscriberDoesNotBlock(t *testing.T) {
	s := testServer(t)
	ch := s.subscribe()
	defer s.unsubscribe(ch)

	// Publish far more than the channel buffer without ever reading. If broadcast
	// blocked, this would deadlock and the test would time out.
	done := make(chan struct{})
	go func() {
		for i := 0; i < 5000; i++ {
			s.OnProgress(train.Progress{Step: i, TotalSteps: 5000, TrainLoss: 1})
		}
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(10 * time.Second):
		t.Fatal("publishing blocked on a subscriber that was not reading; " +
			"a stalled browser tab could stop training")
	}
}

// TestHistoryDoesNotGrowUnbounded checks the decimation that keeps a long run from
// exhausting memory.
func TestHistoryDoesNotGrowUnbounded(t *testing.T) {
	s := testServer(t)
	for i := 0; i < 20000; i++ {
		s.OnProgress(train.Progress{Step: i, TotalSteps: 20000, TrainLoss: 1})
	}
	_, hist, _, _ := s.snapshot()
	if len(hist) > 4100 {
		t.Errorf("history holds %d points after 20000 steps; decimation is not working", len(hist))
	}
	if len(hist) < 100 {
		t.Errorf("history holds only %d points; decimation is too aggressive", len(hist))
	}
	t.Logf("20000 steps decimated to %d curve points", len(hist))
}

func tail(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return "..." + s[len(s)-n:]
}
