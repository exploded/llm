package web

import (
	"fmt"
	"html"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/exploded/llm/internal/metrics"
	"github.com/exploded/llm/internal/runner"
	"github.com/exploded/llm/internal/sample"
	"github.com/exploded/llm/internal/tokenizer"
	"github.com/exploded/llm/internal/train"
)

type dashboardData struct {
	Title     string
	Nav       string
	Config    any
	Model     string
	Tokenizer string
	Corpus    string
	VocabSize int
	Params    string

	// HasModel is false before the first run has been built. Every page has to
	// cope with that now: the dashboard can be started idle and left waiting for
	// someone to configure a run.
	HasModel bool
	CanRun   bool
}

func (s *Server) baseData(nav, title string) dashboardData {
	opts := s.snapshotOpts()
	d := dashboardData{
		Title:     title,
		Nav:       nav,
		Corpus:    "-",
		Tokenizer: "-",
		Params:    "-",
		CanRun:    s.CanRun(),
	}
	if opts.Corpus != nil {
		d.Corpus = fmt.Sprintf("%s (%s)", opts.Corpus.Name, humanBytes(opts.Corpus.Bytes()))
	}
	if opts.Tokenizer != nil {
		d.Tokenizer = opts.Tokenizer.Name()
		d.VocabSize = opts.Tokenizer.VocabSize()
	}
	if opts.Model != nil {
		d.Model = opts.Model.Describe()
		d.Params = humanCount(opts.Model.NumParams())
		d.HasModel = true
	}
	return d
}

func (s *Server) handleDashboard(w http.ResponseWriter, r *http.Request) {
	s.render(w, "dashboard.html", s.baseData("dashboard", "Training"))
}

type guidePageData struct {
	dashboardData
	Groups []helpGroup
}

// handleGuidePage renders every help entry in one place.
//
// The tooltips answer "what is this?" at the moment you are looking at it, which
// is the right thing while a run is in progress. But hover-only help cannot be
// read end to end, and someone meeting this material for the first time wants to
// read it end to end. Both views come from the same registry, so they cannot
// disagree.
func (s *Server) handleGuidePage(w http.ResponseWriter, r *http.Request) {
	s.render(w, "guide.html", guidePageData{
		dashboardData: s.baseData("guide", "Guide"),
		Groups:        helpGroups(),
	})
}

// handleEvents streams progress with Server-Sent Events.
//
// SSE rather than WebSockets: the data flows one way, it is text, and SSE needs no
// handshake, no framing and no library — the browser's built-in EventSource does
// the reconnection. For a dashboard that only pushes updates, WebSockets would be
// strictly more machinery for no benefit.
func (s *Server) handleEvents(w http.ResponseWriter, r *http.Request) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		http.Error(w, "streaming unsupported", http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")

	ch := s.subscribe()
	defer s.unsubscribe(ch)

	// Send the current state immediately so a page opened mid-run is not blank
	// until the next step completes.
	latest, _, _, _ := s.snapshot()
	if latest.Step > 0 {
		s.sendEvent(w, flusher, latest)
	}
	s.sendStatus(w, flusher)

	// A periodic heartbeat keeps intermediary proxies from closing an idle
	// connection, which otherwise silently kills the stream between slow steps.
	ticker := time.NewTicker(15 * time.Second)
	defer ticker.Stop()

	for {
		select {
		case <-r.Context().Done():
			return
		case u, open := <-ch:
			if !open {
				return
			}
			if u.hasStep {
				s.sendEvent(w, flusher, u.progress)
			}
			if u.status {
				// A state change is also where the metrics and curve reset, so
				// the whole view is refreshed rather than the banner alone.
				s.sendEvent(w, flusher, s.latestProgress())
				s.sendStatus(w, flusher)
			}
		case <-ticker.C:
			fmt.Fprint(w, ": heartbeat\n\n")
			flusher.Flush()
		}
	}
}

// writeSSE emits one named event carrying an HTML fragment.
//
// A newline cannot appear inside a single data: field, and the obvious fix —
// stripping them — silently destroys the line breaks inside a <pre>, which is
// exactly where the generated samples live. The protocol's own answer is one
// data: line per line of payload; the browser rejoins them with newlines, so
// what arrives is byte-identical to what was rendered.
func writeSSE(w http.ResponseWriter, event, payload string) {
	fmt.Fprintf(w, "event: %s\n", event)
	for _, line := range strings.Split(payload, "\n") {
		fmt.Fprintf(w, "data: %s\n", line)
	}
	fmt.Fprint(w, "\n")
}

func (s *Server) sendEvent(w http.ResponseWriter, f http.Flusher, p train.Progress) {
	// HTMX's SSE handling swaps in HTML fragments, so the event payload is markup
	// rather than JSON. That keeps all rendering server-side and means the page
	// needs no client-side templating at all.
	writeSSE(w, "metrics", s.metricsFragment(p))

	_, hist, samples, _ := s.snapshot()
	writeSSE(w, "curve", renderCurve(hist))
	if p.Sample != "" {
		writeSSE(w, "samples", renderSamples(samples))
	}
	f.Flush()
}

func (s *Server) sendStatus(w http.ResponseWriter, f http.Flusher) {
	writeSSE(w, "runstatus", s.statusFragment(s.Status()))
	f.Flush()
}

// lastEvalProgress is the most recent step that carried validation figures.
//
// Distinct from latestProgress because evaluation runs every N steps: the newest
// event usually has no validation numbers at all, and saving those into a
// checkpoint would record zeroes for a model that had been measured 24 steps ago.
func (s *Server) lastEvalProgress() train.Progress {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.lastEval
}

func (s *Server) latestProgress() train.Progress {
	latest, _, _, _ := s.snapshot()
	return latest
}

func (s *Server) handleMetrics(w http.ResponseWriter, r *http.Request) {
	latest, _, _, _ := s.snapshot()
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	fmt.Fprint(w, s.metricsFragment(latest))
}

func (s *Server) metricsFragment(p train.Progress) string {
	var b strings.Builder
	// Every tile carries its own explanation. The label is the name of the thing,
	// the "?" is what it means and why it is worth watching — which is the part a
	// dashboard normally leaves you to look up elsewhere.
	stat := func(label, helpKey, value, note string) {
		fmt.Fprintf(&b, `<div class="stat"><div class="label">%s</div><div class="value">%s</div><div class="note">%s</div></div>`,
			labelled(label, helpKey), html.EscapeString(value), html.EscapeString(note))
	}
	// A note that is itself a concept gets its own marker rather than being left as
	// jargon in small grey type.
	noteHelp := func(text, helpKey string) string {
		return html.EscapeString(text) + string(helpHTML(helpKey))
	}
	statNote := func(label, helpKey, value, note string) {
		fmt.Fprintf(&b, `<div class="stat"><div class="label">%s</div><div class="value">%s</div><div class="note">%s</div></div>`,
			labelled(label, helpKey), html.EscapeString(value), note)
	}
	progress := ""
	if p.TotalSteps > 0 {
		progress = fmt.Sprintf("%.1f%% complete", 100*float64(p.Step)/float64(p.TotalSteps))
	}
	stat("step", "step", fmt.Sprintf("%d / %d", p.Step, p.TotalSteps), progress)
	stat("train loss", "train-loss", fmt.Sprintf("%.4f", p.TrainLoss), "nats / token")

	// Validation figures come from the last step that carried them, not from the
	// latest step. Most steps have none, and blanking the tiles between
	// evaluations makes a measured value look like a missing one.
	eval := p
	if !p.HasEval {
		s.mu.RLock()
		eval = s.lastEval
		s.mu.RUnlock()
	}
	if eval.ValLoss > 0 {
		age := ""
		if n := p.Step - eval.Step; n > 0 {
			age = fmt.Sprintf("at step %d, ", eval.Step)
		}
		statNote("val loss", "val-loss", fmt.Sprintf("%.4f", eval.ValLoss),
			noteHelp(age+fmt.Sprintf("perplexity %.1f", metrics.Perplexity(eval.ValLoss)), "perplexity"))
		// Bits per byte is the headline number: it is the only figure here that is
		// comparable across tokenizers.
		statNote("bits / byte", "bits-byte", fmt.Sprintf("%.4f", eval.ValBitsByte),
			noteHelp(fmt.Sprintf("%.1fx compression", metrics.CompressionRatio(eval.ValBitsByte)), "compression"))
	} else {
		stat("val loss", "val-loss", "-", "pending first evaluation")
		stat("bits / byte", "bits-byte", "-", "comparable across tokenizers")
	}

	stat("learning rate", "lr", fmt.Sprintf("%.2e", p.LR), "warmup, then cosine decay")
	stat("grad norm", "grad-norm", fmt.Sprintf("%.3f", p.GradNorm), "spikes precede divergence")
	stat("throughput", "throughput", fmt.Sprintf("%.0f tok/s", p.TokensPerSec), "")
	stat("elapsed", "elapsed", shortDur(p.Elapsed), "eta "+shortDur(p.ETA))
	return b.String()
}

func (s *Server) handleCurve(w http.ResponseWriter, r *http.Request) {
	_, hist, _, _ := s.snapshot()
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	fmt.Fprint(w, renderCurve(hist))
}

func (s *Server) handleSamples(w http.ResponseWriter, r *http.Request) {
	_, _, samples, _ := s.snapshot()
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	fmt.Fprint(w, renderSamples(samples))
}

func renderSamples(samples []sampleEntry) string {
	if len(samples) == 0 {
		return `<p class="muted">Samples appear here as training progresses. Watching these improve tells you far more than the loss number does — loss cannot distinguish "learning English" from "learning to emit the most common token".</p>`
	}
	var b strings.Builder
	for i := len(samples) - 1; i >= 0; i-- {
		s := samples[i]
		fmt.Fprintf(&b, `<div class="sample"><div class="sample-step">step %d</div><pre>%s</pre></div>`,
			s.Step, html.EscapeString(s.Text))
	}
	return b.String()
}

// ---------------------------------------------------------------------------
// Tokenizer explorer
// ---------------------------------------------------------------------------

type tokenizerPageData struct {
	dashboardData
	Text           string
	Corpora        []string
	BenchPanelHTML string
}

func (s *Server) handleTokenizerPage(w http.ResponseWriter, r *http.Request) {
	d := tokenizerPageData{
		dashboardData:  s.baseData("tokenizer", "Tokenizer explorer"),
		Text:           "The quick brown fox jumps over the lazy dog. There are 42 ways, don't you think?",
		Corpora:        runner.Corpora(s.CorpusDir()),
		BenchPanelHTML: s.benchPanel(nil),
	}
	s.render(w, "tokenizer.html", d)
}

// handleTokenizerEncode segments text with several tokenizers side by side.
//
// This is where tokenizer intuition actually comes from. Reading that BPE "merges
// frequent pairs" conveys much less than seeing `unbelievable` split into
// `un|bel|iev|able` while `the` stays whole, and watching the boundaries move as
// the merge count changes.
func (s *Server) handleTokenizerEncode(w http.ResponseWriter, r *http.Request) {
	text := r.FormValue("text")
	w.Header().Set("Content-Type", "text/html; charset=utf-8")

	if text == "" {
		fmt.Fprint(w, `<p class="muted">Type something above.</p>`)
		return
	}

	opts := s.snapshotOpts()
	corpus := ""
	if opts.Corpus != nil {
		corpus = opts.Corpus.Train
	}

	type entry struct {
		tok     tokenizer.Tokenizer
		note    string
		trained bool
	}
	// Before the first run there is no trained tokenizer to compare against, but
	// the explorer is still worth using — it is the one page that needs no model.
	var entries []entry
	if opts.Tokenizer != nil {
		entries = append(entries, entry{opts.Tokenizer, "the tokenizer this model was trained with", true})
	}
	entries = append(entries, entry{tokenizer.NewByteLevel(nil), "one token per byte — the floor", false})
	if corpus != "" {
		entries = append(entries,
			entry{tokenizer.TrainChar(corpus, nil), "one token per character", false},
			entry{tokenizer.TrainBPE(corpus, tokenizer.BPEConfig{NumMerges: 256, PreTokenize: true}), "256 merges", false},
			entry{tokenizer.TrainBPE(corpus, tokenizer.BPEConfig{NumMerges: 1024, PreTokenize: true}), "1024 merges", false},
		)
	}

	var b strings.Builder
	if corpus == "" {
		// No corpus loaded, so nothing can be trained on one. The byte tokenizer
		// still works and is worth seeing; say why the rest are absent.
		b.WriteString(`<p class="muted">No corpus is loaded, so only the tokenizers that need no training are shown. ` +
			`<a href="/run">Start a run</a> to compare corpus-trained ones.</p>`)
	}
	for _, e := range entries {
		ids := e.tok.Encode(text)
		name := e.tok.Name()
		// The row name explains that kind of tokenizer; a second marker on the
		// trained row explains why only that one is the model's.
		fmt.Fprintf(&b, `<div class="tokrow"><div class="tokhead"><strong>%s</strong>%s`,
			html.EscapeString(name), helpHTML(tokenizerHelpKey(name)))
		if e.trained {
			b.WriteString(string(helpHTML("tok-trained")))
		}
		fmt.Fprintf(&b, ` <span class="muted">%s</span>`, html.EscapeString(e.note))
		fmt.Fprintf(&b, ` &mdash; %d tokens, %.2f bytes/token%s, vocab %d%s</div><div class="tokens">`,
			len(ids), float64(len(text))/float64(max(1, len(ids))),
			helpHTML("bytes-per-token"), e.tok.VocabSize(), helpHTML("vocab"))
		for i, id := range ids {
			// Colour by id so the same token is the same colour everywhere, which
			// makes repeated tokens visible at a glance.
			hue := (id * 47) % 360
			fmt.Fprintf(&b, `<span class="tok" style="background:hsl(%d 70%% 88%%);border-color:hsl(%d 50%% 70%%)" title="id %d, position %d">%s</span>`,
				hue, hue, id, i, html.EscapeString(e.tok.TokenString(id)))
		}
		b.WriteString(`</div></div>`)
	}
	fmt.Fprint(w, b.String())
}

// ---------------------------------------------------------------------------
// Playground
// ---------------------------------------------------------------------------

func (s *Server) handlePlaygroundPage(w http.ResponseWriter, r *http.Request) {
	s.render(w, "playground.html", s.baseData("playground", "Playground"))
}

func (s *Server) handleGenerate(w http.ResponseWriter, r *http.Request) {
	opts := s.snapshotOpts()
	if opts.Model == nil || opts.Tokenizer == nil {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		fmt.Fprint(w, `<p class="muted">No model yet — <a href="/run">start a run</a> first.</p>`)
		return
	}
	prompt := r.FormValue("prompt")
	cfg := sample.Config{
		Temperature:   float32(formFloat(r, "temperature", 0.8)),
		TopK:          int(formFloat(r, "topk", 40)),
		TopP:          float32(formFloat(r, "topp", 0.95)),
		RepeatPenalty: float32(formFloat(r, "repeat", 1.0)),
		RepeatWindow:  64,
		Seed:          uint64(formFloat(r, "seed", 1)),
		Allowed:       s.allowedTokens(),
	}
	maxTokens := int(formFloat(r, "max", 200))

	flusher, ok := w.(http.Flusher)
	if !ok {
		http.Error(w, "streaming unsupported", http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("X-Content-Type-Options", "nosniff")

	fmt.Fprintf(w, `<span class="prompt-echo">%s</span>`, html.EscapeString(prompt))
	flusher.Flush()

	train.Stream(opts.Model, opts.Tokenizer, train.GenerateConfig{
		Prompt:    prompt,
		MaxTokens: maxTokens,
		Sampling:  cfg,
		UseCache:  true,
	}, func(piece string, id int) bool {
		select {
		case <-r.Context().Done():
			return false
		default:
		}
		// Flushing after every token is the whole point: it is what makes
		// generation appear progressively rather than arriving all at once.
		fmt.Fprint(w, html.EscapeString(piece))
		flusher.Flush()
		return true
	})
}

// parseAnyForm populates r.Form from either encoding the browser might have used.
//
// Necessary because the two are not interchangeable and the obvious call is the
// wrong one. The bundled hx- shim posts a FormData, which is multipart, and
// ParseForm does not read multipart bodies at all — it merely sets r.Form to an
// empty map. FormValue then sees a non-nil r.Form, concludes the body has been
// parsed, and returns "" for every field. The handler receives a form in which
// nothing was filled in, which is indistinguishable from a user who filled in
// nothing.
//
// ParseMultipartForm handles the multipart case and, for a urlencoded body,
// falls back to ParseForm internally before returning a harmless error — so by
// the time it fails, the values are already in place.
func parseAnyForm(r *http.Request) {
	const maxMemory = 8 << 20
	_ = r.ParseMultipartForm(maxMemory)
}

// formInt reads an integer field, falling back to def when it is absent or
// unparseable.
//
// Silently defaulting rather than erroring: these come from number inputs whose
// only realistic bad value is empty, and a form that refuses to submit because a
// field was cleared is worse than one that uses the default it was showing.
func formInt(r *http.Request, name string, def int) int {
	v := strings.TrimSpace(r.FormValue(name))
	if v == "" {
		return def
	}
	n, err := strconv.Atoi(v)
	if err != nil {
		return def
	}
	return n
}

func formFloat(r *http.Request, name string, def float64) float64 {
	v := r.FormValue(name)
	if v == "" {
		return def
	}
	f, err := strconv.ParseFloat(v, 64)
	if err != nil {
		return def
	}
	return f
}

// ---------------------------------------------------------------------------

func humanBytes(n int) string {
	switch {
	case n >= 1<<20:
		return fmt.Sprintf("%.1f MB", float64(n)/(1<<20))
	case n >= 1<<10:
		return fmt.Sprintf("%.1f KB", float64(n)/(1<<10))
	}
	return fmt.Sprintf("%d B", n)
}

func humanCount(n int) string {
	switch {
	case n >= 1_000_000:
		return fmt.Sprintf("%.2fM", float64(n)/1e6)
	case n >= 1_000:
		return fmt.Sprintf("%.1fk", float64(n)/1e3)
	}
	return fmt.Sprintf("%d", n)
}

func shortDur(d time.Duration) string {
	if d <= 0 {
		return "-"
	}
	if d < time.Minute {
		return fmt.Sprintf("%.0fs", d.Seconds())
	}
	if d < time.Hour {
		return fmt.Sprintf("%dm%02ds", int(d.Minutes()), int(d.Seconds())%60)
	}
	return fmt.Sprintf("%dh%02dm", int(d.Hours()), int(d.Minutes())%60)
}
