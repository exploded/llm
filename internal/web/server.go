// Package web serves the live training dashboard, the tokenizer explorer and the
// generation playground.
//
// Built with html/template and HTMX, and — consistent with the project's
// zero-dependency rule — no JavaScript libraries at all. The loss curve is
// server-rendered inline SVG rather than a charting library, which turns out to be
// no harder for a line plot and keeps the page self-contained.
//
// The trainer knows nothing about this package. It publishes Progress events to an
// Observer, and this Server happens to implement that interface. That separation is
// what allows training to run headless, with a console observer, or with both.
package web

import (
	"embed"
	"fmt"
	"html/template"
	"net/http"
	"sync"
	"time"

	"github.com/exploded/llm/internal/chat"
	"github.com/exploded/llm/internal/data"
	"github.com/exploded/llm/internal/nn"
	"github.com/exploded/llm/internal/runner"
	"github.com/exploded/llm/internal/tokenizer"
	"github.com/exploded/llm/internal/train"
)

//go:embed templates/*.html
var templateFS embed.FS

// Options configures the server.
type Options struct {
	Model     *nn.GPT
	Tokenizer tokenizer.Tokenizer
	Corpus    *data.Corpus
	Config    nn.Config
}

// Server serves the dashboard and implements train.Observer.
type Server struct {
	tmpl *template.Template

	// runMu guards the current run and the model/tokenizer/corpus it installed.
	// Those are no longer fixed at construction: starting a run from the UI
	// replaces them while other requests are reading them.
	runMu     sync.RWMutex
	opts      Options
	run       runState
	built     *runner.Run
	canRun    bool
	corpusDir string
	ckptDir   string

	// loadedCkpt names the checkpoint the live model came from, so the
	// checkpoints table can mark which row is currently installed. Empty when the
	// model was trained in this process rather than loaded.
	loadedCkpt string

	mu      sync.RWMutex
	history []train.Progress
	latest  train.Progress
	// lastEval is the most recent step that carried validation figures.
	//
	// Evaluation runs every N steps, so most Progress events have none. Rendering
	// the latest event alone made the validation loss and bits/byte tiles blink
	// back to "-" between evaluations, which reads as "not measured yet" rather
	// than "measured 24 steps ago".
	lastEval train.Progress
	samples  []sampleEntry
	started  time.Time
	finished bool
	chatTmpl *chat.Template

	// Background tasks: corpus fetches, tokenizer benchmarks, checkpoint
	// evaluations. Independent of the training job slot above.
	taskGuard

	// Extra state for the two job kinds that are not plain training runs.
	sft   sftState
	study studyState

	// subscribers receive updates for the SSE stream. A buffered channel per
	// subscriber, with sends dropped when full: a browser tab that has stopped
	// reading must never be able to block the training loop.
	subMu sync.Mutex
	subs  map[chan update]struct{}
}

// update is one thing worth telling the browser about.
//
// Progress and run-state changes travel the same channel so a subscriber cannot
// see them out of order — a "finished" banner arriving before the final step
// would be visibly wrong.
type update struct {
	progress train.Progress
	hasStep  bool
	status   bool
}

type sampleEntry struct {
	Step int
	Text string
}

// NewServer creates a dashboard server.
func NewServer(opts Options) *Server {
	tmpl := template.Must(template.New("").Funcs(template.FuncMap{
		"pct": func(a, b int) float64 {
			if b == 0 {
				return 0
			}
			return 100 * float64(a) / float64(b)
		},
		"round":      func(f float64, places int) string { return fmt.Sprintf("%.*f", places, f) },
		"humanBytes": func(n int64) string { return humanBytes(int(n)) },
		"humanCount": humanCount,
		"shortDur":   shortDur,
		// help renders the "?" marker for a key in the help registry, so a page can
		// attach an explanation to anything with {{help "topp"}}.
		"help": helpHTML,
		// helpAt is help with the bubble anchored elsewhere: {{helpAt "rt" "corpus"}}
		// keeps a marker near the right edge of the window on screen.
		"helpAt": helpHTMLAt,
		"raw":    func(s string) template.HTML { return template.HTML(s) },
	}).ParseFS(templateFS, "templates/*.html"))

	return &Server{
		opts:      opts,
		tmpl:      tmpl,
		started:   time.Now(),
		subs:      make(map[chan update]struct{}),
		taskGuard: taskGuard{tasks: make(map[string]*task)},
	}
}

// OnProgress implements train.Observer.
//
// The Server is an Observer directly so a run started outside this package — a
// test, or any caller driving internal/train itself — can publish to the
// dashboard without any setup. Runs started from the UI go through observerFor
// instead, which drops events from a superseded run.
func (s *Server) OnProgress(p train.Progress) {
	s.mu.Lock()
	s.latest = p
	if p.HasEval {
		s.lastEval = p
	}
	// Keep every evaluation point but thin the training points, so the history
	// does not grow without bound on a long run while the curve stays smooth.
	if p.HasEval || len(s.history) == 0 || p.Step-s.history[len(s.history)-1].Step >= 1 {
		s.history = append(s.history, p)
	}
	if len(s.history) > 4000 {
		// Decimate: keep every other point. The curve shape survives.
		kept := s.history[:0]
		for i, h := range s.history {
			if i%2 == 0 || h.HasEval {
				kept = append(kept, h)
			}
		}
		s.history = kept
	}
	if p.Sample != "" {
		s.samples = append(s.samples, sampleEntry{Step: p.Step, Text: p.Sample})
		if len(s.samples) > 20 {
			s.samples = s.samples[len(s.samples)-20:]
		}
	}
	if p.Step >= p.TotalSteps {
		s.finished = true
	}
	s.mu.Unlock()

	s.broadcast(update{progress: p, hasStep: true})
}

// broadcastStatus pushes a run-state change to every open dashboard.
func (s *Server) broadcastStatus() { s.broadcast(update{status: true}) }

func (s *Server) broadcast(u update) {
	s.subMu.Lock()
	defer s.subMu.Unlock()
	for ch := range s.subs {
		select {
		case ch <- u:
		default:
			// Subscriber is not keeping up. Dropping an update is strictly better
			// than blocking the training loop on a browser.
		}
	}
}

func (s *Server) subscribe() chan update {
	ch := make(chan update, 64)
	s.subMu.Lock()
	s.subs[ch] = struct{}{}
	s.subMu.Unlock()
	return ch
}

func (s *Server) unsubscribe(ch chan update) {
	s.subMu.Lock()
	delete(s.subs, ch)
	s.subMu.Unlock()
	close(ch)
}

// Handler returns the HTTP handler.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /", s.handleDashboard)
	mux.HandleFunc("GET /events", s.handleEvents)
	mux.HandleFunc("GET /metrics", s.handleMetrics)
	mux.HandleFunc("GET /curve", s.handleCurve)
	mux.HandleFunc("GET /samples", s.handleSamples)
	mux.HandleFunc("GET /tokenizer", s.handleTokenizerPage)
	mux.HandleFunc("POST /tokenizer/encode", s.handleTokenizerEncode)
	mux.HandleFunc("GET /playground", s.handlePlaygroundPage)
	mux.HandleFunc("POST /playground/generate", s.handleGenerate)
	mux.HandleFunc("GET /chat", s.handleChatPage)
	mux.HandleFunc("POST /chat/send", s.handleChatSend)
	mux.HandleFunc("GET /guide", s.handleGuidePage)
	mux.HandleFunc("GET /run", s.handleRunPage)
	mux.HandleFunc("POST /run/start", s.handleRunStart)
	mux.HandleFunc("POST /run/stop", s.handleRunStop)
	mux.HandleFunc("GET /run/status", s.handleRunStatus)

	mux.HandleFunc("GET /corpus", s.handleCorpusPage)
	mux.HandleFunc("POST /corpus/fetch", s.handleCorpusFetch)
	mux.HandleFunc("POST /corpus/generate", s.handleCorpusGenerate)
	mux.HandleFunc("POST /corpus/delete", s.handleCorpusDelete)
	mux.HandleFunc("POST /corpus/cancel", s.handleCorpusCancel)
	mux.HandleFunc("POST /corpus/dismiss", s.handleCorpusDismiss)
	mux.HandleFunc("GET /corpus/status", s.handleCorpusStatus)

	mux.HandleFunc("GET /checkpoints", s.handleCheckpointsPage)
	mux.HandleFunc("POST /checkpoints/save", s.handleCheckpointSave)
	mux.HandleFunc("POST /checkpoints/load", s.handleCheckpointLoad)
	mux.HandleFunc("POST /checkpoints/delete", s.handleCheckpointDelete)
	mux.HandleFunc("POST /checkpoints/eval", s.handleCheckpointEval)
	mux.HandleFunc("POST /checkpoints/cancel", s.handleCheckpointCancel)
	mux.HandleFunc("POST /checkpoints/dismiss", s.handleCheckpointDismiss)
	mux.HandleFunc("GET /checkpoints/status", s.handleCheckpointStatus)

	mux.HandleFunc("POST /tokenizer/bench", s.handleTokenizerBench)
	mux.HandleFunc("POST /tokenizer/bench/cancel", s.handleTokenizerBenchCancel)
	mux.HandleFunc("GET /tokenizer/bench/status", s.handleTokenizerBenchStatus)

	mux.HandleFunc("POST /chat/train", s.handleSFTStart)
	mux.HandleFunc("GET /chat/status", s.handleSFTStatus)

	mux.HandleFunc("GET /study", s.handleStudyPage)
	mux.HandleFunc("POST /study/start", s.handleStudyStart)
	mux.HandleFunc("POST /study/stop", s.handleStudyStop)
	mux.HandleFunc("GET /study/status", s.handleStudyStatus)
	return mux
}

// Listen starts the server.
func (s *Server) Listen(addr string) error {
	srv := &http.Server{
		Addr:    addr,
		Handler: s.Handler(),
		// No write timeout: the SSE stream and token-by-token generation are both
		// long-lived responses that a timeout would sever mid-stream.
		ReadHeaderTimeout: 10 * time.Second,
	}
	return srv.ListenAndServe()
}

func (s *Server) snapshot() (train.Progress, []train.Progress, []sampleEntry, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	hist := make([]train.Progress, len(s.history))
	copy(hist, s.history)
	samples := make([]sampleEntry, len(s.samples))
	copy(samples, s.samples)
	return s.latest, hist, samples, s.finished
}

func (s *Server) render(w http.ResponseWriter, name string, data any) {
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	if err := s.tmpl.ExecuteTemplate(w, name, data); err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
	}
}
