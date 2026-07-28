package web

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"time"
)

// Named background tasks.
//
// Distinct from the job slot in run.go, and deliberately so. That slot holds one
// CPU-bound trainer at a time and stopping it means abandoning a model. These are
// the short things — fetching a corpus, benchmarking tokenizers, scoring a
// checkpoint — which are independent of each other and of training, and which a
// page starts and then polls.
//
// One task per name. A second click on Download while a download is running is a
// mistake rather than a request for two downloads, and is refused with the reason.

type task struct {
	Running bool
	Label   string // what is happening, e.g. "downloading tinystories"
	Note    string // live detail, e.g. "4.2 MB of 20.1 MB"
	Err     string
	Result  string // rendered on completion; HTML, already escaped by the producer
	Done    bool
	Started time.Time

	cancel context.CancelFunc
}

// Elapsed is how long the task has been running, for the status line.
func (t task) Elapsed() time.Duration {
	if t.Started.IsZero() {
		return 0
	}
	return time.Since(t.Started)
}

// startTask runs fn in the background under the given name.
//
// fn reports progress by calling note, and returns the HTML to show when it
// finishes. Returning HTML rather than a value keeps this package free of any
// knowledge of what the individual tasks produce, which is what lets one registry
// serve three quite different pages.
func (s *Server) startTask(name, label string, fn func(ctx context.Context, note func(string)) (string, error)) error {
	s.taskMu.Lock()
	if t, ok := s.tasks[name]; ok && t.Running {
		s.taskMu.Unlock()
		return fmt.Errorf("%s is already in progress", t.Label)
	}
	ctx, cancel := context.WithCancel(context.Background())
	s.tasks[name] = &task{Running: true, Label: label, Started: time.Now(), cancel: cancel}
	s.taskMu.Unlock()
	s.broadcastStatus()

	go func() {
		result, err := fn(ctx, func(note string) {
			s.taskMu.Lock()
			if t, ok := s.tasks[name]; ok {
				t.Note = note
			}
			s.taskMu.Unlock()
		})

		s.taskMu.Lock()
		if t, ok := s.tasks[name]; ok {
			t.Running, t.Done, t.Note = false, true, ""
			t.Result = result
			if err != nil {
				// A cancelled task is not a failure. Saying "context canceled" to
				// someone who just pressed Cancel is the machine explaining itself
				// in its own terms rather than theirs.
				if ctx.Err() != nil {
					t.Err = "cancelled"
				} else {
					t.Err = err.Error()
				}
			}
		}
		s.taskMu.Unlock()
		cancel()
		s.broadcastStatus()
	}()
	return nil
}

// taskState returns a copy of a task's state.
func (s *Server) taskState(name string) task {
	s.taskMu.RLock()
	defer s.taskMu.RUnlock()
	if t, ok := s.tasks[name]; ok {
		return *t
	}
	return task{}
}

// cancelTask stops a running task. Safe to call when nothing is running.
func (s *Server) cancelTask(name string) {
	s.taskMu.RLock()
	t, ok := s.tasks[name]
	var cancel context.CancelFunc
	if ok {
		cancel = t.cancel
	}
	s.taskMu.RUnlock()
	if cancel != nil {
		cancel()
	}
}

// clearTask forgets a finished task, so its result panel can be dismissed.
func (s *Server) clearTask(name string) {
	s.taskMu.Lock()
	if t, ok := s.tasks[name]; ok && !t.Running {
		delete(s.tasks, name)
	}
	s.taskMu.Unlock()
}

// taskGuard is the mutex and map, embedded in Server.
type taskGuard struct {
	taskMu sync.RWMutex
	tasks  map[string]*task
}

// domID turns a corpus or checkpoint name into something safe to put in an id
// that will later be written into a CSS selector by hx-include.
//
// The case that forced this: every checkpoint is named something.ckpt, and
// "#evalcorpus-shakespeare-char.ckpt" is not the id it looks like — a CSS parser
// reads it as id "evalcorpus-shakespeare-char" with class "ckpt", which matches
// nothing. The form field was silently never included, so the request went out
// without the corpus it needed. Escaping at the selector end would work too, but
// keeping the id itself boring means every future use of it is safe rather than
// only the ones that remembered.
func domID(name string) string {
	var b strings.Builder
	for _, r := range name {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9', r == '-', r == '_':
			b.WriteRune(r)
		default:
			b.WriteByte('-')
		}
	}
	return b.String()
}
