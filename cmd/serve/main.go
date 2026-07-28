// Command serve runs the dashboard, which is the whole of the interface.
//
//	go run ./cmd/serve
//	go run ./cmd/serve -addr :9000
//
// Everything the project does — fetching and generating corpora, training,
// benchmarking tokenizers, running the tokenizer study, fine-tuning a chat model,
// saving and loading checkpoints, evaluating them, and generating text — is done
// from the browser. There used to be a command per task, each with its own flags
// and its own way of assembling the same objects; the flags are gone and the
// assembly happens in internal/runner, internal/sft and internal/study, which the
// dashboard drives.
//
// The one exception is cmd/profile, which writes pprof files for `go tool pprof`
// to read. Its output is an input to another command-line tool, so a page could
// only ever replace half of it.
package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/exploded/llm/internal/runner"
	"github.com/exploded/llm/internal/web"
)

func main() {
	var (
		addr      = flag.String("addr", ":8080", "address to listen on")
		corpusDir = flag.String("corpus-dir", "corpus", "where corpora are stored")
		ckptDir   = flag.String("runs-dir", "runs", "where checkpoints are stored")
	)
	flag.Parse()

	for _, dir := range []string{*corpusDir, *ckptDir} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			fatal("creating %s: %v", dir, err)
		}
	}

	srv := web.NewServer(web.Options{})
	srv.Runnable(*corpusDir)
	srv.SetCheckpointDir(*ckptDir)
	// Pre-fill the run form with the defaults, so the first page someone sees is a
	// runnable configuration rather than an empty form.
	srv.SetPendingSpec(runner.Default())

	fmt.Printf("dashboard  http://localhost%s\n", displayAddr(*addr))
	if corpora := runner.Corpora(*corpusDir); len(corpora) > 0 {
		fmt.Printf("corpora    %s\n", strings.Join(corpora, ", "))
	} else {
		fmt.Printf("corpora    none in %s/ yet — fetch or generate one at /corpus\n", *corpusDir)
	}
	fmt.Printf("runs       %s%c\n", filepath.Clean(*ckptDir), filepath.Separator)
	fmt.Println("\nNothing is training yet. Configure a run at /run, or press Ctrl-C to stop the server.")

	if err := srv.Listen(*addr); err != nil {
		fatal("%v", err)
	}
}

// displayAddr turns a listen address into something clickable. ":8080" is a valid
// thing to listen on but not a valid thing to paste into a browser.
func displayAddr(addr string) string {
	if strings.HasPrefix(addr, ":") {
		return addr
	}
	if host, port, ok := strings.Cut(addr, ":"); ok && (host == "0.0.0.0" || host == "") {
		return ":" + port
	}
	return addr
}

func fatal(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "serve: "+format+"\n", args...)
	os.Exit(1)
}
