package ckpt

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/exploded/llm/internal/nn"
	"github.com/exploded/llm/internal/optim"
	"github.com/exploded/llm/internal/tokenizer"
)

// A checkpoint is two files: NAME.ckpt holding weights and metadata, and
// NAME.ckpt.tok holding the tokenizer that produced its ids. They are only
// meaningful together — a model loaded with the wrong tokenizer produces
// fluent-looking nonsense rather than an error — so everything here treats the
// pair as one object and refuses to hand back half of it.

const tokSuffix = ".tok"

// Entry is one checkpoint on disk.
type Entry struct {
	Name     string // file name, including the .ckpt extension
	Path     string
	Bytes    int64
	Modified time.Time

	// Meta is the header read back from the file. Zero if the file could not be
	// read, in which case Err says why and the UI shows it rather than pretending
	// the checkpoint is fine.
	Meta Meta
	Err  string

	// HasTokenizer reports whether the .tok companion is present. Without it the
	// checkpoint cannot be loaded, and saying so up front is better than a failure
	// at the moment someone tries to generate from it.
	HasTokenizer bool
}

// Usable reports whether this checkpoint can actually be loaded.
func (e Entry) Usable() bool { return e.Err == "" && e.HasTokenizer }

// List returns the checkpoints in dir, newest first.
//
// Reading every header on every listing is deliberate: the metadata is small,
// the directory holds a handful of files, and a cache would be one more thing
// that can disagree with the disk.
func List(dir string) []Entry {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil
	}
	var out []Entry
	for _, de := range entries {
		if de.IsDir() || !strings.HasSuffix(de.Name(), ".ckpt") {
			continue
		}
		path := filepath.Join(dir, de.Name())
		e := Entry{Name: de.Name(), Path: path}
		if info, err := de.Info(); err == nil {
			e.Bytes, e.Modified = info.Size(), info.ModTime()
		}
		if _, err := os.Stat(path + tokSuffix); err == nil {
			e.HasTokenizer = true
		}
		if meta, err := ReadMeta(path); err != nil {
			e.Err = err.Error()
		} else {
			e.Meta = meta
		}
		out = append(out, e)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Modified.After(out[j].Modified) })
	return out
}

// Resolve turns a checkpoint name into a path, rejecting anything that is not a
// checkpoint already in dir.
//
// Matched against the real listing rather than sanitised, for the same reason
// internal/runner resolves corpus names that way: the set of valid answers is
// known, and a check against it cannot be defeated by an encoding trick.
func Resolve(dir, name string) (string, error) {
	for _, e := range List(dir) {
		if e.Name == name {
			return e.Path, nil
		}
	}
	return "", fmt.Errorf("no checkpoint named %q in %s", name, dir)
}

// Bundle is a checkpoint loaded together with its tokenizer.
type Bundle struct {
	Model *nn.GPT
	Tok   tokenizer.Tokenizer
	Meta  Meta
	Opt   *LoadedOptState
}

// LoadBundle reads a checkpoint and the tokenizer saved beside it.
//
// The vocabulary sizes are cross-checked before anything is returned. A mismatch
// means the two files are from different runs, and the resulting model would
// generate confident nonsense — a far worse outcome than refusing to load.
func LoadBundle(path string) (*Bundle, error) {
	model, meta, opt, err := Load(path)
	if err != nil {
		return nil, err
	}

	f, err := os.Open(path + tokSuffix)
	if err != nil {
		return nil, fmt.Errorf("opening %s: %w\na checkpoint is unusable without the tokenizer that produced its ids", path+tokSuffix, err)
	}
	defer f.Close()

	tok, err := tokenizer.Load(f)
	if err != nil {
		return nil, fmt.Errorf("reading %s: %w", path+tokSuffix, err)
	}
	if tok.VocabSize() != meta.Config.VocabSize {
		return nil, fmt.Errorf(
			"vocabulary mismatch: the checkpoint expects %d ids but its tokenizer provides %d; "+
				"the two files are from different runs", meta.Config.VocabSize, tok.VocabSize())
	}
	return &Bundle{Model: model, Tok: tok, Meta: meta, Opt: opt}, nil
}

// SaveBundle writes the weights and the tokenizer together.
//
// One call rather than two because the failure this prevents — a checkpoint
// written without its tokenizer — is silent until someone tries to use it, which
// may be days later.
func SaveBundle(path string, m *nn.GPT, opt *optim.AdamW, tok tokenizer.Tokenizer, meta Meta) error {
	if err := Save(path, m, opt, meta); err != nil {
		return err
	}
	tokPath := path + tokSuffix
	f, err := os.Create(tokPath)
	if err != nil {
		return fmt.Errorf("ckpt: creating %s: %w", tokPath, err)
	}
	if err := tok.Save(f); err != nil {
		f.Close()
		os.Remove(tokPath)
		return fmt.Errorf("ckpt: writing %s: %w", tokPath, err)
	}
	return f.Close()
}

// Remove deletes a checkpoint and its tokenizer.
func Remove(dir, name string) error {
	path, err := Resolve(dir, name)
	if err != nil {
		return err
	}
	if err := os.Remove(path); err != nil {
		return err
	}
	// A missing tokenizer here is not an error: the listing already reports
	// checkpoints that lost theirs, and refusing to clean one up would be perverse.
	os.Remove(path + tokSuffix)
	return nil
}

// SafeName rejects a user-supplied checkpoint name that is not a plain file name.
//
// The save form is the one place in the UI where a name is typed rather than
// chosen from a list, so it is the one place that needs this check.
func SafeName(name string) (string, error) {
	name = strings.TrimSpace(name)
	if name == "" {
		return "", fmt.Errorf("no name given")
	}
	if !strings.HasSuffix(name, ".ckpt") {
		name += ".ckpt"
	}
	if name != filepath.Base(name) || strings.ContainsAny(name, `/\`) || strings.Contains(name, "..") {
		return "", fmt.Errorf("%q must be a plain file name, without directories", name)
	}
	return name, nil
}
