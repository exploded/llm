// Package ckpt saves and restores training state.
package ckpt

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/exploded/llm/internal/nn"
	"github.com/exploded/llm/internal/optim"
	"github.com/exploded/llm/internal/tensor"
)

const magic = "LLMCKPT1"

// Meta is the human-readable header stored alongside the weights.
//
// Stored as JSON rather than packed binary because it is the part a person reads
// when trying to work out what a checkpoint from three weeks ago actually is. The
// weights are binary; the metadata should be greppable.
type Meta struct {
	Config nn.Config `json:"config"`
	Step   int       `json:"step"`

	// TokenizerName is recorded because a checkpoint is meaningless without the
	// tokenizer that produced its token ids. Loading a model with the wrong
	// tokenizer produces fluent-looking nonsense rather than an error, which is
	// among the more confusing failures possible.
	TokenizerName string `json:"tokenizer"`

	// CorpusFingerprint ties results back to the exact data that produced them.
	CorpusFingerprint string `json:"corpus_fingerprint,omitempty"`

	TrainLoss   float64 `json:"train_loss"`
	ValLoss     float64 `json:"val_loss"`
	ValBitsByte float64 `json:"val_bits_per_byte"`
	Elapsed     float64 `json:"elapsed_seconds"`
}

// Save writes model weights, optimiser state and metadata to a file.
//
// Optimiser moments are included deliberately. Resuming without them restarts
// Adam's estimates at zero, and the first steps after a resume are then badly
// scaled — producing a loss spike that looks like the checkpoint itself is
// corrupt.
func Save(path string, m *nn.GPT, opt *optim.AdamW, meta Meta) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return fmt.Errorf("ckpt: creating directory: %w", err)
	}
	// Write to a temporary file and rename, so an interrupted save cannot leave a
	// truncated checkpoint where a valid one used to be. Losing hours of training
	// to a Ctrl-C during a write is entirely avoidable.
	tmp := path + ".tmp"
	f, err := os.Create(tmp)
	if err != nil {
		return fmt.Errorf("ckpt: creating file: %w", err)
	}
	w := bufio.NewWriterSize(f, 1<<20)

	err = writeAll(w, m, opt, meta)
	if err == nil {
		err = w.Flush()
	}
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		os.Remove(tmp)
		return fmt.Errorf("ckpt: writing: %w", err)
	}
	return os.Rename(tmp, path)
}

func writeAll(w io.Writer, m *nn.GPT, opt *optim.AdamW, meta Meta) error {
	if _, err := io.WriteString(w, magic); err != nil {
		return err
	}
	metaJSON, err := json.Marshal(meta)
	if err != nil {
		return err
	}
	if err := writeBytes(w, metaJSON); err != nil {
		return err
	}

	params := m.Params()
	if err := binary.Write(w, binary.LittleEndian, int32(len(params))); err != nil {
		return err
	}
	for _, p := range params {
		if err := writeString(w, p.Name); err != nil {
			return err
		}
		if err := writeTensor(w, p.Val()); err != nil {
			return err
		}
	}

	// Optimiser state, if present.
	if opt == nil {
		return binary.Write(w, binary.LittleEndian, int32(0))
	}
	mm, vv, step := opt.State()
	if err := binary.Write(w, binary.LittleEndian, int32(len(mm))); err != nil {
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, int32(step)); err != nil {
		return err
	}
	for i := range mm {
		if err := writeTensor(w, mm[i]); err != nil {
			return err
		}
		if err := writeTensor(w, vv[i]); err != nil {
			return err
		}
	}
	return nil
}

// ReadMeta reads only the header, without allocating the model or reading the
// weights.
//
// Listing a directory of checkpoints must not depend on how big they are: the
// weights run to tens of megabytes each, and fully loading every one of them to
// render a table would make the page take seconds and allocate hundreds of
// megabytes for information that lives in the first few hundred bytes.
func ReadMeta(path string) (Meta, error) {
	f, err := os.Open(path)
	if err != nil {
		return Meta{}, fmt.Errorf("ckpt: opening: %w", err)
	}
	defer f.Close()
	r := bufio.NewReader(f)

	buf := make([]byte, len(magic))
	if _, err := io.ReadFull(r, buf); err != nil {
		return Meta{}, fmt.Errorf("ckpt: reading header: %w", err)
	}
	if string(buf) != magic {
		return Meta{}, fmt.Errorf("ckpt: %s is not a checkpoint file", filepath.Base(path))
	}
	metaJSON, err := readBytes(r)
	if err != nil {
		return Meta{}, err
	}
	var meta Meta
	if err := json.Unmarshal(metaJSON, &meta); err != nil {
		return Meta{}, fmt.Errorf("ckpt: parsing metadata: %w", err)
	}
	return meta, nil
}

// Load restores a model and optionally optimiser state.
//
// The model is rebuilt from the stored config rather than requiring the caller to
// supply a matching one, which removes a whole class of "loaded weights into the
// wrong architecture" mistakes.
func Load(path string) (*nn.GPT, Meta, *LoadedOptState, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, Meta{}, nil, fmt.Errorf("ckpt: opening: %w", err)
	}
	defer f.Close()
	r := bufio.NewReaderSize(f, 1<<20)

	buf := make([]byte, len(magic))
	if _, err := io.ReadFull(r, buf); err != nil {
		return nil, Meta{}, nil, fmt.Errorf("ckpt: reading header: %w", err)
	}
	if string(buf) != magic {
		return nil, Meta{}, nil, fmt.Errorf("ckpt: %s is not a checkpoint file", path)
	}

	metaJSON, err := readBytes(r)
	if err != nil {
		return nil, Meta{}, nil, err
	}
	var meta Meta
	if err := json.Unmarshal(metaJSON, &meta); err != nil {
		return nil, Meta{}, nil, fmt.Errorf("ckpt: parsing metadata: %w", err)
	}

	m := nn.NewGPT(meta.Config, 1)
	params := m.Params()

	var n int32
	if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
		return nil, meta, nil, err
	}
	if int(n) != len(params) {
		return nil, meta, nil, fmt.Errorf(
			"ckpt: file has %d parameters but the config implies %d; the file and the code have diverged",
			n, len(params))
	}
	for i := 0; i < int(n); i++ {
		name, err := readString(r)
		if err != nil {
			return nil, meta, nil, err
		}
		if name != params[i].Name {
			return nil, meta, nil, fmt.Errorf(
				"ckpt: parameter %d is %q in the file but %q in the model; layer order has changed",
				i, name, params[i].Name)
		}
		if err := readTensorInto(r, params[i].Val()); err != nil {
			return nil, meta, nil, fmt.Errorf("ckpt: reading %s: %w", name, err)
		}
	}

	var optCount int32
	if err := binary.Read(r, binary.LittleEndian, &optCount); err != nil {
		// Optimiser state is optional; a truncated file here just means it was
		// saved for inference only.
		return m, meta, nil, nil
	}
	if optCount == 0 {
		return m, meta, nil, nil
	}
	var step int32
	if err := binary.Read(r, binary.LittleEndian, &step); err != nil {
		return m, meta, nil, err
	}
	st := &LoadedOptState{Step: int(step)}
	for i := 0; i < int(optCount); i++ {
		mt, err := readTensor(r)
		if err != nil {
			return m, meta, nil, err
		}
		vt, err := readTensor(r)
		if err != nil {
			return m, meta, nil, err
		}
		st.M = append(st.M, mt)
		st.V = append(st.V, vt)
	}
	return m, meta, st, nil
}

// LoadedOptState is optimiser state read from a checkpoint.
type LoadedOptState struct {
	M, V []*tensor.Tensor
	Step int
}

// Apply restores the state into an optimiser.
func (s *LoadedOptState) Apply(opt *optim.AdamW) {
	if s == nil || opt == nil {
		return
	}
	opt.LoadState(s.M, s.V, s.Step)
}

func writeTensor(w io.Writer, t *tensor.Tensor) error {
	if err := binary.Write(w, binary.LittleEndian, int32(len(t.Shape))); err != nil {
		return err
	}
	for _, d := range t.Shape {
		if err := binary.Write(w, binary.LittleEndian, int32(d)); err != nil {
			return err
		}
	}
	return binary.Write(w, binary.LittleEndian, t.Data)
}

func readTensor(r io.Reader) (*tensor.Tensor, error) {
	var rank int32
	if err := binary.Read(r, binary.LittleEndian, &rank); err != nil {
		return nil, err
	}
	if rank < 0 || rank > 8 {
		return nil, fmt.Errorf("ckpt: implausible tensor rank %d", rank)
	}
	shape := make([]int, rank)
	for i := range shape {
		var d int32
		if err := binary.Read(r, binary.LittleEndian, &d); err != nil {
			return nil, err
		}
		shape[i] = int(d)
	}
	t := tensor.New(shape...)
	return t, binary.Read(r, binary.LittleEndian, t.Data)
}

func readTensorInto(r io.Reader, dst *tensor.Tensor) error {
	t, err := readTensor(r)
	if err != nil {
		return err
	}
	if t.Len() != dst.Len() {
		return fmt.Errorf("shape %v in file, %v in model", t.Shape, dst.Shape)
	}
	copy(dst.Data, t.Data)
	return nil
}

func writeString(w io.Writer, s string) error { return writeBytes(w, []byte(s)) }

func writeBytes(w io.Writer, b []byte) error {
	if err := binary.Write(w, binary.LittleEndian, int32(len(b))); err != nil {
		return err
	}
	_, err := w.Write(b)
	return err
}

func readString(r io.Reader) (string, error) {
	b, err := readBytes(r)
	return string(b), err
}

func readBytes(r io.Reader) ([]byte, error) {
	var n int32
	if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
		return nil, err
	}
	if n < 0 || n > 1<<28 {
		return nil, fmt.Errorf("ckpt: implausible length %d", n)
	}
	b := make([]byte, n)
	_, err := io.ReadFull(r, b)
	return b, err
}
