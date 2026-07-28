package tokenizer

import (
	"encoding/binary"
	"fmt"
	"io"
)

// Load reconstructs any saved tokenizer, dispatching on the kind recorded in the
// file header.
//
// Every implementation already wrote a self-describing header, but until now only
// BPE could be read back. That gap was not cosmetic: it meant a char-level
// checkpoint — the default, and the one every published Shakespeare result uses —
// could be saved and never reloaded, so generating from it required retraining the
// tokenizer from the corpus and hoping the corpus had not changed. Reading the
// kind and dispatching removes the whole class of problem.
func Load(r io.Reader) (Tokenizer, error) {
	kind, specials, err := readHeader(r)
	if err != nil {
		return nil, err
	}
	switch kind {
	case "byte":
		return loadByteBody(specials), nil
	case "char":
		return loadCharBody(r, specials)
	case "word":
		return loadWordBody(r, specials)
	case "bpe":
		return loadBPEBody(r, specials)
	}
	return nil, fmt.Errorf("tokenizer: unknown kind %q in file", kind)
}

// loadByteBody has nothing to read: the byte vocabulary is the 256 byte values,
// which are not worth storing.
func loadByteBody(specials []string) *ByteLevel {
	return &ByteLevel{specials: NewSpecialTokens(256, specials)}
}

func loadCharBody(r io.Reader, specials []string) (*Char, error) {
	var n int32
	if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
		return nil, err
	}
	if n < 0 || n > 1<<22 {
		return nil, fmt.Errorf("tokenizer: implausible character count %d", n)
	}
	c := &Char{
		runes: make([]rune, n),
		index: make(map[rune]int, n),
	}
	for i := int32(0); i < n; i++ {
		var v int32
		if err := binary.Read(r, binary.LittleEndian, &v); err != nil {
			return nil, err
		}
		c.runes[i] = rune(v)
		c.index[rune(v)] = int(i)
	}
	// The saved special names already lead with the unknown marker, because
	// TrainChar prepends it before allocating ids. Reusing the list verbatim is
	// what keeps the ids identical to the ones the model was trained on.
	c.unkID = int(n)
	c.specials = NewSpecialTokens(int(n), specials)
	return c, nil
}

func loadWordBody(r io.Reader, specials []string) (*Word, error) {
	var n int32
	if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
		return nil, err
	}
	if n < 0 || n > 1<<22 {
		return nil, fmt.Errorf("tokenizer: implausible word count %d", n)
	}
	w := &Word{
		words: make([]string, n),
		index: make(map[string]int, n),
	}
	for i := int32(0); i < n; i++ {
		s, err := readString(r)
		if err != nil {
			return nil, err
		}
		w.words[i] = s
		w.index[s] = int(i)
	}
	w.unkID = int(n)
	w.specials = NewSpecialTokens(int(n), specials)
	return w, nil
}
