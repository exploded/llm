package tensor

import "fmt"

// Embed gathers rows from a table into dst: dst[i] = table[ids[i]].
//
// This is the very first operation in the model — turning token ids into
// vectors. It is a pure memory-movement op, which is worth noting because it
// makes the embedding table the one parameter whose cost is bandwidth rather
// than arithmetic. For a large vocabulary the table dominates the parameter
// count while contributing almost nothing to the FLOP count, which is exactly
// why tokenizer choice has such a strong effect on model size.
func Embed(dst, table *Tensor, ids []int) {
	dim := table.Cols()
	vocab := table.Rows()
	if dst.Cols() != dim {
		panic(fmt.Sprintf("tensor: Embed output width %d does not match table width %d", dst.Cols(), dim))
	}
	if dst.Rows() != len(ids) {
		panic(fmt.Sprintf("tensor: Embed output has %d rows but %d ids were given", dst.Rows(), len(ids)))
	}
	ParallelChunk(len(ids), 64, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			id := ids[i]
			if id < 0 || id >= vocab {
				panic(fmt.Sprintf("tensor: Embed token id %d at position %d is out of range for vocabulary %d",
					id, i, vocab))
			}
			copy(dst.Data[i*dim:(i+1)*dim], table.Data[id*dim:(id+1)*dim])
		}
	})
}

// EmbedBackward scatters gradients back into the table:
// dTable[ids[i]] += dOut[i].
//
// This runs on a single goroutine, deliberately. Token ids repeat — that is the
// entire point of a vocabulary — so two positions in a batch frequently refer to
// the same table row, and parallel workers would then read-modify-write the same
// floats concurrently. That is a genuine data race, and its symptom is not a
// crash but a slightly wrong gradient on exactly the most common tokens, varying
// run to run and destroying reproducibility.
//
// Serialising is affordable because this is memory-bound row copying, not
// arithmetic: it moves batch×seq×dim floats, a small fraction of what one matmul
// in the same step touches. The alternative — per-worker private tables — would
// need a full vocab×dim buffer per goroutine, which for a large vocabulary is far
// more memory than the saving is worth.
func EmbedBackward(dTable, dOut *Tensor, ids []int) {
	dim := dTable.Cols()
	vocab := dTable.Rows()
	for i, id := range ids {
		if id < 0 || id >= vocab {
			panic(fmt.Sprintf("tensor: EmbedBackward token id %d at position %d out of range for vocabulary %d",
				id, i, vocab))
		}
		row := dTable.Data[id*dim : (id+1)*dim]
		grad := dOut.Data[i*dim : (i+1)*dim]
		for j, g := range grad {
			row[j] += g
		}
	}
}

// AddPositional adds the first n rows of a positional table to each sequence in
// x, where x is [batch, seq, dim] collapsed to rows.
//
// The positional encoding is shared across the batch: every sequence's position
// 3 gets the same vector. This is a broadcast over the batch dimension, which is
// why it cannot use AddRows (that broadcasts over the feature dimension instead).
func AddPositional(x, table *Tensor, batch, seq int) {
	dim := x.Cols()
	if table.Cols() != dim {
		panic(fmt.Sprintf("tensor: positional table width %d does not match %d", table.Cols(), dim))
	}
	if seq > table.Rows() {
		panic(fmt.Sprintf("tensor: sequence length %d exceeds the positional table's %d rows; "+
			"the context window is too short for this input", seq, table.Rows()))
	}
	if x.Rows() != batch*seq {
		panic(fmt.Sprintf("tensor: x has %d rows, expected batch*seq = %d", x.Rows(), batch*seq))
	}
	ParallelChunk(batch, 1, func(lo, hi int) {
		for b := lo; b < hi; b++ {
			for s := 0; s < seq; s++ {
				row := x.Data[(b*seq+s)*dim : (b*seq+s+1)*dim]
				pos := table.Data[s*dim : (s+1)*dim]
				for j, p := range pos {
					row[j] += p
				}
			}
		}
	})
}

// AddPositionalBackward accumulates gradients into the positional table by
// summing over the batch.
//
// Every sequence in the batch used the same positional vector, so each table row
// receives a contribution from all `batch` sequences. Parallelising over
// positions rather than over the batch keeps writes disjoint: position s is
// written only by the worker that owns s.
func AddPositionalBackward(dTable, dOut *Tensor, batch, seq int) {
	dim := dTable.Cols()
	ParallelChunk(seq, 8, func(lo, hi int) {
		for s := lo; s < hi; s++ {
			row := dTable.Data[s*dim : (s+1)*dim]
			for b := 0; b < batch; b++ {
				grad := dOut.Data[(b*seq+s)*dim : (b*seq+s+1)*dim]
				for j, g := range grad {
					row[j] += g
				}
			}
		}
	})
}
