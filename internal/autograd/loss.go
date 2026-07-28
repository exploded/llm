package autograd

import (
	"fmt"
	"math"

	"github.com/exploded/llm/internal/tensor"
)

// IgnoreIndex marks a target position that should contribute nothing to the loss.
//
// This is what makes supervised fine-tuning possible. In a chat transcript the
// model should be trained to produce the assistant's turns but not the user's, so
// the user's token positions are set to IgnoreIndex and drop out of both the loss
// and its gradient. Getting the span boundaries off by one here trains the model
// on the user's words, which degrades it in a way that is invisible in the loss
// curve — hence the explicit test for mask alignment.
const IgnoreIndex = -100

// CrossEntropy records the mean cross-entropy of logits against integer targets.
//
// logits is [N, V] (or any shape collapsing to that) and targets has N entries,
// each a class index in [0, V) or IgnoreIndex.
//
// # Why this is one fused op rather than Softmax followed by a log and a gather
//
// Numerically, log(softmax(x)) computed in two steps underflows: softmax rounds
// small probabilities to exactly 0 and log then returns -Inf, so the loss becomes
// infinite precisely when the model is confidently wrong — the case where a
// finite, large gradient is most needed. Computing in log space keeps everything
// finite.
//
// Analytically, the fused gradient is remarkably simple:
//
//	dLogits = (softmax(logits) - onehot(target)) / N
//
// All the structure of the softmax Jacobian cancels against the log. Composing
// the two ops would instead build the softmax gradient and then the log gradient
// and multiply them, doing far more arithmetic to reach the same place — and with
// worse conditioning.
func (tp *Tape) CrossEntropy(logits *Node, targets []int) *Node {
	rows, vocab := logits.Val.Rows(), logits.Val.Cols()
	if len(targets) != rows {
		panic(fmt.Sprintf("autograd: CrossEntropy got %d targets for %d rows of logits", len(targets), rows))
	}

	// probs holds softmax(logits), needed by the backward pass. It is retained on
	// the tape rather than recomputed, at a cost of N*V floats — the single
	// largest activation in the model when the vocabulary is big, and a good
	// illustration of why vocabulary size is not a free parameter.
	probs := tensor.New(rows, vocab)

	var lossSum float64
	counted := 0

	for i := 0; i < rows; i++ {
		row := logits.Val.Row(i)
		prow := probs.Row(i)
		target := targets[i]
		if target == IgnoreIndex {
			// Leave this row's probabilities at zero: backward multiplies by
			// them, so an all-zero row contributes no gradient.
			continue
		}
		if target < 0 || target >= vocab {
			panic(fmt.Sprintf("autograd: CrossEntropy target %d at position %d is out of range for vocabulary %d",
				target, i, vocab))
		}

		// Stable log-sum-exp: subtract the row max before exponentiating.
		maxv := row[0]
		for _, v := range row[1:] {
			if v > maxv {
				maxv = v
			}
		}
		var sum float64
		for j, v := range row {
			e := math.Exp(float64(v - maxv))
			prow[j] = float32(e)
			sum += e
		}
		inv := 1 / sum
		for j := range prow {
			prow[j] = float32(float64(prow[j]) * inv)
		}

		// loss = -log p[target] = -(x[target] - max - log sum)
		logProb := float64(row[target]-maxv) - math.Log(sum)
		lossSum += -logProb
		counted++
	}

	if counted == 0 {
		panic("autograd: CrossEntropy has no scored positions; every target was IgnoreIndex")
	}

	out := tensor.New(1)
	out.Data[0] = float32(lossSum / float64(counted))
	tp.retain(probs)

	// The divisor is the number of *scored* positions, not the number of rows.
	// Averaging over all rows instead would make the loss depend on how much of
	// the batch was masked, so a batch that happened to contain more user tokens
	// would report a smaller loss for identical model quality.
	invCount := float32(1) / float32(counted)

	return tp.recordSimple("crossentropy", out, []*Node{logits}, func(dOut *tensor.Tensor) {
		if logits.Grad == nil {
			return
		}
		scale := dOut.Data[0] * invCount
		for i := 0; i < rows; i++ {
			if targets[i] == IgnoreIndex {
				continue
			}
			prow := probs.Row(i)
			grow := logits.Grad.Row(i)
			for j, p := range prow {
				grow[j] += scale * p
			}
			grow[targets[i]] -= scale
		}
	})
}

// CrossEntropyStats returns the mean loss and the number of scored positions for
// logits against targets, without recording anything on a tape.
//
// Evaluation needs the loss but not its gradient, and running the graph-recording
// version would allocate gradient buffers and a tape for nothing. It also returns
// the count so that callers can aggregate correctly across batches: averaging
// per-batch averages is wrong when batches contain different numbers of scored
// tokens, and bits-per-byte in particular needs the true total.
func CrossEntropyStats(logits *tensor.Tensor, targets []int) (meanLoss float64, scored int) {
	rows, vocab := logits.Rows(), logits.Cols()
	if len(targets) != rows {
		panic(fmt.Sprintf("autograd: CrossEntropyStats got %d targets for %d rows", len(targets), rows))
	}
	var lossSum float64
	for i := 0; i < rows; i++ {
		target := targets[i]
		if target == IgnoreIndex {
			continue
		}
		if target < 0 || target >= vocab {
			panic(fmt.Sprintf("autograd: CrossEntropyStats target %d out of range for vocabulary %d", target, vocab))
		}
		row := logits.Row(i)
		maxv := row[0]
		for _, v := range row[1:] {
			if v > maxv {
				maxv = v
			}
		}
		var sum float64
		for _, v := range row {
			sum += math.Exp(float64(v - maxv))
		}
		lossSum += -(float64(row[target]-maxv) - math.Log(sum))
		scored++
	}
	if scored == 0 {
		return 0, 0
	}
	return lossSum / float64(scored), scored
}

// UniformLoss returns the cross-entropy a model achieves by predicting a uniform
// distribution over the vocabulary, which is ln(vocabSize).
//
// This is the single most useful sanity check in the whole project. A correctly
// initialised model, before any training, knows nothing and should output
// near-uniform logits — so its very first loss must be close to this value. If it
// starts much higher, the initialisation scale is wrong; much lower, and something
// is leaking the answer. Both are caught in seconds by comparing against this,
// where the alternative is watching a loss curve and guessing.
func UniformLoss(vocabSize int) float64 { return math.Log(float64(vocabSize)) }
