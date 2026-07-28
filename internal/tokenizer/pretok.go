package tokenizer

import "unicode/utf8"

// Pre-tokenization: splitting text into units that a BPE merge may not cross.
//
// This is a hand-written scanner rather than a regexp. The GPT-2 pattern that
// everyone copies relies on a negative lookahead (`\s+(?!\S)`), and Go's regexp
// package implements RE2, which deliberately has no lookahead — so the pattern
// cannot be used here even if we wanted to. Writing the scanner directly is more
// in keeping with the project anyway, and it makes the rules explicit instead of
// hiding them in an unreadable pattern.
//
// The rules, in priority order:
//
//  1. English contraction suffixes ('s, 't, 're, 've, 'm, 'll, 'd) split off as
//     their own token, so "don't" becomes "don" + "'t" rather than wasting a
//     vocabulary entry on every contracted verb.
//  2. An optional single leading space, then a run of letters, or a run of
//     digits, or a run of other non-space characters.
//  3. Whitespace runs.
//
// Two details in there are load-bearing:
//
// **Leading space attaches to the following word.** "the cat" splits as
// ["the", " cat"], not ["the", " ", "cat"]. This is why the scheme is reversible
// by plain concatenation, and it also means the model learns " cat" and "cat" as
// distinct tokens — which is correct, since a word at the start of a line really
// is a different thing from one mid-sentence.
//
// **Letters and digits never merge.** Without the split, BPE would learn tokens
// like "1st" and "2nd" and "19th" separately, spending vocabulary on every
// number-word combination it happened to see. Keeping them apart means numbers
// decompose into digits, which generalises to numbers never seen in training.

// contractions are checked longest-first so that "'re" is not shadowed by a
// shorter match.
var contractions = []string{"'re", "'ve", "'ll", "'s", "'t", "'m", "'d"}

// splitPreTokens splits text into pre-tokens.
func splitPreTokens(s string) []string {
	var out []string
	i := 0
	for i < len(s) {
		if n := matchContraction(s[i:]); n > 0 {
			out = append(out, s[i:i+n])
			i += n
			continue
		}

		// start marks where this token begins, which may be one whitespace
		// character before the content it leads.
		start := i

		if isSpaceByte(s[i]) {
			j := i
			for j < len(s) && isSpaceByte(s[j]) {
				j++
			}
			if j == len(s) {
				// A trailing whitespace run has no following token to attach to,
				// so it stands alone.
				out = append(out, s[i:j])
				break
			}
			// Emit all but the final whitespace character; that last one becomes
			// the leading character of the token starting at j.
			if j-1 > i {
				out = append(out, s[i:j-1])
			}
			start = j - 1
			i = j
		}

		content := i
		r, size := utf8.DecodeRuneInString(s[i:])
		switch {
		case isLetter(r):
			for i < len(s) {
				r2, sz := utf8.DecodeRuneInString(s[i:])
				if !isLetter(r2) {
					break
				}
				i += sz
			}
		case isDigit(r):
			for i < len(s) {
				r2, sz := utf8.DecodeRuneInString(s[i:])
				if !isDigit(r2) {
					break
				}
				i += sz
			}
		default:
			// A run of symbols or punctuation, stopping at whitespace, letters or
			// digits.
			for i < len(s) {
				r2, sz := utf8.DecodeRuneInString(s[i:])
				if isSpaceRune(r2) || isLetter(r2) || isDigit(r2) {
					break
				}
				i += sz
			}
			if i == content {
				i += size // always make progress
			}
		}
		out = append(out, s[start:i])
	}
	return out
}

func isSpaceRune(r rune) bool {
	return r == ' ' || r == '\t' || r == '\n' || r == '\r' || r == '\v' || r == '\f'
}

func matchContraction(s string) int {
	if len(s) == 0 || s[0] != '\'' {
		return 0
	}
	for _, c := range contractions {
		if len(s) >= len(c) && s[:len(c)] == c {
			return len(c)
		}
	}
	return 0
}

func isLetter(r rune) bool {
	return (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || r > 127
}

func isDigit(r rune) bool { return r >= '0' && r <= '9' }
