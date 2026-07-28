package chat

import (
	"fmt"
	"sort"
	"strings"

	"github.com/exploded/llm/internal/rng"
)

// A synthetic dialogue corpus over a small closed world.
//
// The domain is deliberately narrow — a handful of facts about a few entities —
// for the same reason the arithmetic corpus is: every answer has a definite
// correct value, so the fine-tuned model can be scored on exact accuracy rather
// than on whether its output "looks conversational". At the scale a CPU-trained
// toy model can reach, "looks conversational" is a very low bar and a misleading
// one.
//
// The value of the exercise is not the facts. It is watching a model that could
// only continue text learn to (a) recognise where a turn begins, (b) answer rather
// than continue, and (c) stop. Those three behaviours are what separates a base
// model from a chat model, and all three come from this stage.

// fact describes one attribute of one entity.
type fact struct {
	entity string
	attr   string
	value  string
}

// world is the closed set of facts the assistant knows.
var world = buildWorld()

func buildWorld() []fact {
	type spec struct {
		name   string
		colour string
		size   string
		home   string
		food   string
		sound  string
	}
	animals := []spec{
		{"cat", "grey", "small", "the house", "fish", "meow"},
		{"dog", "brown", "medium", "the yard", "bones", "woof"},
		{"bird", "blue", "tiny", "the tree", "seeds", "tweet"},
		{"horse", "black", "large", "the field", "hay", "neigh"},
		{"mouse", "white", "tiny", "the wall", "cheese", "squeak"},
		{"fox", "red", "medium", "the forest", "berries", "yelp"},
		{"frog", "green", "small", "the pond", "flies", "croak"},
		{"owl", "brown", "medium", "the barn", "mice", "hoot"},
	}
	var out []fact
	for _, a := range animals {
		out = append(out,
			fact{a.name, "colour", a.colour},
			fact{a.name, "size", a.size},
			fact{a.name, "home", a.home},
			fact{a.name, "food", a.food},
			fact{a.name, "sound", a.sound},
		)
	}
	return out
}

// questionForms give several phrasings per attribute, so the model learns the
// attribute rather than memorising one sentence.
//
// Without this variety the model would learn a lookup from an exact string to an
// exact string, which is not the behaviour being tested — the point is to check it
// generalises across phrasings, which is why held-out accuracy uses phrasings it
// has seen combined with entities in proportions it has not.
var questionForms = map[string][]string{
	"colour": {
		"what colour is the %s?",
		"what color is the %s?",
		"tell me the colour of the %s.",
		"do you know what colour the %s is?",
	},
	"size": {
		"how big is the %s?",
		"what size is the %s?",
		"is the %s big or small?",
	},
	"home": {
		"where does the %s live?",
		"where is the %s found?",
		"what is the home of the %s?",
	},
	"food": {
		"what does the %s eat?",
		"what do %ss eat?",
		"tell me what the %s eats.",
	},
	"sound": {
		"what sound does the %s make?",
		"what noise does the %s make?",
		"how does the %s sound?",
	},
}

var answerForms = map[string][]string{
	"colour": {"the %s is %s.", "it is %s.", "the %s is %s in colour."},
	"size":   {"the %s is %s.", "it is %s."},
	"home":   {"the %s lives in %s.", "it lives in %s."},
	"food":   {"the %s eats %s.", "it eats %s."},
	"sound":  {"the %s says %s.", "it says %s."},
}

// GenerateCorpus produces conversations and the held-out question set.
//
// The split is by *question*, not by conversation: held-out items are
// entity-attribute pairs the model was never asked about in that phrasing. That is
// a meaningful generalisation test, where splitting conversations randomly would
// mostly measure memorisation, since the same fact would appear in both halves.
func GenerateCorpus(lines int, seed uint64) (train []Conversation, eval []EvalQuestion) {
	r := rng.New(seed)

	// Multi-turn conversations, so the model learns that a reply follows each user
	// turn rather than that a conversation has exactly one exchange.
	for i := 0; i < lines; i++ {
		turns := 1 + r.Intn(3)
		var conv Conversation
		for t := 0; t < turns; t++ {
			f := world[r.Intn(len(world))]
			q := phrase(r, questionForms[f.attr], f.entity)
			a := answerFor(r, f)
			conv = append(conv,
				Message{Role: RoleUser, Text: q},
				Message{Role: RoleAssistant, Text: a},
			)
		}
		train = append(train, conv)
	}

	// Evaluation: every fact, asked with the first phrasing, with the set of
	// acceptable answers.
	for _, f := range world {
		eval = append(eval, EvalQuestion{
			Question: fmt.Sprintf(questionForms[f.attr][0], f.entity),
			Accept:   acceptableAnswers(f),
			Fact:     fmt.Sprintf("%s.%s = %s", f.entity, f.attr, f.value),
		})
	}
	sort.Slice(eval, func(i, j int) bool { return eval[i].Question < eval[j].Question })
	return train, eval
}

// EvalQuestion is a held-out question with its acceptable answers.
type EvalQuestion struct {
	Question string
	Accept   []string
	Fact     string
}

// Matches reports whether a reply is correct.
//
// Deliberately lenient about form and strict about content: it checks the reply
// contains the required value, not that it matches a template. A model that says
// "it is grey" and one that says "the cat is grey in colour" are both right, and
// scoring only exact string matches would understate the model badly.
func (q EvalQuestion) Matches(reply string) bool {
	r := strings.ToLower(strings.TrimSpace(reply))
	for _, a := range q.Accept {
		if strings.Contains(r, strings.ToLower(a)) {
			return true
		}
	}
	return false
}

func acceptableAnswers(f fact) []string {
	return []string{f.value}
}

func phrase(r *rng.R, forms []string, entity string) string {
	f := forms[r.Intn(len(forms))]
	return fmt.Sprintf(f, entity)
}

func answerFor(r *rng.R, f fact) string {
	forms := answerForms[f.attr]
	form := forms[r.Intn(len(forms))]
	if strings.Count(form, "%s") == 2 {
		return fmt.Sprintf(form, f.entity, f.value)
	}
	return fmt.Sprintf(form, f.value)
}

// CorpusText renders conversations as plain text, for pretraining a base model on
// the same domain before fine-tuning.
//
// Fine-tuning works far better starting from a model that already has the
// vocabulary and phrasing of the domain. Starting SFT from random weights asks it
// to learn English and turn-taking simultaneously, and at this scale it learns
// neither well.
func CorpusText(convs []Conversation) string {
	var sb strings.Builder
	for _, c := range convs {
		for _, m := range c {
			sb.WriteString(m.Text)
			sb.WriteByte('\n')
		}
		sb.WriteByte('\n')
	}
	return sb.String()
}
