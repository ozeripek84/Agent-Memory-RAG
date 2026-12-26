# Agent-Memory-RAG

An assistant that talks to the same person for months has to remember what was said, notice when a fact has changed,
and forget what it is told to forget. This project asks whether plain search over the old conversations is enough for
that, or whether a memory that extracts, dates and replaces facts is worth what it costs.

*Independent portfolio work with a published data set of invented conversations; nothing here is a system or data of an
employer.*

## Purpose

This project is for whoever builds an assistant that meets the same person again and has to decide what it should keep: all
old messages, or a notebook of facts. It measures both on the same questions, also where a memory should shine: when
something has changed, when users must be kept apart, and when something has to be forgotten.

**Step by step:** [walkthrough.ipynb](walkthrough.ipynb) is a lesson. It shows the memory at work on an invented example,
counts every result below again from the saved answers, and looks at when a memory helps and when it does not. GitHub shows
it with all its outputs; `uv run --group notebook jupyter lab walkthrough.ipynb` opens it on your machine.

```mermaid
flowchart LR
    C[Conversation] --> M["Messages<br/>as they were said"] --> D[("Qdrant<br/>words + meaning<br/>one filter per user")]
    C --> X["Facts<br/>by rules or by a model<br/>with date and source"] --> D
    X -- "same topic, other value" --> O["The older fact is marked<br/>as no longer true"] --> D
    Q[Question] --> T["Dates in the question<br/>('two weeks ago')"] --> S["Search<br/>only this user, valid facts first"]
    D --> S --> L["Model<br/>answers from the notes<br/>or says: I do not know"]
    F["Forget this"] --> E["Message, facts, vectors, kept answers<br/>are deleted, a log says when"] --> D
```

## Results

**The model is small, on purpose.** Every arrangement was measured with `qwen3.5:4b`, a small free model that runs on an ordinary computer. I expect a stronger model to get more answers right, but that was not measured, and it may help plain search as much as the facts. It would not repair the main weakness: the facts hold only what the user said, so nothing is there to answer from when the question is about the assistant's own words.

190 questions from LongMemEval, chosen before anything was measured, each asked by a different user with about
47 earlier conversations. Every arrangement gets the same model (`qwen3.5:4b`), the same
instructions and the same room: 2,000 tokens of notes.

| 148 questions, 3 runs | right (lowest–highest run) | wrong | "I do not know" | invented, of 14 without an answer | tokens read |
| --- | ---: | ---: | ---: | ---: | ---: |
| no memory | 0% (0–0) | 0% | 100% | 0.0 | 179 |
| the latest messages | 2% (2–2) | 4% | 94% | 1.0 | 2009 |
| search in all old messages | 72% (70–76) | 15% | 13% | 2.0 | 2067 |
| search in extracted facts, replaced ones left out | 68% (68–68) | 13% | 19% | 1.3 | 2518 |
| the same, and the dates in the question count | 69% (68–70) | 13% | 18% | 2.0 | 2543 |

**Without a memory the model knows nothing. With one, no arrangement wins.** The difference between plain search and
the best memory of facts is no more than luck (p = 0.45, paired permutation test; without the dates
p = 0.34). 28 of the 190 questions are missing here because code cannot grade
them: they are about taste or have long answers.

| Right answers | said by the user (24) | said by the assistant (17) | put together from several (31) | about time (37) | changed later (39) |
| --- | ---: | ---: | ---: | ---: | ---: |
| no memory | 0% | 0% | 0% | 0% | 0% |
| the latest messages | 0% | 0% | 0% | 3% | 5% |
| search in all old messages | 85% | 92% | 48% | 59% | 87% |
| search in extracted facts, replaced ones left out | 99% | 0% | 58% | 69% | 86% |
| the same, and the dates in the question count | 88% | 0% | 65% | 70% | 90% |

The total hides two opposite results. Facts hold only what the user said, so every question about the assistant's own
words fails. On the other 131 questions the memory is ahead: 78% against 70%
(p = 0.024; without the dates 77%, p = 0.032). That comparison was made
after the totals were known, so read it as a hint, not as a proof.

For something that changed later, where a memory should help most, it does not: the plain search is as good
(p = 0.67). It shows the model the old and the new value, each with its date, and the model picks the
newer one.

The dates do matter. With the dates of the conversations shuffled, right answers to the 76 questions about
time and changes fall from 80% to 53% (p < 0.001).

**The wording matters as much as the memory.** The same questions were asked once more with other
instructions. Every arrangement that finds something got worse, and the memory
that uses the dates lost most. Whoever compares memories with one
wording measures the wording too.

| Right answers | "note the steps, then answer" | "copy the note, then answer" | wrong with the second | invented with the second, of 14 |
| --- | ---: | ---: | ---: | ---: |
| no memory | 0% (0–0) | 0% | 0% | 0 |
| the latest messages | 2% (2–2) | 2% | 1% | 0 |
| search in all old messages | 72% (70–76) | 61% | 26% | 1 |
| search in extracted facts, replaced ones left out | 68% (68–68) | 64% | 18% | 3 |
| the same, and the dates in the question count | 69% (68–70) | 53% | 26% | 2 |

### What the model gets to read

Measured without a model, on all 190 questions. Facts take less room than messages, so more of them fit:

| Every message that holds a part of the answer is in the context, itself or as a fact (140 questions) | 250 tokens | 500 tokens | 1000 tokens | 2000 tokens | 4000 tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| the latest messages | 0% | 0% | 0% | 1% | 1% |
| search in all old messages | 49% | 54% | 67% | 81% | 88% |
| search in extracted facts, replaced ones left out | 74% | 81% | 90% | 94% | 96% |
| the same, and the dates in the question count | 69% | 83% | 89% | 94% | 96% |

| The same in 2,000 tokens | said by the user (24) | said by the assistant (20) | put together from several (36) | about time (40) | changed later (40) | about taste (16) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| the latest messages | 0% | 0% | 0% | 2% | 0% | 6% |
| search in all old messages | 100% | 100% | 64% | 72% | 92% | 75% |
| search in extracted facts, replaced ones left out | 100% | 0% | 92% | 98% | 88% | 69% |
| the same, and the dates in the question count | 100% | 0% | 94% | 98% | 88% | 75% |

The facts reach in 1,000 tokens what the plain search reaches in 4,000. This counts whether
the right message was reached, not whether the fact kept what matters in it, so it flatters the facts: the model still
did not answer better in total.

What the assistant itself had said is missing from the facts, because only sentences of the user become facts. That is
the price of the small memory, and the reason why the messages are kept too.

### When something has changed

| 29 questions about something that changed | new value in the context | old value too, as if still true | new one ranked first |
| --- | ---: | ---: | ---: |
| search in all old messages | 29 | 29 | 16 |
| search in extracted facts, replaced ones left out | 29 | 15 | 23 |
| the same, and the dates in the question count | 29 | 15 | 24 |
| search in all old messages, dates shuffled | 29 | 29 | 16 |
| search in extracted facts, replaced ones left out, dates shuffled | 26 | 23 | 18 |
| the same, and the dates in the question count, dates shuffled | 27 | 23 | 17 |

The plain search always shows the old value next to the new one, which this model could handle (see above). The rules that mark a fact as replaced found
10 of 12 changes on the questions they were built with, and only 14 of
29 on these. They miss a change without a number ("Sweet Baby
Ray's" became "Kansas City Masterpiece") and a change that is worded very differently. With shuffled dates the advantage
shrinks, as it should: the program really uses the dates.

### Whose memory it is, and forgetting

In 1080 searches, 0 records of somebody else came back. (270 of these searches
only list the latest messages; they pass the same filter.) The 190 users were never all in one collection: the
measurement ran in 6 parts, each with a collection of its own, so at most 32 users
shared one. After a memory was emptied, 0 records were left. After forgetting the messages with the answer,
0 records made from them were found in any arrangement.

That is not the whole story, because people repeat themselves and the assistant repeats them:

| Forgotten (64 questions): the context still says it | search in all old messages | search in extracted facts, replaced ones left out | the same, and the dates in the question count |
| --- | ---: | ---: | ---: |
| before | 52 | 49 | 49 |
| the message and what was made from it | 26 | 9 | 9 |
| and whatever repeats it | 5 | 3 | 3 |

So the program also removes what repeats a forgotten message. This is a trade: per request it deletes
6.9 messages instead of 1.6, and in a few cases the thing is
still said somewhere.

### What it costs

| Stored for one user | records | letters | text and vectors |
| --- | ---: | ---: | ---: |
| all messages | 744 | 497,515 | 1.6 MB |
| facts by rules | 332 | 34,490 | 0.5 MB |

Writing down one user's whole history with rules takes 47 seconds without a model, one search
17 ms.

Rules are not the only way to write facts. Three ways were compared on 36 questions with an answer,
with histories of only about 6 conversations, because Mem0 needs minutes for each one on
these machines:

| Facts written by (236 conversations) | facts per conversation | the answer is in a fact | facts with a number nobody said | model tokens in + out | time |
| --- | ---: | ---: | ---: | ---: | ---: |
| rules | 8.0 | 10 of 16 | 0% | 0 + 0 | 1.1 s |
| the model | 6.7 | 10 of 16 | 0% | 415 + 103 | 24.2 s |
| Mem0 with the same model | 6.4 | 13 of 16 | 2% | 11,470 + 286 | 396.5 s |

| 36 questions, short histories | the right conversations are in the context | right | wrong | invented, of 4 |
| --- | ---: | ---: | ---: | ---: |
| search in the messages | 97% | 75% (69–81) | 14% | 1.0 |
| facts by rules | 100% | 73% (72–75) | 18% | 0.0 |
| facts by rules, dates count | 100% | 70% (67–75) | 23% | 0.0 |
| facts by the model | 83% | 64% (58–69) | 13% | 0.0 |
| facts by the model, dates count | 83% | 64% (64–64) | 18% | 0.0 |
| Mem0 | 100% | 74% (72–75) | 19% | 0.0 |

No difference in this table is larger than luck (Mem0 against plain search p = 1.00, facts by the
model p = 0.14). Mem0 kept the answer most often and took by far the longest. With so few
questions a real difference could stay hidden.

**When does a memory pay for itself?** With the same room it does not: in total the answers are not better. It pays only
if the room is made smaller. The facts reach in 1,000 tokens what plain search reaches in
4,000, which saves 3,000 tokens per question. Facts written by rules cost no tokens, so they
pay from the first question. If the model writes the facts of one user, that takes 24,671 tokens and is
earned back after about 8 questions; with Mem0 it is 560,484 tokens and
187 questions. This is a calculation in favour of the memory: it uses the rules' facts for the
smaller room, and the answers were only measured with 2,000 tokens.

## When to use which

| Your case | Use | Because here |
| --- | --- | --- |
| Questions about what the assistant said | search in the messages | facts of the user hold none of it |
| Values that change, enough room for text | search in the messages, with dates | as good as the memory (p = 0.67) |
| Answers put together from several conversations, or about time | facts with dates | ahead in both, though not beyond luck in either alone |
| Little room or a price per token | facts by rules | 1,000 tokens reach what 4,000 do |
| People may ask to be forgotten | facts or messages, with a source on every record | what repeats the message has to go too |
| A model or Mem0 as the writer | only after measuring it on your own data | no better answers here, 24 and 397 seconds per conversation |

Start with plain search and dates. Add facts when the text no longer fits, and keep the messages next to them.

## Run it

Needs [uv](https://docs.astral.sh/uv/); for answers also [Ollama](https://ollama.com/download). No key and no Docker.

```bash
git clone https://github.com/ozeripek84/Agent-Memory-RAG.git && cd Agent-Memory-RAG
uv run agent-memory say "I now have 600 followers on Instagram."
uv run agent-memory look "How many followers do I have?"
```

`look` shows what a model would get to read. `ask` lets a model answer (`ollama pull qwen3.5:4b` first), `facts` lists what
is remembered, `forget` deletes. The memory is a folder on your computer; set `QDRANT_URL` to use a Qdrant server.

Measure everything again:

```bash
uv run python evals/search.py --set test && uv run python evals/answers.py --set test && uv run python evals/render_readme.py
```

The first script needs no model. The second takes days on one computer without a graphics card; the numbers here come
from GitHub's free machines, where the questions are shared out ([measure.yml](.github/workflows/measure.yml)).

## Bring your own model

By default everything runs on your computer with `qwen3.5:4b` through Ollama. Copy `.env.example` to `.env` to use another
model; `.env` is not part of the repository.

```bash
# OpenAI, or any service or server with the same interface
LLM_PROVIDER=openai
LLM_MODEL=name-of-the-model
OPENAI_BASE_URL=https://address-of-the-service/v1   # leave out for OpenAI itself
OPENAI_API_KEY=...

# Anthropic
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=...
```

Every answer on this page was measured with `qwen3.5:4b`. The other two paths are tested against stand-in servers only, so
how much better a stronger model does is **not measured**. This measures yours, on the same questions:

```bash
uv run python evals/answers.py --set test --name my_model
```

## How it works

- **Whose memory it is, is decided inside the search.** All users share one collection. The user is part of every query,
  the weight of a word is counted over this user's records only, and the server is set to refuse a query that names no
  user (Qdrant's strict mode). A test sends such a query and expects the refusal.
- **A replaced fact is marked, not deleted.** "How many followers do I have?" must not see the old number, "how many did
  I have before?" must.
- **Dates are worked out by code**, when a fact is written ("yesterday") and when a question is asked ("two weeks ago").
  A period in the question moves facts from that time up and hides nothing.
- **Forgetting follows the sources.** Every fact knows the messages it was made from. Forgetting a message deletes its
  text, its vectors, every fact made from it and all kept answers of that user; the assistant's reply and later messages
  that repeat it go too. The log keeps the time and the counts, not what it was.

## Decisions, and what did not work

- **Rules instead of a model write the facts by default.** With facts by the model 64% of the answers were
  right, with facts by rules 73%, and the rules need neither tokens nor a graphics card. The
  difference is not beyond luck. The rules only understand English.
- **The first wording was too careful.** Told to answer only what the notes say word for word, the small models said "I do
  not know" with the answer in front of them. Four wordings were tried with two models on 53 separate questions:

| Right, of 53 dev questions | search in all old messages | search in extracted facts, replaced ones left out | the same, and the dates in the question count |
| --- | ---: | ---: | ---: |
| granite4.1:3b, strict | 18 | 18 | 18 |
| granite4.1:3b, quote | 28 | 28 | 24 |
| granite4.1:3b, steps | 29 | 25 | 23 |
| granite4.1:3b, steps, then doubt | 25 | 32 | 21 |
| qwen3.5:4b, strict | 24 | 23 | 24 |
| qwen3.5:4b, quote | 38 | 29 | 28 |
| qwen3.5:4b, steps | 34 | 35 | 31 |
| qwen3.5:4b, steps, then doubt | 38 | 32 | 30 |

  No arrangement wins with every wording, so the test uses two: the best one, and the one that suits the plain search.
- **The limit for "this is about the same thing"** was set on the separate questions too
  ([dev_limits.json](evals/results/dev_limits.json)). A lower limit catches more changes and starts to close facts that
  are still true.
- **The first count of "found" was too kind to the facts.** It only asked whether something from the right conversation
  was in the context, and gave the facts 55% on questions about the assistant's words, of which they answered none. It
  was replaced after the first results by the stricter one above.
- **Graphiti was left out**: it needs a graph database server, and this project runs without Docker. Mem0 is measured.
- **Mem0 needed two changes to be compared fairly.** Its open-source version has no field for the date of an old message,
  so the date is given in its prompt; and it cannot switch off the thinking of a local model, so that is done from
  outside.
- **Mem0 keeps what was deleted.** Its history file still held the text of 472 of
  472 facts deleted with its own command. Its search still returned 1 of the texts, most likely because
  another conversation had led to the same fact. Whoever uses it for "forget
  this" has to clean that file as well.

## Limits

- The conversations are invented and in English. One user has about 47 of them, and half of the
  histories are packed into 10 days or less. Real ones are messier and longer.
- **Not measured:** the longest histories of the data set (its M part, 2.7 GB), stronger models, real users, and the
  paid versions of memory products. Their published scores come from other models and other judges, so they are not
  repeated here.
- Users were kept apart with at most 32 of them in one collection. All 190 in a single
  collection were not measured.
- Forgetting finds a repetition by similar wording together with a shared name or number. Something said again in
  completely different words can stay.
- If a fact was marked as no longer true and the newer fact is then forgotten, the older one stays marked.
- To forget a message can also take a newer one on the same topic along: "500 followers" and "600 followers" repeat each
  other for the program. It deletes too much rather than too little.
- Answers are graded by code: the same number, or most of the words of the expected answer. That leaves out questions
  about taste and with long answers, and is sometimes wrong. So an AI assistant, not a person, read
  all 686 different answers without seeing which arrangement gave them, and corrected clear mistakes
  ([corrections.json](evals/corrections.json)). That changed 171 of 4,416 verdicts and
  raised the main arrangements about equally: plain search from 68% to 72%, the memory
  with dates from 65% to 69%.
- 26 answers broke off because the model did not stop writing. They count as wrong, or as invented when
  there was no answer to find.
- The room of 2,000 tokens is counted with the tokenizer of the search model. For the answering model the facts were
  longer than that, because each carries a date: it read 2,546 tokens with instructions, against
  2,067 for the plain search. The facts had this small advantage in the answers above.
- The earlier values of the questions about changes were marked by an AI assistant
  ([old_values.json](evals/old_values.json)), before the first run on the test questions.

## Data, licences and reading

The questions and conversations are from [LongMemEval](https://github.com/xiaowu0162/LongMemEval) (Wu et al., ICLR 2025,
[arXiv:2410.10813](https://arxiv.org/abs/2410.10813)), MIT licence, downloaded at a fixed commit and not part of this
repository; only the ids of the chosen questions are ([selection.json](evals/selection.json)).

The code is under the MIT licence. It uses Qdrant, FastEmbed and Mem0 (Apache-2.0, Mem0 only for the comparison) and
`bge-small-en-v1.5` (MIT).

Also read, in the abstract only: "Measuring How Persistent Memory Changes the Actions and Costs of Language Model Agents
That Use Tools" ([arXiv:2609.05441](https://arxiv.org/abs/2609.05441)), which reports that agents often act on an old
value although the current one is in front of them. That is why replaced facts are left out here, not only marked.
