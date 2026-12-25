# Agent-Memory-RAG

An assistant that talks to the same person for months has to remember what was said, notice when a fact has changed,
and forget what it is told to forget. This project asks whether plain search over the old conversations is enough for
that, or whether a memory that extracts, dates and replaces facts is worth what it costs.

*Independent portfolio work with a published data set of invented conversations; nothing here is a system or data of an
employer.*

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

RESULTS

## When to use which

WHICH

## Run it

Needs [uv](https://docs.astral.sh/uv/); for answers also [Ollama](https://ollama.com/download). No key and no Docker.

```bash
git clone https://github.com/ozeripek84/Agent-Memory-RAG.git && cd Agent-Memory-RAG
uv run agent-memory say "I now have 600 followers on Instagram."
uv run agent-memory look "How many followers do I have?"
```

`look` shows what a model would get to read. `ask` lets a model answer (`ollama pull MODEL` first), `facts` lists what
is remembered, `forget` deletes. The memory is a folder on your computer; set `QDRANT_URL` to use a Qdrant server.

Measure everything again:

```bash
uv run python evals/search.py --set test && uv run python evals/answers.py --set test && uv run python evals/render_readme.py
```

The first script needs no model. The second takes days on one computer without a graphics card; the numbers here come
from GitHub's free machines, where the questions are shared out ([measure.yml](.github/workflows/measure.yml)).

## Bring your own model

By default everything runs on your computer with `MODEL` through Ollama. Copy `.env.example` to `.env` to use another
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

Every answer on this page was measured with `MODEL`. The other two paths are tested against stand-in servers only, so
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

DECISIONS

## Limits

- The conversations are invented and in English. One user has about {{value:conversations}} of them, and half of the
  histories are packed into {{value:days}} days or less. Real ones are messier and longer.
- **Not measured:** the longest histories of the data set (its M part, 2.7 GB), stronger models, real users, and the
  paid versions of memory products. Their published scores come from other models and other judges, so they are not
  repeated here.
- Forgetting finds a repetition by similar wording together with a shared name or number. Something said again in
  completely different words can stay.
- If a fact was marked as no longer true and the newer fact is then forgotten, the older one stays marked.
LIMITS

## Data, licences and reading

The questions and conversations are from [LongMemEval](https://github.com/xiaowu0162/LongMemEval) (Wu et al., ICLR 2025,
[arXiv:2410.10813](https://arxiv.org/abs/2410.10813)), MIT licence, downloaded at a fixed commit and not part of this
repository; only the ids of the chosen questions are ([selection.json](evals/selection.json)).

The code is under the MIT licence. It uses Qdrant, FastEmbed and Mem0 (Apache-2.0, Mem0 only for the comparison) and
`bge-small-en-v1.5` (MIT).

Also read, in the abstract only: "Measuring How Persistent Memory Changes the Actions and Costs of Language Model Agents
That Use Tools" ([arXiv:2609.05441](https://arxiv.org/abs/2609.05441)), which reports that agents often act on an old
value although the current one is in front of them. That is why replaced facts are left out here, not only marked.
