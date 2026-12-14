# rag-agent-evals

[![CI](https://github.com/byeretzian/rag-agent-evals/actions/workflows/ci.yml/badge.svg)](https://github.com/byeretzian/rag-agent-evals/actions/workflows/ci.yml)

A small retrieval-augmented agent that answers questions about the
[MusicBrainz documentation](https://musicbrainz.org/doc/MusicBrainz_Documentation), built
with [LangGraph](https://docs.langchain.com/oss/python/langgraph/). The point of the
project is the **evaluation harness** around it: a hand-written question set, retrieval
metrics, an LLM judge for faithfulness, and every run logged to
[MLflow](https://mlflow.org) so chunking, retrieval depth and model choices can be
compared side by side.

## Architecture

```mermaid
flowchart LR
    Q([question]) --> R[retrieve<br/>Chroma top-k]
    R --> G{grade<br/>LLM picks relevant<br/>passages}
    G -- some relevant --> A[answer<br/>cite passages as n]
    G -- none, rewrite left --> W[rewrite query]
    W --> R
    G -- none, no rewrites left --> F[fallback<br/>say so, list closest pages]
    A -- model says context<br/>is insufficient --> F
    A --> E([answer + citations])
    F --> E

    subgraph Ingest
      P[data/pages.txt<br/>52 doc pages] --> H[fetch HTML<br/>1 req/s, cached] --> S[split at h2/h3<br/>then chunk] --> V[(Chroma<br/>local embeddings)]
    end
    V -.-> R
```

- **Ingest.** Fetches the doc pages, removes wiki chrome, splits each page at its section
  headings, then chunks each section with overlap. A chunk keeps its page title, section
  heading and anchor, so a citation points at `…/doc/Release_Group#Type`, not just a page.
  Embeddings use Chroma's built-in local model (all-MiniLM-L6-v2), so ingest and retrieval
  evals need no API key.
- **Grade.** One LLM call returns which retrieved passages are actually relevant, using
  structured output. Irrelevant passages never reach the answer prompt.
- **Answer.** The model may use only the graded passages and must cite them as `[n]`.
  Markers are mapped back to URLs in code, so citations can't point at a passage the model
  wasn't shown.
- **Fallback.** If nothing relevant turns up after one query rewrite, or the answer model
  says the passages don't cover the question, the agent says so and lists the closest
  pages as unverified leads.
- **Providers.** Models are `provider:model` strings passed to LangChain's
  `init_chat_model`, set by env var. The defaults are Claude Opus 5.5 for answers and the
  judge, and Claude Haiku 5.5 for relevance grading, a small, frequent classification
  step. To use OpenAI, run `uv sync --extra openai` and set e.g.
  `RAG_ANSWER_MODEL=openai:gpt-5.4-mini`.

## Quickstart

```bash
uv sync
cp .env.example .env         # then add credentials: `ant auth login` or ANTHROPIC_API_KEY

uv run rag-evals ingest      # fetch ~52 pages (about a minute, cached after), chunk, index
uv run rag-evals ask "What's the difference between a release and a release group?"
uv run rag-evals chat        # interactive loop
```

## Evals

```bash
uv run rag-evals eval --retrieval-only   # free: hit rate + MRR for every config
uv run rag-evals eval                    # full: runs the agent + LLM judge (paid)
uv run rag-evals eval baseline --limit 5 # one config, first 5 questions (smoke test)
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db   # compare runs
```

**The question set** ([`questions.yaml`](src/rag_agent_evals/evals/questions.yaml)) has 30
hand-written questions. Each one was checked against the page text and lists the page(s)
that answer it. It also has 4 out-of-scope questions the agent should decline. Two of
those are deliberately close to the domain: a Grammy question, and a question about
Picard's file naming, which these docs don't cover.

| Metric | What it measures | Needs an LLM |
|---|---|---|
| `hit_rate` | share of questions where an expected page appears in the top k | no |
| `mrr` | mean reciprocal rank of the first chunk from an expected page | no |
| `faithfulness` | judge splits each answer into claims; share supported by the passages the agent was given | yes |
| `citation_precision` | share of an answer's citations that point at an expected page | yes |
| `routing_accuracy` | answered the in-scope questions, fell back on the out-of-scope ones | yes |
| `answer_rate` | share of in-scope questions answered rather than declined | yes |

Each config in [`configs.yaml`](src/rag_agent_evals/evals/configs.yaml) becomes one MLflow
run. It logs the full settings as params (chunk size, overlap, top-k, models), the metrics
above, and a per-question table artifact (`per_question.json`) with each answer, its
citations, and any claims the judge marked unsupported.

### Results

Retrieval metrics, measured 2026-12-13 over the 30 in-scope questions:

| config | chunk size / overlap | top-k | answer model | hit_rate | mrr | faithfulness | routing_accuracy |
|---|---|---|---|---|---|---|---|
| small-chunks | 400 / 50 | 5 | Opus 5.5 | 1.000 | **0.983** | not run yet | not run yet |
| baseline | 800 / 100 | 5 | Opus 5.5 | 1.000 | 0.936 | not run yet | not run yet |
| large-chunks-k3 | 1500 / 150 | 3 | Opus 5.5 | 0.967 | 0.917 | not run yet | not run yet |
| baseline-sonnet | 800 / 100 | 5 | Sonnet 5.5 | 1.000 | 0.936 | not run yet | not run yet |

The LLM columns are filled by `uv run rag-evals eval`, which hasn't been run for this
README yet.

**Reading these numbers honestly:**
- Smaller chunks rank the right page higher (MRR 0.98 vs 0.92), probably because a
  400-character chunk centred on one fact embeds more distinctly than a 1,500-character one.
- Large chunks with k=3 missed one page entirely.
- Retrieval is near ceiling on this set. The questions were written while reading the
  pages, so they share the docs' vocabulary. The set is good at catching regressions but
  bad at separating good configs from great ones.
- The next improvement is harder questions: paraphrased, multi-page, and questions whose
  answer sits in a table. An eval that everything passes isn't measuring much.

## Development

```bash
uv run pytest        # offline: parsing, chunking, metrics, graph routing with fakes
uv run ruff check . && uv run ruff format --check .
```

The graph takes its LLM steps as plain functions, so the tests cover every route (answer,
rewrite, fallback, model-declines) with a fake retriever and no API key. CI runs lint and
these tests only. The paid evals never run in CI.

```
src/rag_agent_evals/
  documents.py  HTML → sections → chunks
  ingest.py     fetch (cached, polite) → chunk → index
  store.py      Chroma retriever
  graph.py      LangGraph state machine, citation extraction
  llm.py        grade / answer / rewrite prompts and models
  evals/        questions, configs, metrics, LLM judge, MLflow runner
  cli.py        rag-evals {ingest, ask, chat, eval}
```

## Licensing

Code: MIT. The MusicBrainz documentation is © MetaBrainz Foundation and contributors,
licensed [CC BY-NC-SA 3.0](https://musicbrainz.org/doc/About/Data_License). This repo
does not redistribute it: [`data/pages.txt`](data/pages.txt) lists the pages, and
`rag-evals ingest` fetches them to a git-ignored local cache.
