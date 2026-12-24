# Distill

Memory for AI assistants. A new conversation should already know who you are, what you are
working on and what you have decided.

Distill is a Rust library. It runs no model and makes no network requests: the program that uses
it offers the tools to its model and puts the facts in front of each conversation.

## Pinned memory

Pinned memory is a short list of facts that go into every conversation. The model saves to it
with a `remember` tool.

```rust
let pinned = distill::Pinned::new("memory");
let saved = pinned.remember("Prefers Rust for new services.", None, None, now_ms)?;
let context = pinned.context()?; // put this ahead of the user's first message
pinned.undo(&saved.fact.id)?;
```

- **The bar is high.** All facts together take at most 4,096 bytes, and one takes at most 400. When
  the list is full, a new fact has to replace an old one.
- **Facts change.** A new fact can name the one it replaces. Every fact has the date it was saved.
- **You stay in control.** Facts can be listed, edited and removed, and the last save undone.
  Removing a fact also removes the one it replaced.
- **Credentials are refused.** Text with something shaped like a key or token is not saved.

`REMEMBER` and `remember_schema` describe the tool to a model, so every program states the same bar.

The facts are kept in one JSON file, `pinned.json`, in the folder you name. One process may write to
a folder at a time, and it must not write from two threads at once.

## History

History holds everything that was said, to be searched by its words. No model is needed.

```rust
let mut history = distill::History::open("history")?;
history.add(&turns)?; // a turn that is there already is skipped
let found = history.search(&distill::Search {
    query: "which boat did we choose",
    since_ms: None,
    until_ms: None,
    except: Some("this conversation"),
    limit: 10,
})?;
history.forget(&ids)?;
```

- **Ranking.** Turns are ranked by BM25 over stemmed words. A turn also gains from a match right
  before or after it, and from being said by the one the question asks about.
- **Forgetting is real.** A forgotten turn's words are overwritten in the log and leave the index
  files. Only its ID is kept, so that adding it again does nothing. Copies made by backups or by the
  disk itself are out of reach.
- **The log is the truth.** `turns.jsonl` has a line for each turn, and the index is made again from
  it if the two disagree. One process at a time can have a history open.

On the 470 questions of LongMemEval_S that have an answer, this is how often all the evidence was
among the best turns that fit a budget of tokens:

| 1,000 | 2,000 | 4,000 | 8,000 | 16,000 |
|---|---|---|---|---|
| 80.6% | 87.9% | 93.2% | 96.4% | 97.7% |

The ranking weights were chosen on half of these questions. `examples/longmemeval.rs` measures it.

## Evidence for a pin

Some facts are never announced, only given away in passing. A candidate is such a fact with its
evidence: each turn that supported it, contradicted it, or would have been answered better with it.

`OBSERVE` instructs a small model to read one message. Send it `Candidates::question` and give its
reply to `Candidates::observe`. A `Scorer` then turns a candidate's evidence into a probability that
every conversation needs it. `Weighted` has weights set by hand, and `Repetition` is a baseline that
counts days. Scorers read only evidence, so a new one can be tried on all of it. The weights have not
been tested on real conversations yet: show what they would pin before you let them.

## Not here yet

Search by meaning, and notes made from past conversations in the background.

## Testing

```bash
cargo fmt --check && cargo test --locked
```

The tests run offline.
