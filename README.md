# Distill

Memory for AI assistants. A new conversation should already know who you are, what you are
working on and what you have decided.

Distill is a Rust library. It makes no network requests: the program that uses it offers the tools
to its model and puts the facts in front of each conversation. The one model it can run itself is a
small one that embeds text, so that history can be searched by meaning.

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

History holds everything that was said, to be searched by its words and, with an embedding model, by
its meaning.

```rust
let mut history = distill::History::open("history")?;
history.add(&turns)?; // a turn that is there already is skipped
let found = history.search(&distill::Search {
    query: "which boat did we choose",
    meaning: None,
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
  files, and its vector is overwritten too. Only its ID is kept, so that adding it again does
  nothing. Copies made by backups or by the disk itself are out of reach.
- **The log is the truth.** `turns.jsonl` has a line for each turn, and the index is made again from
  it if the two disagree. One process at a time can have a history open.

### By meaning

```rust
let embedder = distill::Embedder::open("bge-small-en-v1.5")?;
for turn in history.unembedded(&embedder, 100)? {
    history.embed(&turn.id, &embedder.vector(&turn.text))?;
}
let meaning = embedder.vector("We went with the smaller boat");
let search = distill::Search { meaning: Some(&meaning), ..search };
```

- **The model** is a BERT in a folder with its `config.json`, `tokenizer.json` and
  `model.safetensors`. It was tried with
  [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5), which is 133 MB and reads
  English. Distill runs it itself, on one processor core, and needs AVX2 and FMA on x86-64.
- **Time.** On a Core i9-13900 a sentence takes 10 to 20 ms and a long message up to 0.4 seconds.
  Embed in the background, and hold no lock on the history while you do.
- **Ranking** then goes by nearness first and words second.
- **What to search for.** The model is small, and a question is seldom near the remark that answers
  it. Search for what somebody might have said instead: not "What are my favorite bands?" but "I got
  tickets to see them live".
- **Vectors** take 1.5 KB a turn, in the file `vectors` and in memory. Every search compares all of
  them, which takes well under a millisecond for 6,000 turns. Opening the history with another model
  makes them again.

### How well it finds things

On the 470 questions of LongMemEval_S that have an answer, this is how often all the evidence was
among the best turns that fit a budget of tokens:

| | 1,000 | 2,000 | 4,000 | 8,000 | 16,000 |
|---|---|---|---|---|---|
| Words | 80.6% | 87.9% | 93.2% | 96.4% | 97.7% |
| Words and meaning | 87.0% | 94.0% | 97.2% | 98.9% | 100.0% |

The weights for words were chosen on half of these questions, and those for meaning on all of them.
Chosen on one half and measured on the other, the average came out 0.3 points lower.
`examples/longmemeval.rs` measures both.

## Evidence for a pin

Some facts are never announced, only given away in passing. A candidate is such a fact with its
evidence: each turn that supported it, contradicted it, or would have been answered better with it.

`OBSERVE` instructs a small model to read one message. Send it `Candidates::question` and give its
reply to `Candidates::observe`. A `Scorer` then turns a candidate's evidence into a probability that
every conversation needs it. `Weighted` has weights set by hand, and `Repetition` is a baseline that
counts days. Scorers read only evidence, so a new one can be tried on all of it. The weights have not
been tested on real conversations yet: show what they would pin before you let them.

## Notes

Search finds what one or two turns say. "What are my hobbies?" is spread over many conversations, so
notes gather it: short sentences by topic, each with the turns it rests on. A model writes them once a
conversation has been quiet for 30 minutes.

```rust
let mut notes = distill::Notes::open("notes")?;
while let Some(reading) = notes.next(&history, now_ms, day)? {
    let reply = ask(distill::READ, &reading.question)?; // your model, without tools
    notes.apply(&reading, &reply, &history)?;
}
let topics = notes.topics();
let found = notes.search(&search)?;
```

- **What the code makes sure of.** A note rests on at least one turn of the user, so a reply alone
  never becomes one. Text with something shaped like a key or token is not kept. The rest, such as
  leaving out what the user pasted, is up to the model and its instructions.
- **Notes change.** A note can replace others, to correct them or to say them in one sentence. A turn
  that says a note again is added to it.
- **Forgetting reaches notes.** Call `Notes::forget` after `History::forget`. Every note worded after
  a forgotten turn goes, a note it had replaced returns, and other turns it rested on are read
  again. What a model was shown while something in it was forgotten is not kept.
- **A wrong note** is taken out with `remove`, and what was said stays.
- **By meaning.** `Notes::embed` makes the vectors that notes lack, 10 to 20 ms each.
- **The file** `notes.json` is the truth, and `search` beside it is made from it. To have everything
  read anew, delete the folder.

How good the notes are depends on the model, and has not been measured yet.

## Testing

```bash
cargo fmt --check && cargo test --locked
```

The tests run offline. `tests/model` is a tiny model with random weights.
