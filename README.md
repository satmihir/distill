<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.svg">
    <img src="docs/logo.svg" alt="Distill's logo: a lowercase d that is also a flask, with a drop falling from its neck" width="160">
  </picture>
</p>

# Distill

**Memory for AI assistants.**

Every new chat with an AI assistant starts the same way: it has no idea who you are. So you
explain your project again, say again that you prefer Rust, and paste in again what you decided
last week. Distill is a Rust library that gives an assistant a memory, so that you say things once.

Without memory:

> **You:** What did I get my dad for his birthday last year?
>
> **Assistant:** I don't have any record of that. Could you tell me more?

With Distill:

> **You:** What did I get my dad for his birthday last year?
>
> **Assistant:** A pizza oven, in March. In June you told me he had used it twice, so maybe not
> another appliance.

Distill kept both conversations. A year later it found the two messages that answer the question,
and gave them to the assistant.

## What it remembers

| | What it is | For example |
|---|---|---|
| [Pinned memory](#pinned-memory) | A short list of facts the assistant sees in every conversation | "Prefers Rust for new services." |
| [History](#history) | Everything that was ever said, which the assistant can search | "What did I get my dad last year?" finds the message from March |
| [Evidence for a pin](#evidence-for-a-pin) | Things you never said outright but keep showing | You ordered the lentils five times, so you may be a vegetarian |
| [Notes](#notes) | Short summaries by topic, written by a model after a conversation ends | "Hobbies: sailing, baking bread." |

There is no server to run, no account and no database. Distill is a library that keeps a few
files in a folder and makes no network requests. Your program gives its model the tools to save
and search, and puts what Distill finds in front of each conversation. The one model Distill can
run itself is a small one that embeds text, which history needs to search by meaning.

## How well it finds things

We tested it on three public benchmarks. Each one works like an exam on a very long
conversation: a model is asked questions about it, but may read only the few pages that Distill's
search picks out.

| Benchmark | Shown to the model | Result |
|---|---|---|
| LongMemEval_S, 500 questions | 16,000 tokens | 482 right (96.4%) |
| LoCoMo, 1,540 questions | 4,000 tokens | 1,397 right (90.7%) |
| BEAM, conversations of 1 million tokens | 16,000 tokens, 1.6% of the conversation | 0.575 to 0.705 out of 1, by answering prompt |
| BEAM, conversations of 10 million tokens | 16,000 tokens, 0.16% of the conversation | 0.529 to 0.658 out of 1, by answering prompt |

To give a sense of the last row: a conversation of ten million tokens is about as long as twelve
copies of *War and Peace*, and the model gets to read about 25 pages of it.

All of this is with a 133 MB embedding model and nothing else: no reranker, and no language model
at work when things are stored or searched. The answers were written by GPT-6.1 Sol and graded by
Claude Opus 5.6 with each benchmark's own judge prompt.

You can check all of it: [bench/](bench/README.md) has every number, the models and prompts
behind it, every answer and grade, and the scripts to run it all again.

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

History holds everything that was said, chats and agent work alike, and gives back what bears on a
question within the room you have for it.

```rust
let embedder = distill::Embedder::open("bge-small-en-v1.5")?;
let mut embed = |texts: &[&str]| embedder.vectors(texts);

let mut history = distill::History::open("history")?;
history.store(&turns, &mut embed)?; // a turn that is there already is skipped
let found = history.search(
    &distill::Search {
        query: "what did I get my dad for his birthday",
        since_ms: None,
        until_ms: None,
        except: Some("this conversation"),
        hits: 20,
        room: 4_000, // tokens, of the text that comes back
    },
    &mut embed,
    None, // or a model that scores texts against the query
)?;
history.forget(&ids)?;
```

- **A turn has parts.** What was said, what the assistant thought, a tool call and its output are
  parts of one turn, each with its form. A chat message is one part: `Turn::said`. Thoughts and tool
  output are searched too, and count for less than what was said.
- **Ranking** joins nearness in meaning with BM25 over stemmed words, passage by passage, so a long
  turn is found by the part of it that answers. Exact names, paths and numbers from the question
  count for more. A turn gains from a match right beside it, and in a chat what the user said counts
  for more than a long reply.
- **What comes back fits the room.** A turn is shown whole if it fits, and otherwise as the piece of
  it that matched. For agent work a hit brings the prompt that opened its exchange, the assistant's
  last answer in it and the next prompt, as `near`, so that a tool output is read with what it was
  for.
- **Embedding is yours to run.** `store` and `search` take a function that embeds texts into 384
  numbers; `Embedder::vectors` is one. `History::prepare` embeds without a History, so a program can
  keep searching meanwhile, and `keep` adds what was prepared.
- **Forgetting is real.** Not hidden, not marked as deleted: the file is written again without a
  forgotten turn's words and vectors. Only its ID is kept, so that storing it again does nothing.
  Copies made by backups or by the disk itself are out of reach.
- **One file.** `memory.log` holds the turns and their vectors, and is read into memory when the
  history is opened: about 2 KB a passage. One process at a time can have a history open.

### The embedding model

- **The model** is a BERT in a folder with its `config.json`, `tokenizer.json` and
  `model.safetensors`. It was tried with
  [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5), which is 133 MB and reads
  English. Distill runs it itself, on one processor core, and needs AVX2 and FMA on x86-64.
- **Time.** On a Core i9-13900 a sentence takes 10 to 20 ms and a long passage up to 0.4 seconds, so
  storing takes far longer than searching. Any other model that gives 384 numbers a text will do,
  such as the same one on a graphics card.

## Evidence for a pin

Some facts are never announced, only given away in passing. Nobody says "for the record, I am a
vegetarian". They just keep ordering the lentils. A candidate is such a fact with its evidence: each
turn that supported it, contradicted it, or would have been answered better with it.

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
while let Some(reading) = notes.next(&history, now_ms, day, &mut embed)? {
    let reply = ask(distill::READ, &reading.question)?; // your model, without tools
    notes.apply(&reading, &reply, &history)?;
}
let topics = notes.topics();
let found = notes.search(&search, &mut embed)?;
```

- **What the code makes sure of.** A note rests on at least one turn of the user, so a reply alone
  never becomes one. Text with something shaped like a key or token is not kept. The rest, such as
  leaving out what the user pasted, is up to the model and its instructions.
- **Only what was said is read.** Thoughts, tool calls and their output are left out, and so are
  turns of tools and of the system.
- **Notes change.** A note can replace others, to correct them or to say them in one sentence. A turn
  that says a note again is added to it.
- **Forgetting reaches notes.** Call `Notes::forget` after `History::forget`. Every note worded after
  a forgotten turn goes, a note it had replaced returns, and other turns it rested on are read
  again. What a model was shown while something in it was forgotten is not kept.
- **A wrong note** is taken out with `remove`, and what was said stays.
- **Search** is that of history, over the notes that hold. It embeds the notes it has not seen, 10
  to 20 ms each.
- **The file** `notes.json` is the truth, and `search` beside it is made from it. To have everything
  read anew, delete the folder.

How good the notes are depends on the model, and has not been measured yet.

## Testing

```bash
cargo fmt --check && cargo test --locked
```

The tests run offline. `tests/model` is a tiny model with random weights.
