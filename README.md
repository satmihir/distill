# Distill

**Memory for AI assistants.** Your assistant has talked with you a thousand times, and met you for
the first time in each one. Distill is the part that remembers.

In March:

> **You:** Let's take the catamaran. The other one leans so much my mother won't set foot on it.

In August, in a conversation that has never heard of boats:

> **You:** Which boat did we choose?
>
> **Assistant:** The catamaran. The other one leaned too much for your mother.

August never saw March. It asked, and was handed the one remark that mattered out of everything
you ever said.

## Four kinds of memory

| | What it holds | Think of it as |
|---|---|---|
| [Pinned memory](#pinned-memory) | The few facts that go into every conversation | The note taped to the monitor |
| [History](#history) | Everything that was said, searched by meaning and by words together | The diary that never skipped a day |
| [Evidence for a pin](#evidence-for-a-pin) | Facts given away in passing, weighed before they are pinned | The hunch you have not said out loud yet |
| [Notes](#notes) | What a model gathered, by topic, from past conversations | The notebook, written up once things go quiet |

Distill is a Rust library, and a quiet one. There is no server, no account and no database to
run, and it makes no network requests: the program that uses it offers the tools to its model and
puts the facts in front of each conversation. The one model it can run itself is a small one that
embeds text, which history needs to search by meaning.

## How well it finds things

Finding one remark in a year of talk is the whole job, so that is what we measured. On three
public benchmarks a model answers questions about a long conversation it is not allowed to read.
It gets only what a search of history hands it.

| Benchmark | Shown to the model | Result |
|---|---|---|
| LongMemEval_S, 500 questions | 16,000 tokens | 482 right (96.4%) |
| LoCoMo, 1,540 questions | 4,000 tokens | 1,397 right (90.7%) |
| BEAM, conversations of 1 million tokens | 16,000 tokens, or 1.6% of the conversation | 0.575 to 0.705, by answering prompt |
| BEAM, conversations of 10 million tokens | 16,000 tokens, or 0.16% | 0.529 to 0.658, by answering prompt |

The last row is the hard one. Ten million tokens is roughly *War and Peace* a dozen times over,
and the model is shown one part in 625 of it.

All of this is with a 133 MB embedding model and nothing else: no reranker, and no language model
at work when things are stored or searched. The answers were written by GPT-6.1 Sol and graded by
Claude Opus 5.6 with each benchmark's own judge prompt.

Do not take our word for it. [bench/](bench/README.md) has every number, the models and prompts
behind it, every answer and grade, and the scripts to run it all again.

## Pinned memory

Pinned memory is the note taped to the monitor: a short list of facts that go into every
conversation. The model saves to it with a `remember` tool.

```rust
let pinned = distill::Pinned::new("memory");
let saved = pinned.remember("Prefers Rust for new services.", None, None, now_ms)?;
let context = pinned.context()?; // put this ahead of the user's first message
pinned.undo(&saved.fact.id)?;
```

- **The bar is high.** A monitor has only so much room. All facts together take at most 4,096
  bytes, and one takes at most 400. When the list is full, a new fact has to replace an old one.
- **Facts change.** A new fact can name the one it replaces. Every fact has the date it was saved.
- **You stay in control.** Facts can be listed, edited and removed, and the last save undone.
  Removing a fact also removes the one it replaced.
- **Credentials are refused.** Text with something shaped like a key or token is not saved,
  however sure the model is that you would want it.

`REMEMBER` and `remember_schema` describe the tool to a model, so every program states the same bar.

The facts are kept in one JSON file, `pinned.json`, in the folder you name. One process may write to
a folder at a time, and it must not write from two threads at once.

## History

History is the diary. It holds everything that was said, chats and agent work alike, and gives
back what bears on a question within the room you have for it.

```rust
let embedder = distill::Embedder::open("bge-small-en-v1.5")?;
let mut embed = |texts: &[&str]| embedder.vectors(texts);

let mut history = distill::History::open("history")?;
history.store(&turns, &mut embed)?; // a turn that is there already is skipped
let found = history.search(
    &distill::Search {
        query: "which boat did we choose",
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
conversation has been quiet for 30 minutes, the way minutes get written after the meeting.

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

The tests run offline. `tests/model` is a tiny model with random weights: it understands nothing,
and the tests ask only that its arithmetic comes out right.
