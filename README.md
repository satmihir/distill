# Distill

Memory for AI assistants. A new conversation should already know who you are, what you are
working on and what you have decided.

Distill is a Rust library. It runs no model and makes no network requests: the program that uses
it offers the tool to its model and puts the facts in front of each conversation.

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

## Not here yet

Search over past conversations, and notes made from them in the background.

## Testing

```bash
cargo fmt --check && cargo test --locked
```

The tests run offline.
