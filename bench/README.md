# Benchmarks

Three public benchmarks of long-term memory, run on Distill's history in December 2026. This page
has every number we measured, how each was made, and the scripts to make them again.

Each benchmark is measured in two steps:

1. **Search.** Every conversation is kept in a memory of its own and each question is searched
   for, as it is asked, within a room of tokens. The count is the questions for which every turn
   the benchmark marks as evidence was shown.
2. **Answers.** A model answers each question from what the search showed and nothing else, and a
   second model grades the answer with the benchmark's own instructions to its judge.

## How the numbers were made

| | |
|---|---|
| Search | Distill's history as it is in `src/history`, no limit on hits, the room given with each result |
| Embedding model | [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5), 133 MB |
| Reranker or reading model | none |
| Answering model | GPT-6.1 Sol (`gpt-6.1-sol`), high reasoning effort, one reply, no tools |
| Judge | Claude Opus 5.6, high effort, with each benchmark's own judge prompt |
| When | 26 to 28 December 2026 |

Three things differ from what the scripts below do, and are worth knowing before comparing a rerun
with these numbers:

- **The embedding model was served from a graphics card**, to save time. `examples/recall.rs` runs
  the same model on processors. On LoCoMo that gives the same counts to within two questions
  (1,507, 1,637 and 1,760, against 1,508, 1,637 and 1,760 below) and on BEAM's 100K conversations
  the same counts exactly. On processors LongMemEval and the larger BEAM sizes take hours.
- **The judges read answers in batches.** Each grader was given 75 to 300 shuffled answers and the
  benchmark's judge prompt, and wrote a score for each. `judge.py` asks once for each answer, or
  each line of a rubric, which is how the benchmarks' own code does it.
- **The answering model was reached through [re:agent](https://github.com/satmihir/re-agent)**
  (`reagent run`). `ask.py` takes any command that reads a prompt and prints a reply.

A grader's reading is good to about three answers in five hundred, so small differences mean
nothing. Other libraries publish figures for these benchmarks, each with its own answering model,
prompt and judge. Ours are not comparable with theirs, and we draw no comparison here.

## Results

### LongMemEval

[LongMemEval_S](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned), cleaned: 500
questions, each with a history of about 490 turns.

Search, of the 479 questions that mark evidence:

| Room, in tokens | 1,000 | 4,000 | 16,000 |
|---|---|---|---|
| Every evidence turn shown whole | 418 | 467 | 479 |

Answers from 16,000 tokens, with the benchmark's answering prompt and judge prompts:

| Kind of question | Right | Of |
|---|---|---|
| Single session, said by the user | 64 | 64 |
| Single session, said by the assistant | 56 | 56 |
| Single session, a preference | 29 | 30 |
| Knowledge update | 72 | 72 |
| Multi-session | 115 | 121 |
| Temporal reasoning | 122 | 127 |
| Abstention | 24 | 30 |
| **All** | **482** | **500 (96.4%)** |

### LoCoMo

[LoCoMo](https://github.com/snap-research/locomo): 10 conversations between two people, 1,986
questions. The first speaker is kept as the user and the second as the assistant.

Search, of the 1,981 questions that mark evidence:

| Room, in tokens | 1,000 | 2,000 | 4,000 |
|---|---|---|---|
| Every evidence turn shown | 1,508 | 1,637 | 1,760 |
| The same with both speakers kept as users | 1,506 | 1,637 | 1,761 |

Answers from 4,000 tokens, for the 1,540 questions of categories 1 to 4. The fifth category, the
adversarial questions, is left out, as evaluations of memory do. The answering prompt is the
benchmark's short-answer wording with a line on dates (`prompts/locomo.txt`), and the judge prompt
is the one from Mem0's evaluation, which is lenient by design.

| Category | Right | Of |
|---|---|---|
| Single-hop | 789 | 841 |
| Multi-hop | 258 | 282 |
| Temporal | 282 | 321 |
| Open-domain | 68 | 96 |
| **All** | **1,397** | **1,540 (90.7%)** |

For a sample of 301 of these questions the model was also given the whole conversation, about
23,000 tokens: it got 272 right, and 266 from the 4,000 tokens that the search showed.

### BEAM

[BEAM](https://huggingface.co/datasets/Mohammadta/BEAM): 100 conversations of 100 thousand to 10
million tokens, 20 questions each, on ten abilities.

Search, of the questions that mark evidence. Summaries and questions about the order of events mark
many turns across a conversation, and are seldom shown all of them.

| Size | Questions | 4,000 tokens | 16,000 tokens |
|---|---|---|---|
| 100K | 355 | 229 | 283 |
| 500K | 629 | 395 | 444 |
| 1M | 625 | 311 | 386 |
| 10M | 176 | 62 | 83 |

Answers from 16,000 tokens, graded with the benchmark's judge prompt. The score is the benchmark's:
the average over the ten abilities, where a question's score is the mean over its rubric and a
question about the order of events is scored by Kendall's tau-b. The search results are the same
in every column; only the answering prompt changes.

| Size | Questions | The benchmark's prompt | Mem0's prompt | Ours |
|---|---|---|---|---|
| 100K | 400 | 0.601 | | |
| 500K | 700 | 0.573 | | |
| 1M | 700 | 0.575 | 0.670 | 0.705 |
| 10M | 200 | 0.529 | 0.621 | 0.658 |

- **The benchmark's prompt** is `answer_generation_for_rag` from BEAM's own code. It asks for a
  bare answer.
- **Mem0's prompt** is the answering prompt of
  [Mem0's published BEAM run](https://github.com/mem0ai/memory-benchmarks), word for word.
- **Ours** is `prompts/showing-work.txt`. It was written after seeing the first column and knowing
  the ten abilities, so it is fitted to this benchmark. It points out contradictions too readily,
  which costs it on plain questions of fact.

The prompt alone moves the score by 0.13, more than anything we changed in the search. Treat a
score on this benchmark as a measure of the prompt as much as of the memory.

By ability, at 1M (700 questions) and 10M (200 questions):

| Ability | 1M benchmark's | 1M Mem0's | 1M ours | 10M benchmark's | 10M Mem0's | 10M ours |
|---|---|---|---|---|---|---|
| Abstention | 0.529 | 0.643 | 0.714 | 0.425 | 0.475 | 0.625 |
| Contradiction resolution | 0.202 | 0.420 | 0.834 | 0.212 | 0.400 | 0.725 |
| Event ordering | 0.558 | 0.636 | 0.555 | 0.592 | 0.548 | 0.545 |
| Information extraction | 0.717 | 0.647 | 0.666 | 0.725 | 0.675 | 0.675 |
| Instruction following | 0.742 | 0.850 | 0.796 | 0.637 | 0.875 | 0.812 |
| Knowledge update | 0.736 | 0.679 | 0.736 | 0.825 | 0.762 | 0.787 |
| Multi-session reasoning | 0.530 | 0.665 | 0.636 | 0.282 | 0.302 | 0.358 |
| Preference following | 0.789 | 0.832 | 0.824 | 0.700 | 0.800 | 0.738 |
| Summarization | 0.625 | 0.698 | 0.638 | 0.538 | 0.656 | 0.601 |
| Temporal reasoning | 0.324 | 0.635 | 0.654 | 0.350 | 0.713 | 0.713 |
| **Average** | **0.575** | **0.670** | **0.705** | **0.529** | **0.621** | **0.658** |
| Mean over questions, order by rubric | 0.580 | 0.680 | 0.713 | 0.531 | 0.629 | 0.661 |
| Questions scoring at least 0.5 | 65.1% | 75.3% | 79.3% | 59.5% | 68.0% | 75.0% |

With the benchmark's prompt, at 100K and 500K:

| Ability | 100K | 500K |
|---|---|---|
| Abstention | 0.512 | 0.543 |
| Contradiction resolution | 0.200 | 0.207 |
| Event ordering | 0.519 | 0.450 |
| Information extraction | 0.814 | 0.824 |
| Instruction following | 0.713 | 0.652 |
| Knowledge update | 0.725 | 0.604 |
| Multi-session reasoning | 0.601 | 0.473 |
| Preference following | 0.863 | 0.802 |
| Summarization | 0.601 | 0.698 |
| Temporal reasoning | 0.463 | 0.481 |
| **Average** | **0.601** | **0.573** |

## Every answer and grade

`results/` has one file for each run, a question a line: its ID, the answer the model gave and the
scores the judge gave (for BEAM one for each line of the rubric, and for a question about the order
of events also which rubric line each line of the answer was matched to). `score.py` turns a file
into the tables above:

```bash
python3 bench/score.py beam bench/data/beam-questions.jsonl bench/results/beam-mem0-prompt.jsonl.gz
```

| File | Run |
|---|---|
| `longmemeval.jsonl.gz` | LongMemEval, 500 answers |
| `locomo.jsonl.gz` | LoCoMo from 4,000 tokens, 1,540 answers |
| `locomo-whole-conversation.jsonl.gz` | LoCoMo from the whole conversation, the sample of 301 |
| `beam-official-prompt.jsonl.gz` | BEAM with the benchmark's prompt, 2,000 answers |
| `beam-mem0-prompt.jsonl.gz` | BEAM 1M and 10M with Mem0's prompt, 900 answers |
| `beam-showing-work-prompt.jsonl.gz` | BEAM 1M and 10M with our prompt, 900 answers |

## Run it yourself

You need Rust, Python 3 with `pyarrow` (for BEAM's files only), the embedding model in a folder,
and a command that asks a model: any program that reads a prompt on its standard input and prints
the reply. Run everything from the repository's root.

```bash
# The benchmarks and their own prompts, about 1.5 GB, into bench/data.
bench/fetch.sh

# One file of histories and one of questions for each benchmark.
python3 bench/prepare.py longmemeval bench/data/longmemeval_s_cleaned.json bench/data
python3 bench/prepare.py locomo bench/data/locomo10.json bench/data
python3 bench/prepare.py beam bench/data/beam bench/data

# Search: what is shown for each question in each room. It prints the evidence counts.
cargo run --release --example recall -- bench/data/locomo.jsonl bge-small-en-v1.5 \
    bench/data/locomo-picks.jsonl 1000,2000,4000

# Answers: a prompt for each question, then your model's reply to each.
python3 bench/prompts.py locomo bench/data/locomo.jsonl bench/data/locomo-questions.jsonl \
    bench/data/locomo-picks.jsonl 4000 bench/prompts/locomo.txt bench/data/locomo-prompts
python3 bench/ask.py bench/data/locomo-prompts bench/data/locomo-answers 4 YOUR COMMAND

# Grades and the score.
python3 bench/judge.py locomo bench/data/locomo-questions.jsonl bench/data/locomo-answers \
    bench/data/locomo-grades.jsonl 4 bench/data/locomo-judge.txt YOUR COMMAND
python3 bench/score.py locomo bench/data/locomo-questions.jsonl bench/data/locomo-grades.jsonl
```

The other two go the same way, with these in place of LoCoMo's:

| | Histories | Rooms | Answering prompt | Judge prompt |
|---|---|---|---|---|
| LongMemEval | `longmemeval.jsonl` | 16000 | `bench/prompts/longmemeval.txt` | `bench/prompts/longmemeval-judge.json` |
| BEAM | `beam-100K.jsonl`, `beam-500K.jsonl`, `beam-1M.jsonl`, `beam-10M.jsonl` | 16000 | `bench/data/beam-official.txt`, `bench/data/beam-mem0.txt` or `bench/prompts/showing-work.txt` | `bench/data/beam-judge.txt` |

BEAM has one file of histories for each size and one file of questions for all of them, so run
`recall` and `prompts.py` once for each size, into the same folder of prompts.

On a desktop processor LoCoMo takes under a minute to search and BEAM's 100K conversations five
minutes. LongMemEval and BEAM at 500K and up take hours, nearly all of it embedding: LongMemEval
has 500 histories of about 490 turns, and BEAM's 10M conversations about 20,000 turns each.

The files in `results/` quote the benchmarks' conversations in the answers, and those stay under
the benchmarks' own licenses.

## Where the prompts come from

- `prompts/showing-work.txt` and `prompts/locomo.txt` are ours. The second is the short-answer
  wording of LoCoMo's own evaluation with a line on dates added.
- `prompts/longmemeval.txt` and `prompts/longmemeval-judge.json` are the answering and judge
  prompts of [LongMemEval](https://github.com/xiaowu0162/LongMemEval) (MIT license).
- BEAM's answering and judge prompts, Mem0's answering prompt for BEAM and Mem0's judge prompt for
  LoCoMo are not kept here. `fetch.sh` downloads them from their repositories at fixed commits.
