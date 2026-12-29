"""Writes the prompt that asks a model each question, with what the search showed as its context.

    python3 bench/prompts.py BENCHMARK HISTORIES QUESTIONS PICKS ROOM TEMPLATE OUT

BENCHMARK is longmemeval, locomo or beam; HISTORIES and QUESTIONS are from `prepare.py`, PICKS from
`examples/recall.rs` and ROOM one of the rooms it was run with. PICKS may be "-" to give the model
the whole history. TEMPLATE is a text with <context> and <question> in it (and <date>, where the
benchmark dates its questions). OUT gets one file a question.

The context is the turns that were shown, in the order they were said, each benchmark's in the form
its own prompt expects.
"""
import json, os, sys

HEAD = "Messages from the user's earlier conversations with the assistant, in the order they were said. [n] is a message's place in the whole conversation.\n"


def sessions(turns, shown):
    """The shown turns by session, in order: (session, time, [(place, turn, text)])."""
    grouped = []
    for place, turn in enumerate(turns):
        if shown is not None and turn["id"] not in shown:
            continue
        if not grouped or grouped[-1][0] != turn["session"]:
            grouped.append((turn["session"], turn.get("time"), []))
        text = shown[turn["id"]] if shown is not None and shown[turn["id"]] else turn["text"]
        grouped[-1][2].append((place, turn, text))
    return grouped


def beam(turns, shown):
    out = HEAD
    for session, time, said in sessions(turns, shown):
        out += f"\n### Session {session}" + (f" ({time})" if time else "") + "\n"
        for place, turn, text in said:
            out += f"[{place}] {turn['role'].capitalize()}: {text}\n\n"
    return out


def locomo(turns, shown):
    out = ""
    for session, time, said in sessions(turns, shown):
        out += f"\n### Session {session} ({time})\n"
        for _, _, text in said:
            out += text + "\n"
    return out


def longmemeval(turns, shown):
    """Sessions by their date, each as the JSON list the benchmark's prompt shows."""
    out = ""
    by_date = sorted(sessions(turns, shown), key=lambda session: session[1])
    for n, (_, time, said) in enumerate(by_date, 1):
        content = json.dumps([{"role": turn["role"], "content": text} for _, turn, text in said])
        out += f"\n### Session {n}:\nSession Date: {time}\nSession Content:\n\n{content}\n"
    return out


if __name__ == "__main__":
    benchmark, histories, questions, picks, room, template, out = sys.argv[1:8]
    context = {"longmemeval": longmemeval, "locomo": locomo, "beam": beam}[benchmark]
    template = open(template).read()
    os.makedirs(out, exist_ok=True)
    asked = {}
    for line in open(questions):
        question = json.loads(line)
        # LoCoMo's fifth category is adversarial questions, which evaluations of memory leave out.
        if not (benchmark == "locomo" and question["kind"] == 5):
            asked[question["id"]] = question
    shown = {}
    if picks != "-":
        for line in open(picks):
            pick = json.loads(line)
            shown[pick["id"]] = dict(pick["rooms"][room]["picked"])
    written = 0
    for line in open(histories):
        history = json.loads(line)
        for q in history["questions"]:
            if q["id"] not in asked or (picks != "-" and q["id"] not in shown):
                continue
            question = asked[q["id"]]
            text = context(history["turns"], None if picks == "-" else shown[q["id"]])
            prompt = template.replace("<context>", text).replace("<date>", str(question.get("date", ""))).replace("<question>", question["question"])
            with open(os.path.join(out, q["id"].replace(":", "_") + ".txt"), "w") as file:
                file.write(prompt)
            written += 1
    print(written, "prompts")
