"""Turns a benchmark's download into the two files the other steps read.

    python3 bench/prepare.py longmemeval longmemeval_s_cleaned.json OUT
    python3 bench/prepare.py locomo locomo10.json OUT
    python3 bench/prepare.py beam FOLDER_OF_PARQUET_FILES OUT      (needs pyarrow)

OUT/NAME.jsonl has one history a line, for `examples/recall.rs`: its turns in the order they were
said and its questions with the turns the benchmark marks as evidence. OUT/NAME-questions.jsonl has
one question a line with what answering and grading need.
"""
import ast, json, os, re, sys


def longmemeval(source, out):
    """One history a question. Evidence is the turns marked has_answer."""
    with open(f"{out}/longmemeval.jsonl", "w") as histories, open(f"{out}/longmemeval-questions.jsonl", "w") as questions:
        for d in json.load(open(source)):
            turns, evidence = [], []
            for s, session in enumerate(d["haystack_sessions"]):
                for n, said in enumerate(session):
                    turns.append({"id": f"{s}.{n}", "session": str(s), "role": said["role"], "text": said["content"], "time": d["haystack_dates"][s]})
                    if said.get("has_answer"):
                        evidence.append(f"{s}.{n}")
            asked = {"id": d["question_id"], "query": d["question"], "evidence": evidence}
            histories.write(json.dumps({"history": d["question_id"], "turns": turns, "questions": [asked]}) + "\n")
            kind = "abstention" if d["question_id"].endswith("_abs") else d["question_type"]
            questions.write(json.dumps({"id": d["question_id"], "history": d["question_id"], "kind": kind, "question": d["question"], "answer": d["answer"], "date": d["question_date"]}) + "\n")


def locomo(source, out):
    """One history a conversation: the first speaker as the user, the second as the assistant.
    A turn's text is "Speaker: text", with an image's caption when the turn shares one."""
    with open(f"{out}/locomo.jsonl", "w") as histories, open(f"{out}/locomo-questions.jsonl", "w") as questions:
        for d in json.load(open(source)):
            talk = d["conversation"]
            sessions = sorted(int(k.split("_")[1]) for k, v in talk.items() if re.fullmatch(r"session_\d+", k) and isinstance(v, list))
            turns = []
            for s in sessions:
                for said in talk[f"session_{s}"]:
                    text = f"{said['speaker']}: {said.get('text', '')}"
                    if said.get("blip_caption"):
                        text += f" [shares an image: {said['blip_caption']}]"
                    role = "user" if said["speaker"] == talk["speaker_a"] else "assistant"
                    turns.append({"id": said["dia_id"], "session": str(s), "role": role, "text": text, "time": talk.get(f"session_{s}_date_time")})
            ids = {turn["id"] for turn in turns}
            asked = []
            for n, q in enumerate(d["qa"]):
                evidence = [e for e in re.findall(r"D\d+:\d+", " ".join(map(str, q.get("evidence", [])))) if e in ids]
                asked.append({"id": f"{d['sample_id']}:{n}", "query": q["question"], "evidence": evidence})
                questions.write(json.dumps({"id": f"{d['sample_id']}:{n}", "history": d["sample_id"], "kind": q["category"], "question": q["question"], "answer": q.get("answer", q.get("adversarial_answer"))}) + "\n")
            histories.write(json.dumps({"history": d["sample_id"], "turns": turns, "questions": asked}) + "\n")


def beam(source, out):
    """One file of histories a size. A 10M conversation is its plans in order, and a message's id
    its place counted over them, which is how the benchmark's evidence numbers them."""
    import pyarrow.parquet as parquet

    def flat(x):
        if x is None:
            return []
        if isinstance(x, dict):
            return [i for v in x.values() for i in flat(v)]
        if isinstance(x, (list, tuple)):
            return [i for v in x for i in flat(v)]
        return [str(x)]

    files = {"100K": ["100K.parquet"], "500K": ["500K.parquet"], "1M": ["1M.parquet"], "10M": ["10M-0.parquet", "10M-1.parquet"]}
    questions = open(f"{out}/beam-questions.jsonl", "w")
    for size, names in files.items():
        with open(f"{out}/beam-{size}.jsonl", "w") as histories:
            for name in names:
                for c in parquet.read_table(os.path.join(source, name)).to_pylist():
                    history = f"{size}-{c['conversation_id']}"
                    chats = [(p["plan_id"], p["chat"]) for p in c["plans"]] if size == "10M" else [("0", c["chat"])]
                    turns, before, time = [], 0, None
                    for plan, chat in chats:
                        count = 0
                        for s, session in enumerate(chat):
                            for m in session:
                                time = m.get("time_anchor") or time
                                turns.append({"id": str(before + int(m["id"])), "session": f"{plan}.{s}", "role": m["role"], "text": m["content"], "time": time})
                                count += 1
                        before += count
                    # A few conversations number two messages alike: the later one gets a mark,
                    # and evidence that names the number means the first.
                    ids = set()
                    for turn in turns:
                        while turn["id"] in ids:
                            turn["id"] += "+"
                        ids.add(turn["id"])
                    asked = []
                    for kind, probes in ast.literal_eval(c["probing_questions"]).items():
                        for n, q in enumerate(probes):
                            evidence = [e for e in flat(q.get("source_chat_ids")) if e in ids]
                            asked.append({"id": f"{history}:{kind}:{n}", "query": q["question"], "evidence": evidence})
                            questions.write(json.dumps({"id": f"{history}:{kind}:{n}", "history": history, "kind": kind, "size": size, "question": q["question"], "rubric": q.get("rubric") or []}) + "\n")
                    histories.write(json.dumps({"history": history, "turns": turns, "questions": asked}) + "\n")


if __name__ == "__main__":
    benchmark, source, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    {"longmemeval": longmemeval, "locomo": locomo, "beam": beam}[benchmark](source, out)
