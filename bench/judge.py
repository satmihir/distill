"""Has a model grade the answers, with each benchmark's own instructions to its judge.

    python3 bench/judge.py BENCHMARK QUESTIONS ANSWERS GRADES WORKERS JUDGE_PROMPT COMMAND...

QUESTIONS is from `prepare.py` and ANSWERS the folder `ask.py` filled. COMMAND reads one prompt on
its standard input and prints the judge's reply. JUDGE_PROMPT is, for

    longmemeval   bench/prompts/longmemeval-judge.json
    locomo        the text of ACCURACY_PROMPT in mem0's evaluation/metrics/llm_judge.py
    beam          the text of unified_llm_judge_base_prompt in BEAM's src/prompts.py

GRADES gets one line a question, {"id", "answer", "scores"}: one score for LongMemEval and LoCoMo
(1 right, 0 wrong) and one for each line of a BEAM rubric (1, 0.5 or 0). A BEAM question about the
order of events also gets "align": for each line of the answer the rubric line that tells of the
same event, or -1. A question already in GRADES is not graded again.
"""
import json, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

ALIGN = """Below are the reference events of a question, numbered from 0, and the lines of an answer, in order. For each line of the answer give the number of the reference event that describes the same event or fact, or -1 if none does. Go through the lines in order; for each line take the first matching reference event that no earlier line was given. Each number may appear at most once.

REFERENCE EVENTS:
<events>

LINES OF THE ANSWER:
<lines>

Return only a JSON list with one number for each line of the answer, in order."""

benchmark, questions, answers, grades, workers, judge = sys.argv[1:7]
command = sys.argv[7:]
judge = open(judge).read()


def reply(prompt):
    done = subprocess.run(command, input=prompt, capture_output=True, text=True)
    if done.returncode != 0:
        raise ValueError(done.stderr.strip()[-300:])
    return done.stdout.strip()


def longmemeval(question, answer):
    said = reply(json.loads(judge)[question["kind"]].format(question["question"], question["answer"], answer)).lower()
    if not said.startswith(("yes", "no")):
        raise ValueError(f"neither yes nor no: {said[:80]}")
    return {"scores": [float(said.startswith("yes"))]}


def locomo(question, answer):
    said = reply(judge.format(question=question["question"], gold_answer=question["answer"], generated_answer=answer))
    labels = re.findall(r"CORRECT|WRONG", said)
    if not labels:
        raise ValueError(f"no label: {said[:80]}")
    return {"scores": [float(labels[-1] == "CORRECT")]}


def beam(question, answer):
    scores = []
    for line in question["rubric"]:
        said = reply(judge.replace("<rubric_item>", line).replace("<llm_response>", answer))
        score = re.search(r'"score"\s*:\s*\[?\s*([0-9.]+)', said)
        if not score or float(score.group(1)) not in (0.0, 0.5, 1.0):
            raise ValueError(f"no score: {said[:80]}")
        scores.append(float(score.group(1)))
    grade = {"scores": scores}
    if question["kind"] == "event_ordering":
        lines = [line for line in answer.split("\n") if line.strip()]
        events = "\n".join(f"{n}. {event}" for n, event in enumerate(question["rubric"]))
        said = reply(ALIGN.replace("<events>", events).replace("<lines>", "\n".join(lines)))
        align = json.loads(re.search(r"\[.*\]", said, re.S).group(0))
        if len(align) != len(lines):
            raise ValueError("the judge matched another number of lines than the answer has")
        grade["align"] = align
    return grade


def grade(question):
    """A line for GRADES, or None if there is no answer or the judge's reply could not be read."""
    path = os.path.join(answers, question["id"].replace(":", "_") + ".txt")
    if not os.path.exists(path):
        return None
    answer = open(path).read()
    try:
        return {"id": question["id"], "answer": answer, **{"longmemeval": longmemeval, "locomo": locomo, "beam": beam}[benchmark](question, answer)}
    except (ValueError, AttributeError) as error:
        print(question["id"], "not graded:", error, flush=True)
        return None


graded = {json.loads(line)["id"] for line in open(grades)} if os.path.exists(grades) else set()
todo = [q for q in map(json.loads, open(questions)) if q["id"] not in graded]
with ThreadPoolExecutor(int(workers)) as pool, open(grades, "a") as out:
    for line in pool.map(grade, todo):
        if line:
            out.write(json.dumps(line) + "\n")
            out.flush()
            graded.add(line["id"])
print(len(graded), "graded")
