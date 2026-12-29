"""Scores a benchmark from its grades, as the benchmark's own report does.

    python3 bench/score.py BENCHMARK QUESTIONS GRADES

QUESTIONS is from `prepare.py`. GRADES is what `judge.py` wrote, or a file of `bench/results/`
(read as it is if its name ends in .gz).

LongMemEval and LoCoMo count the answers judged right. A BEAM question's score is the mean over its
rubric, and an ability's the mean over its questions; a question about the order of events is
scored by Kendall's tau-b between the rubric's order and the answer's lines, brought to 0..1.
"""
import collections, gzip, json, math, sys

LOCOMO = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}


def tau_b(x, y):
    agree = differ = only_x = only_y = 0
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            a, b = x[i] - x[j], y[i] - y[j]
            if a == 0 and b == 0:
                continue
            if a == 0:
                only_x += 1
            elif b == 0:
                only_y += 1
            elif a * b > 0:
                agree += 1
            else:
                differ += 1
    spread = math.sqrt((agree + differ + only_x) * (agree + differ + only_y))
    return (agree - differ) / spread if spread else float("nan")


def ordering(reference, lines, align):
    """Tau-b between the rubric's events and the answer's, where a line the judge matched to no
    event, or to one an earlier line has, stands for itself."""
    used, answered = set(), []
    for line, event in zip(lines, align):
        if isinstance(event, int) and 0 <= event < len(reference) and event not in used:
            answered.append(reference[event])
            used.add(event)
        else:
            answered.append(line)
    both = list(dict.fromkeys(reference + answered))
    rank = lambda order: [{item: n + 1 for n, item in enumerate(order)}.get(item, len(both) + 1) for item in both]
    tau = tau_b(rank(reference), rank(answered))
    return 0.0 if math.isnan(tau) else (tau + 1) / 2


def counted(questions, grades, name):
    by_kind = collections.defaultdict(list)
    for grade in grades:
        by_kind[name(questions[grade["id"]]["kind"])].append(grade["scores"][0])
    for kind, right in sorted(by_kind.items()):
        print(f"{kind:28}{int(sum(right)):6} of {len(right)}")
    right = [score for scores in by_kind.values() for score in scores]
    print(f"{'all':28}{int(sum(right)):6} of {len(right)} = {100 * sum(right) / len(right):.1f}%")


def beam(questions, grades):
    rows = []
    for grade in grades:
        question = questions[grade["id"]]
        rubric = sum(grade["scores"]) / len(grade["scores"]) if grade["scores"] else 0.0
        score = rubric
        if question["kind"] == "event_ordering":
            lines = [line for line in grade["answer"].split("\n") if line.strip()]
            score = ordering(question["rubric"], lines, grade["align"])
        rows.append((question["size"], question["kind"], score, rubric))
    mean = lambda values: sum(values) / len(values)
    kinds = sorted({kind for _, kind, _, _ in rows})
    print(f"{'':6}" + "".join(f"{kind[:10]:>11}" for kind in kinds) + f"{'average':>10}{'by rubric':>11}{'pass rate':>11}{'questions':>11}")
    for size in ("100K", "500K", "1M", "10M"):
        of_size = [row for row in rows if row[0] == size]
        if not of_size:
            continue
        cells = [mean([score for _, kind, score, _ in of_size if kind == k]) for k in kinds]
        rubric = [rubric for _, _, _, rubric in of_size]
        passed = mean([value >= 0.5 for value in rubric])
        print(f"{size:6}" + "".join(f"{cell:11.3f}" for cell in cells) + f"{mean(cells):10.3f}{mean(rubric):11.3f}{100 * passed:10.1f}%{len(of_size):11}")


if __name__ == "__main__":
    benchmark, questions, grades = sys.argv[1:4]
    questions = {q["id"]: q for q in map(json.loads, open(questions))}
    grades = list(map(json.loads, gzip.open(grades, "rt") if grades.endswith(".gz") else open(grades)))
    if benchmark == "beam":
        beam(questions, grades)
    else:
        counted(questions, grades, (lambda kind: LOCOMO[kind]) if benchmark == "locomo" else str)
