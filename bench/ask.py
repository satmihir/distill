"""Asks a model every prompt in a folder.

    python3 bench/ask.py PROMPTS ANSWERS WORKERS COMMAND...

COMMAND is a program that reads one prompt on its standard input and prints the model's reply. Each
reply is kept in ANSWERS under the prompt's name, so a second run asks only what is still missing.
"""
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

prompts, answers, workers, command = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:]
os.makedirs(answers, exist_ok=True)


def ask(name):
    """Says whether the prompt has an answer now."""
    kept = os.path.join(answers, name)
    if os.path.exists(kept):
        return True
    done = subprocess.run(command, stdin=open(os.path.join(prompts, name)), capture_output=True, text=True)
    if done.returncode != 0 or not done.stdout.strip():
        print(name, "failed:", done.stderr.strip()[-300:], flush=True)
        return False
    with open(kept, "w") as file:
        file.write(done.stdout.strip())
    return True


with ThreadPoolExecutor(workers) as pool:
    answered = list(pool.map(ask, sorted(os.listdir(prompts))))
print(sum(answered), "of", len(answered), "answered")
