"""Prints a prompt that a benchmark's own code holds as a text between triple quotes.

    python3 bench/upstream.py FILE NAME

FILE is a Python file downloaded from the benchmark's repository and NAME the variable the text is
given to. The file is read, never run.
"""
import re, sys

source = open(sys.argv[1]).read()
found = re.search(r'^%s\s*=\s*"""(.*?)"""' % re.escape(sys.argv[2]), source, re.M | re.S)
if not found:
    sys.exit(f"{sys.argv[1]} gives no text to {sys.argv[2]}")
sys.stdout.write(found.group(1))
