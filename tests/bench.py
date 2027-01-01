# Measures noira-neural next to llama.cpp on the same computer: speed, memory, and how good the answers are.
#
#   python3 tests/bench.py build/noira-neural build/compare ./reference MODEL.gguf [--rounds 5] [--cores 1,4] [--other OLDER_NOIRA_NEURAL] [--letters 1000]
#
# The programs take turns, and each number is the middle one of all rounds, because other programs and the heat of the processor change the speed.
# llama.cpp doesn't guess here, so noira-neural doesn't either. `--other` can be a version from before there were guesses.
# `reading` is a question of about 280 tokens, and `writing` the 32 tokens after it. Only Linux has what this needs.
import argparse
import os
import re
import statistics
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
TEXT = open(os.path.join(HERE, "story.txt"), encoding="utf-8").read().strip()

p = argparse.ArgumentParser()
p.add_argument("program")
p.add_argument("compare")
p.add_argument("reference")
p.add_argument("model")
p.add_argument("--rounds", type=int, default=5)
p.add_argument("--cores", default="1,4")
p.add_argument("--other")
p.add_argument("--letters", type=int, help="only use the start of the text, for a model that has nothing to add to all of it")
a = p.parse_args()
TEXT = TEXT[:a.letters]


def run(command, text=""):
    p = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    p.stdin.write(text.encode())
    p.stdin.close()
    last = p.stdout.read().decode(errors="replace").strip().split("\n")[-1]
    _, code, used = os.wait4(p.pid, 0)
    if code:
        raise SystemExit(f"{command[0]} failed: {last}")
    return last, used.ru_maxrss / 1024


def speed(command, text=""):
    last, memory = run(command, text)
    read, wrote = re.search(r"[Rr]ead .*?([\d.]+) a second, wrote .*?([\d.]+)(?: a second|\.$)", last).groups()
    return float(read), float(wrote), memory


with open(a.model, "rb") as f:  # So that the first run doesn't wait for the disk.
    while f.read(1 << 24):
        pass
print(f"{'':28}{'cores':>6}{'reading':>10}{'writing':>10}{'(slowest-fastest)':>20}{'memory':>9}")
for cores in a.cores.split(","):
    only = ["taskset", "-c", "0" if cores == "1" else f"0-{int(cores) - 1}"]
    runs = {"noira-neural": (only + [a.program, "continue", a.model, TEXT, "--most", "32", "--speed", "--no-guesses"], "")}
    if a.other:
        runs["the other noira-neural"] = (only + [a.other] + runs["noira-neural"][0][4:-1], "")
    runs["llama.cpp"] = (only + [a.reference, a.model, cores, "33"], TEXT)
    found = {name: [] for name in runs}
    for _ in range(a.rounds):
        for name, (command, text) in runs.items():
            found[name].append(speed(command, text))
    for name, all_runs in found.items():
        read, wrote, memory = (statistics.median(r[i] for r in all_runs) for i in range(3))
        ends = sorted(r[1] for r in all_runs)
        print(f"{name:28}{cores:>6}{read:>10.1f}{wrote:>10.1f}{f'({ends[0]}-{ends[-1]})':>20}{memory:>6.0f} MB", flush=True)
most = a.cores.split(",")[-1]
print("how much the text surprises the model, where less is better:")
print("  noira-neural", run([a.compare, a.model, os.path.join(HERE, "story.txt")])[0])
print("  llama.cpp   ", run([a.reference, a.model, most, "surprise"], open(os.path.join(HERE, "story.txt"), encoding="utf-8").read())[0])
