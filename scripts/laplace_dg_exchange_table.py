# Table of the old-np*.log and new-np*.log files in the current directory,
# written by laplace_dg_exchange_{alex,jupiter}.sbatch: old time, new time and
# their ratio. Exit status 1 if |A src| of the two versions differs.

import glob, re, sys

def read(name):
    result = {}
    for line in open(name):
        m = re.match(r"  (.+?)\s+median\s+(\S+) ms", line)
        if m:
            result[m.group(1)] = float(m.group(2))
        m = re.search(r"\|A src\| (\S+)", line)
        if m:
            result["norm"] = float(m.group(1))
        m = re.search(r"cells=.* dofs=(\d+)", line)
        if m:
            result["dofs"] = int(m.group(1))
    return result

def key(name):
    m = re.match(r"old-np(\d+)-p(\d+)-(.+)\.log", name)
    return int(m.group(1)), int(m.group(2)), float(m.group(3))

columns = ["vmult", "vmult_abstracted", "exchange only", "compute only"]
print(f"{'GPUs':>4} {'p':>2} {'DoFs':>11} " + " ".join(f"{c:>28}" for c in columns) + "   |A src|")
bad = compared = 0
for name in sorted(glob.glob("old-*.log"), key=key):
    old = read(name)
    try:
        new = read("new" + name[3:])
    except FileNotFoundError:
        continue
    if "norm" not in old or "norm" not in new:
        continue
    cells = []
    for c in columns:
        if c in old and c in new:
            cells.append(f"{old[c]:9.4f} {new[c]:9.4f} {old[c] / new[c]:7.2f}x")
        else:
            cells.append(" " * 28)
    difference = abs(old["norm"] - new["norm"]) / old["norm"]
    compared += 1
    bad += difference > 1e-11
    ranks, degree, _ = key(name)
    print(f"{ranks:4d} {degree:2d} {old['dofs']:11d} " + " ".join(f"{c:>28}" for c in cells) +
          f"   {'OK' if difference <= 1e-11 else 'DIFFERS'} {difference:.1e}")
print(f"compared: {compared}, |A src| differs: {bad}")
sys.exit(bad > 0 or compared == 0)
