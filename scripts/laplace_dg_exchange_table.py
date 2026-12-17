# Tables of the <version>-np*.log files in the current directory, written by
# laplace_dg_exchange_{alex,jupiter,lumi}.sbatch: median times in ms, and the
# time of the first version divided by that of each other one. Exit status 1 if
# |A src| of a version differs from the first one.
#
#   python3 laplace_dg_exchange_table.py [version ...]    default: old new

import glob, re, sys

versions = sys.argv[1:] or ["old", "new"]
first = versions[0]

def read(name):
    result = {}
    try:
        lines = open(name).readlines()
    except FileNotFoundError:
        return result
    for line in lines:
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

def key(run):
    m = re.match(r"np(\d+)-p(\d+)-(.+)", run)
    return int(m.group(1)), int(m.group(2)), float(m.group(3))

runs = sorted((name[len(first) + 1:-4] for name in glob.glob(first + "-np*.log")), key=key)
data = {run: {v: read(f"{v}-{run}.log") for v in versions} for run in runs}

for quantity in ["exchange only", "vmult", "vmult_abstracted", "compute only"]:
    print(f"\n{quantity}")
    print(f"{'GPUs':>4} {'p':>2} {'DoFs':>11} " + "".join(f"{v:>10}" for v in versions) + "  " +
          "".join(f"{first + '/' + v:>14}" for v in versions[1:]))
    for run in runs:
        times = [data[run][v].get(quantity) for v in versions]
        if times[0] is None:
            continue
        ranks, degree, _ = key(run)
        print(f"{ranks:4d} {degree:2d} {data[run][first]['dofs']:11d} " +
              "".join(f"{t:10.4f}" if t else f"{'-':>10}" for t in times) + "  " +
              "".join(f"{times[0] / t:13.2f}x" if t else f"{'-':>14}" for t in times[1:]))

bad = compared = 0
for run in runs:
    for v in versions[1:]:
        if "norm" in data[run][first] and "norm" in data[run][v]:
            a, b = data[run][first]["norm"], data[run][v]["norm"]
            compared += 1
            if not abs(a - b) <= 1e-11 * abs(a):
                bad += 1
                print(f"{run}: |A src| of {v} differs, {b} against {a}")
print(f"\n|A src| compared: {compared}, differs: {bad}")
sys.exit(bad > 0 or compared == 0)
