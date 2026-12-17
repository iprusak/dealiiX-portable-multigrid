# Tables of the {old,new}-np*.log files in the current directory, written by
# tight_partitioner_alex.sbatch: times in ms (best of five, slowest rank) and
# old divided by new. Exit status 1 if CG iterations or reductions differ.

import glob, re, sys

def read(name):
    # {DoFs: {column: value}} of the two tables the driver prints at the end
    result = {}
    try:
        lines = open(name).read().splitlines()
    except FileNotFoundError:
        return result
    header = None
    for line in lines:
        words = line.split()
        if "dofs" in words and ("mv_outer" in words or "mv_ghost_only" in words):
            header = words
        elif header and len(words) == len(header) and words[0].isdigit():
            row = dict(zip(header, words))
            result.setdefault(int(row["dofs"]), {}).update(row)
        else:
            header = None
    return result

rows = {}
for name in glob.glob("old-np*.log"):
    ranks, degree = map(int, re.match(r"old-np(\d+)-p(\d+)-", name).groups())
    new = read("new" + name[3:])
    for dofs, values in read(name).items():
        if dofs in new:
            rows[ranks, degree, dofs] = values, new[dofs]

for column, title in [("mv_ghost_only", "ghost exchange only, float"),
                      ("mv_compute_only", "compute only, float (same kernels)"),
                      ("mv_inner", "vmult, float"), ("mv_outer", "vmult, double"),
                      ("cg_time", "CG solve")]:
    print(f"\n{title}\n{'GPUs':>4} {'p':>2} {'DoFs':>11} {'old':>10} {'new':>10} {'old/new':>9}")
    for (ranks, degree, dofs), (old, new) in sorted(rows.items()):
        a, b = 1e3 * float(old[column]), 1e3 * float(new[column])
        print(f"{ranks:4d} {degree:2d} {dofs:11d} {a:10.4f} {b:10.4f} {a / b:8.2f}x")

bad = 0
for key, (old, new) in sorted(rows.items()):
    a, b = float(old["cg_reduction"]), float(new["cg_reduction"])
    if old["cg_its"] != new["cg_its"] or not abs(a - b) <= 2e-3 * abs(a):
        bad += 1
        print(f"{key}: CG {old['cg_its']} its, {a} against {new['cg_its']} its, {b}")
print(f"\nCG iterations and reductions compared: {len(rows)}, differ: {bad}")
sys.exit(bad > 0 or not rows)
