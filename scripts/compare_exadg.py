#!/usr/bin/env python3
"""The Newton drivers against ExaDG's results on the alveolar meshes.

  compare_exadg.py REFERENCE RUNS [--steps 1,6,11,16,21]

REFERENCE: results/symmetric of dealii-X-Lung-Meshes.zip, extracted.
RUNS/<name>/run.log, RUNS/<name>/solution_<step>.*.vtu with the names of CASES
(newton_exadg_alex.sbatch). Per case over all load steps of ExaDG that the run
has: largest relative difference of the averaged stress (diagonal of P, with its
load) and of the solid volume. With .vtu files: the difference of u node by node, relative
to max |u| of ExaDG, maximum and root mean square over the nodes. ExaDG's files
are in single precision (1e-7). Needs numpy, scipy and vtk.
"""

import argparse
import glob
import os
import re
import sys

import numpy as np

CASES = {
    f"{mesh}-{material}-p{p}": (
        f"{'tet/' if mesh == 'tet' else ''}{material}/volumetric_p{p}",
        f"s0_{material}_volumetric_symmetry_{'tet_' if mesh == 'tet' else ''}p{p}",
    )
    for mesh in ("hex", "tet")
    for material in ("svk", "ogden")
    for p in (1, 2)
}


def reference_table(directory, name):
    """load -> (diagonal of P, current solid volume)"""
    data = np.loadtxt(os.path.join(directory, name + "_macroscopic_quantities.txt"))
    return {round(r[0], 8): (r[[11, 15, 19]], r[21]) for r in data}


def run_table(log):
    result = {}
    for line in open(log):
        if "macroscopic: load" in line:
            w = line.split()
            P = np.array(w[w.index("P") + 1 : w.index("P") + 10], float)
            result[round(float(w[w.index("load") + 1]), 8)] = (P[[0, 4, 8]], float(w[-1]))
    return result


def read_field(files, name):
    """nodes and values of the pieces, sorted by position, without duplicates"""
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy

    points, values = [], []
    for f in files:
        reader = vtk.vtkXMLUnstructuredGridReader()
        reader.SetFileName(f)
        reader.Update()
        grid = reader.GetOutput()
        points.append(vtk_to_numpy(grid.GetPoints().GetData()).astype(float))
        values.append(vtk_to_numpy(grid.GetPointData().GetArray(name)).astype(float))
    points, values = np.concatenate(points), np.concatenate(values)
    # vertices copied per cell, equal up to the precision of the files
    _, index = np.unique(np.round(points, 6), axis=0, return_index=True)
    return points[index], values[index]


def compare_fields(reference_files, run_files):
    from scipy.spatial import cKDTree

    x_ref, u_ref = read_field(reference_files, "displacement")
    x_run, u_run = read_field(run_files, "u")
    distance, index = cKDTree(x_run).query(x_ref)
    if distance.max() > 1e-5:
        return f"nodes differ, distance {distance.max():.1e}"
    difference = np.linalg.norm(u_run[index] - u_ref, axis=1)
    scale = np.linalg.norm(u_ref, axis=1).max()
    return (
        f"u: max {difference.max() / scale:.1e}  rms {np.sqrt(np.mean(difference**2)) / scale:.1e}"
        f"  ({len(x_ref)} nodes, max |u| {scale:.6f})"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference")
    parser.add_argument("runs")
    parser.add_argument("--steps", default="1,6,11,16,21")
    args = parser.parse_args()

    n_found = 0
    for case, (directory, name) in CASES.items():
        run = os.path.join(args.runs, case)
        log = os.path.join(run, "run.log")
        if not os.path.exists(log):
            print(f"{case}: no {log}")
            continue
        n_found += 1
        directory = os.path.join(args.reference, directory)
        reference, result = reference_table(directory, name), run_table(log)
        loads = [t for t in result if t in reference]
        text = open(log).read()
        if not loads:
            print(f"{case}: no common load step")
            continue
        stress, at = max((np.abs(result[t][0] / reference[t][0] - 1).max(), t) for t in loads)
        volume = max(abs(result[t][1] / reference[t][1] - 1) for t in loads)
        print(f"{case}: {len(loads)} load steps, last {max(loads):g}: P {stress:.1e} (load {at:g})  solid volume {volume:.1e}")
        for key in (r"max \|u\| = .*iterations \d+", r"time: total.*", r"peak GPU memory.*"):
            for match in re.findall(key, text)[:1]:
                print("    " + match)
        for step in (int(s) for s in args.steps.split(",")):
            run_files = glob.glob(os.path.join(run, f"solution_{step:02d}.*.vtu"))
            reference_files = glob.glob(os.path.join(directory, "vtu", f"{name}_{step:04d}.*.vtu"))
            if run_files and reference_files:
                print(f"    step {step:2d} {compare_fields(reference_files, run_files)}")
    return 0 if n_found else 1


if __name__ == "__main__":
    sys.exit(main())
