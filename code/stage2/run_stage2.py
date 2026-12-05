"""Stage-2 re-optimisation at the Stage-1 budget, resumable and shardable.

Wraps the archived `src/reopt_corrected.py` WITHOUT modifying it: the
module-level settings (seeds, budget, output directory, S_crit threshold)
are set before `run()` is called. One process handles one scenario seed and
writes to its own directory, so seeds can be spread over several Colab
sessions or machines and merged afterwards.

Examples
--------
  python run_stage2.py --smoke                         # 1 seed, 5 gen, pop 20
  python run_stage2.py --seeds 1000-1019 --jobs 2      # full budget 300 x 120
  python run_stage2.py --seeds 1000-1019 --shard 0/4   # 1/4 of the seeds
  python run_stage2.py --merge                         # merge finished seeds
"""
from __future__ import annotations

import argparse
import importlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE / "src"
ARCHIVED_POLICIES = HERE / "archived_policies"      # policy_seed100{0,1,2}.pkl


def parse_seeds(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        if "-" in part:
            a, b = map(int, part.split("-"))
            out.extend(range(a, b + 1))
        elif part:
            out.append(int(part))
    return out


class _SavedPop:
    def __init__(self, d):
        self.d = d

    def get(self, key):
        return self.d[key]


class _SavedResult:
    """Stands in for pymoo's Result when the final population of a plan was
    already saved (pop_<seed>_<policy>.npz): same X/F/G, and F is None when
    no member is feasible, as pymoo does."""

    def __init__(self, path):
        z = np.load(path)
        self.pop = _SavedPop({"X": z["X"], "F": z["F"], "G": z["G"]})
        feas = (z["G"] <= 0).all(axis=1)
        self.F = z["F"][feas] if feas.any() else None


def _resumable_minimize(rc, real_minimize):
    """Wrap pymoo.minimize: skip the optimisation of a plan whose final
    population is on disk. Everything downstream in rc.run() (candidate
    choice, metrics, traces, CSV) is the archived code, unchanged. Each
    policy reseeds the RNG before minimize(), so skipping one does not
    change the others."""
    def minimize(problem, algorithm, termination, **kw):
        path = (Path(rc.OUT)            # read at call time: current seed
                / f"pop_{problem.sc.seed}_{problem.policy.name}.npz")
        if path.exists():
            print(f"  reprise : population finale rechargee {path.name}",
                  flush=True)
            return _SavedResult(path)
        return real_minimize(problem, algorithm, termination, **kw)
    return minimize


def run_one(seed: int, gen: int, pop: int, episodes: int, s_crit: float,
            outroot: Path, reuse_policies: bool) -> dict:
    out = outroot / f"seed_{seed}"
    done = out / "DONE.json"
    if done.exists():
        return json.loads(done.read_text())
    out.mkdir(parents=True, exist_ok=True)
    os.environ.update({"RC_SEEDS": str(seed), "RC_GEN": str(gen),
                       "RC_POP": str(pop), "RC_EPISODES": str(episodes)})
    sys.path.insert(0, str(SRC))
    mc = importlib.import_module("metrics_corrected")
    rc = importlib.import_module("reopt_corrected")
    # module globals are read inside run(): set them explicitly, so that a
    # second seed handled by the same process does not inherit the first.
    rc.SEEDS, rc.N_GEN, rc.POP, rc.EPISODES = [seed], gen, pop, episodes
    mc.S_CRIT_MIN = s_crit                 # used inside corrected_metrics()
    rc.S_CRIT_MIN = s_crit                 # used by the constraint G
    rc.OUT = str(out)
    rc.POLICY_SRC = str(ARCHIVED_POLICIES if reuse_policies else out)
    # resume at plan level: a policy already optimised is not re-optimised
    if not getattr(rc, "_resumable", False):
        rc.minimize = _resumable_minimize(rc, rc.minimize)
        rc._resumable = True
    t0 = time.time()
    rc.run()
    info = {"seed": seed, "n_gen": gen, "pop": pop, "episodes": episodes,
            "S_crit_min": s_crit, "reused_archived_policy":
            reuse_policies and (ARCHIVED_POLICIES / f"policy_seed{seed}.pkl").exists(),
            "elapsed_s": round(time.time() - t0, 1),
            "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    done.write_text(json.dumps(info, indent=2))
    return info


def _worker(args):
    return run_one(*args)


def merge(outroot: Path) -> pd.DataFrame:
    frames = []
    for d in sorted(outroot.glob("seed_*")):
        f = d / "reopt_corrected.csv"
        if (d / "DONE.json").exists() and f.exists():
            frames.append(pd.read_csv(f))
    if not frames:
        print("aucune graine terminee")
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(outroot / "reopt_stage2_merged.csv", index=False)
    feas = df.groupby("policy")["feasible_found"].agg(["sum", "count"])
    print(feas.to_string())
    print(f"\n{df.scenario_seed.nunique()} graines, {len(df)} plans -> "
          f"{outroot / 'reopt_stage2_merged.csv'}")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1000-1019")
    ap.add_argument("--gen", type=int, default=300)
    ap.add_argument("--pop", type=int, default=120)
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--s-crit", type=float, default=0.70)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--shard", default=None, help="i/n : run the i-th of n shards")
    ap.add_argument("--out", default="results")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--no-reuse-policies", action="store_true",
                    help="retrain the DQN even for seeds 1000-1002")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()

    if a.smoke:
        a.seeds, a.gen, a.pop, a.episodes, a.jobs = "1000", 5, 20, 20, 1
        a.tag = a.tag or "smoke"
    tag = a.tag or f"gen{a.gen}_pop{a.pop}_scrit{a.s_crit:.2f}"
    outroot = (HERE / a.out / tag).resolve()
    outroot.mkdir(parents=True, exist_ok=True)
    if a.merge:
        merge(outroot)
        return

    seeds = parse_seeds(a.seeds)
    if a.shard:
        i, n = map(int, a.shard.split("/"))
        seeds = seeds[i::n]
    print(f"[stage2] {len(seeds)} graines {seeds} | {a.gen} gen x pop {a.pop} | "
          f"S_crit >= {a.s_crit} | {a.jobs} processus -> {outroot}", flush=True)
    work = [(s, a.gen, a.pop, a.episodes, a.s_crit, outroot,
             not a.no_reuse_policies) for s in seeds]
    if a.jobs > 1:
        ctx = mp.get_context("spawn")           # fresh module state per seed
        with ctx.Pool(a.jobs, maxtasksperchild=1) as pool:
            for info in pool.imap_unordered(_worker, work):
                print("  termine", info, flush=True)
    else:
        for w in work:
            print("  termine", run_one(*w), flush=True)
    merge(outroot)


if __name__ == "__main__":
    main()
