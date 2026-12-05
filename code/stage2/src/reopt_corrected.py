"""Reoptimisation controlee sous la formulation corrigee.

Contrainte d'admissibilite : S_crit >= 0,70 (hypothese experimentale) et
energie par drone <= E_max. `A_max = 900 s` conserve comme reference.

Protocole :
  - moteur evenementiel courant ;
  - A, B, C compares A CAPACITES IDENTIQUES et a budget d'evaluation egal,
    sur les MEMES scenarios apparies ;
  - D et E conserves comme ABLATIONS DE CAPACITE, jamais presentes comme
    des politiques concurrentes ;
  - les solutions sont sauvegardees ; les metriques d'une solution sont
    rapportees CONJOINTEMENT, jamais recomposees en prenant le meilleur de
    chaque objectif sur des plans differents.
"""
import os, sys, json, time, pickle, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import uav_wsn_moo_v3 as v3
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from mission_sim import simulate_mission
from report_traces import report_traces
from metrics_corrected import corrected_metrics, S_CRIT_MIN
import policies_v2 as P
from train_dqn import train_policy

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                   "results_reopt_corrected")
os.makedirs(OUT, exist_ok=True)
A_MAX = 900.0
SEEDS = [int(x) for x in os.environ.get("RC_SEEDS", "1000,1001,1002").split(",")]
POLICY_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                          os.environ.get("RC_POLICY_SRC",
                                         "results_reopt_corrected"))
N_GEN = int(os.environ.get("RC_GEN", 40))
POP = int(os.environ.get("RC_POP", 80))
EPISODES = int(os.environ.get("RC_EPISODES", 500))


def _metrics(sc, x, pol):
    assign, tours, hover, tau, kr, _ = v3.decode(x, sc, h_max=90.0)
    rec = simulate_mission(sc, assign, tours, hover, tau, kr,
                           policy=pol, caps=pol.caps)
    rec["assign"] = assign
    tr = report_traces(sc, rec, a_max=A_MAX)
    m = corrected_metrics(tr, a_max=A_MAX)
    m["e_uav_max_J"] = float(rec["e_per_uav"].max())
    m["mission_time_s"] = rec["mission_time_s"]
    m["n_reauth_tactical"] = rec["n_reauth_tactical"]
    m["n_refused_budget"] = rec["n_refused_budget"]
    m["n_refused_kmax"] = rec["n_refused_kmax"]
    return m, rec


class CorrectedProblem(ElementwiseProblem):
    """Objectifs : -S_crit, -S_gen, energie max. Contraintes : energie, S_crit."""

    def __init__(self, sc, policy):
        self.sc, self.policy = sc, policy
        n = sc.N + 5 * sc.M
        xl = np.zeros(n); xu = np.ones(n)
        xu[:sc.N] = sc.M - 1e-6
        xu[sc.N + sc.M:sc.N + 2 * sc.M] = 90.0
        xu[sc.N + 2 * sc.M:sc.N + 3 * sc.M] = 1.0
        xu[sc.N + 3 * sc.M:sc.N + 4 * sc.M] = sc.K_MAX
        xu[sc.N + 4 * sc.M:] = sc.K_uav - 1e-6
        super().__init__(n_var=n, n_obj=3, n_ieq_constr=2, xl=xl, xu=xu)

    def _evaluate(self, x, out, *a, **kw):
        m, _ = _metrics(self.sc, x, self.policy)
        out["F"] = [-m["S_crit"], -m["S_gen"], m["e_uav_max_J"]]
        out["G"] = [m["e_uav_max_J"] - self.sc.E_uav_max,
                    S_CRIT_MIN - m["S_crit"]]


def run():
    t0 = time.time()
    rows, sols = [], []
    for s in SEEDS:
        sc = v3.QuakeScenario(seed=s).realize()
        # R1 : on RECHARGE la politique sauvegardee de l'execution
        # precedente plutot que d'en entrainer une nouvelle, afin que la
        # reproduction porte exactement sur les memes politiques.
        pol_path = os.path.join(POLICY_SRC, f"policy_seed{s}.pkl")
        if os.path.exists(pol_path):
            with open(pol_path, "rb") as f:
                dqn = pickle.load(f)["dqn"]
            print(f"  politique rechargee : {pol_path}", flush=True)
        else:
            dqn = train_policy(sc, run_seed=s - 1000, episodes=EPISODES)
        with open(os.path.join(OUT, f"policy_seed{s}.pkl"), "wb") as f:
            pickle.dump({"dqn": dqn, "scenario_seed": s,
                         "episodes": EPISODES, "state_dim": dqn.STATE_DIM}, f)
        pols = [P.A_DQN(dqn), P.B_DeterministicLocal(0.3),
                P.C_AdaptiveReauth(0.3, 0.3), P.D_StoreAndForward(),
                P.E_RejectWhenDisconnected()]
        for pol in pols:
            grp = ("policy_at_equal_capability"
                   if pol.name in ("A_dqn", "B_deterministic_local",
                                   "C_adaptive_reauth")
                   else "capability_ablation")
            t1 = time.time()
            np.random.seed(80_000 + s)          # MEME graine pour toutes
            res = minimize(CorrectedProblem(sc, pol),
                           NSGA2(pop_size=POP,
                                 sampling=v3.NearestRPBiasedSampling(sc)),
                           ("n_gen", N_GEN), seed=80_000 + s, verbose=False)
            # R2 : la POPULATION FINALE est sauvegardee en entier --
            # chromosomes, objectifs et residus de contraintes -- qu'elle
            # contienne ou non des candidats admissibles. La version
            # precedente n'ecrivait que les admissibles : solutions.json
            # est donc reste vide et les populations ont ete perdues.
            Xp = res.pop.get("X"); Fp = res.pop.get("F"); Gp = res.pop.get("G")
            np.savez_compressed(
                os.path.join(OUT, f"pop_{s}_{pol.name}.npz"),
                X=Xp, F=Fp, G=Gp)

            # R3 : les metriques d'UN MEME candidat, jamais recomposees.
            # On retient le candidat de meilleur S_crit PARMI CEUX QUI
            # RESPECTENT L'ENERGIE. min(G[:,0]) et min(G[:,1]) pris
            # separement pouvaient appartenir a deux plans differents.
            e_ok = Gp[:, 0] <= 0.0          # residu energie <= 0 : respecte
            ok = res.F is not None and len(res.F)
            row = {"scenario_seed": s, "policy": pol.name,
                   "comparison_group": grp, "feasible_found": bool(ok),
                   "runtime_s": time.time() - t1, "n_gen": N_GEN,
                   "pop": POP, "n_pop_final": int(len(Xp)),
                   "n_respectent_energie": int(e_ok.sum())}
            if e_ok.any():
                idx = np.where(e_ok)[0]
                j = idx[int(np.argmin(Gp[idx, 1]))]   # meilleur S_crit
                m, rec = _metrics(sc, Xp[j], pol)
                row.update({f"sol_{k}": v for k, v in m.items()
                            if not isinstance(v, (list, dict))})
                row.update({"sol_g_energy": float(Gp[j, 0]),
                            "sol_g_scrit": float(Gp[j, 1]),
                            "sol_index_dans_pop": int(j)})
                rec["assign"] = v3.decode(Xp[j], sc, h_max=90.0)[0]
                tr = report_traces(sc, rec, s, -1, pol.name, a_max=A_MAX)
                tr.to_csv(os.path.join(
                    OUT, f"traces_{s}_{pol.name}.csv"), index=False)
                sols.append({"scenario_seed": s, "policy": pol.name,
                             "index_dans_pop": int(j), "x": Xp[j].tolist(),
                             "F": Fp[j].tolist(), "G": Gp[j].tolist()})
            rows.append(row)
            print(f"  [{s} {pol.name:24s}] admissible={ok} "
                  f"({row['runtime_s']:.0f}s, {row['n_respectent_energie']}"
                  f"/{row['n_pop_final']} respectent l'energie)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "reopt_corrected.csv"), index=False)
    with open(os.path.join(OUT, "solutions.json"), "w") as f:
        json.dump(sols, f, indent=2)
    code = os.path.dirname(os.path.abspath(__file__))
    json.dump({"seeds": SEEDS, "n_gen": N_GEN, "pop": POP,
               "episodes": EPISODES, "A_max_s": A_MAX,
               "S_crit_min": S_CRIT_MIN,
               "statut_seuil": "HYPOTHESE EXPERIMENTALE, sans justification "
                               "operationnelle",
               "sha256_code": {f: hashlib.sha256(
                   open(os.path.join(code, f), "rb").read()).hexdigest()[:16]
                   for f in sorted(os.listdir(code))
                   if f.endswith(".py") and not f.startswith("test_")},
               "elapsed_s": time.time() - t0},
              open(os.path.join(OUT, "manifest.json"), "w"), indent=2)
    print(f"[reopt] termine en {time.time()-t0:.0f} s", flush=True)
    return df


if __name__ == "__main__":
    run()
