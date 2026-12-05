"""Re-entrainement du DQN sur les observations du moteur evenementiel.

P16 impose un constructeur d'observation unique. La politique entrainee
avant ce changement recevait `aoi` = horloge absolue et `e` = 0 : elle
agissait hors de la distribution d'entrainement. Elle est donc re-ajustee
ici, sur des episodes dont CHAQUE composante a la meme semantique que ce
que le moteur fournira.

Le jeu d'entrainement est le bloc TRAIN (500 000+), disjoint des blocs de
test par construction et assere a l'import de `uav_wsn_moo_v3`.
"""
import numpy as np
import uav_wsn_moo_v3 as v3
from observations import obs_vector, tx_energy

#: espace d'action EFFECTIF. OFFLOAD (3) est masquee : voir le contrat
#: d'action ci-dessous et mission_sim.py.
N_ACTIONS_USED = 3


def _act_masked(agent, s, eps, rng):
    """epsilon-greedy sur les seules actions realisables {0, 1, 2}."""
    if rng.random() < eps:
        return int(rng.integers(0, N_ACTIONS_USED))
    q = agent.q_values(s[None, :])[0][:agent.N_ACTIONS_USED]
    return int(np.argmax(q))


def train_policy(sc_test, run_seed=0, episodes=600, n_train=None,
                 gamma=0.9, lr=2e-3, batch=64, buf_cap=4096,
                 target_sync=50, t_mission_hi=2600.0, trace=None,
                 budget_override=None, action_override=None):
    """Ajuste un DQN sur le bloc TRAIN, dans la semantique du moteur.

    `t_mission_hi` borne la plage d'age echantillonnee. Elle doit couvrir
    les durees que le moteur produira, sinon l'agent decide a nouveau hors
    distribution -- le defaut meme que ce module corrige.
    """
    n_train = n_train or v3.N_TRAIN_SCENARIOS
    scs = v3.training_scenarios(sc_test, n=n_train)
    agent = v3.AgenticDQN(seed=run_seed)
    rng = np.random.default_rng(run_seed)

    bs = np.zeros((buf_cap, agent.STATE_DIM))
    bs2 = np.zeros((buf_cap, agent.STATE_DIM))
    ba = np.zeros(buf_cap, dtype=int)
    br = np.zeros(buf_cap)
    bd = np.zeros(buf_cap)
    ptr = nst = 0
    eps_sched = np.linspace(1.0, 0.05, episodes)

    per = max(1, episodes // len(scs))
    ep = 0
    for sc in scs:
        jam = np.array([m in sc.jammed_rp for m in range(sc.M)])
        near = np.argmin(sc.D, axis=1)
        for _ in range(per):
            e_idx = min(ep, episodes - 1)
            ep += 1
            i = int(rng.integers(0, sc.N))
            m = int(near[i])
            d = float(sc.D[i, m])
            e_tx = float(tx_energy(sc, d))
            jf = sc.jam_noise_gain if jam[m] else 1.0
            k = 0
            # age = t_decision - t_gen, avec t_gen = 0 : c'est donc l'instant
            # de collecte, quelque part dans la mission.
            age = float(rng.uniform(0.0, t_mission_hi))
            # suspicion causale : tiree dans la plage que le prefixe de
            # Laplace peut produire, [1/(n+2) .. (n+1)/(n+2)] -> (0,1)
            susp = float(rng.uniform(0.05, 0.95))
            spoofed = bool(sc.is_spoofed[i])
            # M1c : budget de presence restant, tire dans la plage que le
            # moteur produit -- de zero tour finançable a K_MAX+1. Sans
            # cette composante l'agent ne verrait jamais la situation ou
            # REAUTH est refuse, et apprendrait a la demander en vain.
            budget = (float(budget_override) if budget_override is not None
                      else float(rng.uniform(
                          0.0, (sc.K_MAX + 1) * sc.t_auth_round)))
            z = float(sc.z_sep[i] + sc.z_noise_cummean[i, k] * jf)
            s = obs_vector(sc, d, z, age, e_tx, susp, k, budget)

            # D3 : CONTRAT D'ACTION, identique au moteur (mission_sim.py).
            #   0 STAY     renonce a transmettre. TERMINAL.
            #   1 TRANSMIT soumet au detecteur. TERMINAL.
            #   2 REAUTH   +t_auth_round de sejour, k <- k+1, nouvelle
            #              observation, puis RE-DECIDE. Interdit si k=K_MAX.
            #   3 OFFLOAD  MASQUEE. Aucun comportement distinct n'existe
            #              dans le moteur : pas de noeud de bord, pas de
            #              chemin alternatif, pas de cout propre. Lui
            #              donner une recompense propre revenait a faire
            #              apprendre une distinction non realisable.
            #              L'espace d'action effectif est donc {0, 1, 2}.
            # La version examinee traitait STAY comme une ATTENTE (+0,25
            # A_max, non terminale) alors que le moteur le traite comme un
            # abandon terminal : l'agent apprenait une semantique qu'il ne
            # rencontrait jamais au deploiement. Le plafond de boucle vaut
            # K_MAX+1, comme dans le moteur.
            for _h in range(sc.K_MAX + 1):
                # A1 : l'action DEMANDEE et l'action EXECUTEE sont deux
                # grandeurs distinctes. Un REAUTH refuse produit la
                # transition et la recompense de TRANSMIT, mais c'est bien
                # REAUTH que l'agent a choisi : c'est donc REAUTH qui doit
                # etre credite dans le replay. Enregistrer l'action
                # executee attribuait a TRANSMIT une recompense obtenue en
                # demandant autre chose, et l'agent ne pouvait jamais
                # apprendre que sa demande etait refusee.
                a_req = (int(action_override) if action_override is not None
                         else _act_masked(agent, s, eps_sched[e_idx], rng))
                refus = (a_req == 2 and (k >= sc.K_MAX
                                         or budget < sc.t_auth_round))
                a = 1 if refus else a_req      # action EXECUTEE
                done = 1.0
                if a == 0:                                   # abandon
                    r = -0.35
                elif a == 2:                                 # re-authentifier
                    r = -0.12
                    done = 0.0
                    k = min(k + 1, sc.K_MAX)
                    age += sc.t_auth_round
                    budget -= sc.t_auth_round      # M1c : le tour consomme
                    z = float(sc.z_sep[i] + sc.z_noise_cummean[i, k] * jf)
                elif a == 1:                                 # transmettre
                    r = (-1.5 if spoofed else 1.0) \
                        - 0.25 * (e_tx / (sc.pkt_bits * sc.eps_amp_fs
                                          * sc.R_max ** 2))
                if age > sc.A_max and a == 1:                # echeance manquee
                    r -= 0.6
                s2 = obs_vector(sc, d, z, age, e_tx, susp, k, budget)
                # A1 : on enregistre l'action DEMANDEE `a_req`, avec la
                # recompense et la transition reellement produites.
                bs[ptr], ba[ptr], br[ptr] = s, a_req, r
                bs2[ptr], bd[ptr] = s2, done
                if trace is not None:
                    trace.append({"a_req": int(a_req), "a_exec": int(a),
                                  "refus": bool(refus), "r": float(r),
                                  "done": float(done), "k": int(k),
                                  "budget": float(budget),
                                  "stored_action": int(ba[ptr])})
                ptr = (ptr + 1) % buf_cap
                nst = min(nst + 1, buf_cap)
                s = s2
                if done:
                    break

            if nst >= batch:
                idx = rng.integers(0, nst, size=batch)
                agent._learn((bs[idx], ba[idx], br[idx], bs2[idx], bd[idx]),
                             gamma, lr)
                if agent._t % target_sync == 0:
                    agent._sync_target()
    return agent
