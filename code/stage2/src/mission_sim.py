"""Simulation a evenements discrets de la mission.

Remplace l'evaluation en une passe de v2/v3, dont la chronologie n'etait
pas causale : la politique decidait apres construction du calendrier, et
ses tours de re-authentification n'entraient ni dans les positions, ni
dans la connectivite, ni dans l'energie du vehicule.

Ici les K drones avancent ENSEMBLE dans le temps. A chaque instant
d'evenement, l'etat de tous les vehicules est connu, donc le graphe
air-air est calculable, donc la connectivite d'un drone est definie sans
recourir a un calendrier futur.

Chronologie d'un rapport
------------------------
  t_obs      le creneau TDMA du capteur s'ouvre ; la statistique z devient
             disponible. C'est la DATE DE GENERATION du rapport.
  t_obs      la politique decide sur les observables disponibles a cet
             instant : z du capteur, et suspicion causale construite sur
             les seuls capteurs deja servis a ce relais.
  +duree     une action de re-authentification consomme t_auth_round de
             temps de sejour ; elle retarde tout ce qui suit, sur ce drone.
  t_admit    verdict du detecteur, puis politique reseau -> le rapport
             entre en file d'attente a bord, ou est rejete.
  t_deliver  le rapport quitte la file lors d'une fenetre de connectivite,
             ou a l'atterrissage. Jamais instantanement : il occupe du
             temps de transmission sur un lien de capacite finie.

Hypotheses de partage de lien -- explicites, discutables, parametrees
--------------------------------------------------------------------
  H1  Le collecteur de la base offre un debit agrege R_BACKHAUL. Les
      drones simultanement joignables se le partagent a egalite (TDMA a la
      base). Un drone seul dispose donc de tout le debit.
  H2  Une remise a h sauts traverse h liens en relais stocke-et-relaie
      half-duplex : le debit utile est divise par h.
  H3  La file d'attente a bord a une capacite finie Q_MAX rapports. Un
      rapport admis alors que la file est pleine est PERDU et compte comme
      non livre : c'est une perte de capacite, distincte d'un rejet du
      detecteur.
  H4  La remise est preemptable : une fenetre qui se ferme interrompt le
      transfert ; seuls les rapports entierement transmis sont livres.
  H5  L'atterrissage est une fenetre de remise comme une autre, a 0 saut
      et sans partage, mais de duree finie T_LANDING_WINDOW.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from observations import tx_energy

# --- parametres du plan de retour, tous explicites ---------------------------
R_BACKHAUL_BPS = 2.0e6      # debit agrege du collecteur de la base
Q_MAX = 200                 # capacite de la file a bord, en rapports
T_LANDING_WINDOW = 300.0    # duree de la fenetre de remise a l'atterrissage
DELIVERY_TICK = 5.0         # pas maximal entre deux reevaluations du graphe


@dataclass
class Capabilities:
    """Ce que l'ENVIRONNEMENT autorise. Jamais deduit de la politique.

    P11 : `local_auth = getattr(policy, 'local_auth', policy is not None)`
    retirait implicitement le droit d'authentifier localement des lors
    qu'aucun objet politique n'etait passe. Une comparaison entre
    politiques confondait alors « cette politique decide mieux » et
    « cette politique a le droit d'admettre en deconnexion ».

    Les capacites sont desormais un argument a part entiere. La politique
    choisit des ACTIONS ; l'environnement accorde des DROITS.
    """
    local_auth: bool = False        # admettre un lot collecte en deconnexion
    unconditional_admit: bool = False   # sans exiger k > 0 (validation differee)

    @staticmethod
    def none():
        return Capabilities(local_auth=False, unconditional_admit=False)

    @staticmethod
    def local_with_reauth():
        return Capabilities(local_auth=True, unconditional_admit=False)

    @staticmethod
    def deferred_validation():
        return Capabilities(local_auth=True, unconditional_admit=True)


@dataclass
class DeliveryParams:
    r_backhaul_bps: float = R_BACKHAUL_BPS
    q_max: int = Q_MAX
    t_landing_window: float = T_LANDING_WINDOW
    tick: float = DELIVERY_TICK
    share_equally: bool = True      # H1
    divide_by_hops: bool = True     # H2


# ============================================================================
def _hops_to_base(pos_k, base_xy, r_fanet):
    """Nombre de sauts de chaque drone vers la base ; inf si injoignable.

    BFS depuis la base sur le graphe des liens air-air. Renvoie un vecteur
    de longueur K. C'est une ECCENTRICITE par noeud, pas un diametre.
    """
    K = len(pos_k)
    nodes = np.vstack([base_xy[None, :], pos_k])
    d = np.linalg.norm(nodes[:, None, :] - nodes[None, :, :], axis=2)
    adj = (d <= r_fanet) & ~np.eye(K + 1, dtype=bool)
    hops = np.full(K + 1, np.inf)
    hops[0] = 0.0
    frontier = {0}
    h = 0
    while frontier and h < K + 1:
        h += 1
        nxt = set()
        for u in frontier:
            for v in np.where(adj[u])[0]:
                if not np.isfinite(hops[v]):
                    hops[v] = h
                    nxt.add(v)
        frontier = nxt
    return hops[1:]


def simulate_mission(sc, assign, tours, hover, tau, k_reauth, policy=None,
                     dp: DeliveryParams | None = None,
                     caps: "Capabilities | None" = None,
                     gen_times=None):
    """Simulation evenementielle. Renvoie un enregistrement detaille.

    `caps` : droits accordes par l'environnement, independants de `policy`.
    `gen_times` : dates de generation des rapports, INDEPENDANTES du plan
        et de la politique. Defaut : 0 pour tous (voir P12).
    """
    dp = dp or DeliveryParams()
    caps = caps if caps is not None else Capabilities.none()
    N, M, K = sc.N, sc.M, sc.K_uav
    op = sc.rp_operational_mask()
    tx = sc.tx_time[np.arange(N), assign]
    k_plan = (np.clip(k_reauth, 0, sc.K_MAX).astype(int)
              if k_reauth is not None else np.zeros(M, dtype=int))
    tau_v = tau if tau is not None else np.full(M, sc.tau_hi)
    local_auth = bool(caps.local_auth)
    uncond = bool(caps.unconditional_admit)
    # P12 : dates de generation independantes de la politique. Par defaut
    # chaque capteur detient, des l'instant du seisme, la mesure qui
    # interesse le centre d'operations. Faire demarrer l'horloge a
    # l'ouverture du creneau TDMA la faisait dependre du plan de vol et
    # donc, indirectement, de la politique evaluee : l'age a reception
    # devenait artificiellement petit pour les plans lents. Le choix
    # retenu ALLONGE les delais, il ne les raccourcit pas.
    t_gen0 = (np.zeros(N) if gen_times is None
              else np.asarray(gen_times, dtype=float))

    # --- etat par drone -----------------------------------------------------
    order_of = {}
    for m in range(M):
        if not op[m]:
            continue
        idx = np.where((assign == m) & np.isfinite(tx))[0]
        if idx.size:
            order_of[m] = idx[np.lexsort((tx[idx], -sc.priority[idx]))]

    st = [{"tour": [m for m in tours[k] if op[m]], "leg": 0, "phase": "fly",
           "t_next": 0.0, "pos": sc.base_xy.copy(), "from": sc.base_xy.copy(),
           "to": sc.base_xy.copy(), "t0": 0.0, "t1": 0.0,
           "si": 0, "acc_air": 0.0, "queue": [], "pending": -1,
           "flight_m": 0.0, "dwell_s": 0.0, "done": False}
          for k in range(K)]

    for k in range(K):
        s = st[k]
        if not s["tour"]:
            s["phase"], s["t_next"], s["done"] = "landed", 0.0, True
            continue
        m0 = s["tour"][0]
        d0 = float(np.linalg.norm(sc.rp_xy[m0] - sc.base_xy))
        s.update({"from": sc.base_xy.copy(), "to": sc.rp_xy[m0].copy(),
                  "t0": 0.0, "t1": d0 / sc.v_uav, "t_next": d0 / sc.v_uav,
                  "flight_m": d0})

    # --- journaux -----------------------------------------------------------
    t_slot = np.full(N, np.inf)       # ouverture du creneau TDMA (collecte)
    t_admit = np.full(N, np.inf)      # entree en file
    t_deliver = np.full(N, np.inf)    # arrivee a la base
    observed = np.zeros(N, bool)      # creneau TDMA effectivement ouvert
    verdict_pass = np.zeros(N, bool)  # verdict brut du detecteur
    admitted = np.zeros(N, bool)      # admis a bord apres politique reseau
    lost_capacity = np.zeros(N, bool) # admis mais file pleine (H3)
    k_eff = np.zeros(N, dtype=int)
    susp_used = np.full(N, np.nan)
    rp_served_by = np.full(M, -1)
    rp_visit_t = np.full(M, np.inf)
    rp_disc_at_visit = np.zeros(M, bool)   # diagnostic, a l'arrivee
    disc_at_admit = np.zeros(N, bool)      # D4 : ce qui decide vraiment
    n_reauth_tactical = 0
    n_refused_budget = [0]      # M1d : refus faute de budget de presence
    n_refused_kmax = [0]        # M1d : refus car plafond K_MAX atteint
    n_strat_truncated = [0]     # M1b : tours strategiques non accordes

    prefix_n = {m: 0 for m in range(M)}
    prefix_pass = {m: 0.0 for m in range(M)}
    susp_done = set()

    t = 0.0
    carry = np.zeros(K)               # bits partiellement transmis (H4)
    bits_credited = np.zeros(K)       # V1 : total des bits reellement credites
    credit_log = []                   # I1 : (instant, drone, bits credites)
    n_delivered_events = [0]          # compteur de controle de conservation
    guard = 0
    while guard < 500_000:
        guard += 1
        live = [k for k in range(K) if not st[k]["done"]]
        if not live:
            break
        t_evt = min(st[k]["t_next"] for k in live)
        t_step = min(t_evt, t + dp.tick)

        # ---- remise pendant [t, t_step] ------------------------------------
        # P15 : la connectivite est reevaluee a CHAQUE pas, borne par
        # `dp.tick`. Une fenetre de reconnexion entierement comprise entre
        # deux evenements de service est donc detectee, a la resolution du
        # tick pres. C'est une ABSTRACTION : ni les interferences, ni
        # l'ordonnancement radio, ni la capacite propre d'un relais
        # intermediaire ne sont representes -- seul le debit agrege au
        # collecteur de la base l'est.
        if t_step > t:
            pos = np.array([_pos_at(st[k], t) for k in range(K)])
            hops = _hops_to_base(pos, sc.base_xy, sc.R_fanet)
            conn = np.isfinite(hops)
            n_conn = max(int(conn.sum()), 1)
            dt = t_step - t
            for k in range(K):
                if not conn[k] or not st[k]["queue"]:
                    continue
                r = dp.r_backhaul_bps
                if dp.share_equally:
                    r /= n_conn                                   # H1
                if dp.divide_by_hops:
                    r /= max(hops[k], 1.0)                        # H2
                # D1 : seuls les rapports dont TOUTES les operations
                # requises sont achevees -- creneau TDMA ecoule et tours de
                # re-authentification termines -- sont transmissibles. La
                # version examinee les inserait en file des le DEBUT du
                # creneau, autorisant une livraison a la base avant la fin
                # de la transmission capteur -> drone.
                q = st[k]["queue"]
                n_ready = 0
                while n_ready < len(q) and q[n_ready][1] <= t:
                    n_ready += 1
                if n_ready == 0:
                    continue
                # V1 : le credit de transmission ne peut s'accumuler QUE
                # vers un rapport effectivement disponible. La version
                # precedente conservait le surplus gagne alors qu'aucun
                # rapport pret ne restait : le rapport suivant etait alors
                # livre instantanement des qu'il devenait disponible.
                capacity_bits = n_ready * sc.pkt_bits
                bits = min(carry[k] + r * dt, capacity_bits)
                _added = bits - carry[k]
                bits_credited[k] += _added
                if _added > 0:
                    # I1 : journal des credits, pour pouvoir verifier
                    # l'ABSENCE de progression pendant une coupure au lieu
                    # de l'inferer d'un total final.
                    credit_log.append((float(t_step), int(k), float(_added)))
                n_ok = int(bits // sc.pkt_bits)
                n_ok = min(n_ok, n_ready)
                # H4 : la progression partielle est CONSERVEE a travers une
                # coupure -- le transfert reprend au dernier bit. Mais si
                # tous les rapports disponibles viennent d'etre livres, il
                # n'y a plus rien vers quoi accumuler : l'emetteur est
                # inactif et le credit retombe a zero.
                if n_ok >= n_ready:
                    carry[k] = 0.0
                else:
                    carry[k] = bits - n_ok * sc.pkt_bits
                for _ in range(n_ok):
                    i, _ready = st[k]["queue"].pop(0)
                    if np.isfinite(t_deliver[i]):
                        raise AssertionError("double remise du rapport %d" % i)
                    t_deliver[i] = t_step
                    n_delivered_events[0] += 1
                if not st[k]["queue"]:
                    carry[k] = 0.0
        t = t_step
        if t < t_evt:
            continue

        # ---- evenements a l'instant t --------------------------------------
        for k in live:
            s = st[k]
            if abs(s["t_next"] - t) > 1e-9:
                continue

            if s["phase"] == "fly":
                m = s["tour"][s["leg"]]
                s["pos"] = sc.rp_xy[m].copy()
                # M1 : `hover[m]` est un BUDGET TOTAL DE PRESENCE au relais.
                # `acc_air` comptabilise tout ce qui l'occupe : creneaux TDMA
                # ET tours de re-authentification. Auparavant seuls les
                # creneaux y entraient, de sorte qu'une politique pouvait
                # re-authentifier sans reduire la collecte.
                s["phase"], s["si"] = "serve", 0
                s["t_arrive"] = t
                # M1b : les tours STRATEGIQUES consomment le MEME budget que
                # les creneaux et les tours tactiques. Ils sont tronques si
                # le budget ne les porte pas : un budget inferieur au cout
                # d'un seul tour en accorde zero. Le contre-exemple
                # 3 x 5 s + hover 15 s + 4 tours strategiques stationnait
                # 16,40 s parce que le strategique echappait au budget ET
                # que l'echeance partait de t_first_slot.
                k_strat_max = int(hover[m] // sc.t_auth_round)
                k_strat = min(int(k_plan[m]), k_strat_max)
                n_strat_truncated[0] += int(k_plan[m]) - k_strat
                s["k_strat"] = k_strat
                s["acc_air"] = sc.t_auth_round * float(k_strat)
                # C2 : le budget STRATEGIQUE k_reauth[m] est un echange
                # DIFFUSE couvrant tout le relais -- portee PAR RELAIS, non
                # par rapport. Ses tours doivent s'achever AVANT que les
                # observations qu'ils produisent soient utilisables : ils
                # precedent donc la premiere collecte, au lieu d'allonger
                # seulement le depart comme dans la version precedente.
                s["reauth_t"] = sc.t_auth_round * float(k_strat)
                s["t_first_slot"] = t + s["reauth_t"]
                rp_served_by[m] = k
                rp_visit_t[m] = s["t_first_slot"] + hover[m] / 2.0
                pos = np.array([_pos_at(st[j], t) for j in range(K)])
                rp_disc_at_visit[m] = not np.isfinite(
                    _hops_to_base(pos, sc.base_xy, sc.R_fanet)[k])
                s["t_next"] = s["t_first_slot"]
                continue

            if s["phase"] == "serve":
                # C1 : ouverture du creneau TDMA. Le rapport n'est pas
                # encore recu ; on programme la DECISION a sa fermeture.
                m = s["tour"][s["leg"]]
                idx = order_of.get(m, np.array([], dtype=int))
                if s["si"] >= len(idx) or s["acc_air"] + (
                        tx[idx[s["si"]]] if s["si"] < len(idx) else 0
                ) > hover[m]:
                    # C1 : le temps SUR STATION est desormais l'ecart reel
                    # entre l'arrivee et le depart. Additionner
                    # hover + reauth_t comptait une energie que le
                    # calendrier ne refletait plus : les tours tactiques qui
                    # tiennent dans le budget de vol stationnaire ne
                    # rallongent pas la station, ils la consomment.
                    # M1b : l'echeance de depart part de l'ARRIVEE. Fonder
                    # le depart sur t_first_slot ajoutait le cout strategique
                    # par-dessus le budget au lieu de le prelever dedans.
                    t_depart = max(t, s["t_arrive"] + hover[m])
                    s["dwell_s"] += t_depart - s["t_arrive"]
                    s["phase"] = "leg_done"
                    s["t_next"] = t_depart
                    continue
                i = int(idx[s["si"]])
                s["acc_air"] += float(tx[i])
                observed[i] = True
                t_slot[i] = t
                s["pending"] = i
                s["phase"] = "decide"
                s["t_next"] = t + float(tx[i])   # fermeture du creneau
                continue

            if s["phase"] == "decide":
                # C1 : l'ADMISSION est un evenement a part entiere, traite
                # quand l'horloge globale vaut reellement t_i. La version
                # precedente la calculait par anticipation depuis
                # l'ouverture du creneau : `_pos_at` extrapolait alors la
                # position des AUTRES drones a partir de leur phase
                # courante, perimee. Avec des creneaux de 41 s, l'admission
                # de 335,33 s utilisait ainsi l'etat de 294,33 s.
                m = s["tour"][s["leg"]]
                i = s["pending"]
                kk = k_eff[i] if k_eff[i] else int(s["k_strat"])
                jam_v = np.where(np.array([mm in sc.jammed_rp
                                           for mm in range(M)])[assign],
                                 sc.jam_noise_gain, 1.0)
                z = float(sc.anomaly_score(
                    np.full(N, kk, dtype=int), jam_v)[i])
                if i not in susp_done:
                    susp = 1.0 - (prefix_pass[m] + 1.0) / (prefix_n[m] + 2.0)
                    susp_used[i] = susp
                    susp_done.add(i)
                susp = float(susp_used[i])

                # CONTRAT D'ACTION, identique a train_dqn.py :
                #   0 STAY     renonce a transmettre. TERMINAL.
                #   1 TRANSMIT soumet au detecteur puis a la politique
                #              reseau. TERMINAL.
                #   2 REAUTH   +t_auth_round, k <- k+1, RE-DECIDE plus tard
                #              a l'horloge globale avancee. Interdit a K_MAX.
                #   3 OFFLOAD  FUSIONNE avec TRANSMIT : aucun comportement
                #              distinct n'existe (ni noeud de bord, ni
                #              chemin alternatif, ni cout propre).
                if policy is None:
                    a = 1
                else:
                    ctx = {"i": i, "m": m, "t": t,
                           "d": float(sc.D[i, m]), "z": z,
                           "age_s": float(t - t_gen0[i]),
                           "e_tx": float(tx_energy(sc, sc.D[i, m])),
                           "susp": susp, "k": kk,
                           # M1c : budget de presence encore disponible
                           "budget_left_s": float(hover[m] - s["acc_air"])}
                    a = int(policy.decide(sc, ctx))
                # M1 : un tour de re-authentification consomme le budget de
                # presence. S'il n'y tient pas, il est REFUSE et la politique
                # doit conclure -- le budget est une contrainte, pas un voeu.
                budget_ok = (s["acc_air"] + sc.t_auth_round) <= hover[m]
                if a == 2 and kk < sc.K_MAX and budget_ok:
                    s["acc_air"] += sc.t_auth_round
                    k_eff[i] = kk + 1
                    n_reauth_tactical += 1
                    s["reauth_t"] += sc.t_auth_round
                    s["t_next"] = t + sc.t_auth_round
                    continue
                if a == 2:
                    # M1d : deux causes de refus DISTINCTES. Les confondre
                    # empechait de savoir si c'est le budget de presence ou
                    # le plafond K_MAX qui bride la politique.
                    if kk >= sc.K_MAX:
                        n_refused_kmax[0] += 1
                    else:
                        n_refused_budget[0] += 1
                if a in (2, 3):      # REAUTH refuse, ou OFFLOAD fusionne
                    a = 1
                k_eff[i] = kk
                verdict_pass[i] = bool(z <= tau_v[m])
                prefix_n[m] += 1
                prefix_pass[m] += float(verdict_pass[i])
                if a != 0:
                    # D4/C1 : connectivite evaluee ICI, a l'horloge globale
                    pos_now = np.array([_pos_at(st[j], t) for j in range(K)])
                    disc = not np.isfinite(
                        _hops_to_base(pos_now, sc.base_xy, sc.R_fanet)[k])
                    disc_at_admit[i] = disc
                    if not local_auth:
                        allow = not disc
                    elif uncond:
                        allow = True
                    else:
                        allow = (not disc) or (k_eff[i] > 0)
                    if verdict_pass[i] and allow:
                        if len(s["queue"]) < dp.q_max:
                            s["queue"].append((i, t))
                            admitted[i] = True
                            t_admit[i] = t
                        else:
                            lost_capacity[i] = True
                s["si"] += 1
                s["pending"] = -1
                s["phase"] = "serve"
                s["t_next"] = t
                continue

            if s["phase"] == "leg_done":
                s["leg"] += 1
                m_prev = s["tour"][s["leg"] - 1]
                if s["leg"] < len(s["tour"]):
                    m = s["tour"][s["leg"]]
                    d = float(np.linalg.norm(sc.rp_xy[m] - sc.rp_xy[m_prev]))
                    s["flight_m"] += d
                    s.update({"from": sc.rp_xy[m_prev].copy(),
                              "to": sc.rp_xy[m].copy(), "t0": t,
                              "t1": t + d / sc.v_uav, "phase": "fly",
                              "t_next": t + d / sc.v_uav})
                else:
                    d = float(np.linalg.norm(sc.base_xy - sc.rp_xy[m_prev]))
                    s["flight_m"] += d
                    s.update({"from": sc.rp_xy[m_prev].copy(),
                              "to": sc.base_xy.copy(), "t0": t,
                              "t1": t + d / sc.v_uav, "phase": "return",
                              "t_next": t + d / sc.v_uav})
                continue

            if s["phase"] == "return":
                # P14 : l'instant d'atterrissage clot la mission du drone.
                # La fenetre H5 qui suit sert uniquement a vider la file :
                # le vehicule est pose, il ne consomme plus d'energie de
                # propulsion et `mission_time_s` ne l'inclut pas. Le seul
                # effet de H5 est de borner la duree pendant laquelle une
                # remise au sol reste possible.
                s["pos"] = sc.base_xy.copy()
                s["phase"] = "landed"
                s["t_land"] = t
                s["t_next"] = t + dp.t_landing_window            # H5
                continue

            if s["phase"] == "landed":
                # D2 : plus aucune livraison forcee. La version examinee
                # vidait la file a l'expiration de H5 en datant chaque
                # rapport de cet instant, quel que soit le debit -- un debit
                # nul livrait donc tout. Les rapports encore en file a la
                # fermeture restent NON LIVRES.
                s["n_left_in_queue"] = len(s["queue"])
                s["queue"] = []
                s["done"] = True
                s["t_next"] = np.inf
                continue

    # --- agregats -----------------------------------------------------------
    t_per_uav = np.array([st[k].get("t_land", 0.0) for k in range(K)])
    e_per_uav = np.array([sc.P_fly * (st[k]["flight_m"] / sc.v_uav)
                          + sc.P_hover * st[k]["dwell_s"] for k in range(K)])
    delivered = np.isfinite(t_deliver)
    return {
        "t_gen": t_gen0, "t_slot": t_slot,
        "t_admit": t_admit, "t_deliver": t_deliver,
        "observed": observed, "verdict_pass": verdict_pass,
        "admitted": admitted, "delivered": delivered,
        "lost_capacity": lost_capacity, "k_eff": k_eff,
        "susp_used": susp_used, "n_reauth_tactical": n_reauth_tactical,
        "rp_visit_t": rp_visit_t, "rp_disc_at_visit": rp_disc_at_visit,
        "disc_at_admit": disc_at_admit,
        "n_left_in_queue": int(sum(st[k].get("n_left_in_queue", 0)
                                   for k in range(K))),
        "n_reauth_refused": int(n_refused_budget[0] + n_refused_kmax[0]),
        "n_refused_budget": int(n_refused_budget[0]),
        "n_refused_kmax": int(n_refused_kmax[0]),
        "n_strat_truncated": int(n_strat_truncated[0]),
        "rp_served_by": rp_served_by,
        "t_per_uav": t_per_uav, "e_per_uav": e_per_uav,
        "mission_time_s": float(t_per_uav.max()) if K else 0.0,
        "drone_hours": float(t_per_uav.sum()) / 3600.0,
        "sim_clock_s": float(t),
        "n_delivery_events": int(n_delivered_events[0]),
        "bits_credited": bits_credited.copy(),
        "credit_log": credit_log,
        "carry_left": carry.copy(),
    }


def _pos_at(s, t):
    """Position d'un drone a l'instant t, d'apres son etat courant."""
    if s["phase"] in ("serve", "leg_done"):
        return s["pos"]
    if s["phase"] in ("landed",):
        return s["to"]
    if s["t1"] <= s["t0"]:
        return s["to"]
    f = np.clip((t - s["t0"]) / (s["t1"] - s["t0"]), 0.0, 1.0)
    return s["from"] + f * (s["to"] - s["from"])
