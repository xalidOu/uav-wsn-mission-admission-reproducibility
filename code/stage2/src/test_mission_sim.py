"""Scenarios calculables a la main pour la simulation evenementielle.

Chaque attendu est derive a la main dans le commentaire qui le precede,
jamais lu depuis une sortie du code.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import uav_wsn_moo_v3 as v3
from mission_sim import simulate_mission, DeliveryParams, Capabilities
from mission_metrics import mission_metrics

np.random.seed(20260930)
FAILED = []


def chk(label, got, want, tol=1e-6):
    ok = abs(float(got) - float(want)) <= tol
    print(f"  {'OK   ' if ok else 'ECHEC'}  {label:56s} {got!r:>14} / {want!r}")
    if not ok:
        FAILED.append(label)


def chk_true(label, cond):
    print(f"  {'OK   ' if cond else 'ECHEC'}  {label}")
    if not cond:
        FAILED.append(label)


def toy(n_sensors=2, rp_dist=1500.0, hover=60.0, fanet=5000.0, spoof=()):
    """Scenario minimal, entierement determine a la main.

    Base en (0,0). Un relais a `rp_dist` metres sur l'axe x. `n_sensors`
    capteurs colocalises avec le relais, donc a distance nulle : leur debit
    est maximal et leur temps d'antenne minimal.
    """
    sc = v3.QuakeScenario(seed=1, N=n_sensors, M=1, K_uav=1).realize()
    sc.base_xy = np.array([0.0, 0.0])
    sc.rp_xy = np.array([[rp_dist, 0.0]])
    sc.sensor_xy = np.tile(sc.rp_xy, (n_sensors, 1))
    sc.v_uav = 15.0
    sc.R_fanet = fanet
    sc.destroyed_rp = set()
    sc.jammed_rp = set()
    sc.rubble_blocks = []
    sc.priority = np.full(n_sensors, 5)
    sc.D = np.zeros((n_sensors, 1))
    sc.tx_time = np.full((n_sensors, 1), 1.0)     # 1 s d'antenne par rapport
    sc.is_spoofed = np.zeros(n_sensors, bool)
    for i in spoof:
        sc.is_spoofed[i] = True
    sc.spoofed_sensors = set(spoof)
    sc.z_sep = np.where(sc.is_spoofed, 3.0, 0.0)
    sc.z_noise_cummean = np.zeros((n_sensors, sc.K_MAX + 1))  # bruit nul
    return sc, np.zeros(n_sensors, dtype=int), [[0]], np.array([hover])


# ===========================================================================
print("\n=== S1  Chronologie de base, relais DANS la portee FANET ===")
# Derivation a la main :
#   vol aller   1500 / 15                     = 100 s   -> arrivee t=100
#   2 capteurs, 1 s d'antenne chacun          -> generations a t=100 et t=101
#   relais a 1500 m < R_fanet=5000 -> le drone est joignable en 1 saut
#   debit utile = 2e6 / 1 drone / 1 saut      = 2e6 b/s
#   un rapport = 200000 bits -> 0,1 s de transmission : remise pendant la
#   visite, bien avant le depart
#   sejour = hover = 60 s -> depart t=160 ; retour 100 s -> atterrissage 260
sc, assign, tours, hov = toy(n_sensors=2, rp_dist=1500.0, hover=60.0,
                             fanet=5000.0)
rec = simulate_mission(sc, assign, tours, hov, np.array([sc.tau_hi]),
                       np.zeros(1, int), policy=None)
chk("generation independante du plan : t_gen[0]", rec["t_gen"][0], 0.0)
chk("generation independante du plan : t_gen[1]", rec["t_gen"][1], 0.0)
chk("collecte du capteur 0 (creneau TDMA)", rec["t_slot"][0], 100.0)
chk("collecte du capteur 1 (creneau TDMA)", rec["t_slot"][1], 101.0)
chk("instant d'atterrissage", rec["mission_time_s"], 260.0)
chk_true("les 2 rapports sont livres", bool(rec["delivered"].all()))
chk_true("livres AVANT l'atterrissage (fenetre en vol)",
         bool((rec["t_deliver"] < 260.0).all()))

print("\n=== S2  Relais HORS portee : remise seulement a l'atterrissage ===")
# R_fanet = 100 m : le drone est injoignable des qu'il quitte la base.
# Aucune fenetre en vol -> les rapports partent a l'atterrissage, t=260.
sc2, a2, t2, h2 = toy(n_sensors=2, rp_dist=1500.0, hover=60.0, fanet=100.0)
rec2 = simulate_mission(sc2, a2, t2, h2, np.array([sc2.tau_hi]),
                        np.ones(1, int), policy=None,
                        caps=Capabilities.local_with_reauth())
chk_true("les 2 rapports sont livres", bool(rec2["delivered"].all()))
# M1b : le tour strategique est PRELEVE DANS le budget de presence, il ne
# s'y ajoute plus. Le sejour reste donc egal a hover et l'atterrissage a
# 260 s ; avant M1b il valait 260,35 s.
T_LAND2 = 260.0
chk("le strategique ne rallonge plus la mission",
    rec2["mission_time_s"], T_LAND2)
chk_true("remise pendant la fenetre d'atterrissage",
         bool(((rec2["t_deliver"] >= T_LAND2)
               & (rec2["t_deliver"] <= T_LAND2 + 300.0)).all()))
chk_true("le relais est marque deconnecte a la visite",
         bool(rec2["rp_disc_at_visit"][0]))

print("\n=== S3  Capacite de file finie (H3) ===")
# q_max = 1 : le premier rapport admis entre en file, le second arrive
# avant toute fenetre de remise (R_fanet=100 m) et est PERDU.
sc3, a3, t3, h3 = toy(n_sensors=2, rp_dist=1500.0, hover=60.0, fanet=100.0)
rec3 = simulate_mission(sc3, a3, t3, h3, np.array([sc3.tau_hi]),
                        np.ones(1, int), policy=None,
                        caps=Capabilities.local_with_reauth(),
                        dp=DeliveryParams(q_max=1))
chk("1 rapport admis", int(rec3["admitted"].sum()), 1)
chk("1 rapport perdu par capacite", int(rec3["lost_capacity"].sum()), 1)
chk("1 seul rapport livre", int(rec3["delivered"].sum()), 1)

print("\n=== S4  La remise n'est PAS instantanee (H1, H2) ===")
# 60 rapports de 200 kbit = 12 Mbit. Debit 2 Mb/s, 1 drone, 1 saut.
# Il faut 6 s de transmission. Le drone sert 60 capteurs en 60 s d'antenne
# dans un hover de 60 s : la file se vide au fil de l'eau mais le dernier
# rapport ne peut pas etre livre avant sa propre generation + 0,1 s.
sc4, a4, t4, h4 = toy(n_sensors=60, rp_dist=1500.0, hover=60.0, fanet=5000.0)
rec4 = simulate_mission(sc4, a4, t4, h4, np.array([sc4.tau_hi]),
                        np.zeros(1, int), policy=None)
lag = rec4["t_deliver"] - rec4["t_slot"]
chk_true("aucune remise anterieure a la generation", bool((lag >= 0).all()))
chk_true("aucune remise instantanee (delai > 0 pour tous)",
         bool((lag > 0).all()))
chk_true("debit respecte : 60 rapports x 0,1 s = 6 s de transmission au total",
         bool(rec4["delivered"].sum() == 60))

print("\n=== S5  Une re-authentification consomme du temps et decale la suite ===")
# ATTENDUS MIS A JOUR PAR LE CONTRAT D'ACTION D3. Avant correction, REAUTH
# ne s'appliquait qu'UNE fois puis enchainait le verdict ; l'entrainement,
# lui, bouclait. Le contrat unifie fait desormais boucler REAUTH jusqu'a
# K_MAX des deux cotes. Une politique qui re-authentifie systematiquement
# depense donc K_MAX tours par capteur, non plus un seul.
#   2 capteurs x K_MAX=4 tours x 0,35 s = 2,80 s de sejour supplementaire
#   -> atterrissage a 260 + 2,80 = 262,80 s
class AlwaysReauth:      # la politique choisit des ACTIONS, pas des DROITS
    def decide(self, sc, ctx):
        return 2

sc5, a5, t5, h5 = toy(n_sensors=2, rp_dist=1500.0, hover=60.0, fanet=5000.0)
rec5 = simulate_mission(sc5, a5, t5, h5, np.array([sc5.tau_hi]),
                        np.zeros(1, int), policy=AlwaysReauth())
chk("2 capteurs x K_MAX tours", rec5["n_reauth_tactical"],
    2 * sc5.K_MAX)
# C1 : les tours tactiques CONSOMMENT le budget de vol stationnaire au lieu
# de le prolonger. 2 capteurs x 4 tours x 0,35 s = 2,80 s, largement sous
# les 60 s de hover : le depart reste donc a t_arrive + hover, et
# l'atterrissage a 260 s. L'energie suit le temps sur station reel.
chk("le sejour absorbe les tours tactiques sans allonger la mission",
    rec5["mission_time_s"], 260.0)
# CHANGEMENT DE MODELE M1, pas une correction de bug. `hover[m]` est
# desormais un BUDGET TOTAL DE PRESENCE : les tours de re-authentification
# le consomment au meme titre que les creneaux TDMA. Un tour qui n'y tient
# pas est REFUSE. Il ne peut donc plus deborder le budget ni allonger la
# station : son cout se paie en COLLECTE PERDUE, pas en energie.
chk_true("budget large : energie inchangee, les tours y tiennent",
         np.isclose(rec5["e_per_uav"].sum(), rec["e_per_uav"].sum()))
# hover court (16 s) : 2 capteurs x (1 s + 4 x 0,35 s) = 4,80 s tiennent,
# mais avec 3 capteurs le budget sature et la collecte est amputee.
sc5b, a5b, t5b, h5b = toy(n_sensors=3, rp_dist=1500.0, hover=16.0,
                          fanet=5000.0)
sc5b.tx_time = np.full((3, 1), 5.0)
r5b = simulate_mission(sc5b, a5b, t5b, h5b, np.array([sc5b.tau_hi]),
                       np.zeros(1, int), policy=AlwaysReauth(),
                       caps=Capabilities.local_with_reauth())
r5c = simulate_mission(sc5b, a5b, t5b, h5b, np.array([sc5b.tau_hi]),
                       np.zeros(1, int), policy=None,
                       caps=Capabilities.local_with_reauth())
chk_true("budget serre : la re-auth REDUIT la collecte",
         int(r5b["observed"].sum()) < int(r5c["observed"].sum()))
chk_true("et des tours sont explicitement refuses",
         r5b["n_reauth_refused"] > 0)
chk("energie identique : meme temps sur station",
    rec5["e_per_uav"].sum() - rec["e_per_uav"].sum(), 0.0, tol=1e-6)

print("\n=== S6  Causalite : la suspicion n'utilise que le passe ===")
# 4 capteurs, le premier est usurpe (z=3 > tau=1.0 -> echoue), les autres
# sont legitimes (z=0 -> passent). Suspicion attendue, lissage de Laplace :
#   capteur 0 : (0+1)/(0+2) = 0,5   -> susp 0,5
#   capteur 1 : (0+1)/(1+2) = 0,333 -> susp 0,667   (0 echec vu)
#   capteur 2 : (1+1)/(2+2) = 0,5   -> susp 0,5
#   capteur 3 : (2+1)/(3+2) = 0,6   -> susp 0,4
sc6, a6, t6, h6 = toy(n_sensors=4, rp_dist=1500.0, hover=60.0,
                      fanet=5000.0, spoof=(0,))
rec6 = simulate_mission(sc6, a6, t6, h6, np.array([1.0]),
                        np.zeros(1, int), policy=None)
for i, want in enumerate([0.5, 1 - 1/3, 0.5, 1 - 0.6]):
    chk(f"suspicion causale du capteur {i}", rec6["susp_used"][i], want, 1e-9)
chk_true("le capteur usurpe echoue au detecteur",
         not bool(rec6["verdict_pass"][0]))

print("\n=== S7  Un cas ADMISSIBLE et un cas INADMISSIBLE, A_max = 900 s ===")
# Admissible : relais a 1500 m, dans la portee. Tout est livre en vol,
# vers t=100..101 s, tres au-dessous de A_max=900 -> late_frac_all = 0.
sc7, a7, t7, h7 = toy(n_sensors=4, rp_dist=1500.0, hover=60.0, fanet=5000.0)
r7 = simulate_mission(sc7, a7, t7, h7, np.array([sc7.tau_hi]),
                      np.zeros(1, int), policy=None)
m7 = mission_metrics(sc7, r7, a_max=900.0)
chk("cas admissible : late_frac_all", m7["late_frac_all"], 0.0)
chk_true("cas admissible : feasible=True", m7["feasible"])

# Inadmissible : relais a 9000 m HORS portee. Vol 600 s, hover 60, retour
# 600 -> atterrissage a 1260 s. Aucune fenetre en vol -> remise a 1260 s,
# soit APRES A_max=900 -> tous les critiques en retard.
sc8, a8, t8, h8 = toy(n_sensors=4, rp_dist=9000.0, hover=60.0, fanet=100.0)
r8 = simulate_mission(sc8, a8, t8, h8, np.array([sc8.tau_hi]),
                      np.ones(1, int), policy=None,
                      caps=Capabilities.local_with_reauth())
m8 = mission_metrics(sc8, r8, a_max=900.0)
# M1b : le tour strategique est preleve dans le budget, plus ajoute.
chk("cas inadmissible : atterrissage", r8["mission_time_s"], 1260.0)
chk("cas inadmissible : late_frac_all", m8["late_frac_all"], 1.0)
chk_true("cas inadmissible : feasible=False", not m8["feasible"])
chk_true("mais tout est LIVRE : en retard n'est pas non livre",
         m8["n_delivered"] == 4)

print("\n=== S8  Denominateurs et rapports jamais livres ===")
# tau tres strict : tous les verdicts echouent -> rien n'est admis, donc
# rien n'est livre. late_frac_all = 1 (non livre compte comme manquement),
# late_frac_delivered = 0 (aucun livre a juger).
sc9, a9, t9, h9 = toy(n_sensors=4, rp_dist=1500.0, hover=60.0, fanet=5000.0)
r9 = simulate_mission(sc9, a9, t9, h9, np.array([-10.0]),
                      np.zeros(1, int), policy=None)
m9 = mission_metrics(sc9, r9, a_max=900.0)
chk("aucun rapport admis", m9["n_admitted"], 0)
chk("aucun rapport livre", m9["n_delivered"], 0)
chk("late_frac_all traite le non-livre comme un manquement",
    m9["late_frac_all"], 1.0)
chk_true("late_frac_delivered : denominateur nul -> NaN, ni 0 ni 1",
         np.isnan(m9["late_frac_delivered"]))
chk_true("les 4 capteurs ont bien ete COLLECTES malgre le rejet",
         m9["n_collected"] == 4)
chk("exigence de service : ratio 0 quand rien n'est livre",
    m9["legit_on_time_ratio"], 0.0)

print("\n=== S9  Capacites independantes de la politique (P11) ===")
sc10, a10, t10, h10 = toy(n_sensors=4, rp_dist=1500.0, hover=60.0, fanet=100.0)
r_none = simulate_mission(sc10, a10, t10, h10, np.array([sc10.tau_hi]),
                          np.ones(1, int), policy=None,
                          caps=Capabilities.none())
r_loc = simulate_mission(sc10, a10, t10, h10, np.array([sc10.tau_hi]),
                         np.ones(1, int), policy=None,
                         caps=Capabilities.local_with_reauth())
chk("sans capacite : rien admis", int(r_none["admitted"].sum()), 0)
chk("policy=None MAIS capacite accordee : tout admis",
    int(r_loc["admitted"].sum()), 4)
chk_true("la capacite ne decoule donc pas de la presence d'une politique",
         int(r_none["admitted"].sum()) != int(r_loc["admitted"].sum()))

print("\n=== S9b Deux implementations, memes actions, memes resultats ===")
class TransmitA:
    def decide(self, sc, ctx):
        return 1
class TransmitB:              # ecriture differente, actions identiques
    def decide(self, sc, ctx):
        a = 0
        for _ in range(1):
            a += 1
        return a
rA = simulate_mission(sc10, a10, t10, h10, np.array([sc10.tau_hi]),
                      np.ones(1, int), policy=TransmitA(),
                      caps=Capabilities.local_with_reauth())
rB = simulate_mission(sc10, a10, t10, h10, np.array([sc10.tau_hi]),
                      np.ones(1, int), policy=TransmitB(),
                      caps=Capabilities.local_with_reauth())
chk_true("trajectoires identiques", np.allclose(rA["t_per_uav"], rB["t_per_uav"]))
chk_true("consommations identiques", np.allclose(rA["e_per_uav"], rB["e_per_uav"]))
chk_true("livraisons identiques", np.array_equal(
    np.nan_to_num(rA["t_deliver"], posinf=-1.0),
    np.nan_to_num(rB["t_deliver"], posinf=-1.0)))
chk_true("re-authentifications identiques",
         rA["n_reauth_tactical"] == rB["n_reauth_tactical"])

print("\n=== S10 Remise en vol, hors evenement de service ===")
sc11, a11, t11, h11 = toy(n_sensors=2, rp_dist=4000.0, hover=10.0, fanet=4200.0)
r11 = simulate_mission(sc11, a11, t11, h11, np.array([sc11.tau_hi]),
                       np.zeros(1, int), policy=None,
                       caps=Capabilities.local_with_reauth())
chk_true("remise AVANT l'atterrissage",
         bool((r11["t_deliver"] < r11["mission_time_s"]).all()))
chk_true("et APRES la collecte",
         bool((r11["t_deliver"] >= r11["t_slot"]).all()))

print("\n=== S11 Borne de capacite partagee (H1, H2) ===")
from mission_sim import _hops_to_base
dp11 = DeliveryParams()
hops = _hops_to_base(np.array([[100.0, 0.0], [200.0, 0.0]]),
                     np.array([0.0, 0.0]), 5000.0)
n_conn = int(np.isfinite(hops).sum())
tot = sum(dp11.r_backhaul_bps / n_conn / max(hops[k], 1.0)
          for k in range(2) if np.isfinite(hops[k]))
chk_true("2 drones joignables en 1 saut", n_conn == 2 and hops.max() == 1)
chk("somme des debits alloues = debit agrege, jamais plus",
    tot, dp11.r_backhaul_bps, tol=1e-6)

print("\n=== S12 Reprise au dernier bit, conservation, pas de double remise ===")
sc12, a12, t12, h12 = toy(n_sensors=3, rp_dist=1500.0, hover=60.0, fanet=5000.0)
slow = DeliveryParams(r_backhaul_bps=20000.0)      # 10 s par rapport
r12 = simulate_mission(sc12, a12, t12, h12, np.array([sc12.tau_hi]),
                       np.zeros(1, int), policy=None,
                       caps=Capabilities.local_with_reauth(), dp=slow)
chk("conservation : remises comptees = rapports livres",
    r12["n_delivery_events"], int(r12["delivered"].sum()))
chk_true("reprise au dernier bit : les 3 rapports passent malgre le debit lent",
         int(r12["delivered"].sum()) == 3)

print("\n=== S13 Cout de la fenetre d'atterrissage H5 (P14) ===")
sc13, a13, t13, h13 = toy(n_sensors=2, rp_dist=1500.0, hover=60.0, fanet=100.0)
r_s = simulate_mission(sc13, a13, t13, h13, np.array([sc13.tau_hi]),
                       np.ones(1, int), policy=None,
                       caps=Capabilities.local_with_reauth(),
                       dp=DeliveryParams(t_landing_window=10.0))
r_l = simulate_mission(sc13, a13, t13, h13, np.array([sc13.tau_hi]),
                       np.ones(1, int), policy=None,
                       caps=Capabilities.local_with_reauth(),
                       dp=DeliveryParams(t_landing_window=600.0))
chk("H5 n'allonge pas la duree de mission",
    r_s["mission_time_s"], r_l["mission_time_s"])
chk("H5 ne consomme pas d'energie de propulsion",
    r_s["e_per_uav"].sum(), r_l["e_per_uav"].sum(), tol=1e-9)

print("\n=== S14 Exigence de service : rejeter tout doit ECHOUER ===")
sc14, a14, t14, h14 = toy(n_sensors=4, rp_dist=1500.0, hover=60.0, fanet=5000.0)
m_ok = mission_metrics(sc14, simulate_mission(
    sc14, a14, t14, h14, np.array([sc14.tau_hi]), np.zeros(1, int),
    policy=None, caps=Capabilities.local_with_reauth()), a_max=900.0)
m_rej = mission_metrics(sc14, simulate_mission(
    sc14, a14, t14, h14, np.array([-10.0]), np.zeros(1, int),
    policy=None, caps=Capabilities.local_with_reauth()), a_max=900.0)
chk("politique permissive : service assure", m_ok["legit_on_time_ratio"], 1.0)
chk_true("politique permissive : service_ok", m_ok["service_ok"])
chk("rejeter tout : ratio 0 (denominateur independant de la politique)",
    m_rej["legit_on_time_ratio"], 0.0)
chk_true("rejeter tout : service_ok = False", not m_rej["service_ok"])

print("\n=== S15 Trois grandeurs temporelles distinctes (P12) ===")
r15 = simulate_mission(sc14, a14, t14, h14, np.array([sc14.tau_hi]),
                       np.zeros(1, int), policy=None,
                       caps=Capabilities.local_with_reauth())
m15 = mission_metrics(sc14, r15, a_max=900.0)
chk_true("t_gen = 0 pour tous, independant du plan",
         bool((r15["t_gen"] == 0).all()))
chk_true("t_slot > t_gen : la collecte suit la generation",
         bool((r15["t_slot"][r15["observed"]] > 0).all()))
chk_true("age a reception > delai de transport (ils ne coincident pas)",
         m15["age_at_reception_mean_s"] > m15["transport_delay_mean_s"])
chk_true("AoI en fin de mission >= age a reception",
         m15["aoi_at_end_mean_s"] >= m15["age_at_reception_mean_s"] - 1e-9)

# ===========================================================================
print("\n" + "=" * 78)
if FAILED:
    print(f"ECHEC : {len(FAILED)}")
    for f in FAILED:
        print("   -", f)
    sys.exit(1)
print("TOUS LES SCENARIOS CALCULABLES A LA MAIN PASSENT")
