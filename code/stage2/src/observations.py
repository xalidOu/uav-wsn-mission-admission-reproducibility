"""Constructeur d'observation UNIQUE, partage par le moteur et l'entrainement.

P16. Le moteur evenementiel passait `aoi = t` (horloge absolue, 0 a 2500 s)
la ou l'entrainement recevait un age tire dans [0,1 ; 0,7] x A_max, et
`e = 0` la ou l'entrainement recevait l'energie de transmission. La
definition des observations avait donc change sans que la politique soit
re-entrainee : l'agent agissait hors de la distribution sur laquelle il
avait appris.

Toute politique et tout entrainement DOIVENT passer par `obs_vector`.
Aucune autre construction d'etat n'est admise.
"""
import numpy as np

#: P-M1c : `budget_norm` est la part du budget de presence encore
#: disponible au relais. Elle est INDISPENSABLE depuis M1 : le moteur
#: refuse un tour de re-authentification qui n'y tient pas, et une
#: politique qui ne la voit pas ne peut pas anticiper ce refus.
#: Elle doit etre fournie a l'IDENTIQUE a l'entrainement, a l'execution et
#: a tout comparateur.
OBS_NAMES = ("d_norm", "z_norm", "age_norm", "e_norm", "susp", "k_norm",
             "budget_norm")
OBS_DIM = len(OBS_NAMES)


def obs_vector(sc, d, z, age_s, e_tx, susp, k, budget_left_s):
    """Observation d'un capteur a l'instant de sa decision.

    d      distance de liaison capteur -> relais, en metres
    z      statistique d'anomalie observee, en unites de seuil
    age_s  AGE DE L'INFORMATION a l'instant de la decision, en secondes,
           c'est-a-dire t_decision - t_gen. Jamais l'horloge absolue.
    e_tx   energie de transmission du rapport, en joules
    susp   suspicion locale causale, dans [0, 1]
    k      tours de re-authentification deja depenses
    budget_left_s  temps de presence encore disponible au relais, en
           secondes. Normalise par le cout d'un tour : la politique lit
           donc directement le nombre de tours encore finançables.
    """
    e_ref = sc.pkt_bits * sc.eps_amp_fs * sc.R_max ** 2
    return np.stack([
        np.clip(np.asarray(d, float) / sc.R_max, 0.0, 2.0),
        np.clip(np.asarray(z, float) / sc.tau_hi, -1.5, 2.5),
        np.clip(np.asarray(age_s, float) / sc.A_max, 0.0, 2.0),
        np.clip(np.asarray(e_tx, float) / e_ref, 0.0, 2.0),
        np.asarray(susp, float),
        np.asarray(k, float) / sc.K_MAX,
        np.clip(np.asarray(budget_left_s, float) / sc.t_auth_round,
                0.0, float(sc.K_MAX + 1)) / (sc.K_MAX + 1),
    ], axis=-1)


def tx_energy(sc, d):
    """Energie de transmission d'un rapport sur une liaison de longueur d."""
    return sc.pkt_bits * (sc.eps_tx + sc.eps_amp_fs * np.asarray(d, float) ** 2)
