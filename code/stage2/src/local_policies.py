"""Politiques locales comparables (A a E).

Toutes exposent la meme interface que `AgenticDQN.batch_actions` et
recoivent EXACTEMENT les memes observables :

    d        distance de liaison normalisee
    z        statistique d'anomalie observee
    aoi      age de l'information
    e        energie de transmission
    susp     suspicion locale CAUSALE (prefixe des rangs TDMA anterieurs)
    k        tours de re-authentification deja depenses

Actions : 0 = attendre, 1 = transmettre, 2 = re-authentifier, 3 = deleguer.

Le DROIT d'authentifier localement en deconnexion est un parametre du
scenario (`local_auth`), jamais une propriete de la politique : c'est le
correctif P4. En v2 ce droit etait accorde si et seulement si un objet DQN
etait present, ce qui confondait « l'apprentissage aide » avec
« l'authentification locale est autorisee ».
"""
import numpy as np


class _Base:
    """Interface commune. `name` sert de cle dans les resultats."""
    name = "base"
    #: le droit d'authentifier localement, accorde de facon identique a
    #: toutes les politiques sauf E, qui est la reference conservatrice.
    local_auth = True

    def batch_actions(self, sc, assign, aoi, e_sensor, z_obs, k_reauth,
                      rp_susp, per_sensor=False):
        raise NotImplementedError

    @staticmethod
    def _susp(rp_susp, assign, per_sensor):
        return rp_susp if per_sensor else rp_susp[assign]


class PolicyE_RejectWhenDisconnected(_Base):
    """E — reference conservatrice : aucun droit d'authentification locale.

    La politique elle-meme transmet toujours ; c'est la CAPACITE qui est
    retiree. C'est le comportement de v2 pour toute variante sans DQN.
    """
    name = "E_reject_disconnected"
    local_auth = False

    def batch_actions(self, sc, assign, aoi, e_sensor, z_obs, k_reauth,
                      rp_susp, per_sensor=False):
        return np.ones(sc.N, dtype=int)


class PolicyD_StoreAndForward(_Base):
    """D — stockage et validation differee.

    Le lot est transporte a bord et valide au retour : aucun tour de
    re-authentification n'est depense en vol. La capacite d'admission en
    deconnexion est accordee, sans condition sur k.
    """
    name = "D_store_forward"
    local_auth = True
    unconditional = True      # admission sans exiger k > 0

    def batch_actions(self, sc, assign, aoi, e_sensor, z_obs, k_reauth,
                      rp_susp, per_sensor=False):
        return np.ones(sc.N, dtype=int)


class PolicyB_DeterministicLocal(_Base):
    """B — politique locale deterministe, meme detecteur, seuil de validation.

    Re-authentifie quand la suspicion locale causale depasse `theta` et que
    le budget n'est pas epuise ; transmet sinon. `theta` est choisi sur le
    bloc DEV, jamais sur le test.
    """
    name = "B_deterministic_local"

    def __init__(self, theta: float = 0.5):
        self.theta = float(theta)

    def batch_actions(self, sc, assign, aoi, e_sensor, z_obs, k_reauth,
                      rp_susp, per_sensor=False):
        susp = self._susp(rp_susp, assign, per_sensor)
        k = np.asarray(k_reauth)[assign] if np.ndim(k_reauth) == 1 \
            and len(k_reauth) == sc.M else np.asarray(k_reauth)
        a = np.ones(sc.N, dtype=int)
        a[(susp > self.theta) & (k < sc.K_MAX)] = 2
        return a


class PolicyC_AdaptiveReauth(_Base):
    """C — regle de re-authentification adaptative.

    Comme B, mais la decision tient compte de la marge du capteur au seuil :
    un `z` proche du seuil justifie une observation de plus, un `z` tres
    au-dessous ou tres au-dessus non. Aucun apprentissage.
    """
    name = "C_adaptive_reauth"

    def __init__(self, theta: float = 0.5, margin: float = 0.6):
        self.theta = float(theta)
        self.margin = float(margin)

    def batch_actions(self, sc, assign, aoi, e_sensor, z_obs, k_reauth,
                      rp_susp, per_sensor=False):
        susp = self._susp(rp_susp, assign, per_sensor)
        k = np.asarray(k_reauth)[assign] if np.ndim(k_reauth) == 1 \
            and len(k_reauth) == sc.M else np.asarray(k_reauth)
        tau_i = 0.5 * (sc.tau_lo + sc.tau_hi)
        borderline = np.abs(np.asarray(z_obs) - tau_i) < self.margin
        a = np.ones(sc.N, dtype=int)
        a[(borderline | (susp > self.theta)) & (k < sc.K_MAX)] = 2
        return a


class PolicyA_DQN(_Base):
    """A — DQN corrige. Enveloppe une instance `AgenticDQN` deja entrainee."""
    name = "A_dqn"

    def __init__(self, dqn):
        self.dqn = dqn

    def batch_actions(self, sc, assign, aoi, e_sensor, z_obs, k_reauth,
                      rp_susp, per_sensor=False):
        return self.dqn.batch_actions(sc, assign, aoi, e_sensor, z_obs,
                                      k_reauth, rp_susp,
                                      per_sensor=per_sensor)


ALL_POLICIES = ("A_dqn", "B_deterministic_local", "C_adaptive_reauth",
                "D_store_forward", "E_reject_disconnected")
