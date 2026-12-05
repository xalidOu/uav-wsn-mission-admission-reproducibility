"""Politiques A a E branchees sur le moteur evenementiel unique.

Interface : `decide(sc, ctx) -> action`, ou `ctx` porte EXACTEMENT les
observables disponibles a l'instant de la decision, construites par
`observations.obs_vector`. Aucune politique n'accede a autre chose.

Actions : 0 attendre · 1 transmettre · 2 re-authentifier · 3 deleguer.

Les CAPACITES (droit d'admettre en deconnexion, validation differee) sont
portees par `mission_sim.Capabilities`, jamais par la politique. Chaque
politique declare seulement les capacites qu'elle SUPPOSE, afin que le
pilote les accorde explicitement et de facon identique.
"""
import numpy as np
from observations import obs_vector
from mission_sim import Capabilities

STAY, TRANSMIT, REAUTH, OFFLOAD = 0, 1, 2, 3


class _Policy:
    name = "base"
    #: capacites que le pilote doit accorder a cette politique
    caps = Capabilities.local_with_reauth()

    def decide(self, sc, ctx):
        raise NotImplementedError


class E_RejectWhenDisconnected(_Policy):
    """E — reference conservatrice. La CAPACITE est retiree, pas la decision."""
    name = "E_reject_disconnected"
    caps = Capabilities.none()

    def decide(self, sc, ctx):
        return TRANSMIT


class D_StoreAndForward(_Policy):
    """D — validation differee : admission sans exiger de tour en vol."""
    name = "D_store_forward"
    caps = Capabilities.deferred_validation()

    def decide(self, sc, ctx):
        return TRANSMIT


class B_DeterministicLocal(_Policy):
    """B — regle deterministe sur la suspicion locale causale."""
    name = "B_deterministic_local"

    def __init__(self, theta=0.5):
        self.theta = float(theta)

    def decide(self, sc, ctx):
        # M1c : ne demander un tour que s'il est finançable. Les
        # comparateurs voient la MEME observation que la politique apprise.
        if (ctx["susp"] > self.theta and ctx["k"] < sc.K_MAX
                and ctx["budget_left_s"] >= sc.t_auth_round):
            return REAUTH
        return TRANSMIT


class C_AdaptiveReauth(_Policy):
    """C — comme B, plus une marge au seuil de decision."""
    name = "C_adaptive_reauth"

    def __init__(self, theta=0.5, margin=0.6):
        self.theta = float(theta)
        self.margin = float(margin)

    def decide(self, sc, ctx):
        tau_mid = 0.5 * (sc.tau_lo + sc.tau_hi)
        borderline = abs(ctx["z"] - tau_mid) < self.margin
        if ((borderline or ctx["susp"] > self.theta)
                and ctx["k"] < sc.K_MAX
                and ctx["budget_left_s"] >= sc.t_auth_round):
            return REAUTH
        return TRANSMIT


class A_DQN(_Policy):
    """A — DQN, re-entraine sur les observations du moteur (P16)."""
    name = "A_dqn"

    def __init__(self, dqn):
        self.dqn = dqn

    def decide(self, sc, ctx):
        s = obs_vector(sc, ctx["d"], ctx["z"], ctx["age_s"], ctx["e_tx"],
                       ctx["susp"], ctx["k"], ctx["budget_left_s"])
        # P4 : OFFLOAD exclue de l'exploitation
        q = self.dqn.q_values(s[None, :])[0][:self.dqn.N_ACTIONS_USED]
        return int(np.argmax(q))


ORDER = ("A_dqn", "B_deterministic_local", "C_adaptive_reauth",
         "D_store_forward", "E_reject_disconnected")
