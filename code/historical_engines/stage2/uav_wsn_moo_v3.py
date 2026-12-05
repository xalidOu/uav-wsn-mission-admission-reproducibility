"""
UAV-assisted WSN — Security-aware multi-objective optimization (v2)
====================================================================
Extends v1 (uav_wsn_moo.py) to match the locked contribution
(step1_contribution_lock.md):

  - 5 objectives: f1 response time, f2 operational cost, f3 -accuracy,
                  f4 -cyber_resilience (Decision C2 = min of three),
                  f5 energy
  - Post-earthquake damage layer (Decision A2 = injected quake overlay)
  - Attack model: configurable spoofing intensity + jamming density
  - Lightweight agentic per-UAV DQN inner loop (numpy MLP, pre-trained)
  - Proof-of-Resilience consensus computation for f4 sub-metric s3
  - Same four NSGA-III enhancements as v1 + same ablation harness

Target venue: Ad Hoc Networks (Elsevier).
Depends on: pymoo>=0.6, numpy, scipy, matplotlib, pandas
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats as scstats
from scipy.spatial.distance import cdist

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.algorithms.moo.ctaea import CTAEA
from pymoo.core.callback import Callback
from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation
from pymoo.core.problem import ElementwiseProblem
from pymoo.core.sampling import Sampling
from pymoo.indicators.hv import HV
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.optimize import minimize
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.util.ref_dirs import get_reference_directions
from pymoo.config import Config

Config.warnings['not_compiled'] = False


# ============================================================================
# 1. Post-earthquake scenario with attack model
# ============================================================================
@dataclass
class QuakeScenario:
    """Scenario for post-earthquake UAV-assisted WSN with cyber-attack overlay.

    Decision A2 (Hangzhou base + injected quake layer):
      - `quake_epicenter`  centre of damage (metres in area frame)
      - `quake_radius`     radius of severe damage (metres)
      - `destroyed_rp_frac` fraction of RPs killed by the quake
      - `rubble_blocks`     list of (cx, cy, r) impassable-to-UAV zones

    Cyber attack model:
      - `spoofing_intensity` in [0, 1]  fraction of sensor packets targeted
      - `jamming_density`    in [0, 1]  fraction of RPs jammed
      - `n_attackers`        number of adversary nodes injected
    """
    # WSN topology — post-earthquake district. The surviving node density is
    # deliberately low: the quake decimates the WSN, so 120 live sensors over
    # 100 km^2 is the realistic regime, not a modelling shortcut.
    N: int = 120
    M: int = 30
    K_uav: int = 4              # fleet size (a FANET needs more than one node)
    area_size: float = 10000.0
    R_max: float = 2000.0

    # UAV kinematics + power model (Zeng et al. 2019 rotary wing)
    h_uav: float = 120.0        # altitude drives the LoS probability
    v_uav: float = 15.0
    P_hover: float = 168.0
    P_fly: float = 110.0
    E_uav_max: float = 250e3

    # ---- Air-to-ground radio (Al-Hourani et al. 2014, urban) --------------
    # Free-space Friis over a 2 km ground link is not a defensible channel
    # for a collapsed urban district: at 120 m altitude the elevation angle
    # to a node 2 km away is 3.4 degrees, so the link is NLoS essentially
    # always. The LoS-probability model is the standard for UAV-assisted
    # networks and is what makes range emerge from the link budget instead
    # of being asserted.
    f_c: float = 2.4e9          # ISM band (Hz)
    B_hz: float = 1e6           # channel bandwidth
    P_tx_dbm: float = 0.0       # sensor transmit power (1 mW)
    NF_db: float = 6.0          # receiver noise figure
    a_los: float = 9.61         # urban environment constants
    b_los: float = 0.16
    eta_los_db: float = 1.0     # excess loss, LoS
    eta_nlos_db: float = 20.0   # excess loss, NLoS
    jam_excess_db: float = 15.0  # jammer power above the thermal floor
    min_rate_bps: float = 5e3   # below this the link is unusable
    # Payload: post-earthquake nodes report a compressed image or a burst of
    # seismic waveform, not a 4000-bit scalar. This is what makes hover time
    # a real decision instead of a decorative one.
    pkt_bits: int = 200_000
    eps_tx: float = 50e-9       # sensor TX electronics (J/bit)
    eps_amp_fs: float = 10e-12  # amplifier (J/bit/m^2)

    # QoS thresholds — scaled to a 10 km district, where a 30 s deadline
    # would be unmeetable by any vehicle and would turn f1 into a pure
    # lateness counter.
    # Calibrated on the fleet scenario: the sector-dispatch heuristic leaves
    # 31.6 % of critical nodes late at this deadline, so the feasible region
    # is non-empty but the optimiser has to beat the heuristic to enter it.
    A_max: float = 900.0        # AoI deadline for critical sensors (s)
    late_frac_max: float = 0.30  # tolerated share of critical nodes past it
    trust_min: float = 0.4      # min trust to serve high-priority packets

    # Operational cost coefficients ($)
    c_uav_hour: float = 40.0    # UAV rental $/h
    c_edge_pkt: float = 1e-4    # edge compute $/packet
    c_auth: float = 5e-5        # authentication overhead $/handshake

    # Post-earthquake damage layer (Decision A2). Epicentre and radius are
    # resolved from `area_size` in realize() unless the caller overrides them.
    quake_epicenter: Optional[tuple] = None
    quake_radius: Optional[float] = None
    destroyed_rp_frac: float = 0.20
    rubble_blocks: list = field(default_factory=list)   # [(cx, cy, r), ...]

    # Cyber-attack model
    spoofing_intensity: float = 0.10   # 10% of packets targeted
    jamming_density: float = 0.15      # 15% of RPs jammed
    n_attackers: int = 5

    # ---- FANET: the air-to-air network the paper is named after ----------
    # Without inter-UAV links there is no ad hoc network at all, only K
    # independent tours, and the consensus latency is a formula rather than
    # a measurement. Air-to-air links are clear LoS, so a plain free-space
    # budget applies with the UAV radio's higher transmit power.
    P_tx_uav_dbm: float = 20.0      # UAV radio, 100 mW
    # Sensitivity is set so the air-to-air range (~3.1 km) is comparable to
    # the inter-UAV spacing of a 4-drone fleet over a 10 km district. At
    # -95 dBm the range reached 5.6 km, every drone saw the base directly,
    # the graph diameter was 1 hop and the "ad hoc network" was a star.
    fanet_sens_dbm: float = -90.0   # receiver sensitivity
    hop_delay_s: float = 0.010      # per-hop ledger propagation
    n_time_samples: int = 8         # snapshots used to track connectivity

    # PoR consensus
    por_quorum: float = 2.0 / 3.0

    # Intrusion-detection model (observable evidence, no oracle)
    K_MAX: int = 4          # max re-authentication rounds per sensor
    sep_near: float = 3.2   # z-separation when the adversary is adjacent
    sep_far: float = 1.4    # z-separation when the adversary is far away
    jam_noise_gain: float = 1.6   # IDS noise inflation on a jammed RP
    tau_lo: float = 0.4     # detection-threshold gene lower bound (z units)
    tau_hi: float = 3.4     # detection-threshold gene upper bound (z units)
    t_auth_round: float = 0.35    # wall-clock cost of one re-auth round (s)
    rp_trust_ratio: float = 0.5   # min local pass-rate for an RP to be trusted

    seed: int = 42

    def realize(self) -> "QuakeScenario":
        rng = np.random.default_rng(self.seed)

        # damage geometry scales with the area unless explicitly given
        if self.quake_epicenter is None:
            self.quake_epicenter = (0.5 * self.area_size, 0.5 * self.area_size)
        if self.quake_radius is None:
            self.quake_radius = 0.30 * self.area_size

        # sensor + RP positions
        self.sensor_xy = rng.uniform(0, self.area_size, size=(self.N, 2))
        self.rp_xy = rng.uniform(0, self.area_size, size=(self.M, 2))
        self.base_xy = np.array([0.0, 0.0])

        # priority weights (1..5) — proxy for medical urgency in quake response
        self.priority = rng.integers(1, 6, size=self.N).astype(float)

        # -- quake damage overlay -------------------------------------------
        cx, cy = self.quake_epicenter
        d_epi_rp = np.hypot(self.rp_xy[:, 0] - cx, self.rp_xy[:, 1] - cy)
        # RPs inside quake radius are candidates for destruction
        candidates = np.where(d_epi_rp <= self.quake_radius)[0]
        n_kill = int(np.floor(self.destroyed_rp_frac * self.M))
        if len(candidates) >= n_kill and n_kill > 0:
            self.destroyed_rp = set(rng.choice(candidates, size=n_kill,
                                               replace=False).tolist())
        else:
            self.destroyed_rp = set(candidates.tolist()[:n_kill])
        # generate a small set of rubble blocks if user did not supply
        if not self.rubble_blocks:
            n_rub = 3
            self.rubble_blocks = [
                (float(rng.uniform(cx - self.quake_radius,
                                    cx + self.quake_radius)),
                 float(rng.uniform(cy - self.quake_radius,
                                    cy + self.quake_radius)),
                 float(rng.uniform(0.03, 0.08) * self.area_size))
                for _ in range(n_rub)
            ]

        # -- attacker positions ---------------------------------------------
        # attackers cluster near destroyed infrastructure (worst case)
        self.attacker_xy = np.column_stack([
            rng.normal(cx, self.quake_radius / 2.0, size=self.n_attackers),
            rng.normal(cy, self.quake_radius / 2.0, size=self.n_attackers),
        ])

        # -- jammed RPs (drawn from surviving RPs) --------------------------
        surviving = [m for m in range(self.M) if m not in self.destroyed_rp]
        n_jam = int(np.floor(self.jamming_density * len(surviving)))
        self.jammed_rp = set(rng.choice(surviving,
                                        size=n_jam,
                                        replace=False).tolist())

        # -- spoofed sensor mask --------------------------------------------
        n_spoof = int(np.floor(self.spoofing_intensity * self.N))
        self.spoofed_sensors = set(rng.choice(self.N,
                                              size=n_spoof,
                                              replace=False).tolist())

        # distance matrices
        self.D = cdist(self.sensor_xy, self.rp_xy)          # sensor-to-RP
        self.D_rp = cdist(self.rp_xy, self.rp_xy)           # RP-to-RP
        self.D_att_rp = cdist(self.attacker_xy, self.rp_xy) # attacker-to-RP
        self.D_att_sensor = cdist(self.sensor_xy, self.attacker_xy)

        # -- air-to-ground link budget --------------------------------------
        # Geometry is fixed once the scenario is realised, so every rate is
        # precomputed here: the fitness function then costs no radio maths.
        d3 = np.sqrt(self.D ** 2 + self.h_uav ** 2)
        theta = np.degrees(np.arctan2(self.h_uav, np.maximum(self.D, 1.0)))
        p_los = 1.0 / (1.0 + self.a_los
                       * np.exp(-self.b_los * (theta - self.a_los)))
        fspl = (20 * np.log10(np.maximum(d3, 1.0))
                + 20 * np.log10(self.f_c)
                + 20 * np.log10(4 * np.pi / 3e8))
        pl_db = fspl + p_los * self.eta_los_db + (1 - p_los) * self.eta_nlos_db
        noise_dbm = -174.0 + 10 * np.log10(self.B_hz) + self.NF_db
        snr_db = self.P_tx_dbm - pl_db - noise_dbm
        # A jammer raises the floor: SINR = S / (N + I), not "the RP is gone".
        deg_db = 10 * np.log10(1.0 + 10 ** (self.jam_excess_db / 10.0))
        jam_col = np.array([m in self.jammed_rp for m in range(self.M)])
        sinr_db = np.where(jam_col[None, :], snr_db - deg_db, snr_db)
        self.p_los = p_los
        self.link_rate = self.B_hz * np.log2(1.0 + 10 ** (sinr_db / 10.0))
        # seconds of airtime one report needs on each sensor-RP link
        with np.errstate(divide="ignore"):
            self.tx_time = np.where(self.link_rate >= self.min_rate_bps,
                                    self.pkt_bits / np.maximum(
                                        self.link_rate, 1e-9), np.inf)

        # -- FANET range from the air-to-air budget (free space, LoS) -------
        # d such that P_tx - FSPL(d) = sensitivity
        margin = self.P_tx_uav_dbm - self.fanet_sens_dbm
        self.R_fanet = float(10 ** ((margin - 20 * np.log10(self.f_c)
                                     - 20 * np.log10(4 * np.pi / 3e8)) / 20.0))

        # -- observable intrusion evidence (NO ground-truth leakage) ---------
        # Each packet carries an anomaly statistic z built from observable
        # PHY/MAC quantities (link-budget residual between the declared
        # position and the measured RSSI, plus inter-arrival jitter) — the
        # standard RSSI-based spoofing-detection signal in WSN.
        #
        #   genuine node : z ~ N(0, sigma^2)
        #   spoofed node : z ~ N(delta_i, sigma^2)
        #
        # The separation delta_i is LARGER when the adversary sits close to
        # the victim (coherent, high-power injection is easier to distinguish
        # from the legitimate link budget) and SMALLER far away, where the
        # forged packet is nearly indistinguishable from a weak legitimate
        # one. Detection is therefore a genuine statistical test, never an
        # oracle: the ground-truth set `spoofed_sensors` is used ONLY to
        # score the outcome afterwards, never to take the decision.
        d_att_min = self.D_att_sensor.min(axis=1)
        prox = np.clip(d_att_min / (0.5 * self.area_size), 0.0, 1.0)
        sep = self.sep_far + (self.sep_near - self.sep_far) * (1.0 - prox)
        is_spoofed = np.zeros(self.N, dtype=bool)
        is_spoofed[list(self.spoofed_sensors)] = True
        self.is_spoofed = is_spoofed
        self.z_sep = np.where(is_spoofed, sep, 0.0)

        # Pre-drawn measurement noise: column k holds the mean of the first
        # (k+1) independent observations, i.e. sd = 1/sqrt(k+1). Fixing the
        # draw makes the fitness deterministic — mandatory for a meaningful
        # Pareto front (a noisy objective breaks non-dominated sorting).
        raw = rng.normal(0.0, 1.0, size=(self.N, self.K_MAX + 1))
        self.z_noise_cummean = np.cumsum(raw, axis=1) / np.arange(
            1, self.K_MAX + 2)[None, :]

        return self

    def resample_attack(self, rng_seed: int) -> "QuakeScenario":
        """Same topology and same damage, a FRESH attack realisation.

        Optimising and scoring on one and the same attack draw lets the
        search reverse-engineer the attacker set from the fitness value —
        training on the test set. Held-out realisations keep the topology,
        the destroyed and jammed RPs and every distance matrix identical,
        and redraw only the adversary: attacker positions, the spoofed
        subset, and the measurement noise. A posture that only works on the
        draw it was tuned on will visibly fail here.
        """
        import copy
        sc = copy.copy(self)
        rng = np.random.default_rng(rng_seed)
        cx, cy = self.quake_epicenter
        sc.attacker_xy = np.column_stack([
            rng.normal(cx, self.quake_radius / 2.0, size=self.n_attackers),
            rng.normal(cy, self.quake_radius / 2.0, size=self.n_attackers)])
        n_spoof = int(np.floor(self.spoofing_intensity * self.N))
        sc.spoofed_sensors = set(rng.choice(self.N, size=n_spoof,
                                            replace=False).tolist())
        sc.D_att_rp = cdist(sc.attacker_xy, self.rp_xy)
        sc.D_att_sensor = cdist(self.sensor_xy, sc.attacker_xy)
        prox = np.clip(sc.D_att_sensor.min(axis=1) / (0.5 * self.area_size),
                       0.0, 1.0)
        sep = self.sep_far + (self.sep_near - self.sep_far) * (1.0 - prox)
        is_spoofed = np.zeros(self.N, dtype=bool)
        is_spoofed[list(sc.spoofed_sensors)] = True
        sc.is_spoofed = is_spoofed
        sc.z_sep = np.where(is_spoofed, sep, 0.0)
        raw = rng.normal(0.0, 1.0, size=(self.N, self.K_MAX + 1))
        sc.z_noise_cummean = np.cumsum(raw, axis=1) / np.arange(
            1, self.K_MAX + 2)[None, :]
        return sc

    def anomaly_score(self, k_rounds: np.ndarray,
                      jam_factor: np.ndarray) -> np.ndarray:
        """Observed anomaly statistic after `k_rounds` re-authentications.

        `jam_factor` inflates the measurement noise for sensors attached to
        a jammed RP: jamming degrades the IDS itself, which is the realistic
        coupling between the comms layer and the security layer.
        """
        k = np.clip(k_rounds, 0, self.K_MAX).astype(int)
        noise = self.z_noise_cummean[np.arange(self.N), k]
        return self.z_sep + noise * jam_factor

    def config_fingerprint(self) -> tuple:
        """P7 (v3): every scenario field a cached policy could depend on."""
        from dataclasses import fields as _f
        return tuple(sorted(
            (fl.name, float(v) if isinstance(v, (int, float, bool)) else str(v))
            for fl in _f(self)
            for v in [getattr(self, fl.name)]
            if isinstance(v, (int, float, bool, str))))

    # ---- helpers used by the fitness function ------------------------------
    def rp_alive_mask(self) -> np.ndarray:
        return np.array([m not in self.destroyed_rp for m in range(self.M)])

    def rp_operational_mask(self) -> np.ndarray:
        """Alive, i.e. not destroyed by the quake.

        Jamming no longer removes an RP from service. A jammer raises the
        noise floor, which cuts the achievable rate and degrades the
        intrusion detector — it does not unplug the relay. The effect is
        carried by `link_rate` and by the IDS noise gain instead.
        """
        return np.array([m not in self.destroyed_rp for m in range(self.M)])


# ============================================================================
# 2. Lightweight agentic DQN inner loop (numpy MLP, pre-trained)
# ============================================================================
class AgenticDQN:
    """Per-UAV tactical policy: a genuine DQN (replay buffer + target net).

    Rationale (paper §3.3.2): NSGA-III owns the strategic decisions
    (assignment / tour / hover / security posture); the DQN owns the
    tactical, per-round decision for each sensor under uncertainty:

        0 = stay      hold the packet one more round
        1 = transmit  send now through the assigned RP
        2 = reauth    spend one extra authentication round to refine the
                      anomaly statistic before committing
        3 = offload   deliver through an edge node, bypassing the RP

    OBSERVABILITY CONTRACT — the state vector contains only quantities a
    real node can measure. The ground-truth spoofing set never enters the
    state; it appears solely in the training reward, which is the
    environment's signal, not the agent's input. This is what makes the
    learned behaviour a detection policy rather than a lookup of the
    answer.

        s = [ d/R_max,           link distance to assigned RP
              z/tau_hi,          observed anomaly statistic (IDS output)
              AoI/A_max,         freshness pressure
              e/e_ref,           transmission energy pressure
              1 - RP pass rate,  local suspicion of the receiving RP
              k/K_MAX ]          re-auth rounds already spent

    Because `reauth` pays off only at a later step (it buys information
    that improves a subsequent transmit/drop decision), the problem is
    genuinely sequential and gamma > 0 is justified — this is a DQN, not a
    contextual bandit.

    Architecture: 6 - 32 - 32 - 4 (tanh), Adam, replay 4096, batch 64,
    target network synced every 50 updates.
    """

    STATE_DIM = 7   # M1c : + budget de presence restant
    N_ACTIONS = 4   # 0=stay, 1=transmit, 2=reauth, 3=offload
    #: P4 : nombre d'actions REALISABLES. OFFLOAD (3) est exclue de toute
    #: la chaine -- exploration, exploitation ET calcul de la cible. La
    #: sortie du reseau garde 4 unites pour ne pas invalider les poids
    #: existants, mais l'indice 3 n'est jamais selectionne ni maximise.
    N_ACTIONS_USED = 3
    HIDDEN = 32

    def __init__(self, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.rng = rng
        h = self.HIDDEN
        self.W1 = rng.normal(0, 1.0 / np.sqrt(self.STATE_DIM),
                             size=(self.STATE_DIM, h))
        self.b1 = np.zeros(h)
        self.W2 = rng.normal(0, 1.0 / np.sqrt(h), size=(h, h))
        self.b2 = np.zeros(h)
        self.W3 = rng.normal(0, 1.0 / np.sqrt(h), size=(h, self.N_ACTIONS))
        self.b3 = np.zeros(self.N_ACTIONS)
        self._sync_target()
        self._m = [np.zeros_like(p) for p in self._params()]
        self._v = [np.zeros_like(p) for p in self._params()]
        self._t = 0

    # ---- plumbing ---------------------------------------------------------
    def _params(self):
        return [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]

    def _sync_target(self):
        self.tW1, self.tb1 = self.W1.copy(), self.b1.copy()
        self.tW2, self.tb2 = self.W2.copy(), self.b2.copy()
        self.tW3, self.tb3 = self.W3.copy(), self.b3.copy()

    def q_values(self, s: np.ndarray) -> np.ndarray:
        """Batched forward pass. Accepts (D,) or (B, D)."""
        s = np.atleast_2d(s)
        h1 = np.tanh(s @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        return h2 @ self.W3 + self.b3

    def _q_target(self, s: np.ndarray) -> np.ndarray:
        h1 = np.tanh(s @ self.tW1 + self.tb1)
        h2 = np.tanh(h1 @ self.tW2 + self.tb2)
        return h2 @ self.tW3 + self.tb3

    def act(self, s: np.ndarray, eps: float = 0.0) -> int:
        """P4 : selection restreinte aux actions realisables."""
        if self.rng.random() < eps:
            return int(self.rng.integers(self.N_ACTIONS_USED))
        return int(np.argmax(self.q_values(s)[0][:self.N_ACTIONS_USED]))

    def _adam(self, grads, lr: float = 1e-3,
              b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8):
        self._t += 1
        for i, (p, g) in enumerate(zip(self._params(), grads)):
            self._m[i] = b1 * self._m[i] + (1 - b1) * g
            self._v[i] = b2 * self._v[i] + (1 - b2) * (g * g)
            m_hat = self._m[i] / (1 - b1 ** self._t)
            v_hat = self._v[i] / (1 - b2 ** self._t)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def _learn(self, batch, gamma: float, lr: float):
        S, A, R, S2, DONE = batch
        q = self.q_values(S)                       # (B, A)
        q_sel = q[np.arange(len(A)), A]
        # P4 : la cible ne doit pas maximiser sur une action irrealisable.
        # Sans ce masque, une valeur Q elevee sur OFFLOAD se propageait dans
        # y et donc dans l'apprentissage, alors que l'action ne peut jamais
        # etre jouee.
        q_next = self._q_target(S2)[:, :self.N_ACTIONS_USED].max(axis=1)
        y = R + gamma * q_next * (1.0 - DONE)
        B = len(A)
        dq = np.zeros_like(q)
        dq[np.arange(B), A] = 2.0 * (q_sel - y) / B
        h1 = np.tanh(S @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        dW3 = h2.T @ dq;  db3 = dq.sum(axis=0)
        dh2 = (dq @ self.W3.T) * (1 - h2 ** 2)
        dW2 = h1.T @ dh2; db2 = dh2.sum(axis=0)
        dh1 = (dh2 @ self.W2.T) * (1 - h1 ** 2)
        dW1 = S.T @ dh1;  db1 = dh1.sum(axis=0)
        self._adam([dW1, db1, dW2, db2, dW3, db3], lr=lr)
        return float(np.mean((q_sel - y) ** 2))

    # ---- observation builders -------------------------------------------
    @staticmethod
    def rp_suspicion(pass_rate: np.ndarray) -> np.ndarray:
        """P8 (v3): the ONLY admissible definition of local suspicion.

        v2 used `1 - pass_rate` at inference but a function of the
        ground-truth `jammed_rp` set during training, so the agent learned
        on an oracle feature and acted on an observable one -- a leak and a
        train/deploy distribution mismatch at the same time.
        """
        return 1.0 - np.asarray(pass_rate, dtype=float)

    # ---- state construction (shared by training and inference) ------------
    @staticmethod
    def _state(sc, d, z, aoi, e, rp_susp, k):
        return np.stack([
            np.clip(d / sc.R_max, 0.0, 2.0),
            np.clip(z / sc.tau_hi, -1.5, 2.5),
            np.clip(aoi / sc.A_max, 0.0, 2.0),
            np.clip(e / (sc.pkt_bits * sc.eps_amp_fs * sc.R_max ** 2), 0.0, 2.0),
            rp_susp,
            k / sc.K_MAX,
        ], axis=-1)

    # ---- training ---------------------------------------------------------
    def pretrain(self, sc: QuakeScenario, episodes: int = 400,
                 gamma: float = 0.9, eps_start: float = 1.0,
                 eps_end: float = 0.05, batch_size: int = 64,
                 buffer_cap: int = 4096, target_sync: int = 50,
                 lr: float = 2e-3, horizon: int = 4):
        """Offline DQN training on the sensor-level MDP of this scenario.

        Each episode follows one sensor over at most `horizon` collection
        rounds. The environment knows whether the node is spoofed and pays
        the agent accordingly; the agent only ever sees the observable
        state above.
        """
        rng = self.rng
        buf_s = np.zeros((buffer_cap, self.STATE_DIM))
        buf_s2 = np.zeros((buffer_cap, self.STATE_DIM))
        buf_a = np.zeros(buffer_cap, dtype=int)
        buf_r = np.zeros(buffer_cap)
        buf_d = np.zeros(buffer_cap)
        n_stored = 0
        ptr = 0
        eps_sched = np.linspace(eps_start, eps_end, episodes)
        op_mask = sc.rp_operational_mask()
        jammed = np.array([m in sc.jammed_rp for m in range(sc.M)])
        # P8 (v3): per-RP pass rate under a mid-range threshold, i.e. the
        # same observable the deployed policy is fed. `jammed` survives
        # ONLY to inflate the measurement noise, exactly as the physical
        # channel does -- it never reaches the agent's input.
        tau_mid = 0.5 * (sc.tau_lo + sc.tau_hi)
        _z0 = sc.anomaly_score(np.zeros(sc.N, dtype=int),
                               np.where(jammed[np.argmin(sc.D, axis=1)],
                                        sc.jam_noise_gain, 1.0))
        _near = np.argmin(sc.D, axis=1)
        _pass = (_z0 <= tau_mid)
        _natt = np.bincount(_near, minlength=sc.M).astype(float)
        _npass = np.bincount(_near, weights=_pass.astype(float),
                             minlength=sc.M)
        train_pass_rate = np.divide(_npass, np.maximum(_natt, 1.0))
        train_rp_susp = AgenticDQN.rp_suspicion(train_pass_rate)

        for ep in range(episodes):
            i = int(rng.integers(0, sc.N))
            m = int(np.argmin(sc.D[i]))            # nearest RP as training RP
            d = float(sc.D[i, m])
            e = sc.pkt_bits * (sc.eps_tx + sc.eps_amp_fs * d ** 2)
            jam = sc.jam_noise_gain if jammed[m] else 1.0
            rp_susp = float(train_rp_susp[m])
            k = 0
            aoi = float(rng.uniform(0.1, 0.7)) * sc.A_max
            spoofed = bool(sc.is_spoofed[i])
            z = float(sc.z_sep[i] + sc.z_noise_cummean[i, k] * jam)
            s = self._state(sc, d, z, aoi, e, rp_susp, k)

            for _ in range(horizon):
                a = self.act(s, eps=eps_sched[ep])
                done = 0.0
                if a == 0:                              # stay
                    r = -0.05
                    aoi += 0.25 * sc.A_max
                elif a == 2:                            # re-authenticate
                    r = -0.12
                    k = min(k + 1, sc.K_MAX)
                    aoi += sc.t_auth_round
                    z = float(sc.z_sep[i] + sc.z_noise_cummean[i, k] * jam)
                elif a == 1:                            # transmit
                    r = (-1.5 if spoofed else 1.0) - 0.25 * (e / (
                        sc.pkt_bits * sc.eps_amp_fs * sc.R_max ** 2))
                    done = 1.0
                else:                                   # offload to edge
                    r = (-1.2 if spoofed else 0.9) - 0.2 + 0.5 * rp_susp
                    done = 1.0
                if aoi > sc.A_max and done == 0.0:      # deadline blown
                    r -= 0.6
                    done = 1.0
                s2 = self._state(sc, d, z, aoi, e, rp_susp, k)
                buf_s[ptr], buf_a[ptr], buf_r[ptr] = s, a, r
                buf_s2[ptr], buf_d[ptr] = s2, done
                ptr = (ptr + 1) % buffer_cap
                n_stored = min(n_stored + 1, buffer_cap)
                s = s2
                if done:
                    break

            if n_stored >= batch_size:
                idx = rng.integers(0, n_stored, size=batch_size)
                self._learn((buf_s[idx], buf_a[idx], buf_r[idx],
                             buf_s2[idx], buf_d[idx]), gamma, lr)
                if self._t % target_sync == 0:
                    self._sync_target()
        return self

    def pretrain_multi(self, scenarios: list, episodes: int = 400, **kw):
        """P10 (v3): fit across several TRAINING scenarios, never the test one."""
        per = max(1, episodes // max(1, len(scenarios)))
        for sc_tr in scenarios:
            self.pretrain(sc_tr, episodes=per, **kw)
        return self

    # ---- inference --------------------------------------------------------
    def batch_actions(self, sc: QuakeScenario, assign: np.ndarray,
                      aoi: np.ndarray, e_sensor: np.ndarray,
                      z_obs: np.ndarray, k_reauth: np.ndarray,
                      rp_susp: np.ndarray,
                      per_sensor: bool = False) -> np.ndarray:
        """Fully vectorised tactical decision for all N sensors.

        `per_sensor=True` means `rp_susp` is already indexed by sensor and
        carries the causal prefix estimate (P9); the legacy per-RP form is
        kept only for the pre-correction comparison.
        """
        d = sc.D[np.arange(sc.N), assign]
        susp = rp_susp if per_sensor else rp_susp[assign]
        S = self._state(sc, d, z_obs, aoi, e_sensor,
                        susp, k_reauth[assign].astype(float))
        # P4 : exploitation restreinte aux actions realisables
        return np.argmax(self.q_values(S)[:, :self.N_ACTIONS_USED],
                         axis=1).astype(int)


# ============================================================================
# 3. Proof-of-Resilience consensus (Ramu et al. style)
# ============================================================================
def detect_and_authenticate(sc: QuakeScenario, assign: np.ndarray,
                            tau: np.ndarray, k_sensor: np.ndarray,
                            served: Optional[np.ndarray] = None) -> dict:
    """Statistical spoofing detection + PoR quorum, driven by the chromosome.

    Two decision variables per RP steer the security layer:
      `tau[m]`      detection threshold in z units (low = suspicious/strict,
                    high = permissive). Strict cuts false negatives but
                    rejects genuine nodes -> accuracy and cost trade-off.
      `k_reauth[m]` number of re-authentication rounds requested from the
                    sensors attached to RP m. Each round is an extra
                    independent observation, so the statistic's standard
                    deviation falls as 1/sqrt(1+k) (sequential detection).
                    Rounds cost money (c_auth), energy and wall-clock time.

    A packet is ACCEPTED iff its observed anomaly statistic falls below the
    threshold of its receiving RP. The ground-truth spoofing set is never
    consulted here — it is only used by the caller to score the outcome.

    PoR layer (Ramu et al. style): each operational RP publishes its local
    pass rate. An RP whose pass rate collapses is itself considered
    compromised or jammed and is excluded from the quorum. The quorum is
    then evaluated over the RPs the solution ACTUALLY uses, which is what
    makes s3 depend on the routing decision rather than on the scenario.
    """
    op_mask = sc.rp_operational_mask()
    jammed = np.array([m in sc.jammed_rp for m in range(sc.M)])

    # per-sensor security parameters (threshold inherited from the RP,
    # re-auth rounds resolved per sensor by the strategic gene + the agent)
    k_i = np.clip(k_sensor, 0, sc.K_MAX).astype(int)
    jam_i = np.where(jammed[assign], sc.jam_noise_gain, 1.0)
    tau_i = tau[assign]

    z = sc.anomaly_score(k_i, jam_i)
    passed = z <= tau_i                      # the detector's verdict
    # A packet the MAC layer never scheduled was never offered to the
    # detector; only served traffic can be judged.
    if served is None:
        served = op_mask[assign]
    accepted = passed & served

    # -- PoR: local pass rate per RP, then trusted-RP set -------------------
    # P5 (v3): only packets the MAC layer actually scheduled produce an
    # observation. v2 counted verdicts on sensors that never transmitted,
    # so the pass rate depended on information the system never acquired.
    observed = served
    n_att = np.bincount(assign, weights=observed.astype(float),
                        minlength=sc.M)
    n_pass = np.bincount(assign, weights=(passed & observed).astype(float),
                         minlength=sc.M)
    used_rp = n_att > 0
    pass_rate = np.divide(n_pass, np.maximum(n_att, 1))
    trusted_rp = used_rp & op_mask & (pass_rate >= sc.rp_trust_ratio)

    n_used = int(used_rp.sum())
    quorum_margin = float(trusted_rp.sum() / n_used) if n_used else 0.0

    # P-dead (v3): v2 computed a log2(k_trusted) ledger latency here that
    # was immediately overwritten by the caller's diameter-based value.
    # Removed rather than left to contradict the manuscript.
    k_trusted = int(trusted_rp.sum())

    return {
        "auth_mask": accepted,
        "passed": passed,            # raw detector verdict, all N sensors
        "observed": observed,        # P4: what the detector actually judged
        "pass_rate": pass_rate,
        "z": z,
        "auth_coverage": float(accepted.mean()),
        "quorum_margin": quorum_margin,
        "trusted_rp": trusted_rp,
        "n_used_rp": n_used,
        "k_trusted": k_trusted,
        "n_auth_rounds": int(k_i.sum()),
    }


# ============================================================================
# 4. Decoder (5-objective encoding)
# ============================================================================
# Chromosome layout (length = N + 5M) — fleet routing AND trust management,
# as promised by the locked contribution (step1_contribution_lock.md §3):
#   x[0:N]        ∈ [0, M)      sensor-to-RP soft assignment    (routing)
#   x[N:N+M]      ∈ [0, 1)      tour priority key per RP        (routing)
#   x[N+M:N+2M]   ∈ [0, 8]      hover time per RP (s)           (sensing)
#   x[N+2M:N+3M]  ∈ [0, 1]      detection threshold gene per RP (trust)
#   x[N+3M:N+4M]  ∈ [0, K_MAX]  re-authentication rounds per RP (trust)
#   x[N+4M:N+5M]  ∈ [0, K_uav)  which UAV of the fleet visits RP m  (FLEET)
#
# The last block is the combinatorial core of the problem: it is the
# fleet-partition decision, and it is what gives the per-UAV agentic layer
# something to arbitrate. With a single UAV there is no FANET and no
# coordination to degrade.
def decode(x: np.ndarray, sc: QuakeScenario, h_max: float = 60.0):
    N, M, K = sc.N, sc.M, sc.K_uav
    assign = np.clip(np.floor(x[:N]).astype(int), 0, M - 1)
    tour_keys = x[N:N + M]
    hover = np.clip(x[N + M:N + 2 * M], 0.0, h_max)
    g_tau = np.clip(x[N + 2 * M:N + 3 * M], 0.0, 1.0)
    tau = sc.tau_lo + (sc.tau_hi - sc.tau_lo) * g_tau
    k_reauth = np.clip(np.round(x[N + 3 * M:N + 4 * M]), 0,
                       sc.K_MAX).astype(int)
    uav_of_rp = np.clip(np.floor(x[N + 4 * M:N + 5 * M]).astype(int), 0, K - 1)
    # one ordered route per UAV, by tour key within its own RP subset
    tours = [np.array([m for m in np.argsort(tour_keys) if uav_of_rp[m] == k],
                      dtype=int) for k in range(K)]
    return assign, tours, hover, tau, k_reauth, uav_of_rp


# ============================================================================
# 5. Five-objective fitness (with attack model + DQN + PoR)
# ============================================================================
def fanet_connectivity(sc: QuakeScenario, timelines: list,
                       t_end: float, query_times) -> dict:
    """Track the flying ad hoc network over the mission.

    `timelines[k]` is the list of (t_arrive, t_depart, xy) legs flown by
    UAV k. The fleet plus the ground base form a graph whose edges are the
    air-to-air links within `R_fanet`. Sampling it through the mission
    gives two things the previous model asserted rather than measured:

      * the share of time each UAV has a multi-hop path back to the base —
        a UAV that has none is operating without central coordination,
        which is exactly the regime the per-UAV agentic policy exists for;
      * the graph diameter in hops, from which the PoR ledger propagation
        delay follows, instead of a fixed log2(k) formula.

    Connectivity is evaluated at the EXACT instants that matter — the times
    at which data is actually collected — plus a coarse grid used only for
    the aggregate statistic. An earlier version sampled a fixed grid and
    mapped each collection onto the nearest sample; the verdict then moved
    with the number of samples (16 vs 8 reversed which variant looked
    better), which is a discretisation artefact, not physics.
    """
    K = sc.K_uav
    grid = np.linspace(0.0, max(t_end, 1e-6), sc.n_time_samples)
    events = np.asarray(query_times, dtype=float)
    query = np.unique(np.concatenate([grid, events]))
    pos = _uav_positions(sc, timelines, query)          # (T, K, 2)

    T = len(query)
    nodes = np.concatenate(
        [np.broadcast_to(sc.base_xy, (T, 1, 2)), pos], axis=1)   # 0 = base
    d = np.linalg.norm(nodes[:, :, None, :] - nodes[:, None, :, :], axis=3)
    adj = (d <= sc.R_fanet) & ~np.eye(K + 1, dtype=bool)[None, :, :]

    # multi-hop reachability from the base, K+1 nodes -> at most K rounds
    reach = adj[:, 0, :].copy()
    hops = np.where(reach, 1, np.iinfo(np.int32).max)
    for h in range(2, K + 1):
        nxt = np.einsum("tij,tj->ti", adj.astype(np.int8),
                        reach.astype(np.int8)) > 0
        newly = nxt & ~reach
        hops = np.where(newly, h, hops)
        reach = reach | nxt
    reach[:, 0] = True
    conn = reach[:, 1:]                                  # per UAV, per time
    finite = hops[:, 1:][conn]

    # P2 (v3): v2 averaged `conn` over a set mixing a uniform grid with
    # irregular collection instants, then called the result a share of
    # time. The two are now reported separately and never conflated.
    is_grid = np.isin(query, grid)
    is_evt = np.isin(query, events) if events.size else np.zeros_like(is_grid)
    conn_time = float(conn[is_grid].mean()) if is_grid.any() else float("nan")
    conn_evt = float(conn[is_evt].mean()) if is_evt.any() else float("nan")

    # P3 (v3): `hops` is a BFS from node 0 (the base), so its maximum is the
    # ECCENTRICITY OF THE BASE, not the graph diameter. v2 called it
    # `diameter_hops` and returned 0 when nothing was reachable, which made
    # a fully partitioned fleet look like a zero-latency ledger. Undefined
    # is now NaN and the caller must decide what to do with it.
    return {
        "query": query,
        "conn_at": conn,
        "conn_time_frac": conn_time,
        "conn_event_frac": conn_evt,
        "base_ecc_hops": float(finite.max()) if finite.size else float("nan"),
        "n_uav_time_unreachable": int((~conn).sum()),
        "fully_partitioned": bool(not conn.any()),
    }


def _uav_positions(sc: QuakeScenario, timelines: list,
                   times: np.ndarray) -> np.ndarray:
    """Vectorised UAV positions: (len(times), K, 2)."""
    T, K = len(times), sc.K_uav
    out = np.broadcast_to(sc.base_xy, (T, K, 2)).copy()
    for k, tl in enumerate(timelines):
        if not tl:
            continue
        ta = np.array([leg[0] for leg in tl])
        td = np.array([leg[1] for leg in tl])
        xy = np.array([leg[2] for leg in tl])
        prev_xy = np.vstack([sc.base_xy[None, :], xy[:-1]])
        prev_t = np.concatenate([[0.0], td[:-1]])
        j = np.searchsorted(td, times, side="left")      # first leg not left
        inflight = j < len(tl)
        jj = np.clip(j, 0, len(tl) - 1)
        frac = np.clip((times - prev_t[jj])
                       / np.maximum(ta[jj] - prev_t[jj], 1e-9), 0.0, 1.0)
        transit = prev_xy[jj] + frac[:, None] * (xy[jj] - prev_xy[jj])
        hovering = times >= ta[jj]
        p = np.where(hovering[:, None], xy[jj], transit)
        # after the last leg the drone flies home.
        # P1 (v3): the return leg takes its physical flight time. v2 used a
        # constant 1 s denominator, so a drone teleported home one second
        # after leaving its last RP and counted as base-connected for the
        # whole return, inflating measured connectivity.
        d_home = float(np.linalg.norm(sc.base_xy - xy[-1]))
        t_home = max(d_home / sc.v_uav, 1e-9)
        home_frac = np.clip((times - td[-1]) / t_home, 0.0, 1.0)
        p_home = xy[-1] + home_frac[:, None] * (sc.base_xy - xy[-1])
        out[:, k, :] = np.where(inflight[:, None], p, p_home)
    return out


def angular_partition(points: np.ndarray, base: np.ndarray, k: int) -> np.ndarray:
    """Split `points` into k balanced angular sectors seen from `base`.

    Fixed 2*pi/k sectors are wrong whenever the base sits at a corner of the
    area: every point then falls inside a single quadrant and one vehicle
    inherits the whole workload. Quantiles of the angle adapt to whatever
    wedge the points actually occupy and keep the sectors balanced.
    """
    if len(points) == 0:
        return np.empty(0, dtype=int)
    rel = points - base
    ang = np.arctan2(rel[:, 1], rel[:, 0])
    order = np.argsort(ang)
    lab = np.empty(len(points), dtype=int)
    lab[order] = np.minimum((np.arange(len(points)) * k) // len(points), k - 1)
    return lab


def _segment_hits_rubble(p1: np.ndarray, p2: np.ndarray,
                         blocks: list) -> bool:
    """Cheap check: segment midpoint inside any rubble disc."""
    mid = 0.5 * (p1 + p2)
    for (cx, cy, r) in blocks:
        if np.hypot(mid[0] - cx, mid[1] - cy) < r:
            return True
    return False


def evaluate_schedule_v2(assign: np.ndarray, tours: list,
                         hover: np.ndarray, sc: QuakeScenario,
                         tau: Optional[np.ndarray] = None,
                         k_reauth: Optional[np.ndarray] = None,
                         dqn: Optional[AgenticDQN] = None,
                         local_auth: Optional[bool] = None,
                         detail: bool = False):
    """Returns F = (f1, f2, f3, f4, f5), all to minimize.

      f1 = weighted response time (AoI × priority) + deadline penalty
      f2 = operational cost ($)
      f3 = -surveillance accuracy (genuine packets actually collected)
      f4 = -cyber_resilience_score (Decision C2: min of three sub-metrics)
      f5 = total energy (J)

    The security posture (`tau`, `k_reauth`) comes from the chromosome; the
    tactical layer (`dqn`) may spend one extra authentication round per
    sensor. Defaults reproduce a permissive, no-re-authentication posture,
    which is what the security-agnostic baselines use.
    """
    if tau is None:
        tau = np.full(sc.M, sc.tau_hi)      # permissive: accept everything
    if k_reauth is None:
        k_reauth = np.zeros(sc.M, dtype=int)
    op_mask = sc.rp_operational_mask()   # alive (jamming is a rate effect)

    # -------- MAC layer: what the hover budget can actually collect --------
    # Each report needs `pkt_bits / rate` seconds of airtime on its link.
    # The UAV serves the nodes attached to an RP in priority order, shortest
    # airtime first among equals, until the hover time is spent. Range is no
    # longer asserted by an R_max constant: a link exists when the budget
    # supports it, and a distant node simply costs more of the hover budget
    # than a close one. This is what makes hover a real decision variable.
    tx = sc.tx_time[np.arange(sc.N), assign]
    served = np.zeros(sc.N, dtype=bool)
    # P9 (v3): the TDMA service rank is what makes causality checkable. A
    # decision taken for the r-th sensor of an RP may only use evidence from
    # ranks < r of that same RP.
    service_rank = np.full(sc.N, -1, dtype=int)
    airtime = np.zeros(sc.M)
    for m in range(sc.M):
        if not op_mask[m]:
            continue
        idx = np.where((assign == m) & np.isfinite(tx))[0]
        if idx.size == 0:
            continue
        order = idx[np.lexsort((tx[idx], -sc.priority[idx]))]
        cum = np.cumsum(tx[order])
        k = int(np.searchsorted(cum, hover[m], side="right"))
        if k:
            served[order[:k]] = True
            service_rank[order[:k]] = np.arange(k)
            airtime[m] = float(cum[k - 1])
    reachable = served

    # -------- fleet tour timing: the K UAVs fly their routes in PARALLEL ----
    # Each drone departs from the base at t = 0, so the mission clock is the
    # slowest route, not the sum. Energy, by contrast, is charged per drone
    # and is what limits how much of the district one drone can cover.
    rp_visit_time = np.full(sc.M, np.inf)
    e_per_uav = np.zeros(sc.K_uav)
    t_per_uav = np.zeros(sc.K_uav)
    timelines = [[] for _ in range(sc.K_uav)]
    uav_of_rp_eff = np.full(sc.M, -1)
    # P6b (v3, corrige): the re-authentication dwell is part of the tour, so
    # it must shift every later leg. A first attempt added it to t_per_uav
    # AFTER the timelines were built, which left positions and connectivity
    # computed from a schedule the vehicle no longer flew. One round is a
    # broadcast handshake covering every sensor at the RP, so the dwell grows
    # with k_m, not with the sensor count.
    k_plan = (np.clip(k_reauth, 0, sc.K_MAX).astype(int)
              if k_reauth is not None else np.zeros(sc.M, dtype=int))
    for k, tour_k in enumerate(tours):
        cur, t, flight_k, dwell_k = sc.base_xy, 0.0, 0.0, 0.0
        for m in tour_k:
            if not op_mask[m]:
                continue
            seg_to = sc.rp_xy[m]
            d = float(np.linalg.norm(seg_to - cur))
            rubble_penalty_s = 5.0 if _segment_hits_rubble(
                cur, seg_to, sc.rubble_blocks) else 0.0
            t += d / sc.v_uav + rubble_penalty_s
            t_arrive = t
            # collection midpoint: authentication runs after the collection
            rp_visit_time[m] = t + hover[m] / 2.0
            dwell_m = hover[m] + sc.t_auth_round * float(k_plan[m])
            t += dwell_m
            timelines[k].append((t_arrive, t, seg_to))
            uav_of_rp_eff[m] = k
            dwell_k += dwell_m
            flight_k += d
            cur = seg_to
        d_home = float(np.linalg.norm(cur - sc.base_xy))
        flight_k += d_home
        t_per_uav[k] = t + d_home / sc.v_uav
        e_per_uav[k] = (sc.P_fly * (flight_k / sc.v_uav)
                        + sc.P_hover * dwell_k)
    total_mission_time_s = float(t_per_uav.max())   # parallel fleet
    e_uav_total = float(e_per_uav.sum())

    # -------- FANET state over the mission ---------------------------------
    visit_times = rp_visit_time[np.isfinite(rp_visit_time)]
    fan = fanet_connectivity(sc, timelines, total_mission_time_s, visit_times)
    # Was the serving UAV linked back to the base at the moment it collected
    # from RP m? If not, that RP's trust decisions had no central validation.
    rp_disconnected = np.zeros(sc.M, dtype=bool)
    for m in range(sc.M):
        k = uav_of_rp_eff[m]
        if k < 0 or not np.isfinite(rp_visit_time[m]):
            continue
        si = int(np.searchsorted(fan["query"], rp_visit_time[m]))
        si = min(si, len(fan["query"]) - 1)
        rp_disconnected[m] = not fan["conn_at"][si, k]

    # P6 (v3): time at which the serving UAV can hand the batch to the base.
    # If it held a path at collection, the batch leaves immediately; if not,
    # it is carried on board and lands with the vehicle. v2 stopped the AoI
    # clock at the RP for every packet, ignoring the return leg it was
    # simultaneously charging in energy and makespan.
    rp_deliver_time = np.full(sc.M, np.inf)
    for m in range(sc.M):
        k = uav_of_rp_eff[m]
        if k < 0 or not np.isfinite(rp_visit_time[m]):
            continue
        rp_deliver_time[m] = (rp_visit_time[m] if not rp_disconnected[m]
                              else t_per_uav[k])

    aoi = np.where(reachable, rp_visit_time[assign], sc.A_max * 3.0)
    aoi_dest = np.where(reachable, rp_deliver_time[assign], sc.A_max * 3.0)
    d_si = sc.D[np.arange(sc.N), assign]
    e_sensor_base = sc.pkt_bits * (sc.eps_tx + sc.eps_amp_fs * d_si ** 2)

    # -------- security pass 1: strategic posture set by the chromosome ------
    k_strategic = k_reauth[assign].astype(int)
    det0 = (detect_and_authenticate(sc, assign, tau, k_strategic, served)
            if dqn is not None else None)

    # P9 (v3): causal suspicion. v2 fed every sensor the pass rate of its
    # RP computed over ALL served sensors, so a decision taken for the first
    # sensor of a hover used verdicts of sensors served later in the same
    # hover -- an observation that does not exist yet at decision time. The
    # prefix estimate below uses only strictly earlier ranks, Laplace
    # smoothed so that the first sensor of an RP gets a neutral 0.5 rather
    # than a free pass.
    def _causal_rp_susp(passed_vec):
        n_prior = np.zeros(sc.N)
        n_pass_prior = np.zeros(sc.N)
        for mm in range(sc.M):
            idx = np.where((assign == mm) & (service_rank >= 0))[0]
            if idx.size == 0:
                continue
            idx = idx[np.argsort(service_rank[idx])]
            pv = passed_vec[idx].astype(float)
            n_prior[idx] = np.arange(idx.size)
            n_pass_prior[idx] = np.concatenate([[0.0], np.cumsum(pv)[:-1]])
        pr = (n_pass_prior + 1.0) / (n_prior + 2.0)      # Laplace
        return AgenticDQN.rp_suspicion(pr)

    # -------- DQN tactical layer -------------------------------------------
    # The agent observes the IDS statistic produced by pass 1 and may spend
    # ONE further authentication round, hold the packet, or route it to the
    # edge. It never observes the ground-truth spoofing set.
    if dqn is None:
        actions = np.ones(sc.N, dtype=int)      # transmit-everything baseline
    else:
        rp_susp_i = _causal_rp_susp(det0["passed"] & det0["observed"])
        actions = dqn.batch_actions(sc, assign, aoi, e_sensor_base,
                                    det0["z"], k_strategic,
                                    rp_susp_i, per_sensor=True)

    a_stay = actions == 0
    a_reauth = actions == 2
    a_offload = actions == 3

    # -------- security pass 2: final verdict after tactical re-auth --------
    k_eff = k_strategic + a_reauth.astype(int)
    det = detect_and_authenticate(sc, assign, tau, k_eff, served)
    accepted = det["auth_mask"]
    # P4 (v3): the RIGHT to authenticate locally while disconnected is a
    # scenario capability, not a property of carrying a DQN object. v2 gave
    # it to any run with `dqn is not None`, so every comparator without a
    # learned policy was also denied the capability, confounding
    # "learning helps" with "local authentication is allowed".
    # P4 (v3): the capability comes from the policy object when it declares
    # one, otherwise from the explicit argument. Any object exposing
    # batch_actions() is accepted -- the DQN has no privileged status.
    if local_auth is None:
        local_auth = getattr(dqn, "local_auth", dqn is not None)
    uncond_admit = bool(getattr(dqn, "unconditional", False))
    served_by_rp = served

    # -------- degraded-coordination regime ---------------------------------
    # This is what the per-UAV agentic policy is FOR. When the serving drone
    # has no path back to the base, the PoR ledger cannot validate its
    # decisions centrally.
    #   * with no local policy, the conservative fallback is to reject the
    #     batch — the data is lost;
    #   * with a local policy, the agent can authenticate on its own
    #     evidence, provided it spent at least one re-authentication round,
    #     but the RP is still kept out of the central quorum.
    # Until the FANET was modelled, central coordination was never degraded,
    # so the agentic layer had nothing to arbitrate and — as measured — no
    # effect on any objective.
    # P3 (v3): the detector's verdict and the network policy are now
    # separate variables. v2 folded the disconnection mask into `accepted`
    # and then computed FNR/FPR from it, so reported detector performance
    # moved with connectivity at identical observations and thresholds.
    disc_sensor = rp_disconnected[assign]
    verdict_accept = accepted                 # detector-only admission
    if not local_auth:
        net_allow = ~disc_sensor                      # E : rejet conservateur
    elif uncond_admit:
        net_allow = np.ones(sc.N, dtype=bool)         # D : valide au retour
    else:
        net_allow = ~disc_sensor | (k_eff > 0)        # A, B, C
    accepted = verdict_accept & net_allow     # system-level admission

    # A packet reaches the data set only if it is sent, physically reachable
    # AND cleared by the detector. Quarantined packets cost energy but yield
    # no information — the honest way to price a false positive.
    attempted = (~a_stay) & reachable
    delivered_mask = attempted & accepted
    n_offload_ok = int((a_offload & delivered_mask).sum())

    genuine = ~sc.is_spoofed
    n_genuine = int(genuine.sum())
    n_spoofed = int(sc.is_spoofed.sum())

    e_sensor = np.where(attempted, e_sensor_base, 0.0)
    e_sensor += k_eff * (0.2 * sc.pkt_bits * sc.eps_tx)   # handshake energy

    # -------- f1: response time --------------------------------------------
    # Authentication rounds and ledger propagation delay the delivery.
    # Consensus latency now comes from the FANET graph diameter measured
    # over the mission, not from a log2(k) formula.
    ecc = fan["base_ecc_hops"]
    ecc_eff = 0.0 if not np.isfinite(ecc) else float(ecc)
    consensus_latency = (ecc_eff * sc.hop_delay_s
                         + sc.t_auth_round * float(k_eff.max() if k_eff.size
                                                   else 0))
    auth_delay = sc.t_auth_round * k_eff
    aoi_eff = aoi_dest + auth_delay + consensus_latency
    aoi_eff = np.where(np.isfinite(aoi_eff), aoi_eff, sc.A_max * 3.0)
    # v2 legacy value, kept only so the two models can be compared directly
    aoi_eff_atuav = np.where(np.isfinite(aoi + auth_delay + consensus_latency),
                             aoi + auth_delay + consensus_latency,
                             sc.A_max * 3.0)
    # f1 stays a priority-weighted age of information, in seconds, so the
    # number in the paper means something. Lateness is a CONSTRAINT (below),
    # not a penalty folded into the objective: mixing the two made f1 three
    # orders of magnitude larger than the quantity it claimed to measure.
    f1 = float((sc.priority * aoi_eff).mean())
    critical = sc.priority >= 4
    late_frac = float((aoi_eff[critical] > sc.A_max).mean()) \
        if critical.any() else 0.0

    # -------- f5: total energy ---------------------------------------------
    f5 = float(e_sensor.sum() + e_uav_total)

    # -------- f2: operational cost ($) -------------------------------------
    # P6 (v3): DRONE-hours, not fleet-hours. v2 charged c_uav_hour x makespan
    # once for the whole fleet, so adding vehicles was free in f2 -- which
    # removed the very trade-off the K sweep claims to explore.
    drone_hours = float(t_per_uav.sum()) / 3600.0
    hours = total_mission_time_s / 3600.0
    cost = (sc.c_uav_hour * drone_hours +
            sc.c_edge_pkt * n_offload_ok +
            sc.c_auth * int(k_eff.sum()))
    f2 = float(cost)

    # -------- f3: -surveillance accuracy -----------------------------------
    # Only genuine packets count as information collected; an accepted
    # forgery is contamination, scored in f4, never a success here.
    accuracy = float((delivered_mask & genuine).sum() / max(n_genuine, 1))
    f3 = float(-accuracy)

    # -------- f4: -cyber_resilience (Decision C2 = weakest link) -----------
    # s1  detection quality: share of forged packets correctly rejected
    #     (1 - false-negative rate). Ground truth used to SCORE only.
    #
    #     The denominator counts only the forged packets the detector was
    #     actually given a chance to judge — those attempted on a serving
    #     RP. Scoring over the whole spoofed population instead opens a
    #     loophole: routing exactly the spoofed nodes onto a destroyed relay
    #     yields FNR = 0 at zero cost in accuracy (measured: cyber 0.300 ->
    #     1.000, accuracy unchanged at 0.822). The search would then be
    #     reverse-engineering the attacker set from the fitness value rather
    #     than detecting anything. A solution that exposes no forged traffic
    #     to the detector has demonstrated no detection capability and
    #     scores 0, not 1.
    judged = sc.is_spoofed & attempted & served_by_rp
    n_judged = int(judged.sum())
    if n_spoofed == 0:
        s1 = 1.0
    elif n_judged == 0:
        s1 = 0.0
    else:
        # detector-only false negatives: what the test decided on the
        # evidence it saw, before any connectivity-driven rejection
        fnr_det = float((verdict_accept & judged).sum() / n_judged)
        fnr = float((accepted & judged).sum() / n_judged)   # system level
        s1 = 1.0 - fnr_det
    # s2  integrity of the admitted stream: share of the packets the system
    #     actually ingested that are genuine (1 - contamination rate). This
    #     is the precision counterpart of s1's recall, and it is NOT f3:
    #     f3 measures how much of the field was collected, s2 measures how
    #     clean what was ingested is. A solution that admits nothing scores
    #     0, which removes the degenerate "stay silent, stay secure" policy.
    n_admitted = int(delivered_mask.sum())
    s2 = float((delivered_mask & genuine).sum() / n_admitted) \
        if n_admitted > 0 else 0.0
    # s3  PoR quorum margin over the RPs the solution actually relies on,
    #     counting only those whose serving drone was linked to the base:
    #     an RP validated by nobody cannot count towards a quorum.
    trusted = det["trusted_rp"] & ~rp_disconnected
    n_used = max(det["n_used_rp"], 1)
    s3 = float(np.clip((trusted.sum() / n_used) / sc.por_quorum, 0.0, 1.0))
    cyber_resilience = float(min(s1, s2, s3))
    f4 = float(-cyber_resilience)

    # Per-drone energy feasibility: a route that drains more than the
    # battery is not a slow solution, it is an impossible one. Returned as
    # an inequality constraint (G <= 0) rather than folded into f5, so that
    # infeasible plans are never traded off against a better response time.
    G = np.concatenate([e_per_uav - sc.E_uav_max,
                        [late_frac - sc.late_frac_max]])

    F = np.array([f1, f2, f3, f4, f5])
    if not detail:
        return F, G
    return F, G, {
        "late_frac_critical": late_frac,
        "e_per_uav": e_per_uav.tolist(),
        "t_per_uav": t_per_uav.tolist(),
        "n_rp_per_uav": [int(sum(1 for m in t_ if op_mask[m]))
                         for t_ in tours],
        "energy_violation": float(np.maximum(G, 0).sum()),
        "s1_detection": s1, "s2_integrity": s2, "s3_quorum": s3,
        "contamination": 1.0 - s2,
        "fnr": (1.0 - s1) if n_judged else float("nan"),
        "fnr_system": (float((accepted & judged).sum() / n_judged)
                       if n_judged else float("nan")),
        "fpr": float((~verdict_accept & genuine & attempted
                      & served_by_rp).sum()
                     / max(int((genuine & attempted & served_by_rp).sum()), 1)),
        "n_judged_attacks": n_judged,
        "accuracy": accuracy,
        "consensus_latency_s": consensus_latency,
        # P2/P3 (v3): the two connectivity notions are reported apart, and
        # the hop quantity is named for what it is.
        "conn_time_frac": fan["conn_time_frac"],
        "conn_event_frac": fan["conn_event_frac"],
        "base_ecc_hops": fan["base_ecc_hops"],
        "fully_partitioned": fan["fully_partitioned"],
        "n_rp_disconnected": int(rp_disconnected.sum()),
        "n_auth_rounds": int(k_eff.sum()),
        "actions": np.bincount(actions, minlength=4).tolist(),
        # --- P3/P4: the lifecycle stages, kept as distinct quantities -----
        "n_observed": int((attempted & served_by_rp).sum()),
        "n_verdict_pass": int(verdict_accept.sum()),
        "n_admitted": int(accepted.sum()),
        "n_delivered": int(delivered_mask.sum()),
        "n_delivered_on_time": int((delivered_mask
                                    & (aoi_eff <= sc.A_max)).sum()),
        # --- P6: schedule and energy, for the re-authentication coupling --
        "mission_time_s": total_mission_time_s,
        "drone_hours": drone_hours,
        "e_uav_total": e_uav_total,
        "rp_visit_time_finite_sum": float(
            rp_visit_time[np.isfinite(rp_visit_time)].sum()),
        # --- P9: causality evidence ---------------------------------------
        "service_rank": service_rank,
        "passed": det["passed"],
        "observed": det["observed"],
        "rp_susp_causal": (rp_susp_i if dqn is not None
                           else _causal_rp_susp(det["passed"]
                                                & det["observed"])),
    }


# ============================================================================
# 6. pymoo Problem (5-objective)
# ============================================================================
class SecurityAwareUAVWSNProblem(ElementwiseProblem):
    """5-objective problem over the routing + trust-management chromosome.

    `use_security=False` freezes the two trust genes to a permissive,
    no-re-authentication posture. The search space keeps the same
    dimension, so security-aware and security-agnostic variants remain
    directly comparable — this is the "agentic-only, no security" baseline
    required by the roadmap (§5).
    """

    def __init__(self, scenario: QuakeScenario,
                 dqn: Optional[AgenticDQN] = None,
                 use_security: bool = True):
        self.sc = scenario
        self.dqn = dqn
        self.use_security = use_security
        N, M, K = scenario.N, scenario.M, scenario.K_uav
        n_var = N + 5 * M
        xl = np.zeros(n_var)
        xu = np.concatenate([np.full(N, M - 1e-6),
                             np.ones(M),                    # tour keys
                             np.full(M, 60.0),              # hover (s)
                             np.ones(M),                    # tau gene
                             np.full(M, float(scenario.K_MAX)),   # re-auth
                             np.full(M, K - 1e-6)])         # UAV of each RP
        # K energy-feasibility constraints (one per drone) + one QoS
        # constraint on the share of critical nodes past their deadline
        super().__init__(n_var=n_var, n_obj=5, n_ieq_constr=K + 1,
                         xl=xl, xu=xu)

    def _evaluate(self, x, out, *args, **kwargs):
        assign, tours, hover, tau, k_reauth, _ = decode(x, self.sc)
        if not self.use_security:
            tau, k_reauth = None, None
        F, G = evaluate_schedule_v2(assign, tours, hover, self.sc,
                                    tau=tau, k_reauth=k_reauth, dqn=self.dqn)
        out["F"], out["G"] = F, G


# ============================================================================
# 7. Enhancement classes (mirror v1)
# ============================================================================
class NearestRPBiasedSampling(Sampling):
    def __init__(self, sc: QuakeScenario, k: int = 3, p_random: float = 0.2):
        super().__init__()
        self.sc = sc
        self.k = k
        self.p_random = p_random
        self._nn = np.argsort(sc.D, axis=1)[:, :k]

    def _do(self, problem, n_samples, **kwargs):
        N, M = self.sc.N, self.sc.M
        X = np.empty((n_samples, problem.n_var))
        for s in range(n_samples):
            assign = np.empty(N)
            for i in range(N):
                if np.random.rand() < self.p_random:
                    assign[i] = np.random.uniform(0, M - 1e-6)
                else:
                    assign[i] = float(np.random.choice(self._nn[i]))
            # Fleet partition first, then a nearest-neighbour route inside
            # each drone's sector. Seeding random tour keys — as the first
            # version did — puts the initial population on routes that
            # criss-cross a 10 km district, so no individual comes close to
            # the QoS deadline and the search starts entirely infeasible.
            K = self.sc.K_uav
            uav = angular_partition(self.sc.rp_xy, self.sc.base_xy, K)
            jitter = np.random.rand(M) < self.p_random
            uav[jitter] = np.random.randint(0, K, size=int(jitter.sum()))
            tour_keys = np.empty(M)
            pos = 0
            for k in range(K):
                rest = [int(m) for m in np.where(uav == k)[0]]
                cur = self.sc.base_xy
                while rest:
                    j = min(rest, key=lambda m: np.linalg.norm(
                        self.sc.rp_xy[m] - cur))
                    tour_keys[j] = pos / max(M - 1, 1)
                    cur = self.sc.rp_xy[j]
                    rest.remove(j)
                    pos += 1
            hover = np.random.uniform(2.0, 30.0, size=M)
            # trust genes: start from a mid detection threshold and a light
            # re-authentication budget, so neither extreme posture is seeded
            g_tau = np.random.uniform(0.25, 0.75, size=M)
            k_reauth = np.random.uniform(0.0, 2.0, size=M)
            # fleet genes: seed with an angular-sector dispatch, which is a
            # feasible starting partition, plus noise for diversity
            X[s] = np.concatenate([assign, tour_keys, hover, g_tau,
                                   k_reauth, uav.astype(float) + 0.5])
        return X


class TopologyAwareCrossover(Crossover):
    def __init__(self, sc: QuakeScenario, prob: float = 0.9):
        super().__init__(2, 2)
        self.sc = sc
        self.prob = prob

    def _do(self, problem, X, **kwargs):
        _, n_matings, n_var = X.shape
        Y = X.copy()
        rp_xy = self.sc.rp_xy
        N, M = self.sc.N, self.sc.M
        for k in range(n_matings):
            p1, p2 = X[0, k].copy(), X[1, k].copy()
            c1, c2 = p1.copy(), p2.copy()
            for i in range(N):
                m1, m2 = int(p1[i]), int(p2[i])
                if np.random.rand() < self.prob and m1 != m2:
                    if np.linalg.norm(rp_xy[m1] - rp_xy[m2]) < 0.3 * self.sc.area_size:
                        c1[i], c2[i] = p2[i], p1[i]
            # blend the continuous tail (tour, hover, tau, re-auth budget)
            n_tail = n_var - N
            alpha = np.random.rand(n_tail)
            c1[N:] = alpha * p1[N:] + (1 - alpha) * p2[N:]
            c2[N:] = alpha * p2[N:] + (1 - alpha) * p1[N:]
            Y[0, k], Y[1, k] = c1, c2
        return Y


class ConstraintGuidedMutation(Mutation):
    def __init__(self, sc: QuakeScenario, p_adj: float = 0.7,
                 k: int = 3, prob_per_gene: float = 0.05):
        super().__init__()
        self.sc = sc
        self.p_adj = p_adj
        self.k = k
        self.prob_per_gene = prob_per_gene
        D_rp = cdist(sc.rp_xy, sc.rp_xy)
        self.nn = np.argsort(D_rp, axis=1)[:, 1:k + 1]

    def _do(self, problem, X, **kwargs):
        Y = X.copy()
        N, M = self.sc.N, self.sc.M
        op_mask = self.sc.rp_operational_mask()
        op_rps = np.where(op_mask)[0]
        for ind in range(Y.shape[0]):
            for i in range(N):
                if np.random.rand() < self.prob_per_gene:
                    cur = int(Y[ind, i])
                    if np.random.rand() < self.p_adj:
                        Y[ind, i] = float(np.random.choice(self.nn[cur]))
                    else:
                        reachable = np.where(self.sc.D[i] <= self.sc.R_max)[0]
                        reachable_op = np.intersect1d(reachable, op_rps)
                        if len(reachable_op) > 0:
                            Y[ind, i] = float(np.random.choice(reachable_op))
                        elif len(reachable) > 0:
                            Y[ind, i] = float(np.random.choice(reachable))
            n_tail = Y.shape[1] - N
            mask = np.random.rand(n_tail) < self.prob_per_gene
            Y[ind, N:][mask] += np.random.normal(0, 0.05, mask.sum())
            Y[ind, N:N + M] = np.clip(Y[ind, N:N + M], 0, 1)         # tour
            Y[ind, N + M:N + 2 * M] = np.clip(
                Y[ind, N + M:N + 2 * M], 0, 60.0)                    # hover
            # constraint-guided part on the trust genes: a jammed RP has a
            # noisier detector, so nudge it towards more re-authentication
            g_tau = np.clip(Y[ind, N + 2 * M:N + 3 * M], 0, 1)
            k_re = np.clip(Y[ind, N + 3 * M:N + 4 * M], 0, self.sc.K_MAX)
            for m in range(M):
                if m in self.sc.jammed_rp and np.random.rand() < self.p_adj \
                        and np.random.rand() < self.prob_per_gene:
                    k_re[m] = min(self.sc.K_MAX, k_re[m] + 1.0)
            Y[ind, N + 2 * M:N + 3 * M] = g_tau
            Y[ind, N + 3 * M:N + 4 * M] = k_re
            # fleet gene: constraint-guided repair. If a drone's route is
            # over budget, hand one of its RPs to the least-loaded drone —
            # the energy constraint is what this operator exists to respect.
            K = self.sc.K_uav
            uav = np.clip(Y[ind, N + 4 * M:N + 5 * M], 0, K - 1e-6)
            if np.random.rand() < self.prob_per_gene * M:
                load = np.bincount(uav.astype(int), minlength=K)
                src, dst = int(load.argmax()), int(load.argmin())
                cand = np.where(uav.astype(int) == src)[0]
                if src != dst and len(cand):
                    uav[np.random.choice(cand)] = dst + 0.5
            Y[ind, N + 4 * M:N + 5 * M] = uav
        return Y


class EnhancedNSGA3(NSGA3):
    def __init__(self, ref_dirs, div_thr: float = 0.3, **kwargs):
        super().__init__(ref_dirs=ref_dirs, **kwargs)
        self.div_thr = div_thr
        self._initial_ref_dirs = ref_dirs.copy()

    def _advance(self, infills=None, **kwargs):
        super()._advance(infills=infills, **kwargs)
        F = self.pop.get("F")
        if F is None or len(F) < 2:
            return
        std = F.std(axis=0).mean() / (F.mean(axis=0).mean() + 1e-9)
        diversity = float(np.clip(std, 0, 1))
        new_pc = max(0.5, 0.9 - 0.3 * diversity)
        if hasattr(self.mating, "crossover") and hasattr(self.mating.crossover, "prob"):
            self.mating.crossover.prob = new_pc
        if diversity < self.div_thr:
            n_partitions = max(3, int(6 * (1 - diversity)))
            try:
                self.ref_dirs = get_reference_directions(
                    "das-dennis", self.problem.n_obj, n_partitions=n_partitions
                )
            except Exception:
                self.ref_dirs = self._initial_ref_dirs


# ============================================================================
# 8. HV callback
# ============================================================================
# ---------------------------------------------------------------------------
# Hypervolume on a COMMON normalised scale.
#
# The first implementation rebuilt the reference point from the current
# front at every generation. Each run was then measured on its own scale,
# which makes the numbers incomparable between variants and between seeds —
# that is why the v1 results ranked an ablation above the full method. The
# fix below is the standard MOO-benchmarking protocol: collect the raw
# fronts first, derive ONE ideal/nadir box from the union of every front of
# every variant and every seed, then score all runs on that box with the
# reference point 1.1^m. HV therefore lies in [0, 1.1^5] and is comparable.
# ---------------------------------------------------------------------------
HV_REF = np.full(5, 1.1)


def normalize_F(F: np.ndarray, box: tuple) -> np.ndarray:
    ideal, span = box
    return np.clip((F - ideal) / span, 0.0, 1.1)


def hv_normalized(F: np.ndarray, box: tuple) -> float:
    if F is None or len(F) == 0:
        return 0.0
    try:
        return float(HV(ref_point=HV_REF)(normalize_F(F, box)))
    except Exception:
        return 0.0


def global_norm_box(rows: list) -> tuple:
    """Ideal / span over the union of every front produced by every run."""
    allF = [r["F"] for r in rows if r.get("F") is not None and len(r["F"])]
    for r in rows:
        allF.extend([f for f in r.get("front_history", []) if len(f)])
    if not allF:
        return np.zeros(5), np.ones(5)
    U = np.vstack(allF)
    ideal = U.min(axis=0)
    nadir = U.max(axis=0)
    return ideal, np.maximum(nadir - ideal, 1e-9)


def finalize_hv(rows: list, box: Optional[tuple] = None) -> tuple:
    """Score every run on the common box. Call once all runs are done."""
    if box is None:
        box = global_norm_box(rows)
    for r in rows:
        r["hv"] = hv_normalized(r.get("F"), box)
        r["hv_curve"] = np.array([hv_normalized(f, box)
                                  for f in r.get("front_history", [])])
        # the curve is strided, so convert the index back to generations
        r["gens_to_95pct"] = _gens_to_pct_of_max(
            r["hv_curve"], 0.95) * int(r.get("hv_stride", 1))
    return rows, box


class HVConvergenceCallback(Callback):
    """Cumulative non-dominated archive per generation (HV comes later).

    NSGA-III selects by niching, not by hypervolume, so the HV of the live
    population can go DOWN from one generation to the next — measured here
    at 6/100 generations for the plain baseline and 12.7/100 for the
    adaptive-reference-point variant, whose mid-run regeneration of the
    reference directions reshuffles the niching. Reporting the raw
    population would put a receding convergence curve in the paper.

    An external archive of every non-dominated point seen so far makes the
    curve monotone by construction, which is the standard MOO-benchmarking
    convention and the honest way to measure search progress.
    """

    # Memory budget, not taste: the final campaign is 500 runs on a 3 GB
    # machine. At cap 3000 / stride 5 the retained fronts alone would reach
    # ~1.8 GB and the run would die near the end. Cap 500 still exceeds any
    # front this problem produces (pop 120), and stride 10 gives 30 points
    # per convergence curve, which is more than a figure can resolve.
    ARCHIVE_CAP = 500
    STRIDE = 10

    def __init__(self):
        super().__init__()
        self.fronts = []
        self.stride = self.STRIDE
        self._archive = np.empty((0, 5))
        self._gen = 0

    def notify(self, algorithm):
        F = algorithm.pop.get("F")
        # Only FEASIBLE points may enter the archive. Scoring a constrained
        # problem on the whole population rewards a variant for exploring
        # routes that drain more than the battery or blow the QoS deadline:
        # it would "win" the hypervolume by visiting the impossible.
        if F is not None and len(F) > 0:
            try:
                CV = algorithm.pop.get("CV")
                if CV is not None:
                    feas = np.asarray(CV).reshape(len(F), -1).max(axis=1) <= 0
                    F = F[feas]
            except Exception:
                pass
        if F is not None and len(F) > 0:
            U = np.vstack([self._archive, np.asarray(F, dtype=float)])
            try:
                nd = NonDominatedSorting().do(U, only_non_dominated_front=True)
                U = U[nd]
            except Exception:
                pass
            if len(U) > self.ARCHIVE_CAP:
                # deterministic truncation, never random: keep the extremes
                U = U[np.lexsort(U.T[::-1])][:self.ARCHIVE_CAP]
            self._archive = U
        if self._gen % self.stride == 0:
            self.fronts.append(self._archive.astype(np.float32).copy())
        self._gen += 1


# ============================================================================
# 9. Experiment driver
# ============================================================================
ABLATION_VARIANTS = [
    "baseline_nsga3",          # vanilla NSGA-III, no enhancements, no DQN
    "no_adaptive_ref",         # enhanced minus adaptive reference points
    "no_topology",             # enhanced minus topology-aware crossover
    "no_constraint_mut",       # enhanced minus constraint-guided mutation
    "no_dqn",                  # enhanced NSGA-III minus DQN inner loop
    "no_security",             # enhanced minus the trust-management genes
    "enhanced",                # full: enhanced NSGA-III + DQN + PoR
]
# External baselines demanded by Ad Hoc Networks reviewers: an ablation
# study alone does not establish that the method beats the state of the art.
# NSGA-II handles constraints natively by feasibility rules; C-TAEA is a
# purpose-built CONSTRAINED multi-objective EA, which is the right
# comparator here. MOEA/D was dropped: pymoo's implementation refuses
# constraints outright, and folding them into a penalty would have compared
# our method against a deliberately handicapped strawman.
# `nsga2_enh` is NSGA-II carrying OUR operators. Without it the comparison
# is confounded: the plain external baselines would look weak partly
# because they lack the constraint-repair operator, not because the
# underlying algorithm is worse. This cell separates operator from
# algorithm, and it is the comparison a reviewer will ask for.
EXTERNAL_BASELINES = ["nsga2", "nsga2_enh", "ctaea"]
VARIANTS = ABLATION_VARIANTS + EXTERNAL_BASELINES

NO_DQN_VARIANTS = {"baseline_nsga3", "no_dqn", "nsga2", "ctaea"}

# one trained policy per (scenario seed, run seed, budget)
# P10 (v3): disjoint seed blocks. v2 trained the policy on the very
# scenario it was then evaluated on (leak L2). The blocks below are
# non-overlapping by construction and the separation is asserted at import
# time, so a future edit that collides them fails loudly.
TRAIN_SEED_BASE = 500_000      # policy fitting
DEV_SEED_BASE = 600_000        # pilot design, hyperparameter choices
TEST_SEED_BASES = (1_000, 3_000)   # main campaign, sensitivity sweeps
N_TRAIN_SCENARIOS = 4
assert TRAIN_SEED_BASE > max(TEST_SEED_BASES) + 100_000
assert DEV_SEED_BASE > TRAIN_SEED_BASE + N_TRAIN_SCENARIOS


def training_scenarios(sc_test: "QuakeScenario", n: int = N_TRAIN_SCENARIOS,
                       seed_base: int = TRAIN_SEED_BASE) -> list:
    """Fresh realisations sharing the CONFIGURATION of `sc_test`.

    The sweep parameter under study is carried over -- a policy meant for a
    1 km air-to-air range must be fitted at 1 km -- but the topology, the
    damage pattern, the attacker and the noise are all redrawn from a seed
    block disjoint from every test block.
    """
    from dataclasses import fields as _f
    cfg = {fl.name: getattr(sc_test, fl.name) for fl in _f(sc_test)
           if fl.name != "seed"}
    return [QuakeScenario(seed=seed_base + i, **cfg).realize()
            for i in range(n)]


_DQN_CACHE: dict = {}


def run_experiment_v2(variant: str = "enhanced", n_gen: int = 120,
                      pop_size: int = 80, sc: Optional[QuakeScenario] = None,
                      seed: int = 0, dqn_episodes: int = 600):
    if sc is None:
        sc = QuakeScenario(seed=seed).realize()

    # Pre-train the DQN once per (scenario, seed) and reuse it across every
    # variant that keeps the agentic layer. Retraining it per variant would
    # burn roughly an hour on the 50-seed run for an identical network —
    # and would also make the ablation less clean, since two variants would
    # then differ by their DQN as well as by the component under test.
    if variant in NO_DQN_VARIANTS:
        dqn = None
    else:
        # P7 (v3): v2 keyed on (sc.seed, seed, episodes) only. In
        # run_sensitivity every sweep value reuses seed 3000+s, so ONE DQN
        # -- the one trained at the first value of the grid -- was silently
        # reused across the whole sweep, making the result depend on grid
        # order. The key now covers every scenario field the agent can see.
        # P10 (v3): ONE policy per CONFIGURATION, fitted on the training
        # seed block and frozen across every test seed. The key deliberately
        # excludes sc.seed: the policy must not depend on the test draw.
        # It includes the training block and count, so a change of training
        # data invalidates the cache instead of silently reusing a policy.
        cfg_key = tuple(kv for kv in sc.config_fingerprint()
                        if kv[0] != "seed")
        key = (cfg_key, seed, dqn_episodes,
               TRAIN_SEED_BASE, N_TRAIN_SCENARIOS)
        dqn = _DQN_CACHE.get(key)
        if dqn is None:
            dqn = AgenticDQN(seed=seed).pretrain_multi(
                training_scenarios(sc), episodes=dqn_episodes)
            _DQN_CACHE[key] = dqn

    problem = SecurityAwareUAVWSNProblem(
        sc, dqn=dqn, use_security=(variant != "no_security"))
    ref_dirs = get_reference_directions("das-dennis", 5, n_partitions=4)

    sampling = NearestRPBiasedSampling(sc)
    if variant == "enhanced":
        algo = EnhancedNSGA3(
            ref_dirs=ref_dirs, pop_size=pop_size, sampling=sampling,
            crossover=TopologyAwareCrossover(sc, prob=0.9),
            mutation=ConstraintGuidedMutation(sc, p_adj=0.7),
            eliminate_duplicates=True,
        )
    elif variant == "no_dqn":
        algo = EnhancedNSGA3(
            ref_dirs=ref_dirs, pop_size=pop_size, sampling=sampling,
            crossover=TopologyAwareCrossover(sc, prob=0.9),
            mutation=ConstraintGuidedMutation(sc, p_adj=0.7),
        )
    elif variant == "no_topology":
        algo = EnhancedNSGA3(
            ref_dirs=ref_dirs, pop_size=pop_size, sampling=sampling,
            crossover=SBX(prob=0.9, eta=20),
            mutation=ConstraintGuidedMutation(sc, p_adj=0.7),
        )
    elif variant == "no_constraint_mut":
        algo = EnhancedNSGA3(
            ref_dirs=ref_dirs, pop_size=pop_size, sampling=sampling,
            crossover=TopologyAwareCrossover(sc, prob=0.9),
            mutation=PM(eta=20),
        )
    elif variant == "no_adaptive_ref":
        algo = NSGA3(
            ref_dirs=ref_dirs, pop_size=pop_size, sampling=sampling,
            crossover=TopologyAwareCrossover(sc, prob=0.9),
            mutation=ConstraintGuidedMutation(sc, p_adj=0.7),
        )
    elif variant == "no_security":
        algo = EnhancedNSGA3(
            ref_dirs=ref_dirs, pop_size=pop_size, sampling=sampling,
            crossover=TopologyAwareCrossover(sc, prob=0.9),
            mutation=ConstraintGuidedMutation(sc, p_adj=0.7),
            eliminate_duplicates=True,
        )
    elif variant == "baseline_nsga3":
        algo = NSGA3(
            ref_dirs=ref_dirs, pop_size=pop_size, sampling=sampling,
            crossover=SBX(prob=0.9, eta=20),
            mutation=PM(eta=20),
        )
    elif variant == "nsga2":
        algo = NSGA2(
            pop_size=pop_size, sampling=sampling,
            crossover=SBX(prob=0.9, eta=20), mutation=PM(eta=20),
            eliminate_duplicates=True,
        )
    elif variant == "nsga2_enh":
        algo = NSGA2(
            pop_size=pop_size, sampling=sampling,
            crossover=TopologyAwareCrossover(sc, prob=0.9),
            mutation=ConstraintGuidedMutation(sc, p_adj=0.7),
            eliminate_duplicates=True,
        )
    elif variant == "ctaea":
        # C-TAEA gets OUR operators. With SBX/PM it reached a feasible plan
        # on 0 of 5 scenarios, and publishing a flat zero for an algorithm
        # purpose-built for constrained problems would rightly be read as a
        # misconfigured strawman rather than a result. Giving it the same
        # operators isolates the algorithm, which is what we mean to compare.
        algo = CTAEA(
            ref_dirs=ref_dirs, sampling=sampling,
            crossover=TopologyAwareCrossover(sc, prob=0.9),
            mutation=ConstraintGuidedMutation(sc, p_adj=0.7),
        )
    else:
        raise ValueError(variant)

    hv_cb = HVConvergenceCallback()
    t0 = time.perf_counter()
    res = minimize(problem, algo, ("n_gen", n_gen), seed=seed,
                   callback=hv_cb, verbose=False)
    runtime = time.perf_counter() - t0

    # `res.F` is already restricted to feasible solutions by pymoo; it is
    # None when the run never reached the feasible region. Falling back to
    # the raw population — as the first version did — would silently score
    # infeasible plans as if they were results.
    F = res.F if res.F is not None and len(res.F) > 0 else None
    X = res.X if F is not None and getattr(res, "X", None) is not None else None
    if F is None:
        row = _empty_row(variant, seed, runtime)
        row["feasible"] = False
        print(f"    [infeasible] {variant} seed={seed}: no feasible solution "
              f"after {n_gen} generations", flush=True)
        return row

    best = F.min(axis=0)

    # security diagnostics of the best-cyber-resilience solution on the front
    idx_sec = int(np.argmin(F[:, 3]))
    x_best = (X[idx_sec] if X is not None and np.ndim(X) == 2 else None)
    diag, hold = {}, {}
    if x_best is not None:
        a, t_, h_, tau_, k_, _u = decode(x_best, sc)
        if variant == "no_security":
            tau_, k_ = None, None
        _, _, diag = evaluate_schedule_v2(a, t_, h_, sc, tau=tau_, k_reauth=k_,
                                          dqn=dqn, detail=True)
        # The in-sample security score is optimistically biased: the search
        # sees f4, which is computed from ground truth. Re-score the same
        # solution on unseen attack draws — this is the number to publish.
        hold = evaluate_holdout(x_best, sc, n_draws=20, dqn=dqn,
                                use_security=(variant != "no_security"))

    return {
        "variant": variant, "seed": seed, "runtime_s": runtime,
        "hv": np.nan, "n_solutions": int(len(F)),   # HV filled by finalize_hv
        "feasible": True,
        "fnr": diag.get("fnr", np.nan),
        "fpr": diag.get("fpr", np.nan),
        "s1_detection": diag.get("s1_detection", np.nan),
        "s2_integrity": diag.get("s2_integrity", np.nan),
        "s3_quorum": diag.get("s3_quorum", np.nan),
        "consensus_latency_s": diag.get("consensus_latency_s", np.nan),
        "late_frac_critical": diag.get("late_frac_critical", np.nan),
        "fanet_conn_frac": diag.get("fanet_conn_frac", np.nan),
        "fanet_diameter_hops": diag.get("fanet_diameter_hops", np.nan),
        "n_rp_disconnected": diag.get("n_rp_disconnected", np.nan),
        "max_uav_energy_kJ": (max(diag["e_per_uav"]) / 1e3
                              if diag.get("e_per_uav") else np.nan),
        "n_auth_rounds": diag.get("n_auth_rounds", np.nan),
        "dqn_actions": diag.get("actions", None),
        **{k: hold.get(k, np.nan) for k in
           ("holdout_cyber_mean", "holdout_cyber_std", "holdout_s1_detection",
            "holdout_s2_integrity", "holdout_s3_quorum", "holdout_fnr",
            "holdout_fpr", "holdout_accuracy", "holdout_n_judged_attacks")},
        "best_f1_time": float(best[0]),
        "best_f2_cost": float(best[1]),
        "best_f3_neg_acc": float(best[2]),
        "best_f4_neg_cyber": float(best[3]),
        "best_f5_energy": float(best[4]),
        "gens_to_95pct": -1,                        # filled by finalize_hv
        "F": F, "hv_curve": np.array([]),
        "front_history": hv_cb.fronts, "hv_stride": hv_cb.stride,
    }


def _empty_row(variant, seed, runtime):
    return {"variant": variant, "seed": seed, "runtime_s": runtime,
            "hv": np.nan, "n_solutions": 0,
            "fnr": np.nan, "fpr": np.nan, "s1_detection": np.nan,
            "s2_integrity": np.nan, "s3_quorum": np.nan,
            "consensus_latency_s": np.nan, "n_auth_rounds": np.nan,
            "late_frac_critical": np.nan, "max_uav_energy_kJ": np.nan,
            "fanet_conn_frac": np.nan, "fanet_diameter_hops": np.nan,
            "n_rp_disconnected": np.nan,
            "dqn_actions": None, "front_history": [], "hv_stride": 1,
            "feasible": False,
            "holdout_cyber_mean": np.nan, "holdout_cyber_std": np.nan,
            "holdout_s1_detection": np.nan, "holdout_s2_integrity": np.nan,
            "holdout_s3_quorum": np.nan, "holdout_fnr": np.nan,
            "holdout_fpr": np.nan, "holdout_accuracy": np.nan,
            "holdout_n_judged_attacks": np.nan,
            "best_f1_time": np.nan, "best_f2_cost": np.nan,
            "best_f3_neg_acc": np.nan, "best_f4_neg_cyber": np.nan,
            "best_f5_energy": np.nan, "gens_to_95pct": -1,
            "F": None, "hv_curve": np.array([])}


def _gens_to_pct_of_max(curve: np.ndarray, pct: float) -> int:
    if curve.size == 0:
        return -1
    target = curve.max() * pct
    idx = int(np.argmax(curve >= target))
    return idx if curve[idx] >= target else int(curve.size)


def ground_ems_baseline(sc: QuakeScenario, v_ground: float = 5.6,
                        rubble_slowdown: float = 3.0,
                        crew_hour_cost: float = 95.0,
                        n_crews: int = 6) -> dict:
    """Analytical no-UAV reference: ground crews collect the surviving WSN.

    This is baseline #1 of the roadmap (§5) and the denominator of the
    headline improvement claimed in the abstract. No optimisation is
    involved — it is what a post-earthquake response does today.

      * a FINITE number of crews (`n_crews`) each walk a nearest-neighbour
        route through the nodes of their angular sector. Modelling one crew
        per node would give ground response a parallelism no real disaster
        deployment has, and would make the baseline artificially unbeatable;
      * crews move at `v_ground` m/s (20 km/h), divided by
        `rubble_slowdown` inside a rubble disc;
      * nodes inside the severe-damage radius whose access is blocked are
        simply never reached;
      * there is NO authentication layer, so every forged packet is
        ingested: s1 = 0 whenever the field is under attack, and the
        cyber-resilience score collapses accordingly.

    Returns the same five objectives, so it can be plotted as a single
    reference point against the Pareto fronts.
    """
    in_rubble = np.zeros(sc.N, dtype=bool)
    for (cx, cy, r) in sc.rubble_blocks:
        in_rubble |= np.hypot(sc.sensor_xy[:, 0] - cx,
                              sc.sensor_xy[:, 1] - cy) < r

    cx, cy = sc.quake_epicenter
    d_epi = np.hypot(sc.sensor_xy[:, 0] - cx, sc.sensor_xy[:, 1] - cy)
    unreachable = in_rubble & (d_epi <= sc.quake_radius)
    reached = ~unreachable

    # balanced sector split, then a nearest-neighbour route per crew
    sector = angular_partition(sc.sensor_xy, sc.base_xy, n_crews)
    t_reach = np.full(sc.N, np.inf)
    for c in range(n_crews):
        todo = [i for i in np.where((sector == c) & reached)[0]]
        cur, t = sc.base_xy.copy(), 0.0
        while todo:
            j = min(todo, key=lambda i: np.linalg.norm(sc.sensor_xy[i] - cur))
            step = float(np.linalg.norm(sc.sensor_xy[j] - cur))
            v = v_ground / rubble_slowdown if in_rubble[j] else v_ground
            t += step / v
            t_reach[j] = t
            cur = sc.sensor_xy[j]
            todo.remove(j)

    aoi = np.where(reached, t_reach, sc.A_max * 3.0)
    f1 = float((sc.priority * aoi).mean() + 5.0 *
               np.maximum(0.0, aoi - sc.A_max).sum())
    t_end = float(np.nanmax(t_reach[np.isfinite(t_reach)])) \
        if np.isfinite(t_reach).any() else 0.0
    f2 = float(crew_hour_cost * n_crews * t_end / 3600.0)
    genuine = ~sc.is_spoofed
    n_genuine = max(int(genuine.sum()), 1)
    accuracy = float((reached & genuine).sum() / n_genuine)
    f3 = -accuracy
    # no authentication: every forgery that is reached is ingested
    n_admitted = int(reached.sum())
    s1 = 0.0 if int(sc.is_spoofed.sum()) > 0 else 1.0
    s2 = float((reached & genuine).sum() / n_admitted) if n_admitted else 0.0
    s3 = 0.0                                   # no consensus layer at all
    f4 = -float(min(s1, s2, s3))
    f5 = 0.0                                   # no airborne energy spent
    return {"variant": "ground_ems", "F_point": np.array([f1, f2, f3, f4, f5]),
            "accuracy": accuracy, "s1": s1, "s2": s2, "s3": s3,
            "mean_response_s": float(aoi.mean()),
            "reached_frac": float(reached.mean())}


def evaluate_holdout(x: np.ndarray, sc: QuakeScenario, n_draws: int = 20,
                     dqn: Optional[AgenticDQN] = None,
                     use_security: bool = True, seed0: int = 90000) -> dict:
    """Re-score one solution on `n_draws` unseen attack realisations.

    This is the number the paper must report for the security objective.
    The in-sample value is optimistically biased by construction: the
    optimiser sees f4, which is computed from ground truth, so it can fit
    the specific draw. The held-out mean is what generalises.
    """
    assign, tours, hover, tau, k_reauth, _ = decode(x, sc)
    if not use_security:
        tau, k_reauth = None, None
    keys = ["s1_detection", "s2_integrity", "s3_quorum", "fnr", "fpr",
            "accuracy", "n_judged_attacks"]
    acc = {k: [] for k in keys}
    cyber = []
    for r in range(n_draws):
        sc_r = sc.resample_attack(seed0 + r)
        F, _, d = evaluate_schedule_v2(assign, tours, hover, sc_r, tau=tau,
                                       k_reauth=k_reauth, dqn=dqn, detail=True)
        cyber.append(-float(F[3]))
        for k in keys:
            acc[k].append(d[k])
    out = {f"holdout_{k}": float(np.mean(v)) for k, v in acc.items()}
    out["holdout_cyber_mean"] = float(np.mean(cyber))
    out["holdout_cyber_std"] = float(np.std(cyber))
    return out


def security_only_baseline(sc: QuakeScenario, tau_fixed: float = 1.2,
                           k_fixed: int = 2) -> dict:
    """Baseline #4 of the roadmap: PoR security WITHOUT optimisation.

    A Ramu-et-al.-style deployment: nodes attach to their nearest
    operational RP, the UAV visits RPs in nearest-neighbour order, and a
    single conservative security posture (`tau_fixed`, `k_fixed`) is applied
    uniformly — no Pareto search, no per-RP tuning, no agentic layer.

    This isolates what the optimisation actually buys: any gap between this
    point and the Pareto front is attributable to the search, not to the
    security model, which is identical.
    """
    op = sc.rp_operational_mask()
    op_idx = np.where(op)[0]
    if len(op_idx) == 0:
        return {"variant": "security_only", "F_point": np.full(5, np.nan)}

    # nearest operational RP for every sensor
    D_op = np.where(op[None, :], sc.D, np.inf)
    assign = D_op.argmin(axis=1)

    # split the operational RPs across the fleet by angular sector, then a
    # nearest-neighbour route per drone — the standard dispatch heuristic
    sect = angular_partition(sc.rp_xy[op_idx], sc.base_xy, sc.K_uav)
    tours = []
    for k in range(sc.K_uav):
        rest = [int(m) for m, s in zip(op_idx, sect) if s == k]
        cur, order = sc.base_xy.copy(), []
        while rest:
            j = min(rest, key=lambda m: np.linalg.norm(sc.rp_xy[m] - cur))
            order.append(j); cur = sc.rp_xy[j]; rest.remove(j)
        tours.append(np.array(order, dtype=int))

    hover = np.full(sc.M, 20.0)
    tau = np.full(sc.M, tau_fixed)
    k_reauth = np.full(sc.M, k_fixed, dtype=int)
    F, G, diag = evaluate_schedule_v2(assign, tours, hover, sc, tau=tau,
                                      k_reauth=k_reauth, dqn=None, detail=True)
    return {"variant": "security_only", "F_point": F,
            "feasible": bool(np.all(G <= 0)), **diag}


# ============================================================================
# 10. Monte-Carlo ablation harness
# ============================================================================
METRIC_COLS = ["hv", "feasible", "best_f1_time", "best_f2_cost", "best_f3_neg_acc",
               "best_f4_neg_cyber", "best_f5_energy",
               "fnr", "fpr", "s1_detection", "s2_integrity", "s3_quorum",
               "consensus_latency_s", "n_auth_rounds",
               "late_frac_critical", "max_uav_energy_kJ",
               "fanet_conn_frac", "fanet_diameter_hops", "n_rp_disconnected",
               "holdout_cyber_mean", "holdout_fnr", "holdout_fpr",
               "holdout_s1_detection", "holdout_accuracy",
               "gens_to_95pct", "runtime_s", "n_solutions"]


def _run_one_seed(args):
    """All variants for a single scenario seed — the unit of parallel work.

    Grouping by seed (rather than by variant) means the DQN is pre-trained
    once per worker per scenario and reused across every variant that keeps
    the agentic layer, and it keeps the matched-pair design intact: every
    variant of a given seed sees the identical scenario object.
    """
    s, n_gen, pop_size = args
    sc = QuakeScenario(seed=1000 + s).realize()
    out = []
    for v in VARIANTS:
        r = run_experiment_v2(variant=v, n_gen=n_gen, pop_size=pop_size,
                              sc=sc, seed=s)
        print(f"  {v:>18s}  seed={s:02d}  feasible={r['feasible']}  "
              f"|sols|={r['n_solutions']:3d}  "
              f"cyber={-r['best_f4_neg_cyber']:.3f}  "
              f"t={r['runtime_s']:.0f}s", flush=True)
        out.append(r)
    return out


def monte_carlo_parallel(n_runs: int = 50, n_gen: int = 300,
                         pop_size: int = 120, jobs: int = 2,
                         outdir: str = "results_final"):
    """Final campaign. Parallel over seeds, conservative on memory."""
    import multiprocessing as mp
    os.makedirs(outdir, exist_ok=True)
    work = [(s, n_gen, pop_size) for s in range(n_runs)]
    rows = []
    with mp.Pool(processes=jobs, maxtasksperchild=4) as pool:
        for chunk in pool.imap_unordered(_run_one_seed, work):
            rows.extend(chunk)
    rows, box = finalize_hv(rows)
    np.save(os.path.join(outdir, "hv_norm_box.npy"), np.vstack(box))
    df = pd.DataFrame([{k: v for k, v in r.items()
                        if k not in ("F", "hv_curve", "front_history")}
                       for r in rows])
    df.to_csv(os.path.join(outdir, "results.csv"), index=False)
    for r in rows:
        if r["F"] is not None:
            np.save(os.path.join(
                outdir, f"F_{r['variant']}_seed{r['seed']:02d}.npy"), r["F"])
        if r["hv_curve"].size:
            np.save(os.path.join(
                outdir, f"hv_{r['variant']}_seed{r['seed']:02d}.npy"),
                r["hv_curve"])
    return rows, df


def monte_carlo_v2(n_runs: int = 10, n_gen: int = 100,
                   outdir: str = "results_v2"):
    os.makedirs(outdir, exist_ok=True)
    rows = []
    for v in VARIANTS:
        for s in range(n_runs):
            sc = QuakeScenario(seed=1000 + s).realize()
            r = run_experiment_v2(variant=v, n_gen=n_gen, sc=sc, seed=s)
            print(f"  {v:>20s}  seed={s:02d}  |sols|={r['n_solutions']:3d}  "
                  f"cyber={-r['best_f4_neg_cyber']:.3f}  "
                  f"acc={-r['best_f3_neg_acc']:.3f}  t={r['runtime_s']:.1f}s",
                  flush=True)
            rows.append(r)

    # HV is scored only now, on the box shared by every run (see finalize_hv)
    rows, box = finalize_hv(rows)
    np.save(os.path.join(outdir, "hv_norm_box.npy"), np.vstack(box))
    print(f"\n[hv] common normalisation box\n     ideal={box[0]}\n     span ={box[1]}")

    df = pd.DataFrame([{k: v for k, v in r.items()
                        if k not in ("F", "hv_curve", "front_history")}
                        for r in rows])
    df.to_csv(os.path.join(outdir, "results.csv"), index=False)
    for r in rows:
        if r["F"] is not None:
            np.save(os.path.join(outdir,
                f"F_{r['variant']}_seed{r['seed']:02d}.npy"), r["F"])
        if r["hv_curve"].size > 0:
            np.save(os.path.join(outdir,
                f"hv_{r['variant']}_seed{r['seed']:02d}.npy"), r["hv_curve"])
    return rows, df


def summarize_v2(df: pd.DataFrame, baseline: str = "baseline_nsga3",
                 alpha: float = 0.05, outdir: str = "results_v2"):
    summary = df.groupby("variant")[METRIC_COLS].agg(['mean', 'std']).round(4)
    summary.to_csv(os.path.join(outdir, "summary_mean_std.csv"))
    print("\n=== Mean +/- std per variant ===")
    print(summary)

    base = df[df.variant == baseline].set_index("seed")
    rows = []
    metrics = ["best_f1_time", "best_f2_cost", "best_f3_neg_acc",
               "best_f4_neg_cyber", "best_f5_energy", "hv"]
    # Bonferroni over the number of hypotheses actually tested
    bonf_alpha = alpha / len(metrics)
    for v in df.variant.unique():
        if v == baseline:
            continue
        cmp = df[df.variant == v].set_index("seed")
        common = base.index.intersection(cmp.index)
        for m in metrics:
            a = base.loc[common, m].values
            b = cmp.loc[common, m].values
            mask = ~(np.isnan(a) | np.isnan(b))
            a, b = a[mask], b[mask]
            if len(a) < 3:
                rows.append([v, m, len(a), np.nan, np.nan, np.nan,
                             np.nan, np.nan, np.nan, False])
                continue
            t, p = scstats.ttest_rel(a, b)
            diff = a - b
            d = diff.mean() / (diff.std(ddof=1) + 1e-12)   # Cohen's d_z
            # 95% bootstrap CI on the paired difference (10k resamples)
            rng = np.random.default_rng(0)
            boot = diff[rng.integers(0, len(diff), size=(10000, len(diff)))]
            ci_lo, ci_hi = np.percentile(boot.mean(axis=1), [2.5, 97.5])
            improvement = (b.mean() - a.mean()) / (np.abs(a.mean()) + 1e-12) * 100
            rows.append([v, m, len(a), float(t), float(p), float(d),
                          float(ci_lo), float(ci_hi),
                          float(improvement), bool(p < bonf_alpha)])
    # n_pairs matters here: infeasible runs produce NaN, so a comparison
    # may rest on far fewer matched pairs than the nominal seed count.
    stats_df = pd.DataFrame(rows, columns=["variant", "metric", "n_pairs",
                                            "t", "p_value",
                                            "cohen_d", "ci95_lo", "ci95_hi",
                                            "pct_change_vs_base",
                                            "sig_after_bonferroni"])
    stats_df.to_csv(os.path.join(outdir, "stats_vs_baseline.csv"), index=False)
    print(f"\n=== Paired t-test vs. {baseline}  (Bonferroni alpha={bonf_alpha:.4f}) ===")
    print(stats_df.to_string(index=False))
    return summary, stats_df


# ============================================================================
# 11. Plotting
# ============================================================================
def plot_pareto_v2(rows, outdir: str = "results_v2"):
    import matplotlib.pyplot as plt
    pairs = [(0, 1, "f1 response time (s)", "f2 cost ($)"),
             (0, 3, "f1 response time (s)", "-f4 cyber-resilience"),
             (4, 3, "f5 energy (J)",       "-f4 cyber-resilience"),
             (2, 3, "-f3 accuracy",         "-f4 cyber-resilience")]
    colors = {"baseline_nsga3": "tab:gray", "no_adaptive_ref": "tab:olive",
              "no_topology": "tab:orange", "no_constraint_mut": "tab:green",
              "no_dqn": "tab:red", "no_security": "tab:purple",
              "enhanced": "tab:blue",
              "nsga2": "tab:brown", "nsga2_enh": "tab:cyan", "ctaea": "tab:pink"}
    for (ox, oy, lx, ly) in pairs:
        fig, ax = plt.subplots(figsize=(7, 5))
        plotted = set()
        for r in rows:
            if r["F"] is None:
                continue
            c = colors.get(r["variant"], "k")
            lbl = r["variant"] if r["variant"] not in plotted else None
            ax.scatter(r["F"][:, ox], r["F"][:, oy], c=c, s=20,
                        alpha=0.5, label=lbl)
            plotted.add(r["variant"])
        ax.set_xlabel(lx); ax.set_ylabel(ly)
        ax.set_title(f"Pareto projection: {lx} vs {ly}")
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        out = os.path.join(outdir, f"fig_pareto_{ox}_{oy}.png")
        fig.savefig(out, dpi=300); plt.close(fig)
        print(f"  saved {out}")


def plot_hv_convergence_v2(rows, outdir: str = "results_v2"):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 5))
    by_v = {}
    for r in rows:
        if r["hv_curve"].size == 0:
            continue
        by_v.setdefault(r["variant"], []).append(r["hv_curve"])
    for v, curves in by_v.items():
        L = min(len(c) for c in curves)
        arr = np.stack([c[:L] for c in curves])
        m, s = arr.mean(axis=0), arr.std(axis=0)
        ax.plot(np.arange(L), m, label=v)
        ax.fill_between(np.arange(L), m - s, m + s, alpha=0.2)
    ax.set_xlabel("generation"); ax.set_ylabel("Hypervolume")
    ax.set_title("HV convergence (mean +/- std across Monte-Carlo seeds)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    out = os.path.join(outdir, "fig_hv_convergence.png")
    fig.savefig(out, dpi=300); plt.close(fig)
    print(f"  saved {out}")


def plot_radar_v2(summary: pd.DataFrame, outdir: str = "results_v2"):
    import matplotlib.pyplot as plt
    metrics = ["hv", "best_f1_time", "best_f2_cost",
               "best_f4_neg_cyber", "best_f5_energy"]
    means = summary.xs('mean', level=1, axis=1)[metrics].copy()
    for m in ["best_f1_time", "best_f2_cost", "best_f4_neg_cyber",
              "best_f5_energy"]:
        col = means[m]
        means[m] = (col.max() - col) / (col.max() - col.min() + 1e-12)
    col = means["hv"]
    means["hv"] = (col - col.min()) / (col.max() - col.min() + 1e-12)
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    for v in means.index:
        vals = means.loc[v].tolist() + [means.loc[v].iloc[0]]
        ax.plot(angles, vals, label=v); ax.fill(angles, vals, alpha=0.10)
    ax.set_xticks(angles[:-1]); ax.set_xticklabels(metrics, fontsize=8)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=9)
    fig.tight_layout()
    out = os.path.join(outdir, "fig_radar.png")
    fig.savefig(out, dpi=300); plt.close(fig)
    print(f"  saved {out}")


def plot_holdout_gap(df: pd.DataFrame, outdir: str = "results_v2"):
    """In-sample vs held-out cyber-resilience, per variant.

    This is the figure that carries the methodological contribution: the
    distance between the two bars is how much of each variant's reported
    security is fitted to the single attack draw it was optimised on.
    """
    import matplotlib.pyplot as plt
    if "holdout_cyber_mean" not in df.columns:
        print("  [skip] no hold-out columns in this results file")
        return
    g = df.groupby("variant").agg(
        ins=("best_f4_neg_cyber", lambda s: -s.mean()),
        out=("holdout_cyber_mean", "mean"),
        err=("holdout_cyber_std", "mean")).dropna()
    if g.empty:
        print("  [skip] hold-out columns present but empty")
        return
    g = g.sort_values("out", ascending=False)
    x = np.arange(len(g)); w = 0.38
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - w / 2, g["ins"], w, label="in-sample (optimistic)",
           color="tab:red", alpha=0.75)
    ax.bar(x + w / 2, g["out"], w, yerr=g["err"], capsize=4,
           label="held out, unseen attacks", color="tab:blue", alpha=0.85)
    for i, (a, b) in enumerate(zip(g["ins"], g["out"])):
        ax.annotate(f"-{100*(a-b):.0f} pp", (i, max(a, b) + 0.03),
                    ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(g.index, rotation=30, ha="right")
    ax.set_ylabel("cyber-resilience score"); ax.set_ylim(0, 1.25)
    ax.set_title("Generalisation gap of the cyber-resilience objective")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = os.path.join(outdir, "fig_holdout_gap.png")
    fig.savefig(out, dpi=300); plt.close(fig)
    print(f"  saved {out}")


def plot_scenario_map(sc: QuakeScenario, solution=None,
                      outdir: str = "results_final",
                      fname: str = "fig_scenario_map.png",
                      show_title: bool = False):
    """Figure 2 — the post-earthquake district and the fleet deployment.

    Drawn from the realised scenario rather than sketched by hand, so every
    element in it is the same data the optimiser sees: surviving sensors,
    rendezvous points by state, rubble discs, the severe-damage radius, the
    four routes, and the air-to-air links at the instant of the last
    collection.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    if solution is None:
        solution = security_only_baseline(sc)
    fig, ax = plt.subplots(figsize=(8.5, 8))
    km = 1e-3

    cx, cy = sc.quake_epicenter
    ax.add_patch(Circle((cx * km, cy * km), sc.quake_radius * km,
                        fc="tab:red", alpha=0.06, ec="tab:red", ls="--", lw=1))
    for (rx, ry, r) in sc.rubble_blocks:
        ax.add_patch(Circle((rx * km, ry * km), r * km, fc="dimgray",
                            alpha=0.30, ec="none"))

    ax.scatter(sc.sensor_xy[:, 0] * km, sc.sensor_xy[:, 1] * km, s=9,
               c="tab:blue", alpha=0.55, label=f"surviving sensors (N={sc.N})")
    sp = np.array(sorted(sc.spoofed_sensors), dtype=int)
    if sp.size:
        ax.scatter(sc.sensor_xy[sp, 0] * km, sc.sensor_xy[sp, 1] * km, s=34,
                   facecolors="none", edgecolors="tab:red", lw=1.1,
                   label=f"spoofed nodes ({sp.size})")

    alive = sc.rp_alive_mask()
    jam = np.array([m in sc.jammed_rp for m in range(sc.M)])
    ax.scatter(sc.rp_xy[alive & ~jam, 0] * km, sc.rp_xy[alive & ~jam, 1] * km,
               s=70, marker="^", c="tab:green", ec="k", lw=.5, label="RP, clear")
    ax.scatter(sc.rp_xy[alive & jam, 0] * km, sc.rp_xy[alive & jam, 1] * km,
               s=70, marker="^", c="tab:orange", ec="k", lw=.5, label="RP, jammed")
    ax.scatter(sc.rp_xy[~alive, 0] * km, sc.rp_xy[~alive, 1] * km,
               s=70, marker="x", c="k", label="RP destroyed by the quake")
    ax.scatter([sc.base_xy[0] * km], [sc.base_xy[1] * km], s=190, marker="*",
               c="gold", ec="k", lw=.8, zorder=5, label="staging base")

    ax.add_patch(Circle((sc.base_xy[0] * km, sc.base_xy[1] * km),
                        sc.R_fanet * km, fc="none", ec="tab:purple", ls=":",
                        lw=1.2, alpha=.8))
    ax.annotate(f"FANET range {sc.R_fanet/1000:.1f} km",
                (sc.base_xy[0] * km + sc.R_fanet * km * .70,
                 sc.base_xy[1] * km + sc.R_fanet * km * .70),
                color="tab:purple", fontsize=8)

    ax.set_xlabel("x (km)"); ax.set_ylabel("y (km)")
    if show_title:                       # off by default: in the paper the
        ax.set_title(                    # LaTeX caption carries the title
            f"Post-earthquake district: {sc.area_size/1000:.0f}×"
            f"{sc.area_size/1000:.0f} km, {sc.K_uav} UAVs, "
            f"{int(alive.sum())}/{sc.M} RPs operational")
    ax.set_aspect("equal"); ax.grid(alpha=.25)
    ax.legend(loc="upper left", fontsize=8, framealpha=.9)
    fig.tight_layout()
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, fname)
    fig.savefig(out, dpi=300); plt.close(fig)
    print(f"  saved {out}")
    return out


SENSITIVITY_SWEEPS = {
    # the two attack axes
    "spoofing_intensity": [0.0, 0.05, 0.10, 0.20, 0.35, 0.50],
    "jamming_density": [0.0, 0.10, 0.15, 0.25, 0.40, 0.60],
    # the two network axes — the ones an Ad Hoc Networks reviewer asks about
    # first, because that is where the coverage/connectivity tension lives
    "K_uav": [2, 3, 4, 6, 8],
    "fanet_sens_dbm": [-80.0, -85.0, -90.0, -95.0, -100.0],
}


def run_sensitivity(param: str, n_seeds: int = 5, n_gen: int = 200,
                    pop_size: int = 120, variants=("enhanced", "no_dqn"),
                    outdir: str = "results_final"):
    """Sweep one scenario parameter, reporting held-out security as well.

    The in-sample cyber-resilience is optimistically biased by
    construction, so a sensitivity curve drawn from it would inherit that
    bias at every point of the sweep. Both curves are produced.
    """
    grid = SENSITIVITY_SWEEPS[param]
    rec = []
    for val in grid:
        for v in variants:
            for s in range(n_seeds):
                sc = QuakeScenario(seed=3000 + s, **{param: val}).realize()
                r = run_experiment_v2(variant=v, n_gen=n_gen,
                                      pop_size=pop_size, sc=sc, seed=s)
                rec.append({
                    "param": param, "value": val, "variant": v, "seed": s,
                    "feasible": r["feasible"],
                    "cyber_in": -r["best_f4_neg_cyber"],
                    "cyber_out": r["holdout_cyber_mean"],
                    "accuracy": -r["best_f3_neg_acc"],
                    "conn": r["fanet_conn_frac"],
                    "n_disc": r["n_rp_disconnected"],
                })
                print(f"  {param}={val} {v} seed={s} "
                      f"feasible={r['feasible']}", flush=True)
    df = pd.DataFrame(rec)
    os.makedirs(outdir, exist_ok=True)
    df.to_csv(os.path.join(outdir, f"sensitivity_{param}.csv"), index=False)
    return df


def plot_sensitivity(df: pd.DataFrame, outdir: str = "results_final"):
    import matplotlib.pyplot as plt
    param = df["param"].iloc[0]
    # A networking reader thinks in range, not in receiver sensitivity:
    # convert the swept dBm into the air-to-air range it produces.
    xlabel = param
    if param == "fanet_sens_dbm":
        ref = QuakeScenario()
        margin = ref.P_tx_uav_dbm - df["value"]
        df = df.assign(value=(10 ** ((margin - 20 * np.log10(ref.f_c)
                                      - 20 * np.log10(4 * np.pi / 3e8)) / 20.0)
                              / 1000.0).round(2))
        xlabel = "air-to-air range (km)"
    elif param == "K_uav":
        xlabel = "fleet size $K$ (UAVs)"
    panels = [("cyber_out", "cyber-resilience (held out)"),
              ("accuracy", "surveillance accuracy"),
              ("conn", "FANET connectivity"),
              ("feasible", "feasible-run rate")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    # Distinct line style and marker per variant. Without this, curves that
    # coincide exactly -- the feasible-run rate is identical for both
    # variants on three of the four sweeps -- are hidden by whichever is
    # drawn last, which reads as a missing series rather than an overlap.
    style = {"enhanced":  dict(ls="-",  marker="o", lw=2.6, ms=9,  zorder=3),
             "no_dqn":    dict(ls="--", marker="s", lw=1.8, ms=6,  zorder=4,
                               alpha=.9)}
    for ax, (col, label) in zip(axes.ravel(), panels):
        for v, sub in df.groupby("variant"):
            g = sub.groupby("value")[col]
            m, sd = g.mean(), g.std()
            st = style.get(v, dict(ls="-", marker="o", lw=2.0, ms=7))
            ax.errorbar(m.index, m.values, yerr=sd.values, capsize=3,
                        label=v, **st)
        if col == "feasible":
            piv = df.pivot_table(index="value", columns="variant",
                                 values="feasible", aggfunc="mean")
            if piv.shape[1] > 1 and piv.nunique(axis=1).max() == 1:
                ax.text(.5, .06, "curves coincide exactly",
                        transform=ax.transAxes, ha="center", fontsize=9,
                        style="italic", color="#555")
        if col == "cyber_out":       # show the optimistic bound alongside
            g = df[df.variant == "enhanced"].groupby("value")["cyber_in"]
            ax.plot(g.mean().index, g.mean().values, "--", color="tab:red",
                    alpha=0.7, label="enhanced, in-sample (biased)")
        ax.set_xlabel(xlabel); ax.set_ylabel(label)
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle(f"Sensitivity to {xlabel}")
    fig.tight_layout()
    out = os.path.join(outdir, f"fig_sensitivity_{param}.png")
    fig.savefig(out, dpi=300); plt.close(fig)
    print(f"  saved {out}")


# ============================================================================
# 12. Main
# ============================================================================
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="smoke",
                    choices=["smoke", "mc", "final", "sensitivity"])
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--gen", type=int, default=100)
    ap.add_argument("--pop", type=int, default=120)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--outdir", default="results_v2")
    ap.add_argument("--param", default=None,
                    help="sensitivity: run only this sweep (parallel launch)")
    args = ap.parse_args()

    if args.mode == "smoke":
        print("[smoke] pipeline validation on seed 0 — all variants, short run")
        sc = QuakeScenario(seed=0).realize()
        print(f"  scenario: N={sc.N} sensors, M={sc.M} RPs, "
              f"{len(sc.spoofed_sensors)} spoofed, "
              f"{len(sc.destroyed_rp)} RPs destroyed, "
              f"{len(sc.jammed_rp)} jammed")
        rows = [run_experiment_v2(variant=v, n_gen=30, sc=sc, seed=0)
                for v in VARIANTS]
        rows, box = finalize_hv(rows)
        for r in rows:
            print(f"  {r['variant']:>18s}  HV={r['hv']:.4f}  "
                  f"|P|={r['n_solutions']:3d}  "
                  f"cyber={-r['best_f4_neg_cyber']:.3f}  "
                  f"acc={-r['best_f3_neg_acc']:.3f}  "
                  f"s1={r['s1_detection']:.2f} s2={r['s2_integrity']:.2f} "
                  f"s3={r['s3_quorum']:.2f}  "
                  f"FNR={r['fnr']:.2f} FPR={r['fpr']:.2f}  "
                  f"act={r['dqn_actions']}  t={r['runtime_s']:.1f}s")
    elif args.mode == "final":
        print(f"[final] {args.runs} seeds x {len(VARIANTS)} variants x "
              f"{args.gen} gen (pop {args.pop}), {args.jobs} workers",
              flush=True)
        rows, df = monte_carlo_parallel(n_runs=args.runs, n_gen=args.gen,
                                        pop_size=args.pop, jobs=args.jobs,
                                        outdir=args.outdir)
        summary, _ = summarize_v2(df, outdir=args.outdir)
        plot_pareto_v2(rows, outdir=args.outdir)
        plot_hv_convergence_v2(rows, outdir=args.outdir)
        plot_holdout_gap(df, outdir=args.outdir)
        plot_radar_v2(summary, outdir=args.outdir)
    elif args.mode == "mc":
        rows, df = monte_carlo_v2(n_runs=args.runs, n_gen=args.gen,
                                  outdir=args.outdir)
        summary, _ = summarize_v2(df, outdir=args.outdir)
        plot_pareto_v2(rows, outdir=args.outdir)
        plot_hv_convergence_v2(rows, outdir=args.outdir)
        plot_holdout_gap(df, outdir=args.outdir)
        plot_radar_v2(summary, outdir=args.outdir)
    else:
        todo = ([args.param] if args.param else list(SENSITIVITY_SWEEPS))
        for param in todo:
            print(f"[sensitivity] sweeping {param}", flush=True)
            d = run_sensitivity(param, n_seeds=args.runs, n_gen=args.gen,
                                pop_size=args.pop, outdir=args.outdir)
            plot_sensitivity(d, outdir=args.outdir)
