"""Parallel transmission: coil maps, kT-points design and shaped-pulse simulation.

The design follows the method described in the paper (Section 3.2 and Figure 3):
spatial-domain, magnitude-least-squares design of one pulse or of a pair whose
phase difference is held at the off-resonance phase of one TR.
"""
from dataclasses import dataclass

import numpy as np

from .bloch import Event, free_precession, rotation

GAMMA = 42.577e6            # Hz/T
DT = 10e-6                  # s, waveform raster
N_CHANNELS = 8
B1_LIMIT = 7.5e-6           # T, peak RF amplitude per channel (paper)
BLIP = 70e-6                # s, duration of one gradient blip (paper's public code)
BLIP_RAMP = 30e-6           # s
MIN_SUBPULSE = 100e-6       # s, shortest sub-pulse
ITERATIONS = 200            # magnitude-least-squares iterations (paper's public code)
REGULARIZATION = 1e-3       # Tikhonov weight relative to the largest eigenvalue
DK = 4.0                    # 1/m, spacing of the kT-points (paper's public code)

# 13 kT-points on a 2D grid, point-symmetric about the centre of the pulse so
# that the blips cancel. (The paper uses 13 points in 3D; our phantom is 2D.)
_HALF = [(1, 0), (2, 0), (1, 1), (0, 2), (-1, 1), (0, 1)]
KT_POINTS = np.array(_HALF + [(0, 0)] + [(-a, -b) for a, b in reversed(_HALF)]) * DK


# ------------------------------------------------------------------ coil model
def transmit_maps(ph, ring_radius=0.14, wavelength=0.34):
    """Synthetic complex B1+ maps of 8 elements on a ring, (channels, pixels).

    Each element radiates a damped travelling wave. A common real factor per
    pixel then makes the CP-mode sum equal to the S2 map b1_rel exactly, so S2
    and S6 describe the same transmit field. Returns (maps, cp_weights).
    """
    angles = 2 * np.pi * np.arange(N_CHANNELS) / N_CHANNELS
    centres = ring_radius * np.column_stack((np.cos(angles), np.sin(angles)))
    distance = np.linalg.norm(ph.xy[None] - centres[:, None], axis=2)
    maps = np.exp(-2j * np.pi * distance / wavelength + 1j * angles[:, None]) / distance
    cp_weights = np.exp(-1j * angles)
    cp = np.abs(cp_weights @ maps)
    return maps * ph.b1_rel[ph.mask] / cp, cp_weights


# --------------------------------------------------------------------- design
@dataclass
class Design:
    area: np.ndarray            # complex RF area of each sub-pulse, T*s (points, channels)
    k: np.ndarray               # kT-points, 1/m (points, 2)
    subpulse: np.ndarray        # sub-pulse durations, s (points,)

    @property
    def duration(self):
        return self.subpulse.sum() + BLIP * (len(self.k) + 1)

    @property
    def peak_b1(self):
        return float(np.max(np.abs(self.area) / self.subpulse[:, None]))


def _system_matrix(maps, xy, freq, k, subpulse):
    """Small-tip matrix from RF areas (T*s) to transverse magnetization."""
    starts = BLIP + np.concatenate(([0], np.cumsum(subpulse + BLIP)[:-1]))
    remaining = subpulse.sum() + BLIP * (len(k) + 1) - (starts + subpulse / 2)
    encode = np.exp(2j * np.pi * (np.outer(freq, remaining) + xy @ k.T))
    columns = -2j * np.pi * GAMMA * encode[:, :, None] * maps.T[:, None, :]
    return columns.reshape(len(xy), -1)


def design(maps, cp_weights, xy, freq, flip_deg, offsets=(0.0,), k=KT_POINTS,
           regularization=REGULARIZATION):
    """Design len(offsets) pulses together.

    offsets : phase wanted from each pulse on top of a common, free phase.
              (0,) gives one conventional pulse; (+h, -h) gives the P1/P2 pair.
    Sub-pulse durations are the shortest that keep every channel below
    B1_LIMIT; they are shared by the pulses and refined three times because the
    off-resonance phase inside the pulse depends on them.
    """
    target = np.deg2rad(flip_deg)
    turn = np.exp(1j * np.array([np.broadcast_to(o, freq.shape) for o in offsets]))
    subpulse = np.full(len(k), MIN_SUBPULSE)
    common = np.exp(1j * np.angle(cp_weights @ maps))            # start from the CP phase
    for _ in range(3):
        A = _system_matrix(maps, xy, freq, k, subpulse)
        gram = A.conj().T @ A
        weight = regularization * np.linalg.eigvalsh(gram)[-1]
        solve = np.linalg.solve(gram + weight * np.eye(len(gram)), A.conj().T)
        for _ in range(ITERATIONS):
            pulses = solve @ (target * common * turn).T
            reached = (A @ pulses).T
            common = np.exp(1j * np.angle(np.sum(np.exp(1j * np.angle(reached)) / turn, axis=0)))
        areas = pulses.T.reshape(len(offsets), len(k), -1)
        needed = np.max(np.abs(areas), axis=(0, 2)) / B1_LIMIT
        steps = np.maximum(round(MIN_SUBPULSE / DT), np.ceil(needed / DT).astype(int))
        steps[len(k) // 2] += (steps.sum() + (len(k) + 1) * round(BLIP / DT)) % 2   # centre on the raster
        subpulse = steps * DT
    return [Design(area, k, subpulse) for area in areas]


def cp_pulse(cp_weights, flip_deg):
    """One rectangular pulse with the CP-mode phases, as short as B1_LIMIT allows."""
    area = np.deg2rad(flip_deg) / (2 * np.pi * GAMMA)
    steps = int(np.ceil(area / B1_LIMIT / DT))
    steps += steps % 2                                           # centre on the raster
    return Design(area * cp_weights[None, :], np.zeros((1, 2)), np.array([steps * DT]))


# ------------------------------------------------------------------- waveforms
@dataclass
class Waveforms:
    t: np.ndarray               # s, centre of each raster step
    rf: np.ndarray              # T, complex (channels, steps)
    grad: np.ndarray            # T/m, (2, steps) for Gx and Gy


def waveforms(d):
    """RF and gradient blips of a designed pulse on the 10 us raster."""
    blip_steps, ramp_steps = round(BLIP / DT), round(BLIP_RAMP / DT)
    up = (np.arange(ramp_steps) + 0.5) / ramp_steps
    shape = np.concatenate((up, np.ones(blip_steps - 2 * ramp_steps), up[::-1]))
    shape /= shape.sum() * DT                                    # unit area
    # k(t) is the gradient area still to come, so each blip supplies k_before - k_after.
    moments = -np.diff(np.vstack(([0, 0], d.k, [0, 0])), axis=0) / GAMMA
    rf, grad = [], []
    for j, moment in enumerate(moments):
        grad.append(moment[:, None] * shape)
        rf.append(np.zeros((d.area.shape[1], blip_steps), complex))
        if j < len(d.k):
            steps = round(d.subpulse[j] / DT)
            rf.append(np.repeat(d.area[j][:, None] / d.subpulse[j], steps, axis=1))
            grad.append(np.zeros((2, steps)))
    rf, grad = np.hstack(rf), np.hstack(grad)
    return Waveforms((np.arange(rf.shape[1]) + 0.5) * DT, rf, grad)


def play(w, maps, xy, freq, T1, T2):
    """Full Bloch simulation of RF and gradient waveforms.

    With relaxation the waveforms are played raster step by raster step.
    Without it, equal neighbouring steps are one exact longer rotation.
    """
    n, steps = len(xy), w.rf.shape[1]
    relaxing = np.isfinite(T1) or np.isfinite(T2)
    columns = np.vstack((w.rf, w.grad))
    new = np.any(columns[:, 1:] != columns[:, :-1], axis=0) | relaxing
    first = np.concatenate(([0], np.flatnonzero(new) + 1))
    length = np.diff(np.append(first, steps)) * DT
    b1 = 2 * np.pi * GAMMA * length[:, None] * (w.rf[:, first].T @ maps)       # rad
    turn = 2 * np.pi * length[:, None] * (GAMMA * (xy @ w.grad[:, first]).T + freq)
    relax = free_precession(np.zeros(n), DT, T1, T2)
    decay = np.einsum("pii->pi", relax.A)                                      # it is diagonal
    A, b = np.tile(np.eye(3), (n, 1, 1)), np.zeros((n, 3))
    for field, z in zip(b1, turn):
        R = rotation(np.column_stack((field.real, field.imag, z)))
        A = R @ A
        if relaxing:
            A = decay[:, :, None] * A
            b = decay * np.einsum("pij,pj->pi", R, b) + relax.b
    return Event(A, b, steps * DT)


def simulate_pulse(d, maps, ph, freq, relaxation=True):
    """The designed pulse as a Bloch event at every pixel."""
    T1, T2 = (ph.T1, ph.T2) if relaxation else (np.inf, np.inf)
    return play(waveforms(d), maps, ph.xy, freq, T1, T2)


def excitation(event):
    """Flip angle (deg) and phase (rad) of Mxy after the pulse, from equilibrium."""
    m = event(np.tile([0.0, 0.0, 1.0], (len(event.b), 1)))
    mxy = m[:, 0] + 1j * m[:, 1]
    return np.degrees(np.arctan2(np.abs(mxy), m[:, 2])), np.angle(mxy)
