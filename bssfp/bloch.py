"""Bloch engine used by every simulation.

Any event (RF pulse, free precession, a whole shaped pulse) is a per-pixel
affine map M -> A M + b, with A of shape (pixels, 3, 3) and b (pixels, 3).
Rotations are right-handed; an off-resonance of +f Hz turns Mxy by +2*pi*f*t.
"""
from dataclasses import dataclass

import numpy as np

TOLERANCE = 1e-10
MAX_CYCLES = 10000


@dataclass
class Event:
    A: np.ndarray
    b: np.ndarray
    duration: float = 0.0

    def __call__(self, m):
        return np.einsum("pij,pj->pi", self.A, m) + self.b

    def then(self, other):
        """The event 'self followed by other'."""
        return Event(other.A @ self.A, other(self.b), self.duration + other.duration)


def rotation(vector):
    """Rotation matrices about vector (pixels, 3); its length is the angle (rad)."""
    vector = np.asarray(vector, dtype=float)
    angle = np.linalg.norm(vector, axis=1)
    axis = vector / np.where(angle > 0, angle, 1.0)[:, None]
    x, y, z = axis.T
    zero = np.zeros_like(x)
    K = np.array([[zero, -z, y], [z, zero, -x], [-y, x, zero]]).transpose(2, 0, 1)
    s, c = np.sin(angle)[:, None, None], np.cos(angle)[:, None, None]
    return c * np.eye(3) + s * K + (1 - c) * axis[:, :, None] * axis[:, None, :]


def hard_pulse(flip_deg, phase, n):
    """Instantaneous RF pulse. Flip angle and phase may differ in every pixel."""
    flip = np.broadcast_to(np.deg2rad(flip_deg), (n,))
    phase = np.broadcast_to(phase, (n,))
    vector = np.column_stack((flip * np.cos(phase), flip * np.sin(phase), np.zeros(n)))
    return Event(rotation(vector), np.zeros((n, 3)))


def free_precession(freq_hz, duration, T1, T2):
    """Off-resonance rotation with T1 recovery and T2 decay (M0 = 1)."""
    freq_hz = np.asarray(freq_hz, dtype=float)
    angle = 2 * np.pi * freq_hz * duration
    A = rotation(np.column_stack((0 * angle, 0 * angle, angle)))
    e1, e2 = np.exp(-duration / T1), np.exp(-duration / T2)
    b = np.zeros((freq_hz.size, 3))
    b[:, 2] = 1 - e1
    return Event(np.array([e2, e2, e1])[:, None] * A, b, duration)


def add_phase(pulse, phase):
    """The same pulse played with an extra constant RF phase (phase cycling)."""
    n = len(pulse.b)
    turn = rotation(np.tile([0.0, 0.0, phase], (n, 1)))
    A = turn @ pulse.A @ turn.transpose(0, 2, 1)
    return Event(A, np.einsum("pij,pj->pi", turn, pulse.b), pulse.duration)


@dataclass
class SteadyState:
    echoes: np.ndarray          # complex signal at TE, (TRs in the cycle, pixels)
    signal: np.ndarray          # the same after removing the global RF/ADC phase cycle
    errors: np.ndarray = None   # convergence history (only when iterated)
    n_TR: int = 0

    @property
    def magnitude(self):
        return np.abs(self.echoes).mean(axis=0)


def bssfp(freq_hz, pulses, cycle, ph, iterate=False):
    """Steady state of a bSSFP sequence.

    pulses : one Event per TR of the repeating pattern ([P] or [P1, P2])
    cycle  : global RF phase of each TR, e.g. (0, pi) for 0:180; the ADC follows it
    TE and TR are counted between pulse centres, so shaped pulses are allowed.

    By default the periodic state is solved exactly from M = A M + b. With
    iterate=True the sequence is played TR by TR from equilibrium until it
    repeats, which also gives the convergence history.
    """
    n_tr = max(len(pulses), len(cycle))
    train = [add_phase(pulses[i % len(pulses)], cycle[i % len(cycle)]) for i in range(n_tr)]
    to_echo, to_next = [], []
    for i, pulse in enumerate(train):
        following = train[(i + 1) % n_tr]
        before = free_precession(freq_hz, ph.TE - pulse.duration / 2, ph.T1, ph.T2)
        after = free_precession(freq_hz, ph.TR - ph.TE - following.duration / 2, ph.T1, ph.T2)
        to_echo.append(pulse.then(before))
        to_next.append(after)

    def play(m):
        echoes = []
        for first, second in zip(to_echo, to_next):
            m = first(m)
            echoes.append(m[:, 0] + 1j * m[:, 1])
            m = second(m)
        return m, np.array(echoes)

    errors = None
    if iterate:
        m = np.tile([0.0, 0.0, 1.0], (np.size(freq_hz), 1))
        history = []
        while not history or history[-1] >= TOLERANCE:
            if len(history) == MAX_CYCLES:
                raise RuntimeError("no steady state after MAX_CYCLES cycles")
            new, echoes = play(m)
            history.append(np.max(np.abs(new - m)))
            m = new
        errors = np.array(history)
    else:
        whole = to_echo[0].then(to_next[0])
        for first, second in zip(to_echo[1:], to_next[1:]):
            whole = whole.then(first).then(second)
        m = np.linalg.solve(np.eye(3) - whole.A, whole.b[..., None])[..., 0]
        _, echoes = play(m)

    adc = np.exp(-1j * np.array([cycle[i % len(cycle)] for i in range(n_tr)]))
    return SteadyState(echoes, echoes * adc[:, None], errors,
                       0 if errors is None else errors.size * n_tr)


C0180, C00 = (0.0, np.pi), (0.0,)
CYCLES = {"0:180": C0180, "0:0": C00}


def ideal_signal(ph):
    """|S| on resonance with the nominal flip angle and 0:180: the common reference."""
    pulse = hard_pulse(ph.FA, 0.0, 1)
    return float(np.abs(bssfp(np.zeros(1), [pulse], C0180, ph).echoes[0, 0]))


def tailored_phases(freq_hz, TR):
    """Excitation phases of P1 and P2: +/- half of the phase gained in one TR."""
    half = np.pi * np.asarray(freq_hz) * TR
    return half, -half


def ideal_pair(freq_hz, ph, flip_deg):
    """P1 and P2 as perfect hard pulses: the theory curves only, not the images."""
    return [hard_pulse(flip_deg, phase, np.size(freq_hz)) for phase in tailored_phases(freq_hz, ph.TR)]


def images_from_states(state1, state2):
    """Image 1 = (S1 + S2)/2 and Image 2 = (S1 - S2)/2 (paper, Figure 2)."""
    return (state1 + state2) / 2, (state1 - state2) / 2
