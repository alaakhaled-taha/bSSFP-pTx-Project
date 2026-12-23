"""Imaging gradients, line-by-line k-space acquisition and SENSE separation."""
from dataclasses import dataclass

import numpy as np

from .bloch import add_phase, free_precession
from .ptx import DT, GAMMA

N_RECEIVE = 8
DWELL = 40e-6               # s, ADC sample spacing (our choice; not given in the paper)
RAMP = 200e-6               # s, gradient ramp time
LOBE = 1.0e-3               # s, duration of pre-phasing and rewinding lobes


def receive_maps(n):
    """Synthetic complex receive sensitivities on the full grid (RSS = 1)."""
    y, x = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n), indexing="ij")
    maps = []
    for angle in np.linspace(0, 2 * np.pi, N_RECEIVE, endpoint=False):
        d2 = (x - 1.35 * np.cos(angle)) ** 2 + (y - 1.35 * np.sin(angle)) ** 2
        phase = 0.8 * (-x * np.sin(angle) + y * np.cos(angle)) + angle
        maps.append(np.exp(1j * phase) / (d2 + 0.18 ** 2))
    maps = np.array(maps)
    return maps / np.sqrt(np.sum(np.abs(maps) ** 2, axis=0))


def sense(aliased, maps):
    """Separate two images that overlap with a half-FOV shift (least squares).

    aliased_c(r) = C_c(r) I1(r) + C_c(r + FOV/2) I2(r + FOV/2)
    """
    half = maps.shape[1] // 2
    encoding = np.stack((maps, np.roll(maps, half, axis=1)), axis=-1).transpose(1, 2, 0, 3)
    solution = np.einsum("yxic,yxc->yxi", np.linalg.pinv(encoding), aliased.transpose(1, 2, 0))
    return solution[..., 0], np.roll(solution[..., 1], -half, axis=0)


def combine(images, maps):
    """Coil combination of a fully sampled scan (sensitivities have RSS = 1)."""
    return np.sum(np.conj(maps) * images, axis=0)


def add_noise(kspace, fraction, ideal, seed=42):
    """Complex white noise whose RMS per coil image pixel is fraction * ideal."""
    rng = np.random.default_rng(seed)
    sigma = ideal * fraction * np.sqrt(kspace[0].size / 2)
    return kspace + sigma * (rng.standard_normal(kspace.shape) + 1j * rng.standard_normal(kspace.shape))


# --------------------------------------------- explicit gradients, line by line
def _trapezoid(area, duration):
    steps, ramp = round(duration / DT), round(RAMP / DT)
    shape = np.minimum(1, np.minimum(np.arange(steps) + 0.5, steps - np.arange(steps) - 0.5) / ramp)
    return area * shape / (shape.sum() * DT)


@dataclass
class Readout:
    """Gradients from the end of one RF pulse to the start of the next."""
    grad: np.ndarray            # T/m, (2, raster steps): Gx, Gy
    samples: np.ndarray         # raster index of every ADC sample

    @property
    def k(self):
        """gamma * gradient area played since the pulse, 1/m, at each raster edge."""
        return np.hstack((np.zeros((2, 1)), GAMMA * DT * np.cumsum(self.grad, axis=1)))


def readout(ph, line, pulse_duration):
    """Balanced gradients of one TR: frequency encoding on x, phase encoding on y."""
    n, dk = ph.n, 1 / (ph.n * ph.pitch)
    steps = round((ph.TR - pulse_duration) / DT)
    echo = round((ph.TE - pulse_duration / 2) / DT)
    dwell, ramp, lobe = round(DWELL / DT), round(RAMP / DT), round(LOBE / DT)
    samples = echo + (np.arange(n) - n // 2) * dwell
    grad = np.zeros((2, steps))
    first, last = samples[0], samples[-1] + dwell
    level = dk / (GAMMA * DWELL)
    rising = (np.arange(ramp) + 0.5) / ramp * level
    grad[0, first - ramp:first] = rising
    grad[0, first:last] = level
    grad[0, last:last + ramp] = rising[::-1]
    before = (rising.sum() + level * (echo - first)) * DT
    after = (level * (last - echo) + rising.sum()) * DT
    encode = (line - n // 2) * dk / GAMMA
    grad[:, :lobe] += np.array([_trapezoid(-before, LOBE), _trapezoid(encode, LOBE)])
    grad[:, -lobe:] += np.array([_trapezoid(-after, LOBE), _trapezoid(-encode, LOBE)])
    return Readout(grad, samples)


def scan(ph, freq, pulses, cycle, maps):
    """Play a bSSFP scan TR by TR with explicit Gx, Gy and ADC samples.

    pulses and cycle repeat as in bloch.bssfp. The scan starts in the steady
    state and TR number l acquires line l, so with [P1, P2] the even lines
    follow P1 and the odd lines P2. Off-resonance and T2 decay continue during
    the readout. Returns k-space per coil and the change of the steady state
    over the whole scan, which is zero if the gradients are really balanced.
    """
    n, n_tr = ph.n, max(len(pulses), len(cycle))
    train = [add_phase(pulses[i % len(pulses)], cycle[i % len(cycle)]) for i in range(n_tr)]
    receive = maps[:, ph.mask]
    trs = [p.then(free_precession(freq, ph.TR - p.duration, ph.T1, ph.T2)) for p in train]
    whole = trs[0]
    for tr in trs[1:]:
        whole = whole.then(tr)
    start = m = np.linalg.solve(np.eye(3) - whole.A, whole.b[..., None])[..., 0]
    kspace = np.empty((len(maps), n, n), complex)
    for line in range(n):
        pulse, phase = train[line % n_tr], cycle[line % len(cycle)]
        ro = readout(ph, line, pulse.duration)
        m = pulse(m)
        mxy, k = m[:, 0] + 1j * m[:, 1], ro.k
        t = ro.samples * DT
        evolve = np.exp(2j * np.pi * (np.outer(t, freq) + (ph.xy @ k[:, ro.samples]).T)
                        - t[:, None] / ph.T2)
        kspace[:, line] = ((evolve * mxy) @ receive.T).T * np.exp(-1j * phase)
        rest = ro.grad.shape[1] * DT
        mxy = mxy * np.exp(2j * np.pi * (freq * rest + ph.xy @ k[:, -1]) - rest / ph.T2)
        m = np.column_stack((mxy.real, mxy.imag, 1 + (m[:, 2] - 1) * np.exp(-rest / ph.T1)))
    return kspace, float(np.max(np.abs(m - start)))


def coil_images(kspace, ph):
    """Inverse Fourier transform of scan() data onto the phantom grid."""
    k = (np.arange(ph.n) - ph.n // 2) / (ph.n * ph.pitch)
    ex = np.exp(-2j * np.pi * np.outer(k, ph.x[0])) / ph.n
    ey = np.exp(-2j * np.pi * np.outer(k, ph.y[:, 0])) / ph.n
    return np.einsum("ly,cls,sx->cyx", ey, kspace, ex, optimize=True)
