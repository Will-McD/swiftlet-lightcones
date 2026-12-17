#!/bin/env python
"""
This module is used to define the SPH kernels used by SWIFT simulations.

FLAMINGO and COLIBRE use different SPH kernels:

*   COLIBRE: quartic spline SPH kernel
*   FLAMINGO: Wendland C2 kernel

The definitions of both kernels are from SWIFT's src/kernel_hydro.h (QUARTIC_SPLINE_KERNEL and HYDRO_DIMENSION_3D).

This module uses the same ProjectedKernel class from LightconeIO's lightcone_io/kernel.py but for both the quartic
spline and Wedland-C2 kernels.

Here we adopt the same conventions as SWIFT and LightconeIO:

    u = r / h, where h is the particle's smoothing length. The kernel's support ends at u = kernel_gamma (H = gamma h)
    W(r, h) = kernel_eval(r / h) / h**3                          (normalised: integral of W over all space is 1)
    W_2D(R, h) = ProjectedKernel()(R / h) / h**2                 (projected: integral over the plane is 1)

As an example, a particle of mass m adds m * kernel_eval(r / h) / h**3 to the density at distance r, and
m * projected(R / h) / h**2 to the surface density at projected distance R.
"""

import numpy as np
import h5py

from dataclasses import dataclass, field
from scipy import integrate, interpolate
from . import hdf5stream_reader

__all__ = [
    "SPHKernel",
    "KERNELS",
    "get_kernel",
    "kernel_from_snapshot",
    "kernel_of_simulation",
    "ProjectedKernel",
    "WENDLAND_C2",
    "QUARTIC_SPLINE",
]


def _plus(x):
    """Returns max(x, 0)."""
    return np.maximum(x, 0.0)


@dataclass(frozen=True, eq=False)
class SPHKernel:
    """
    One of SWIFT's SPH kernels in 3D, from its piecewise polynomial table.

    :ivar name:                 SWIFT's name of the kernel, as in a snapshot's HydroScheme/Kernel function
    :vartype name:              str
    :ivar gamma:                the support over the smoothing length, H / h (SWIFT's float kernel_gamma)
    :vartype gamma:             float
    :ivar constant:             normalisation of the kernel's shape in q = r / H, see eval_analytic
    :vartype constant:          float
    :ivar ivals_over_gamma:     number of sub-intervals over gamma, rounded down as SWIFT's
    :vartype ivals_over_gamma:  float
    :ivar origin:               the origin of t in each sub-interval, and of the zero row for u >= gamma
    :vartype origin:            numpy.ndarray
    :ivar coeffs:               polynomial coefficients of each sub-interval, highest degree first, and a zero row
    :vartype coeffs:            numpy.ndarray
    :ivar shape:                the kernel's formula in q = u / gamma without its normalisation, to check the table
    :vartype shape:             callable
    """

    name: str
    gamma: float
    constant: float
    ivals_over_gamma: float
    origin: np.ndarray = field(repr=False)
    coeffs: np.ndarray = field(repr=False)
    shape: object = field(repr=False)

    @property
    def degree(self):
        """Degree of the polynomials."""
        return self.coeffs.shape[1] - 1

    @property
    def ivals(self):
        """Number of sub-intervals of [0, gamma)."""
        return self.coeffs.shape[0] - 1

    @property
    def knots(self):
        """The joins between the sub-intervals, inside the support."""
        return self.origin[1:-2]

    @property
    def root(self):
        """W(0), the self contribution, for h = 1."""
        return float(self.coeffs[0, -1])

    @property
    def norm(self):
        """The volume of the kernel's support for h = 1."""
        return 4.0 / 3.0 * np.pi * self.gamma**3

    def eval(self, u):
        """
        Returns the kernel W(u) for h = 1 (multiply by h**-3).

        Zero for u >= gamma.

        :param  u:  distance over smoothing length, r / h (not negative)
        :type   u:  float or numpy.ndarray
        """
        u = np.asarray(u, dtype=float)

        # Pick the sub-interval of the table, use the last all zero row for u >= gamma
        clipped = np.minimum(u, self.gamma)
        ind = np.where(u >= self.gamma, self.ivals, (clipped * self.ivals_over_gamma).astype(int))

        # Horner's scheme in the local variable, about the sub-interval's origin
        t = u - self.origin[ind]
        coeffs = self.coeffs[ind]
        w = coeffs[..., 0]
        for k in range(1, self.degree + 1):
            w = w * t + coeffs[..., k]

        return np.maximum(w, 0.0)

    def eval_analytic(self, u):
        """
        Returns the kernel W(u) for h = 1 from its formula (Dehnen & Aly 2012, table 1).

        Check with: constant / gamma**3 * shape(u / gamma).

        :param  u:  distance over smoothing length, r / h (not negative)
        :type   u:  float or numpy.ndarray
        """
        q = np.asarray(u, dtype=float) / self.gamma
        return self.constant / self.gamma**3 * np.where(q < 1.0, self.shape(q), 0.0)

    def projected_integrate(self, u):
        """
        Returns the kernel projected along a line of sight.

        For h = 1 (multiply by h**-2) give the integral of W over z at the projected distance u = R / h.

        :param  u:  projected distance over smoothing length, R / h (a float, not an array)
        :type   u:  float
        """
        u = float(u)  # not implemented for array input

        # Avoid integration errors if u is out of range
        if u >= self.gamma:
            return 0.0

        def integrand(qz):
            return self.eval(np.sqrt(u**2 + qz**2))

        # symmetric in qz: integrate one half, with the kinks where the line crosses the knots as break points
        qz_max = np.sqrt(self.gamma**2 - u**2)
        points = np.sqrt(self.knots[self.knots > u] ** 2 - u**2)
        result, _ = integrate.quad(integrand, 0.0, qz_max, points=points if len(points) else None)
        return 2.0 * result


# Wendland C2 (FLAMINGO): constant 21 / (2 pi), shape (1 - q)^4 (1 + 4 q)
WENDLAND_C2 = SPHKernel(
    name="Wendland C2",
    gamma=1.9364917278289795,  # (float)sqrt(15/4)
    constant=21.0 / (2.0 * np.pi),
    ivals_over_gamma=2.065591059603668,
    origin=np.asarray([0.0, 0.9682458639144897, 1.4523687362670898, 1.9364917278289795, 1.9364917278289795]),
    coeffs=np.asarray(
        [
            [0.0676042888394359, -0.4909317978874823, 1.2675804873830907, -1.2273295640873905, 0.0, 0.4602486125460297],
            [
                0.0676042888394359,
                -0.16364393262916077,
                0.0,
                0.3068323910218476,
                -0.2970891935218974,
                0.08629661485238058,
            ],
            [
                0.0676042888394359,
                -2.014764810783741e-08,
                -0.15844756092288392,
                0.15341622384355558,
                -0.055704242073993125,
                0.007191387891262731,
            ],
            [0.0676042888394359, 0.16364393262916077, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # u >= gamma
        ]
    ),
    shape=lambda q: (1.0 - q) ** 4 * (1.0 + 4.0 * q),
)

# Quartic spline, M5 (COLIBRE): constant 15625 / (512 pi), shape (1 - q)^4 - 5 (3/5 - q)^4 + 10 (1/5 - q)^4
QUARTIC_SPLINE = SPHKernel(
    name="Quartic spline (M5)",
    gamma=2.0189321041107178,  # (float)sqrt(375/92)
    constant=15625.0 / (512.0 * np.pi),
    ivals_over_gamma=2.4765567845593095,
    origin=np.asarray(
        [0.0, 0.8075728416442871, 1.2113592624664307, 1.6151456832885742, 2.0189321041107178, 2.0189321041107178]
    ),
    coeffs=np.asarray(
        [
            [0.42628440457591743, 0.0, -0.6950289008076896, 0.0, 0.4343930506944791],
            [-0.28418960305061164, 0.2295038053013444, 0.27801156032307583, -0.4116100739301256, 0.14353857327295833],
            [-0.28418960305061164, -0.2295038053013444, 0.27801156032307583, -0.14967639052004567, 0.03021864700483333],
            [
                0.07104740076265291,
                -0.1147519026506722,
                0.06950289008076896,
                -0.018709548815005708,
                0.001888665437802083,
            ],
            [0.07104740076265291, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],  # u >= gamma
        ]
    ),
    shape=lambda q: _plus(1.0 - q) ** 4 - 5.0 * _plus(0.6 - q) ** 4 + 10.0 * _plus(0.2 - q) ** 4,
)

# the kernels by short name
KERNELS = {"wendland_c2": WENDLAND_C2, "quartic_spline": QUARTIC_SPLINE}


def _key(name):
    """Returns a name without case, spaces, underscores, hyphens or brackets, to compare kernel names."""
    return "".join(c for c in str(name).lower() if c.isalnum())


# every name a kernel is known by (short hand, SWIFT's name, and SWIFT's configure option)
_ALIASES = {
    _key(alias): kernel
    for kernel, aliases in (
        (WENDLAND_C2, ("wendland_c2", "Wendland C2", "wendland-C2", "c2")),
        (QUARTIC_SPLINE, ("quartic_spline", "Quartic spline (M5)", "quartic-spline", "quartic", "m5")),
    )
    for alias in aliases
}


def get_kernel(kernel):
    """
    Returns an SPHKernel from its name ("wendland_c2" or "quartic_spline"), SWIFT's naming scheme ("Wendland C2",
    "Quartic spline (M5)") given by a snapshot's HydroScheme/Kernel function attribute or SWIFT's configure option
    (--with-kernel=wendland-C2 or quartic-spline).

    :param  kernel: the kernel's name (str, or bytes as read from a snapshot's attribute), or an SPHKernel
    :type   kernel: str or bytes or SPHKernel
    """
    if isinstance(kernel, SPHKernel):
        return kernel
    if np.ndim(kernel) == 1 and np.size(kernel) == 1:  # an attribute read as a 1-element array
        kernel = np.ravel(kernel)[0]
    if isinstance(kernel, bytes):  # as h5py reads SWIFT's attributes, e.g. np.bytes_(b"Wendland C2")
        kernel = kernel.decode()
    try:
        return _ALIASES[_key(kernel)]
    except KeyError:
        raise ValueError(f"unknown SPH kernel {kernel!r}: one of {list(KERNELS)}") from None


def kernel_from_snapshot(snapshot):
    """
    Returns the SPHKernel a SWIFT simulation was run with, from a snapshot's HydroScheme/Kernel function attribute.

    :param  snapshot:   a snapshot file: its path, or an open h5py.File
    :type   snapshot:   str or h5py.File
    """
    import h5py

    if isinstance(snapshot, h5py.File):
        return get_kernel(snapshot["HydroScheme"].attrs["Kernel function"])
    with h5py.File(snapshot, "r") as infile:
        return get_kernel(infile["HydroScheme"].attrs["Kernel function"])


def kernel_of_simulation(simulation, snapshot_number=None):
    """
    Returns the SPHKernel a simulation was run with, from the HydroScheme/Kernel function of one of its snapshots.

    :param  simulation:         the simulation
    :type   simulation:         swiftlet.Simulation
    :param  snapshot_number:    the snapshot to read it from. If None, the snapshot at redshift 0
    :type   snapshot_number:    int
    """
    snap_nr = simulation.z0_snapshot if snapshot_number is None else int(snapshot_number)
    with hdf5stream_reader.open_file(simulation.snapshot_file(snap_nr, 0), simulation.remote) as snapshot:
        return get_kernel(snapshot["HydroScheme"].attrs["Kernel function"])


class ProjectedKernel:
    """Evaluate an SPH kernel projected along a line of sight by interpolating a tabulated function."""

    def __init__(self, kernel="quartic_spline", npoints=1000):
        """

        :param  kernel:     the kernel: "quartic_spline" (COLIBRE) or "wendland_c2" (FLAMINGO), see get_kernel
        :type   kernel:     str or SPHKernel
        :param  npoints:    number of points between 0 and the kernel's gamma
        :type   npoints:    int
        """
        self.kernel = get_kernel(kernel)
        x = np.linspace(0.0, self.kernel.gamma, npoints)
        y = np.array([self.kernel.projected_integrate(xi) for xi in x])
        self.interp = interpolate.interp1d(x, y)

    @property
    def gamma(self):
        """The support of the kernel over the smoothing length, H / h."""
        return self.kernel.gamma

    def __call__(self, u):
        """
        Returns the projected kernel at the input radii, h = 1 (multiply by h**-2).

        :param  u:  projected distance over smoothing length, R / h (not negative)
        :type   u:  float or numpy.ndarray
        """
        u = np.asarray(u, dtype=float)
        if np.any(u < 0.0):
            raise ValueError("Can't evaluate projected kernel at negative radius!")
        in_range = u < self.kernel.gamma
        result = np.zeros_like(u, dtype=float)
        result[in_range] = self.interp(u[in_range])
        return result
