#!/bin/env python
"""
SWIFTLET (SWIFT Lightcone Extension Tools): build new lightcones from SWIFT snapshots and halo catalogues.

The main classes and functions can be imported from the package::

    from swiftlet import SnapshotBeam, BeamProjection

    building lightcones     SnapshotBeam, SnapshotSquareBeam, SnapshotAllSky
    the simulation          SnapshotCosmology, Simulation, suite_for_label, output_redshifts
    orientation tables      read_orientation_tables, default_orientation_tables
    close repeats           find_close_cell_repeats
    projections             BeamProjection
    maps                    SnapshotLightconeMap, make_healpix_map, make_beam_map, HealpixGeometry,
                            BeamGridGeometry

Everything else that is public is imported from the submodule it is in, e.g.
``from swiftlet.snapshot_orientation import write_orientation_tables``. The ``__all__`` of each submodule lists its
public names; a name not in ``__all__`` may change without notice.

Each is imported when first used, so importing the package doesn't need MPI, matplotlib or lightcone_io until
something that needs them is used. The submodules can also be used as attributes, e.g. ``swiftlet.config``.
"""

import importlib
import warnings

# Use setuptools_scm to get version from git tags
from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("swiftlet-lightcones")
except PackageNotFoundError:
    __version__ = "unknown"

# module each public class or function is defined in
_PUBLIC_NAMES = {
    # building lightcones from snapshots
    "SnapshotBeam": "snapshot_lightcone",
    "SnapshotSquareBeam": "snapshot_lightcone",
    "SnapshotAllSky": "snapshot_lightcone",
    # the cosmology of a simulation given by the snapshot
    "SnapshotCosmology": "snapshot_cosmology",
    # the simulations: paths and snapshot redshifts of FLAMINGO and COLIBRE
    "Simulation": "simulation_suites",
    "suite_for_label": "simulation_suites",
    "output_redshifts": "simulation_suites",
    "FLAMINGO": "simulation_suites",
    "COLIBRE": "simulation_suites",
    # orientation tables of the box tiles
    "read_orientation_tables": "snapshot_orientation",
    "default_orientation_tables": "snapshot_orientation",
    # early detection of close repeats, from cell centres
    "find_close_cell_repeats": "repeat_check",
    # projecting and plotting beams
    "BeamProjection": "lightcone_projections",
    # maps of lightcone particles: HEALPix and gnomonic
    "SnapshotLightconeMap": "lightcone_maps",
    "make_healpix_map": "lightcone_maps",
    "make_gnomonic_map": "lightcone_maps",
    "HealpixGeometry": "map_geometry",
    "GnomonicGeometry": "map_geometry",
}

_SUBMODULES = (
    "beam_plotting",
    "config",
    "snapshot_cosmology",
    "flamingo_lightcones",
    "hdf5stream_reader",
    "healpix_map_utils",
    "lightcone_maps",
    "lightcone_map_files",
    "map_geometry",
    "lightcone_projections",
    "mask_halos",
    "repeat_check",
    "property_to_field_names",
    "snapshot_lightcone",
    "simulation_suites",
    "snapshot_orientation",
    "snapshot_units",
    "snapshot_redshifts",
    "soap_reader",
    "sph_kernels",
    "threads",
)

__all__ = list(_PUBLIC_NAMES)


def __getattr__(name):
    """

    Import the public classes, functions and submodules of the package when first used.

    Modules which don't need MPI (e.g. swiftlet.config) can be imported without it.

    Returns the class, function or submodule named.

    :param  name:   name of the attribute
    :type   name:   str
    """
    if name in _PUBLIC_NAMES:
        module = importlib.import_module(f".{_PUBLIC_NAMES[name]}", __name__)
        value = getattr(module, name)
    elif name in _SUBMODULES:
        value = importlib.import_module(f".{name}", __name__)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    # store it, so it is only looked up once
    globals()[name] = value
    return value


def __dir__():
    """Names in the package, including the ones imported when first used."""
    return sorted(set(globals()) | set(_PUBLIC_NAMES) | set(_SUBMODULES))
