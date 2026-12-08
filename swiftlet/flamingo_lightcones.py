#!/bin/env python
"""Find FLAMINGO's own lightcone products: the redshift bounds of its lightcone shells, and the label of a run."""

import os
import re
from .config import SHELL_REDSHIFT_FILES, default_redshift_dir, download_shell_redshifts, environment_data_dir

# no public names: what is here is used by the rest of the package
__all__ = ["flamingo_shell_redshift_file", "flamingo_shell_redshift_box"]

# the shell redshift file of each FLAMINGO box size: L1000 (1 Gpc) boxes use "L1", L2800 (2.8 Gpc) boxes "L2p8"
SHELL_REDSHIFT_BOXES = {"L1000": "L1", "L2800": "L2p8"}


def _flamingo_alias_labels(path):
    """
    Returns the box size and resolution labels of the FLAMINGO box names of the hdfstream server found as parts of a
    path.

    :param  path:   path to the simulation data, e.g. "FLAMINGO/L1_m9/L1_m9/healpix_maps/nside_4096"
    :type   path:   str
    """
    from .simulation_suites import get_suite  # here: simulation_suites is a larger module this one doesn't need

    try:
        aliases = dict((alias, label) for label, alias in get_suite("flamingo").box_res_aliases)
    except ValueError:  # no flamingo suite
        return set()
    return {aliases[part] for part in str(path).split("/") if part in aliases}


def flamingo_shell_redshift_file(box, download=True):
    """
    Returns the absolute path to the FLAMINGO shell redshifts .txt file for the 1000 Mpc ("L1") or
    2800 Mpc ("L2p8") box sidelength simulations.

    Checks, in order:

        #. the L1_REDSHIFTS_FILENAME / L2P8_REDSHIFTS_FILENAME environment variable
        #. <environment>/share/swiftlet/redshifts/<file>, where swiftlet-configure downloads the files
        #. ~/.cache/swiftlet/redshifts/<file>, used when the environment can't be written to
        #. <repo>/data/redshifts/<file> (only when called from inside the package, e.g. an editable install)

    If the files do not exist and download is True, the files are downloaded
    (see :func:`swiftlet.config.download_shell_redshifts`).
    Raises ``FileNotFoundError`` if the file can't be found or downloaded.

    :param  box:        simulation box, "L1" or "L2p8"
    :type   box:        str
    :param  download:   If True, download the files when they can't be found
    :type   download:   bool
    """
    if box not in SHELL_REDSHIFT_FILES:
        raise ValueError(f"box must be one of {list(SHELL_REDSHIFT_FILES)}, got {box!r}")
    env_name, filename, _ = SHELL_REDSHIFT_FILES[box]

    candidates = [
        os.environ.get(env_name),
        os.path.join(environment_data_dir(), "redshifts", filename),
        os.path.join(os.path.expanduser("~"), ".cache", "swiftlet", "redshifts", filename),
    ]

    # work around, _file__ only exists when this code lives in a .py file
    module_file = globals().get("__file__")
    if module_file is not None:
        package_dir = os.path.dirname(os.path.abspath(module_file))
        candidates.append(os.path.join(package_dir, "..", "data", "redshifts", filename))

    for path in candidates:
        if path and os.path.isfile(path):
            return os.path.abspath(path)

    download_error = ""
    if download:
        try:
            return download_shell_redshifts(verbose=False)[env_name]
        except OSError as error:
            download_error = f"Downloading them to {default_redshift_dir()} failed: {error}."
    raise FileNotFoundError(
        (
            f"FLAMINGO shell redshifts for {box} not found (looked in: {[p for p in candidates if p]}). "
            f"{download_error} Run swiftlet-configure on a machine with internet access, "
            f"or set {env_name} to the path of the file"
        )
    )


def flamingo_box_resolution(path):
    """
    Find the box size and resolution label of a FLAMINGO simulation from a path to the simulation's data.

    Returns the label, e.g. "/cosma8/data/dp004/flamingo/Runs/L1000N1800/HYDRO_FIDUCIAL/data/products.." -> "L1000N1800"

    Raises ValueError if none (or more than one different one) is found.

    :param  path:   path to the simulation data
    :type   path:   str
    """
    flamingo_box_res_pattern = re.compile(r"(?:^|/)(L(\d+)N(\d+))(?=/|$)")

    matches = {m.group(1) for m in flamingo_box_res_pattern.finditer(str(path))}
    if len(matches) != 1:
        raise ValueError(
            (
                f"Expected exactly one FLAMINGO box/resolution label "
                f"(e.g. L1000N1800) in {path!r}, found {sorted(matches) or 'none'}"
            )
        )
    return matches.pop()


def flamingo_shell_redshift_box(path):
    """
    Returns the boxsize of a FLAMINGO simulation that has a redshift shell file, found using a path to the lightcone
    data.

    The returned box is the same as that used for box= in flamingo_shell_redshift_file.
    The box is found from the box size and resolution label in the path (e.g. "L1000N1800"), or the name of the box on
    the hdfstream server (e.g. "L1_m9", the flamingo suite's box_res_aliases).

    Raises ValueError if the path has no FLAMINGO box size and resolution label or name, or one of a box size without a
    shell redshift file.


    :param  path:   path to the simulation data, e.g. "/cosma8/data/dp004/flamingo/Runs/L1000N1800/HYDRO_FIDUCIAL/..."
                    or "FLAMINGO/L1_m9/L1_m9/healpix_maps/nside_4096"
    :type   path:   str
    """
    aliases = _flamingo_alias_labels(path)
    if len(aliases) == 1:
        try:
            label = flamingo_box_resolution(path)
        except ValueError:  # the box only named by its alias
            label = aliases.pop()
        else:
            if label != aliases.pop():
                raise ValueError(f"{path!r} names two different FLAMINGO boxes")
    elif len(aliases) > 1:
        raise ValueError(f"{path!r} names more than one FLAMINGO box: {sorted(aliases)}")
    else:
        label = flamingo_box_resolution(path)
    box = SHELL_REDSHIFT_BOXES.get(label.split("N")[0])
    if box is None:
        raise ValueError(
            f"no FLAMINGO shell redshift file for the box of {label} (only {list(SHELL_REDSHIFT_BOXES)}): give the "
            "file of the shell redshifts instead"
        )
    return box


def flamingo_simulation_directory(path):
    """
    Returns the directory of a FLAMINGO simulation from a path to the simulation's data.

    The directory is the path up to its box size and resolution label and the simulation's name, e.g.
    "/cosma8/data/dp004/flamingo/Runs/L1000N1800/HYDRO_FIDUCIAL/hbt_lightcone_halos/lightcone0/..." ->
    "/cosma8/data/dp004/flamingo/Runs/L1000N1800/HYDRO_FIDUCIAL".

    Raises ValueError if the path has no label (or more than one different one), or no directory after it.

    :param  path:   path to the simulation data
    :type   path:   str
    """
    label = flamingo_box_resolution(path)
    parts = str(path).split("/")
    position = parts.index(label)
    if position + 1 >= len(parts) or not parts[position + 1]:
        raise ValueError(f"no simulation directory after {label!r} in {path!r}")
    return "/".join(parts[: position + 2])
