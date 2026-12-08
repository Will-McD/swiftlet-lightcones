#!/bin/env python
"""Read SOAP halo catalogues , on disk or remotely with hdfstream."""

import warnings
from collections.abc import Iterator
import numpy as np
import unyt
import math
import unyt.dimensions as dim
from .hdf5stream_reader import open_file, read_slices
from .snapshot_units import drop_a_from_comoving_property

__all__ = [
    "read_soap_rows",
    "read_soap_in_chunks",
    "read_soap_selected_rows",
    "select_soap_rows",
    "soap_catalogue_length",
    "soap_catalogue_layout",
]

# The units of SOAP properties, soap_unit_registry and soap_units_from_attributes, are adapted from virgo.formats.swift
# of virgodc (J. Helly, https://github.com/jchelly/VirgoDC, GPLv3), so reading SOAP catalogues doesn't need virgodc,
# and its dependency on mpi4py.
# virgodc is licensed under the GNU GPL version 3, so these two SOAP functions are GPL-3.0-only, while the rest of
# SWIFTLET is GPL-3.0-or-later.
#


def _attribute_float(value):
    """
    Returns an HDF5 attribute, a number or a one-element array, as a float.

    :param  value:  attribute value
    :type   value:  float or numpy.ndarray
    """
    return float(np.asarray(value).reshape(-1)[0])


def soap_unit_registry(infile):
    """
    Returns the unit registry of a SOAP catalogue (or SWIFT snapshot), as SOAP builds its units.

    The registry's base units are the snapshot's units (snap_length, snap_mass, snap_time, snap_temperature,
    snap_angle and snap_current), with the expansion factor (a) and h as dimensionless units, and swift_mpc,
    swift_msun and newton_G.

    Directly adapted from virgo.formats.swift.soap_unit_registry_from_snapshot of virgodc
    (J. Helly, https://github.com/jchelly/VirgoDC), see commented lines at top of the file.

    :param  infile: open SOAP catalogue or snapshot, on disk or remote
    :type   infile: h5py.File
    """
    constants = infile["PhysicalConstants/CGS"].attrs
    cosmology = infile["Cosmology"].attrs

    registry = unyt.unit_registry.UnitRegistry()
    for group_name, prefix in (("Units", "snap"), ("InternalCodeUnits", "code")):
        if group_name in infile:
            cgs = {name: _attribute_float(value) for name, value in infile[group_name].attrs.items()}
            unyt.define_unit(f"{prefix}_length", cgs["Unit length in cgs (U_L)"] * unyt.cm, registry=registry)
            unyt.define_unit(f"{prefix}_mass", cgs["Unit mass in cgs (U_M)"] * unyt.g, registry=registry)
            unyt.define_unit(f"{prefix}_time", cgs["Unit time in cgs (U_t)"] * unyt.s, registry=registry)
            unyt.define_unit(f"{prefix}_temperature", cgs["Unit temperature in cgs (U_T)"] * unyt.K, registry=registry)
            unyt.define_unit(f"{prefix}_angle", 1.0 * unyt.rad, registry=registry)
            unyt.define_unit(f"{prefix}_current", cgs["Unit current in cgs (U_I)"] * unyt.A, registry=registry)
    unyt.define_unit(
        "a", unyt.unyt_quantity(_attribute_float(cosmology["Scale-factor"])), dim.dimensionless, registry=registry
    )
    unyt.define_unit("h", unyt.unyt_quantity(_attribute_float(cosmology["h"])), dim.dimensionless, registry=registry)

    # a registry with the snapshot units
    unit_system = unyt.UnitSystem(
        "snap_units",
        *(unyt.Unit(f"snap_{name}", registry=registry) for name in ("length", "mass", "time", "temperature")),
        unyt.Unit("snap_angle", registry=registry),
        unyt.Unit("snap_current", registry=registry),
        registry=registry,
    )
    registry = unyt.unit_registry.UnitRegistry(lut=registry.lut, unit_system=unit_system)

    # define additional units,
    # not used in swiftlet but kept for compatibility with other swift post-processing packages.
    unyt.define_unit("swift_mpc", 1.0e6 * _attribute_float(constants["parsec"]) * unyt.cm, registry=registry)
    unyt.define_unit("swift_msun", _attribute_float(constants["solar_mass"]) * unyt.g, registry=registry)
    unyt.define_unit(
        "newton_G", _attribute_float(constants["newton_G"]) * unyt.cm**3 / unyt.g / unyt.s**2, registry=registry
    )

    return registry


def soap_units_from_attributes(attrs, registry):
    """
    Returns the unyt units of a SOAP property from the dataset's attributes.

    The units are the powers of the base units, a and h given by the attributes, times the factor that makes their
    conversion to CGS that of the attributes, if it differs (SOAP units need not be powers of the base units).

    Directly adapted from virgo.formats.swift.soap_units_from_attributes of virgodc
    (J. Helly, https://github.com/jchelly/VirgoDC), see commented lines at top of the file.

    :param  attrs:      the dataset's attributes (its h5py attrs, or a dict of them)
    :type   attrs:      dict
    :param  registry:   the catalogue's unit registry, from soap_unit_registry
    :type   registry:   unyt.unit_registry.UnitRegistry
    """
    base = registry.unit_system.base_units  # base units
    unit = unyt.dimensionless  # dimless units to apply to each attr

    # get exponents and the base units
    powers_units = [
        (unyt.Unit(base[dimension], registry=registry), _attribute_float(attrs[f"U_{symbol} exponent"]))
        for symbol, dimension in (
            ("I", dim.current_mks),
            ("L", dim.length),
            ("M", dim.mass),
            ("T", dim.temperature),
            ("t", dim.time),
        )
    ]
    powers_units.append((unyt.Unit("a", registry=registry), _attribute_float(attrs["a-scale exponent"])))
    powers_units.append((unyt.Unit("h", registry=registry), _attribute_float(attrs["h-scale exponent"])))

    # apply exponents to each base unit
    for base_unit, exponent in powers_units:
        if exponent != 0.0:
            power = base_unit if exponent == 1.0 else base_unit**exponent
            unit = power if unit is unyt.dimensionless else unit * power

    unit = unyt.Unit(unit, registry=registry)  # add to unyt register

    try:
        cgs_from_attrs = _attribute_float(
            attrs["Conversion factor to physical CGS (including cosmological corrections)"]
        )
    except KeyError:
        cgs_from_attrs = _attribute_float(attrs["Conversion factor to CGS (including cosmological corrections)"])

    # conversion factors
    factor = cgs_from_attrs / float((1.0 * unit).in_cgs().value)

    if np.isclose(factor, 1.0, atol=0.0, rtol=1.0e-9):
        return unit

    return unit * factor


def _soap_datasets(infile, property_names):
    """
    Get the datasets of a SOAP catalogue.

    Returns (unit registry, {name: dataset}, {name: units}, number of rows).

    :param  infile:         open SOAP catalogue, on disk or remote
    :type   infile:         h5py.File
    :param  property_names: names of the datasets, e.g. "InputHalos/HaloCentre"
    :type   property_names: list of str
    """
    registry = soap_unit_registry(infile)
    datasets = {name: infile[name] for name in property_names}
    units = {name: soap_units_from_attributes(dataset.attrs, registry) for name, dataset in datasets.items()}

    nr_rows = {dataset.shape[0] for dataset in datasets.values()}
    if len(nr_rows) != 1:
        raise ValueError(f"{getattr(infile, 'filename', infile)}: {property_names} have different numbers of rows")

    return registry, datasets, units, nr_rows.pop()


def soap_catalogue_length(filename, property_name="InputHalos/HaloCatalogueIndex", remote=None):
    """
    Returns the length of catalogue.

    :param  filename:       filename of SOAP catalogue
    :type   filename:       str
    :param  property_name:  property name to read from a SOAP catalogue
    :type   property_name:  str
    :param  remote:         the remote directory the catalogue is in. If None, on disk
    :type   remote:         hdfstream.RemoteDirectory
    """
    with open_file(filename, remote) as infile:
        return infile[property_name].shape[0]


def soap_catalogue_layout(filename, property_names, remote=None):
    """
    Returns a tuple (number of rows of a SOAP catalogue, rows of the smallest whole HDF5 chunk of the given properties).

    :param  filename:       filename of SOAP catalogue
    :type   filename:       str
    :param  property_names: the properties read together, the first of which gives the number of rows
    :type   property_names: list
    :param  remote:         the remote directory the catalogue is in. If None, on disk
    :type   remote:         hdfstream.RemoteDirectory
    """
    with open_file(filename, remote) as infile:
        datasets = [infile[name] for name in property_names]
        return datasets[0].shape[0], _whole_chunks(1, datasets)


def _whole_chunks(expected_chunk_size, datasets):
    """
    Round the expected_chunk_size up to a whole number of HDF5 chunks of a dataset.

    HDF5 only decompresses a chunk whole at at time. Reading a slice ending inside a chunk leaves the rest of it to be
    decompressed again by the next read, unless HDF5's chunk cache still holds it. Datasets that aren't chunked
    (e.g. remote ones, or stored in one piece) are be excluded from this.

    Returns the number of rows as a multiple of the least common multiple of the hdf5 datasets' chunk sizes. If the
    least common multiple is more than 8 times the size of the largest chunk then use the largest hdf5 chunk size.

    :param  expected_chunk_size:    number of rows to read at a time
    :type   expected_chunk_size:    int
    :param  datasets:               the datasets read together
    :type   datasets:               list of h5py.Dataset
    """
    chunk_rows = [int(chunks[0]) for chunks in (getattr(dataset, "chunks", None) for dataset in datasets) if chunks]
    # if no chunks for hdf5 dset then use the expected_chunk_size
    if not chunk_rows:
        return expected_chunk_size
    # round up to match the size of the nearest whole number chunks
    step = math.lcm(*chunk_rows)  # get least common multiple across all datasaets chunk sizes
    # if common multiple is too large, use the largest chunk size
    if step > 8 * max(chunk_rows):
        step = max(chunk_rows)
    return -(-expected_chunk_size // step) * step  # rounded up


def _rows(dataset, start, stop, cap=None):
    """Returns rows [start, stop) of a dataset, with one read (see hdf5stream_reader.read_slices)."""
    return read_slices(dataset, [int(start)], [max(int(stop) - int(start), 0)], cap=cap)


def read_soap_rows(filename, property_names, start=0, stop=None, remote=None, cap=None):
    """
    Returns rows [start, stop) of properties of a SOAP catalogue.

    Done in serial, with the same units as reading the whole catalogue with lightcone_io.halo_catalogue.SOAPCatalogue.

    :param  filename:       path of the SOAP catalogue
    :type   filename:       str
    :param  property_names: names of the datasets to read, e.g. "InputHalos/HaloCentre"
    :type   property_names: list of str
    :param  start:          first row to read
    :type   start:          int
    :param  stop:           row after the last one to read. If None, the end of the catalogue
    :type   stop:           int
    :param  remote:         the remote directory the catalogue is in. If None, on disk
    :type   remote:         hdfstream.RemoteDirectory
    :param  cap:            held for each read, see hdf5stream_reader.RequestCap. If None, no cap
    :type   cap:            swiftlet.hdf5stream_reader.RequestCap
    """
    with open_file(filename, remote) as infile:
        registry, datasets, units, nr_rows = _soap_datasets(infile, property_names)
        stop = nr_rows if stop is None else min(int(stop), nr_rows)
        return {
            name: unyt.unyt_array(_rows(dataset, start, stop, cap), units=units[name], registry=registry)
            for name, dataset in datasets.items()
        }


def read_soap_in_chunks(filename, property_names, chunk_size, remote=None) -> Iterator[tuple]:
    """
    Read properties of a SOAP catalogue chunk_size rows at a time, in serial, so only one chunk is in memory at once.

    The units are made exactly as lightcone_io.halo_catalogue.SOAPCatalogue.read.

    Returns a tuple for each chunk (index of its first row in the catalogue, {name: unyt.unyt_array of its rows}).

    :param  filename:       path of the SOAP catalogue
    :type   filename:       str
    :param  property_names: names of the datasets to read, e.g. "InputHalos/HaloCentre"
    :type   property_names: list of str
    :param  chunk_size:     number of rows read at a time, rounded up to whole HDF5 chunks of the properties
    :type   chunk_size:     int
    :param  remote:         the remote directory the catalogue is in. If None, on disk
    :type   remote:         hdfstream.RemoteDirectory
    :yield:                 for each chunk, the index of its first row in the catalogue and {name: unyt.unyt_array of
                            its rows}
    :ytype:                 tuple
    """
    chunk_size = int(chunk_size)
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be at least 1, not {chunk_size}")
    with open_file(filename, remote) as infile:
        registry, datasets, units, nr_rows = _soap_datasets(infile, property_names)

        # update chunk size to be a hwol number of hdf5 chunks where possible
        chunk_size = _whole_chunks(chunk_size, datasets.values())

        for start in range(0, nr_rows, chunk_size):
            stop = min(start + chunk_size, nr_rows)
            yield (
                start,
                {
                    name: unyt.unyt_array(_rows(dataset, start, stop), units=units[name], registry=registry)
                    for name, dataset in datasets.items()
                },
            )


def _read_rows(dataset, rows, batch_size):
    """
    Read only the given rows of a dataset, in batches.

    Returns the values of the rows.

    :param  dataset:    dataset, on disk or remote
    :type   dataset:    h5py.Dataset
    :param  rows:       sorted, unique row indices
    :type   rows:       numpy.ndarray
    :param  batch_size: number of rows read at a time. If the catalogue is stored on disk it is rounded to the size of
                        the nearest whole number of chunks in the hdf5 dataset
    :type   batch_size: int
    """
    if len(rows) == 0:
        return np.zeros((0,) + dataset.shape[1:], dtype=dataset.dtype)

    if rows[0] < 0 or rows[-1] >= dataset.shape[0]:
        raise IndexError(f"rows {rows[0]} to {rows[-1]} are not all in the dataset's {dataset.shape[0]} rows")

    if not hasattr(dataset, "request_slices"):  # stored on disk, only remote data requests have attr['request_slices']
        batch_size = _whole_chunks(batch_size, [dataset])
        parts = []
        # where the rows of each block of batch_size rows of the dataset start and end in rows
        edges = np.searchsorted(rows, np.arange(0, dataset.shape[0] + batch_size, batch_size))
        for lo, hi in zip(edges[:-1], edges[1:]):
            if lo < hi:
                first, last = int(rows[lo]), int(rows[hi - 1])
                parts.append(dataset[first : last + 1][rows[lo:hi] - first])
        return np.concatenate(parts)

    parts = []
    for first in range(0, len(rows), batch_size):
        batch = rows[first : first + batch_size]
        run_starts = np.flatnonzero(np.diff(batch, prepend=batch[0] - 2) != 1)  # where each run of rows begins
        lengths = np.diff(np.append(run_starts, len(batch)))
        parts.append(read_slices(dataset, batch[run_starts], lengths))

    return np.concatenate(parts)


def read_soap_selected_rows(filename, property_names, rows, batch_size=800000, remote=None):
    """
    Read the properties of haloes in the given rows of the SOAP catalogue, in batches of `batch_size` rows at a time.

    Returns {name: unyt.unyt_array of the rows}, in the order of rows.

    :param  filename:       path of the SOAP catalogue
    :type   filename:       str
    :param  property_names: names of the datasets to read, e.g. "InputHalos/HaloCentre"
    :type   property_names: list of str
    :param  rows:           sorted, unique row indices
    :type   rows:           numpy.ndarray
    :param  batch_size:     number of rows read at a time. If the catalogue is stored on disk it is rounded to the size
                            of the nearest whole number of chunks in the hdf5 dataset
    :type   batch_size:     int
    :param  remote:         the remote directory the catalogue is in. If None, on disk
    :type   remote:         hdfstream.RemoteDirectory
    """
    rows = np.asarray(rows, dtype=np.int64)

    # sanity check batch sizes
    batch_size = int(batch_size)
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, not {batch_size}")

    if np.any(np.diff(rows) <= 0):
        raise ValueError("rows must be sorted and unique")

    with open_file(filename, remote) as infile:
        registry, datasets, units, _ = _soap_datasets(infile, property_names)
        return {
            name: unyt.unyt_array(_read_rows(dataset, rows, batch_size), units=units[name], registry=registry)
            for name, dataset in datasets.items()
        }


def select_soap_rows(filename, select_name, select, property_names, chunk_size=2**22, units=None, remote=None):
    """
    Read the rows of a SOAP catalogue selected by one or more of its properties.

    Select which rows or haloes of the SOAP catalogue to read by applying the selection criteria (`select`) to the
    properties given to `select_name `. The identified rows to keep are then read for the other properties given to
    `property_names`. The whole catalogue is never read or held in memory.

    Returns a dictionary of the read properties and 'row' which holds the indices of the kept rows.

    :param  filename:       path of the SOAP catalogue
    :type   filename:       str
    :param  select_name:    property to select the rows with (e.g. "SO/200_crit/TotalMass") or a list of properties,
                            (e.g. ["InputHalos/IsCentral", "SO/200_crit/TotalMass","SO/500_crit/SORadius"]),
    :type   select_name:    str or list of str
    :param  select:         callable function returning True for the rows to keep. Given one name, it is called with
                            that property's values, e.g. lambda m: m.to_value("Msun") > 1e14.
                            Given a list, it is called with {name: values},
                            e.g. lambda p: (p["SO/200_crit/TotalMass"].to_value("Msun") > 1e14)
                            & (p["InputHalos/IsCentral"].value == 1)
    :type   select:         callable
    :param  property_names: names of the other datasets to read for the kept rows
    :type   property_names: list of str
    :param  chunk_size:     number of rows of select_name read at a time, rounded up to the total size of the nearest
                            whole number of HDF5 chunks
    :type   chunk_size:     int
    :param  units:          units to return each property in, {name: unit}. If given, the kept rows are returned as
                            plain arrays of their comoving values in these units, instead of unyt arrays
    :type   units:          dict
    :param  remote:         the remote directory the catalogue is in. If None, on disk
    :type   remote:         hdfstream.RemoteDirectory
    """
    single = isinstance(select_name, str)
    select_names = [select_name] if single else list(dict.fromkeys(select_name))
    if not select_names:
        raise ValueError("select_soap_rows needs at least one property to select the rows with")
    # build list of row starting points to slice catalogue with.
    rows = []
    for start, chunk in read_soap_in_chunks(filename, select_names, chunk_size, remote=remote):
        values = {name: drop_a_from_comoving_property(chunk[name]) for name in select_names}
        keep = np.asarray(select(values[select_name] if single else values), dtype=bool)
        if keep.shape != (len(values[select_names[0]]),):
            raise ValueError(
                f"select must return one True or False per row of the chunk ({len(values[select_names[0]])}), "
                f"not an array"
            )
        rows.append(start + np.flatnonzero(keep))

    rows = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)
    found = read_soap_selected_rows(
        filename, list(dict.fromkeys([*select_names, *property_names])), rows, remote=remote
    )
    if units is not None:
        found = {name: drop_a_from_comoving_property(values).to_value(units[name]) for name, values in found.items()}

    found["row"] = rows

    return found


def soap_unit_attributes(soap, name):
    """
    Get unit attributes for SOAP properties.

    The SWIFT unit attributes of a SOAP dataset, as copied to a halo lightcone file. lightcone_io reads the units from
    "Conversion factor to CGS (not including cosmological corrections)", so it is added from the physical conversion
    factor and the expansion factor of the catalogue if the dataset doesn't have it.

    Returns a dict of the attributes.

    :param  soap:   open SOAP catalogue, on disk or remote
    :type   soap:   h5py.File
    :param  name:   name of the dataset, e.g. "InputHalos/HaloCentre"
    :type   name:   str
    """
    attrs = dict(soap[name].attrs)
    comoving_cgs = "Conversion factor to CGS (not including cosmological corrections)"
    if comoving_cgs not in attrs:
        a = float(np.ravel(soap["Cosmology"].attrs["Scale-factor"])[0])
        physical = float(np.ravel(attrs["Conversion factor to physical CGS (including cosmological corrections)"])[0])
        attrs[comoving_cgs] = [physical / a ** float(np.ravel(attrs["a-scale exponent"])[0])]
    return attrs
