#!/bin/env python
"""The units of SWIFT snapshots and SOAP catalogues used for building lightcones."""

import numpy as np
import unyt
import unyt.dimensions as dim

__all__ = ["apply_expected_units", "units_from_attributes", "drop_a_from_comoving_property"]


def apply_expected_units(x, expected_units):
    """
    Returns the input as a unyt.unyt_array or unyt.unyt_quantity in the expected units, if possible.

    :param  x:              value(s) to convert
    :type   x:              int, float, list, numpy.ndarray, unyt.array.unyt_quantity or unyt.array.unyt_array
    :param  expected_units: units to convert to
    :type   expected_units: unyt.unit_object.Unit
    """
    # check if output spectrum has units
    if hasattr(x, "units") or isinstance(x, unyt.unyt_array):
        # if correct dimensions convert to expected units otherwise raise error
        if x.units.dimensions == expected_units.dimensions:
            x.convert_to_units(expected_units)
        else:
            raise unyt.exceptions.UnytError(
                f"units do not match expected dimensions ({x.units}, {expected_units.units})"
            )
    else:
        # apply units if no units found
        if isinstance(x, (list, np.ndarray)):
            x = unyt.unyt_array(x, units=expected_units)
        else:
            x = unyt.unyt_quantity(x, units=expected_units)
    return x


def astropy_to_unyt(a):
    """
    Convert an array with astropy units to a unyt_array.

    :param  a:  array with astropy units
    :type   a:  astropy.units.Quantity
    """
    return unyt.unyt_array.from_astropy(a)


def snapshot_unit_metadata(snap):
    """
    Returns the plain-float metadata needed to build a snapshot's unit registry: the physical constants, the cosmology,
    and the Units/InternalCodeUnits CGS conversion factors.

    :param  snap:   open snapshot file
    :type   snap:   h5py.File
    """
    physical_constants_cgs = {name: float(value[0]) for name, value in snap["PhysicalConstants/CGS"].attrs.items()}
    cosmology = {name: float(value[0]) for name, value in snap["Cosmology"].attrs.items()}
    units_cgs = {
        group_name: {name: float(value[0]) for name, value in snap[group_name].attrs.items()}
        for group_name in ("Units", "InternalCodeUnits")
    }
    return {
        "physical_constants_cgs": physical_constants_cgs,
        "cosmology": cosmology,
        "units_cgs": units_cgs,
    }


def unit_registry_from_metadata(metadata):
    """
    Create a unyt UnitRegistry from the metadata extracted by :func:`snapshot_unit_metadata`.

    Returns a unyt.unit_registry.UnitRegistry with the snapshot and code unit systems, `a` and `h` defined.

    :param  metadata:   physical constants, cosmology and CGS unit conversion factors of the snapshot
    :type   metadata:   dict
    """
    # Create a new registry
    reg = unyt.unit_registry.UnitRegistry()

    physical_constants_cgs = metadata["physical_constants_cgs"]
    cosmology = metadata["cosmology"]
    a = unyt.unyt_quantity(cosmology["Scale-factor"])
    h = unyt.unyt_quantity(cosmology["h"])

    # Define code and snapshot base units
    for group_name, prefix in (("Units", "snap"), ("InternalCodeUnits", "code")):
        units_cgs = metadata["units_cgs"][group_name]

        unyt.define_unit(
            prefix + "_length",
            units_cgs["Unit length in cgs (U_L)"] * unyt.cm,
            registry=reg,
        )
        unyt.define_unit(prefix + "_mass", units_cgs["Unit mass in cgs (U_M)"] * unyt.g, registry=reg)
        unyt.define_unit(prefix + "_time", units_cgs["Unit time in cgs (U_t)"] * unyt.s, registry=reg)
        unyt.define_unit(
            prefix + "_temperature",
            units_cgs["Unit temperature in cgs (U_T)"] * unyt.K,
            registry=reg,
        )
        unyt.define_unit(prefix + "_angle", 1.0 * unyt.rad, registry=reg)
        unyt.define_unit(
            prefix + "_current",
            units_cgs["Unit current in cgs (U_I)"] * unyt.A,
            registry=reg,
        )

    # Add the expansion factor as a dimensionless "unit"
    unyt.define_unit("a", a, dim.dimensionless, registry=reg)
    unyt.define_unit("h", h, dim.dimensionless, registry=reg)

    # Create a new unit system using the snapshot units as base units
    us = unyt.UnitSystem(
        "snap_units",
        unyt.Unit("snap_length", registry=reg),
        unyt.Unit("snap_mass", registry=reg),
        unyt.Unit("snap_time", registry=reg),
        unyt.Unit("snap_temperature", registry=reg),
        unyt.Unit("snap_angle", registry=reg),
        unyt.Unit("snap_current", registry=reg),
        registry=reg,
    )

    # Create a registry using this base unit system
    reg = unyt.unit_registry.UnitRegistry(lut=reg.lut, unit_system=us)

    # Add some units which might be useful for dealing with input halo catalogues
    unyt.define_unit("swift_mpc", 1.0e6 * physical_constants_cgs["parsec"] * unyt.cm, registry=reg)
    unyt.define_unit("swift_msun", physical_constants_cgs["solar_mass"] * unyt.g, registry=reg)
    unyt.define_unit(
        "newton_G",
        physical_constants_cgs["newton_G"] * unyt.cm**3 / unyt.g / unyt.s**2,
        registry=reg,
    )
    return reg


def unit_registry_from_snapshot(snap):
    """
    Create a unyt UnitRegistry directly from an open snapshot file.

    :param  snap:   open snapshot file
    :type   snap:   h5py.File
    """
    return unit_registry_from_metadata(snapshot_unit_metadata(snap))


def units_from_attributes(attrs, registry):
    """
    Create a unyt.Unit object from dataset attributes.

    Returns a unyt Unit object.

    :param  attrs:      the SWIFT dataset attributes
    :type   attrs:      dict
    :param  registry:   unyt unit registry with a, h and unit system for the snapshot
    :type   registry:   unyt.unit_registry.UnitRegistry
    """
    # Determine unyt unit for this quantity
    u = unyt.dimensionless
    base = registry.unit_system.base_units
    for symbol, baseunit in (
        ("I", base[dim.current_mks]),
        ("L", base[dim.length]),
        ("M", base[dim.mass]),
        ("T", base[dim.temperature]),
        ("t", base[dim.time]),
    ):
        unit = unyt.Unit(baseunit, registry=registry)
        exponent = attrs["U_%s exponent" % symbol][0]
        if exponent == 1.0:
            if u is unyt.dimensionless:
                u = unit
            else:
                u = u * unit
        elif exponent != 0.0:
            if u is unyt.dimensionless:
                u = unit**exponent
            else:
                u = u * (unit**exponent)

    # Add expansion factor
    a_scale_exponent = attrs["a-scale exponent"][0]
    a_unit = unyt.Unit("a", registry=registry) ** a_scale_exponent
    physical = attrs.get("Value stored as physical", [0])[0] == 1
    if (a_scale_exponent != 0) and (not physical):
        if u is unyt.dimensionless:
            u = a_unit
        else:
            u = u * a_unit

    # Add h factor
    h_scale_exponent = attrs["h-scale exponent"][0]
    h_unit = unyt.Unit("h", registry=registry) ** h_scale_exponent
    if h_scale_exponent != 0:
        if u is unyt.dimensionless:
            u = h_unit
        else:
            u = u * h_unit

    return unyt.Unit(u, registry=registry)


def attributes_from_units(units, physical, a_exponent):
    """
    Given a unyt.Unit object, generate SWIFT dataset attributes.

    Returns a dict with the attributes.

    :param  units:      the Unit object
    :type   units:      unyt.unit_object.Unit
    :param  physical:   If True, the value is stored as physical rather than comoving
    :type   physical:   bool
    :param  a_exponent: expansion factor exponent of the property. None if it cannot be converted to comoving
    :type   a_exponent: float
    """
    attrs = {}

    # Get CGS conversion factor.
    cgs_factor, offset = units.get_conversion_factor(units.get_cgs_equivalent())

    # Get a exponent
    a_unit = unyt.Unit("a", registry=units.registry)
    a_exponent_in_units = units.expr.as_powers_dict()[a_unit.expr]
    a_val = a_unit.base_value

    # Check a_exponent is consistent
    if a_exponent is None:
        assert physical
    else:
        if physical:
            assert a_exponent_in_units == 0
        else:
            assert float(a_exponent_in_units) == a_exponent

    # Get h exponent
    h_unit = unyt.Unit("h", registry=units.registry)
    h_exponent = units.expr.as_powers_dict()[h_unit.expr]
    h_val = h_unit.base_value
    # Something has gone wrong if we have h factors
    assert h_exponent == 0

    # Find the power associated with each dimension
    powers = units.get_mks_equivalent().dimensions.as_powers_dict()

    # Set the attributes
    attrs["Conversion factor to CGS (not including cosmological corrections)"] = [
        float(cgs_factor / (a_val**a_exponent_in_units) / (h_val**h_exponent))
    ]
    attrs["Conversion factor to physical CGS (including cosmological corrections)"] = [float(cgs_factor)]
    attrs["U_I exponent"] = [float(powers[unyt.dimensions.current_mks])]
    attrs["U_L exponent"] = [float(powers[unyt.dimensions.length])]
    attrs["U_M exponent"] = [float(powers[unyt.dimensions.mass])]
    attrs["U_T exponent"] = [float(powers[unyt.dimensions.temperature])]
    attrs["U_t exponent"] = [float(powers[unyt.dimensions.time])]
    attrs["h-scale exponent"] = [float(h_exponent)]
    # "a-scale exponent" is set even if the output is physical or if the quantity can't be converted to comoving
    attrs["a-scale exponent"] = [0.0 if a_exponent is None else a_exponent]
    attrs["Value stored as physical"] = [1 if physical else 0]
    attrs["Property can be converted to comoving"] = [0 if a_exponent is None else 1]

    return attrs


def drop_a_from_comoving_property(arr):
    """
    Drop the `a` factor from the units of a comoving property (e.g. lengths, densities, areas, volumes and pressures)
    without changing the value.

    IMPORTANT: The units and arrays are still comoving, this function doesn't convert them to physical units.

    Positions in a lightcone are comoving, but each has its own expansion factor, so ``a`` cannot stay in their units as
    it does in a snapshot's or SOAP catalogue's (e.g. lengths in units of a*snap_length become snap_length). Any power
    of ``a`` is dropped (lengths, areas, volumes, densities, number densities, pressures, ...), and other factors such
    as ``h`` are kept. An array without ``a`` in its units is returned as it is.

    Returns the input array with updated units.

    :param  arr:    comoving property, read from a snapshot or a SOAP catalogue
    :type   arr:    unyt.array.unyt_array
    """
    reg = arr.units.registry

    unit_str = str(arr.units)

    expr = arr.units.expr
    a_symbols = [symbol for symbol in expr.free_symbols if str(symbol) == "a"]
    if not a_symbols:
        return arr
    units = unyt.Unit(expr.subs(a_symbols[0], 1), registry=arr.units.registry)
    return unyt.unyt_array(arr.value, units)
