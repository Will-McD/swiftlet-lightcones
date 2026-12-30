Quick start
===========

This page walks through the steps to build a pencil beam lightcone from both the snapshots and
halo catalogues of the fiducial `L1_m10 FLAMINGO simulation <https://dataweb.cosma.dur.ac.uk:8443/flamingo/simulations/hydro.html#fiducial-models>`_.
We will build a pencil beam with an angular radius of :math:`\theta=2.5^{\circ}` that extends out to redshift
:math:`z=0.1`.

The simulation is read from FLAMINGO's `hdfstream <https://dataweb.cosma.dur.ac.uk:8443/hdfstream>`_ server, so the
quick start runs without the data on disk: it only needs access to ``dataweb.cosma.dur.ac.uk``. Only the cells of the
snapshots the lightcone needs are read, and nothing is copied to disk (see :ref:`reading-remotely`).

A lightcone is built in three steps: **define** the lightcone, **gather** the files and cells to read, then **read and
place** their particles or haloes into the lightcone.
:doc:`user_guide/building_lightcones` and :doc:`user_guide/methods_overview`  explain each step and the ideas behind
them, respectively.

Defining the lightcone
----------------------

A lightcone is built from the snapshots with one of the
:class:`SnapshotLightcone <swiftlet.snapshot_lightcone.SnapshotLightcone>` subclasses, which differ only in their
geometry: :class:`SnapshotAllSky <swiftlet.snapshot_lightcone.SnapshotAllSky>` for a
:term:`whole sky <all-sky lightcone>` (celestial sphere),
:class:`SnapshotBeam <swiftlet.snapshot_lightcone.SnapshotBeam>` for a :term:`beam`,
which we will use in this pages and :class:`SnapshotSquareBeam <swiftlet.snapshot_lightcone.SnapshotSquareBeam>` for
a :term:`square beam` (see :ref:`square-beams`).
:class:`SnapshotBeam <swiftlet.snapshot_lightcone.SnapshotBeam>` requires both the direction and angular radius
(``ang_radius_deg`` in degrees) of the beam. The direction of the beam is given by a vector (``beam_vector``), here
:math:`\mathbf{v}_{\mathrm{beam}}=(0,0,1)`, to point the beam along the z-axis of the simulations box.

In addition to the direction and angular radius of the beam , the lightcone needs to know which simulation it is
being built from. All the information on where to find a simultions snapshots, :term:`SOAP catalogues <SOAP catalogue>`
and the output redshifts is handled by a :class:`Simulation <swiftlet.simulation_suites.Simulation>` object.

For now, we will not worry about the internal structure of the beam, we will use the default :term:`orientation table`
(see :doc:`user_guide/orientation_tables`) and no :term:`orientation lock`, as the beam is not wider than the side length
of a snapshot box (see :doc:`user_guide/orientation`).

For further reading on defining a lightcone see :ref:`Defining a lightcone <define-lightcone>`.

.. code-block:: python

    import hdfstream
    from swiftlet import SnapshotBeam
    from swiftlet import Simulation

    # FLAMINGO's directory on the hdfstream server ("cosma" is its name in hdfstream)
    remote_dir = hdfstream.open("cosma", "/FLAMINGO")

    # the fiducial L1_m10 run on the server: its snapshots, SOAP catalogues and output list are read from the server
    sim = Simulation.from_label("L1000N0900", "L1_m10", remote=remote_dir)

    snap_beam = SnapshotBeam(
        simulation=sim,       # the Simulation to build the lightcone from
        beam_vector=(0,0,1),  # unit vector giving the beams pointing on the sky
        ang_radius_deg=2.5,   # angular radius in degrees
    )


.. Note::
    **If the simulation is stored on disk** you should point the
    :class:`Simulation <swiftlet.simulation_suites.Simulation>` to that directory instead of reading the data remotley
    with hdfstream:

    .. skip: next "an alternative to the remote simulation, which the blocks below use"

    .. code-block:: python

        sim = Simulation.from_path("path/to/flamingo/L1000N0900/HYDRO_FIDUCIAL")  # or
        sim = Simulation.from_label("L1000N0900", "HYDRO_FIDUCIAL")                # with the suite's directory set



With the lightcone defined it can now be populated with haloes and particles. The same general pipeline is used for
both particles and haloes: a :term:`gather step` that finds the files needed and then a :term:`read and place step` to
position the particles or haloes in the lightcone.

.. tip::
    Before populating a lightcone with haloes or partiles it is often a good idea to check for any periodic replicas
    of the same objects that appear :term:`close together <close repeat>` along a given line of sight
    (see :doc:`user_guide/repeated_objects`).


.. _build-halo-lightcone:

Halo lightcone
--------------

Here we build a halo lightcone using the lightcone we just defined (``snap_beam``), and then write it to a set of
:term:`HDF5 files <halo lightcone file>` with the same structure as the
`LightconeIO <https://lightconeio.readthedocs.io/en/latest/halo_lightcones.html>`_ halo lightcones.

The halo lightcone is built with
:meth:`place_halos_in_shell <swiftlet.snapshot_lightcone.SnapshotLightcone.place_halos_in_shell>`, which includes both
the :term:`gather step` and, :term:`read and place step`.

.. code-block:: python

    # Read catalogues and place haloes into the lightcone
    halos = snap_beam.place_halos_in_shell(
        lightcone_redshift_range=(0.01, 0.1),       # redshift range of the lightcone
    )

    halos["Lightcone/HaloCentre"]           # lightcone positions, with the observer at the origin
    halos["Lightcone/ExpansionFactor"]      # expansion factor at each halo's distance from the observer
    halos["Lightcone/SnapshotNumber"]       # snapshot each halo was taken from
    halos["InputHalos/SOAPIndex"]           # index of each halo in its snapshot's SOAP catalogue
    halos.metadata                          # the settings that made the lightcone


The returned halo lightcone holds only the properties needed to place each halo in the lightcone
(``"Lightcone/HaloCentre"``, ``"Lightcone/ExpansionFactor"``) and to match it back with the SOAP catalogues
(``"Lightcone/SnapshotNumber"`` and ``"InputHalos/SOAPIndex"``). Any other property can be read from the SOAP catalogues
in post, see :ref:`map-halo-lightcone-to-soap`.

The haloes can be selected by properties from the SOAP catalogues and written to HDF5 files in the format of FLAMINGO's
halo lightcones (for more information see :ref:`write-halo-lightcone`).
As an example we will select only central haloes in the lightcone, given by ``InputHalos/IsCentral`` in the SOAP
catalogues, and then store the selected central haloes in HDF5 files with one file per snapshot:

.. code-block:: python

    import numpy as np
    from swiftlet.snapshot_lightcone import write_halo_lightcone_file
    from swiftlet.soap_reader import read_soap_selected_rows

    snap_nr = halos["Lightcone/SnapshotNumber"].value.astype(int)
    soap_index = halos["InputHalos/SOAPIndex"].value.astype(int)
    numb_halos = len(soap_index)

    # iterate through snapshots haloes are from
    for snap in np.unique(snap_nr):

        keep = snap_nr == snap     # keep haloes in this snapshot
        soap_filename = sim.soap_file(snap) # SOAP catalogue for this snapshot

        # the rows of the catalogue to read, and where each halo of the lightcone is among them
        rows, where = np.unique(soap_index[keep], return_inverse=True)

        # "InputHalos/IsCentral" is 1 for central haloes and 0 otherwise
        is_central = read_soap_selected_rows(
            soap_filename, ["InputHalos/IsCentral"], rows, remote=sim.remote  # sim.remote: None on disk
        )["InputHalos/IsCentral"][where]

        # write halo lightcone file for snapshot
        halo_filename = f"./lightcone_halos_{snap:04d}.hdf5" # the file to write
        write_halo_lightcone_file(
            halo_filename,
            {name: values[keep] for name, values in halos.items()},   # the haloes from the lightcone
            simulation = sim,                                         # for the SOAP catalogue of their snapshot
            properties = {"InputHalos/IsCentral": is_central.value},  # SOAP properties not in the halo lightcone
            metadata = halos.metadata                                 # the settings that made the lightcone
        )


The files can be read back with `LightconeIO <https://lightconeio.readthedocs.io/en/latest/halo_lightcones.html>`_,
the same as any of FLAMINGO's halo lightcones.


.. code-block:: python

    from lightcone_io.halo_reader import HaloLightconeFile

    # read the file back with lightcone_io
    halo_filename = f"./lightcone_halos_{np.unique(snap_nr)[0]:04d}.hdf5"
    halo_file = HaloLightconeFile(halo_filename)
    read_properties=[
        "Lightcone/HaloCentre",
        "Lightcone/Redshift",
        "InputHalos/IsCentral",
        "InputHalos/HaloCatalogueIndex"
        ]
    halos = halo_file.read_halos(read_properties)


.. _build-part-lightcone:

Particle lightcone
------------------

Starting from ``snap_beam``, we can populate the beam with particles using
:meth:`place_snapshot_particles_in_shell <swiftlet.snapshot_lightcone.SnapshotLightcone.place_snapshot_particles_in_shell>`
runs both the gather step and the read and place step.

Here we will place gas particles (``PartType0``), along with their masses and temperatures into the lightcone:

.. code-block:: python

    # Read and place particles into the lightcone
    beam_particles = snap_beam.place_snapshot_particles_in_shell(
        lightcone_redshift_range=(0.01, 0.1),
        property_names=["Masses", "Temperatures"],
        particle_types=["PartType0"],
    )

    gas = beam_particles["PartType0"]
    gas["Coordinates"]       # lightcone positions, with the observer at the origin
    gas["ExpansionFactors"]  # expansion factor at each particle's distance from the observer
    gas["SnapshotNumber"]    # snapshot each particle was taken from
    gas["SmoothingLengths"]  # always returned for gas particles


.. Note::
    ``Coordinates``, ``ParticleIDs``, ``ExpansionFactors`` and ``SnapshotNumber`` **are always returned**, whilst
    ``SmoothingLengths`` are returned for every particle type that has the property.

Building a particle lightcone can be very computationally expensive, it is suggested that you build particle lightcones
in thin redshift shells or by one snapshot file at a time to limit the peak memory used, see
:ref:`placing-files-one-at-a-time`.


.. _map-part-lightcone:

Mapping the beam
----------------

The gas particles within the pencil beam can be mapped (i.e. projected) on the sky as either a ``gnomonic`` projcetion 
or a ``HEALPix`` map (all-sky or partial) using SWIFTLET's map making tools (see :doc:`user_guide/maps`). Here we will 
use :func:`make_gnomonic_map <swiftlet.lightcone_maps.make_gnomonic_map>` to visualise the gas surface denisty of a 
cross-section through the pencil beam as a gnomonic map: a uniform grid of pixels with a side length of 0.01 degree.


.. code-block:: python

    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from swiftlet.lightcone_maps import make_gnomonic_map


    def gas_mass(particle_data, ptype):
        return particle_data["Masses"]

    mass_map = make_gnomonic_map(beam_particles, "PartType0", gas_mass, pixel_size_deg=0.01)
    grid = mass_map.geometry  # 500 x 500 pixels, just covering the beam


The gas surface density map can then be easily visualised

.. skip: next "the fake simulation the documentation is tested with has too few particles in this beam to plot"

.. code-block:: python

    # the surface density as per steradian
    sigma = mass_map.per_steradian.to("Msun/deg**2").value

    # make pixels outside the circular beam blank, i.e. set to Nan
    m = np.where(grid.in_beam & (mass_map.values > 0), sigma, np.nan)

    extent = np.rad2deg([grid.x_edges[0], grid.x_edges[-1], grid.y_edges[0], grid.y_edges[-1]])
    fig, ax = plt.subplots(1, 1, figsize=(5, 4), constrained_layout=True)
    label = r"$\Sigma_{\rm gas}$ [M$_\odot$ deg$^{-2}$]"

    image = ax.imshow(m.T, origin="lower", extent=extent, norm=LogNorm())  # values are indexed (x, y)
    fig.colorbar(image, ax=ax, label=label)
    ax.set_xlabel("x [deg]")
    ax.set_ylabel("y [deg]")
    fig.savefig("quickstart_beam_map.png")


In this example the map is smoothed, so each gas particle's value (``Masses`` in this case) is distributed across all 
pixels the particles SPH kernel reaches, the value added to each pixel is weighted by the shape of the kernel. Without 
smoothing whole particles are added to the pixel whose centre is the closest in angular offset from the particle.  

.. note::
    With SWIFTLET's map making tools particles values can be smoothed if the particles smoothing lengths are provided 
    (i.e. the particles have the property: ``SmoothingLengths``). 
    This smoothing is done following the same method as 
    used when creating FLAMINGO's smoothed HEALPix maps (see Appendix A of 
    :ref:`Schaye et al. 2024 <flamingo paper url>` and Appendix A :ref:`McDonald et al. 2026 <xray-shear paper>` ) and
    the SPH kernel used is read from the simlulations ``HydroScheme`` metadata,  unless another kernel is specified. 


See :doc:`user_guide/maps` for further information on: creatig HEALPix maps from snapshot lightcones, partial HEALPix 
maps of beams at a high nside (resolution), maps too large to hold whole, writing mpas as .hdf5 files, and making maps 
with MPI.
