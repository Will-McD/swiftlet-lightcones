Lightcone maps
==============

The :mod:`swiftlet.lightcone_maps` module makes and edits maps of the particles in a 
:ref:`lightcone <swiftlet.snapshot_lightcone.SnapshotLightcone>` made by SWIFTLET. 

he sum of a value of the
particles (e.g. their mass) in each pixel of the sky, each particle smoothed over the pixels its SPH kernel reaches, as
the HEALPix maps of FLAMINGO's lightcones are. :mod:`swiftlet.lightcone_map_files` writes them to the files of
lightcone shells, as FLAMINGO's maps are written, and reads them back.

.. currentmodule:: swiftlet.lightcone_maps

There are two kinds of map, both held by :class:`SnapshotLightconeMap`:

* **HEALPix maps** (:func:`make_healpix_map`), that cover the whole sky, i.e. **all-sky**, or **partial HEALPix maps**
  (``make_all_sky=False``) that only hold the pixels reached by the lightcones particles, so a :term:`beam` lightcone 
  can be mapped at a high nside (i.e. resolution) without the large memory cost. The pixels of these maps are equal in 
  area on the sky and preserve the sky's curvature, but they vary in shape and have a maximum resolution of nside 
  16384 (PUT IN PIXEL AREA).
* **Gnomonic maps** (:func:`make_gnomonic_map`), a gnomonic projection centred on a given direction 
  (i.e. ``beam_vector``). These maps are a flat-sky projection of the celestial sphere with pixels of a uniform shape 
  (e.g. the map is a grid of square pixels), however, the on-sky area of the pixels becomes increasinly more distored 
  as you move further from the centre of the map. This map type should be used for mapping small localised patches of 
  the sky or with pencil beam (see :doc:`../quickstart` example) and for resolutions beyond HEALPix's.


The pixels of a map are given by its geometry, :class:`~swiftlet.map_geometry.HealpixGeometry` or
:class:`~swiftlet.map_geometry.GnomonicGeometry` (:mod:`swiftlet.map_geometry`).


Which function to use when making maps depends on how the particles are given, not on the kind of map:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * -  Particles
     -  Functions

   * -  all held at once, e.g., returned from making a :ref:`lightcone <swiftlet.snapshot_lightcone.SnapshotLightcone>`
     -  :func:`make_healpix_map` or :func:`make_gnomonic_map`, which return the filled map. With ``comm=``, split across
        MPI ranks, each rank gives its own particles and gets its own part of the map

   * -  read piece-by-piece and you want to make 1 or more maps at once
     -  :func:`make_empty_maps` (whole maps, a gnomonic map's regions, or each MPI rank's part), filled with
        :func:`shell_pieces` and :func:`add_pieces`

   * -  read piece-by-piece and the maps are written straight to .hdf5 files
     -  :func:`~swiftlet.lightcone_map_files.write_shell_from_pieces`, serial or on MPI ranks, for maps of any size


How particles are added to a map
--------------------------------

Each particle adds a value, given by a function of its properties, ``value_function(particle_data, ptype)``, to the 
pixels that it reaches. Hence, a map holds the sum of the particle values in each pixel 
(:attr:`SnapshotLightconeMap.map`, a ``unyt`` array), or that sum divided by the pixels' solid angles 
(:attr:`SnapshotLightconeMap.per_steradian`). The values are kept in the units of the first values added, or in Msun, 
Mpc, K or CGS units if the inital units cannot be written as text (i.e. maps cannot be written in SWIFT's snapshot 
units).

When smoothed (``smooth=True``, the default), each particle's value is spread over the pixels whose centres are within 
its search radius, ``gamma`` times its angular smoothing length, with the value added to being weighted by the particles
projected SPH kernel. As in SWIFT, the angular smoothing length of a particle at a distance :math:`d` with smoothing 
length :math:`h` is :math:`h/d`, or :math:`\arctan(h/d)` for particles closer to the observer than 10 smoothing lengths 
(:func:`get_angular_hsml`). The weights of each particle sum to one, so the map's sum is the sum of the values added. A 
particle smaller than a pixel adds all of its value to the pixel it is in.

The SPH kernel used in map making is the same one that the simulation was run with. The specific kernel is read from a
snapshots ``HydroScheme`` ``Kernel function``attribute, or is given with ``kernel=``
(``"wendland_c2"`` as FLAMINGO, or ``"quartic_spline"``, see :mod:`swiftlet.sph_kernels`) when building the map. 
SWIFTLET doesn't generate smoothing lengths for particles without the property (i.e. dark matter), so maps for these 
particles are made with ``smooth=False`` and each particle adds its value to the pixel it is in (see projections docs 
and swiftsim_io for generating dark matter smoothing lengths).


Making a map
------------

Maps in SWIFTLET can be built from the particles of a lightcone or by streaming particles to the map as the lightcone is
built file-by-file (see :ref:`map-part-lightcone`). We begin by demonstrating the former method using the fiducial L1_m9 
FLAMINGO simulation to create both a gnomonic map and an all-sky HEALpix map from the gas particles of a beam and 
all-sky snapshot lightcone respectivley.

.. code-block:: python

    from swiftlet import Simulation, SnapshotAllSky, SnapshotSquareBeam
    from swiftlet.lightcone_maps import make_gnomonic_map, make_healpix_map

    sim = Simulation.from_label("L1000N1800", "HYDRO_FIDUCIAL")


    def gas_mass(particle_data, ptype):
        """The value each particle adds to the map: its mass."""
        return particle_data["Masses"]


    beam = SnapshotSquareBeam(sim, beam_vector=(1, 2, 3), ang_side_length_deg=10.0, orientation_lock="cube")
    gas = beam.place_snapshot_particles_in_shell((0.1, 0.2), ["Masses", "SmoothingLengths"], "PartType0")

    # a grid just covering the beam, of 0.01 deg pixels: 1000 x 1000
    beam_map = make_gnomonic_map(gas, "PartType0", gas_mass, pixel_size_deg=0.01)
    beam_map.map                # the gas mass in each pixel [Msun], shape (1000, 1000)
    beam_map.per_steradian      # the gas mass per solid angle [Msun / sr]

    # an all-sky healpic map at nside 512, gross approximation of pixel side length ~ 0.1 degree (diff pixel shapes)
    all_sky = SnapshotAllSky(sim, orientation_lock="cube")
    gas = all_sky.place_snapshot_particles_in_shell((0.1, 0.2), ["Masses", "SmoothingLengths"], "PartType0")
    sky_map = make_healpix_map(gas, "PartType0", gas_mass, nside=512)  # ring ordering, as FLAMINGO's maps

A map can be filled over several calls, e.g. a redshift shell or a particle type at a time, with 
:meth:`SnapshotLightconeMap.add`. The map's metadata records what was added (particle types, redshift ranges, the number 
and sum of the values) and includes the lightcone's :term:`metadata`, so particles of another lightcone cannot be to the 
same map:

.. code-block:: python

    from swiftlet.lightcone_maps import SnapshotLightconeMap

    sky_map = SnapshotLightconeMap(nside=512)
    for shell in ((0.1, 0.15), (0.15, 0.2)):
        gas = all_sky.place_snapshot_particles_in_shell(shell, ["Masses", "SmoothingLengths"], "PartType0")
        sky_map.add(gas, "PartType0", gas_mass)
    sky_map.added           # one entry for each shell added
    sky_map.redshift_range  # [0.1, 0.2]


Maps are written to a HDF5 file with :meth:`SnapshotLightconeMap.write`, with both the map and lightcone metadata
as attributes, and can be read back with :meth:`SnapshotLightconeMap.read`. Two maps of the same pixels (same nside or 
from the same gnomonic projection) and lightcone, e.g. from different redshift shells, can be added together with 
:meth:`SnapshotLightconeMap.add_map`.

.. code-block:: python

    sky_map.write("maps.hdf5", "GasMass")
    sky_map = SnapshotLightconeMap.read("maps.hdf5", "GasMass")



Partial HEALPix maps
^^^^^^^^^^^^^^^^^^^^

NEED TO INCLUDE A DIAGRAM HERE TO SHOW A HEALPIX MAP PIXELS


.. currentmodule:: swiftlet.lightcone_maps

An all-sky HEALPix map of nside 8192 has 805 million pixels (an ~6.4 GB array of floats) and a circular beam of ~1 deg 
radius covers less than 1% of them. A partial map (``make_all_sky=False``) contains only the HEALPix indices (``ipix``) 
and values (``values``), in that order, of the pixels reached by the particles in the lightcone. Within a given .hdf5 
files a partial map (e.g. ``TotalMass``) is written as a group holding a ``ipix`` and ``values`` datasets 
(e.g. ``TotalMass/ipix``). 

The :class:`SnapshotLightconeMap` class contains specific methods for partial HEALPix maps that rely on the ``ipix`` 
values. :meth:`SnapshotLightconeMap.add_map` can be used to put seperate partial HEALPix maps together, however the 
seperate maps must either be maps: a) from particles of the same lightcone (with either the same or different redshift 
shells) or b) from particles of the same type and redshift range in beam lightcones whose footprints do not overlap (at the 
given redshift range). :meth:`SnapshotLightconeMap.downsample` can be used to increase the size of pixels in a partial 
HEALPix map (i.e.  downsample), the same way as done with the :ref:`heaply.ud_grade < ADD LINK TO DOCUMENTATION HERE>`.
:meth:`SnapshotLightconeMap.to_all_sky` places the pixels of the parial HEALPix map can be placed into an all-sky map.

An example of downsampling a partial healpix map and then placing the downsampled pixels into a lower resolution all-sky
map:

.. code-block:: python

    gas = beam.place_snapshot_particles_in_shell((0.1, 0.2), ["Masses", "SmoothingLengths"], "PartType0")
    partial = make_healpix_map(gas, "PartType0", gas_mass, nside=8192, make_all_sky=False)
    partial.ipix                 # the pixels the particles reach
    low = partial.downsample(16) # increase pixel size by a factor of 16 (to nside 512), preserving the sum of the map
    low = low.to_all_sky()       # place into an all-sky map of nside 1512



Gnomonic maps
^^^^^^^^^^^^^

.. currentmodule:: swiftlet.map_geometry

A :class:`GnomonicGeometry` object is a grid of uniformly shaped pixels, with a size given by the angles :math:`x` and 
:math:`y` from the axis :math:`\mathbf{b}`, along axes :math:`\mathbf{u}` and :math:`\mathbf{v}`, respectivley. Where 
:math:`\mathbf{u}` and :math:`\mathbf{v}` are the side (transverse) axes of a beam, which is aligned with the 
:math:`\mathbf{b}` axis. 
A given direction on the sky :math:`\mathbf{c}` (e.g. given by the ``beam_vector``) has the angles
:math:`x = \arctan(\mathbf{c}\cdot\mathbf{u} / \mathbf{c}\cdot\mathbf{b})` and
:math:`y = \arctan(\mathbf{c}\cdot\mathbf{v} / \mathbf{c}\cdot\mathbf{b})`.  

For example, a gnomonic map from a square beam, :math:`mathbf{b}` is given by the ``beam_vector`` and the side axes 
(:math:`\mathbf{u}` and :math:`\mathbf{v}`) are the beams transverse axes. The pixels are therefore square shaped in 
terms of :math:`x` and :math:`y` (i.e. :math:`|x|, |y| \le s/2`, where :math:`s` is the side length of the square beam). 
This is shown in the diagram below: 

NEED TO INCLUDE A DIAGRAM HERE TO SHOW THE AXES AND ANGLES OF THE GRID


.. important::
    With gnomonic maps pixels further from the map centre become increasingly distorted and cover less of the sky. 
    This is due to the gnomonic maps being flat projections of the celestial sphere, unlike HEALPix maps whose pixel 
    shapes better preserves the curvatiure of the celestial sphere. 

    INPUT RULE SHOWING DISTORTION AS A FACTOR OF ANGULAR DISTANCE FROM CENTRE OF THE BEAM SO I CAN TELL USERS TO FIGURE
    OUT IF WHAT THEY ARE DOING IS GOING TO CAUSE PROBLEMS. 


The pixels in SWIFTLET's gnomonic maps (held by :class:`GnomonicGeometry`) are indexed as ``(x,y)`` (i.e. must be 
transposed to plot with ``matplotlib.pyplot.imshow``). As :math:`\mathbf{u}`, :math:`\mathbf{v}` and :math:`\mathbf{b}` 
are right-handed, the map shows the sky as seen from outside the celestial sphere, i.e. looking back at the observer so 
reverse :math:`x` to show the sky as the observer sees it.

DO I NEED TO CHANGE THIS? IS THE ANY BENIFIT TO THE MAP IS STORED AS SEEN FROM THE OBSERVER OR FROM OUTSIDE THE 
CELESTIAL SPHERE ? 


When constructing a gnomonic map from a beam lightcone particles contribute to all pixels reached by their kernels, 
meaning that if the map is contained within the area of the lightcones beam, particles outside of the map will 
contribute to the values of pixels in the map. Moreover, for maps that extend beyond the beam lightcone's foot print, 
particles inside the beam will contribute to pixels outside (or beyond the area) of the beam. The ``in_beam`` property 
of a :class:`GnomonicGeometry` object is True for pixels whose centres lie within a beams foot print.

The gnomonic map from the code blocks above can be cut down to include only pixels inside the lightcones beam: 

.. code-block:: python

    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LogNorm

    grid = beam_map.geometry
    sigma = beam_map.per_steradian.to("Msun/deg**2").value
    shown = np.where(grid.in_beam & (sigma > 0), sigma, np.nan)
    extent = np.rad2deg([grid.x_edges[0], grid.x_edges[-1], grid.y_edges[0], grid.y_edges[-1]])

    fig, ax = plt.subplots()
    image = ax.imshow(shown.T, origin="lower", extent=extent, norm=LogNorm())
    fig.colorbar(image, label=r"$\Sigma_{\rm gas}$ [M$_\odot$ deg$^{-2}$]")
    ax.set_xlabel("x [deg]")
    ax.set_ylabel("y [deg]")
    fig.savefig("beam_map.png")


If the on-sky area of the map is the same (or close enought) to that of the beam (the beam of the lightcone, at a 
given redshift) then pixels near the edge of the map will be 'incorrect' or 'incomplete' as not all the particles that 
can contribute to the maps pixels are not in the lightcone. If the beam's radius or sidelength was larger and the 
missing particles are now in the lightcone, then more particles would contribute to these pixels and their values would 
increase. 

.. _region-map:

Large Gnomonic map
^^^^^^^^^^^^^^^^^^

A gnomonic map being filled with particles is limited to at most ``MAX_SIDE_NPIX=16384`` pixels along each side 
(i.e. an ~2 GiB array of floats).
A gnomonic map with more pixels than ``MAX_SIDE_NPIX`` per side must be split into maps of smaller spatial **regions**, 
each with the same ``MAX_SIDE_NPIX`` limit, which can then be combined together to form a larger map. 
The ``MAX_SIDE_NPIX`` limit was put in place to stop the accidental creation of increadibly large gnomonic maps on a 
single thread and/or MPI rank (the main issue is the smoothing of particles onto an incredibly fine grid). 

:func:`make_empty_maps` creates an empty map, split into smaller regions (each region acting as window to the larger, 
whole, maps pixels) that can then be filled with particles as needed. Each of the regions can be put together with 
:meth:`SnapshotLightconeMap.from_regions`.
Note that a the pixels in each region are exactly the same as the corresponfing pixels that would be found if the map 
was made whole instead of by regions, hence when the regions are put together they form the exact map that would be 
made if it was made as one large singular grid of pixels. 


.. _stream-map:

Streaming particles
^^^^^^^^^^^^^^^^^^^

The particles of a lightcone or a redshift shell in a lightcone do not be held in memory all at once when making a map.
As when building a lightcone from the snapshots (see :ref:`placing-files-one-at-a-time`), maps can also be made from a 
lightcone one piece at a time, as patricles are read in file-by-file and streamed to the map(s).
:func:`shell_pieces` reads in the particles (or a batch of particles) from one file at a time, and :func:`add_pieces` 
adds each corresponding piece of the lightcone to the map(s), each recording the shell once. 

Remake the gas surface density gnomonic map from the above examples, but it is now split into smaller regions and made
piece-by-piece.

.. code-block:: python

    from swiftlet.lightcone_maps import add_pieces, make_empty_maps, shell_pieces

    # the regions of two maps: 2 x 2 regions of 500 x 500 pixels each, sharing one tabulated kernel
    maps = make_empty_maps(beam_map.geometry, ["GasMass"], nr_regions=(2, 2))
    pieces = shell_pieces(beam, (0.1, 0.2), "PartType0", ["Masses", "SmoothingLengths"], max_particles_per_read=10**6)
    add_pieces(maps, pieces, "PartType0", {"GasMass": gas_mass})
    whole = SnapshotLightconeMap.from_regions(maps["GasMass"])


Files of lightcone shells
-------------------------

.. currentmodule:: swiftlet.lightcone_map_files

:func:`write_shell` writes the maps from a given lightcones redshift shell to .hdf5 file(s) (i.e., how FLAMINGO's
HEALPix maps are written), with each file holding a part of every map (a range of a HEALPix map's pixels, or a region 
of a gnomonic map), with the ``Shell`` group, the ``Units`` and SWIFT's unit attributes (as required
by `LightconeIO <https://lightconeio.readthedocs.io>`_). The output map .hdf5 files are written with the following 
format::

    <basedir>/<basename>_shells/shell_<n>/<basename>.shell_<n>.<i>.hdf5

All-sky HEALPix maps are read by `LightconeIO <https://lightconeio.readthedocs.io>`_ and
:func:`~swiftlet.healpix_map_utils.sum_maps`, the same as FLAMINGO's. Any map made by SWIFTLET's map making tools can be
read with :func:`read_shell_map`, specifically :func:`read_shell_map` can read whole maps or only a region of it from 
the files holding the required parts of the maps. 

Maps written by SWIFTLET are split across multiple files to reduce the memory overhead (no need to hold large maps all 
at once) and for simplicity, so that each method of map making can write maps with the same file structure. 
Virtual files can be made with :func:`write_virtual_shell_file` to link each of the files holding the different parts of
a lightcone redshift shells maps together, without copying them, into one virtual .hdf5 file of the whole maps. 
These maps can be read with :meth:`SnapshotLightconeMap.read <swiftlet.lightcone_maps.SnapshotLightconeMap.read>`.

To create a virtual .hdf5 file for the gas surface density map made above:

.. code-block:: python

    from swiftlet.lightcone_map_files import read_shell_map, write_shell, write_virtual_shell_file

    write_shell({"GasMass": beam_map}, "maps", "lightcone_beam", shell_nr=0, nr_files=(2, 2))
    gas = read_shell_map("maps", "lightcone_beam", 0, "GasMass")
    virtual = write_virtual_shell_file("maps", "lightcone_beam", 0)


:func:`write_shell_from_pieces` fills and writes the maps of a lightcones redshift shell from its particles read piece 
by piece, the regions of ``files_per_pass`` files at a time, so all of the particles or all of the whole maps are never 
held in memory all at once. Each pass reads the redshift shell's particles again.


.. _mpi-map:

On MPI ranks
------------

Each MPI rank holds its own part  of each map and writes them to its own .hdf5 file of the given
lightcone redshift shell (:func:`make_rank_maps`). For an all-sky HEALPix map each rank is allocated an equal range of 
pixels, whilst for 
an equal range of an all-sky map's pixels, a band of a gnomonic map's columns, or the pixels a
partial map's particles reach in the rank's range. Each rank reads its share of the shell's files (:func:`shell_pieces`
with ``comm=``), and :func:`add_pieces` with ``comm=`` sends each particle to the ranks whose parts its kernel reaches.
:func:`~swiftlet.lightcone_map_files.write_shell` with ``comm=`` writes each rank's part, and
:meth:`SnapshotLightconeMap.gather` puts a small map together on one rank.

With MPI (``comm=``), each rank holds its own part (i.e. sub set of pixels) of each map: an equal range of pixels for an
all-sky HEALPix map, a run of columns (or rows) for a gnomonic map, or the pixels a partial HEALPix map particles reach
in the rank's range. 
Each particle is sent to the MPI ranks holding the pixels that its search radius reaches. The functions 
are the same as in serial, called by every rank with ``comm=``:

* :func:`make_healpix_map` and :func:`make_gnomonic_map` fill and return this rank's part of the map from each rank's
  particles.
* :func:`make_empty_maps` gives this rank's part of several maps, filled from each rank's share of the shell's files
  with :func:`shell_pieces` and :func:`add_pieces`.
* :func:`~swiftlet.lightcone_map_files.write_shell` writes each rank's part, and
  :func:`~swiftlet.lightcone_map_files.write_shell_from_pieces` fills and writes the maps of a shell.
  :meth:`SnapshotLightconeMap.gather` puts a map small enough for one rank together on that rank.

By default each rank writes its part of the map as its own file of the shell (``file_per="rank"``). With 
``file_per="node"``, the ranks of each node share one file and a lightcones redshift shell then has as many files as 
nodes, e.g. 128 times fewer with one rank per core on COSMA8. 


.. important::

    Give the same ``file_per`` to the functions making the maps and to those writing them.

.. skip: next if(not HAVE_MPI, reason="needs mpi4py and virgodc")

.. code-block:: python

    from mpi4py import MPI
    from swiftlet.lightcone_map_files import write_shell
    from swiftlet.lightcone_maps import make_empty_maps
    from swiftlet.map_geometry import HealpixGeometry

    comm = MPI.COMM_WORLD

    # the particles of each rank, e.g. its share of the snapshot files, all held at once
    gas = all_sky.place_snapshot_particles_in_shell((0.1, 0.2), ["Masses", "SmoothingLengths"], "PartType0", comm=comm)
    rank_map = make_healpix_map(gas, "PartType0", gas_mass, nside=512, comm=comm)
    sky_map = rank_map.gather(comm)  # the whole map on rank 0, None on the others

    # or read piece by piece, and written one file per node
    maps = make_empty_maps(HealpixGeometry(512), ["GasMass"], comm=comm, file_per="node")
    pieces = shell_pieces(all_sky, (0.1, 0.2), "PartType0", ["Masses", "SmoothingLengths"], comm=comm)
    add_pieces(maps, pieces, "PartType0", {"GasMass": gas_mass}, comm=comm)
    write_shell(maps, "maps", "lightcone_allsky", shell_nr=0, comm=comm, file_per="node")

The numba deposit of a gnomonic map runs on :envvar:`SWIFTLET_MAX_THREADS` threads on each rank (see 
:doc:`parallel_and_hpc`).


Joining Beams (Incomplete)
---------------------------

.. currentmodule:: swiftlet.lightcone_maps

**This is still a work in progress and not finished, so it may not work as described**

A large area can be mapped at a high resolution from several smaller beams side-by-side, each mapped on its own window
of one pixel grid and then joined together, the same way as having multiple neighbouring fields in a survey. 
:func:`plan_beam_windows` plans the individual windows and the square beam that fills each one (:class:`BeamWindow`): 
each beam points at its window's centre and reaches a margin beyond it, so that every particle whose kernel reaches the 
window is in its beam. The joined maps (:meth:`SnapshotLightconeMap.join`, or 
:func:`~swiftlet.lightcone_map_files.write_joined_file` for maps in files) are the same as one map of the whole area. 

Maps far from the grid's axis have stretched pixels, and a :class:`MapDistortionWarning` is given when their areas 
differ by more than 10%.

.. code-block:: python

    from swiftlet.lightcone_maps import plan_beam_windows

    whole, windows = plan_beam_windows((1, 2, 3), nr_windows=(2, 1), window_npix=500, pixel_size_deg=0.01, margin_deg=0.1)
    maps = []
    for window in windows:
        window_beam = window.make_beam(sim, orientation_lock="cube")
        gas = window_beam.place_snapshot_particles_in_shell((0.1, 0.2), ["Masses", "SmoothingLengths"], "PartType0")
        maps.append(make_gnomonic_map(gas, "PartType0", gas_mass, geometry=window.geometry))
    joined = maps[0].join(maps[1], add_to_side=(0, 1, 0, 0))  # the second on the first's +x side
