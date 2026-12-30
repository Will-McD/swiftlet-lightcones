Examples
========

The `examples <https://github.com/Will-McD/swiftlet-lightcones/tree/main/examples>`_ directory of the repository holds
worked examples, most with a job script (``.sh``) to run them on COSMA (see :doc:`user_guide/parallel_and_hpc`).
Their extra requirements are installed with ``pip install -e ".[examples]"``, and those run with MPI also need MPI
support, ``pip install -e ".[mpi,examples]"`` (see :ref:`mpi-support`). Run them from the top directory of the
repository; on another machine, change the paths of the simulations (see :doc:`user_guide/environment_variables`).

The examples below use FLAMINGO's own lightcones, or build new lightcones from snapshots.

FLAMINGO's lightcones
---------------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Example
     - What it does

   * - ``lightcone_beam_projection.py``
     - projects slices through a beam of a FLAMINGO particle lightcone

   * - ``integrated_lightcone_map.py``
     - integrates the ``TotalMass`` and ``SmoothedGasMass`` HEALPix maps of FLAMINGO L1_m9 over :math:`0.1 < z < 0.3`

   * - ``map_zoom_on_halo.py``
     - reads and plots only a subsection of pixels around a halo in a HEALPix map

   * - ``lightcone_halo_M500c_binary_masks.py`` / ``.sh``
     - makes binary masks of a full-sky map of FLAMINGO L1_m9, masking every pixel within :math:`R_{500c}` of a halo,
       with MPI


Lightcones from snapshots
-------------------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Example
     - What it does

   * - ``snapshot_beam_particle_placement.py``
     - places the particles from snapshots into a pencil beam over a set redshift range and plots where each particle
       is. Repeated for beams pointing in different directions

   * - ``snapshot_beam_halo_placement.py`` / ``.sh``
     - places the haloes from SOAP catalogues in a :class:`SnapshotBeam <swiftlet.snapshot_lightcone.SnapshotBeam>`
       and :class:`SnapshotSquareBeam <swiftlet.snapshot_lightcone.SnapshotSquareBeam>` lightcone for a set redshift
       shell, reading FLAMINGO from the hdfstream server (see :ref:`reading-remotely`)

   * - ``make_colibre_halo_lightcone.py`` / ``.sh``
     - builds an all-sky halo lightcone of COLIBRE L400_m7 (``L0400N3008/Thermal``) for :math:`0.001 < z < 0.1`, with
       MPI, and writes it in the format of the LightconeIO halo lightcones

   * - ``snapshot_beam_projection.py`` / ``.sh``
     - builds beams of gas particles from the snapshots of FLAMINGO L1_m10 and COLIBRE L400_m7, and projects a slice
       through them (see :doc:`../user_guide/projections`)

   * - ``snapshot_beam_zoom_on_halos.py`` / ``.sh``
     - zooms in on haloes within :class:`SnapshotBeam <swiftlet.snapshot_lightcone.SnapshotBeam>` and
       :class:`SnapshotSquareBeam <swiftlet.snapshot_lightcone.SnapshotSquareBeam>` (see :ref:`square-beams`) lightcones

   * - ``snapshot_smoothed_map.py`` / ``.sh``
     - makes an all-sky HEALPix map of the smoothed gas mass for :math:`0.05 < z < 0.1` from snapshot lightcones of
       COLIBRE L400_m7 and FLAMINGO L1_m9, with MPI (:mod:`swiftlet.lightcone_maps`)

   * - ``snapshot_beam_map_in_files.py`` / ``.sh``
     - builds gnomonic maps from discrete redshift shells from a square beam lightcone that is split in to smaller 
       sub-regions that are each written to their own file and linked via a virtual file 
       (:mod:`swiftlet.lightcone_map_files`)

   * - ``snapshot_partial_healpix_map.py`` / ``.sh``
     - maps two beams side-by-side as seperate partial HEALPix maps (at nside 8192) then joins them together before 
       writing a .hdf5 file of the map and plotting it.  

   * - ``snapshot_shell_maps_mpi.py`` / ``.sh``
     - makes the maps of lightcone shells with MPI, where each rank fills and writes its own part of each map. 
       Specifically, for an all-sky HEALPix map from an all-sly lightcone and both a partial HEALPic map and gnomoinc 
       map for a square beam lightcone.  

   * - ``compare_flamingo_and_snapshot_halo.py`` / ``.sh``
     - finds the same halo in FLAMINGO L2p8_m9's on-the-fly halo lightcone and in a
       :class:`SnapshotBeam <swiftlet.snapshot_lightcone.SnapshotBeam>` built using FLAMINGO's observer position
       (see :ref:`observer-position`), then plots the two side by side.

   * - ``snapshot_number_density_comparison.py`` / ``.sh``
     - compares the number density of dark matter particles in the snapshot lightcones with the expected
       number density from the initial snapshots

   * - ``snapshot_close_repeat_check.py`` / ``.sh``
     - checks a lightcone for close repeats of the same SWIFT cells before building it, for every orientation lock and
       several seeds, which is presented in a summary plot.
       (see :doc:`../user_guide/repeated_objects`)

   * - ``snapshot_close_repeat_map.py`` / ``.sh``
     - checks and plots the close line-of-sight repeats of the same SWIFT cells, for every orientation lock for each
       installed orientation table with a set orientation seed. Shows each pair on a Mollweide and then overlays
       the footprint of a planned beam lightcone beam (see :doc:`../user_guide/repeated_objects`).


.. seealso::
  The ``examples/diagrams`` directory holds scripts that draw diagrams of how a lightcone is built: the lattice of
  tiles, their re-orientation, the orientation locks, the redshift shells of the snapshots and the cells a beam selects.
