API reference
=============

.. module:: swiftlet


Building lightcones from snapshots
----------------------------------

The classes that build lightcones of particles and haloes from the snapshots of a simulation. Each links to its
documentation in :mod:`swiftlet.snapshot_lightcone`.

.. autosummary::
   :nosignatures:

   ~snapshot_lightcone.SnapshotLightcone
   ~snapshot_lightcone.SnapshotAllSky
   ~snapshot_lightcone.SnapshotBeam
   ~snapshot_lightcone.SnapshotSquareBeam
   ~snapshot_lightcone.LightconeOutput
   ~snapshot_lightcone.ShellRead
   ~snapshot_lightcone.HaloShellRead
   ~snapshot_lightcone.FilePlan
   ~snapshot_lightcone.write_halo_lightcone_file

Simulations
-----------

The main classes and functions for accessing the snapshots and halo catalogues of the COLIBRE or FLAMINGO simulations.

.. autosummary::
   :nosignatures:

   ~simulation_suites.Simulation
   ~simulation_suites.read_output_list
   ~simulation_suites.read_output_selection
   ~snapshot_cosmology.SnapshotCosmology

Maps
----

The main classes and functions for making HEALPix and gnomonic maps of lightcone particles, smoothed with the SPH
kernel. Writing maps to the files of lightcone shells is in :mod:`swiftlet.lightcone_map_files`.

.. autosummary::
   :nosignatures:

   ~lightcone_maps.SnapshotLightconeMap
   ~lightcone_maps.make_healpix_map
   ~lightcone_maps.make_gnomonic_map
   ~map_geometry.HealpixGeometry
   ~map_geometry.GnomonicGeometry


Internal structure of a lightcone
---------------------------------

The main functions for the orientation tables, which set the internal structure of the lightcone, and for checking a
lightcone for repeated structures (clashes, and close repeats along a line of sight).

.. autosummary::
   :nosignatures:

   ~repeat_check.find_close_cell_repeats
   ~snapshot_orientation.default_orientation_tables
   ~snapshot_orientation.read_orientation_tables
   ~snapshot_orientation.write_orientation_tables


All Modules
-----------

Below are lists of all the modules, with the classes and functions used for building lightcones
(see :ref:`lightcones-sims`), making maps and projections and other HEALPix map related utility functions
(see :ref:`visualisation`), and building required tables and config (see :ref:`set-up`).


.. _lightcones-sims:

Lightcones and simulations
^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autosummary::
   :toctree: generated
   :recursive:

   snapshot_lightcone
   snapshot_orientation
   repeat_check
   simulation_suites
   snapshot_redshifts
   snapshot_cosmology
   snapshot_units
   hdf5stream_reader
   soap_reader

.. _visualisation:

Maps and Projections
^^^^^^^^^^^^^^^^^^^^

.. autosummary::
   :toctree: generated
   :recursive:

   lightcone_maps
   lightcone_map_files
   map_geometry
   lightcone_projections
   beam_plotting
   healpix_map_utils
   mask_halos
   sph_kernels
   flamingo_lightcones


.. _set-up:

Set-up and files
^^^^^^^^^^^^^^^^

.. autosummary::
   :toctree: generated
   :recursive:

   table_files
   config
   threads
