Installation
============

Clone the repository, then either build a new virtual environment with everything SWIFTLET needs, or install it into an
environment you already have. Both routes download two small .txt files containing the FLAMINGO lightcone shell redshifts
into the environment, and export their paths whenever the environment is activated.

New virtual environment
-----------------------

From anywhere, make a virtual environment containing SWIFTLET (in editable mode), its dependencies, the dependencies of
the `examples <https://github.com/Will-McD/swiftlet-lightcones/tree/main/examples>`_ , tests, MPI support (see
:ref:`mpi-support`), and the shell redshift files:

.. code-block:: bash

   git clone https://github.com/Will-McD/swiftlet-lightcones.git
   bash swiftlet-lightcones/venv_scripts/make_venv.sh /path/to/environment
   source /path/to/environment/bin/activate

If no path is given, the environment is made in ``swiftlet-lightcones/swiftlet_env``.

.. note::

   If you have access to COSMA, build the environment as described in :ref:`use-with-cosma` instead.

Existing environment
--------------------

With your environment (venv or conda) activated, install the package and its requirements from the repository directory,
then download the shell redshift files:

.. code-block:: bash

   cd swiftlet-lightcones
   pip install -e ".[all]"          # the package and its requirements
   pip install -e ".[mpi,all]"      # or, the same but with MPI support
   swiftlet-configure

To install only the additional requirements of the examples, tests or building the documentation:

.. code-block:: bash

   pip install -e ".[examples]"     # requirements of the examples
   pip install -e ".[test]"         # requirements of the tests
   pip install -e ".[docs]"         # requirements of building the documentation (see docs/requirements.txt)

Keep the ``-e`` (editable install): without it, pip copies the package into the environment, and changes to the
repository (e.g. after ``git pull``) are not used until it is installed again.



.. _use-with-cosma:

Use with COSMA
--------------

This step only applies if you have access to `COSMA <https://cosma.readthedocs.io/en/latest/index.html>`_. On COSMA,
build the virtual environment with COSMA's pre-built wheels of mpi4py and h5py, which match its MPI and parallel HDF5
libraries:

.. code-block:: bash

   bash swiftlet-lightcones/venv_scripts/make_cosma_env.sh /path/to/environment


If no path is given for where to install the virtual environment then
`make_cosma_env.sh <https://github.com/Will-McD/swiftlet-lightcones/blob/main/venv_scripts/make_cosma_env.sh>`_ will
attempt to create the environments directory as ``/cosma/apps/dp004/${USER}/swiftlet_env``.  This will fail if you do
not have a ``dp004`` account and you will need to either provide a path as above or manually change it within the bash
script.


.. _mpi-support:

MPI support
-----------

MPI is not required to build lightcones from snapshots, and is not installed unless asked for. Without MPI, lightcones
are built in serial. MPI is needed for the faster parallel methods of the
:class:`swiftlet.snapshot_lightcone.SnapshotLightcone` class used to build lightcones (those given an MPI communicator,
``comm``), visualising the lightcone with the :class:`BeamProjection <swiftlet.lightcone_projections.BeamProjection>`
class and for generating binary masks of haloes on the sky (:mod:`swiftlet.mask_halos`).

MPI support is the ``mpi`` extra, mpi4py and virgodc, which ``make_venv.sh`` and ``make_cosma_env.sh`` install:

.. code-block:: bash

   pip install -e ".[mpi]"

MPI support requires mpi4py and an MPI-enabled build of h5py. The mpi4py package installed from PyPI needs an MPI
library at run time. If your system doesn't have this, then one can be installed into the environment with
``pip install mpich`` (or ``pip install openmpi``), as ``make_venv.sh`` does. Writing files in
parallel (e.g. the halo masks) also needs an MPI-enabled build of h5py. ``swiftlet-configure`` does not need MPI.

SWIFTLET imports mpi4py only when it is used: when a communicator is given, or when the program already runs with MPI
(it has imported mpi4py, or was started by ``mpiexec``, ``mpirun`` or ``srun``), as in
:meth:`place_halos_in_shell <swiftlet.snapshot_lightcone.SnapshotLightcone.place_halos_in_shell>`, which then uses
``MPI.COMM_WORLD`` if no communicator is given.

On COSMA, the environment built by ``make_cosma_env.sh`` is already configured to use COSMA's mpi4py and h5py
(see :ref:`use-with-cosma`).

.. seealso::

   Instructions for installing `LightconeIO with MPI support <https://lightconeio.readthedocs.io/en/latest/installation.html#with-mpi-support>`_.


.. _number-of-threads:


Number of threads
-----------------

The threaded parts of SWIFTLET, numba's parallel functions and healpy's ``map2alm``, ``rotate_alm`` and ``alm2map``, use
at most :envvar:`SWIFTLET_MAX_THREADS` threads (see :doc:`user_guide/environment_variables`).
``swiftlet-configure`` adds :envvar:`SWIFTLET_MAX_THREADS` to the environment's activate script, to change it:

.. code-block:: bash

   swiftlet-configure --max_threads 16    # saved in the environment; re-activate it to apply
   export SWIFTLET_MAX_THREADS=16         # for one shell or job script


To set the limit when building a new environment, for example to 16 instead of 30:

.. code-block:: bash

   SWIFTLET_MAX_THREADS=16 bash swiftlet-lightcones/venv_scripts/make_venv.sh /path/to/environment

To have no fixed maximum number of threads, meaning each job (or MPI rank) uses all the cores it has access to, use
``all`` instead of an integer, e.g. ``swiftlet-configure --max_threads all``. This suits jobs where the scheduler sets
the number of cores, e.g. ``--cpus-per-task`` in Slurm.

.. _additional-data:

Additional data
---------------

.. _shell-redshifts:

Lightcone shell redshift files
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The redshift bounds of `each shell in FLAMINGO's lightcones <https://dataweb.cosma.dur.ac.uk:8443/flamingo/lightcones/index.html>`_
are stored in two .txt files, that can be installed with SWIFTLET. They are needed to map between FLAMINGO's HEALPix maps,
which are built in concentric redshift shells, and the corresponding halo lightcones, which are built per snapshot, and
to find which HEALPix maps lie within a given redshift range.


See :ref:`install-flamingo-redshifts` for further information on installing the redshift shells.

.. note::

   The `COLIBRE <https://colibre.strw.leidenuniv.nl/index.html>`_ simulations do not have lightcones, and have no
   shell redshift files.


HEALPix weights
^^^^^^^^^^^^^^^

To improve the precision and speed up the rotation of HEALPix maps, download the HEALPix pixel weights and add their
paths to your environment:

.. code-block:: bash

   cd swiftlet-lightcones
   bash venv_scripts/healpix_pixel_weights.sh


See :ref:`healpix-weights` for further information.
