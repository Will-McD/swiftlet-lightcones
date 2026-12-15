Simulations and Suites
======================

.. currentmodule:: swiftlet.simulation_suites

SWIFTLET knows about a simulation through two classes:

*   :class:`SimulationSuite`: tracks what every simulation in a suite (FLAMINGO, COLIBRE, ...) has
    in common using formatted paths, see the :ref:`table <table-of-values>` below.
*   :class:`Simulation`: one simulation of a suite, with its label (e.g. ``L1000N1800``), name
    (e.g. ``HYDRO_FIDUCIAL``) and directory.

Accessing a simulation's snapshots, SOAP catalgoues, identifying how a simulation is named and computing the redshift
ranges of each snapshot is done through a :class:`Simulation` object, which utilises the formatted paths from the
:class:`SimulationSuite`. This way each simulations key information is consistent within the same suite. This page
explains how to use these classes and track the paths to all the simulation outs required for builiding a lightcone.

.. _soap-halo-catalogues:

Simulation suites
-----------------

A suite is a :class:`SimulationSuite`, read from a YAML file with these fields:

.. _table-of-values:

.. list-table::
   :header-rows: 1
   :widths: 30 40 30

   * - Field
     - Meaning
     - Example

   * - ``name``
     - Name of the suite, lower case
     - ``"mysuite"``

   * - ``label_pattern``
     - Regular expression the suite's box size and resolution labels match in full
     - ``r"L\d{4}N\d{4}_my"``

   * - ``base_dir_format``
     - Directory of a simulation, with ``{box_res}`` and ``{sim_name}`` fields
     - ``"/data/mysuite/{box_res}/{sim_name}"``

   * - ``base_dir_env``
     - (Optional) Environmental variable (:envvar:`SWIFTLET_SUITES_DIR`) that, if set, replaces the directory holding
       the simulations (each in ``<box_res>/<sim_name>``)
     - ``"SWIFTLET_MYSUITE_DIR"``

   * - ``snapshot_format``
     - Snapshot file, relative to the simulation's directory (or an absolute path), with a ``{snap_nr}`` field, and
       ``{file_nr}`` for snapshots of several files
     - ``"snapshots/snap_{snap_nr:04d}/snap_{snap_nr:04d}.{file_nr}.hdf5"`` (default)

   * - ``output_list``
     - The output list of a simulation, relative to its directory (or an absolute path).
     - ``"output_list.txt"`` (default)

   * - ``soap_format``
     - SOAP halo catalogue, relative to the simulation's directory (or an absolute path), with a ``{snap_nr}`` field.
     - ``"SOAP-HBT/halo_properties_{snap_nr:04d}.hdf5"`` (the default) or ``"soap/halo_properties_{snap_nr:04d}.hdf5"``

   * - ``description``
     - (Optional) What the suite is, for people reading its file
     - ``"my simulations"``


``name``, ``label_pattern`` and ``base_dir_format`` are needed; the other fields have the defaults shown. In a file,
``name`` can be left out: it is then the file's name without ``.yaml``.

Suite files
^^^^^^^^^^^

Every suite that :mod:`swiftlet` knows is read from a .yaml file when :mod:`swiftlet` is imported, these files are:

#.  the installed suites (e.g. FLAMINGO and COLIBRE on COSMA) that come with swiftlet are stored in
    ``swiftlet/data/simulation_suites``  (``flamingo.yaml`` and ``colibre.yaml``)
#.  every ``*.yaml`` file in the directories listed in the environment variable :envvar:`SWIFTLET_SUITES_DIR`
    (separated by ``:``), in order. A file there adds a new suite, or **replaces** the suite of the same name read
    before it, e.g. an installed one

For example, ``flamingo.yaml``:

.. code-block:: yaml

    name: 'flamingo'
    description: 'FLAMINGO simulations on COSMA'
    label_pattern: 'L1000N0900|L1000N1800|L1000N3600|L2800N5040'
    base_dir_format: '/cosma8/data/dp004/flamingo/Runs/{box_res}/{sim_name}'
    base_dir_env: 'SWIFTLET_FLAMINGO_DIR'
    snapshot_format: 'snapshots/flamingo_{snap_nr:04d}/flamingo_{snap_nr:04d}.{file_nr}.hdf5'
    soap_format: 'SOAP-HBT/halo_properties_{snap_nr:04d}.hdf5'
    output_list: 'output_list.txt'

.. important::
  Quote every value with single quotes. Unquoted, a value starting with ``{`` is read as a YAML mapping, and in double
  quotes a ``\`` of a regular expression starts an escape. A file with an unknown or missing field, or a field that
  is wrong (e.g. a path format without the fields it needs), raises a ``ValueError`` naming the file when SWIFTLET is
  imported.

The suites read are held by ``simulation_suites.SUITES``, and the FLAMINGO and COLIBRE ones are also
``simulation_suites.FLAMINGO`` and ``simulation_suites.COLIBRE``:

.. code-block:: python

  from swiftlet.simulation_suites import FLAMINGO, COLIBRE, SUITES

  list(SUITES)              # ['colibre', 'flamingo'], and those of SWIFTLET_SUITES_DIR
  FLAMINGO.base_dir_format  # formatted path to a simulation's base (root) directory


.. _new-suite:

Adding a suite
^^^^^^^^^^^^^^

A new suite (that is not COLIBRE or FLAMINGO) can be built and then called through a :class:`Simulation` using the
simulations labels.
To add a suite for good, write its file into a directory of your own and list the directory in
:envvar:`SWIFTLET_SUITES_DIR` (e.g. in your ``.bashrc`` or job script):

.. code-block:: bash

    mkdir -p ~/swiftlet_suites
    cat > ~/swiftlet_suites/mysuite.yaml << 'EOF'
    name: 'mysuite'
    description: 'my simulations'
    label_pattern: 'L\d{4}N\d{4}_my'
    base_dir_format: '/data/mysuite/{box_res}/{sim_name}'
    snapshot_format: 'snapshots/snap_{snap_nr:04d}/snap_{snap_nr:04d}.{file_nr}.hdf5'
    EOF
    export SWIFTLET_SUITES_DIR=~/swiftlet_suites


The simulations of the suite are then found from their labels:

.. skip: next "needs the suite file above in SWIFTLET_SUITES_DIR"

.. code-block:: python

    from swiftlet import Simulation

    sim = Simulation.from_label("L0100N0512_my", "Fiducial")


The same can be achieved in python with :func:`write_suite_file`, which writes a suite you made in Python as a file.
Alternatively, for a single Python session only, make the :class:`SimulationSuite`
(or read a file with :func:`read_suite_file`) and add it with :func:`add_suite`, or pass it to each simulation as
``simulation_suite_name``:

.. code-block:: python

    from swiftlet import Simulation
    from swiftlet.simulation_suites import SimulationSuite, add_suite, write_suite_file

    MYSUITE = SimulationSuite(
        name="mysuite",
        label_pattern=r"L\d{4}N\d{4}_my",
        base_dir_format="/data/mysuite/{box_res}/{sim_name}",
        snapshot_format="snapshots/snap_{snap_nr:04d}/snap_{snap_nr:04d}.{file_nr}.hdf5",
        description='my new simulations suite',

    )

    # Simulation object for the 'L0100N0512_mysuite/Fiducial' simulation in this suite.
    sim = Simulation.from_label("L0100N0512_mysuite", "Fiducial", simulation_suite_name=MYSUITE)

    add_suite(MYSUITE)                                        # found from the label for the rest of the Python session
    sim = Simulation.from_label("L0100N0512_my", "Fiducial")  # access sim from suite with labels

    # write new file for this suite (in SWIFTLET_SUITES_DIR) which can always be loaded the same as any installed suite
    write_suite_file(MYSUITE, "~/swiftlet_suites/mysuite.yaml")


The label patterns of the suites must not overlap. A label matching more than one suite, or none, raises a
``ValueError`` asking for ``simulation_suite_name``.

Changing a suite
^^^^^^^^^^^^^^^^

To change an installed suite, e.g. if FLAMINGO is in another directory, or for a label to add, write a copy of it
into a directory of ``SWIFTLET_SUITES_DIR`` and edit the copy; it replaces the installed suite:

.. code-block:: python

  from swiftlet.simulation_suites import FLAMINGO, write_suite_file

  write_suite_file(FLAMINGO, "~/swiftlet_suites/flamingo.yaml")   # then edit the file

With an editable install of :mod:`swiftlet` (``pip install -e .``; see :doc:`../installation`), you can also edit the
installed file, ``swiftlet/data/simulation_suites/flamingo.yaml``, directly. Without one, the installed files are
replaced when :mod:`swiftlet` is installed again, so use :envvar:`SWIFTLET_SUITES_DIR`.


.. _simulation-paths:

Finding Simulations
-------------------

Each suite looks for its simulations in ``<directory>/<box_res>/<sim_name>``, which is given by the ``base_dir_format``
parameter passed to a :class:`SimulationSuite` e.g. ``/path/to/flamingo/Runs/L1000N1800/HYDRO_FIDUCIAL``. From
this base directory each :class:`Simulation` then looks for its ``snapshots``, ``SOAP catalogues`` and ``output lists``
using the relative paths shown the :ref:`table <table-of-values>` above.

For a simulation from a defined :class:`SimulationSuite` if ``snapshots/``, ``SOAP-HBT/`` and ``output_list.txt`` are in
the simulation's base directory (``<directory>/<box_res>/<sim_name>``) and all files follow the same format as given
:ref:`above <table-of-values>`  then :class:`Simulation <swiftlet.simulation_suites.Simulation>` can be called from only
its labels:

.. code-block:: python

  from swiftlet import Simulation

  sim = Simulation.from_label("L1000N1800", "HYDRO_FIDUCIAL")


However for a simulation with **the same layout, but in a different directory** you can pass :class:`Simulation` a new
``base_dir_format``, or give the simulation's directory to
:meth:`Simulation.from_path <swiftlet.simulation_suites.Simulation.from_path>` (it must end in ``<box_res>/<sim_name>``,
so the label and name can be read from it):

.. code-block:: python

   sim = Simulation.from_label("L1000N1800", "HYDRO_FIDUCIAL", base_dir_format="/sim/data/dir/{sim_name}_{box_res}")
   sim = Simulation.from_path("/sim/data/dir/L1000N1800/HYDRO_FIDUCIAL")


If a simulation's **snapshots, SOAP catalogues or output list have other names** paths with the new names can be passed
to the simulation as ``snapshot_format``, ``soap_format`` and ``output_list``. This paths can be relative to the
simulation's base directory or an absolute path, so they can be on different disks:


.. code-block:: python

   sim = Simulation.from_label(
       "L0025N0376", "MY_RUN",
       base_dir_format="/home/my/data/{sim_name}",
       snapshot_format="snaps/run_{snap_nr:03d}.{file_nr}.hdf5",   # {snap_nr}, {file_nr} for snapshots of several files
       soap_format="/haloes/need//soap_{snap_nr:03d}.hdf5",    # {snap_nr}
       output_list="/home/my/lists/outputs.txt",
   )
   sim.snapshot_file(5, 2)     # /scratch/me/MY_RUN/snaps/run_005.2.hdf5
   sim.soap_file(5)            # /scratch/me/haloes/soap_005.hdf5


.. important::
  A path format (``snapshot_format`` or ``soap_format``) without the fields it needs, or with any other field (e.g.
  ``{snapnr}``), raises a ``ValueError`` when the simulation is made. If a path is not given then
  the default from the suite is assumed.


Alternatively to use **the same simulation, but a different set of snapshots, SOAP catalogues or output list** and
:meth:`Simulation.with_paths <swiftlet.simulation_suites.Simulation.with_paths>` makes a copy of a simulation you
already have, with another directory or other paths:

.. code-block:: python

   sim = Simulation.from_label("L1000N1800", "HYDRO_FIDUCIAL")
   local = sim.with_paths(directory="/data/me/hydro", soap_format="SOAP/halo_properties_{snap_nr:04d}.hdf5")


If **every simulation in a suite has new paths**, make a copy of the suite with those paths, and pass it as
``simulation_suite_name``:

.. code-block:: python

  from swiftlet import Simulation
  from swiftlet.simulation_suites import FLAMINGO

  # SOAP catalogues in SOAP/ instead of SOAP-HBT/
  my_flamingo = FLAMINGO.with_paths(soap_format="SOAP/halo_properties_{snap_nr:04d}.hdf5")
  sim = Simulation.from_label("L1000N1800", "HYDRO_FIDUCIAL", simulation_suite_name=my_flamingo)

:meth:`SimulationSuite.with_paths` calls :func:`dataclasses.replace` for the three paths, with their fields checked;
``replace`` changes any other field, e.g. ``label_pattern``. The copy is then recognised with the labels of the suite
it was made from.


.. _simulation-directory:

The directory of a simulation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The directory of a simulation is chosen in this order:

#.  the base directory (``base_dir_format``), if given,
    e.g. ``Simulation.from_label(..., base_dir_format="/my/runs/{box_res}/{sim_name}")``
#.  the suite's ``base_dir_env``: the directory holding the simulations
#.  the suite's own ``base_dir_format``: the simulations' directory on COSMA for FLAMINGO and COLIBRE

For simulations copied elsewhere, keeping the ``<box_res>/<sim_name>`` layout:

.. code-block:: bash

    export SWIFTLET_FLAMINGO_DIR=/data/flamingo        # finds /data/flamingo/L1000N1800/HYDRO_FIDUCIAL
    export SWIFTLET_COLIBRE_DIR=/data/colibre

The variable is read when the ``Simulation`` is made by ``Simulation.from_label`` (see
:mod:`swiftlet.simulation_suites`).


New Simulations
----------------

A new simulation from an existing suite
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

To use a simulation of your own with the existing FLAMINGO and COLIBRE suites it needs:

#.  A label pattern that matches it. FLAMINGO's labels are listed one by one
    (``L1000N0900|L1000N1800|L1000N3600|L2800N5040``). COLIBRE matches any zero padded label, e.g. ``L0200N1504``, or
    e.g. ``L200m6``.
#.  An output list in each simulation's directory, as SWIFT writes it.

For a one-off use case, replace the suite as :ref:`above <new-suite>`, adding the label to ``label_pattern``. For long
term use, change the suite's file, see `Changing a suite`_.


New snapshots
^^^^^^^^^^^^^
To add new snapshots or swap out existing snapshots for a given simulation, they must be consistent with the
structure and metadata of the current COLIBRE and FLAMINGO snapshots.
So they must include:

*   the following groups: ``Header``, ``Cosmology``, ``Units``, ``InternalCodeUnits`` and ``PhysicalConstants/CGS``
*   the ``Cells`` metadata (cell centres, counts, offsets and files of each particle type), used to read only the cells
    inside a lightcone.

For haloes, the catalogues must be in the same format as the SOAP catalogues (see
`SOAP <https://github.com/SWIFTSIM/SOAP>`_ documentation), at the suite's (or the simulation's own) ``soap_format``.

The cosmology is read from the :math:`z = 0` snapshot. If that file isn't there, it is read from the lowest redshift
snapshot of the output list that is, found with the simulation's ``snapshot_format`` (its file 0, or its virtual file),
so it works whatever the snapshots are named.


Output lists
------------

The **output list** (``output_list.txt``) of a SWIFT simulation gives the redshift that each snapshot was output at.
There is one output per line, in order of snapshot number, with the redshift in the first column.

For FLAMINGO simulations the top of the file will look like:

.. code-block:: text

  # Redshift
  15.0
  10.38
  9.51


The output lists for COLIBRE have a second column, ``Select Output``. Snapshots and snipshots are numbered together,
and by default we treat snipshots as snapshots because both are used to populate the lightcone the same way (see
:ref:`snipshots` to use only the snapshots):


.. code-block:: text

  # Redshift, Select Output
  30.000000, Snapshot
  25.000000, Snipshot
  22.500000, Snipshot

These output lists can be accessed through a :class:`Simulation` object or directly if you pass the path to the file.

.. skip: next "/path/to/output_list.txt is a placeholder"

.. code-block:: python

    from swiftlet import Simulation, output_redshifts
    from swiftlet.simulation_suites import read_output_list

    sim = Simulation.from_label("L1000N1800", "HYDRO_FIDUCIAL")
    sim.output_list                       # <simulation directory>/output_list.txt
    sim.output_redshifts                  # read once from it, then kept
    output_redshifts(sim)                 # the same
    output_redshifts("/path/to/output_list.txt")   # or from the path of an output list
    read_output_list("/path/to/output_list.txt")   # the same

    sim.output_selection                  # the Select Output values, None without that column (i.e. FLAMINGO)
    sim.snipshots                         # numbers of the snipshots, empty for FLAMINGO


Alternatively a list of scale factors (header ``# Scale Factor``) can also be read. The redshifts must decrease with
snapshot number, with at least two outputs. A simulation without an output list in its directory raises a
``FileNotFoundError`` when its output redshifts are needed and the error points out the path it looked for.

A new output list can be written with :func:`write_output_list("output_list.txt", redshifts) <write_output_list>`.


Output lists with another name
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For simulations from an existing suite (COLIBRE and FLAMINGO) that keep their output list under a name other than
``output_list.txt``, give the suite its path (either relative to a simulation's directory or absolute) as
``output_list``. For example if a new COLIBRE simulation has an output list stored as
``new_sim/settings/redshift_list.txt`` the Simulation can be pointed towards it:

.. skip: next "NEW_SIM is not real"

.. code-block:: python

  from dataclasses import replace
  from swiftlet import Simulation, SnapshotAllSky

  sim = Simulation.from_label("L1000N3600", "NEW_SIM", output_list="new_sim/settings/redshift_list.txt")

  lightcone = SnapshotAllSky(simulation=sim, orientation_lock="cube")
