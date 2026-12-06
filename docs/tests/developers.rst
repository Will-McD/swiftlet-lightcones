Developers
==========


Guidelines
----------

Contributions in any form are encouraged and always welcome. This can be anything from raising issues, giving feedback
on the documentation, adding features or identifying changes to make in the code.

If you would like to contribute please read the
`contribution guidelines <https://github.com/Will-McD/swiftlet-lightcones/blob/main/CONTRIBUTING.md>`_ first and feel
free to use the additional developers tools summarised below.

In short, a contribution must:

*   pass the automated test suite (see :doc:`test_summary`), with new tests for new functionality
*   have Sphinx/reStructuredText docstrings that pass the style checks, and be formatted with ``ruff format`` and pass
    ``ruff check`` (see `Style check`_)
*   be documented, both as docstrings and in ``docs/``
*   where applicable, declare the use of AI-assisted development (the *Declaring AI assistance* section of the contribution guidelines), and be submitted, reviewed and understood by a human

AI coding agents, and those using them, should also follow the
`AGENTS.md <https://github.com/Will-McD/swiftlet-lightcones/blob/main/AGENTS.md>`_ instructions for AI agents.

Set up and maintenance
-----------------------


Below is a list of tools (found in the ``tools/`` directory) used for setting up and maintaining the package:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Tool
     - What it does

   * - ``swiftlet-configure``
     - downloads the FLAMINGO shell redshift files into the environment and exports their paths and
       :envvar:`SWIFTLET_MAX_THREADS` in its activate script (see :doc:`../installation` and
       :doc:`../user_guide/environment_variables`)

   * - ``.pre-commit-config.yaml``
     - the style checks (ruff, codespell, flake8 and pydoclint) and docs build of the repository's GitHub
       workflows, run as pre-commit hooks when committing and pushing (see `Style check`_)

   * - ``tools/make_installed_orientation_tables.py``
     - Python script to generate all default orientation tables (installed with SWIFTLET) and write them to their
       respective YAML files. This script can be edited to build and write new default tables.

   * - ``tools/check_docstring_summaries.py``
     - checks the docstring conventions the other checks have no rules for: the summary line and the ``:type:`` lines.
       Specifically it checks that it is a full sentence ending with a full stop, followed by a blank line and every
       ``:type:``, ``:vartype:`` and ``:rtype:`` line names types the docs can link to

   * - ``venv_scripts/make_venv.sh``, ``venv_scripts/make_cosma_env.sh``
     - make a virtual environment with SWIFTLET and its requirements (see :doc:`../installation`)

   * - ``venv_scripts/shell_redshifts.sh``, ``venv_scripts/healpix_pixel_weights.sh``
     - add the shell redshift files or the HEALPix pixel weights to an environment (see :ref:`additional-data`)


Style check
^^^^^^^^^^^

The style checks are given in pre-commit hooks (``.pre-commit-config.yaml``) which includes: ruff's linter and
formatter, codespell, flake8 docstring checks, a docstring summaries style check
(``tools/check_docstring_summaries.py``), checks of whitespace, line endings, merge conflicts,  TOML and YAML files.

Set up the pre-commit once per clone:

.. code-block:: bash

   pip install pre-commit
   pre-commit install

These style checks are run on every changed file per ``git commit`` and every ``git push`` builds
the docs the same way as the Docs workflow does (``sphinx-build -E -W -n``, so every warning and unresolved link is an
error). The docs build needs SWIFTLET and the docs requirements installed (``pip install -e . -r
docs/requirements.txt``).

The style checks can be run with:

.. code-block:: bash

   pre-commit run --all-files                          # the commit checks
   pre-commit run --all-files --hook-stage pre-push    # the docs build
   pre-commit run --all-files > style.log 2>&1         # the commit checks, with their output in a log file


.. _testing-docs-code-blocks:

Testing the code blocks of the documentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The Python code blocks of the documentation are run as tests with `Sybil <https://sybil.readthedocs.io>`_:

.. code-block:: bash

   python -m pytest docs                              # every page
   python -m pytest docs/user_guide/projections.rst   # one page

The blocks of a page run in order, sharing their names, in a new temporary directory, as a reader would run them. They
read small fake FLAMINGO and COLIBRE simulations (``docs/fake_simulations.py``), with the labels the pages use, and
``hdfstream.open`` reads the same files in place of the hdfstream server (``docs/conftest.py``). The fake simulations
hold particles and haloes at random positions.
Note that this checks to see if the code blocks run and doesn't care about the correctness of their results.

Test coverage
^^^^^^^^^^^^^

The test coverage (which lines of ``swiftlet/`` the tests run) is measured with ``pytest-cov``, part of the ``test``
extra, including the code run by the MPI tests in their ``mpiexec`` processes (``[tool.coverage.run]`` in
``pyproject.toml``). On every pull request the GitHub workflow uploads it to `Codecov <https://about.codecov.io>`_,
which comments on the coverage of the pull request (``codecov.yml``). These codecov checks are purely
informational: they never block a merge, but new code should be run by the tests. To see it locally:

.. code-block:: bash

   python -m pytest --cov=swiftlet tests/                      # the coverage of each module, and the lines not run
   python -m pytest --cov=swiftlet tests/test_sum_maps.py      # of one test file
   python -m pytest --cov=swiftlet --cov-report=html tests/    # line by line, in htmlcov/index.html


Testing how snapshots are read
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The tests check not only what is placed but how files are read: each file is opened once, each cell is read
once, and that there is a cap of 4 concurrent requests for accessing remote data.
The tests of not need to access any simulation data on disk or remotely.
``test_snapshot_lightcone_placement.py`` writes small fake simulation data products (snapshots, SOAP catalogues and
output lists) to a temporary directory for each test session and these helpers in ``tests/`` do the rest:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Helper
     - Use

   * - ``read_counter.py``: ``ReadCounter``
     - records every HDF5 file opened for reading and every dataset read on disk, by any method
       (h5py's reads, and SWIFTLET's one call of ``hdf5stream_reader.read_slices`` for many slices), as the rows read
       along each dataset's first axis. ``rows()``, ``totals()`` and ``format_table()`` report the opens, requests,
       rows read, distinct rows and rows read again, per (file, dataset) or in total. ``ReadCounter.particle_datasets``
       and ``ReadCounter.cell_datasets`` select the particle data or the cell metadata.

   * - ``read_counter.py``: ``FakeRemoteDirectory``
     - a stand-in for an ``hdfstream.RemoteDirectory``: its datasets have ``request_slices``,
       which checks the slices of one request (``check_request_slices``), and every file
       opened, request made and directory listed is logged in its ``log`` (a ``RequestLog``), with each request's start
       and end times. ``max_in_flight`` finds the most in flight at once, to test the :term:`request cap`.

   * - ``lightcone_helpers.py``
     - ``remote_simulation`` makes a fake simulation read through a ``FakeRemoteDirectory``. ``rows_of`` and
       ``assert_same_rows`` compare placed particles whatever their order. ``tile_file_pieces`` lists a shell's
       (snapshot, tile, file) pieces without the file plans, as an independent reference for them.


For example, to test that each row of particles in a file is only read once when building a lightcone:

.. skip: next "only for demonstration purposes, do not run it takes too long"

.. code-block:: python

    from read_counter import ReadCounter

    with ReadCounter() as counter:
        lightcone.place_snapshot_particles_in_shell((0.1, 0.2), ["Coordinates"], "PartType1")
    totals = counter.totals(ReadCounter.particle_datasets)
    assert totals["rows_read_again"] == 0, counter.format_table(ReadCounter.particle_datasets)


Changing the installed orientation tables
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The installed (and default) tables are listed in several places. If you add, remove or change any of these tables please
take care to update where they are mentioned in the documentation:

*   ``swiftlet/snapshot_orientation.py``: ``INSTALLED_ORIENTATION_TABLES`` and, for a new default,
    ``DEFAULT_ORIENTATION_TABLE``
*   ``tools/make_installed_orientation_tables.py``: the table's rows and its entry in ``FINGERPRINTS``, then write the
    YAML files in ``swiftlet/data/orientation_tables`` with the tool, not by hand, and check them with ``--check``
*   ``tests/test_orientation_tables.py``: the tests of what the table promises (e.g. clash-free, or the separation of a
    cell's copies)
*   ``docs/user_guide/orientation_tables.rst``: the table of installed tables and the text about the default
*   ``docs/glossary.rst``: the :term:`orientation table` entry
*   ``docs/user_guide/repeated_objects.rst``, ``docs/user_guide/orientation.rst`` and ``docs/quickstart.rst``: anything
    that names the default or a table
