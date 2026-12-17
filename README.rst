Boids
=====
.. image:: https://img.shields.io/badge/docs-Pages-blue
   :target: https://agueguen-lr.github.io/Boids/
   :alt: Documentation

A 3D Boids simulation in Python.

Project developed during the first year of the Master's degree in Mathématiques et Applications at the University of La Rochelle.

Project guidelines were provided by our teacher, Christophe Saint-Jean, and are available here: `Guidelines <docs/guideline.pdf>`_.

The Boids algorithm was originally designed by Craig W. Reynolds. You can read the original paper here: `Flocks, Herds, and Schools: A Distributed Behavioral Model <https://dl.acm.org/doi/10.1145/37401.37406>`_.

Usage
-----

To run the Boids simulation, you first need to set up a Python environment using either `uv <https://docs.astral.sh/uv/getting-started/installation/>`_ or `pixi <https://pixi.prefix.dev/latest/>`_. Follow the respective installation instructions.

Clone the repository:

.. code-block:: bash

    git clone https://github.com/agueguen-LR/Boids.git

Install the dependencies using your preferred package manager.

Using uv:
~~~~~~~~~

.. code-block:: bash

    uv venv
    uv sync

Using Pixi:
~~~~~~~~~~~

.. code-block:: bash

    pixi init
    pixi install

Launching the application
~~~~~~~~~~~~~~~~~~~~~~~~~

Once the environment is ready, launch the CLI application:

.. code-block:: bash

    boids

The application will display a help message describing the available commands and options.

Documentation
-------------

The project documentation is generated using `Sphinx <https://www.sphinx-doc.org/>`_
with the `Furo <https://pradyunsg.me/furo/>`_ theme.

First, generate the API documentation from the source code:

.. code-block:: bash

   pixi run -e docs sphinx-apidoc --separate -t docs/source/_templates -o docs/source/api src/boids/

For uv:

.. code-block:: bash

   uv run --extra docs sphinx-apidoc --separate -t docs/source/_templates -o docs/source/api src/boids/

Once the API documentation has been generated, build the HTML documentation:

.. code-block:: bash

   pixi run -e docs make -C docs html

Or, using uv:

.. code-block:: bash

   uv run --extra docs make -C docs html

The generated HTML documentation is available at:

.. code-block:: text

   docs/build/html/index.html

Open this file in a browser to browse the documentation.



