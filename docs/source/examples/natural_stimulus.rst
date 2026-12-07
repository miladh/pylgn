.. _natural_stimulus:

Natural images and movies
=========================

Natural image
-------------

This example shows a photo to a population of ganglion cells for 80 ms, after a 40 ms delay.

.. literalinclude:: ../../../examples/natural_stimulus.py
    :language: python

The response is shown from blue to red, low to high. The image,
``examples/natural_scene.png``, is a "cameraman" photo by Lav Varshney, released as CC0 and
taken from `scikit-image <https://scikit-image.org>`_.

.. figure:: ../../images/natural_scene.gif
      :scale: 160 %
      :align: center

Natural movie
-------------

Give a movie as a GIF:

.. code-block:: python

    stimulus = pylgn.stimulus.create_natural_movie(filename="natural_scene.gif")

Each frame lasts as long as the GIF's frame duration says, or 30 ms if the GIF doesn't give
one. See the
`Pillow documentation <https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html>`_
for details.
