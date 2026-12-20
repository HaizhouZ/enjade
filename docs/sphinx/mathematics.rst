Mathematical reference
======================

A time step has two moving configurations. The **trial** is where the
solver evaluates dynamics. The **anchor** is the geometry it can commit.
The distinction matters when contact limits a correction. A small residual
in a linear solve describes the trial system, while the velocity reported
by EnJade comes from the accepted motion.

Start with :doc:`math/runtime` for the full sequence. The chapters below
give the equations and name the functions that implement them. Source
paths are relative to ``src/enjade/``. See :doc:`configuration` for the
corresponding settings.

.. toctree::
   :caption: Dynamics
   :maxdepth: 1

   math/runtime
   math/units
   math/membrane-tangent
   math/affine-body-dynamics
   math/robot-articulation

.. toctree::
   :caption: Contact, solution and acceptance
   :maxdepth: 1

   math/contact-complementarity
   math/fb-physical-force
   math/contact-area
   math/residual-forwarding-experiment
   math/dual-state-dat

.. toctree::
   :caption: Material point method
   :maxdepth: 1

   math/mpm-lite
   math/mpm-fem-contact
   math/mpm-liquid
   math/mpm-sand

.. toctree::
   :caption: Performance
   :maxdepth: 1

   math/solver-cost-model
