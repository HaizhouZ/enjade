Known Issues
============

FEM and rod fracture
--------------------

FEM uses fixed connectivity. Connected Cosserat rods retain section storage and collision
geometry bindings. Plastic deformation is supported. Fracture and interlayer damage are unavailable.

MPM particle separation
-----------------------

Particles in a shared velocity field exchange momentum whenever their
grid supports overlap. The method has no permanent crack history.
A closed collision mesh retains its original triangles, even across
a gap. Use particle contacts when the material needs to separate.

Snow and sand share one velocity field. Other named MPM objects have
independent fields. Swept point limits protect particle radii. Implicit
pressure between samples allows finite intrusion and can miss fast tools. Folded lines and sheets can resolve two disjoint contributions
at a node. Unresolved folds and bulk regions within a field can stick.

ST-FLIP Partitioned Coupling Limitation
---------------------------------------

Fluid particles do not constrain the solid Hybrid DAT step directly.
With the default ``coupling_iterations=1``, the solid moves first and
fluid reaction impulses update its velocity after that motion is accepted.
In a sealed chamber this can allow excessive wall displacement within one
step. Increasing ``coupling_iterations`` lets trial reactions influence
the solid prediction within the step. Even with multiple iterations,
tight gaps and simultaneous contacts can leave residual penetration.

G1 high-iteration precision
---------------------------

The 240 Hz G1 free drop at five outer iterations and 80 PCG iterations
can produce a large rebound followed by DAT status 32. With line search
enabled, both the reference build and the optimized build stopped at
frame 1509 in this test. Treat this as a known precision limitation.
The seven-mode LP endpoint policy is locked in the Joint DAT contract.

Concurrent Multi-Process CUDA Graph Fault on NVIDIA R580 Drivers
----------------------------------------------------------------

Symptoms
^^^^^^^^

Running two or more independent EnJade processes concurrently on the same
NVIDIA Ada Lovelace (``sm_89``) GPU under R580 drivers intermittently fails
with ``cudaErrorIllegalAddress`` (error ``700``) and a kernel MMU fault:

.. code-block:: text

   NVRM: Xid (PCI:0000:01:00): 31, pid=<PID>, name=python, channel ..., intr 00000000.
   MMU Fault: ENGINE GRAPHICS GPC<N> GPCCLIENT_GCC faulted @ 0x<ADDR>.
   Fault is of type FAULT_PDE ACCESS_TYPE_VIRT_READ

Root Cause
^^^^^^^^^^

Cross-process forensic inspection of ``/proc/<pid>/maps`` on both RTX 4090
(``580.196.07`` open kernel module) and RTX 4060 Laptop (``580.105.08``
proprietary kernel module) confirmed that this is an NVIDIA driver/hardware
context-switch preemption fault rather than an EnJade out-of-bounds memory
access:

- The faulting virtual address reported by ``GPCCLIENT_GCC`` in the crashing
  process does not belong to that process's virtual address space, and instead
  matches the other independent process's private CUDA UVA mapping.
- The fault reproduces in a standalone 135-line pure CUDA C++ program compiled
  with ``nvcc`` (without EnJade, CuTe DSL, or PyTorch) whenever concurrent
  multi-stream or fork/join CUDA Graphs run across two processes on the same
  GPU.
- Single-process execution (including multi-environment ``batch_execution="concurrent"``)
  and single-stream linear CUDA Graphs without concurrent in-context kernels
  do not trigger the fault.

EnJade Safeguard and Workarounds
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

To prevent silent mid-run crashes, :class:`~enjade.Simulation` acquires a
cross-platform per-GPU process lock (keyed by physical PCI bus ID via
``cudaDeviceGetPCIBusId``) on initialization and rejects a second concurrent
EnJade process targeting the same physical GPU.

Recommended usage:

- **Scale environments in a single process**: increase ``num_envs`` within one
  EnJade process rather than launching multiple EnJade processes on the same
  GPU. Single-process ``batch_execution="concurrent"`` retains full throughput
  and does not trigger cross-process preemption.
- **Assign separate GPUs across processes**: use ``CUDA_VISIBLE_DEVICES`` so
  each EnJade process owns a distinct physical GPU.
- **Override for driver verification**: set ``ENJADE_ALLOW_MULTI_PROCESS=1``
  when testing newer NVIDIA driver branches (e.g. R595+).
