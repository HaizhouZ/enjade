"""One launch advances multiple physical frames without host iteration or reads."""

from vertex_lab.aot.dispatch import kernel
from vertex_lab.common import runtime as gpu
from vertex_lab.common.launch import arguments_for
from vertex_lab.common.packing import snapshot_storages
from vertex_lab.solver.data import RunRecording


class DeviceRun:
    def __init__(
        self, simulation, *, controller=None, record=0, advance=None, tensors=()
    ):
        if simulation.failed or simulation.time != 0:
            raise ValueError("Prepare device execution before advancing the simulation")
        if getattr(simulation, "device_run", None) is not None:
            raise ValueError("A device run already owns this simulation; reset first")
        if not isinstance(record, int) or not 0 <= record < 2**31 - 1:
            raise ValueError("Record capacity must be a nonnegative int32")
        self.simulation = simulation
        self.advance = simulation._advance if advance is None else advance
        self.tensors = tuple(tensors)
        self.batches = tuple(simulation.runtime_batches)
        self.revisions = tuple(w.material_revision for w in simulation.worlds)
        self.settings = self._settings()
        self.state = gpu.zeros(4, dtype=gpu.int32)
        self.request = gpu.ones(1, dtype=gpu.int32)
        self.controller = (
            controller.bind(simulation, self.state) if controller is not None else None
        )
        self.capacity = record
        self.control = {
            mode: kernel("solver.run_kernels.run_control_program", mode)
            for mode in ("begin", "finish")
        }
        self.latch = kernel("solver.run_kernels.run_latch_program")
        self.records = []
        self.record_calls = []
        if record:
            self._prepare_recording()
        self.stream = gpu.Stream()
        self.graph = gpu.Graph()
        self._capture()
        self.previous_stream = gpu.current_stream()
        simulation.device_run = self

    def _prepare_recording(self):
        recorder = kernel("solver.run_kernels.run_record_program")
        summary = kernel("solver.run_kernels.run_contact_summary_program")
        for world in self.simulation.worlds:
            batch = next(b for b in self.batches if world in b.worlds)
            if batch.size != 1:
                raise ValueError("Device recording requires independent PCG worlds")
            bodies, joints = len(world.model.bodies), len(world.model.joints)
            dimensions = dict(
                frames=self.capacity + 1, n=world.n, bodies=bodies, joints=joints
            )
            record = RunRecording(
                **{
                    name: gpu.empty(
                        tuple(
                            dimensions[x] if x in dimensions else int(x)
                            for x in field.shape.split()
                        ),
                        dtype=field.dtype,
                    )
                    for name, field in RunRecording.schema().items()
                }
            )
            self.records.append(vars(record))
            source = dict(
                Q=world.args[2],
                Pose=world.body_pose if bodies else gpu.empty((0, 7)),
                Control=world.joint_control if joints else gpu.empty((0, 5)),
                JointState=world.joint_state if joints else gpu.empty((0, 3)),
                JointError=world.joint_error if joints else gpu.empty((0, 12)),
                State=self.state,
                initial=0,
            )
            self.record_calls.append(
                (recorder, arguments_for(recorder, record, source)[:-1])
            )
            slots = batch.contact_slots.tensors
            local = batch.compact_local.values
            source = dict(
                I=world.args[0],
                Ids=slots["ids"][0],
                Weights=slots["weights"][0],
                History=slots["state"][0],
                Rows=slots["rows"][0],
                Control=slots["control"][0],
                PlaneState=local["PlaneState"],
                PlaneActive=local["PlaneActive"],
                PlaneTable=local["PlaneTable"],
                State=self.state,
                plane_count=len(world.model.planes),
                initial=0,
            )
            self.record_calls.append(
                (summary, arguments_for(summary, record, source)[:-1])
            )

    def _record(self, initial):
        for program, args in self.record_calls:
            program(*args, initial)

    def _frame(self):
        for batch in self.batches:
            batch.storage["count"][:, 2:].zero_()
        if self.controller is not None:
            self.controller.apply()
        self.advance()
        for batch in self.batches:
            self.latch(batch.storage["count"], self.state)
        self._record(0)

    def _capture(self):
        saved = snapshot_storages(
            self.simulation.capture_tensors() + [self.state, *self.tensors]
        )
        try:
            self._frame()
        finally:
            for target, value in saved:
                target.copy_(value)
        gpu.current_stream().synchronize()
        try:
            with self.graph.capture():
                self._record(1)
                with gpu.conditional("While", self.stream, self._begin) as handle:
                    self._frame()
                    self.control["finish"](
                        self.state, self.request, handle, self.capacity or -1
                    )
        finally:
            for target, value in saved:
                target.copy_(value)

    def _settings(self):
        sim = self.simulation
        return sim.dt, sim.substeps, sim.sweeps, sim.batch_execution

    def _begin(self, handle):
        self.control["begin"](self.state, self.request, handle, self.capacity or -1)

    def _check_current(self):
        if (
            getattr(self.simulation, "device_run", None) is not self
            or tuple(self.simulation.runtime_batches) != self.batches
            or tuple(w.material_revision for w in self.simulation.worlds)
            != self.revisions
            or self._settings() != self.settings
        ):
            raise RuntimeError("Device graph invalidated; reset and capture again")

    def launch(self, steps):
        """Enqueue a run and return immediately; no status or state is read."""
        self._check_current()
        if not isinstance(steps, int) or not 0 < steps < 2**31:
            raise ValueError("Steps must be a positive int32")
        current = gpu.current_stream()
        if current is not self.previous_stream:
            current.wait_stream(self.previous_stream)
        self.request.fill_(steps)
        self.graph.replay()
        self.previous_stream = current
        return self

    def result(self):
        """Explicit synchronization/export boundary after a device run."""
        self._check_current()
        self.previous_stream.synchronize()
        remaining, completed, error, failed_frame = self.state.numpy().tolist()
        self.simulation.time = completed * self.simulation.dt * self.simulation.substeps
        self.simulation.failed = bool(error)
        return dict(
            completed=completed,
            remaining=remaining,
            error=error,
            failed_frame=failed_frame,
        )
