"""Server representation for the cloud scheduling simulator."""

from dataclasses import dataclass, field
from enum import Enum

from env.job import Job
from env.validation import is_finite_number, is_integer


class ServerState(Enum):
    """Lifecycle state of a server slot: inactive -> starting -> active -> inactive.

    Only active servers accept jobs. Servers are created active, so a cluster
    without autoscaling never leaves this state. Transitions are made by
    env.capacity.CapacityManager.
    """

    INACTIVE = "inactive"
    STARTING = "starting"
    ACTIVE = "active"


@dataclass
class Server:
    """A single machine with fixed CPU and memory capacity.

    A job reserves its CPU and memory for its whole duration: `allocate`
    subtracts from the available resources and `release` gives them back.
    `allocate` refuses any job that does not fit, so the reserved amount can
    never exceed the server's capacity. A server that is not active fits no
    job, whatever its free capacity.
    """

    id: int
    cpu_capacity: float
    memory_capacity: float
    available_cpu: float = field(init=False)
    available_memory: float = field(init=False)
    running_jobs: list[Job] = field(default_factory=list, init=False)
    state: ServerState = field(default=ServerState.ACTIVE, init=False)
    # Ticks left before a starting server becomes active; 0 in any other state.
    startup_remaining: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if not is_integer(self.id):
            raise ValueError(f"Server id must be an integer, got {self.id!r}")
        for capacity in (self.cpu_capacity, self.memory_capacity):
            if not is_finite_number(capacity) or capacity <= 0:
                raise ValueError(f"Server {self.id}: capacities must be finite and > 0")
        self.available_cpu = self.cpu_capacity
        self.available_memory = self.memory_capacity

    def can_fit(self, job: Job) -> bool:
        """Return True if the server is active and has enough free CPU and memory for `job`."""
        return (
            job.cpu_required <= self.available_cpu
            and job.memory_required <= self.available_memory
            and self.state is ServerState.ACTIVE
        )

    def allocate(self, job: Job) -> None:
        """Reserve resources for `job` and add it to the running jobs.

        Raises ValueError if the job does not fit.
        """
        if self.state is not ServerState.ACTIVE:
            raise ValueError(f"Server {self.id} is {self.state.value} and cannot accept jobs")
        if not self.can_fit(job):
            raise ValueError(
                f"Server {self.id} cannot fit job {job.id}: "
                f"needs cpu={job.cpu_required}, memory={job.memory_required}; "
                f"available cpu={self.available_cpu}, memory={self.available_memory}"
            )
        self.running_jobs.append(job)
        self._update_available()

    def release(self, job: Job) -> None:
        """Free the resources held by `job`.

        Raises ValueError if the job is not running on this server.
        """
        if job not in self.running_jobs:
            raise ValueError(f"Job {job.id} is not running on server {self.id}")
        self.running_jobs.remove(job)
        self._update_available()

    def _update_available(self) -> None:
        # Recomputed from the running jobs rather than adding and subtracting
        # each time, so floating-point rounding cannot build up over thousands
        # of placements and an empty server reports exactly its full capacity.
        self.available_cpu = self.cpu_capacity - sum(j.cpu_required for j in self.running_jobs)
        self.available_memory = self.memory_capacity - sum(
            j.memory_required for j in self.running_jobs
        )

    @property
    def is_active(self) -> bool:
        return self.state is ServerState.ACTIVE

    @property
    def is_idle(self) -> bool:
        """True when no job is running here, so the server can be shut down safely."""
        return not self.running_jobs

    def cpu_utilisation(self) -> float:
        """Fraction of CPU capacity currently reserved, between 0 and 1."""
        return (self.cpu_capacity - self.available_cpu) / self.cpu_capacity

    def memory_utilisation(self) -> float:
        """Fraction of memory capacity currently reserved, between 0 and 1."""
        return (self.memory_capacity - self.available_memory) / self.memory_capacity
