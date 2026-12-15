"""Per-job and per-server views of one simulation run, used by the dashboard."""

from env.simulator import SimulationMetrics


def job_rows(metrics: SimulationMetrics) -> list[dict]:
    """One row per job in the workload, in id order."""
    jobs = sorted(metrics.completed_jobs + metrics.unfinished_jobs, key=lambda job: job.id)
    return [
        {
            "job": job.id,
            "arrival": job.arrival_time,
            "duration": job.duration,
            "CPU": job.cpu_required,
            "RAM": job.memory_required,
            "status": job.status.value,
            "server": job.server_id,
            "start": job.start_time,
            "completion": job.completion_time,
            "wait": job.waiting_time,
        }
        for job in jobs
    ]


def server_summary_rows(metrics: SimulationMetrics) -> list[dict]:
    """Jobs placed on each server and its mean utilisation over the whole run.

    With a capacity log, each row also gives the ticks the server was active.
    """
    jobs = metrics.completed_jobs + metrics.unfinished_jobs
    rows = []
    for server_id in metrics.server_cpu_utilisation:
        row = {
            "server": server_id,
            "jobs placed": sum(job.server_id == server_id for job in jobs),
            "mean CPU %": 100 * metrics.average_server_cpu_utilisation(server_id),
            "mean RAM %": 100 * metrics.average_server_memory_utilisation(server_id),
        }
        if metrics.capacity is not None:
            row["active ticks"] = metrics.capacity.uptime[server_id]
        rows.append(row)
    return rows


def scaling_event_rows(metrics: SimulationMetrics) -> list[dict]:
    """One row per scaling event, oldest first (empty without a capacity log)."""
    if metrics.capacity is None:
        return []
    return [
        {"tick": e.time, "event": e.kind, "server": e.server_id, "detail": e.detail}
        for e in metrics.capacity.events
    ]


def server_rows(metrics: SimulationMetrics, tick: int) -> list[dict]:
    """CPU and RAM reserved on each server during `tick`, and the jobs holding them."""
    jobs = metrics.completed_jobs + metrics.unfinished_jobs
    rows = []
    for server_id, cpu in metrics.server_cpu_utilisation.items():
        running = sorted(
            job.id for job in jobs
            if job.server_id == server_id and job.start_time <= tick
            and (job.completion_time is None or tick < job.completion_time)
        )
        rows.append({
            "server": server_id,
            "CPU %": 100 * cpu[tick],
            "RAM %": 100 * metrics.server_memory_utilisation[server_id][tick],
            "running jobs": ", ".join(map(str, running)),
        })
    return rows
