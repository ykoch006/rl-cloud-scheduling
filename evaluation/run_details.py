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
    """Jobs placed on each server and its mean utilisation over the whole run."""
    jobs = metrics.completed_jobs + metrics.unfinished_jobs
    return [
        {
            "server": server_id,
            "jobs placed": sum(job.server_id == server_id for job in jobs),
            "mean CPU %": 100 * metrics.average_server_cpu_utilisation(server_id),
            "mean RAM %": 100 * metrics.average_server_memory_utilisation(server_id),
        }
        for server_id in metrics.server_cpu_utilisation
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
