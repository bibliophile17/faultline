"""Plan trials: which evaluations run, with which seeds, under which directory names.

A task is one scenario. In `seeded` mode each trial gets a fault schedule drawn from a seed
derived from (base seed, scenario ID, trial), so trial k of a task is the same everywhere.
In repeat mode every trial is the identical scenario (used to sample latency): the
evaluation IDs are then identical, and only the per-trial `key` keeps the runs apart.
"""

import hashlib
from collections.abc import Sequence

from faultline.agents.scenario import MultiScenario
from faultline.core.models import Model
from faultline.evals.scenario import Scenario, random_faults


class TaskSpec(Model):
    single: Scenario | None = None
    multi: MultiScenario | None = None
    probe: str | None = None  # engine self-tests only: "crash", "hang", "garbage", "sleep:<s>"
    probe_id: str = "probe"
    group: str = "probe"
    seeded: bool = False
    fault_rate: float = 0.35

    @property
    def scenario_id(self) -> str:
        if self.single is not None:
            return self.single.scenario_id
        if self.multi is not None:
            return self.multi.scenario_id
        return self.probe_id

    @property
    def task_group(self) -> str:
        if self.single is not None:
            return self.single.group
        if self.multi is not None:
            return self.multi.group
        return self.group


class EvalJob(Model):
    kind: str
    group: str
    scenario_id: str
    trial: int
    seed: int
    key: str
    single: Scenario | None = None
    multi: MultiScenario | None = None
    probe: str | None = None


def derive_seed(base_seed: int, scenario_id: str, trial: int) -> int:
    digest = hashlib.sha256(f"{base_seed}|{scenario_id}|{trial}".encode()).hexdigest()
    return int(digest[:8], 16)


def plan_trials(tasks: Sequence[TaskSpec], trials: int, base_seed: int = 0) -> tuple[EvalJob, ...]:
    """Deterministic job list: sorted by (group, scenario ID), then by trial."""
    if trials < 1:
        raise ValueError("need at least one trial")
    ordered = sorted(tasks, key=lambda t: (t.task_group, t.scenario_id))
    jobs: list[EvalJob] = []
    for task in ordered:
        for trial in range(trials):
            seed = derive_seed(base_seed, task.scenario_id, trial)
            single, multi = task.single, task.multi
            if task.seeded:
                faults = random_faults(seed, 6, task.fault_rate)
                if single is not None:
                    single = single.model_copy(
                        update={"seed": seed, "faults": faults, "expected": None}
                    )
                if multi is not None:
                    multi = multi.model_copy(
                        update={"seed": seed, "faults": faults, "expected": None}
                    )
            kind = "single" if single else "multi" if multi else "probe"
            jobs.append(
                EvalJob(
                    kind=kind,
                    group=task.task_group,
                    scenario_id=task.scenario_id,
                    trial=trial,
                    seed=seed if task.seeded else 0,
                    key=f"{task.scenario_id}.t{trial:03d}",
                    single=single,
                    multi=multi,
                    probe=task.probe,
                )
            )
    keys = [j.key for j in jobs]
    if len(set(keys)) != len(keys):
        raise ValueError("job keys must be unique; scenario IDs must be unique")
    return tuple(jobs)
