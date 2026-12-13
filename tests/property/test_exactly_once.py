from pathlib import Path
from tempfile import TemporaryDirectory

from hypothesis import given, settings
from hypothesis import strategies as st

from faultline.core.models import (
    AppendChangelog,
    BumpVersion,
    IntendedOperation,
    Outcome,
    ProjectState,
    TaskSpec,
    ToolRequest,
)
from faultline.environment.store import Environment
from faultline.verification.snapshot import read_snapshot
from faultline.verification.verifier import verify

operations = st.one_of(
    st.just(BumpVersion(project="app")),
    st.sampled_from(["a", "b"]).map(lambda e: AppendChangelog(project="app", entry=e)),
)


@settings(max_examples=60, deadline=None, derandomize=True, database=None)
@given(
    plan=st.lists(st.tuples(operations, st.integers(0, 3)), min_size=1, max_size=4), data=st.data()
)
def test_pass_iff_every_operation_happens_exactly_once(
    plan: list[tuple[AppendChangelog | BumpVersion, int]], data: st.DataObject
) -> None:
    spec = TaskSpec(
        task_id="p",
        initial={"app": ProjectState(version=0, changelog=("a",))},
        intended=tuple(
            IntendedOperation(operation_id=f"op{i}", operation=op) for i, (op, _) in enumerate(plan)
        ),
    )
    deliveries = [spec.intended[i] for i, (_, times) in enumerate(plan) for _ in range(times)]
    order = data.draw(st.permutations(deliveries))
    with TemporaryDirectory() as directory:
        env = Environment.create(Path(directory) / "env.db", spec.initial)
        for item in order:
            env.execute(ToolRequest(operation_id=item.operation_id, operation=item.operation))
        outcome = verify(spec, read_snapshot(env.path)).outcome
    assert (outcome is Outcome.PASS) == all(times == 1 for _, times in plan)
