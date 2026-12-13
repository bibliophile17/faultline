"""One process, one attempt. The operation is read from the database, not from argv."""

import sys
import time
from pathlib import Path

from faultline.environment.executions import ExecutionStore
from faultline.faults.process import Point, ProcessFault, trigger

FENCED_EXIT_CODE = 3


def main(argv: list[str]) -> int:
    path, request_id = Path(argv[0]), argv[1]
    fault = ProcessFault.model_validate_json(argv[2]) if len(argv) > 2 else None
    store = ExecutionStore(path)

    trigger(fault, Point.BEFORE_START)
    delivery_id = store.claim(request_id)
    if delivery_id is None:
        return FENCED_EXIT_CODE
    trigger(fault, Point.AFTER_RECEIVE)
    response = store.commit(request_id, delivery_id, lambda b: trigger(fault, b.value))
    if response is None:
        return FENCED_EXIT_CODE
    trigger(fault, Point.AFTER_COMMIT)
    print(response.model_dump_json(), flush=True)  # the acknowledgement
    # CPU time of this whole process so far, including interpreter start-up.
    print(f"cpu_ns={time.process_time_ns()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
