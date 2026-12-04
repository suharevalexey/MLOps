"""DAG demonstrating retries after an intentional failure."""

from datetime import datetime, timedelta
from typing import Any

from airflow.decorators import dag, task  # ty: ignore[unresolved-import]
from airflow.operators.python import get_current_context  # ty: ignore[unresolved-import]


@dag(
    dag_id="retry_demo",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    default_args={
        "retries": 2,
        "retry_delay": timedelta(seconds=10),
    },
    tags=["mlops", "retry"],
)
def retry_demo() -> None:
    """Fail on the first attempt and succeed on the retry."""

    @task
    def flaky_task() -> str:
        context: dict[str, Any] = get_current_context()
        attempt = int(context["ti"].try_number)
        print(f"flaky attempt: {attempt}")
        if attempt == 1:
            raise RuntimeError("Intentional failure on the first attempt")
        return f"success on attempt {attempt}"

    @task
    def downstream(value: str) -> None:
        print(f"downstream received: {value}")

    downstream(flaky_task())


retry_demo()
