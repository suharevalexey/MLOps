"""DAG with daily schedule and catchup."""

from datetime import datetime
from typing import Any

from airflow.decorators import dag, task  # ty: ignore[unresolved-import]
from airflow.operators.python import get_current_context  # ty: ignore[unresolved-import]


@dag(
    dag_id="schedule_demo",
    start_date=datetime(2026, 12, 14),
    schedule="@daily",
    catchup=True,
    max_active_runs=1,
    tags=["mlops", "schedule"],
)
def schedule_demo() -> None:
    """Run idempotent ETL for every scheduled day."""

    @task
    def extract() -> int:
        return 1

    @task
    def transform(value: int) -> int:
        return value + 1

    @task
    def load(value: int) -> None:
        context: dict[str, Any] = get_current_context()
        print(f"ds={context['ds']} value={value}")

    load(transform(extract()))


schedule_demo()
