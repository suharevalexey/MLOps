"""ETL demo DAG using the TaskFlow API."""

from datetime import datetime

from airflow.decorators import dag, task  # ty: ignore[unresolved-import]
from airflow.models import Variable  # ty: ignore[unresolved-import]


@dag(
    dag_id="etl_demo",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    tags=["mlops", "etl"],
)
def etl_demo() -> None:
    """Extract numbers, square them and load their sum."""

    @task
    def extract() -> list[int]:
        return [1, 2, 3, 4, 5]

    @task
    def transform(numbers: list[int]) -> list[int]:
        return [number * number for number in numbers]

    @task
    def load(numbers: list[int]) -> int:
        total = sum(numbers)
        prefix = Variable.get("mlops_result_prefix", default_var="result")
        print(f"{prefix}: {total}")
        return total

    load(transform(extract()))


etl_demo()
