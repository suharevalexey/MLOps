# Лабораторные работы по курсу MLOps

Репозиторий содержит практические задания по настройке рабочего окружения, линтеров, версионированию кода, данных и ML-пайплайнов.

---

## Структура проекта

```text
├── .dvc/                  # Конфигурация и метаданные DVC
├── data/                  # Данные (хранятся в DVC, игнорируются Git)
│   └── raw_data.csv
├── airflow/
│   └── dags/              # ДЗ №15: ETL, retry и schedule DAGs
├── docker/
│   ├── requirements-mlflow.txt
│   └── requirements-serve.txt  # Минимальные зависимости serving-образа
├── examples/
│   └── flask_app/         # ДЗ №8: Flask-приложение и Dockerfile
├── helm/
│   └── mlops-inference/   # Helm-чарт сервиса inference
├── k8s/
│   ├── kind-config.yaml   # Cluster kind с пробросом NodePort 30080
│   ├── hw11/              # namespace, Deployment и Service для ДЗ №11
│   └── hw12/              # ConfigMap, Secret, PVC, quota для ДЗ №12
├── mlruns/                # Artifact Store MLflow (артефакты моделей, игнорируются Git)
├── mlflow.db              # Backend Store MLflow (база SQLite, игнорируется Git)
├── models/                # ONNX-модель и metadata (DVC, игнорируются Git)
├── output/                # Результаты работы пайплайна
│   └── metrics.txt        # Метрики пайплайна
├── src/
│   ├── myproject/         # Исходный код проекта (ДЗ №1)
│   │   ├── __init__.py
│   │   ├── config.py      # Загрузка params.yaml
│   │   ├── container_train.py  # Обучение и ONNX внутри training-контейнера
│   │   ├── data.py        # Загрузка CSV и DataLoader
│   │   ├── evaluate.py    # Оценка на test-выборке
│   │   ├── main.py
│   │   ├── mlflow_utils.py
│   │   ├── models.py
│   │   ├── onnx_export.py  # Экспорт и проверка ONNX
│   │   ├── profile.py     # Профилирование PyTorch Profiler
│   │   ├── registry.py    # MLflow Model Registry и aliases
│   │   ├── serve.py       # FastAPI-инференс по ONNX
│   │   ├── trainer.py
│   │   ├── training.py    # DVC-стадия обучения
│   │   ├── train_autolog.py
│   │   └── train.py
│   ├── generate_data.py   # Скрипт генерации синтетического датасета (ДЗ №3)
│   └── process_data.py    # Скрипт обработки и подсчёта метрик (ДЗ №3)
├── tests/                 # Пирамида тестов (Unit, Property, Smoke, Overfit, E2E)
│   ├── conftest.py
│   ├── test_block.py
│   ├── test_container_train.py
│   ├── test_data_pipeline.py
│   ├── test_dataloader.py
│   ├── test_e2e.py
│   ├── test_model.py
│   ├── test_onnx_export.py
│   ├── test_registry.py
│   ├── test_serve.py
│   ├── test_training_pipeline.py
│   └── test_train.py
├── .dockerignore
├── .env.example
├── .github/
│   └── workflows/ci.yml   # GitHub Actions CI
├── .dvcignore
├── .gitignore
├── .python-version
├── Dockerfile.serve       # Inference-образ (FastAPI + ONNX Runtime)
├── Dockerfile.train       # Training-образ (PyTorch, uv)
├── Dockerfile.mlflow      # MLflow Tracking Server
├── compose.yaml           # MLflow + обучение + inference
├── compose.dev.yaml       # Overlay с autoreload для inference
├── compose.airflow.yaml   # Apache Airflow standalone
├── params.yaml            # Параметры данных, модели, обучения и профилирования
├── dvc.yaml               # Описание стадий пайплайна DVC
├── dvc.lock               # Зафиксированные контрольные суммы артефактов DVC
├── pyproject.toml         # Зависимости uv и настройки Ruff / ty
├── uv.lock                # Точные версии зависимостей Python
└── README.md
```

---

## Быстрый старт

Проект управляется через пакетный менеджер **[uv](https://docs.astral.sh/uv/)**.

```powershell
# Клонирование репозитория
git clone https://github.com/suharevalexey/MLOps.git
cd MLOps

# Установка окружения и зависимостей
uv sync
```

---

## Домашнее задание №1. Настройка линтеров и типизации (uv, Ruff, ty)

В рамках первого задания настроено изолированное окружение через `uv` и подключены инструменты статического анализа кода: **Ruff** (линтер + форматтер) и **ty** (тайпчекер).

### Настройки инструментов (`pyproject.toml`):
* `tool.ruff`: поддержка Python 3.13, ограничение длины строки — 88 символов.
* `tool.ruff.lint.select`: правила `E` (стиль PEP 8), `F` (логические ошибки Pyflakes), `I` (isort — сортировка импортов).
* `tool.ty.environment`: проверка окружения Python 3.13.
* `tool.ty.rules`: строгость `error` для ключевых проверок типов.

### Запуск проверок:
```powershell
# Проверка качества кода линтером
uv run ruff check .

# Проверка форматирования
uv run ruff format --check .

# Статический анализ типов
uv run ty check
```

---

## Домашнее задание №2. Работа с Git

Отработаны базовые практики работы с распределённой системой контроля версий:
* создание feature-веток;
* решение конфликтов слияния (merge conflicts);
* оформление атомарных коммитов согласно conventional commits;
* синхронизация изменений с удаленным репозиторием GitHub.

---

## Домашнее задание №3. Версионирование данных и пайплайн (DVC)

В рамках задания настроена интеграция Data Version Control (DVC) для трекинга артефактов и автоматизации запуска этапов обработки данных.

### 1. Настройка удалённого хранилища (Remote)
Для изолированного хранения артефактов данных настроен локальный remote вне репозитория:
```powershell
# Регистрация локального remote по умолчанию
uv run dvc remote add -d mylocalremote ~/.dvc_local_storage
```

### 2. Пайплайн обработки (`dvc.yaml`)
Пайплайн состоит из двух стадий:

1. **`generate_data`** (генерация данных):
   * **Команда:** `uv run python src/generate_data.py`
   * **Зависимости (`deps`):** `src/generate_data.py`, `src/myproject/config.py`
   * **Параметры:** `data` из `params.yaml` (seed, размер, число признаков)
   * **Выход (`outs`):** `data/raw_data.csv` (файл данных версионируется DVC и автоматически внесён в `.gitignore`).

2. **`process_data`** (обработка и валидация):
   * **Команда:** `uv run python src/process_data.py`
   * **Зависимости (`deps`):** `src/process_data.py`, `src/myproject/config.py`, `data/raw_data.csv`
   * **Параметры:** `data` из `params.yaml`
   * **Выходы (`outs`):** `data/train.csv`, `data/val.csv`, `data/test.csv`
   * **Метрики (`metrics`):** `output/metrics.txt` (число строк в каждом split).

### 3. Воспроизведение и синхронизация

```powershell
# Запуск воспроизведения пайплайна
uv run dvc repro

# Просмотр зафиксированных метрик
uv run dvc metrics show

# Отправка данных в хранилище (DVC Remote)
uv run dvc push

# Скачивание данных из хранилища (при переносе на новую машину)
uv run dvc pull
```

---

## Домашнее задание №4. Тестирование ML-пайплайна (TDD, pytest, Hypothesis)

В рамках 3–4 лекций реализована пирамида тестирования машинного обучения по методологии **TDD (Test-Driven Development: Red → Green)**.

### 1. Архитектура пайплайна (`src/myproject/`)
* **`models.py`**: полносвязный блок `LinearBlock` (Linear + ReLU) и классификатор `SimpleClassifier`.
* **`dataset.py`**: воспроизводимый датасет `SyntheticDataset` и утилита сборки батчей `create_dataloader`.
* **`trainer.py`**: класс `Trainer`, инкапсулирующий шаги forward/backward/step, поддержку сухого прогона (`fast_dev_run`), smoke-проверку градиентов и переобучение одного батча (`overfit_batch`).

### 2. Структура тестов и метки (`tests/`)
Зарегистрированы и покрыты следующие категории тестов (`pytest marks`):
* **`@pytest.mark.unit`**: изолированное тестирование компонентов (размерности выходов, расчет метрик, сборка батчей).
* **`@pytest.mark.property`**: property-based тестирование инвариантов формы (shape preservation) при произвольных размерах батча с помощью библиотеки `Hypothesis`.
* **`@pytest.mark.smoke`**:
  * *Dry run*: 1–2 батча без падений цикла оптимизации (`fast_dev_run=True`).
  * *Smoke-тест*: проверка конечности loss, убывания ошибки и обязательного наличия `param.grad is not None` у всех обучаемых параметров.
* **`@pytest.mark.overfit`**: тест сходимости на одном батче до почти нулевого loss ($< 0.05$).
* **`@pytest.mark.e2e`**: сквозное тестирование полного цикла обучения и последующего инференса.

### 3. Запуск проверок
```powershell
# Запуск всех тестов с отчётом о покрытии кода
uv run pytest -v --cov=myproject --cov-report=term-missing

# Запуск тестов по конкретной метке (например, smoke или property)
uv run pytest -m smoke -v
uv run pytest -m property -v
```

---

## Домашнее задание №5. Трекинг экспериментов (MLflow Tracking, PyTorch Autologging)

В рамках практической работы развёрнута система трекинга экспериментов MLflow для логирования параметров, метрик, артефактов и сравнительного анализа моделей.

### 1. Архитектура хранилища MLflow
* **Backend Store**: база данных SQLite (`mlflow.db`) для надёжного хранения метаданных экспериментов, параметров, метрик и тегов.
* **Artifact Store**: локальное хранилище (`./mlruns`) для весов моделей (`model.pt`, формат MLmodel) и сопутствующих файлов.
* **Tracking Server**: локальный сервер с веб-интерфейсом на порту 5000.

### 2. Реализованные пайплайны (`src/myproject/`)
* **`train.py`**: ручной трекинг эксперимента (`pytorch_training`) с логированием:
  * Гиперпараметров (`learning_rate`, `epochs`, `batch_size`, `hidden_dim`, `seed`).
  * Динамики метрик по эпохам (`train_loss` с аргументом `step=epoch` для построения кривых сходимости).
  * Тегов (`model_type`, `framework`, `task`).
  * Артефактов модели (веса `weights/model.pt` и пакет `mlflow.pytorch.log_model`).
* **`train_autolog.py`**: автологирование через PyTorch Lightning (`mlflow.pytorch.autolog`):
  * Модель `LightningClassifier` на базе `SimpleClassifier`.
  * Автоматический сбор параметров оптимизатора, слоёв, метрик по эпохам и сохранение чекпоинтов без ручных вызовов `log_*`.

### 3. Инструкция по запуску

```powershell
# 1. Запуск Tracking Server в фоновом терминале
uv run mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --host 127.0.0.1 --port 5000 --workers 1

# 2. Запуск обучения с ручным трекингом
uv run python src/myproject/train.py

# 3. Запуск обучения с autologging
uv run python src/myproject/train_autolog.py
```

### 4. Анализ в MLflow UI
* Веб-интерфейс доступен по адресу `http://localhost:5000`.
* Проведено сравнение прогонов с разными гиперпараметрами (`learning_rate`) через инструмент **Compare**:
  * Таблица различий гиперпараметров.
  * Совмещённые графики изменения `train_loss` по эпохам.

---

## Домашнее задание №6. DVC Experiments и профилирование PyTorch

В рамках задания DVC-пайплайн расширен стадиями обучения, оценки и профилирования, а эксперименты с гиперпараметрами проводятся через `dvc exp run` с логированием в MLflow.

### 1. Параметры и стадии

Все параметры вынесены в `params.yaml`:
* `data` — seed, число объектов, признаки, размеры split-ов и пути к CSV;
* `model` — число признаков, классов и размер скрытого слоя;
* `train` — learning rate, число эпох, batch size, seed и настройки MLflow;
* `profile` — число warmup/active шагов и режим отладки.

В `dvc.yaml` добавлены стадии:
* **`train`** — обучение по `data/train.csv`, выбор лучшей модели по `val_accuracy`, сохранение `output/model.pt`, метрик и истории обучения;
* **`evaluate`** — проверка сохранённого checkpoint на отложенной `data/test.csv`;
* **`profile`** — профилирование `torch.profiler` с экспортом Chrome trace.

### 2. Логирование в MLflow

Стадия `train` логирует в эксперимент `myproject-dvc`:
* параметры (`learning_rate`, `epochs`, `batch_size`, `hidden_dim`, `seed`, размеры выборок);
* метрики по эпохам (`train_loss`, `val_loss`, `val_accuracy`);
* итоговые метрики лучшей эпохи;
* теги с Git-коммитом и MD5 train/val-файлов;
* checkpoint, метрики, историю и PyTorch-модель.

По умолчанию используется сервер `http://127.0.0.1:5000` (как в ДЗ №5). Если сервер недоступен, обучение продолжается без логирования — это позволяет запускать `dvc repro` без MLflow.

### 3. DVC Experiments

```powershell
# Запуск эксперимента с изменением гиперпараметров
uv run dvc exp run -n exp-lr002-ep30-h16 -S train.lr=0.02 -S train.epochs=30 -S model.hidden_dim=16

# Просмотр и сравнение экспериментов
uv run dvc exp show --no-pager
uv run dvc exp apply exp-lr002-ep30-h16
uv run dvc metrics show
uv run dvc plots show
```

Проведены три эксперимента:

| Эксперимент | lr | epochs | hidden_dim | best_val_accuracy | test_accuracy |
|---|---:|---:|---:|---:|---:|
| `exp-lr0005-ep20-h32` | 0.005 | 20 | 32 | 0.900 | 0.925 |
| `exp-lr002-ep30-h16` | 0.020 | 30 | 16 | **1.000** | **0.975** |
| `exp-lr001-ep15-h64` | 0.010 | 15 | 64 | 0.950 | 0.925 |

Лучшим по validation accuracy выбран `exp-lr002-ep30-h16`, его параметры применены к рабочему workspace. Test-метрика использовалась только для итоговой проверки, не для выбора гиперпараметров.

### 4. Профилирование

Стадия `profile` использует `torch.profiler.profile` с:
* `record_shapes=True` и `profile_memory=True`;
* расписанием `warmup`/`active` шагов;
* экспортом Chrome trace в `output/profile/trace.json` (открывается в Chrome Tracing или Perfetto);
* контролем норм градиентов и флагом `non_finite_gradients`;
* опциональным `torch.autograd.set_detect_anomaly(True)` в debug-режиме;
* замером RSS процесса через `psutil` и сводкой топ CPU-операторов.

Запуск:

```powershell
uv run python -m myproject.profile
uv run python -m myproject.profile --debug --steps 5
```

Сводка профилирования сохраняется в `output/profile/summary.json`. Для лучшей модели получено: `ms_per_active_step ≈ 1.4–2.4` (зависит от запуска), `peak_rss_mb ≈ 282`, `max_gradient_norm ≈ 5.12`, `non_finite_gradients = false`.

### 5. Воспроизведение

```powershell
uv run dvc repro
uv run dvc status
uv run dvc metrics show
```

---

---

## Домашнее задание №7. MLflow Model Registry и ONNX

В рамках задания лучшие модели из MLflow зарегистрированы в Model Registry с версиями и aliases, а выбранная модель экспортирована в ONNX и проверена на численную эквивалентность.

### 1. Регистрация моделей

Скрипт `myproject.registry`:
* берёт завершённые (`FINISHED`) runs эксперимента `myproject-dvc`;
* сортирует их по `best_val_accuracy`, при равенстве — по `best_val_loss`;
* исключает дубли конфигураций (одинаковые гиперпараметры и MD5 train/val);
* регистрирует две лучшие модели под именем `myproject-classifier`;
* назначает aliases: `champion` — лучшей модели, `challenger` — второй;
* проставляет версии теги: `source_run_id`, `git_commit`, `val_accuracy`, `val_loss`, `train_data_md5`, `val_data_md5`, а также описание версии;
* повторный запуск идемпотентен: существующие версии для тех же runs переиспользуются.

```powershell
uv run python -m myproject.registry
```

Результат регистрации:

| Версия | Run | lr / epochs / hidden | val_accuracy | Alias |
|---:|---|---|---:|---|
| 1 | `2f85697d644045a1b2c889808e28fa7f` | 0.02 / 30 / 16 | 1.000 | `champion` |
| 2 | `ae666daedd8240cbae496d3139f30286` | 0.01 / 20 / 32 | 0.975 | `challenger` |

### 2. Экспорт в ONNX

`myproject.onnx_export` умеет экспортировать модель двумя способами:
* из локального checkpoint (`output/model.pt`) — стадия DVC `export`;
* из MLflow Model Registry по alias, например `models:/myproject-classifier@champion`.

Экспорт выполняется с динамической размерностью batch, opset 18. После экспорта:
* модель проверяется `onnx.checker.check_model`;
* выходы PyTorch и ONNX Runtime сравниваются на батчах 1, 4 и 32;
* в `models/metadata.json` записываются признаки, классы, размеры входов/выходов, лучшая эпоха и метрики;
* в `output/export_metrics.json` — `max_abs_diff`, размер файла и параметры проверки.

```powershell
uv run dvc repro export
uv run python -m myproject.onnx_export --model-uri "models:/myproject-classifier@champion"
uv run netron models/model.onnx
```

Для выбранной модели получено: `input` — `[batch_size, 2]`, `logits` — `[batch_size, 2]`, `max_abs_diff = 9.5367431640625e-07`, размер ONNX — 900 байт. Проверка экспорта непосредственно из Registry по alias `champion` дала тот же результат.

### 3. Воспроизведение

```powershell
uv run dvc repro export
uv run python -m myproject.registry
uv run dvc metrics show
```

---

## Домашнее задание №8. Docker: базовые практики

В рамках задания создано минимальное Flask-приложение и собран Docker-образ с соблюдением базовых практик контейнеризации.

### 1. Приложение

Пример находится в `examples/flask_app/`. Эндпоинты:
* `GET /` — приветствие и имя контейнера;
* `GET /health` — healthcheck;
* `POST /echo` — возвращает переданный JSON;
* `POST /write` и `GET /read` — запись и чтение файла в `/data` для проверки volume.

### 2. Dockerfile

* базовый образ `python:3.12.16-slim` с зафиксированной версией;
* зависимости ставятся из `requirements.txt` (`flask==3.1.3`);
* приложение запускается от непривилегированного пользователя `app`;
* есть `.dockerignore` и `HEALTHCHECK`;
* `EXPOSE 8000`, запуск через `CMD ["python", "app.py"]`.

### 3. Сборка и запуск

```powershell
docker build -t myproject-flask:local examples/flask_app
docker run --rm -p 8000:8000 --name flask-demo myproject-flask:local

Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/echo -Method Post `
    -ContentType application/json -Body '{"message":"hello"}'
```

Проверка логов, входа в контейнер и очистки:

```powershell
docker logs flask-demo
docker exec -it flask-demo sh
docker rm -f flask-demo
docker system prune
```

### 4. Тома

Именованный volume:

```powershell
docker volume create flask-data
docker run --rm -p 8000:8000 -v flask-data:/data --name flask-demo myproject-flask:local
Invoke-RestMethod http://127.0.0.1:8000/write -Method Post `
    -ContentType application/json -Body '{"message":"persisted"}'
docker rm -f flask-demo
docker run --rm -p 8000:8000 -v flask-data:/data --name flask-demo myproject-flask:local
Invoke-RestMethod http://127.0.0.1:8000/read
```

Bind mount исходников для разработки:

```powershell
docker run --rm -p 8000:8000 `
    -v "${PWD}/examples/flask_app:/app" `
    myproject-flask:local
```

Проверено: образ собирается, `/health` возвращает `200`, приложение работает от пользователя `app` (`uid=999`), а запись в `/data` сохраняется после пересоздания контейнера с тем же именованным volume.

---

## Домашнее задание №9. Docker Compose

### 1. Сервисы

`compose.yaml` поднимает три сервиса:

* **`mlflow`** — собирается из `Dockerfile.mlflow`, использует SQLite в volume `/mlflow/mlflow.db`, хранит артефакты в `/mlflow/artifacts` через `--serve-artifacts`, UI доступен на `http://localhost:5001`;
* **`train`** — собирается из `Dockerfile.train`, ждёт `mlflow` в состоянии `healthy`, логирует обучение в `http://mlflow:5000` в эксперимент `myproject-compose` и сохраняет модель в volume `models`;
* **`inference`** — собирается из `Dockerfile.serve`, стартует только после успешного завершения `train` (`service_completed_successfully`), читает модель из `models` в режиме read-only и публикует API на порту `8000`.

Именованные volumes: `models` (модель и metadata) и `mlflow-data` (SQLite и артефакты MLflow).

### 2. Запуск

```powershell
docker compose build
docker compose up -d
docker compose ps -a
docker compose logs train

Invoke-RestMethod http://127.0.0.1:8000/health
$body = @{features=@(0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8)} | ConvertTo-Json -Compress
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post `
    -ContentType 'application/json' -Body $body
```

MLflow UI доступен на `http://localhost:5001`. В эксперименте `myproject-compose` появляется run с метриками обучения и артефактами `onnx`, `metadata`, `metrics`.

Проверено: `mlflow` — healthy, `train` завершился с кодом `0`, `inference` — healthy; `/health` возвращает `200`, `/predict` возвращает класс и вероятности. Остановка без удаления данных:

```powershell
docker compose down
```

Удаление volumes: `docker compose down -v`.

### 3. Dev-overlay с autoreload

```powershell
docker compose -f compose.yaml -f compose.dev.yaml up -d --no-deps inference
```

Overlay монтирует `src/myproject/serve.py` в контейнер и запускает Uvicorn с `--reload` (используется `watchfiles`). После изменения `serve.py` сервис перезапускает приложение без пересборки образа.

### 4. API-ключ через `.env`

```powershell
Copy-Item .env.example .env
# отредактируйте API_KEY в .env
docker compose up -d
```

Файл `.env` добавлен в `.gitignore`. При заданном `API_KEY` запрос к `/predict` без заголовка `X-API-Key` возвращает `401`, с корректным ключом — `200`.

---

## Домашнее задание №10. Docker для ML: training/serving и GPU

В рамках задания собраны два образа: training-контейнер обучает модель и сохраняет ONNX в volume, а serving-контейнер отдаёт HTTP-инференс без PyTorch.

### 1. Training-контейнер

`Dockerfile.train`:
* базовый образ `python:3.13.1-slim`;
* установка зависимостей через `uv sync --locked --no-dev`;
* запуск от пользователя `app`;
* результат записывается в `/models`.

`myproject.container_train`:
* генерирует синтетический датасет и делит его на train/val;
* обучает `SimpleClassifier`, сохраняя лучшую модель по validation accuracy;
* экспортирует ONNX и проверяет совпадение с PyTorch через ONNX Runtime;
* пишет `model.onnx`, `model.pt`, `metadata.json` и `metrics.json`;
* при заданном `MLFLOW_TRACKING_URI` логирует run в MLflow (иначе работает без MLflow).

```powershell
docker build -f Dockerfile.train -t myproject-train:local .
docker volume create myproject-models
docker run --rm -v myproject-models:/models myproject-train:local
```

Результат запуска: `val_accuracy = 0.9875`, `val_loss = 0.05794`, `max_abs_diff = 1.9e-06`, размер ONNX — 1990 байт.

### 2. Serving-контейнер

`Dockerfile.serve`:
* базовый образ `python:3.12.16-slim`;
* минимальные зависимости из `docker/requirements-serve.txt`: FastAPI, Uvicorn, ONNX Runtime, NumPy;
* PyTorch и MLflow в образ не попадают;
* модель монтируется из volume, а не копируется в образ;
* запуск от пользователя `app`.

```powershell
docker build -f Dockerfile.serve -t myproject-serve:local .
docker run -d --rm -p 8000:8000 -v myproject-models:/models:ro --name myproject-serve myproject-serve:local
```

Эндпоинты:
* `GET /health` — статус, путь к модели, версия и ожидаемое число признаков;
* `POST /predict` — JSON `{"features": [...]}`, возвращает класс и вероятности.

```powershell
$body = @{features=@(0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8)} | ConvertTo-Json -Compress
Invoke-WebRequest http://127.0.0.1:8000/health -UseBasicParsing
Invoke-WebRequest http://127.0.0.1:8000/predict -Method Post `
    -ContentType 'application/json' -Body $body -UseBasicParsing
```

Проверено: `/health` возвращает `200`, `/predict` возвращает класс и вероятности, `torch` в serving-образе отсутствует. При `API_KEY=secret` запрос без заголовка `X-API-Key` получает `401`, с корректным заголовком — `200`. Заголовок `X-Model-Version` берётся из `MODEL_VERSION` или `metadata.json`.

### 3. GPU

Linux-сборка PyTorch в образе поддерживает CUDA. Проверка:

```powershell
docker run --rm --gpus all --entrypoint python myproject-train:local `
    -c "import torch; print(torch.cuda.is_available())"
```

В контейнере определяется `NVIDIA GeForce RTX 3060 Laptop GPU`. Обучение на GPU:

```powershell
docker run --rm --gpus all -v myproject-models:/models myproject-train:local `
    python -m myproject.container_train --output-dir /models `
    --device cuda --no-mlflow
```

### 4. Volume и обновление модели

Модель хранится в именованном volume `myproject-models`, поэтому обновление модели не требует пересборки serving-образа: достаточно перезапустить training-контейнер и пересоздать serving-контейнер (или перезапустить Deployment в Kubernetes).

---

## Домашнее задание №11. Kubernetes в kind

### 1. Образы v1 и v2

`Dockerfile.serve` поддерживает build-аргумент `MODEL_DIR`: по умолчанию копируется пустой каталог `docker/no-model`, а для Kubernetes собираются образы с конкретной версией модели.

```powershell
uv run python -m myproject.container_train --output-dir models/v1 `
    --epochs 5 --hidden-dim 16 --model-version v1 --no-mlflow
uv run python -m myproject.container_train --output-dir models/v2 `
    --epochs 10 --hidden-dim 32 --seed 7 --model-version v2 --no-mlflow

docker build -f Dockerfile.serve --build-arg MODEL_DIR=models/v1 -t mlops-inference:v1 .
docker build -f Dockerfile.serve --build-arg MODEL_DIR=models/v2 -t mlops-inference:v2 .
```

### 2. Кластер kind и манифесты

```powershell
kind create cluster --name mlops-lab --config k8s/kind-config.yaml
kind load docker-image mlops-inference:v1 mlops-inference:v2 --name mlops-lab

kubectl apply -f k8s/hw11/namespace.yaml
kubectl apply -f k8s/hw11/deployment.yaml -f k8s/hw11/service.yaml
kubectl -n mlops-hw11 rollout status deployment/classifier
```

`k8s/hw11/deployment.yaml` создаёт 3 реплики с readiness/liveness-пробами, rolling-стратегией `maxUnavailable: 0` и `maxSurge: 1`. `runAsNonRoot` дополнен числовыми `runAsUser: 999` и `runAsGroup: 999`, потому что в образе пользователь задан именем `app`, а Kubernetes не может проверить нечислового пользователя при `runAsNonRoot`.

`k8s/hw11/service.yaml` публикует сервис через NodePort `30080`; в `k8s/kind-config.yaml` этот порт проброшен с контейнера kind на хост.

### 3. Проверка и обновление

```powershell
Invoke-WebRequest http://127.0.0.1:30080/health -UseBasicParsing
$body = @{features=@(0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8)} | ConvertTo-Json -Compress
Invoke-WebRequest http://127.0.0.1:30080/predict -Method Post `
    -ContentType 'application/json' -Body $body -UseBasicParsing

kubectl -n mlops-hw11 set image deployment/classifier classifier=mlops-inference:v2
kubectl -n mlops-hw11 rollout status deployment/classifier
kubectl -n mlops-hw11 rollout undo deployment/classifier
kubectl -n mlops-hw11 rollout history deployment/classifier
```

Проверено: до обновления заголовок `X-Model-Version` равен `v1`, после `set image` — `v2`, после `rollout undo` — снова `v1`. Масштабирование `kubectl scale deployment/classifier --replicas=5` создаёт 5 Pod, удаление Pod приводит к автоматическому созданию нового.

Очистка локального кластера:

```powershell
kind delete cluster --name mlops-lab
```

---

## Домашнее задание №12. Kubernetes: ConfigMap, Secret, PVC и квоты

### 1. Ресурсы

В `k8s/hw12/` добавлены:
* `namespace.yaml` — namespace `mlops-hw12`;
* `configmap.yaml` — `MODEL_PATH`, `MODEL_METADATA_PATH`, `MODEL_VERSION`;
* `secret.yaml` — `API_KEY` (учебное значение `change-me`);
* `pvc.yaml` — PVC `classifier-models`, 1Gi, `ReadWriteOnce`, StorageClass `standard`;
* `deployment.yaml` — 2 реплики, initContainer `seed-model` копирует `model.onnx` и `metadata.json` из образа `mlops-inference:v2` в PVC (только если файлов ещё нет), основной контейнер `mlops-inference:base` читает PVC только для чтения, получает настройки из ConfigMap и ключ из Secret;
* `service.yaml` — ClusterIP;
* `quota.yaml` — ResourceQuota (`pods: 3`, лимиты CPU/памяти, PVC) и LimitRange.

### 2. Запуск

```powershell
docker build -f Dockerfile.serve --build-arg MODEL_DIR=docker/no-model -t mlops-inference:base .
kind load docker-image mlops-inference:base --name mlops-lab

kubectl apply -f k8s/hw12/namespace.yaml
kubectl apply -f k8s/hw12/configmap.yaml -f k8s/hw12/secret.yaml `
    -f k8s/hw12/pvc.yaml -f k8s/hw12/quota.yaml
kubectl apply -f k8s/hw12/deployment.yaml -f k8s/hw12/service.yaml
kubectl -n mlops-hw12 rollout status deployment/classifier
kubectl -n mlops-hw12 get pods,pvc,svc,quota,limitrange
```

Для проверки API используется port-forward:

```powershell
kubectl -n mlops-hw12 port-forward svc/classifier 18082:80

Invoke-WebRequest http://127.0.0.1:18082/health -UseBasicParsing
$body = @{features=@(0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8)} | ConvertTo-Json -Compress
Invoke-WebRequest http://127.0.0.1:18082/predict -Method Post `
    -ContentType 'application/json' -Body $body -UseBasicParsing
```

### 3. Результаты проверки

* PVC перешёл в `Bound`, initContainer скопировал модель;
* `/health` возвращает `model_version = v2-config`, заголовок `X-Model-Version` также равен `v2-config`;
* `/predict` без `X-API-Key` возвращает `401`, с ключом `change-me` — `200`;
* после удаления Pod и создания нового SHA-256 `/models/model.onnx` не меняется: `c0fd12c8a513d40d6df2be22952696b89618a3f661c43dbfdceacb5759bd6407`;
* изменение ConfigMap (`MODEL_VERSION=v2-config-updated`) и `kubectl rollout restart deployment/classifier` меняют `X-Model-Version` на `v2-config-updated`; без рестарта новое значение не подхватывается;
* при `kubectl scale deployment/classifier --replicas=4` создаётся только 3 Pod, а ReplicaSet получает событие `FailedCreate: exceeded quota: classifier-quota, requested: pods=1, used: pods=3, limited: pods=3`.

### 4. Безопасность и хранение

Secret в учебном манифесте содержит фиктивное значение. В production секреты следует хранить во внешнем хранилище (Vault, SOPS/kubeseal), а не в Git. `Secret` в Kubernetes по умолчанию кодирует значение в Base64, но не шифрует. PVC использует `reclaimPolicy: Delete`, поэтому удаление PVC удаляет и данные.

---

## Домашнее задание №13. CI/CD в GitHub Actions

### 1. Workflow

Файл `.github/workflows/ci.yml` запускается при `push` и `pull_request` в `master`/`develop`, а также вручную через `workflow_dispatch`.

Джобы:
* **`quality-and-tests`** — `uv sync --locked --group dev`, затем:
  * `ruff check .`;
  * `ruff format --check .`;
  * `ty check`;
  * `pytest --cov=myproject --cov-report=term --cov-report=xml` с загрузкой `coverage.xml` как artifact;
* **`docker`** — после успешных тестов проверяет `docker compose config` и `docker compose -f compose.airflow.yaml config`, собирает serving-образ `Dockerfile.serve` и Flask-пример `examples/flask_app`.
* **`helm`** — устанавливает Helm, выполняет `helm lint` и `helm template` для чарта `helm/mlops-inference` с `test-values.yaml`.

В workflow задан `UV_NO_CACHE=1`, чтобы не занимать диск раннера большим кэшем зависимостей. Матрица содержит Python 3.13: PyTorch 2.15.0 не публикует wheels для Python 3.14, поэтому в `pyproject.toml` проект ограничен `requires-python = ">=3.13,<3.14"`.

Образ `Dockerfile.train` в CI не собирается: Linux-сборка PyTorch содержит CUDA-библиотеки и весит около 13 ГБ; она проверяется локально, а не на GitHub-hosted runner.

### 2. Локальная проверка

```powershell
uv sync --locked --group dev
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run pytest --cov=myproject --cov-report=term-missing
```

В ходе подготовки CI исправлены старые замечания Ruff/ty: очищен `src/myproject/main.py`, параметр `SyntheticDataset.__getitem__` переименован в соответствии с интерфейсом `Dataset`, а тесты явно сужают тип результата `Trainer.fit`. Локально все проверки проходят, тестовый набор — 21 тест.

---

## Домашнее задание №14. Helm

### 1. Структура чарта

Чарт находится в `helm/mlops-inference/`:
* `Chart.yaml` — метаданные чарта;
* `values.yaml` — параметры образа, модели, PVC, Service, ресурсов и API-ключа;
* `test-values.yaml` — пример переопределения для тестового окружения;
* `templates/deployment.yaml` — Deployment с initContainer `seed-model`, PVC в режиме read-only, ConfigMap и Secret;
* `templates/service.yaml`, `configmap.yaml`, `secret.yaml`, `pvc.yaml`;
* `templates/_helpers.tpl` и `NOTES.txt`.

В `values.yaml` заданы:
* `replicaCount`, основной образ `mlops-inference:base` и образ модели `mlops-inference:v2`;
* путь к модели, версия модели, размер PVC и StorageClass;
* `apiKey` и опциональный `existingSecret`;
* параметры Service, ресурсы основного и init-контейнера.

Deployment содержит checksum-аннотации `checksum/config` и `checksum/secret`: при изменении ConfigMap или Secret меняется pod template, и Helm/Deployment перезапускает Pod с новыми переменными окружения. Это важно, потому что `envFrom` не обновляет уже запущенный контейнер.

### 2. Lint и рендер

```powershell
helm lint helm/mlops-inference
helm lint helm/mlops-inference -f helm/mlops-inference/test-values.yaml
helm template mlops-demo helm/mlops-inference -f helm/mlops-inference/test-values.yaml
```

`helm lint` проходит без ошибок (единственное информационное замечание — отсутствие иконки).

### 3. Установка, обновление и rollback

```powershell
helm upgrade --install mlops-demo helm/mlops-inference `
    -n mlops-helm --create-namespace

kubectl -n mlops-helm rollout status deployment/mlops-demo-mlops-inference
kubectl -n mlops-helm port-forward svc/mlops-demo-mlops-inference 18080:80
Invoke-WebRequest http://127.0.0.1:18080/health -UseBasicParsing

# Переопределение values из test-values.yaml
helm upgrade mlops-demo helm/mlops-inference -n mlops-helm `
    -f helm/mlops-inference/test-values.yaml

# Изменение количества реплик через --set
helm upgrade mlops-demo helm/mlops-inference -n mlops-helm `
    -f helm/mlops-inference/test-values.yaml --set replicaCount=3

helm history mlops-demo -n mlops-helm
helm rollback mlops-demo -n mlops-helm
```

Проверено:
* установка по умолчанию создаёт 2 реплики, ConfigMap с `MODEL_VERSION=helm-v2` и Secret с ключом `change-me`;
* после `helm upgrade -f test-values.yaml` остаётся 1 реплика, `X-Model-Version` меняется на `helm-test`, старый ключ получает `401`, новый `test-key` — `200`;
* `--set replicaCount=3` создаёт 3 Pod;
* `helm rollback` возвращает предыдущую ревизию (в истории видны ревизии 1–5, последняя — `Rollback to 3`).

Для production можно передать `existingSecret` и не создавать Secret из values; для безопасного деплоя уместны флаги `--atomic` и `--cleanup-on-fail`.

### 4. Helm в CI

В `.github/workflows/ci.yml` добавлена джоба `helm`: она устанавливает Helm, выполняет `helm lint` (в том числе с `test-values.yaml`) и `helm template` с проверкой непустого результата.

---

## Домашнее задание №15. Apache Airflow

### 1. Поднятие Airflow

`compose.airflow.yaml` запускает один standalone-контейнер `apache/airflow:2.11.0` с портом `8080` и volume `airflow-data`. Перед запуском `airflow standalone` контейнер:
* выполняет `airflow db migrate`;
* создаёт администратора из переменных `AIRFLOW_ADMIN_USERNAME`, `AIRFLOW_ADMIN_PASSWORD`, `AIRFLOW_ADMIN_EMAIL` (по умолчанию `admin` / `admin` / `admin@example.com`);
* при повторном запуске сбрасывает пароль администратора;
* включает basic-auth для REST API (`AIRFLOW__API__AUTH_BACKENDS`).

```powershell
docker compose -f compose.airflow.yaml up -d
docker compose -f compose.airflow.yaml logs airflow
```

UI доступен на `http://localhost:8080`, логин по умолчанию — `admin` / `admin`. Пароль следует изменить через `.env` (файл игнорируется Git).

### 2. DAGs

В `airflow/dags/`:
* **`etl_demo.py`** — TaskFlow-пайплайн `extract → transform → load`, передача данных через XCom, чтение Variable `mlops_result_prefix` (с default `result`);
* **`retry_demo.py`** — задача `flaky_task` намеренно падает на первой попытке (`try_number == 1`), после чего scheduler делает retry с задержкой 10 секунд; downstream-задача получает результат только после успеха;
* **`schedule_demo.py`** — ежедневный DAG с `catchup=True` и `max_active_runs=1`, демонстрирующий backfill и использование логической даты `ds`.

### 3. Проверка

```powershell
docker compose -f compose.airflow.yaml exec airflow airflow dags list
docker compose -f compose.airflow.yaml exec airflow airflow dags list-import-errors
docker compose -f compose.airflow.yaml exec airflow airflow dags unpause retry_demo
docker compose -f compose.airflow.yaml exec airflow airflow dags trigger retry_demo
docker compose -f compose.airflow.yaml exec airflow airflow dags list-runs -d retry_demo
```

Проверено:
* все три DAG загружаются без import errors;
* `etl_demo` успешно выполняется, а после `airflow variables set mlops_result_prefix test` в логе задачи `load` появляется `test: 55`;
* `retry_demo`: `flaky_task` завершилась со `try_number = 2` и состоянием `success`, downstream-задача тоже успешна;
* после `unpause schedule_demo` scheduler выполнил backfill за `2026-12-14` и `2026-12-15` (оба run успешны);
* `curl.exe -u admin:admin http://127.0.0.1:8080/api/v1/dags` возвращает `200`.

В веб-интерфейсе доступны Graph/Grid/Logs выбранного DAG, а также разделы **Admin → Variables** и **Admin → Connections**. Variable можно создать командой:

```powershell
docker compose -f compose.airflow.yaml exec airflow airflow variables set mlops_result_prefix test
```

Для production Connections/Variables используются для хранения путей, порогов и секретов, а тяжёлые вычисления делегируются Docker/Kubernetes; локальный standalone с SQLite предназначен только для учебной практики. Перед повтором тестов можно очистить состояние командой `docker compose -f compose.airflow.yaml down -v`.
