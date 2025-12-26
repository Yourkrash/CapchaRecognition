# Captcha Recognizer

## Постановка задачи

Цель проекта — построить модель распознавания текстовых CAPTCHA по изображению.

Зачем это нужно:

- Можно использовать для прохождения капч на сайтах
- Можно использовать как модель для улучшения капч

## Формат входных и выходных данных

### Вход (для инференса)

- изображение `.png` (CAPTCHA)
- модель принимает тензор `float32` формы **[N, C, H, W]**
  - `C=1` (grayscale)
  - `H` фиксированная (задаётся в конфиге препроцессинга)
  - `W` может быть переменной (после ресайза/паддинга)

### Выход

- предсказанная строка (декодированный текст капчи)
- для батчевого CLI-инференса результат сохраняется в `.csv` вида:
  - `image_name,pred_text`

## Метрики

Используются метрики для последовательностей:

- **CTC Loss** — основная функция потерь при обучении.
- **CER (Character Error Rate)** — доля ошибок на уровне символов (чем меньше — тем
  лучше).
- **Accuracy (Exact Match)** — доля примеров, где строка предсказана полностью верно.

Ожидаемые значения:

- на бейзлайне (CRNN+CTC без сложных аугментаций) обычно реалистично получить **CER <
  0.3–0.5** на простых капчах;
- для “хорошего” результата для такого датасета цель — **CER < 0.2** и рост exact-match
  accuracy.

- Точные значения зависят от сложности капчи (шумы/линии/искажения) и качества
  препроцессинга.

## Валидация и тест

Разделение данных:

- train/val split задаётся в конфиге (`train_ratio`, `seed`) и выполняется
  детерминированно.
- воспроизводимость обеспечивается:
  - фиксированным `seed`,

## Датасеты

- Используется датасет изображений CAPTCHA с разметкой в имени файла:
- {label}.png, где label — строка с текстом капчи.
- Публичный датасет
- ovftank/zing-captcha-dataset (8,822 PNG):
- https://github.com/ovftank/zing-captcha-dataset

Потенциальные проблемы данных:

- переменная ширина изображений;
- артефакты/шум/линии на капче;
- алфавит/регистр/набор символов должен быть согласован (фиксируется в конфиге).

## Моделирование

### Основная модель

- CNN извлекает признаки по изображению,
- признаки интерпретируются как последовательность по ширине,
- RNN/GRU/LSTM моделирует контекст,
- CTC позволяет обучаться без символьного выравнивания.

Логирование обучения:

- метрики (`loss`, `cer`, `accuracy`) логируются в MLflow,
- строятся графики метрик и сохраняются в `plots/`.

## Внедрение

Проект поддерживает несколько уровней “продакшен-подготовки”:

- **CLI-инференс**: запуск на папке изображений и сохранение предсказаний в CSV.
- **ONNX**: экспорт модели для переносимости и ускорения инференса.
- **TensorRT**: конвертация ONNX → TensorRT для ускорения на NVIDIA GPU.
- **Inference Server (Triton)**: поднятие сервера для онлайн-инференса
  (модель-репозиторий генерируется из артефактов).

## Setup

### 1) установите зависимости (Poetry)

```bash
pip install -U pip
pip install poetry
```

Установка зависимостей:

- для разработки + обучения:

```bash
poetry install --with train,dev
```

- для инференса (легковесно, без тренировки):

```bash
poetry install
```

- В репозитории **обязательно** должен быть `poetry.lock`. После первой установки
- выполните `poetry lock` и закоммитьте lock-файл.

### 2) Pre-commit

```bash
poetry run pre-commit install
poetry run pre-commit run -a
```

### 3) MLflow

По условию MLflow доступен на `127.0.0.1:8080`. Запуск локально:

```bash
poetry run bash scripts/run_mlflow.sh
```

---

## Train

Команда обучения сама подтянет данные (DVC stage `get_data`) если `data/raw` пустой.

```bash
poetry run captcha-recognizer train
```

Переопределение гиперпараметров (Hydra overrides):

```bash
poetry run captcha-recognizer train train.max_epochs=20 train.batch_size=128 optim.lr=0.0005
```

Артефакты обучения:

- `artifacts/checkpoints/best.ckpt` (лучший чекпоинт по `val/cer`)
- `artifacts/charset.json` (алфавит)
- `artifacts/preprocessing.json`
- графики в `plots/` (минимум 3 графика: loss/cer/acc) + залогированы в MLflow

---

## Production preparation

### 1) Export to ONNX

```bash
poetry install --with train
poetry run captcha-recognizer export_onnx
```

ONNX будет сохранён в `artifacts/model.onnx`.

### 2) Convert ONNX -> TensorRT

Конвертация сделана как shell-скрипт через официальный TensorRT docker image:

```bash
bash scripts/onnx_to_trt.sh artifacts/model.onnx artifacts/model.plan
```

---

## Infer (local)

Формат входных данных: папка с `*.png`, имя файла = ground truth (можно пустой, если для
real-world).

Положите изображения в `data/infer_samples/` и выполните:

```bash
poetry install
poetry run captcha-recognizer infer
```

Выход: CSV `filename,prediction`.

---

## Inference server (Triton)

Мы поднимаем Triton, который обслуживает ONNX:

1. Подготовьте Triton model repository:

```bash
poetry install --with train
poetry run captcha-recognizer build_triton_repo
```

Создастся `triton_repo/captcha_crnn/...`

2. Запуск Triton (через Docker):

```bash
docker run --rm -p8000:8000 -p8001:8001 -p8002:8002 \
  -v $PWD/triton_repo:/models \
  nvcr.io/nvidia/tritonserver:24.07-py3 \
  tritonserver --model-repository=/models
```

Дальше можно использовать любой Triton client (HTTP/gRPC). Для проверки удобно взять
`tritonclient` в отдельном окружении или воспользоваться curl-эндпоинтами.

---

## Структура репозитория

- `captcha_recognizer/` — python пакет
- `configs/` — Hydra конфиги (данные / препроцессинг / модель / оптимайзер / mlflow /
  serving)
- `dvc.yaml` — stage `get_data` (скачивание датасета)
- `scripts/` — утилиты (download_data, onnx->tensorrt, run_mlflow)
- `plots/` — локальные графики обучения (commit только папку, не png)
