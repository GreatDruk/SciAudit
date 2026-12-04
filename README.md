# SciAudit

SciAudit проверяет, подтверждают ли данные научной статьи конкретное утверждение. На вход подаются утверждение и весь текст статьи в виде блоков. В ответ система даёт вердикт, объясняет его и указывает, на какие абзацы, таблицы или подписи к рисункам опирается.

Мы сравнили ручную разметку, одношаговый ответ LLM и агента, который отдельно ищет фрагменты, проверяет утверждение и перепроверяет свой ответ. В наборе 24 утверждения из четырёх статей. MELON оставили для контрольной оценки.

## Быстрый запуск

Команды выполняются из корня репозитория в Python 3.12. Синтетический пример работает без API.

```bash
python -m pip install -r requirements.txt
python run.py --method agent --split synthetic --backend fake --retrieval bm25 --input data/examples/inputs.jsonl --output outputs/demo/agent_raw.jsonl --log-dir outputs/demo/runs
python run.py --method baseline --split synthetic --backend fake --retrieval bm25 --input data/examples/inputs.jsonl --output outputs/demo/llm_raw.jsonl --log-dir outputs/demo/runs
```

[Запуск на статьях](#основной-прогон) · [Проверка комплекта](#проверка-комплекта) · [Отчёт](reports/report.md)

## Подготовка статей

Три подготовленные статьи входят в репозиторий. D-GARA и её форматированная копия для эксперимента на устойчивость собираются локально. При наличии кэша исходников команду `download` можно пропустить. Если форматированная копия уже есть, используйте её повторно.

```bash
python scripts/prepare_papers.py download --paper d_gara
python scripts/prepare_papers.py build --paper d_gara
python scripts/make_format_variant.py --paper data/papers/d_gara.json --out data/robustness/papers/d_gara.json --seed 0
```

## Основной прогон

Для агента подготовьте [локальный кэш E5](docs/retrieval.md#запуск-и-кэш). Конфигурации используют переменную окружения `MISTRAL_API_KEY`. Команды PowerShell берут настройки из сохранённых прогонов и запускают оба метода на общем наборе.

Для точного повторения с `--frozen-identity` запускайте `run.py` из версии кода, указанной в поле `code_revision` сохранённого `run.json`. Для обоих основных прогонов это коммит `01cb5c74b8bbdb00a1916680589d7af6322e44b7`. Первые две строки блока ниже выполните в текущей копии репозитория, где хранятся манифесты и конфигурации. Затем перейдите в отдельный Git worktree на указанном коммите, подготовьте в нём локальный корпус и выполните команды Python с полученными абсолютными путями. Проверка fingerprint сверяет хеши исходников и отклоняет запуск при их несовпадении.

```powershell
$baselineRun = (Get-ChildItem logs/submission -Directory -Filter 'baseline-*').FullName
$agentRun = (Get-ChildItem logs/submission -Directory -Filter 'agent-*').FullName
python run.py --method baseline --config "$baselineRun/config.json" --frozen-identity "$baselineRun/run.json" --input data/submission/inputs.jsonl --output outputs/llm_raw.jsonl
python run.py --method agent --config "$agentRun/config.json" --frozen-identity "$agentRun/run.json" --input data/submission/inputs.jsonl --output outputs/agent_raw.jsonl
python scripts/validate.py --kind prediction --path outputs/agent_raw.jsonl --inputs data/submission/inputs.jsonl
```

Для отдельного прогона на development или контрольной статье передайте соответствующий набор входов и `--split development` или `--split control`. Для повторного запуска укажите новые пути в `outputs/`. Программа сохраняет ответы, отдельный файл отказов, `run.json` и трассу. При зарегистрированных отказах код завершения равен 1, результаты сохраняются.

## Проверка комплекта

```bash
python scripts/validate.py --kind paper --path data/examples/SYNTH_P01.json
python scripts/validate.py --kind input --path data/submission/inputs.jsonl
python scripts/validate.py --kind prediction --path data/submission/agent_raw.jsonl --inputs data/submission/inputs.jsonl
python scripts/check_submission.py --data-dir data/submission
```

Проверка сверяет сырые ответы и технические отказы с конфигурациями и контрольными суммами прогонов. У baseline 24 валидных ответа, у агента 21 валидный ответ и три технических отказа. Для каждого валидного ответа сохранена человеческая проверка.

Пересчёт вердиктов и evidence по итоговой разметке.

```bash
python scripts/score.py --gold data/submission/final_annotations.jsonl --pred data/submission/llm_raw.jsonl --inputs data/submission/inputs.jsonl --failures data/submission/llm_raw.failures.jsonl
python scripts/score.py --gold data/submission/final_annotations.jsonl --pred data/submission/agent_raw.jsonl --inputs data/submission/inputs.jsonl --failures data/submission/agent_raw.failures.jsonl
```

Полный `pytest` включает проверку реального комплекта. Перед запуском подготовьте локальные D-GARA и её форматированную копию по [инструкции выше](#подготовка-статей).

## Абляции retrieval

Полные отчёты сохранены для [development](outputs/retrieval-development.json) и [MELON](outputs/retrieval-control.json). Для локального повторения используйте [кэш E5](docs/retrieval.md#запуск-и-кэш) и новые имена файлов.

```bash
python scripts/evaluate_retrieval.py --inputs data/submission/inputs.jsonl --gold data/submission/final_annotations.jsonl --cache-dir data/raw/hf/hub --split development --output outputs/retrieval-dev-repeat.json
python scripts/evaluate_retrieval.py --inputs data/submission/inputs.jsonl --gold data/submission/final_annotations.jsonl --cache-dir data/raw/hf/hub --split control --development-report outputs/retrieval-dev-repeat.json --output outputs/retrieval-control-repeat.json
```

## Проверка устойчивости

В [отчёте](reports/report.md#устойчивость-агента) приведены результаты перефразирования claims и нейтрального форматирования статей. Оба прогона используют одну [конфигурацию агента](data/robustness/agent_config.json).

```bash
python run.py --method agent --config data/robustness/agent_config.json --input data/robustness/originals.jsonl --output outputs/robustness-original.jsonl
python run.py --method agent --config data/robustness/agent_config.json --input data/robustness/inputs.jsonl --output outputs/robustness-variant.jsonl
```

Метрики можно пересчитать из сохранённых манифестов и результатов без повторного вызова модели.

```bash
python scripts/robustness_report.py --original-run logs/robustness-original --variant-run logs/robustness-variants --gold data/submission/final_annotations.jsonl --submission-repeat 1 --out outputs/robustness.json
```

## Структура проекта

| Где | Что находится |
| --- | --- |
| [`run.py`](run.py), [`src/`](src/) | Запуск, чтение корпуса, поиск блоков, baseline, агент и валидация |
| [`scripts/`](scripts/), [`tests/`](tests/) | Сборка статей, оценка, проверка комплекта и тесты |
| [`schemas/`](schemas/), [`data/examples/`](data/examples/) | JSON-схемы и синтетические примеры |
| [`data/papers/`](data/papers/) | Статьи, разбитые на блоки с постоянными ID `bid`, и контрольные суммы |
| [`data/submission/`](data/submission/) | Источники и claims, ручная разметка, сырые и исправленные ответы, независимые проверки и итоговая разметка |
| [`data/robustness/`](data/robustness/) | Исходные claims, варианты, подтверждения эквивалентности и результаты |
| [`logs/submission/`](logs/submission/), [`outputs/`](outputs/) | Конфигурации и трассы основных прогонов, каталог для новых запусков |
| [`reports/report.md`](reports/report.md), [`reports/contributions.md`](reports/contributions.md) | Общий отчёт и вклад участников |
| [`docs/data_preparation.md`](docs/data_preparation.md), [`docs/retrieval.md`](docs/retrieval.md) | Подготовка корпуса и настройка поиска |
| [`tests/`](tests/), [`requirements.txt`](requirements.txt) | Тесты и зависимости |

Входы и результаты хранятся в JSONL. Каждая запись в `inputs.jsonl` содержит утверждение и `article_path` с путём к полному тексту статьи. В ответах LLM и агента ссылки на блоки `bid` хранятся в `predicted_eids`, в человеческой разметке - в `supporting_eids`.

## HTML-инструмент разметки

```bash
python scripts/annotate.py
```

Инструмент открывается в браузере по адресу `http://127.0.0.1:8765/`. Слева можно листать оригинальный PDF, справа искать по тексту статьи или по ID блока. PDF берётся из локального кэша, при необходимости его можно открыть вручную. Для выбранного claim можно отметить evidence, записать вердикт и обоснование, сохранить время проверки и скачать JSONL. Доступны режимы ручной разметки, независимого ревью, исправления ответов и согласования итоговой записи.

Для учебного примера запустите `python scripts/annotate.py --inputs data/examples/inputs.jsonl`. Сервер останавливается сочетанием `Ctrl+C`.
