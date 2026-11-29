# SciAudit Student — шаблон для разметки научных статей

Этот репозиторий сохраняет структуру, JSON-схемы и синтетические примеры учебного шаблона. Реализованы подготовка данных, загрузка статей, валидация, поиск evidence и оценка результатов.

## Задача

Для каждого научного утверждения (`claim`) получить **полный текст статьи** и самостоятельно найти подтверждающие, ограничивающие или опровергающие фрагменты (`evidence`). Затем определить один из вердиктов `warranted`, `overclaimed`, `contradicted`, `insufficient`, обосновать его и сохранить ответ в JSONL.

Сравните независимую ручную разметку, **один вызов обычной LLM** и ваш **многошаговый агент**. Для ответов LLM и агента сохраняйте неизменённую и исправленную человеком версии. Итоговую разметку независимым образом проверяет другой студент. Отдельно исследуйте устойчивость агента при смыслосохраняющих изменениях входа.

## Что заполнять

- `src/paper_loader.py` — загрузка статьи, представленной полным набором текстовых и табличных блоков.
- `src/retrieval.py` — самостоятельный поиск релевантных блоков статьи, **без готового evidence на входе**.
- `src/baseline.py` — один вызов LLM с полной статьёй и `claim`.
- `src/agent.py` — отдельные этапы retrieval → verdict → self-check с сохранением промежуточных результатов.
- `src/validation.py` — контроль формата данных и существования ссылок на блоки `bid`.
- `run.py` — единый CLI-запуск baseline/agent.
- `scripts/validate.py`, `scripts/check_submission.py`, `scripts/score.py` — проверка данных, комплектности и метрик.
- `src/evaluation.py`, `scripts/evaluate_retrieval.py` - метрики оценки и сравнение конфигураций retrieval.
- `scripts/annotate.py` - локальная ручная разметка, ревью и исправления в браузере.
- `requirements.txt` — зависимости ваших реализаций.
- `reports/report.md`, `reports/contributions.md` — исследовательский отчёт и личный вклад участников.
- `tests/` — собственные тесты команды.

Интерфейсы разметки и оценки ниже описывают контракт для следующих этапов.

## Формат данных

- `schemas/paper.schema.json`: статья в JSON с упорядоченными `blocks` и уникальными внутри статьи `bid`.
- `schemas/claim_input.schema.json`: JSONL-вход `instance_id`, `paper_id`, `article_path`, `claim`. Во входе **нет** правильной метки или предварительно найденного evidence.
- `schemas/prediction.schema.json`: результат `verdict`, `confidence`, `predicted_eids`, `issue_tags`, `rationale_short`. **`predicted_eids` содержит `bid` блоков статьи** — это сохранённое для единообразия название поля, не отдельный набор `eid`.
- `schemas/student_annotation.schema.json`: разметка человека, исправления и согласованная версия (`supporting_eids` также содержит `bid`).
- `schemas/review.schema.json`: независимая проверка другим участником.

Формат `.jsonl`: один JSON-объект в одной строке, UTF-8. Все строки, относящиеся к одному утверждению, имеют один `instance_id`. `article_path` указывает на путь от корня проекта. Для реальных статей заполните `data/papers/`, а материалы для сдачи — `data/submission/`. Не копируйте синтетические примеры как реальные результаты.

В `data/examples/` находятся синтетическая статья, пример входа, ручная разметка, ответы моделей, исправления, финальная разметка и иллюстрация проверки устойчивости. В `data/submission/` подготовлены метаданные источников и 24 claims. Файлы разметки и robustness заполняются на следующих этапах.

## Подготовка данных

Используйте Python 3.12. Запускайте команды из корня репозитория.

```bash
python -m pip install -r requirements.txt
python scripts/prepare_papers.py download
python scripts/prepare_papers.py build
```

`download` проверяет и кэширует исходники заданных версий arXiv. `build` работает офлайн, читает LaTeX, привязывает блоки к страницам оригинального PDF и проверяет `data/papers/<paper_id>.json` по схеме преподавателя. Для одной статьи добавьте, например, `--paper d_gara`. Числа, формулы и ограничения извлечения описаны в [документации подготовки данных](docs/data_preparation.md).

После согласования качества используйте `python scripts/prepare_papers.py freeze` и `python scripts/prepare_papers.py check` для фиксации и проверки контрольных сумм. До согласования выполняйте `download` и `build`.

## Загрузка и валидация данных

```bash
python scripts/validate.py --kind paper --path data/papers/particle_transformer.json
python scripts/validate.py --kind input --path data/submission/inputs.jsonl
python scripts/validate.py --kind prediction --path data/examples/agent_raw.jsonl --inputs data/examples/inputs.jsonl
python scripts/validate.py --kind annotation --path data/examples/manual.jsonl --inputs data/examples/inputs.jsonl
python scripts/validate.py --kind review --path data/examples/reviews.jsonl --inputs data/examples/inputs.jsonl
```

Для `prediction`, `annotation` и `review` передавайте соответствующий файл `--inputs`. Проверка охватывает JSON-схему, уникальность идентификаторов и ссылки на блоки конкретной версии статьи. Вердикты `warranted`, `overclaimed` и `contradicted` в predictions и annotations требуют evidence. В review предложенные ссылки проверяются, если они указаны. Пустой JSONL означает ноль записей. Пустые строки внутри JSONL считаются ошибкой.

```python
from pathlib import Path

from src.paper_loader import PaperLoader

root = Path.cwd()  # Use the project root here.
loader = PaperLoader(root)
(example,) = loader.load_inputs(root / "data/examples/inputs.jsonl")
claim, paper = example.claim, example.paper
print(claim.text)
print(paper.get_block("b003").text)
```

`loader.load_paper(article_path)` загружает отдельную статью. `loader.load_paper_for(claim)` дополнительно сверяет `paper_id`. Кэш принадлежит экземпляру загрузчика и различает версии по разрешённому пути. `claim.source_location` хранится отдельно от текста утверждения.

## Поиск evidence

```python
from src.retrieval import RetrievalConfig, Retriever

retriever = Retriever(RetrievalConfig(mode="bm25", metadata_weight=0))
result = retriever.retrieve(example.paper, example.claim.text, top_k=5)
for candidate in result.candidates:
    print(candidate.block.bid, candidate.score)
```

Для dense и hybrid используется локальная модель E5. Настройки, режимы абляции, подготовка офлайн-кэша и запуск тестов описаны в [документации retrieval](docs/retrieval.md).

## Оценка результатов

### Вердикты и evidence

```bash
python scripts/score.py --gold data/examples/final_annotations.jsonl --pred data/examples/agent_raw.jsonl --inputs data/examples/inputs.jsonl
python scripts/score.py --gold data/submission/final_annotations.jsonl --pred data/submission/agent_raw.jsonl
```

`score.py` выводит JSON с числителем, знаменателем и значением каждой метрики. Gold должен содержать независимо проверенные записи `final` со статусом `agreed` или `resolved`. С `--inputs` проверяются ссылки `bid`, добавляется статистика по статьям и перечисляются входы без gold. Для обеих версий обязательно передавать одинаковый набор gold при сравнении методов.

- Accuracy равна числу верных вердиктов, делённому на число gold-записей. Матрица ошибок содержит gold по строкам и исход оценки по столбцам. Для каждого класса `TP` - совпадения на диагонали, `P = TP / число предсказаний класса`, `R = TP / число gold-ответов класса`, `F1 = 2TP / (число предсказаний + число gold-ответов)`. При нулевом знаменателе значение равно 0. Macro-F1 усредняет классы, встречающиеся в gold или predictions.
- Для evidence `TP = |G ∩ P|`, где `G` и `P` - наборы `bid` из gold и prediction. Precision равна `TP / |P|`, recall - `TP / |G|`, F1 - `2TP / (|P| + |G|)`. Micro подставляет суммарные количества, macro усредняет метрики всех gold-записей. Exact set match - доля записей с равными наборами независимо от порядка `bid` и вердикта.
- При двух пустых наборах в полученном ответе evidence precision, recall и F1 равны 1. Если пуст только один набор, все три равны 0. Для полностью пустых объединённых наборов micro равно 1, если каждый gold имеет полученный ответ с пустым evidence, иначе 0.
- Пропуск (`missing`) и явный технический отказ (`technical_failure`) дают ошибку вердикта, нулевые метрики evidence на уровне claim и отсутствие exact match. Они учитываются в accuracy и macro evidence. Для явных отказов передайте `--failures` с JSONL-записями вида `{"instance_id":"demo_01","reason":"timeout"}`. Дубликаты, ID вне gold и одновременное наличие prediction и отказа для одного ID прерывают оценку.

### Retrieval и абляции

До появления проверенной разметки запускайте оценку на синтетических примерах. Для dense и hybrid предварительно подготовьте локальный кэш E5.

```bash
python scripts/evaluate_retrieval.py --inputs data/examples/inputs.jsonl --gold data/examples/final_annotations.jsonl --cache-dir data/raw/hf/hub
```

Команда сравнивает BM25 (`metadata_weight=0`), Dense, Hybrid RRF, Hybrid + Scientific Reranking и Hybrid + Scientific Reranking + Structural Expansion. Запросом служит `claim.text`. Поиск запускается отдельно для каждого `k ∈ {1, 3, 5, 10, 20}`. Позиции и состав результатов expansion могут меняться с `k`.

Для каждого claim с непустым gold и `h` релевантными блоками в выдаче `Precision@k = h/k`, `Recall@k = h/|G|`, `F1@k = 2h/(k+|G|)`. MRR@k - среднее обратных рангов первого попадания, с 0 для выдачи без попаданий. Complete Evidence Recall@k - доля claims, для которых найдены все `bid` из gold. Метрики усредняются по claims. Записи с пустым gold перечисляются отдельно и участвуют в замере времени. Когда gold evidence отсутствует у всех, ranking-метрики имеют значение `null`.

Cold indexing измеряется при первом построении индекса для статьи в каждой конфигурации. Первый dense-индекс включает загрузку модели. Warm retrieval измеряется отдельно по обращению к готовому индексу для каждого `k` и включает обработку запроса, ранжирование и применимые дополнительные этапы. Индексы переиспользуются для одной статьи внутри каждой конфигурации.

Development по умолчанию исключает MELON. Отчёт содержит метрики по статьям и по claims, порядок `bid`, оценки кандидатов и время для каждого cutoff. Отчёт также сохраняет Git-коммит, отпечаток файлов алгоритма, SHA-256 входных файлов и использованных статей, хеш `papers.lock` и ревизию E5. Для отдельной контрольной оценки передайте development-отчёт. Команда сверит алгоритм, конфигурацию и `papers.lock`. Gold и inputs у двух выборок могут различаться.

```bash
python scripts/evaluate_retrieval.py --inputs data/submission/inputs.jsonl --gold data/submission/final_annotations.jsonl --cache-dir data/raw/hf/hub --output outputs/retrieval-development.json
python scripts/evaluate_retrieval.py --inputs data/submission/inputs.jsonl --gold data/submission/final_annotations.jsonl --cache-dir data/raw/hf/hub --split control --development-report outputs/retrieval-development.json
```

### Человеческие исправления

```bash
python scripts/compare_corrections.py --raw data/examples/agent_raw.jsonl --corrected data/examples/agent_corrected.jsonl --inputs data/examples/inputs.jsonl
```

CLI использует `src.evaluation.compare_corrections`. Доля исправленных ответов учитывает изменения вердикта или множества evidence. Изменения rationale показаны отдельно, различия только в пробельных символах игнорируются. Для долей используются пары с общим `instance_id`. Непарные ID перечисляются отдельно. Среднее и медиана `human_minutes` берутся из переданных записей исправлений.

## Локальная разметка в браузере

```bash
python scripts/annotate.py --inputs data/examples/inputs.jsonl
python scripts/annotate.py
```

Первая команда открывает синтетический пример, вторая - рабочий набор. Команда открывает HTML-страницу на `http://127.0.0.1:8765/`. Для рабочего набора подготовьте все JSON статей, включая локальный D-GARA. Панель слева показывает страницы оригинального PDF из локального кэша, а ссылка открывает исходный файл в новой вкладке. Если PDF отсутствует в кэше, можно выбрать локальный файл и открыть его встроенным просмотрщиком браузера.

1. Введите свой `Annotator ID`, выберите статью и claim. Английская формулировка основная, перевод показан ниже. `Source location` открывается вручную.
2. Запустите таймер. Читайте PDF слева, справа ищите по тексту, точному `bid` или фильтрам. Блоки сохраняют порядок статьи. Кнопка страницы на блоке открывает соответствующую страницу PDF.
3. Отметьте evidence, выберите verdict и напишите rationale. Поставьте таймер на паузу, перенесите показание или введите фактические минуты и подтвердите время. Черновик сохраняется автоматически. Кнопка «Завершить» сохраняет проверенную запись для экспорта.
4. Нажмите «Скачать JSONL». При повторном запуске с тем же набором и ID сохраняются черновики и прогресс. Папка `data/.annotation/` локальная. Используйте отдельный ID для каждого участника.

Объединяйте файлы участников в новый файл. Merge проверяет схему, ссылки на блоки и уникальность `instance_id` во всём наборе. Для reviews добавьте `--kind review`. Существующий файл назначения защищён от перезаписи.

```bash
python scripts/annotate.py merge --output outputs/manual.jsonl outputs/student_01-manual.jsonl outputs/student_02-manual.jsonl
```

Для следующих режимов можно указать `--records-dir outputs`, если объединённые файлы лежат там. По умолчанию приложение читает файлы рядом с `inputs.jsonl`.

| Режим | Как работает |
|---|---|
| Ручная разметка | Открывает текст статьи и пустую форму. Поиск буквальный, evidence выбирает человек. |
| Независимое ревью | Читает `manual.jsonl`. Ответ автора открывается после сохранения своего независимого решения. Результат экспортируется в формате `reviews.jsonl`. |
| Исправление LLM или агента | Открывает соответствующий raw-ответ из `llm_raw.jsonl` или `agent_raw.jsonl`. Экспортирует исправленную запись с фактическими изменениями. |
| Согласование final | Автор собирает итог из своей ручной записи и проверенного `reviews.jsonl`. Расхождения требуют согласования с проверяющим. |

## Ожидаемые команды запуска (реализуют студенты)

```bash
python -m pip install -r requirements.txt
python run.py --method baseline --input data/submission/inputs.jsonl --output data/submission/llm_raw.jsonl
python run.py --method agent --input data/submission/inputs.jsonl --output data/submission/agent_raw.jsonl
python scripts/check_submission.py --data-dir data/submission
```

Эти команды **не будут работать до написания соответствующего Python-кода**.

Не коммитьте API-ключи, секреты и полные тексты статей без права на распространение.
