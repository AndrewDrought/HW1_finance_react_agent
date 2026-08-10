# ReAct-агент для фінансових розрахунків

## 1. Опис проєкту

Проєкт реалізує фінансового ReAct-агента на **LangGraph**, який виконує точні числові розрахунки через окремі tools, а LLM використовується для вибору потрібних інструментів і формування підсумку. Основний провайдер — **Google Gemini API, модель `gemini-3.5-flash-lite`**, підключена через `ChatGoogleGenerativeAI`. Граф побудовано як цикл `agent -> tools -> agent`, після якого окремий `formatter` повертає структуровану Pydantic-відповідь. Додані `max_steps`, загальний `timeout`, детекція повторюваних tool calls та JSON-логування траєкторії.

## 2. Доменна задача

- **Домен:** персональні фінанси / фінансові калькулятори.
- **Що вирішує агент:** складний відсоток, кредитні платежі, план накопичення до цілі та оцінка місячного бюджету.
- **Інструменти:**
  - `calculate_compound_interest` — майбутня вартість одноразової інвестиції;
  - `calculate_loan_payment` — ануїтетний платіж, загальна виплата і переплата;
  - `calculate_savings_goal` — потрібний щомісячний внесок до фінансової цілі;
  - `analyze_monthly_budget` — залишок бюджету, бажані заощадження та доступні змінні витрати.

Кожен tool має окрему Pydantic v2 `BaseModel`, `Field(description=...)`, `field_validator` та докладний docstring для LLM.

## 3. Архітектура

### LangGraph

Граф має такі вузли:

```text
START
  |
  v
agent -- tool_calls? --> tools
  ^                    |
  |____________________|
  |
  +-- no tool calls --> formatter --> END
                        ^
                        |
               safety stop from tools
```

- `agent` — `ChatGoogleGenerativeAI.bind_tools(FINANCE_TOOLS)`;
- `tools` — власний вузол виконання tool calls. Власна реалізація використана замість стандартного `ToolNode`, щоб перехоплювати Pydantic validation errors, логувати кожен виклик та перевіряти loop detection;
- `router` — conditional edge: якщо є `tool_calls`, перехід у `tools`, інакше — у `formatter`; після `tools` нормальний шлях повертається в `agent`, а safety-stop переходить прямо у `formatter`;
- `formatter` — `with_structured_output(..., method="json_schema")`, результат валідовується моделлю `FinalAnswer`.

### Structured output

Фінальна відповідь має схему:

```python
class FinalAnswer(BaseModel):
    answer: str
    confidence: float       # 0..1
    sources: list[str]
    calculations: list[str]
    warnings: list[str]
```

### Safety

За замовчуванням:

- `max_steps = 12` LLM-ітерацій вузла `agent` (саме так `step_count` рахується у шаблоні завдання);
- `timeout = 90 секунд`;
- `LoopDetector(max_repeats=3)` — три однакові tool calls поспіль зупиняють цикл;
- додатково встановлений `recursion_limit` LangGraph;
- загальний timeout реалізовано двома рівнями: `time.monotonic()` усередині вузлів та `asyncio.wait_for()` навколо всього запуску.

## 4. Інструкція запуску

### 4.1. Створити середовище

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### 4.2. Встановити залежності

```bash
pip install -r requirements.txt
```

### 4.3. Додати Gemini API key

1. Скопіювати `.env.example` у `.env`.
2. Замінити `your_key_here` на власний ключ Google AI Studio.

Приклад `.env`:

```env
GOOGLE_API_KEY=AIza_REAL_KEY_HERE
GEMINI_MODEL=gemini-2.5-flash
```

`.env` додано у `.gitignore`, тому ключ не потрапляє в GitHub/ZIP випадково.

### 4.4. Unit tests

```bash
pytest -q
```

### 4.5. Offline self-check

Не потребує API-ключа та не витрачає токени:

```bash
python test_runner.py --mode offline
python safety_demo.py
python safety_agent_demo.py
```

### 4.6. Фінальний live-запуск

```bash
python test_runner.py --mode live
```

Команда перезапише/створить:

- `trajectory.json` — повні кроки всіх 5 тестів;
- `test_results.json` — query, expected, actual, steps, tool calls, execution time і safety flags.

## 5. Результати тестування

У репозиторії є 5 тест-кейсів різної складності:

| Test ID | Складність | Очікувані tools |
|---|---|---|
| TC-001 | simple | `calculate_compound_interest` |
| TC-002 | simple | `calculate_loan_payment` |
| TC-003 | medium | `calculate_savings_goal`, `analyze_monthly_budget` |
| TC-004 | complex | `calculate_loan_payment`, `analyze_monthly_budget`, `calculate_savings_goal` |
| TC-005 | no_tool | без tool call: концептуальне пояснення |

Після запуску `test_runner.py` таблиця нижче **оновлюється автоматично** з `test_results.json`. Тому після `--mode live` README міститиме фактичні кроки, tool calls, latency та статуси Gemini без ручного редагування.

<!-- TEST_RESULTS_START -->
| Test ID | Складність | Кроків | Tool calls | Час, мс | Статус | Режим |
|---|---|---:|---|---:|---|---|
| TC-001 | simple | 2 | calculate_compound_interest | 1983 | ✅ success | live |
| TC-002 | simple | 2 | calculate_loan_payment | 2375 | ✅ success | live |
| TC-003 | medium | 2 | calculate_savings_goal, analyze_monthly_budget | 2953 | ✅ success | live |
| TC-004 | complex | 2 | calculate_loan_payment, analyze_monthly_budget, calculate_savings_goal | 4671 | ✅ success | live |
| TC-005 | no_tool | 1 | — | 2063 | ✅ success | live |
<!-- TEST_RESULTS_END -->


## 6. Аналіз результатів

### Чи правильно агент обирав tools?

Прості запити мають однозначне зіставлення з одним інструментом: інвестиція без регулярних внесків повинна вести до `calculate_compound_interest`, а кредит — до `calculate_loan_payment`. Складні тести перевіряють, чи модель здатна зробити кілька tool calls і потім синтезувати результати у спільну структуровану відповідь.

### Де агент може помилятися і чому?

Основний ризик — неправильне трактування нечітких фінансових параметрів: наприклад, модель може не знати, чи ставка номінальна, ефективна або чи внесок робиться на початку місяця. У цьому проєкті такі припущення зафіксовані в docstring tools. Другий ризик — некоректний аргумент від LLM; його перехоплює Pydantic v2, а текст validation error повертається в ReAct-цикл замість аварійного завершення програми.

### Кроки: simple vs complex

Для simple-запиту типовий шлях: `agent -> tools -> agent -> formatter`, тобто `step_count = 2`, оскільки він рахує саме LLM-ітерації `agent`. Complex-запит може мати кілька tool calls в одному tools-вузлі або кілька проходів циклу залежно від рішення Gemini. Тому кількість кроків залежить не лише від кількості математичних операцій, а й від плану, який обрала модель.

### Чи досягав агент max_steps або timeout?

У нормальних 5 тест-кейсах ці ліміти не повинні спрацьовувати. `safety_demo.py` демонструє базову логіку захистів, а `safety_agent_demo.py` навмисно запускає looping/max-steps/slow LLM-замінники через той самий LangGraph і зберігає `safety_results.json`. У самому агенті ці механізми інтегровані: `max_steps` перевіряється перед вузлами, загальний timeout контролюється через `time.monotonic()` та `asyncio.wait_for()`, а повторення tool call — через `LoopDetector`.

### Залежність часу виконання від складності

Очікується, що complex-запити виконуються довше, оскільки можуть вимагати більше tool calls та LLM-проходів. Фактичний latency додатково залежить від мережі та завантаження Gemini API, тому реальні значення записуються автоматично, а не задаються вручну.

### Випадки, коли агент НЕ використав tool, хоча мав би

Це можлива LLM-помилка. Якщо вона виникне у live-запуску, її легко побачити в `trajectory.json`: `agent` поверне текст без `tool_calls`, після чого router відправить виконання прямо у `formatter`. Docstring і `Field(description=...)` спеціально сформульовані так, щоб зменшити ймовірність такої поведінки.

## 7. Висновки та обмеження

**Що працює добре:**

- чотири реалістичні tools з Pydantic v2 validation;
- LangGraph ReAct-цикл із conditional routing;
- structured output через JSON Schema + `FinalAnswer`;
- validation error не ламає граф;
- захист від нескінченного циклу та надмірного часу роботи;
- повна траєкторія зберігається у читабельний JSON.

**Що можна покращити:**

- додати реальні банківські/ринкові API;
- додати LangSmith tracing;
- зробити автоматичне семантичне оцінювання expected vs actual;
- розширити набір фінансових інструментів.

**Відомі обмеження:**

- фінансові розрахунки навчальні й не є персональною інвестиційною рекомендацією;
- `calculate_savings_goal` припускає внески наприкінці місяця та стабільну ставку;
- для live-режиму потрібен власний Google API key та доступ до `gemini-3.5-flash-lite`.

## 8. Структура файлів

```text
hw1_react_agent/
├── agent.py              # LangGraph + ReAct + structured output
├── tools.py              # 4 Pydantic v2 tools
├── models.py             # FinalAnswer
├── safety.py             # max_steps, timeout, LoopDetector
├── logger.py             # TrajectoryLogger
├── offline_llm.py        # offline self-check, не заміна Gemini
├── test_runner.py        # 5 тест-кейсів
├── safety_demo.py        # базова демонстрація safety-механізмів
├── safety_agent_demo.py  # інтегрована LangGraph safety-демонстрація
├── tests/
│   ├── test_tools.py
│   └── test_safety.py
├── trajectory.json       # генерується test_runner.py
├── test_results.json     # генерується test_runner.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```
