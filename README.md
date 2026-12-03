# 🧠 AI-перекладач емоцій (Flask + Hugging Face)

Практична робота № 9: «Розробіть прототип простого веб-застосунку з використанням ШІ».
Варіант завдання: **AI-перекладач емоцій** — користувач вводить текст, ШІ визначає емоцію
(радість, сум, гнів тощо), показує емодзі та дає пораду.

## Що робить застосунок

1. Користувач вводить текст (до 1000 символів).
2. Backend обробляє текст за трьома рівнями:
   - локальна ML-модель Hugging Face (`cointegrated/rubert-tiny2-cedr-emotion-detection`,
     6 класів: `joy`, `sadness`, `anger`, `fear`, `surprise`, `no_emotion` → `neutral`);
   - хмарний **Hugging Face Inference Providers API** (`router.huggingface.co`, достатньо
     безкоштовного `HF_TOKEN` — працює навіть на Render Free Tier без встановлення PyTorch);
   - резервний український словниковий аналізатор (~120 основ, заперечення, підсилювачі,
     емодзі; додатково розпізнає `disgust` — разом 7 емоцій).
3. Результат відображається в інтерфейсі: велике емодзі, назва емоції, смужки впевненості
   по кожній емоції та практична порада.
4. Застосунок ніколи не падає: якщо `transformers` або `HF_TOKEN` недоступні, використовується
   резервний словниковий аналізатор із чесним повідомленням у підвалі картки.

## Структура проєкту

```
ПР9_web_app/
├── app.py                  # Flask: маршрути /, /api/analyze, /api/emotions, /health
├── emotion.py              # ядро: ML-аналізатор + словниковий резерв (без Flask — тестується окремо)
├── smoke_test.py           # 12 перевірок логіки аналізатора, запускається без Flask
├── requirements.txt        # мінімум для запуску (Flask + gunicorn/waitress)
├── requirements-ai.txt     # AI-режим (torch, transformers)
├── templates/index.html    # інтерфейс (Jinja2)
├── static/style.css        # стилі (без зовнішніх бібліотек)
├── static/app.js           # клієнтська логіка: fetch → /api/analyze
├── preview_demo.html       # статичне прев'ю інтерфейсу (відкрити подвійним кліком)
├── render.yaml             # конфігурація деплою на Render.com
└── Procfile                # для Railway / Heroku-сумісних хостингів
```

## Запуск локально

```bash
cd ПР9_web_app

# 1. (рекомендовано) віртуальне середовище (на Windows команда py або python)
py -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS

# 2. залежності
pip install -r requirements.txt

# 3. запуск
flask --app app run --debug
# або: py app.py
```

Відкрити <http://127.0.0.1:5000>.

Перевірка логіки без Flask (працює навіть без встановленого Flask):

```bash
py smoke_test.py         # 15 перевірок, очікується «РЕЗУЛЬТАТ: успішно»
```

### Активація реальної ML-моделі без PyTorch (через Hugging Face API — рекомендовано для Render)

1. Отримайте безкоштовний Read-токен на <https://huggingface.co/settings/tokens>.
2. Задайте змінну середовища:
   ```powershell
   $env:HF_TOKEN="hf_..."
   flask --app app run
   ```
   У підвалі відповіді з'явиться `hf-api:cointegrated/rubert-tiny2-cedr-emotion-detection`.

### Активація локальної ML-моделі (альтернатива)

```bash
pip install -r requirements-ai.txt      # ≈2,5 ГБ, потрібен інтернет
flask --app app run
```

Перший запуск завантажить модель у кеш (`~/.cache/huggingface`), далі — офлайн.
У підвалі сторінки буде вказано `model:...` замість словникового режиму.

Можна вказати іншу модель без зміни коду:

```bash
set EMOTION_MODEL=j-hartmann/emotion-english-distilroberta-base   # Windows CMD
$env:EMOTION_MODEL="j-hartmann/emotion-english-distilroberta-base" # PowerShell
```

## API

| Метод | Шлях | Призначення |
|---|---|---|
| GET | `/` | сторінка застосунку |
| POST | `/` | те саме, але без JavaScript (резервний режим) |
| POST | `/api/analyze` | `{"text": "..."}` → JSON із результатом |
| GET | `/api/emotions` | довідник емоцій (ключ, назва, емодзі, колір) |
| GET | `/health` | перевірка живучості (для хостингу) |

Приклад:

```bash
curl -X POST http://127.0.0.1:5000/api/analyze ^
     -H "Content-Type: application/json" ^
     -d "{\"text\": \"Я обожнюю вивчати машинне навчання!\"}"
```

```json
{
  "ok": true,
  "emotion": "joy",
  "name": "радість",
  "emoji": "😊",
  "confidence": 0.87,
  "scores": [{"emotion": "joy", "name": "радість", "emoji": "😊", "score": 0.87}, "..."],
  "engine": "lexicon",
  "advice": "Чудово, що ви відчуваєте радість! ...",
  "warning": "ML-модель недоступна ..."
}
```

## Публікація (обов'язковий пункт завдання)

### Варіант A. Render.com (безкоштовно, ~10 хвилин)

1. Завантажте папку `ПР9_web_app` у публічний репозиторій GitHub.
2. <https://dashboard.render.com> → **New +** → **Web Service** → підключіть репозиторій.
3. Render побачить `render.yaml` і підставить:
   - Build Command: `pip install -r requirements.txt`
   - Start Command: `gunicorn app:app --bind 0.0.0.0:$PORT --timeout 120`
   - Health Check Path: `/health`
4. У розділі **Environment Variables** вставте свій безкоштовний `HF_TOKEN` з <https://huggingface.co/settings/tokens> — тоді сайт на Render працюватиме на **реальній ML-моделі Hugging Face** без перевищення ліміту 512 МБ RAM.
5. **Create Web Service** → через 2–4 хвилини отримаєте адресу
   `https://ai-emotion-translator-xxxx.onrender.com`.
5. ⚠️ Безкоштовний тариф «засинає» після 15 хвилин без запитів: перше відкриття
   може тривати 30–60 с. Для демонстрації відкрийте сторінку заздалегідь.

### Варіант B. Railway

```bash
npm i -g @railway/cli
railway login
railway init
railway up
```
`Procfile` уже містить команду запуску. У змінних середовища нічого додавати не треба.

### Варіант C. Локально + тунель (найшвидше для демо)

```bash
flask --app app run --port 5000
# в іншому терміналі:
cloudflared tunnel --url http://127.0.0.1:5000
# або: ngrok http 5000
```
Отримаєте публічне посилання виду `https://xxxx.trycloudflare.com`, чинне, поки
запущені обидва процеси. Для звіту краще варіанти A або B — посилання постійне.

## Технічні рішення та їх обґрунтування

| Рішення | Чому саме так |
|---|---|
| `transformers` + `pipeline` | найкоротший шлях від моделі на Hub до робочого API; не потрібно писати власну токенізацію |
| `cointegrated/rubert-tiny2-cedr-emotion-detection` | 29 млн параметрів → швидкий висновок на CPU та через HF Inference API (6 класів CEDR) |
| Словниковий резерв | демонстрація не залежить від інтернету й від 2,5 ГБ залежностей; застосунок не падає |
| Розділення `emotion.py` і `app.py` | ядро тестується без Flask (`smoke_test.py`), логіка не змішана з HTTP |
| JSON-API + `fetch` | сторінка не перезавантажується, результат з'являється одразу |
| POST-форма як резерв | застосунок працює навіть із вимкненим JavaScript |
| `waitress`/`gunicorn` у requirements | Flask dev-сервер не призначений для публікації |

## Обмеження

- Словниковий режим не розуміє сарказму, контексту та складних конструкцій — це
  очікувано, він лише резервний.
- Модель навчена переважно на російськомовних і англомовних даних; для суто
  українських ідіом можливі помилки.
- Текст обрізається до 512 токенів (обмеження моделі), тому аналізується початок тексту.
- Застосунок не зберігає введені тексти — жодної бази даних, лише обробка в пам'яті.

## Демонстрація

Посилання на опублікований застосунок: **______________**
Посилання на відео-демо: **______________**
Сценарій запису — `demo_script.md`.
