# -*- coding: utf-8 -*-
"""
Модуль аналізу емоційного забарвлення тексту.

Працює у трьох режимах:
  1) transformers  — локальна ML-модель із Hugging Face Hub (потрібні transformers + torch);
  2) hf-api        — хмарний виклик Hugging Face Inference Providers API (потрібен HF_TOKEN,
                     працює без встановлення важкого PyTorch, ідеально для Render Free Tier);
  3) lexicon       — власний словниковий аналізатор на правилах (працює завжди, без
                     інтернету й без зовнішніх ключів).

Режим обирається автоматично: локальна модель → HF Inference API (за наявності HF_TOKEN) →
словниковий аналізатор. Це дозволяє застосунку працювати і на хмарному безкоштовному хостингу,
і локально без інтернету.

Модуль навмисно не імпортує flask — його можна тестувати окремо:
    py -c "from emotion import analyze_text; print(analyze_text('Я такий щасливий!'))"
"""
from __future__ import annotations

import os
import random
import re
import unicodedata
from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# 1. Опис емоцій: ключ -> (українська назва, емодзі, колір для інтерфейсу)
# ---------------------------------------------------------------------------
EMOTIONS: Dict[str, Dict[str, str]] = {
    "joy":      {"name": "радість",     "emoji": "😊", "color": "#f5b301"},
    "sadness":  {"name": "сум",         "emoji": "😢", "color": "#4a7bd1"},
    "anger":    {"name": "гнів",        "emoji": "😠", "color": "#d64545"},
    "fear":     {"name": "страх",       "emoji": "😨", "color": "#8d5bd1"},
    "surprise": {"name": "здивування",  "emoji": "😲", "color": "#f07b28"},
    "disgust":  {"name": "відраза",     "emoji": "🤢", "color": "#6b8e23"},
    "neutral":  {"name": "нейтрально",  "emoji": "😐", "color": "#8a8f98"},
}

# ---------------------------------------------------------------------------
# 2. Словник українських емоційних основ.
# Ключ — «стем» (початок слова), тому одна основа покриває всі відмінки й форми:
# «радість», «радію», «радісний», «радісно» -> основа «раді».
# ---------------------------------------------------------------------------
LEXICON: Dict[str, Dict[str, float]] = {
    "joy": {
        "раді": 3, "щаст": 3, "щаслив": 3, "любл": 2, "коха": 3, "вдячн": 2,
        "дякую": 2, "чудов": 2, "супер": 2, "класн": 2, "крут": 2, "прекрасн": 2,
        "нарешті": 1, "вдало": 2, "вдал": 2, "ура": 3, "усміх": 2, "сміх": 2,
        "весел": 2, "подоба": 2, "задовол": 3, "натхнен": 2, "енергі": 1,
        "молодец": 1, "перемог": 2, "успіх": 2, "приємн": 2, "тепло": 1,
        "обожн": 3, "кайф": 2, "відмінн": 2, "свят": 1, "горд": 2, "полегш": 2,
    },
    "sadness": {
        "сум": 3, "журб": 3, "плач": 3, "сльоз": 2, "боляче": 3, "біль": 2,
        "самот": 2, "самітн": 2, "розчаров": 3, "розчарув": 3, "втрат": 2,
        "втом": 2, "виснаж": 2, "важко": 2, "погано": 2, "жаль": 2, "шкода": 1,
        "нудьг": 2, "нудн": 1, "пригніч": 3, "депрес": 3, "тривож": 2,
        "нещас": 3, "важк": 2, "опустив": 2, "журн": 2,
        "розбит": 2, "порожн": 2, "безнаді": 3, "зрадив": 2,
    },
    "anger": {
        "гнів": 3, "злюсь": 3, "злий": 3, "зліст": 3, "лют": 3, "драту": 3,
        "дратів": 3, "обур": 3, "скандал": 2, "крик": 2, "крич": 2, "бісить": 3,
        "біся": 3, "ненавиджу": 3, "несправедлив": 2, "хам": 2, "нахаб": 2,
        "знуща": 3, "образа": 2, "ображ": 2, "психо": 2, "жесть": 1, "жахливо": 2,
        "негайно": 1, "вимага": 1, "задовбав": 3, "дістав": 2,
    },
    "fear": {
        "страх": 3, "боюсь": 3, "бояз": 3, "тривог": 3, "панік": 3, "хвилю": 2,
        "небезпе": 3, "загроз": 3, "ризик": 2, "жах": 3, "страшн": 3, "кошмар": 3,
        "нерву": 2, "сором": 2, "невпевнен": 2, "боюся": 3, "ляка": 3,
    },
    "surprise": {
        "здивов": 3, "дивно": 2, "неочікуван": 3, "несподіван": 3, "вау": 3,
        "ого": 2, "неймовірн": 2, "шок": 3,
        "вража": 2, "вражен": 2, "фантастик": 2, "серйозно": 1,
    },
    "disgust": {
        "огидн": 3, "мерз": 3, "гидк": 3, "відраз": 3, "фу": 2, "бридж": 3,
        "нудно": 1, "соромно": 1, "противно": 3, "гидко": 3,
    },
}

# Багатослівні стійкі вирази (перевіряються у нормалізованому тексті)
PHRASES: Dict[str, Tuple[str, float]] = {
    "не можу повірити": ("surprise", 3.5),
    "та ладно": ("surprise", 2.0),
}

# Слова-підсилювачі (множимо вагу)
INTENSIFIERS = {
    "дуже": 1.6, "надзвичайно": 1.8, "неймовірно": 1.8, "страшенно": 1.8,
    "жорстко": 1.4, "супер": 1.4, "вкрай": 1.6, "абсолютно": 1.5, "зовсім": 1.4,
    "занадто": 1.5, "трохи": 0.6, "ледь": 0.6, "злегка": 0.6, "майже": 0.7,
}

NEGATIONS = {"не", "нема", "немає", "без", "ані", "ніколи", "ні"}
# Пари протилежних емоцій: заперечення однієї підсилює іншу
OPPOSITES = {
    "joy": "sadness", "sadness": "joy", "anger": "joy", "fear": "joy",
    "surprise": "neutral", "disgust": "joy",
}

# Емодзі, які користувач вводить у тексті, — сильний сигнал
EMOJI_MAP = {
    "😊": "joy", "🙂": "joy", "😀": "joy", "😁": "joy", "❤": "joy", "❤️": "joy",
    "🥰": "joy", "😍": "joy", "🎉": "joy", "👍": "joy",
    "😢": "sadness", "😭": "sadness", "😔": "sadness", "💔": "sadness", "😞": "sadness",
    "😠": "anger", "😡": "anger", "🤬": "anger", "💢": "anger",
    "😨": "fear", "😰": "fear", "😱": "fear",
    "😲": "surprise", "🤯": "surprise", "😮": "surprise",
    "🤢": "disgust", "🤮": "disgust",
    "😐": "neutral", "😑": "neutral", "🤔": "neutral",
}

# Поради від «ШІ» для кожної емоції
ADVICE: Dict[str, List[str]] = {
    "joy": [
        "Чудово, що ви відчуваєте радість! Зафіксуйте цей момент — запишіть, що саме його викликало. "
        "Такі нотатки потім працюють як «банк гарного настрою».",
        "Радість добре ділити: розкажіть про неї комусь близькому. Емоція від цього не зменшується, а множиться.",
    ],
    "sadness": [
        "Схоже, вам зараз сумно. Спробуйте не боротися з цим, а дати собі 15 хвилин тиші — "
        "сум часто проходить швидше, коли його не глушити.",
        "Невелика дія краща за велику обіцянку: випийте води, відкрийте вікно, пройдіться 10 хвилин. "
        "Тіло часто витягує настрій за собою.",
        "Якщо сум тримається тижнями — це привід поговорити з психологом. Це така сама турбота про себе, "
        "як візит до стоматолога.",
    ],
    "anger": [
        "Відчувається гнів. Перш ніж відповідати, спробуйте паузу на 6 повільних вдихів — "
        "фізіологічно це знижує рівень збудження.",
        "Спробуйте переформулювати претензію в термінах потреби: не «він мене дістав», а "
        "«мені потрібно, щоб мене чули». З таким формулюванням легше домовлятися.",
    ],
    "fear": [
        "Схоже на тривогу. Розділіть страх на дві частини: що я можу контролювати і що ні. "
        "Дію плануйте лише щодо першої.",
        "Тривога любить невизначеність. Запишіть найгірший реалістичний сценарій і один крок, "
        "який зменшить його ймовірність — це повертає відчуття контролю.",
    ],
    "surprise": [
        "Здивування — це сигнал, що реальність розійшлася з очікуванням. Корисне питання: "
        "яке моє припущення виявилося хибним?",
        "Неочікуване добре запам'ятовується — запишіть, що саме вас здивувало. "
        "За місяць це буде цікавий список.",
    ],
    "disgust": [
        "Відраза — це захисна реакція. Варто зрозуміти, що саме її викликало: "
        "порушення меж, цінностей чи гігієни. Далі вже можна діяти.",
    ],
    "neutral": [
        "Текст виглядає нейтральним. Якщо хочете глибший аналіз — додайте деталей: "
        "що сталося, як ви до цього ставитесь і що відчуваєте.",
        "Нейтральний стан — теж корисний: він добрий для роботи з фактами й цифрами. "
        "Емоції можна «ввімкнути» пізніше.",
    ],
}


# ---------------------------------------------------------------------------
# 3. Допоміжні функції
# ---------------------------------------------------------------------------
def _normalize(text: str) -> str:
    """Нижній регістр, уніфікація апострофів, збереження емодзі."""
    text = unicodedata.normalize("NFC", text).lower()
    text = text.replace("’", "'").replace("`", "'").replace("ʼ", "'")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _tokenize(text: str) -> List[str]:
    """Розбиття на слова; емодзі відокремлюються як окремі «слова»."""
    return re.findall(r"[а-яїієґa-z'\-]+|[\U0001F300-\U0001FAFF\u2600-\u27BF]", text)


def _is_negated(tokens: List[str], index: int, window: int = 2) -> bool:
    """Чи стоїть заперечення в межах `window` слів перед словом."""
    start = max(0, index - window)
    return any(t in NEGATIONS for t in tokens[start:index])


def _intensifier(tokens: List[str], index: int, window: int = 1) -> float:
    """Коефіцієнт підсилення від слів на кшталт «дуже», «трохи»."""
    start = max(0, index - window)
    factor = 1.0
    for t in tokens[start:index]:
        factor *= INTENSIFIERS.get(t, 1.0)
    return factor


def _match_emotion(word: str) -> Tuple[str, float] | None:
    """Знаходить емоцію за найдовшим збіглим стемом слова (щоб специфічні форми мали пріоритет)."""
    best: Tuple[int, float, str] | None = None
    for emotion, stems in LEXICON.items():
        for stem, weight in stems.items():
            if word.startswith(stem):
                cand = (len(stem), weight, emotion)
                if best is None or cand[:2] > best[:2]:
                    best = cand
    if best is None:
        return None
    return best[2], best[1]


# ---------------------------------------------------------------------------
# 4. Словниковий аналізатор
# ---------------------------------------------------------------------------
def analyze_with_lexicon(text: str) -> Dict[str, float]:
    """Повертає ненормалізовані бали за емоціями."""
    norm = _normalize(text)
    tokens = _tokenize(norm)
    scores = {e: 0.0 for e in EMOTIONS}

    # Багатослівні стійкі вирази (наприклад, «не можу повірити»)
    phrase_spans: List[str] = []
    for phrase, (emotion, weight) in PHRASES.items():
        if phrase in norm:
            scores[emotion] += weight
            phrase_spans.extend(phrase.split())

    for i, word in enumerate(tokens):
        if word in EMOJI_MAP:
            scores[EMOJI_MAP[word]] += 2.5
            continue

        match = _match_emotion(word)
        if not match:
            continue

        emotion, weight = match
        weight *= _intensifier(tokens, i)

        if _is_negated(tokens, i) and word not in phrase_spans:
            # «не радію» -> сум; «не боюся» -> радість (послаблено)
            target = OPPOSITES.get(emotion, "neutral")
            scores[target] += weight * 0.7
        else:
            scores[emotion] += weight

    return scores


def _to_distribution(scores: Dict[str, float], temperature: float = 1.0) -> Dict[str, float]:
    """Перетворює бали на розподіл імовірностей (м’яка нормалізація)."""
    total = sum(max(0.0, v) for v in scores.values())
    if total <= 0:
        return {e: (1.0 if e == "neutral" else 0.0) for e in EMOTIONS}

    # Згладжування: додаємо невеликий фон, щоб розподіл не був «абсолютним»
    eps = 0.04
    raw = {e: max(0.0, scores.get(e, 0.0)) / total + eps for e in EMOTIONS}
    s = sum(raw.values())
    dist = {e: round(v / s, 4) for e, v in raw.items()}
    # сортуємо за спаданням для зручності виводу
    return dict(sorted(dist.items(), key=lambda kv: kv[1], reverse=True))


# ---------------------------------------------------------------------------
# 5. ML-аналізатор на transformers (ліниве завантаження)
# ---------------------------------------------------------------------------
_MODEL_NAME = os.getenv("EMOTION_MODEL", "cointegrated/rubert-tiny2-cedr-emotion-detection")
_pipeline = None
_pipeline_error: str | None = None

# Відповідність англомовних міток моделей українським ключам
LABEL_MAP = {
    "joy": "joy", "happy": "joy", "happiness": "joy", "positive": "joy",
    "sadness": "sadness", "sad": "sadness", "negative": "sadness",
    "anger": "anger", "angry": "anger",
    "fear": "fear", "surprise": "surprise", "surprised": "surprise",
    "disgust": "disgust",
    "neutral": "neutral", "others": "neutral", "no_emotion": "neutral", "no emotion": "neutral",
    "label_0": "sadness", "label_1": "joy", "label_2": "neutral",
    "label_3": "anger", "label_4": "fear", "label_5": "surprise",
}


def get_pipeline():
    """Повертає (pipeline, None) або (None, текст_помилки)."""
    global _pipeline, _pipeline_error
    if _pipeline is not None:
        return _pipeline, None
    if _pipeline_error is not None:
        return None, _pipeline_error
    try:
        from transformers import pipeline  # імпорт усередині функції — щоб модуль працював без transformers
        _pipeline = pipeline("text-classification", model=_MODEL_NAME, top_k=None)
        return _pipeline, None
    except Exception as exc:  # noqa: BLE001 — потрібен будь-який збій (немає бібліотеки, немає мережі)
        _pipeline_error = f"{type(exc).__name__}: {exc}"
        return None, _pipeline_error


def _normalize_raw_scores(raw_items) -> Dict[str, float]:
    """Перетворює сирий список {label, score} у нормований розподіл за EMOTIONS."""
    if isinstance(raw_items, list) and raw_items and isinstance(raw_items[0], list):
        raw_items = raw_items[0]

    scores = {e: 0.0 for e in EMOTIONS}
    for item in raw_items:
        label = str(item.get("label", "")).strip().lower()
        key = LABEL_MAP.get(label, "neutral")
        scores[key] = scores.get(key, 0.0) + float(item.get("score", 0.0))

    total = sum(scores.values()) or 1.0
    return {e: round(v / total, 4) for e, v in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)}


def analyze_with_model(text: str, pipe) -> Dict[str, float]:
    """Розподіл емоцій від локальної ML-моделі."""
    raw = pipe(text, truncation=True, max_length=512)
    return _normalize_raw_scores(raw)


def analyze_with_hf_api(text: str, token: str, model_name: str = _MODEL_NAME) -> Dict[str, float]:
    """Виклик Hugging Face Inference Providers API (без локального PyTorch)."""
    import requests

    url = f"https://router.huggingface.co/hf-inference/models/{model_name}"
    resp = requests.post(
        url,
        headers={"Authorization": f"Bearer {token}"},
        json={"inputs": text[:1000]},
        timeout=15,
    )
    resp.raise_for_status()
    return _normalize_raw_scores(resp.json())


# ---------------------------------------------------------------------------
# 6. Головна функція
# ---------------------------------------------------------------------------
def analyze_text(text: str, engine: str = "auto") -> Dict[str, object]:
    """
    Аналізує текст і повертає словник:
      emotion, emoji, name, confidence, scores, engine, advice, warning
    engine: "auto" | "model" | "hf-api" | "lexicon"
    """
    text = (text or "").strip()
    if not text:
        raise ValueError("Порожній текст")

    used_engine = "lexicon"
    warning = None
    dist = None

    if engine in ("auto", "model"):
        pipe, _ = get_pipeline()
        if pipe is not None:
            try:
                dist = analyze_with_model(text, pipe)
                used_engine = f"model:{_MODEL_NAME}"
            except Exception as exc:  # noqa: BLE001
                warning = f"Локальна модель не обробила текст ({type(exc).__name__})."
                dist = None

    hf_token = (os.getenv("HF_TOKEN") or "").strip()
    if dist is None and engine in ("auto", "hf-api") and hf_token:
        try:
            dist = analyze_with_hf_api(text, hf_token, _MODEL_NAME)
            used_engine = f"hf-api:{_MODEL_NAME}"
            warning = None
        except Exception as exc:  # noqa: BLE001
            warning = f"HF Inference API недоступний ({type(exc).__name__}). Використано словник."
            dist = None

    if dist is None:
        if engine != "lexicon" and warning is None:
            warning = ("ML-модель недоступна (немає локальних transformers/torch і не задано HF_TOKEN). "
                       "Використано вбудований словниковий аналізатор.")
        dist = _to_distribution(analyze_with_lexicon(text))

    top_key, top_conf = next(iter(dist.items()))

    # Захисне правило: якщо впевненість низька — вважаємо текст нейтральним
    if top_conf < 0.30:
        top_key, top_conf = "neutral", dist.get("neutral", 0.34)

    meta = EMOTIONS[top_key]
    return {
        "text": text,
        "emotion": top_key,
        "name": meta["name"],
        "emoji": meta["emoji"],
        "color": meta["color"],
        "confidence": round(float(top_conf), 3),
        "scores": [
            {
                "emotion": e,
                "name": EMOTIONS[e]["name"],
                "emoji": EMOTIONS[e]["emoji"],
                "score": round(float(v), 3),
            }
            for e, v in dist.items()
        ],
        "engine": used_engine,
        "advice": random.choice(ADVICE[top_key]),
        "warning": warning,
    }


if __name__ == "__main__":
    for sample in [
        "Я обожнюю вивчати машинне навчання, це надзвичайно цікаво!",
        "Сьогодні погода просто жахлива, я розчарований.",
        "Мені байдуже.",
        "Я так втомився і мені дуже сумно 😢",
        "Це просто несправедливо, мене це бісить!",
        "Вау, я не очікував такого результату!",
    ]:
        r = analyze_text(sample)
        print(f"\n{r['emoji']} {r['name']:12s} ({r['confidence']:.0%})  engine={r['engine']}")
        print("   ", sample)
