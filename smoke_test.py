# -*- coding: utf-8 -*-
"""
Швидкий тест логіки аналізатора без Flask.
Запуск:  py smoke_test.py
Код виходу 0 — усі перевірки пройдено.
"""
import json
from emotion import EMOTIONS, LABEL_MAP, analyze_text

SAMPLES = [
    ("Я обожнюю вивчати машинне навчання, це надзвичайно цікаво!", "joy"),
    ("Сьогодні погода просто жахлива, я розчарований.", "sadness"),
    ("Мені байдуже.", "neutral"),
    ("Це просто несправедливо, мене це бісить!", "anger"),
    ("Вау, я не очікував такого результату!", "surprise"),
    ("Я так втомився і мені дуже сумно 😢", "sadness"),
    ("Дякую тобі, ти мене врятував!", "joy"),
    ("Мені страшно навіть думати про це 😨", "fear"),
    ("Я ненавиджу таку поведінку!", "anger"),
    ("Я не можу повірити, що це спрацювало!", "surprise"),
]

REQUIRED_KEYS = {"text", "emotion", "name", "emoji", "color", "confidence", "scores", "engine", "advice", "warning"}


def main() -> int:
    failures = 0
    print("=" * 78)
    print("ТЕСТ 1. Структура відповіді та діапазони значень")
    print("=" * 78)

    for text, expected in SAMPLES:
        result = analyze_text(text)
        problems = []

        missing = REQUIRED_KEYS - set(result)
        if missing:
            problems.append(f"відсутні ключі: {missing}")
        if result.get("emotion") not in EMOTIONS:
            problems.append("невідомий ключ емоції")
        if not (0.0 <= result.get("confidence", -1) <= 1.0):
            problems.append("confidence поза [0, 1]")
        total = sum(item["score"] for item in result.get("scores", []))
        if abs(total - 1.0) > 0.02:
            problems.append(f"сума scores = {total:.3f} (очікувалось ≈1.0)")
        if expected and result.get("emotion") != expected:
            problems.append(f"емоція {result.get('emotion')} замість очікуваної {expected}")

        status = "OK " if not problems else "FAIL"
        if problems:
            failures += 1
        print(f"[{status}] {result.get('emoji','?')} {result.get('name','?'):12s} "
              f"{result.get('confidence', 0):.0%}  «{text[:42]}»")
        for problem in problems:
            print(f"        -> {problem}")

    print()
    print("=" * 78)
    print("ТЕСТ 2. Обробка крайових випадків")
    print("=" * 78)

    # порожній текст -> ValueError
    try:
        analyze_text("   ")
        print("[FAIL] порожній текст не викликав ValueError")
        failures += 1
    except ValueError:
        print("[OK ] порожній текст -> ValueError")

    # дуже довгий текст не падає
    long_text = "Я дуже щасливий! " * 200
    try:
        analyze_text(long_text)
        print("[OK ] довгий текст (3000 символів) оброблено без помилок")
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] довгий текст: {type(exc).__name__}: {exc}")
        failures += 1

    # лише емодзі
    result = analyze_text("😢")
    ok = result["emotion"] == "sadness"
    print(f"[{'OK ' if ok else 'FAIL'}] лише емодзі 😢 -> {result['name']}")
    failures += 0 if ok else 1

    # JSON-серіалізація (важливо для /api/analyze)
    try:
        json.dumps(analyze_text("Тест"), ensure_ascii=False)
        print("[OK ] результат серіалізується в JSON")
    except TypeError as exc:
        print(f"[FAIL] JSON: {exc}")
        failures += 1

    # Мапінг міток HF-моделі
    map_ok = LABEL_MAP.get("no_emotion") == "neutral" and LABEL_MAP.get("no emotion") == "neutral"
    print(f"[{'OK ' if map_ok else 'FAIL'}] мапінг no_emotion / no emotion -> neutral")
    failures += 0 if map_ok else 1

    print()
    print("=" * 78)
    print(f"РЕЗУЛЬТАТ: {'успішно' if failures == 0 else f'провалено перевірок: {failures}'}")
    print("=" * 78)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
