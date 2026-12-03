# -*- coding: utf-8 -*-
"""
Практична робота № 9. Веб-застосунок «AI-перекладач емоцій».

Backend: Flask.
AI:      1) Локальна модель Hugging Face Transformers (якщо встановлено torch + transformers),
         2) Hugging Face Inference API (router.huggingface.co, якщо задано HF_TOKEN),
         3) Вбудований словниковий аналізатор (резервний офлайн-режим).

Запуск:
    pip install -r requirements.txt
    flask --app app run --debug
    або: py app.py
"""
from __future__ import annotations

import os

from flask import Flask, jsonify, render_template, request

from emotion import EMOTIONS, analyze_text

app = Flask(__name__)
app.json.ensure_ascii = False  # щоб українська в JSON не перетворювалась на \uXXXX

MAX_LEN = 1000

EXAMPLES = [
    "Я обожнюю вивчати машинне навчання, це надзвичайно цікаво!",
    "Сьогодні погода просто жахлива, я розчарований.",
    "Мені байдуже.",
    "Це просто несправедливо, мене це бісить!",
    "Вау, я не очікував такого результату!",
    "Я так втомився і мені дуже сумно 😢",
]


def _validate(text: str):
    """Повертає текст помилки або None."""
    if not text:
        return "Введіть текст для аналізу."
    if len(text) > MAX_LEN:
        return f"Текст занадто довгий: {len(text)} символів (максимум {MAX_LEN})."
    return None


@app.route("/", methods=["GET", "POST"])
def index():
    """
    GET  — порожня форма.
    POST — резервний режим без JavaScript: рендеримо сторінку одразу з результатом.
    """
    result = None
    error = None
    initial_text = ""

    if request.method == "POST":
        initial_text = (request.form.get("text") or "").strip()
        error = _validate(initial_text)
        if error is None:
            try:
                result = analyze_text(initial_text)
            except ValueError as exc:
                error = str(exc)

    return render_template(
        "index.html",
        examples=EXAMPLES,
        result=result,
        error=error,
        initial_text=initial_text,
        max_len=MAX_LEN,
        engine_name=os.getenv("EMOTION_MODEL", "cointegrated/rubert-tiny2-cedr-emotion-detection"),
    )


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    """JSON API: { "text": "..." } -> { emotion, emoji, confidence, scores, advice, ... }"""
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()

    error = _validate(text)
    if error:
        return jsonify({"error": error}), 400

    try:
        data = analyze_text(text)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:  # noqa: BLE001 — не віддаємо користувачу стектрейс
        app.logger.exception("analyze failed")
        return jsonify({"error": f"Внутрішня помилка аналізу: {type(exc).__name__}"}), 500

    data["ok"] = True
    return jsonify(data)


@app.route("/api/emotions", methods=["GET"])
def api_emotions():
    """Довідник емоцій (використовується для легенди в інтерфейсі)."""
    return jsonify(EMOTIONS)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model": os.getenv("EMOTION_MODEL", "cointegrated/rubert-tiny2-cedr-emotion-detection"),
        "hf_token_configured": bool((os.getenv("HF_TOKEN") or "").strip()),
    })


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=True)
