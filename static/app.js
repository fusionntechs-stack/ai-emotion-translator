/* ==========================================================================
   AI-перекладач емоцій — клієнтська логіка
   Надсилає текст на /api/analyze і малює результат без перезавантаження сторінки.
   Якщо JavaScript вимкнено — працює звичайна POST-форма (див. index.html).
   ========================================================================== */
(function () {
  "use strict";

  const form = document.getElementById("form");
  const textarea = document.getElementById("text");
  const counter = document.getElementById("counter");
  const submitBtn = document.getElementById("submit");
  const errorBox = document.getElementById("error");
  const resultBox = document.getElementById("result");
  const randomBtn = document.getElementById("random");
  const chips = document.getElementById("chips");

  const MAX = Number(textarea.getAttribute("maxlength")) || 1000;

  // Приклади беруться просто з кнопок-чіпів, щоб не дублювати їх у JS
  const examples = Array.prototype.map.call(
    document.querySelectorAll(".chip"),
    function (el) { return el.dataset.text; }
  );

  /* ---------- Лічильник символів ---------- */
  function updateCounter() {
    const len = textarea.value.length;
    counter.textContent = len + " / " + MAX;
    counter.classList.toggle("limit", len >= MAX);
  }
  textarea.addEventListener("input", updateCounter);
  updateCounter();

  /* ---------- Показ помилки ---------- */
  function showError(message) {
    errorBox.textContent = message;
    errorBox.classList.remove("hidden");
  }

  function hideError() {
    errorBox.classList.add("hidden");
  }

  /* ---------- Малювання результату ---------- */
  function render(data) {
    resultBox.style.setProperty("--accent", data.color || "#7c6cf5");

    document.getElementById("r-emoji").textContent = data.emoji;
    document.getElementById("r-emotion").textContent = data.name;
    document.getElementById("r-confidence").textContent =
      "Впевненість: " + Math.round(data.confidence * 100) + "%";

    const bars = document.getElementById("r-bars");
    bars.innerHTML = "";
    data.scores.forEach(function (item) {
      const row = document.createElement("div");
      row.className = "bar-row";

      const label = document.createElement("span");
      label.className = "bar-label";
      label.textContent = item.emoji + " " + item.name;

      const track = document.createElement("span");
      track.className = "bar-track";
      const fill = document.createElement("span");
      fill.className = "bar-fill";
      fill.style.width = Math.max(0, Math.min(100, item.score * 100)) + "%";
      track.appendChild(fill);

      const value = document.createElement("span");
      value.className = "bar-value";
      value.textContent = Math.round(item.score * 100) + "%";

      row.append(label, track, value);
      bars.appendChild(row);
    });

    document.getElementById("r-advice").textContent = "Порада: " + data.advice;

    let meta = "Двигун аналізу: " + data.engine;
    if (data.warning) { meta += " · " + data.warning; }
    document.getElementById("r-meta").textContent = meta;

    resultBox.classList.remove("hidden");
    resultBox.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  /* ---------- Запит до API ---------- */
  async function analyze(text) {
    hideError();

    if (!text.trim()) {
      showError("Введіть текст для аналізу.");
      textarea.focus();
      return;
    }
    if (text.length > MAX) {
      showError("Текст занадто довгий: " + text.length + " символів (максимум " + MAX + ").");
      return;
    }

    submitBtn.disabled = true;
    submitBtn.textContent = "Аналізую…";

    try {
      const response = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: text })
      });
      const data = await response.json();

      if (!response.ok || data.error) {
        showError(data.error || "Не вдалося проаналізувати текст (код " + response.status + ").");
        return;
      }
      render(data);
    } catch (err) {
      showError("Помилка з'єднання із сервером: " + err.message);
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = "Проаналізувати";
    }
  }

  /* ---------- Обробники ---------- */
  form.addEventListener("submit", function (event) {
    event.preventDefault();   // без перезавантаження сторінки
    analyze(textarea.value);
  });

  if (randomBtn) {
    randomBtn.addEventListener("click", function () {
      const text = examples[Math.floor(Math.random() * examples.length)] || "Мені байдуже.";
      textarea.value = text;
      updateCounter();
      analyze(text);
    });
  }

  if (chips) {
    chips.addEventListener("click", function (event) {
      const chip = event.target.closest(".chip");
      if (!chip) { return; }
      textarea.value = chip.dataset.text;
      updateCounter();
      analyze(textarea.value);
    });
  }

  // Ctrl+Enter — швидкий аналіз
  textarea.addEventListener("keydown", function (event) {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      analyze(textarea.value);
    }
  });
})();
