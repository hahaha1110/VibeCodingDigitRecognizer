/*
 * Page behaviour: drawing on the canvas, running the recognizer when the
 * pointer is lifted, and showing the result. Mirrors desktop_version/app.py.
 */
(function () {
  "use strict";

  var SIZE = 280;          // canvas pixels, same as the desktop app
  var BRUSH_RADIUS = 10;   // same stroke thickness as the desktop app

  var canvas = document.getElementById("pad");
  var ctx = canvas.getContext("2d", { willReadFrequently: true });
  var digitEl = document.getElementById("digit");
  var confidenceEl = document.getElementById("confidence");
  var barsEl = document.getElementById("bars");
  var errorEl = document.getElementById("error");

  var model = null;
  if (window.DIGIT_MODEL) {
    model = DigitRecognizer.loadModel(window.DIGIT_MODEL);
  } else {
    errorEl.textContent = "model.js 파일이 없습니다. desktop_version 폴더에서 " +
      "python export_web_model.py 를 실행해 만들어 주세요.";
    errorEl.hidden = false;
  }

  // One row per digit: label, bar, percentage.
  var bars = [];
  for (var i = 0; i < 10; i++) {
    var row = document.createElement("li");
    row.className = "bar";
    row.innerHTML = '<span class="label"></span>' +
      '<span class="track"><span class="fill"></span></span>' +
      '<span class="value"></span>';
    row.querySelector(".label").textContent = String(i);
    barsEl.appendChild(row);
    bars.push({
      row: row,
      fill: row.querySelector(".fill"),
      value: row.querySelector(".value")
    });
  }

  function showProbabilities(probs) {
    var best = -1;
    for (var i = 0; i < probs.length; i++) {
      if (probs[i] > 0 && (best < 0 || probs[i] > probs[best])) best = i;
    }
    bars.forEach(function (bar, i) {
      bar.fill.style.width = (probs[i] * 100).toFixed(1) + "%";
      bar.value.textContent = Math.round(probs[i] * 100) + "%";
      bar.row.classList.toggle("best", i === best);
    });
    return best;
  }

  function clear() {
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, SIZE, SIZE);
    digitEl.textContent = "?";
    confidenceEl.textContent = "숫자를 그려 주세요";
    showProbabilities([0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
  }

  function predict() {
    if (!model) return;
    // The desktop app draws without anti-aliasing, so turn the canvas's
    // soft stroke edges into pure black and white before preprocessing.
    var rgba = ctx.getImageData(0, 0, SIZE, SIZE).data;
    var pixels = new Uint8Array(SIZE * SIZE);
    for (var i = 0; i < pixels.length; i++) {
      pixels[i] = rgba[i * 4] >= 128 ? 255 : 0;
    }
    var features = DigitRecognizer.preprocess(pixels, SIZE, SIZE);
    if (!features) return;

    var probs = model.predict(features);
    var best = showProbabilities(probs);
    digitEl.textContent = String(model.classes[best]);
    confidenceEl.textContent = "확신도 " + Math.round(probs[best] * 100) + "%";
  }

  /* ---------- drawing ---------- */

  var activePointer = null;
  var lastPoint = null;

  function canvasPoint(event) {
    var rect = canvas.getBoundingClientRect();
    return {
      x: (event.clientX - rect.left) * SIZE / rect.width,
      y: (event.clientY - rect.top) * SIZE / rect.height
    };
  }

  function drawTo(point) {
    ctx.fillStyle = "#fff";
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 2 * BRUSH_RADIUS;
    ctx.lineCap = "round";
    if (lastPoint) {
      ctx.beginPath();
      ctx.moveTo(lastPoint.x, lastPoint.y);
      ctx.lineTo(point.x, point.y);
      ctx.stroke();
    }
    ctx.beginPath();
    ctx.arc(point.x, point.y, BRUSH_RADIUS, 0, 2 * Math.PI);
    ctx.fill();
    lastPoint = point;
  }

  canvas.addEventListener("pointerdown", function (event) {
    if (activePointer !== null || event.button !== 0) return;
    event.preventDefault();
    activePointer = event.pointerId;
    try {
      // Keep receiving moves when the stroke leaves the canvas.
      canvas.setPointerCapture(event.pointerId);
    } catch (e) {
      // The pointer is already gone; drawing still works without capture.
    }
    lastPoint = null;
    drawTo(canvasPoint(event));
  });

  canvas.addEventListener("pointermove", function (event) {
    if (event.pointerId !== activePointer) return;
    var events = event.getCoalescedEvents ? event.getCoalescedEvents() : [];
    if (!events.length) events = [event];
    events.forEach(function (e) { drawTo(canvasPoint(e)); });
  });

  function endStroke(event) {
    if (event.pointerId !== activePointer) return;
    activePointer = null;
    lastPoint = null;
    predict();
  }
  canvas.addEventListener("pointerup", endStroke);
  canvas.addEventListener("pointercancel", endStroke);

  document.getElementById("clear").addEventListener("click", clear);
  document.addEventListener("keydown", function (event) {
    if (event.key === "Escape") clear();
  });

  clear();
})();
