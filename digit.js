/*
 * Digit recognition logic for the web version: preprocessing and the
 * neural network forward pass. No DOM access, so it also runs in Node
 * (tests/check.js uses it to compare against the Python app).
 *
 * preprocess() must produce the same 784 values as preprocess() in
 * desktop_version/app.py, so each step re-implements the exact library
 * routine Python uses:
 *   - Pillow's Image.resize(..., LANCZOS) for 8-bit images (fixed-point)
 *   - scipy.ndimage.center_of_mass
 *   - scipy.ndimage.shift (cubic spline, mode="constant")
 */
(function (root, factory) {
  var api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  } else {
    root.DigitRecognizer = api;
  }
})(this, function () {
  "use strict";

  /* ---------- Pillow LANCZOS resize (Resample.c) ---------- */

  var PRECISION_BITS = 32 - 8 - 2;
  var ONE = Math.pow(2, PRECISION_BITS);
  var HALF = Math.pow(2, PRECISION_BITS - 1);
  var LANCZOS_SUPPORT = 3;

  function sinc(x) {
    if (x === 0) return 1;
    x *= Math.PI;
    return Math.sin(x) / x;
  }

  function lanczos(x) {
    if (x >= -3 && x < 3) return sinc(x) * sinc(x / 3);
    return 0;
  }

  // Per output pixel: first input index and fixed-point weights.
  function resampleCoefficients(inSize, outSize) {
    var scale = inSize / outSize;
    var filterScale = scale < 1 ? 1 : scale;
    var support = LANCZOS_SUPPORT * filterScale;
    var result = [];
    for (var xx = 0; xx < outSize; xx++) {
      var center = (xx + 0.5) * scale;
      var xmin = Math.trunc(center - support + 0.5);
      if (xmin < 0) xmin = 0;
      var xmax = Math.trunc(center + support + 0.5);
      if (xmax > inSize) xmax = inSize;
      xmax -= xmin;

      var weights = new Array(xmax);
      var total = 0;
      for (var x = 0; x < xmax; x++) {
        weights[x] = lanczos((x + xmin - center + 0.5) / filterScale);
        total += weights[x];
      }
      for (x = 0; x < xmax; x++) {
        var w = total !== 0 ? weights[x] / total : weights[x];
        weights[x] = Math.trunc(w * ONE + (w < 0 ? -0.5 : 0.5));
      }
      result.push({ start: xmin, weights: weights });
    }
    return result;
  }

  function clip8(sum) {
    var v = Math.floor(sum / ONE);
    return v < 0 ? 0 : v > 255 ? 255 : v;
  }

  // Resize an 8-bit grayscale image. Horizontal pass first, then vertical,
  // each rounded to 8 bits, as Pillow does.
  function resizeLanczos(src, width, height, outWidth, outHeight) {
    var img = src;
    var k, x, y, i, sum, c;
    if (outWidth !== width) {
      var horiz = resampleCoefficients(width, outWidth);
      var tmp = new Uint8Array(outWidth * height);
      for (y = 0; y < height; y++) {
        for (x = 0; x < outWidth; x++) {
          c = horiz[x];
          sum = HALF;
          for (k = 0; k < c.weights.length; k++) {
            sum += img[y * width + c.start + k] * c.weights[k];
          }
          tmp[y * outWidth + x] = clip8(sum);
        }
      }
      img = tmp;
      width = outWidth;
    }
    if (outHeight !== height) {
      var vert = resampleCoefficients(height, outHeight);
      var out = new Uint8Array(width * outHeight);
      for (y = 0; y < outHeight; y++) {
        c = vert[y];
        for (x = 0; x < width; x++) {
          sum = HALF;
          for (k = 0; k < c.weights.length; k++) {
            sum += img[(c.start + k) * width + x] * c.weights[k];
          }
          out[y * width + x] = clip8(sum);
        }
      }
      img = out;
    }
    if (img === src) {
      img = new Uint8Array(src);
    }
    return img;
  }

  /* ---------- scipy.ndimage cubic spline shift ---------- */

  var POLE = Math.sqrt(3) - 2;

  // In-place cubic B-spline prefilter of one line, mirror boundary
  // (scipy uses the mirror boundary for the prefilter in "constant" mode).
  function splineFilterLine(c, n) {
    if (n < 2) return;
    var z = POLE;
    var gain = (1 - z) * (1 - 1 / z);
    var i;
    for (i = 0; i < n; i++) c[i] *= gain;

    var zi = z;
    var zn1 = Math.pow(z, n - 1);
    var c0 = c[0] + zn1 * c[n - 1];
    for (i = 1; i < n - 1; i++) {
      c0 += zi * (c[i] + zn1 * c[n - 1 - i]);
      zi *= z;
    }
    c[0] = c0 / (1 - zn1 * zn1);
    for (i = 1; i < n; i++) c[i] += z * c[i - 1];

    c[n - 1] = (z * c[n - 2] + c[n - 1]) * z / (z * z - 1);
    for (i = n - 2; i >= 0; i--) c[i] = z * (c[i + 1] - c[i]);
  }

  function mirrorIndex(i, n) {
    if (n === 1) return 0;
    var period = 2 * (n - 1);
    i = ((i % period) + period) % period;
    return i < n ? i : period - i;
  }

  // For each output position along one axis: the 4 source indices and
  // spline weights, or null when the source coordinate is outside the
  // image (mode="constant" then gives 0).
  function shiftTaps(n, shift) {
    var taps = [];
    for (var o = 0; o < n; o++) {
      var pos = o - shift;
      if (pos < 0 || pos > n - 1) {
        taps.push(null);
        continue;
      }
      var base = Math.floor(pos);
      var t = pos - base;
      var it = 1 - t;
      taps.push({
        index: [
          mirrorIndex(base - 1, n), mirrorIndex(base, n),
          mirrorIndex(base + 1, n), mirrorIndex(base + 2, n)
        ],
        weight: [
          it * it * it / 6,
          (4 - 6 * t * t + 3 * t * t * t) / 6,
          (1 + 3 * t + 3 * t * t - 3 * t * t * t) / 6,
          t * t * t / 6
        ]
      });
    }
    return taps;
  }

  // scipy.ndimage.shift(image, (dy, dx), mode="constant") with order 3,
  // result rounded to float32 like the float32 input array in Python.
  function splineShift(image, size, dy, dx) {
    var coef = new Float64Array(image);
    var line = new Float64Array(size);
    var x, y, i;
    for (y = 0; y < size; y++) {            // filter along rows (axis 0)
      for (i = 0; i < size; i++) line[i] = coef[i * size + y];
      splineFilterLine(line, size);
      for (i = 0; i < size; i++) coef[i * size + y] = line[i];
    }
    for (y = 0; y < size; y++) {            // then along columns (axis 1)
      for (i = 0; i < size; i++) line[i] = coef[y * size + i];
      splineFilterLine(line, size);
      for (i = 0; i < size; i++) coef[y * size + i] = line[i];
    }

    var rowTaps = shiftTaps(size, dy);
    var colTaps = shiftTaps(size, dx);
    var out = new Float32Array(size * size);
    for (y = 0; y < size; y++) {
      var ry = rowTaps[y];
      if (!ry) continue;
      for (x = 0; x < size; x++) {
        var cx = colTaps[x];
        if (!cx) continue;
        var sum = 0;
        for (var a = 0; a < 4; a++) {
          var rowOffset = ry.index[a] * size;
          var inner = 0;
          for (var b = 0; b < 4; b++) {
            inner += coef[rowOffset + cx.index[b]] * cx.weight[b];
          }
          sum += inner * ry.weight[a];
        }
        out[y * size + x] = sum;
      }
    }
    return out;
  }

  /* ---------- preprocessing (desktop_version/app.py preprocess) ---------- */

  // Python's round(): halves go to the even neighbour.
  function roundHalfEven(x) {
    var f = Math.floor(x);
    var d = x - f;
    if (d > 0.5) return f + 1;
    if (d < 0.5) return f;
    return f % 2 === 0 ? f : f + 1;
  }

  /**
   * Convert a grayscale drawing (white strokes on black, one byte per
   * pixel, row-major) to 784 MNIST-style values in [0, 1].
   * Returns null when nothing is drawn.
   */
  function preprocess(pixels, width, height) {
    // Bounding box of the drawn strokes.
    var top = -1, bottom = -1, left = width, right = -1;
    var x, y;
    for (y = 0; y < height; y++) {
      for (x = 0; x < width; x++) {
        if (pixels[y * width + x] > 0) {
          if (top < 0) top = y;
          bottom = y;
          if (x < left) left = x;
          if (x > right) right = x;
        }
      }
    }
    if (top < 0) return null;

    var cropW = right - left + 1;
    var cropH = bottom - top + 1;
    var cropped = new Uint8Array(cropW * cropH);
    for (y = 0; y < cropH; y++) {
      for (x = 0; x < cropW; x++) {
        cropped[y * cropW + x] = pixels[(top + y) * width + left + x];
      }
    }

    // Scale the longer side to 20 pixels, keeping the aspect ratio.
    var scale = 20.0 / Math.max(cropW, cropH);
    var newW = Math.max(1, roundHalfEven(cropW * scale));
    var newH = Math.max(1, roundHalfEven(cropH * scale));
    var resized = resizeLanczos(cropped, cropW, cropH, newW, newH);

    // Paste into the middle of a 28x28 frame.
    var frame = new Float32Array(28 * 28);
    var offX = Math.floor((28 - newW) / 2);
    var offY = Math.floor((28 - newH) / 2);
    for (y = 0; y < newH; y++) {
      for (x = 0; x < newW; x++) {
        frame[(offY + y) * 28 + offX + x] = resized[y * newW + x];
      }
    }

    // Shift so the center of mass lies at the image center.
    var total = 0, sumY = 0, sumX = 0;
    for (y = 0; y < 28; y++) {
      for (x = 0; x < 28; x++) {
        var v = frame[y * 28 + x];
        total += v;
        sumY += v * y;
        sumX += v * x;
      }
    }
    if (total === 0) return null;
    var shifted = splineShift(frame, 28, 14 - sumY / total, 14 - sumX / total);

    var features = new Float32Array(28 * 28);
    for (var i = 0; i < features.length; i++) {
      var p = shifted[i];
      features[i] = (p < 0 ? 0 : p > 255 ? 255 : p) / 255.0;
    }
    return features;
  }

  /* ---------- model ---------- */

  function decodeFloat32(base64) {
    var binary = atob(base64);
    var bytes = new Uint8Array(binary.length);
    for (var i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    return new Float32Array(bytes.buffer);
  }

  /**
   * Build a predictor from the data in model.js. predict(features)
   * returns the probability of each class (digits 0-9).
   */
  function loadModel(data) {
    var layers = data.layers.map(function (layer) {
      return {
        inputs: layer.inputs,
        outputs: layer.outputs,
        weights: decodeFloat32(layer.weights),
        biases: decodeFloat32(layer.biases)
      };
    });

    function predict(features) {
      var activations = features;
      for (var l = 0; l < layers.length; l++) {
        var layer = layers[l];
        var out = new Float64Array(layer.biases);
        for (var i = 0; i < layer.inputs; i++) {
          var a = activations[i];
          if (a === 0) continue;          // most pixels are blank
          var row = i * layer.outputs;
          for (var j = 0; j < layer.outputs; j++) {
            out[j] += a * layer.weights[row + j];
          }
        }
        if (l < layers.length - 1) {      // relu on hidden layers
          for (j = 0; j < out.length; j++) if (out[j] < 0) out[j] = 0;
        }
        activations = out;
      }
      // softmax
      var max = -Infinity, sum = 0;
      for (j = 0; j < activations.length; j++) {
        if (activations[j] > max) max = activations[j];
      }
      var probs = new Array(activations.length);
      for (j = 0; j < activations.length; j++) {
        probs[j] = Math.exp(activations[j] - max);
        sum += probs[j];
      }
      for (j = 0; j < probs.length; j++) probs[j] /= sum;
      return probs;
    }

    return { classes: data.classes, predict: predict };
  }

  return { preprocess: preprocess, loadModel: loadModel };
});
