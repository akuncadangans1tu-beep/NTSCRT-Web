// Built-in broadcast calibration patterns rendered to RGBA8 so users can
// verify real NTSCRT NTSC color-bleed, chroma subsampling, VCR dropouts, and
// CRT scanlines immediately before loading their own image.

export function generatePattern(index = 0, width = 960, height = 720) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");

  if (index % 2 === 0) {
    // Classic SMPTE-inspired NTSC color bars + sharp resolution bars.
    const topH = Math.round(height * 0.66);
    const midH = Math.round(height * 0.09);
    const botH = height - topH - midH;

    const topColors = ["#c0c0c0", "#c0c000", "#00c0c0", "#00c000", "#c000c0", "#c00000", "#0000c0"];
    const barW = width / topColors.length;
    topColors.forEach((c, i) => {
      ctx.fillStyle = c;
      ctx.fillRect(Math.floor(i * barW), 0, Math.ceil(barW) + 1, topH);
    });

    const midColors = ["#0000c0", "#131313", "#c000c0", "#131313", "#00c0c0", "#131313", "#c0c0c0"];
    midColors.forEach((c, i) => {
      ctx.fillStyle = c;
      ctx.fillRect(Math.floor(i * barW), topH, Math.ceil(barW) + 1, midH);
    });

    const yBot = topH + midH;
    ctx.fillStyle = "#00214c";
    ctx.fillRect(0, yBot, Math.round(width * 0.18), botH);
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(Math.round(width * 0.18), yBot, Math.round(width * 0.18), botH);
    ctx.fillStyle = "#32006a";
    ctx.fillRect(Math.round(width * 0.36), yBot, Math.round(width * 0.18), botH);

    // Grayscale + PLUGE ramp.
    const rampX = Math.round(width * 0.54);
    const rampW = width - rampX;
    for (let i = 0; i < 16; i++) {
      const v = Math.round((i / 15) * 255);
      ctx.fillStyle = `rgb(${v},${v},${v})`;
      ctx.fillRect(rampX + Math.floor((i * rampW) / 16), yBot, Math.ceil(rampW / 16) + 1, Math.round(botH * 0.55));
    }

    // Fine vertical frequency chirp to show composite ringing & dot crawl.
    const chirpY = yBot + Math.round(botH * 0.55);
    const chirpH = height - chirpY;
    for (let x = rampX; x < width; x++) {
      const t = (x - rampX) / Math.max(1, rampW);
      const period = Math.max(2, 24 * Math.pow(0.1, t));
      const v = Math.sin((x - rampX) * (Math.PI * 2) / period) > 0 ? 235 : 20;
      ctx.fillStyle = `rgb(${v},${v},${v})`;
      ctx.fillRect(x, chirpY, 1, chirpH);
    }

    // Center title card.
    const cardW = Math.round(width * 0.44);
    const cardH = Math.round(height * 0.22);
    const cardX = Math.round((width - cardW) / 2);
    const cardY = Math.round(topH * 0.36);
    ctx.fillStyle = "rgba(16, 16, 20, 0.86)";
    ctx.fillRect(cardX, cardY, cardW, cardH);
    ctx.strokeStyle = "#f0f0f0";
    ctx.lineWidth = 3;
    ctx.strokeRect(cardX + 2, cardY + 2, cardW - 4, cardH - 4);

    ctx.fillStyle = "#f4f4f6";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = `700 ${Math.round(height * 0.068)}px ui-monospace, Menlo, monospace`;
    ctx.fillText("NTSCRT", width / 2, cardY + cardH * 0.4);
    ctx.fillStyle = "#e09145";
    ctx.font = `600 ${Math.round(height * 0.025)}px ui-monospace, Menlo, monospace`;
    ctx.fillText("CH 03  •  NTSC 4:3  •  TEST SIGNAL", width / 2, cardY + cardH * 0.72);
  } else {
    // High-contrast gradient & geometric grid card to stress CRT geometry,
    // phosphor bloom, and VCR horizontal jitter.
    const grad = ctx.createLinearGradient(0, 0, width, height);
    grad.addColorStop(0, "#101828");
    grad.addColorStop(0.5, "#3a1e30");
    grad.addColorStop(1, "#0d2b2b");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, width, height);

    ctx.strokeStyle = "rgba(255,255,255,0.42)";
    ctx.lineWidth = 2;
    const step = 60;
    for (let x = 0; x <= width; x += step) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, height);
      ctx.stroke();
    }
    for (let y = 0; y <= height; y += step) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(width, y);
      ctx.stroke();
    }

    // Center convergence circle.
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.arc(width / 2, height / 2, Math.min(width, height) * 0.36, 0, Math.PI * 2);
    ctx.stroke();

    // Saturated phosphor patches.
    const patches = [
      ["#ff3838", -180],
      ["#38ff68", -60],
      ["#3888ff", 60],
      ["#ffbe38", 180],
    ];
    patches.forEach(([col, dx]) => {
      ctx.fillStyle = col;
      ctx.fillRect(width / 2 + dx - 36, height / 2 - 48, 72, 72);
    });

    ctx.fillStyle = "#ffffff";
    ctx.textAlign = "center";
    ctx.font = `700 ${Math.round(height * 0.04)}px ui-monospace, Menlo, monospace`;
    ctx.fillText("CONVERGENCE GRID", width / 2, height * 0.14);
    ctx.font = `500 ${Math.round(height * 0.022)}px ui-monospace, Menlo, monospace`;
    ctx.fillStyle = "#e09145";
    ctx.fillText("DROP ANY PNG / JPG / WEBP IMAGE TO PROCESS", width / 2, height * 0.87);
  }

  const img = ctx.getImageData(0, 0, width, height);
  return {
    width,
    height,
    rgba: new Uint8Array(img.data.buffer),
  };
}
