// Q4_K step-through. Unpacks one real super-block the way ggml does
// (dequantize_row_q4_K / get_scale_min_k4), in float32, and checks the
// result against gguf-py's dequantize output stored in block.js.

const f32 = Math.fround;

function fp16(lo, hi) {
  const h = lo | (hi << 8);
  const s = h >> 15, e = (h >> 10) & 0x1f, m = h & 0x3ff;
  let v;
  if (e === 0) v = Math.pow(2, -14) * (m / 1024);
  else if (e === 31) v = m ? NaN : Infinity;
  else v = Math.pow(2, e - 15) * (1 + m / 1024);
  return { bits: h, s, e, m, value: f32(s ? -v : v) };
}

function unpack(B) {
  const d = fp16(B[0], B[1]), dmin = fp16(B[2], B[3]);
  const S = B.slice(4, 16), qs = B.slice(16, 144);
  const sc = [], mn = [];
  for (let j = 0; j < 8; j++) {
    if (j < 4) { sc[j] = S[j] & 63; mn[j] = S[j + 4] & 63; }
    else {
      sc[j] = (S[j + 4] & 0xf) | ((S[j - 4] >> 6) << 4);
      mn[j] = (S[j + 4] >> 4) | ((S[j] >> 6) << 4);
    }
  }
  const A = sc.map((s) => f32(d.value * s));
  const M = mn.map((m) => f32(dmin.value * m));
  const q = [], w = [], src = [];
  for (let i = 0; i < 256; i++) {
    const c = i >> 6, r = i & 63, k = c * 32 + (r & 31), high = r >= 32;
    q[i] = high ? qs[k] >> 4 : qs[k] & 0xf;
    const g = i >> 5;
    w[i] = f32(f32(A[g] * q[i]) - M[g]);
    src[i] = { byte: 16 + k, high, g };
  }
  return { d, dmin, sc, mn, A, M, q, w, src };
}

if (typeof module !== "undefined") module.exports = { unpack, fp16 };

// ---------------------------------------------------------------- UI
if (typeof document !== "undefined") {
  const BLK = window.Q4K_BLOCK;
  const B = BLK.bytes;
  const U = unpack(B);
  const exact = U.w.filter((v, i) => v === f32(BLK.ref[i])).length;

  const $ = (s) => document.querySelector(s);
  const hex = (b) => b.toString(16).padStart(2, "0");
  const bin = (b, n = 8) => b.toString(2).padStart(n, "0");
  const fmt = (v, p = 6) => (v < 0 ? "−" : "") + Math.abs(v).toFixed(p);
  const region = (i) => (i < 4 ? "dd" : i < 16 ? "sc" : "qs");

  // byte grid: each byte is two hex digits = two nibbles (high, low)
  const bytesEl = $("#bytes");
  const byteCells = B.map((b, i) => {
    const c = document.createElement("div");
    c.className = "byte " + region(i);
    c.innerHTML = `<span class="hi">${hex(b)[0]}</span><span class="lo">${hex(b)[1]}</span>`;
    c.title = `byte ${i} = 0x${hex(b)}`;
    bytesEl.appendChild(c);
    return c;
  });

  // weight grid: 16 x 16, two rows per sub-block
  const wEl = $("#weights");
  const maxAbs = Math.max(...U.w.map(Math.abs));
  const wCells = [];
  for (let i = 0; i < 256; i++) {
    if (i % 32 === 0) {
      const l = document.createElement("div");
      l.className = "glabel"; l.textContent = `sub-block ${i >> 5}`;
      wEl.appendChild(l);
    }
    const c = document.createElement("div");
    c.className = "w";
    c.dataset.i = i;
    c.addEventListener("click", () => { if (c.classList.contains("on")) select(i); });
    wEl.appendChild(c);
    wCells.push(c);
  }
  function paint(c, v) {
    const t = Math.min(1, Math.abs(v) / maxAbs);
    c.style.background = v >= 0 ? `rgba(25,113,194,${0.12 + 0.78 * t})` : `rgba(240,140,0,${0.12 + 0.78 * t})`;
  }

  let selected = 5;

  // ---- panel helpers
  const bitRow = (b, cls) => [...bin(b)].map((x, k) => `<span class="bit ${cls ? cls(7 - k) : ""}">${x}</span>`).join("");
  const fp16Panel = (name, f, i) => {
    const bits = bin(f.bits, 16);
    return `
      <div class="row mono">bytes ${i}–${i + 1}: <b>0x${hex(B[i])} 0x${hex(B[i + 1])}</b> (little-endian, so read as 0x${hex(B[i + 1])}${hex(B[i])})</div>
      <div class="bits16">
        <span class="bit s">${bits[0]}</span>
        ${[...bits.slice(1, 6)].map((x) => `<span class="bit e">${x}</span>`).join("")}
        ${[...bits.slice(6)].map((x) => `<span class="bit m">${x}</span>`).join("")}
      </div>
      <div class="legend mono"><span class="s">sign ${f.s}</span> <span class="e">exponent ${f.e}</span> <span class="m">mantissa ${f.m}</span></div>
      <div class="row mono">${name} = ${f.s ? "−" : "+"}2<sup>${f.e}−15</sup> × (1 + ${f.m}/1024)</div>
      <div class="big mono">${name} = ${f.value.toPrecision(6)}</div>`;
  };
  const scTable = (upto, showAM) => `
    <table class="tbl mono"><tr><th>j</th>${[...Array(8)].map((_, j) => `<th>${j}</th>`).join("")}</tr>
    <tr><td class="blue">sc</td>${U.sc.map((v, j) => `<td>${j < upto ? v : "·"}</td>`).join("")}</tr>
    <tr><td class="violet">m</td>${U.mn.map((v, j) => `<td>${j < upto ? v : "·"}</td>`).join("")}</tr>
    ${showAM ? `<tr class="sep"><td class="blue">A</td>${U.A.map((v) => `<td>${v.toFixed(4)}</td>`).join("")}</tr>
    <tr><td class="violet">B</td>${U.M.map((v) => `<td>${v.toFixed(4)}</td>`).join("")}</tr>` : ""}</table>`;

  function tracePanel(i) {
    const s = U.src[i], b = B[s.byte];
    return `
      <div class="row">weight <b class="mono">w${i}</b> is in sub-block <b>${s.g}</b>, and lives in the
      <b class="${s.high ? "violet" : "blue"}">${s.high ? "high" : "low"}</b> nibble of byte ${s.byte} (qs[${s.byte - 16}] = 0x${hex(b)}).</div>
      <div class="row mono">q = ${s.high ? `0x${hex(b)} >> 4` : `0x${hex(b)} & 0x0F`} = ${bin(U.q[i], 4)} = <b class="green">${U.q[i]}</b></div>
      <div class="row mono">A<sub>${s.g}</sub> = d × sc<sub>${s.g}</sub> = ${U.d.value.toPrecision(5)} × ${U.sc[s.g]} = ${U.A[s.g].toPrecision(6)}</div>
      <div class="row mono">B<sub>${s.g}</sub> = dmin × m<sub>${s.g}</sub> = ${U.dmin.value.toPrecision(5)} × ${U.mn[s.g]} = ${U.M[s.g].toPrecision(6)}</div>
      <div class="big mono">w${i} = A·q − B = ${U.A[s.g].toPrecision(6)}×${U.q[i]} − ${U.M[s.g].toPrecision(6)} = <span class="red">${U.w[i].toPrecision(6)}</span></div>
      <div class="row muted">gguf-py says ${f32(BLK.ref[i]).toPrecision(6)} ${U.w[i] === f32(BLK.ref[i]) ? "✓ identical" : "✗ differs"}</div>`;
  }

  // ---- steps. hl(i) -> classes for byte i; filled = weights shown
  const STEPS = [
    {
      t: "144 real bytes",
      p: `These are the raw bytes of one super-block from <code>${BLK.tensor}</code> in the official Qwen4-35B-A3B GGUF
          (block ${BLK.block} of ${BLK.n_blocks.toLocaleString()}). They hold 256 weights. Step through to turn them into floats.`,
      hl: () => "", panel: () => `<div class="row muted mono">${BLK.file}</div>`, filled: 0,
    },
    {
      t: "Four parts",
      p: `A Q4_K block is always laid out the same way: two fp16 numbers, 12 bytes of packed scales, then 128 bytes of 4-bit weights.`,
      hl: (i) => "tint", filled: 0,
      panel: () => `
        <div class="parts">
          <div><span class="chip dd"></span><b>d</b>, <b>dmin</b>: 2 + 2 bytes, two fp16 floats</div>
          <div><span class="chip sc"></span><b>scales</b>: 12 bytes, 8 scales + 8 mins (6-bit ints)</div>
          <div><span class="chip qs"></span><b>qs</b>: 128 bytes, 256 weights at 4 bits each</div>
        </div>
        <div class="big">144 × 8 ÷ 256 = <span class="red">4.5 bits per weight</span></div>`,
    },
    {
      t: "d, the scale of the scales",
      p: `The first two bytes are an fp16 float. It is the only real scale in the block; everything else is a small integer that multiplies it.`,
      hl: (i) => (i < 2 ? "tint on" : "dim"), filled: 0, panel: () => fp16Panel("d", U.d, 0),
    },
    {
      t: "dmin, the scale of the mins",
      p: `The next two bytes are another fp16, used for the offsets (mins) instead of the scales.`,
      hl: (i) => (i >= 2 && i < 4 ? "tint on" : "dim"), filled: 0, panel: () => fp16Panel("dmin", U.dmin, 2),
    },
    {
      t: "Scales and mins 0–3",
      p: `16 six-bit numbers need 96 bits = 12 bytes, so they're packed. The easy half: the low 6 bits of scale bytes 0–3 are sc<sub>0–3</sub>, and the low 6 bits of bytes 4–7 are m<sub>0–3</sub>.`,
      hl: (i) => (i >= 4 && i < 12 ? "tint on" : "dim"), filled: 0,
      panel: () => `
        ${[0, 1, 2, 3, 4, 5, 6, 7].map((k) => `<div class="bitline mono"><span class="lab">S${k}</span>${bitRow(B[4 + k], (bit) => (bit >= 6 ? "spare" : k < 4 ? "b6" : "v6"))}<span class="arrow">→ ${k < 4 ? `sc${k}` : `m${k - 4}`} = ${B[4 + k] & 63}</span></div>`).join("")}
        <div class="row muted">the top 2 bits of each byte (grey) are kept for later</div>
        ${scTable(4)}`,
    },
    {
      t: "Scales and mins 4–7",
      p: `The other half is spread out: the low 4 bits come from a nibble of bytes 8–11, and the high 2 bits are the spare top bits of bytes 0–7.`,
      hl: (i) => (i >= 4 && i < 16 ? "tint on" : "dim"), filled: 0,
      panel: () => `
        ${[4, 5, 6, 7].map((j) => {
          const lo = B[4 + j + 4], hs = B[4 + j - 4], hm = B[4 + j];
          return `<div class="row mono small">sc${j} = (S${j + 4} &amp; 0xF) | (S${j - 4} &gt;&gt; 6) &lt;&lt; 4 = ${bin(lo & 15, 4)} | <span class="orange">${bin(hs >> 6, 2)}</span>0000 = <b>${U.sc[j]}</b></div>
                  <div class="row mono small">m${j}&nbsp; = (S${j + 4} &gt;&gt; 4)&nbsp; | (S${j} &gt;&gt; 6) &lt;&lt; 4 = ${bin(lo >> 4, 4)} | <span class="orange">${bin(hm >> 6, 2)}</span>0000 = <b>${U.mn[j]}</b></div>`;
        }).join("")}
        ${scTable(8)}`,
    },
    {
      t: "One scale and one min per 32 weights",
      p: `Multiply out once per sub-block: A<sub>j</sub> = d × sc<sub>j</sub> and B<sub>j</sub> = dmin × m<sub>j</sub>. That's all the float setup there is.`,
      hl: (i) => (i < 16 ? "tint on" : "dim"), filled: 0, panel: () => scTable(8, true),
    },
    {
      t: "Low nibbles → w0 … w31",
      p: `Now the weights. Take the first 32 bytes of qs and keep only the low nibble of each (<code>q &amp; 0x0F</code>). That gives 32 integers 0–15: all of sub-block 0.`,
      hl: (i) => (i >= 16 && i < 48 ? "tint on lo-on" : "dim"), filled: 32,
      panel: () => `<div class="row mono">q = byte &amp; 0x0F</div><div class="row mono">w = A<sub>0</sub>·q − B<sub>0</sub></div>${tracePanel(selected = 5)}`,
    },
    {
      t: "High nibbles → w32 … w63",
      p: `Same 32 bytes, now the high nibbles (<code>q &gt;&gt; 4</code>). These are w32–w63, sub-block 1. So one byte holds two weights that are <b>32 apart</b>, not neighbours: one mask and one shift each give a whole sub-block that shares a scale.`,
      hl: (i) => (i >= 16 && i < 48 ? "tint on hi-on" : "dim"), filled: 64,
      panel: () => `<div class="row mono">q = byte &gt;&gt; 4</div><div class="row mono">w = A<sub>1</sub>·q − B<sub>1</sub></div>${tracePanel(selected = 37)}`,
    },
    {
      t: "All 256 weights",
      p: `Repeat for the other three 32-byte chunks and the block is done. <b>Click any weight</b> to trace it back to its byte, nibble and scales.`,
      hl: () => "tint", filled: 256,
      panel: () => `<div class="big">${exact} / 256 weights <span class="${exact === 256 ? "green" : "red"}">bit-identical</span> to gguf-py's dequantize</div>${tracePanel(selected)}`,
    },
  ];

  // ---- click sound: Kenney's "click_002" (CC0), see assets/sounds/LICENSE.md
  const clickEl = new Audio("../../assets/sounds/click.wav");
  clickEl.preload = "auto";
  const NOTE = { next: 1, back: 0.85, pick: 0.7 }; // relative loudness
  function tick(vol = NOTE.next) {
    try {
      const a = clickEl.cloneNode();
      a.volume = vol;
      const p = a.play();
      if (p && p.catch) p.catch(() => {});
    } catch (e) {}
  }
  let step = 0;
  const dots = $("#dots");
  STEPS.forEach((_, k) => {
    const d = document.createElement("button");
    d.className = "dot"; d.setAttribute("aria-label", `step ${k + 1}`);
    d.addEventListener("click", () => { if (k !== step) tick(k < step ? NOTE.back : NOTE.next); go(k); });
    dots.appendChild(d);
  });

  function highlightTrace(i) {
    byteCells.forEach((c) => c.classList.remove("trace", "trace-hi", "trace-lo"));
    wCells.forEach((c) => c.classList.remove("sel"));
    if (i == null) return;
    const s = U.src[i];
    byteCells[s.byte].classList.add("trace", s.high ? "trace-hi" : "trace-lo");
    wCells[i].classList.add("sel");
  }

  function select(i) {
    selected = i;
    tick(NOTE.pick);
    if (step < STEPS.length - 1) { go(STEPS.length - 1); return; }
    $("#panel").innerHTML = STEPS[step].panel();
    highlightTrace(i);
  }

  function go(k) {
    step = Math.max(0, Math.min(STEPS.length - 1, k));
    const S = STEPS[step];
    $("#stepno").textContent = `${step + 1} / ${STEPS.length}`;
    $("#title").textContent = S.t;
    $("#prose").innerHTML = S.p;
    byteCells.forEach((c, i) => {
      c.className = "byte " + region(i) + " " + S.hl(i);
    });
    wCells.forEach((c, i) => {
      const on = i < S.filled;
      c.classList.toggle("on", on);
      if (on) { paint(c, U.w[i]); c.title = `w${i} = ${U.w[i].toPrecision(6)}`; }
      else { c.style.background = ""; c.title = ""; }
    });
    $("#panel").innerHTML = S.panel();
    highlightTrace(S.filled > 0 ? selected : null);
    [...dots.children].forEach((d, j) => d.classList.toggle("cur", j === step));
    $("#prev").disabled = step === 0;
    $("#next").disabled = step === STEPS.length - 1;
  }

  const move = (k) => { if (k >= 0 && k < STEPS.length && k !== step) { tick(k < step ? NOTE.back : NOTE.next); go(k); } };
  $("#prev").addEventListener("click", () => move(step - 1));
  $("#next").addEventListener("click", () => move(step + 1));
  document.addEventListener("keydown", (e) => {
    if (e.key === "ArrowRight") move(step + 1);
    if (e.key === "ArrowLeft") move(step - 1);
  });
  go(0);
}
