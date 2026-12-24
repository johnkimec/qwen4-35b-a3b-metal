// How Qwen4-35B-A3B guesses the next word, one picture per step.
(() => {
  const $ = (id) => document.getElementById(id);
  const walk = $("walk");
  const words = [...walk.querySelectorAll(".sentence span:not(.blank)")];
  const blank = walk.querySelector(".blank");

  const many = (n, make) => Array.from({ length: n }, (_, i) => make(i)).join("");

  // The odds are the model's own for this sentence (llama.cpp, Q4_K_M file, no chat format).
  // "a blank line" adds up its three spellings of ___.
  const ODDS = [["Paris", 23], ["a blank line ___", 21], ["known", 11], ["located", 4], ["a", 4]];

  // lit: which words are highlighted, by position.
  const STEPS = [
    {
      t: "What comes next?",
      p: "A language model does one thing over and over. It reads the text so far and guesses the next piece.",
      lit: [],
      pic: () => `<div class="card">You'd say "Paris". How does the model get there?</div>`,
    },
    {
      tag: "tokens and embeddings",
      t: "Words become numbers",
      p: "The model can't read letters. The text is cut into pieces called tokens, and each one is swapped for a list of 2,048 numbers, a bit like coordinates on a map of meanings.",
      lit: [4],
      pic: () => `<div class="cells">${many(64, (i) => `<i style="opacity:${0.15 + ((i * 37) % 17) / 20}"></i>`)}</div>
        <div class="note">64 of the 2,048 numbers for "is"</div>`,
    },
    {
      tag: "gated residual, 4 streams",
      t: "It keeps four copies",
      p: "The list is copied into four streams that run through the whole model. Small gates blend them before each job and decide what gets written back, so early findings are less likely to be painted over.",
      lit: [4],
      pic: () => `<div class="streams">${many(4, () => "<i></i>")}</div>
        <div class="note">four lists of 2,048 numbers</div>`,
    },
    {
      tag: "Gated DeltaNet, 30 layers",
      t: "It checks its notes",
      p: "Most of the time the model doesn't reread the text. It keeps a short set of notes and adds each new word to them. The notes never get longer, so long texts stay cheap.",
      lit: [4],
      pic: () => `<div class="card">notes so far<br>"something about a capital, and France"</div>
        <div class="note">the real notes are numbers, this is what they stand for</div>`,
    },
    {
      tag: "Qwen Sparse Attention (QSA), 10 layers",
      t: "Sometimes it rereads",
      p: "Notes lose details. So every fourth layer goes back to the actual words. On a long text it picks up to 512 blocks of 4 tokens that look relevant, plus the newest ones, instead of rereading it all.",
      lit: [1, 3],
      pic: () => `<div class="card">"capital" and "France" matter most here</div>
        <div class="note">an example of what it is after, not a measurement</div>`,
    },
    {
      tag: "n-gram embeddings, added at layer 2",
      t: "It looks up familiar phrases",
      p: "The model also carries a huge lookup table. The last couple of words point to entries in it, the way you'd finish a phrase you've heard a thousand times.",
      lit: [2, 3, 4],
      pic: () => `<div class="row"><div class="card">"France is"</div><div class="card">"of France is"</div></div>
        <div class="note">↓ looked up, not worked out ↓</div>`,
    },
    {
      tag: "mixture of experts (MoE)",
      t: "It asks a few specialists",
      p: "Each layer has 256 small \"experts\". Only 8 of them are picked for this word, plus one that always helps. Skipping the rest saves a lot of work.",
      lit: [4],
      pic: () => `<div class="experts">${many(256, (i) => `<i class="${[9, 44, 70, 101, 138, 175, 203, 240].includes(i) ? "pick" : ""}"></i>`)}</div>
        <div class="note">8 of 256 light up, and which 8 changes from word to word</div>`,
    },
    {
      tag: "3 DeltaNet layers, then 1 QSA, ten times",
      t: "Then it does that 40 times",
      p: "These steps are stacked into 40 layers. Each layer refines what the one before it worked out. Blue layers use notes, purple ones reread.",
      lit: [],
      pic: () => `<div class="stack">${many(40, (i) => `<i class="${i % 4 === 3 ? "q" : ""}" style="animation-delay:${i * 40}ms"></i>`)}</div>`,
    },
    {
      tag: "output head, 248,320 scores",
      t: "It makes its guess",
      p: "At the end every possible next piece gets a score. \"Paris\" comes out on top, so it goes in the blank. Then the whole thing starts again for the next word.",
      lit: [],
      pic: () => `<div class="bars">${ODDS.map(([w, v], i) => `<b>${w}</b><span><i class="${i ? "" : "top"}" style="display:block;width:${(v / ODDS[0][1]) * 100}%"></i></span><span>${v}%</span>`).join("")}</div>
        <div class="note">the rest is spread over many other choices</div>`,
    },
  ];

  STEPS.forEach(() => $("dots").appendChild(document.createElement("i")));
  let step = 0;

  function go(k) {
    step = Math.max(0, Math.min(STEPS.length - 1, k));
    const s = STEPS[step];
    const last = step === STEPS.length - 1;
    words.forEach((w, i) => w.classList.toggle("lit", s.lit.includes(i)));
    blank.textContent = last ? "Paris" : "\u00a0";
    blank.classList.toggle("done", last);
    $("pic").innerHTML = s.pic();
    $("walk-tag").textContent = s.tag || "Qwen4-35B-A3B";
    $("walk-title").textContent = s.t;
    $("walk-text").textContent = s.p;
    [...$("dots").children].forEach((d, i) => d.classList.toggle("cur", i === step));
    $("prev").disabled = step === 0;
    $("next").textContent = last ? "start over" : "next →";
  }

  $("prev").addEventListener("click", () => go(step - 1));
  $("next").addEventListener("click", () => go(step === STEPS.length - 1 ? 0 : step + 1));
  walk.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
    e.preventDefault();
    go(step + (e.key === "ArrowRight" ? 1 : -1));
  });
  go(0);
})();
