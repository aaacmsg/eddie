/* EDDIE site: app detection, reveal-on-scroll, flow viewer, typing prompts, lightbox, copy buttons, scroll-spy. */
(() => {
  const params = new URLSearchParams(location.search);
  // The local launcher serves this site on :8500 and the app on :8501. ?app= overrides (e.g. Docker on another host).
  const APP_URL = (params.get("app") || localStorage.getItem("eddie_app") || "http://localhost:8501").replace(/\/$/, "");
  if (params.get("app")) localStorage.setItem("eddie_app", APP_URL);
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];

  /* ---------- is the app running? ---------- */
  let appUp = false;
  async function checkApp() {
    const ctl = new AbortController();
    const t = setTimeout(() => ctl.abort(), 1500);
    try {
      await fetch(APP_URL + "/_stcore/health", { mode: "no-cors", cache: "no-store", signal: ctl.signal });
      appUp = true; // an opaque response still means something answered
    } catch { appUp = false; }
    clearTimeout(t);
    $$("[data-app-status]").forEach(el => {
      el.querySelector(".status-dot")?.classList.toggle("on", appUp);
      const label = el.querySelector(".status-text");
      if (label) label.textContent = appUp ? "EDDIE está corriendo" : "EDDIE no está corriendo en este equipo";
    });
    $$("[data-open-app], [data-open-anyway]").forEach(a => (a.href = APP_URL));
  }
  checkApp();
  setInterval(checkApp, 8000);

  const modal = $("#start-modal");
  $$("[data-open-app]").forEach(a => a.addEventListener("click", e => {
    if (appUp || !modal) return; // let the link open the app
    e.preventDefault();
    $("#start-url") && ($("#start-url").textContent = APP_URL);
    modal.classList.add("open");
  }));
  $$("[data-close]").forEach(b => b.addEventListener("click", () => b.closest(".overlay").classList.remove("open")));
  $$(".overlay").forEach(o => o.addEventListener("click", e => { if (e.target === o) o.classList.remove("open"); }));
  document.addEventListener("keydown", e => { if (e.key === "Escape") $$(".overlay.open").forEach(o => o.classList.remove("open")); });

  /* ---------- reveal on scroll ---------- */
  const io = new IntersectionObserver(es => es.forEach(e => {
    if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); }
  }), { threshold: .12 });
  $$(".reveal").forEach(el => io.observe(el));

  /* ---------- card spotlight follows the cursor ---------- */
  $$(".card").forEach(c => c.addEventListener("pointermove", e => {
    const r = c.getBoundingClientRect();
    c.style.setProperty("--mx", `${e.clientX - r.left}px`);
    c.style.setProperty("--my", `${e.clientY - r.top}px`);
  }));

  /* ---------- typing prompts in the hero ---------- */
  const typing = $("#typing");
  if (typing) {
    const prompts = JSON.parse(typing.dataset.prompts);
    const out = typing.querySelector(".prompt");
    let i = 0, j = 0, del = false;
    const tick = () => {
      const p = prompts[i];
      out.textContent = p.slice(0, j);
      if (!del && j < p.length) { j++; setTimeout(tick, 38); }
      else if (!del) { del = true; setTimeout(tick, 1900); }
      else if (j > 0) { j--; setTimeout(tick, 14); }
      else { del = false; i = (i + 1) % prompts.length; setTimeout(tick, 300); }
    };
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches) tick(); else out.textContent = prompts[0];
  }

  /* ---------- flow viewer ---------- */
  const steps = $$(".steps li");
  if (steps.length) {
    const img = $("#step-img"), title = $("#step-title"), text = $("#step-text"), view = $(".step-view");
    let cur = 0, timer;
    const show = (k, user) => {
      cur = k;
      steps.forEach((s, n) => s.classList.toggle("on", n === k));
      const s = steps[k].dataset;
      img.src = s.img; img.alt = s.title; title.textContent = s.title; text.textContent = s.text;
      view.classList.remove("fade-swap"); void view.offsetWidth; view.classList.add("fade-swap");
      if (user) clearInterval(timer);
    };
    steps.forEach((s, k) => s.addEventListener("click", () => show(k, true)));
    show(0);
    const flowIo = new IntersectionObserver(es => {
      if (es[0].isIntersecting && !timer) timer = setInterval(() => show((cur + 1) % steps.length), 4200);
    }, { threshold: .4 });
    flowIo.observe(view);
  }

  /* ---------- lightbox ---------- */
  const lb = $("#lightbox");
  if (lb) $$("[data-zoom], .media img, figure img, #step-img").forEach(im => im.addEventListener("click", () => {
    lb.querySelector("img").src = im.src; lb.classList.add("open");
  }));

  /* ---------- copy buttons ---------- */
  $$("pre").forEach(pre => {
    const b = document.createElement("button");
    b.className = "copy"; b.textContent = "Copiar";
    b.addEventListener("click", async () => {
      const code = [...pre.childNodes].filter(n => n !== b).map(n => n.textContent).join("").trim();
      try { await navigator.clipboard.writeText(code); b.textContent = "¡Copiado!"; b.classList.add("done"); }
      catch { b.textContent = "Selecciona y copia"; }
      setTimeout(() => { b.textContent = "Copiar"; b.classList.remove("done"); }, 1600);
    });
    pre.appendChild(b);
  });

  /* ---------- scroll-spy for docs TOC and nav ---------- */
  const tocLinks = $$(".toc a[href^='#']");
  if (tocLinks.length) {
    const map = new Map(tocLinks.map(a => [a.getAttribute("href").slice(1), a]));
    const spy = new IntersectionObserver(es => es.forEach(e => {
      if (e.isIntersecting) { tocLinks.forEach(a => a.classList.remove("on")); map.get(e.target.id)?.classList.add("on"); }
    }), { rootMargin: "-20% 0px -70% 0px" });
    map.forEach((_a, id) => { const el = document.getElementById(id); if (el) spy.observe(el); });
  }
  const page = document.body.dataset.page;
  $$(".nav-links a[data-page]").forEach(a => a.classList.toggle("active", a.dataset.page === page));
})();
