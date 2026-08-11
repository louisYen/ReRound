(() => {
  const config = window.REROUND_SITE || {};

  const paperLink = document.getElementById("paper-link");
  const paperLabel = document.getElementById("paper-label");
  if (config.paperUrl && !config.paperUrl.includes("REPLACE")) {
    paperLink.href = config.paperUrl;
    paperLink.target = "_blank";
    paperLink.rel = "noreferrer";
    paperLink.setAttribute("aria-disabled", "false");
    paperLabel.textContent = "Paper";
  } else {
    paperLink.addEventListener("click", (event) => event.preventDefault());
  }

  [document.getElementById("code-link"), document.getElementById("footer-code-link")].forEach((link) => {
    if (link && config.codeUrl) link.href = config.codeUrl;
  });

  document.querySelectorAll("[data-scroll]").forEach((button) => {
    button.addEventListener("click", () => document.getElementById(button.dataset.scroll)?.scrollIntoView({ behavior: "smooth" }));
  });

  const decisionCard = document.querySelector(".decision-card");
  const modeButtons = document.querySelectorAll(".mode-button");
  const kicker = document.getElementById("readout-kicker");
  const readout = document.getElementById("readout-text");
  const value = document.getElementById("decision-value");

  const setMode = (mode) => {
    decisionCard.dataset.mode = mode;
    modeButtons.forEach((button) => button.classList.toggle("active", button.dataset.mode === mode));
    if (mode === "reround") {
      kicker.textContent = "REROUND";
      readout.textContent = "The reconstruction points across the midpoint, so ReRound revisits the ambiguous choice.";
      value.textContent = "2";
    } else {
      kicker.textContent = "ROUND-TO-NEAREST";
      readout.textContent = "1.48 is slightly closer to the floor, so RTN rounds down.";
      value.textContent = "1";
    }
  };
  modeButtons.forEach((button) => button.addEventListener("click", () => setMode(button.dataset.mode)));
  setMode("rtn");

  const video = document.getElementById("reround-video");
  const source = document.getElementById("animation-source");
  const placeholder = document.getElementById("video-placeholder");
  if (config.animationUrl) {
    source.src = config.animationUrl;
    video.load();
  }
  const showVideoFallback = () => {
    video.hidden = true;
    placeholder.hidden = false;
  };
  video.addEventListener("error", showVideoFallback, true);
  source.addEventListener("error", showVideoFallback);

  const arxivId = config.arxivId && !config.arxivId.includes("REPLACE") ? config.arxivId : "XXXX.XXXXX";
  const bibtex = `@article{hsieh2026reround,\n  title={ReRound: Reconstructive Rounding to Resolve Midpoint Ambiguity in Calibration-Free LLM Quantization},\n  author={Hsieh, He-Yen and Kung, H. T.},\n  journal={arXiv preprint arXiv:${arxivId}},\n  year={2026}\n}`;
  document.getElementById("bibtex").textContent = bibtex;

  const copyButton = document.getElementById("copy-bib");
  copyButton.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(bibtex);
      copyButton.textContent = "Copied";
      setTimeout(() => (copyButton.textContent = "Copy BibTeX"), 1500);
    } catch {
      copyButton.textContent = "Select + copy";
    }
  });

  const observer = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (entry.isIntersecting) {
        entry.target.classList.add("visible");
        observer.unobserve(entry.target);
      }
    });
  }, { threshold: 0.08 });
  document.querySelectorAll(".reveal").forEach((el) => observer.observe(el));
})();
