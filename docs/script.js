(() => {
  const config = window.REROUND_SITE || {};

  // ---------- Links / paper ----------
  const paperButton = document.getElementById('paperButton');
  const footerPaper = document.getElementById('footerPaper');
  const codeButton = document.getElementById('codeButton');
  const footerCode = document.getElementById('footerCode');

  if (config.paperUrl) {
    [paperButton, footerPaper].forEach((el) => {
      if (!el) return;
      el.href = config.paperUrl;
      el.target = '_blank';
      el.rel = 'noreferrer';
      el.removeAttribute('aria-disabled');
    });
  }

  if (config.codeUrl) {
    [codeButton, footerCode].forEach((el) => {
      if (!el) return;
      el.href = config.codeUrl;
    });
  }

  // ---------- Animation ----------
  const video = document.getElementById('reroundVideo');
  const animationExternal = document.getElementById('animationExternal');
  if (config.animationUrl) {
    video.src = config.animationUrl;
    animationExternal.href = config.animationUrl;
  }

  // ---------- BibTeX ----------
  const bibtexCode = document.getElementById('bibtexCode');
  const copyButton = document.getElementById('copyBibtex');
  const arxivId = config.arxivId || 'XXXX.XXXXX';
  if (bibtexCode) {
    bibtexCode.textContent = `@article{hsieh2026reround,\n  author       = {He-Yen Hsieh and\n                  H. T. Kung},\n  title        = {ReRound: Reconstructive Rounding to Resolve Midpoint Ambiguity in Calibration-Free LLM Quantization},\n  journal      = {arXiv preprint arXiv:${arxivId}},\n  year         = {2026}\n}`;
  }

  copyButton?.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(bibtexCode.textContent);
      copyButton.textContent = 'Copied';
      setTimeout(() => (copyButton.textContent = 'Copy'), 1400);
    } catch {
      copyButton.textContent = 'Select & copy';
    }
  });

  // ---------- Intuition story ----------
  const story = [
    {
      image: 'assets/Rounding_Path.png',
      alt: 'Rounding path analogy: two nearby path choices',
      title: 'Local distance suggests an obvious choice.',
      caption: 'A slightly shorter path naturally looks like the easier choice.'
    },
    {
      image: 'assets/Local_not_Ideal.png',
      alt: 'Rounding path analogy: the locally shorter path is not ideal overall',
      title: 'The local choice can be misleading.',
      caption: 'Once more of the route is revealed, the locally shorter path may not be the better route overall.'
    },
    {
      image: 'assets/Prior_Knowledge.png',
      alt: 'Rounding path analogy: prior knowledge of the wider landscape',
      title: 'Use knowledge of the wider landscape.',
      caption: 'Prior knowledge provides additional information for the choice. ReRound uses a learned prior in the same spirit.'
    }
  ];

  const image = document.getElementById('storyImage');
  const missing = document.getElementById('storyMissing');
  const stepLabel = document.getElementById('storyStep');
  const title = document.getElementById('storyTitle');
  const caption = document.getElementById('storyCaption');
  const prev = document.getElementById('storyPrev');
  const next = document.getElementById('storyNext');
  const play = document.getElementById('storyPlay');
  const dots = [...document.querySelectorAll('.story-dot')];

  let current = 0;
  let timer = null;

  function setStoryStep(index) {
    current = (index + story.length) % story.length;
    const item = story[current];

    image.classList.add('is-changing');
    setTimeout(() => {
      image.src = item.image;
      image.alt = item.alt;
      stepLabel.textContent = `STEP ${current + 1} OF ${story.length}`;
      title.textContent = item.title;
      caption.textContent = item.caption;
      dots.forEach((dot, i) => dot.classList.toggle('active', i === current));
      image.classList.remove('is-changing');
    }, 130);
  }

  image?.addEventListener('error', () => {
    image.hidden = true;
    missing.hidden = false;
  });

  image?.addEventListener('load', () => {
    image.hidden = false;
    missing.hidden = true;
  });

  prev?.addEventListener('click', () => {
    stopStory();
    setStoryStep(current - 1);
  });

  next?.addEventListener('click', () => {
    stopStory();
    setStoryStep(current + 1);
  });

  dots.forEach((dot, i) => {
    dot.addEventListener('click', () => {
      stopStory();
      setStoryStep(i);
    });
  });

  function startStory() {
    if (timer) return;
    play.innerHTML = '<span class="play-symbol">❚❚</span> Pause';
    timer = setInterval(() => setStoryStep(current + 1), 3000);
  }

  function stopStory() {
    if (!timer) return;
    clearInterval(timer);
    timer = null;
    play.innerHTML = '<span class="play-symbol">▶</span> Play story';
  }

  play?.addEventListener('click', () => (timer ? stopStory() : startStory()));

  // Keyboard support when focus is inside the story controls.
  document.querySelector('.story-card')?.addEventListener('keydown', (event) => {
    if (event.key === 'ArrowRight') {
      stopStory();
      setStoryStep(current + 1);
    } else if (event.key === 'ArrowLeft') {
      stopStory();
      setStoryStep(current - 1);
    }
  });
})();
