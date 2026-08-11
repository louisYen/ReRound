(() => {
  const config = window.REROUND_SITE || {};

  // Paper / code links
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
    [codeButton, footerCode].forEach((el) => { if (el) el.href = config.codeUrl; });
  }

  // Local animation file (recommended for GitHub Pages)
  const video = document.getElementById('reroundVideo');
  const videoPlaceholder = document.getElementById('videoPlaceholder');
  const animationUrl = config.animationUrl || 'assets/reround-animation.mp4';

  if (video) {
    video.src = animationUrl;
    video.addEventListener('loadedmetadata', () => {
      video.hidden = false;
      if (videoPlaceholder) videoPlaceholder.hidden = true;
    });
    video.addEventListener('error', () => {
      video.hidden = true;
      if (videoPlaceholder) videoPlaceholder.hidden = false;
    });
  }

  // BibTeX
  const bibtexCode = document.getElementById('bibtexCode');
  const copyButton = document.getElementById('copyBibtex');
  const arxivId = (config.arxivId || '').trim();
  const journal = arxivId ? `arXiv preprint arXiv:${arxivId}` : 'arXiv preprint arXiv:';
  if (bibtexCode) {
    bibtexCode.textContent = `@article{HsiehK26,\n  title   = {ReRound: Reconstructive Rounding to Resolve Midpoint Ambiguity in Calibration-Free LLM Quantization},\n  author  = {He-Yen Hsieh and H. T. Kung},\n  journal = {${journal}},\n  year    = {2026}\n}`;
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

  // Intuition story
  const story = [
    {
      image: 'assets/Rounding_Path.png',
      alt: 'Two paths whose first segments are 0.48 km and 0.52 km',
      title: 'The nearby choice looks obvious.',
      caption: 'If all you know is 0.48 km versus 0.52 km, the left path feels like the natural choice.'
    },
    {
      image: 'assets/Local_not_Ideal.png',
      alt: 'The locally shorter path later becomes a difficult mountain route',
      title: 'Then you see more of the route.',
      caption: 'The shorter first segment does not guarantee the better path. That small local difference was not enough to make the full decision.'
    },
    {
      image: 'assets/Prior_Knowledge.png',
      alt: 'A wider view of the landscape reveals how the routes continue',
      title: 'A wider view gives you another clue.',
      caption: 'Once you know more about the landscape, you can make a better-informed choice. ReRound gets this extra clue from a learned prior over the model\'s weights.'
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
    }, 120);
  }

  image?.addEventListener('error', () => { image.hidden = true; if (missing) missing.hidden = false; });
  image?.addEventListener('load', () => { image.hidden = false; if (missing) missing.hidden = true; });

  function stopStory() {
    if (!timer) return;
    clearInterval(timer);
    timer = null;
    play.innerHTML = '<span class="play-symbol">▶</span> Play story';
  }
  function startStory() {
    if (timer) return;
    play.innerHTML = '<span class="play-symbol">❚❚</span> Pause';
    timer = setInterval(() => setStoryStep(current + 1), 3200);
  }

  prev?.addEventListener('click', () => { stopStory(); setStoryStep(current - 1); });
  next?.addEventListener('click', () => { stopStory(); setStoryStep(current + 1); });
  dots.forEach((dot, i) => dot.addEventListener('click', () => { stopStory(); setStoryStep(i); }));
  play?.addEventListener('click', () => (timer ? stopStory() : startStory()));
})();
