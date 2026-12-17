// State Management
let selectedAnime = null;
let searchTimeout = null;
let searchVersion = 0;
let activeMode = 'mal'; // 'mal' or 'quiz'

// Default Manual Configuration
let customPersona = {
  user_history_size: "10-50",
  user_completion_rate: "medium",
  user_avr_drop_ep: "midway",
  drops_slow_start: 0,
  length_tolerance: "long",
  status_preference: "completed"
};

const PERSONA_PRESETS = {
  balanced: {
    user_history_size: "10-50",
    user_completion_rate: "medium",
    user_avr_drop_ep: "midway",
    drops_slow_start: 0,
    length_tolerance: "long",
    status_preference: "completed"
  },
  early: {
    user_history_size: "10-50",
    user_completion_rate: "low",
    user_avr_drop_ep: "early",
    drops_slow_start: 1,
    length_tolerance: "short",
    status_preference: "completed"
  },
  binge: {
    user_history_size: "50+",
    user_completion_rate: "high",
    user_avr_drop_ep: "late",
    drops_slow_start: 0,
    length_tolerance: "long",
    status_preference: "completed"
  },
  critical: {
    user_history_size: "50+",
    user_completion_rate: "low",
    user_avr_drop_ep: "early",
    drops_slow_start: 1,
    length_tolerance: "medium",
    status_preference: "completed"
  }
};

// UI Elements
const animeSearch = document.getElementById('anime-search');
const searchResults = document.getElementById('search-results');
const searchSpinner = document.getElementById('search-spinner');
const selectedPreview = document.getElementById('selected-anime-preview');
const clearBtn = document.getElementById('clear-selection');
const predictForm = document.getElementById('predict-form');
const malUsername = document.getElementById('mal-username');
const predictBtn = document.getElementById('predict-btn');
const errorMessage = document.getElementById('error-message');

const emptyState = document.getElementById('empty-state');
const resultDisplay = document.getElementById('result-display');
const loadingOverlay = document.getElementById('loading-overlay');

// Tabs
const tabMal = document.getElementById('tab-mal');
const tabQuiz = document.getElementById('tab-quiz');
const malSection = document.getElementById('mal-input-section');
const quizSection = document.getElementById('quiz-input-section');

// Persona Modal
const personaModal = document.getElementById('persona-modal');
const openQuizBtn = document.getElementById('open-quiz-btn');
const closeModalBtn = document.getElementById('close-modal-btn');
const cancelQuizBtn = document.getElementById('cancel-quiz-btn');
const saveQuizBtn = document.getElementById('save-quiz-btn');
const personaSummaryTitle = document.getElementById('persona-summary-title');
const personaSummaryTraits = document.getElementById('persona-summary-traits');
const appContainer = document.querySelector('.app-container');

// Mode Selection
tabMal.addEventListener('click', () => {
  activeMode = 'mal';
  tabMal.setAttribute('aria-pressed', 'true');
  tabQuiz.setAttribute('aria-pressed', 'false');
  tabMal.classList.add('active');
  tabQuiz.classList.remove('active');
  malSection.classList.remove('hidden');
  quizSection.classList.add('hidden');
  hideError();
  checkFormValidity();
});

tabQuiz.addEventListener('click', () => {
  activeMode = 'quiz';
  tabMal.setAttribute('aria-pressed', 'false');
  tabQuiz.setAttribute('aria-pressed', 'true');
  tabQuiz.classList.add('active');
  tabMal.classList.remove('active');
  quizSection.classList.remove('hidden');
  malSection.classList.add('hidden');
  hideError();
  checkFormValidity();
});

// Modal Dialog
function openModal() {
  personaModal.classList.remove('hidden');
  appContainer.inert = true;
  closeModalBtn.focus();
  document.querySelectorAll('.modal-options-grid').forEach(grid => {
    const field = grid.getAttribute('data-field');
    const val = String(customPersona[field]);
    grid.querySelectorAll('.option-btn').forEach(opt => {
      opt.setAttribute('aria-pressed', String(opt.dataset.val === val));
      if (opt.getAttribute('data-val') === val) {
        opt.classList.add('selected');
      } else {
        opt.classList.remove('selected');
      }
    });
  });
}

function closeModal() {
  personaModal.classList.add('hidden');
  appContainer.inert = false;
  openQuizBtn.focus();
}

personaModal.addEventListener('keydown', event => {
  if (event.key === 'Escape') {
    event.preventDefault();
    closeModal();
  } else if (event.key === 'Tab') {
    if (event.shiftKey && document.activeElement === closeModalBtn) {
      event.preventDefault();
      saveQuizBtn.focus();
    } else if (!event.shiftKey && document.activeElement === saveQuizBtn) {
      event.preventDefault();
      closeModalBtn.focus();
    }
  }
});

openQuizBtn.addEventListener('click', openModal);
closeModalBtn.addEventListener('click', closeModal);
cancelQuizBtn.addEventListener('click', closeModal);

personaModal.addEventListener('click', (e) => {
  if (e.target === personaModal) closeModal();
});

document.querySelectorAll('.option-btn').forEach(opt => {
  opt.addEventListener('click', function() {
    const parent = this.closest('.modal-options-grid');
    parent.querySelectorAll('.option-btn').forEach(option => {
      option.classList.toggle('selected', option === this);
      option.setAttribute('aria-pressed', String(option === this));
    });
  });
});

saveQuizBtn.addEventListener('click', () => {
  document.querySelectorAll('.modal-options-grid').forEach(grid => {
    const field = grid.getAttribute('data-field');
    const selectedOpt = grid.querySelector('.option-btn.selected');
    if (selectedOpt) {
      const val = selectedOpt.getAttribute('data-val');
      customPersona[field] = field === 'drops_slow_start' ? parseInt(val, 10) : val;
    }
  });

  document.querySelectorAll('.preset-btn').forEach(btn => {
    const preset = PERSONA_PRESETS[btn.dataset.preset];
    btn.classList.toggle('active', Object.keys(preset).every(key => preset[key] === customPersona[key]));
  });
  updatePersonaSummaryUI();
  closeModal();
  checkFormValidity();
});

function updatePersonaSummaryUI() {
  const expLabel = customPersona.user_history_size === '50+' ? 'Extensive' : (customPersona.user_history_size === '<10' ? 'Introductory' : 'Moderate History');
  const compLabel = customPersona.user_completion_rate === 'high' ? 'High Retention' : (customPersona.user_completion_rate === 'low' ? 'Selective' : 'Balanced Completion');
  const dropLabel = customPersona.user_avr_drop_ep === 'early' ? '3-Episode Rule' : (customPersona.user_avr_drop_ep === 'late' ? 'Late Series' : 'Mid-Season');

  personaSummaryTitle.textContent = `${expLabel} Profile`;
  personaSummaryTraits.textContent = `${expLabel} | ${compLabel} | ${dropLabel}`;
}

// Preset buttons
document.querySelectorAll('.preset-btn').forEach(btn => {
  btn.addEventListener('click', function() {
    document.querySelectorAll('.preset-btn').forEach(b => b.classList.remove('active'));
    this.classList.add('active');
    const presetKey = this.getAttribute('data-preset');
    if (PERSONA_PRESETS[presetKey]) {
      customPersona = { ...PERSONA_PRESETS[presetKey] };
      updatePersonaSummaryUI();
      checkFormValidity();
    }
  });
});

// A newer lookup supersedes older results from typing or thumbnails.
function resetSearch() {
  clearTimeout(searchTimeout);
  searchResults.classList.add('hidden');
  searchSpinner.classList.add('hidden');
  return ++searchVersion;
}

async function searchTitles(title, version, selectFirst, malId) {
  try {
    const response = await fetch(`/search_anime?q=${encodeURIComponent(title)}`);
    if (!response.ok) throw new Error('Title search is unavailable.');
    const { data } = await response.json();
    if (version !== searchVersion) return;
    if (selectFirst && data.length) {
      const match = data.find(anime => !anime.kitsu_id && String(anime.mal_id) === malId)
        || data.find(anime => anime.title.toLowerCase() === title.toLowerCase());
      selectAnime(match || data[0]);
    } else {
      renderSearchResults(data);
    }
  } catch {
    if (version === searchVersion) showError('Title search is unavailable. Try again.');
  } finally {
    if (version === searchVersion) searchSpinner.classList.add('hidden');
  }
}

function selectAnimeByTitle(title, malId) {
  if (!title) return;
  const version = resetSearch();
  clearSelection(false);
  animeSearch.value = title;
  searchSpinner.classList.remove('hidden');
  searchTitles(title, version, true, malId);
}

document.querySelectorAll('.quick-thumb-btn').forEach(btn => {
  btn.addEventListener('click', () => selectAnimeByTitle(btn.dataset.title, btn.dataset.malId));
});

animeSearch.addEventListener('input', () => {
  const query = animeSearch.value.trim();
  const version = resetSearch();
  if (selectedAnime && query !== selectedAnime.title) clearSelection(false);
  if (query.length < 2) return;
  searchSpinner.classList.remove('hidden');
  searchTimeout = setTimeout(() => searchTitles(query, version, false), 260);
});

document.addEventListener('click', (e) => {
  if (!animeSearch.contains(e.target) && !searchResults.contains(e.target)) {
    searchResults.classList.add('hidden');
  }
});

function renderSearchResults(results) {
  searchResults.innerHTML = '';
  
  if (!results || results.length === 0) {
    searchResults.innerHTML = '<li class="search-result-item"><span class="search-result-title">No matching anime found</span></li>';
  } else {
    results.forEach(anime => {
      const li = document.createElement('li');
      li.className = 'search-result-item';
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'search-result-btn';
      const image = document.createElement('img');
      image.className = 'search-result-img';
      image.alt = '';
      const poster = anime.images?.jpg?.small_image_url || anime.images?.jpg?.image_url;
      if (poster) {
        image.src = poster;
        button.append(image);
      }
      const info = document.createElement('span');
      info.className = 'search-result-text';
      const title = document.createElement('strong');
      title.textContent = anime.title;
      const details = document.createElement('span');
      details.className = 'search-result-year';
      details.textContent = `${anime.year || 'TV'} · ${anime.episodes || '?'} eps · Score ${anime.score?.toFixed(1) ?? '—'}`;
      info.append(title, details);
      button.append(info);
      button.addEventListener('click', () => {
        selectAnime(anime);
        animeSearch.focus();
      });
      li.append(button);
      searchResults.appendChild(li);
    });
  }
  
  searchResults.classList.remove('hidden');
}

// Anime Selection
function selectAnime(anime) {
  resetSearch();
  emptyState.classList.remove('hidden');
  resultDisplay.classList.add('hidden');
  selectedAnime = { ...anime };
  animeSearch.value = anime.title;
  searchResults.classList.add('hidden');
  hideError();

  const selectedTitle = anime.title.trim().toLowerCase();
  document.querySelectorAll('.quick-thumb-btn').forEach(btn => {
    const matches = selectedTitle === btn.dataset.title.toLowerCase()
      || (!anime.kitsu_id && String(anime.mal_id) === btn.dataset.malId);
    btn.classList.toggle('selected', matches);
    btn.setAttribute('aria-pressed', String(matches));
  });
  
  const posterEl = document.getElementById('preview-poster');
  const posterUrl = anime.images?.jpg?.large_image_url || anime.images?.jpg?.image_url;
  
  posterEl.classList.toggle('hidden', !posterUrl);
  if (posterUrl) posterEl.src = posterUrl;
  const titleEl = document.getElementById('preview-title');
  titleEl.textContent = anime.title;
  titleEl.setAttribute('title', anime.title);

  document.getElementById('preview-year').textContent = anime.year || 'TV';
  document.getElementById('preview-episodes').textContent = anime.episodes || '—';
  document.getElementById('preview-score').textContent = anime.score ? anime.score.toFixed(1) : '—';
  
  const previewTags = document.getElementById('preview-tags');
  if (previewTags) {
    previewTags.innerHTML = '';
    const genres = anime.genres || [];
    genres.slice(0, 4).forEach(g => {
      const gName = typeof g === 'object' ? g.name : g;
      const span = document.createElement('span');
      span.className = 'tag';
      span.textContent = gName;
      previewTags.appendChild(span);
    });
  }

  const badgeText = document.getElementById('dataset-badge-text');
  if (badgeText) {
    badgeText.textContent = anime.in_dataset ? 'SIGNAL: ARCHIVE' : 'SIGNAL: LIVE CATALOG';
  }

  selectedPreview.classList.remove('hidden');
  checkFormValidity();
  resetEpisodePreview();
  loadAnimeDetails(selectedAnime);
}

function clearSelection(clearInput = true) {
  selectedAnime = null;
  animeDetailsRequest?.abort();
  resetEpisodePreview();
  animeDetailsContent.classList.add('hidden');
  animeDetailsStatus.textContent = animeDetailsPrompt;
  if (clearInput) animeSearch.value = '';
  selectedPreview.classList.add('hidden');
  
  document.querySelectorAll('.quick-thumb-btn').forEach(b => {
    b.classList.remove('selected');
    b.setAttribute('aria-pressed', 'false');
  });
  emptyState.classList.remove('hidden');
  resultDisplay.classList.add('hidden');
  hideError();
  checkFormValidity();
}

clearBtn.addEventListener('click', () => {
  resetSearch();
  clearSelection();
  animeSearch.focus();
});

malUsername.addEventListener('input', checkFormValidity);

function checkFormValidity() {
  if (!selectedAnime) {
    predictBtn.disabled = true;
    return;
  }

  if (activeMode === 'mal') {
    predictBtn.disabled = malUsername.value.trim().length === 0;
  } else {
    predictBtn.disabled = false;
  }
}

function showError(msg) {
  errorMessage.textContent = msg;
  errorMessage.classList.remove('hidden');
}

function hideError() {
  errorMessage.classList.add('hidden');
}

// Prediction Form Submission
predictForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  if (!selectedAnime) return;
  const requestedAnime = selectedAnime;

  predictBtn.disabled = true;
  hideError();
  loadingOverlay.classList.remove('hidden');

  try {
    const payload = { anime_data: selectedAnime };

    if (activeMode === 'mal') {
      payload.mal_username = malUsername.value.trim();
    } else {
      payload.custom_user_features = customPersona;
    }

    const response = await fetch('/predict_user_anime', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.error || 'Prediction calculation failed');
    }

    loadingOverlay.classList.add('hidden');
    if (selectedAnime === requestedAnime) renderPrediction(data);

  } catch (err) {
    loadingOverlay.classList.add('hidden');
    showError(err.message);
  } finally {
    predictBtn.disabled = false;
    checkFormValidity();
  }
});

let predictionMetricsReceived = false;

function renderModelMetrics(metrics) {
  if (!metrics?.model_name || !Number.isFinite(metrics.mae) || !Number.isFinite(metrics.median_ae)) return false;
  document.getElementById('model-name').textContent = metrics.model_name;
  document.getElementById('model-mae').textContent = metrics.mae.toFixed(2);
  document.getElementById('model-median-ae').textContent = metrics.median_ae.toFixed(2);
  return true;
}

async function loadModelMetrics() {
  try {
    const response = await fetch('/model_info');
    if (!response.ok) throw new Error();
    const metrics = await response.json();
    if (!predictionMetricsReceived && !renderModelMetrics(metrics)) throw new Error();
  } catch {
    if (!predictionMetricsReceived) document.getElementById('model-name').textContent = 'Unavailable';
  }
}

// Render Prediction Results
function renderPrediction(data) {
  if (renderModelMetrics(data.model_metrics)) predictionMetricsReceived = true;
  const profileWarning = document.getElementById('profile-warning');
  const usesFallback = data.profile_fallback === true;
  profileWarning.classList.toggle('hidden', !usesFallback);
  profileWarning.textContent = usesFallback ? data.profile_warning : '';

  emptyState.classList.add('hidden');
  resultDisplay.classList.remove('hidden');

  const dropEp = data.predicted_drop_episode;
  const totalEps = data.total_episodes || selectedAnime.episodes || null;
  const pctWatched = Math.min(100, Math.round((dropEp / Math.max(1, totalEps)) * 100));

  // Big result number: "4.7 / 11" with accent on 4.7
  document.getElementById('pred-episode').textContent = dropEp;
  document.getElementById('total-episodes').textContent = totalEps ?? '—';

  // Render Row of Equal Episode Tiles
  renderEpisodeTiles(dropEp, totalEps);

  // Status line
  const riskLabel = document.getElementById('risk-label');
  if (riskLabel) {
    riskLabel.textContent = totalEps ? `${pctWatched}% of series` : 'Series length unknown';
  }

  // Profile source
  const sourceBadge = document.getElementById('profile-source-badge');
  if (sourceBadge) {
    sourceBadge.textContent = data.profile_source || (activeMode === 'quiz' ? 'Manual Configuration' : 'MyAnimeList Profile');
  }

  renderDropDistribution(data.drop_distribution, dropEp);
  document.getElementById('drop-reasons').replaceChildren(...data.drop_reasons.map(reason => {
    const item = document.createElement('li');
    item.textContent = reason;
    return item;
  }));
  if (!animeDetailsRequest && animeDetailsContent.classList.contains('hidden')) {
    loadAnimeDetails(selectedAnime);
  }
  loadEpisodePreview(selectedAnime, Math.round(dropEp));

  if (window.innerWidth < 900) {
    resultDisplay.scrollIntoView({ behavior: 'smooth' });
  }
}

const animeDetailsStatus = document.getElementById('anime-details-status');
const animeDetailsPrompt = animeDetailsStatus.textContent;
const animeDetailsContent = document.getElementById('anime-details-content');
const animeSynopsis = document.getElementById('anime-synopsis');
const synopsisToggle = document.getElementById('synopsis-toggle');
const episodeStatus = document.getElementById('episode-status');
const episodeDetails = document.getElementById('episode-details');
const episodeSpoiler = document.getElementById('episode-spoiler');
const episodeSynopsis = document.getElementById('episode-synopsis');
const spoilerToggle = document.getElementById('spoiler-toggle');
let animeDetailsRequest;
let episodePreviewRequest;
let resolvedMalId;
let fullSynopsis = '';
let briefSynopsis = '';

function detailsParams(anime, resolvedId) {
  const params = new URLSearchParams({ title: anime.title });
  const malId = resolvedId ?? (anime.kitsu_id == null ? anime.mal_id : null);
  if (malId) params.set('mal_id', malId);
  return params;
}

async function fetchDetails(endpoint, params, signal) {
  const response = await fetch(`${endpoint}?${params}`, { signal });
  if (!response.ok) throw new Error('Details request failed.');
  return response.json();
}

async function loadAnimeDetails(anime) {
  animeDetailsRequest?.abort();
  resolvedMalId = null;
  const controller = new AbortController();
  animeDetailsRequest = controller;
  const { signal } = controller;
  animeDetailsContent.classList.add('hidden');
  animeDetailsStatus.textContent = `Loading details for ${anime.title}…`;

  const unavailable = 'Anime details unavailable for this title.';
  try {
    const details = await fetchDetails('/anime_details', detailsParams(anime), signal);
    if (signal.aborted) return;
    resolvedMalId = details.mal_id;
    if (renderAnimeDetails(details, anime)) {
      animeDetailsStatus.textContent = '';
      animeDetailsContent.classList.remove('hidden');
    } else {
      animeDetailsStatus.textContent = unavailable;
    }
  } catch {
    if (!signal.aborted) animeDetailsStatus.textContent = unavailable;
  } finally {
    if (animeDetailsRequest === controller) animeDetailsRequest = null;
  }
}

function setSynopsisExpanded(expanded) {
  animeSynopsis.textContent = expanded ? fullSynopsis : briefSynopsis;
  synopsisToggle.textContent = expanded ? 'Show less' : 'Show more';
  synopsisToggle.setAttribute('aria-expanded', String(expanded));
}

synopsisToggle.addEventListener('click', () => {
  setSynopsisExpanded(synopsisToggle.getAttribute('aria-expanded') !== 'true');
});

function renderAnimeDetails({ synopsis, background, facts = {}, characters = [] }, anime) {
  document.getElementById('detail-title').textContent = anime.title;
  const normalizedSynopsis = synopsis?.replace(/\r\n?/g, '\n').replace(/\n(?:[\t ]*\n)+/g, '\n').trim();
  fullSynopsis = normalizedSynopsis || 'Synopsis unavailable for this title.';
  const previewLimit = 360;
  const boundary = fullSynopsis.lastIndexOf(' ', previewLimit);
  briefSynopsis = fullSynopsis.length > previewLimit
    ? `${fullSynopsis.slice(0, boundary > previewLimit - 100 ? boundary : previewLimit).trimEnd()}…` : fullSynopsis;
  synopsisToggle.classList.toggle('hidden', fullSynopsis === briefSynopsis);
  setSynopsisExpanded(false);

  const { studios, source, season, year, duration, rating, rank } = facts;
  const seasonLabel = season ? season[0].toUpperCase() + season.slice(1) : '';
  const values = [
    ['Studio', studios?.join(', ')],
    ['Source', source],
    ['Season', [seasonLabel, year].filter(Boolean).join(' ')],
    ['Duration', duration],
    ['Rating', rating],
    ['MAL rank', rank > 0 ? `#${rank}` : null],
  ];
  const factRows = values.filter(([, value]) => value).map(([label, value]) => {
    const row = document.createElement('div');
    const term = document.createElement('dt');
    const detail = document.createElement('dd');
    term.textContent = label;
    detail.textContent = value;
    row.append(term, detail);
    return row;
  });
  document.getElementById('anime-facts').replaceChildren(...factRows);
  const genres = facts.themes?.length ? facts.themes : anime.genres || [];
  const names = new Set(genres.map(genre => typeof genre === 'string' ? genre : genre?.name).filter(Boolean));
  document.getElementById('detail-tags').replaceChildren(...Array.from(names, name => {
    const tag = document.createElement('span');
    tag.className = 'tag';
    tag.textContent = name;
    return tag;
  }));
  document.getElementById('anime-tags').classList.toggle('hidden', !background && !names.size);
  document.getElementById('anime-background').classList.toggle('hidden', !background);
  document.getElementById('anime-background-text').textContent = background || '';
  document.getElementById('character-cards').replaceChildren(...characters.map(buildCharacterCard));
  document.getElementById('anime-cast-status').classList.toggle('hidden', characters.length > 0);
  return !!(normalizedSynopsis || background || factRows.length || names.size || characters.length);
}

function buildCharacterCard(character) {
  const card = document.createElement('li');
  card.className = 'character-card';
  const portrait = document.createElement('div');
  portrait.className = 'character-portrait';
  const initials = document.createElement('span');
  initials.className = 'character-initials';
  initials.setAttribute('aria-hidden', 'true');
  initials.textContent = character.name.split(/[\s,]+/u).filter(Boolean).slice(0, 2)
    .map(word => Array.from(word)[0].toUpperCase()).join('');
  portrait.append(initials);
  if (character.image_url && /^https?:\/\//i.test(character.image_url)) {
    const image = document.createElement('img');
    image.alt = '';
    image.loading = 'lazy';
    image.addEventListener('error', () => image.remove(), { once: true });
    image.src = character.image_url;
    portrait.append(image);
  }
  const info = document.createElement('div');
  info.className = 'character-meta';
  const name = document.createElement('strong');
  name.textContent = character.name;
  info.append(name);
  if (character.role) {
    const role = document.createElement('span');
    role.className = character.role === 'Main' ? 'details-badge details-badge-main' : 'details-badge';
    role.textContent = character.role;
    info.append(role);
  }
  if (character.voice_actor) {
    const actor = document.createElement('span');
    actor.className = 'details-note';
    actor.textContent = `JP VA: ${character.voice_actor}`;
    info.append(actor);
  }
  card.append(portrait, info);
  return card;
}

function setSpoilerRevealed(revealed) {
  episodeSynopsis.classList.toggle('spoiler-blurred', !revealed);
  episodeSynopsis.setAttribute('aria-hidden', String(!revealed));
  spoilerToggle.setAttribute('aria-expanded', String(revealed));
  spoilerToggle.textContent = revealed ? '[Hide spoiler]' : '[Reveal spoiler]';
}

spoilerToggle.addEventListener('click', () => {
  setSpoilerRevealed(spoilerToggle.getAttribute('aria-expanded') !== 'true');
});

function resetEpisodePreview() {
  episodePreviewRequest?.abort();
  episodeDetails.classList.add('hidden');
  episodeStatus.textContent = '';
  episodeSynopsis.textContent = '';
  setSpoilerRevealed(false);
}

async function loadEpisodePreview(anime, episode) {
  resetEpisodePreview();
  const controller = new AbortController();
  episodePreviewRequest = controller;
  const { signal } = controller;
  episodeStatus.textContent = `Loading episode ${episode}…`;
  const params = detailsParams(anime, resolvedMalId);
  params.set('episode', episode);
  const unavailable = 'Episode details unavailable for this title.';
  try {
    const details = await fetchDetails('/episode_preview', params, signal);
    if (signal.aborted) return;
    if (!details.available) {
      episodeStatus.textContent = unavailable;
      return;
    }
    document.getElementById('episode-title').textContent = `EP ${episode}${details.title ? ` · ${details.title}` : ''}`;
    const airDate = document.getElementById('episode-air-date');
    airDate.classList.toggle('hidden', !details.aired);
    if (details.aired) {
      const aired = new Date(details.aired);
      const date = Number.isNaN(aired.getTime()) ? details.aired
        : aired.toLocaleDateString(undefined, { dateStyle: 'medium', timeZone: 'UTC' });
      airDate.dateTime = details.aired;
      airDate.textContent = `Aired ${date}`;
    }
    document.getElementById('episode-filler').classList.toggle('hidden', !details.filler);
    document.getElementById('episode-recap').classList.toggle('hidden', !details.recap);
    episodeSynopsis.textContent = details.synopsis || '';
    episodeSpoiler.classList.toggle('hidden', !details.synopsis);
    episodeStatus.textContent = '';
    episodeDetails.classList.remove('hidden');
  } catch {
    if (!signal.aborted) episodeStatus.textContent = unavailable;
  }
}

const dropChart = document.getElementById('drop-chart');
let chartData;
let chartWidth;

function renderDropDistribution(distribution, episode) {
  const hasBins = !!distribution?.bins.length;
  dropChart.classList.toggle('hidden', !hasBins);
  document.getElementById('drop-legend').classList.toggle('hidden', !hasBins);
  if (hasBins) {
    document.getElementById('drop-legend-user').textContent = `YOU (EP ${episode.toFixed(1)})`;
    const median = distribution.crowd_median;
    const offScale = median > distribution.bins.at(-1).end;
    document.getElementById('drop-legend-median').textContent = `MEDIAN: EP ${median}${offScale ? ' (OFF SCALE)' : ''}`;
  }
  document.getElementById('drop-source').textContent = hasBins
    ? distribution.source_label : 'Historical drop data is unavailable.';
  const percentile = distribution?.user_percentile;
  document.getElementById('drop-percentile').textContent = !hasBins ? '' : percentile >= 50
    ? `At or later than ${percentile}% of droppers` : `Earlier than ${100 - percentile}% of droppers`;

  const plotted = hasBins ? distribution.bins.reduce((sum, bin) => sum + bin.pct, 0) : 100;
  document.getElementById('drop-range-note').textContent = plotted < 99.9
    ? `Bars include ${plotted.toFixed(1)}% of the cohort. Other drops fall beyond this series length.` : '';
  chartData = hasBins ? { distribution, episode } : null;
  chartWidth = null;
  drawDropChart();
}

function drawDropChart() {
  const width = dropChart.clientWidth;
  if (!chartData || width === 0 || width === chartWidth) return;
  chartWidth = width;
  const { distribution: { bins, crowd_median: median }, episode } = chartData;
  const height = 140;
  const left = 34;
  const right = width - 8;
  const top = 12;
  const bottom = 113;
  const step = (right - left) / bins.length;
  const maxPct = Math.max(10, Math.ceil(Math.max(...bins.map(bin => bin.pct)) / 10) * 10);
  const lastLabel = bins.at(-1).end;
  const tickSpacing = Math.max(1, Math.ceil((Math.max(...bins.map(bin => bin.label.length)) * 6 + 8) / step));

  dropChart.setAttribute('viewBox', `0 0 ${width} ${height}`);
  dropChart.replaceChildren();
  function add(tag, attrs, content, parent = dropChart) {
    const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    if (content !== undefined) node.textContent = content;
    parent.append(node);
    return node;
  }

  add('title', { id: 'drop-chart-title' }, 'Percentage of viewers who dropped by episode range');
  add('desc', { id: 'drop-chart-description' }, `Your estimate is episode ${episode.toFixed(1)}. `
    + `The observed median is episode ${median}. `
    + bins.map(bin => `Episode range ${bin.label}: ${bin.pct}%.`).join(' '));

  for (const pct of [0, maxPct / 2, maxPct]) {
    const y = bottom - (bottom - top) * pct / maxPct;
    add('line', { class: 'drop-gridline', x1: left, x2: right, y1: y, y2: y });
    add('text', { x: left - 5, y: y + 3, 'text-anchor': 'end' }, `${pct}%`);
  }

  let userX = left;
  let userY = bottom;
  const gap = Math.min(step * 0.26, 10);
  bins.forEach((bin, index) => {
    const center = left + step * (index + 0.5);
    const barHeight = (bottom - top) * bin.pct / maxPct;
    const barClass = bin.is_user_bin ? 'drop-bar-user' : 'drop-bar';
    const bar = add('rect', {
      class: barClass, x: center - (step - gap) / 2, y: bottom - barHeight,
      width: step - gap, height: barHeight,
    });
    add('title', {}, `Episodes ${bin.label}: ${bin.pct}%`, bar);
    if (bin.is_user_bin) {
      userX = center;
      userY = bottom - barHeight;
      if (!barHeight) add('rect', { class: barClass, x: center - 4, y: bottom - 2, width: 8, height: 2 });
    }
    const last = bins.length - 1;
    if (index === 0 || index === last || (index % tickSpacing === 0 && last - index >= tickSpacing)) {
      const x = Math.min(center, width - bin.label.length * 3 - 2);
      add('text', { x, y: bottom + 17, 'text-anchor': 'middle' }, bin.label);
    }
  });

  const medianIndex = bins.findIndex(bin => median >= bin.start - 0.5 && median < bin.end + 0.5);
  let medianX = median > lastLabel ? right : left;
  if (medianIndex >= 0) {
    const { start, end } = bins[medianIndex];
    medianX = left + step * (medianIndex + (median - start + 0.5) / (end - start + 1));
  }
  add('line', { class: 'drop-user-marker', x1: userX, x2: userX, y1: top, y2: userY });
  add('line', { class: 'drop-median-marker', x1: medianX, x2: medianX, y1: top, y2: bottom });
}

new ResizeObserver(drawDropChart).observe(dropChart);

// Render a row of equal tiles, filled up to predicted drop episode
function renderEpisodeTiles(dropEp, totalEps) {
  const grid = document.getElementById('episode-tiles-grid');
  grid.innerHTML = '';

  const dropInt = Math.max(1, Math.round(dropEp));
  const maxDisplay = Math.min(totalEps, 28);

  function appendTile(episode) {
    const watched = episode <= dropInt;
    const tile = document.createElement('div');
    tile.className = `ep-tile ${watched ? 'filled' : 'unfilled'}`;
    tile.textContent = episode === 1 && totalEps > 28 && dropInt > 28 ? 'EP 1' : episode;
    tile.title = `Episode ${episode}: ${watched ? 'Watched' : 'Unwatched'}`;
    if (episode === dropInt) {
      tile.classList.add('drop');
      tile.title = `Episode ${episode}: Estimated drop`;
      tile.setAttribute('aria-current', 'true');
    }
    grid.appendChild(tile);
  }

  function appendGap() {
    const ellipsis = document.createElement('div');
    ellipsis.className = 'ep-tile unfilled';
    ellipsis.textContent = '...';
    ellipsis.title = 'Episodes omitted';
    grid.appendChild(ellipsis);
  }

  if (!totalEps) {
    appendTile(dropInt);
    return;
  }

  if (totalEps > maxDisplay && dropInt > maxDisplay) {
    const start = dropInt - 3;
    const end = Math.min(dropInt + 3, totalEps - 1);
    appendTile(1);
    appendGap();
    for (let episode = start; episode <= end; episode++) {
      appendTile(episode);
    }
    if (end < totalEps - 1) appendGap();
    appendTile(totalEps);
    return;
  }

  for (let episode = 1; episode <= maxDisplay; episode++) {
    appendTile(episode);
  }
  if (totalEps > maxDisplay) {
    if (totalEps > maxDisplay + 1) appendGap();
    appendTile(totalEps);
  }
}

// Initial setup
updatePersonaSummaryUI();
loadModelMetrics();
