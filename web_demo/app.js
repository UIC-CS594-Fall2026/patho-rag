const pages = ['overview', 'architecture', 'demo', 'experiments', 'results', 'limitations'];
const titles = ['Project overview', 'Data & architecture', 'Live demonstration', 'Retrieval experiments', 'Evaluation results', 'What we learned'];
const $ = selector => document.querySelector(selector);
let query = null;
let busy = false;
let retrieved = false;
let toastTimer;

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function navigate() {
  const requested = location.hash.slice(1) || 'overview';
  const page = pages.includes(requested) ? requested : 'overview';
  const index = pages.indexOf(page);
  document.querySelectorAll('.page').forEach(section => { section.hidden = section.id !== page; });
  document.querySelectorAll('nav a').forEach(link => link.classList.toggle('active', link.dataset.page === page));
  $('#page-title').textContent = titles[index];
  $('#step-label').textContent = `${String(index + 1).padStart(2, '0')} / 06 · ${titles[index]}`;
  $('#previous-page').disabled = index === 0;
  $('#next-page').disabled = index === pages.length - 1;
  window.scrollTo({top: 0, behavior: 'instant'});
}

function adjacent(direction) {
  const index = pages.indexOf(location.hash.slice(1) || 'overview');
  const next = index + direction;
  if (next >= 0 && next < pages.length) location.hash = pages[next];
}

function message(text, type = '') {
  const node = $('#operation-status');
  node.textContent = text;
  node.className = `operation-status ${type}`;
}

function toast(text) {
  const node = $('#toast');
  node.textContent = text;
  node.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { node.hidden = true; }, 11000);
}

function controls() {
  $('#retrieve').disabled = busy || !query;
  $('#generate-rag').disabled = busy || !query || !retrieved;
  $('#generate-baseline').disabled = busy || !query;
  $('#load-example').disabled = busy;
  $('#change-image').disabled = busy;
  $('#image-upload').disabled = busy;
  $('#step-image').classList.toggle('done', Boolean(query));
  $('#step-retrieval').classList.toggle('done', retrieved);
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || 'The operation could not finish.');
  return result;
}

function post(path, values) {
  return api(path, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(values)});
}

async function action(text, operation) {
  if (busy) return;
  busy = true;
  controls();
  message(text, 'busy');
  try { await operation(); }
  catch (error) { message(error.message, 'error'); toast(error.message); }
  finally { busy = false; controls(); }
}

function resetDescriptions() {
  $('#baseline-description').textContent = 'Generate the baseline to see its description.';
  $('#rag-description').textContent = 'Generate with references to see its description.';
  $('#baseline-description').classList.add('placeholder');
  $('#rag-description').classList.add('placeholder');
  $('#baseline-meta').textContent = 'Query image · no retrieved Q/A';
  $('#rag-meta').textContent = 'Query image + original reference Q/A';
  $('#step-generation').classList.remove('done');
  $('#saved-demo').hidden = true;
}

async function loadImage(file = null) {
  if (file && !['image/jpeg', 'image/png'].includes(file.type)) return toast('Choose a JPEG or PNG image.');
  if (file && file.size > 10 * 1024 * 1024) return toast('Choose an image smaller than 10 MB.');
  await action('Loading the query image… No Gemini request is made.', async () => {
    query = file ? await api('/api/query', {method: 'POST', headers: {'Content-Type': file.type}, body: file})
      : await post('/api/query', {example: 35});
    retrieved = false;
    $('#query-image').src = query.image_url;
    $('#query-dimensions').textContent = `${query.width} × ${query.height} pixels · original image`;
    $('#query-preview').hidden = false;
    $('#drop-zone').hidden = true;
    $('#reference-grid').replaceChildren();
    $('#references-empty').hidden = false;
    $('#reference-status').textContent = 'Waiting for retrieval';
    resetDescriptions();
    message('Image loaded. Retrieve references or generate the image-only baseline.', 'success');
  });
}

function showImage(url, title) {
  const dialog = $('#image-modal');
  dialog.querySelector('img').src = url;
  dialog.querySelector('img').alt = title;
  dialog.showModal();
}

function referenceCards(result) {
  const grid = $('#reference-grid');
  grid.replaceChildren();
  result.hits.forEach(hit => {
    const card = element('article', 'reference-card');
    const image = element('img', 'reference-image');
    image.src = hit.image_url;
    image.alt = `Retrieved training reference R${hit.rank}`;
    image.tabIndex = 0;
    image.addEventListener('click', () => showImage(hit.image_url, image.alt));
    image.addEventListener('keydown', event => { if (event.key === 'Enter') showImage(hit.image_url, image.alt); });
    const body = element('div', 'reference-body');
    const label = element('div', 'reference-label');
    label.append(element('strong', '', `Reference R${hit.rank}`), element('span', 'similarity', `Similarity ${hit.score.toFixed(4)}`));
    body.append(label, element('div', 'reference-detail', `Global ${hit.global_score.toFixed(4)} · Local ${hit.local_score.toFixed(4)}`));
    const details = element('details');
    details.append(element('summary', '', `${hit.qa_pairs.length} original Q/A pairs`));
    hit.qa_pairs.forEach(pair => {
      const qa = element('div', 'qa-pair');
      qa.append(element('p', '', `Q: ${pair.question}`), element('strong', '', `A: ${pair.answer}`));
      details.append(qa);
    });
    body.append(details);
    card.append(image, body);
    grid.append(card);
  });
  $('#references-empty').hidden = true;
  $('#reference-status').textContent = '5 distinct training images · cosine fusion';
}

async function retrieve() {
  await action('Embedding the image and searching Qdrant… The encoder may take a moment to load.', async () => {
    const result = await post('/api/retrieve', {query_id: query.id});
    retrieved = true;
    referenceCards(result);
    message(result.exact_training_overlap ? 'References retrieved. This query has exact training-image overlap; do not present it as a held-out example.' : 'Five distinct references retrieved. No exact training-image overlap was found.', 'success');
  });
}

async function generate(mode) {
  await action(`Generating ${mode === 'rag' ? 'with reference Q/A' : 'from the image alone'}… This makes one Gemini API request.`, async () => {
    const result = await post('/api/generate', {query_id: query.id, mode});
    const prefix = mode === 'rag' ? 'rag' : 'baseline';
    $(`#${prefix}-description`).textContent = result.description;
    $(`#${prefix}-description`).classList.remove('placeholder');
    $(`#${prefix}-meta`).textContent = `${result.model} · ${result.reference_count} references · ${result.seconds.toFixed(1)} seconds · saved locally`;
    $('#step-generation').classList.add('done');
    message('Generation completed and saved. Compare the visible content and any qualified interpretations.', 'success');
    $(`#${prefix}-description`).closest('.output-card').scrollIntoView({behavior: 'smooth', block: 'center'});
  });
}

function savedPanel(container, result) {
  container.replaceChildren();
  container.append(element('div', 'saved-banner', result.label));
  const columns = element('div', 'saved-columns');
  [['Image only', result.image_only], ['With retrieval', result.rag]].forEach(([title, description]) => {
    const column = element('div');
    column.append(element('h3', '', title), element('p', '', description));
    columns.append(column);
  });
  container.append(columns);
  container.hidden = false;
}

async function loadSaved(caseNumber, selector) {
  try {
    const result = await api(`/api/saved/${caseNumber}`);
    savedPanel($(selector), result);
    $(selector).scrollIntoView({behavior: 'smooth', block: 'center'});
  } catch (error) { toast(error.message); }
}

function fillMetadata(data) {
  const tbody = $('#experiment-rows');
  data.experiments.forEach(row => {
    const tr = element('tr', row.method === 'biomedclip_global_local' ? 'selected' : '');
    const name = element('td', '', row.label);
    if (row.method === 'biomedclip_global_local') name.append(element('span', 'selected-pill', 'FROZEN CHOICE'));
    tr.append(name, element('td', '', row.reviewed_top5_slots),
      element('td', '', `${(Number(row.strong_share_of_reviewed) * 100).toFixed(1)}%`),
      element('td', '', `${(Number(row.related_or_strong_share_of_reviewed) * 100).toFixed(1)}%`));
    tbody.append(tr);
  });
  const metrics = data.results.paired_comparison_metrics;
  const specifications = [
    ['Yes/no accuracy', m => m.yes_no.exact_match, '570 question targets per condition'],
    ['Open-answer exact match', m => m.open.exact_match, '447 question targets per condition'],
    ['Open-answer word-overlap F1', m => m.open.token_f1, 'Multiset token overlap · unknown scores zero']
  ];
  specifications.forEach(([label, get, note]) => {
    const baseline = get(metrics.image_only) * 100;
    const rag = get(metrics.rag) * 100;
    const card = element('article', 'metric-card');
    const values = element('div', 'metric-values');
    values.append(element('span', '', `${baseline.toFixed(2)}%`), element('strong', '', `${rag.toFixed(2)}%`));
    card.append(element('h3', '', label), values, element('span', 'metric-delta', `+${(rag - baseline).toFixed(2)} percentage points`));
    [['baseline', baseline], ['rag', rag]].forEach(([type, value]) => {
      const track = element('div', `bar-track ${type}`);
      const bar = element('span');
      bar.style.width = `${value}%`;
      track.append(bar);
      card.append(track);
    });
    card.append(element('p', 'metric-note', note));
    $('#metric-cards').append(card);
  });
  $('#unknown-baseline').textContent = `${(metrics.image_only.unknown_rate * 100).toFixed(2)}%`;
  $('#unknown-rag').textContent = `${(metrics.rag.unknown_rate * 100).toFixed(2)}%`;
}

window.addEventListener('hashchange', navigate);
$('#previous-page').addEventListener('click', () => adjacent(-1));
$('#next-page').addEventListener('click', () => adjacent(1));
document.addEventListener('keydown', event => {
  if (['INPUT', 'TEXTAREA', 'SELECT', 'SUMMARY', 'BUTTON'].includes(document.activeElement.tagName) || $('#image-modal').open) return;
  if (event.key === 'ArrowRight') adjacent(1);
  if (event.key === 'ArrowLeft') adjacent(-1);
});
$('#load-example').addEventListener('click', () => loadImage());
$('#image-upload').addEventListener('change', event => { if (event.target.files[0]) loadImage(event.target.files[0]); });
$('#change-image').addEventListener('click', () => $('#image-upload').click());
const drop = $('#drop-zone');
drop.addEventListener('dragover', event => { event.preventDefault(); if (!busy) drop.classList.add('dragging'); });
drop.addEventListener('dragleave', () => drop.classList.remove('dragging'));
drop.addEventListener('drop', event => { event.preventDefault(); drop.classList.remove('dragging'); if (!busy && event.dataTransfer.files[0]) loadImage(event.dataTransfer.files[0]); });
$('#retrieve').addEventListener('click', retrieve);
$('#generate-rag').addEventListener('click', () => generate('rag'));
$('#generate-baseline').addEventListener('click', () => generate('image_only'));
$('#query-image').addEventListener('click', () => showImage(query.image_url, 'Query image'));
$('#show-saved').addEventListener('click', () => loadSaved(35, '#saved-demo'));
$('#load-failure').addEventListener('click', () => loadSaved(24, '#failure-example'));
$('.modal-close').addEventListener('click', () => $('#image-modal').close());
$('#image-modal').addEventListener('click', event => { if (event.target === $('#image-modal')) $('#image-modal').close(); });
navigate();
api('/api/meta').then(fillMetadata).catch(error => toast(`Local data could not load: ${error.message}`));
