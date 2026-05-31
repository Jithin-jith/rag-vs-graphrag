/* ── Helpers ── */
const $ = (id) => document.getElementById(id);
const show = (id) => $(id).classList.remove('hidden');
const hide = (id) => $(id).classList.add('hidden');

const ROMAN_SAMPLE = `The Roman Empire was one of the largest empires in ancient history, covering much of Europe, North Africa, and Western Asia.

Julius Caesar was a Roman general and statesman born in Rome in 100 BC. He played a critical role in the transition from the Roman Republic to the Roman Empire. Caesar was assassinated on the Ides of March, 44 BC, by a group of senators including Brutus and Cassius.

Augustus Caesar, born Gaius Octavius, was the first Roman Emperor. He was the adopted son of Julius Caesar and ruled from 27 BC until his death in AD 14. Under Augustus, the Roman Empire experienced a period of relative peace known as the Pax Romana.

Emperor Trajan ruled from AD 98 to 117 and led the Roman Empire to its greatest territorial extent. He conquered Dacia (present-day Romania) and parts of Mesopotamia.

Constantine the Great was the first Roman Emperor to convert to Christianity. He issued the Edict of Milan in AD 313, granting religious tolerance. Constantine founded Constantinople, which became the capital of the Eastern Roman Empire.

The Western Roman Empire fell in AD 476 when Odoacer deposed Romulus Augustulus. The Eastern Roman Empire, known as the Byzantine Empire, continued until 1453 AD when Constantinople fell to the Ottoman Turks under Sultan Mehmed II.

The Colosseum in Rome was completed in AD 80 under Emperor Titus and could hold up to 80,000 spectators. Latin was the official language of the Roman Empire.`;

/* ── Ingest ── */
$('load-sample-btn').addEventListener('click', () => {
  $('ingest-text').value = ROMAN_SAMPLE;
  $('ingest-source').value = 'roman_empire_wiki';
});

$('ingest-btn').addEventListener('click', async () => {
  const text = $('ingest-text').value.trim();
  if (!text) { showToast('Please enter some text to ingest.', true); return; }

  const btn = $('ingest-btn');
  btn.disabled = true;
  btn.innerHTML = '<span class="btn-icon">⟳</span> Ingesting…';
  hideIngestStatus();

  try {
    const res = await fetch('/api/ingest', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, source: $('ingest-source').value.trim() || 'user_input' }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Ingestion failed');

    showIngestStatus(
      `✓ Ingested into both systems — ` +
      `RAG: ${data.rag_chunks} chunks · ` +
      `GraphRAG: ${data.graphrag_chunks} chunks, ${data.graphrag_triples} triples`,
      'success'
    );
  } catch (err) {
    showIngestStatus(`✗ ${err.message}`, 'error');
  } finally {
    btn.disabled = false;
    btn.innerHTML = '<span class="btn-icon">⬆</span> Ingest';
  }
});

/* ── Question chips ── */
document.querySelectorAll('.chip').forEach((chip) => {
  chip.addEventListener('click', () => {
    $('question-input').value = chip.dataset.q;
    $('question-input').focus();
  });
});

/* ── Ask ── */
$('ask-btn').addEventListener('click', runQuery);
$('question-input').addEventListener('keydown', (e) => {
  if (e.key === 'Enter') runQuery();
});

async function runQuery() {
  const question = $('question-input').value.trim();
  if (!question) { showToast('Please enter a question.', true); return; }

  const btn = $('ask-btn');
  btn.disabled = true;
  btn.innerHTML = '<span class="btn-icon">⟳</span> Asking…';

  showLoading();

  // Fire both requests in parallel
  const [ragResult, graphResult] = await Promise.allSettled([
    fetchRag(question),
    fetchGraphRag(question),
  ]);

  renderRag(ragResult);
  renderGraphRag(graphResult);

  btn.disabled = false;
  btn.innerHTML = '<span class="btn-icon">→</span> Ask';
}

/* ── Fetch RAG ── */
async function fetchRag(question) {
  const res = await fetch('/api/rag', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question }),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || 'RAG request failed');
  return data;
}

/* ── Fetch GraphRAG ── */
async function fetchGraphRag(question) {
  const res = await fetch('/api/graphrag', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question }),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || 'GraphRAG request failed');
  return data;
}

/* ── Render RAG result ── */
function renderRag(settled) {
  hide('rag-loading');
  if (settled.status === 'rejected') {
    showRagError(settled.reason.message);
    return;
  }
  const data = settled.value;
  $('rag-answer').textContent = data.answer;
  $('rag-timer').textContent = `⏱ ${data.elapsed_ms} ms`;
  show('rag-timer');

  $('rag-chunk-count').textContent = data.chunks.length;
  const list = $('rag-chunks');
  list.innerHTML = '';
  data.chunks.forEach((c) => {
    const div = document.createElement('div');
    div.className = 'chunk-item';
    div.innerHTML = `
      <div class="chunk-meta">
        <span>📄 ${escHtml(c.source)}</span>
        <span>score: ${c.score}</span>
      </div>
      <div class="chunk-text">${escHtml(c.text.slice(0, 280))}${c.text.length > 280 ? '…' : ''}</div>
    `;
    list.appendChild(div);
  });

  hide('rag-placeholder');
  show('rag-result');
}

/* ── Render GraphRAG result ── */
function renderGraphRag(settled) {
  hide('graphrag-loading');
  if (settled.status === 'rejected') {
    showGraphRagError(settled.reason.message);
    return;
  }
  const data = settled.value;
  $('graphrag-answer').textContent = data.answer;
  $('graphrag-timer').textContent = `⏱ ${data.elapsed_ms} ms`;
  show('graphrag-timer');

  $('graphrag-graph-ctx').textContent = data.graph_context || '(no graph facts retrieved)';

  $('graphrag-chunk-count').textContent = data.vector_chunks.length;
  const list = $('graphrag-chunks');
  list.innerHTML = '';
  data.vector_chunks.forEach((c) => {
    const div = document.createElement('div');
    div.className = 'chunk-item';
    div.innerHTML = `
      <div class="chunk-meta">
        <span>📄 ${escHtml(c.source)}</span>
        <span>score: ${c.score}</span>
      </div>
      <div class="chunk-text">${escHtml(c.text.slice(0, 280))}${c.text.length > 280 ? '…' : ''}</div>
    `;
    list.appendChild(div);
  });

  hide('graphrag-placeholder');
  show('graphrag-result');
}

/* ── UI state helpers ── */
function showLoading() {
  hide('rag-result'); hide('rag-placeholder'); show('rag-loading');
  hide('graphrag-result'); hide('graphrag-placeholder'); show('graphrag-loading');
  hide('rag-timer'); hide('graphrag-timer');
}

function showRagError(msg) {
  hide('rag-loading'); hide('rag-result');
  show('rag-placeholder');
  showToast(`RAG error: ${msg}`, true);
}

function showGraphRagError(msg) {
  hide('graphrag-loading'); hide('graphrag-result');
  show('graphrag-placeholder');
  showToast(`GraphRAG error: ${msg}`, true);
}

function showIngestStatus(msg, type) {
  const el = $('ingest-status');
  el.textContent = msg;
  el.className = `ingest-status ${type}`;
  el.classList.remove('hidden');
}
function hideIngestStatus() {
  $('ingest-status').classList.add('hidden');
}

let toastTimer = null;
function showToast(msg, isError = false) {
  const el = $('error-toast');
  el.textContent = msg;
  el.className = `toast${isError ? ' error-toast' : ''}`;
  el.classList.remove('hidden');
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add('hidden'), 4000);
}

function escHtml(str) {
  return str.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}
