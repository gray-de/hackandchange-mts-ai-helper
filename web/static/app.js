/* Energytool — ИИ-консультант.
 *
 * Вся работа с сервером идёт через объект api. Адреса запросов взяты из
 * спецификации (раздел 12). Чтобы подключить готовый бэкенд, достаточно
 * оставить те же адреса — менять этот файл не нужно.
 */
(() => {
  'use strict';

  // ---------- Настройки ----------
  const API_BASE = '';                  // '' = тот же адрес, что и страница
  const STORAGE_KEY = 'energytool.session';

  // ---------- Короткие ссылки на элементы ----------
  const $ = (id) => document.getElementById(id);
  const els = {
    log: $('log'),
    form: $('form'),
    input: $('input'),
    send: $('send'),
    typing: $('typing'),
    typingNote: $('typing-note'),
    chat: document.querySelector('.chat'),
    debug: $('debug'),
    debugBody: $('debug-body'),
    btnDebug: $('btn-debug'),
    sessions: $('sessions'),
    sessionsBody: $('sessions-body'),
    btnSessions: $('btn-sessions'),
    scrim: $('scrim'),
    reset: $('btn-reset'),
    viewBanner: $('view-banner'),
    btnBack: $('btn-back'),
    hint: document.querySelector('.hint'),
    offline: $('offline'),
  };

  // ---------- Состояние ----------
  const state = {
    sessionId: localStorage.getItem(STORAGE_KEY) || null,
    debugOn: false,
    busy: false,             // идёт запрос — ввод заблокирован
    lastDebug: null,         // диагностика последнего ответа
    leadOffered: false,      // карточка контактов уже показывалась
    leadDone: false,
    viewingId: null,         // id прошлого диалога, если сейчас режим просмотра
    currentMessages: [],     // лента текущего диалога (для возврата из просмотра)
    greeted: false,          // приветствие уже в ленте
    pendingLead: false,      // заявку предложили, но бот ещё ждёт ответа
    sending: false,          // запрос уже уходит — защита от двойного нажатия
  };

  const GREETING =
    'Здравствуйте! Я консультант МТС Energytool. Расскажите, какая задача стоит: ' +
    'например, выросли счета за электроэнергию, нужен учёт по объектам или ' +
    'поиск потерь.';

  // ======================================================================
  //  СЕРВЕР
  // ======================================================================

  class ApiError extends Error {
    constructor(message, status) {
      super(message);
      this.name = 'ApiError';
      this.status = status;
    }
  }

  async function request(path, { method = 'GET', body } = {}) {
    let response;
    try {
      response = await fetch(API_BASE + path, {
        method,
        headers: body ? { 'Content-Type': 'application/json' } : undefined,
        body: body ? JSON.stringify(body) : undefined,
      });
    } catch (cause) {
      throw new ApiError('Сервер недоступен. Проверьте, что он запущен.', 0);
    }

    const raw = await response.text();
    let data = null;
    if (raw) {
      try { data = JSON.parse(raw); } catch { data = null; }
    }

    if (!response.ok) {
      throw new ApiError(readableError(data, response.status), response.status);
    }
    if (data === null) {
      throw new ApiError('Сервер вернул неожиданный ответ.', response.status);
    }
    return data;
  }

  /**
   * Приводит ответ об ошибке к одной понятной строке.
   *
   * Сервер отвечает по-разному: строка в detail — обычный отказ, а список
   * объектов — отказ проверки полей. Второй случай без разбора выглядел бы
   * как «[object Object]».
   */
  function readableError(data, status) {
    const detail = data && data.detail;

    if (Array.isArray(detail)) {
      const parts = detail
        .map((item) => (item && (item.msg || item.message)) || '')
        .filter(Boolean);
      if (parts.length) return parts.join('; ');
      return `Сервер отклонил запрос (HTTP ${status}).`;
    }
    if (typeof detail === 'string' && detail) return detail;
    if (data && typeof data.message === 'string' && data.message) return data.message;
    return `HTTP ${status}`;
  }

  const api = {
    newSession: () => request('/api/sessions', { method: 'POST' }),

    chat: (sessionId, message) =>
      request(`/api/sessions/${encodeURIComponent(sessionId)}/messages`, {
        method: 'POST',
        // Диагностику просим всегда: панель можно открыть уже после ответа,
        // и тогда в ней будет что показать.
        body: { message, debug: true },
      }),

    // «Новый диалог»: прошлый закрываем, затем заводим следующий.
    // Так велит сервер: закрытая сессия остаётся в архиве, писать в неё нельзя.
    reset: async (sessionId) => {
      await request(`/api/sessions/${encodeURIComponent(sessionId)}`, {
        method: 'PATCH',
        body: { closed: true },
      });
      return request('/api/sessions', { method: 'POST' });
    },

    sessions: () => request('/api/sessions'),

    session: (id) => request(`/api/sessions/${encodeURIComponent(id)}`),

    lead: (sessionId, { phone, name, company }) =>
      request('/api/leads', {
        method: 'POST',
        body: {
          session_id: sessionId,
          phone,
          name: name || null,
          company: company || null,
        },
      }),
  };

  // Запрос создания диалога в полёте. Пока он не ответил, второй такой же
  // не нужен: иначе страница заводила два диалога и первая реплика оставалась
  // в том, который потом никто не открывает.
  let sessionRequest = null;

  async function ensureSession() {
    if (state.sessionId) return state.sessionId;
    if (sessionRequest) return sessionRequest;

    sessionRequest = (async () => {
      const data = await api.newSession();
      const id = data.session_id || data.id;
      if (!id) throw new ApiError('Сервер не вернул идентификатор сессии.', 200);
      state.sessionId = id;
      localStorage.setItem(STORAGE_KEY, id);
      return id;
    })();

    try {
      return await sessionRequest;
    } finally {
      sessionRequest = null;
    }
  }

  // ======================================================================
  //  ОТРИСОВКА ЛЕНТЫ
  // ======================================================================

  const MODE_LABEL = {
    ANSWER: 'Ответ',
    CLARIFY: 'Уточнение',
    ABSTAIN: 'Нет в базе',
    HANDOFF: 'Специалист',
    ERROR: 'Ошибка',
  };

  function scrollToEnd() {
    requestAnimationFrame(() => {
      els.chat.scrollTop = els.chat.scrollHeight;
    });
  }

  /** Кто: 'user' | 'bot'. meta: { mode, ms } */
  function addMessage(role, text, meta = {}) {
    const wrap = document.createElement('div');
    wrap.className = `msg msg-${role}`;

    if (role === 'bot') {
      const avatar = document.createElement('div');
      avatar.className = 'avatar';
      avatar.textContent = 'AI';
      avatar.setAttribute('aria-hidden', 'true');
      wrap.appendChild(avatar);
    }

    const bubble = document.createElement('div');
    bubble.className = 'bubble';
    bubble.textContent = text;

    if (role === 'bot' && (meta.mode || meta.ms != null)) {
      const line = document.createElement('div');
      line.className = 'bubble-meta';

      if (meta.mode) {
        const badge = document.createElement('span');
        badge.className = `badge badge-${meta.mode}`;
        badge.textContent = MODE_LABEL[meta.mode] || meta.mode;
        line.appendChild(badge);
      }
      if (meta.ms != null) {
        const time = document.createElement('span');
        time.textContent = formatMs(meta.ms);
        line.appendChild(time);
      }
      bubble.appendChild(line);
    }

    wrap.appendChild(bubble);
    els.log.appendChild(wrap);
    scrollToEnd();
    return wrap;
  }

  function addSystemNote(text) {
    const wrap = document.createElement('div');
    wrap.className = 'msg msg-bot';
    const bubble = document.createElement('div');
    bubble.className = 'bubble';
    bubble.style.background = '#fff6e8';
    bubble.style.color = '#8a5a05';
    bubble.textContent = text;
    wrap.appendChild(bubble);
    els.log.appendChild(wrap);
    scrollToEnd();
  }

  function clearLog() {
    els.log.replaceChildren();
  }

  // Через сколько секунд ожидания признаться, что ответ идёт долго.
  const SLOW_ANSWER_MS = 15000;
  let slowTimer = null;

  function showTyping(on) {
    els.typing.hidden = !on;

    if (slowTimer) {
      clearTimeout(slowTimer);
      slowTimer = null;
    }
    if (els.typingNote) els.typingNote.hidden = true;

    if (on) {
      scrollToEnd();
      // Модель иногда думает больше минуты. Молчащая точка в этот момент
      // выглядит как зависшая страница, поэтому поясняем, что ждём ответа.
      slowTimer = setTimeout(() => {
        if (els.typingNote) els.typingNote.hidden = false;
        scrollToEnd();
      }, SLOW_ANSWER_MS);
    }
  }

  function formatMs(value) {
    const n = Number(value);
    if (!Number.isFinite(n)) return '';
    if (n < 1000) return `${Math.round(n)} мс`;
    return `${(n / 1000).toFixed(1)} с`;
  }

  // ======================================================================
  //  ОТПРАВКА СООБЩЕНИЯ
  // ======================================================================

  function setBusy(on) {
    state.busy = on;
    applyComposerState();
    if (!on) els.input.focus();
  }

  /**
   * Поле ввода живое только в текущем диалоге. Пока открыт прошлый —
   * писать в него нельзя, но он честно листается.
   */
  function applyComposerState() {
    const viewing = state.viewingId !== null;
    const locked = state.busy || viewing;
    els.send.disabled = locked;
    els.input.disabled = locked;
    els.input.placeholder = viewing
      ? 'Это прошлый диалог — только просмотр'
      : 'Напишите сообщение…';
    if (els.hint) els.hint.hidden = viewing;
  }

  async function send(text) {
    const message = text.trim();
    if (!message || state.busy) return;

    setBusy(true);
    const bubble = addMessage('user', message);
    state.currentMessages.push({ role: 'user', content: message });
    autosize();
    showTyping(true);

    const startedAt = performance.now();
    try {
      const sessionId = await ensureSession();
      const data = await api.chat(sessionId, message);
      const elapsed = data.debug && data.debug.total_ms != null
        ? data.debug.total_ms
        : performance.now() - startedAt;

      showTyping(false);
      addMessage('bot', data.text || '…', { mode: data.mode, ms: elapsed });
      state.currentMessages.push({
        role: 'bot',
        content: data.text || '…',
        mode: data.mode,
        latency_ms: elapsed,
      });

      state.lastDebug = { ...(data.debug || {}), mode: data.mode, total_ms: elapsed };
      if (state.debugOn) renderDebug(state.lastDebug);

      maybeOfferLead(data);
    } catch (error) {
      showTyping(false);
      // Реплика не дошла — убираем её из ленты и возвращаем в поле ввода,
      // чтобы не набирать заново и не получить дубль при повторе.
      bubble.remove();
      state.currentMessages.pop();
      if (!els.input.value.trim()) {
        els.input.value = message;
        autosize();
      }
      handleError(error);
    } finally {
      setBusy(false);
      scrollToEnd();
    }
  }

  function handleError(error) {
    if (error instanceof ApiError && error.status === 0) {
      addSystemNote('Нет связи с сервером. Проверьте, что он запущен, и попробуйте снова.');
      return;
    }
    addSystemNote(`Что-то пошло не так: ${error.message}`);
  }

  // ======================================================================
  //  ЗАЯВКА
  // ======================================================================

  /**
   * Стоит ли показывать карточку заявки прямо сейчас.
   *
   * Если бот закончил ответ вопросом, он ждёт ответа человека. Карточка в этот
   * момент читается как «сдался и передал менеджеру», хотя разговор идёт.
   * Поэтому предложение откладывается до ответа, после которого вопросов нет.
   * Исключение — тема ушла к специалисту: там ждать нечего.
   */
  function maybeOfferLead(data) {
    const asksQuestion = /[?？]\s*$/.test((data.text || '').trim());
    const needsHuman = data.mode === 'HANDOFF' || data.mode === 'ABSTAIN';

    if (data.suggest_lead) state.pendingLead = true;
    if (!state.pendingLead) return;
    if (asksQuestion && !needsHuman) return;
    state.pendingLead = false;
    offerLead();
  }

  function offerLead() {
    if (state.leadOffered || state.leadDone) return;
    state.leadOffered = true;

    const holder = document.createElement('div');
    holder.className = 'lead-cta';

    const card = document.createElement('div');
    card.className = 'lead-card';

    const title = document.createElement('h3');
    title.textContent = 'Связаться со специалистом';
    const note = document.createElement('p');
    note.textContent = 'Оставьте телефон — менеджер перезвонит и уточнит детали.';

    const form = document.createElement('form');
    form.className = 'lead-form';
    form.noValidate = true;

    // Достаточно одного контакта — телефона. Имя и компанию можно не указывать
    // (ответ организаторов на вебинаре, п. 15). Регион в форме не спрашиваем:
    // в заявке его нет, а если человек назовёт его в разговоре, он попадёт
    // в резюме для менеджера.
    form.append(
      field('tel', 'Телефон', 'tel', '+7 900 000-00-00', true),
      field('name', 'Имя', 'name', 'Как к вам обращаться', false),
      field('company', 'Компания', 'company', 'Название компании', false),
    );

    const actions = document.createElement('div');
    actions.className = 'lead-actions';

    const submit = document.createElement('button');
    submit.type = 'submit';
    submit.className = 'btn btn-primary';
    submit.textContent = 'Отправить';
    actions.appendChild(submit);

    const cancel = document.createElement('button');
    cancel.type = 'button';
    cancel.className = 'btn btn-quiet';
    cancel.textContent = 'Позже';
    cancel.addEventListener('click', () => holder.remove());
    actions.appendChild(cancel);

    form.appendChild(actions);

    form.addEventListener('submit', async (event) => {
      event.preventDefault();
      const phoneInput = form.querySelector('#lead-tel');
      const error = form.querySelector('#lead-tel-error');
      const phone = phoneInput.value.trim();

      if (digits(phone).length < 10) {
        phoneInput.setAttribute('aria-invalid', 'true');
        error.textContent = 'Укажите телефон полностью — не меньше 10 цифр.';
        phoneInput.focus();
        return;
      }

      submit.disabled = true;
      submit.textContent = 'Отправляем…';

      try {
        const sessionId = await ensureSession();
        const data = await api.lead(sessionId, {
          phone,
          name: form.querySelector('#lead-name').value.trim(),
          company: form.querySelector('#lead-company').value.trim(),
        });
        state.leadDone = true;
        holder.replaceChildren(leadDone(data.summary));
        scrollToEnd();
      } catch (err) {
        submit.disabled = false;
        submit.textContent = 'Отправить';
        handleError(err);
      }
    });

    card.append(title, note, form);
    holder.appendChild(card);
    els.log.appendChild(holder);
    scrollToEnd();
  }

  function field(id, labelText, type, placeholder, required) {
    const wrap = document.createElement('div');
    wrap.className = 'field';

    const label = document.createElement('label');
    label.setAttribute('for', `lead-${id}`);
    label.textContent = required ? `${labelText} *` : labelText;

    const input = document.createElement('input');
    input.id = `lead-${id}`;
    input.name = id;
    input.type = type;
    input.placeholder = placeholder;
    if (required) input.required = true;
    if (type === 'tel') input.inputMode = 'tel';
    input.autocomplete = type === 'tel' ? 'tel' : 'off';

    wrap.append(label, input);

    if (required) {
      const error = document.createElement('span');
      error.className = 'field-error';
      error.id = `lead-${id}-error`;
      wrap.appendChild(error);
      input.addEventListener('input', () => {
        input.removeAttribute('aria-invalid');
        error.textContent = '';
      });
    }
    return wrap;
  }

  function leadDone(summary) {
    const box = document.createElement('div');
    box.className = 'lead-card';

    const row = document.createElement('div');
    row.className = 'lead-done';

    const tick = document.createElement('span');
    tick.className = 'tick';
    tick.textContent = '✓';

    const body = document.createElement('div');
    const title = document.createElement('h3');
    title.textContent = 'Заявка принята';
    const note = document.createElement('p');
    note.style.margin = '0';
    note.textContent = 'Спасибо! Специалист свяжется с вами в рабочее время.';
    body.append(title, note);

    row.append(tick, body);
    box.appendChild(row);

    if (summary) {
      const text = document.createElement('div');
      text.className = 'lead-summary';
      text.textContent = summary;
      box.appendChild(text);
    }
    return box;
  }

  const digits = (s) => (s || '').replace(/\D/g, '');

  // ======================================================================
  //  ОТЛАДКА
  // ======================================================================

  function renderDebug(debug) {
    const parts = [];
    const add = (html) => parts.push(html);

    // Время по этапам
    const timings = debug.timings_ms || {};
    const total = debug.total_ms ?? debug.latency_ms ?? timings.total;
    add(section('Время', kvBlock(timings, total)));

    // Режим и продукты
    const engine = debug.engine || {};
    const facts = {
      'Режим': MODE_LABEL[debug.mode] || debug.mode || '—',
      'Причина': debug.reason || '—',
      'Продукты': (debug.products || []).join(', ') || '—',
      'Поиск': debug.index_mode || engine.index_mode || '—',
    };
    add(section('Состояние', kvBlock(facts)));

    if (debug.missing_slots && debug.missing_slots.length) {
      add(section('Не хватает данных', chips(debug.missing_slots)));
    }

    // Запросы: что спросил человек и с чем система пошла в базу знаний.
    // Подписи нужны, потому что это два разных текста, и без них непонятно, где чей.
    if (debug.q_last || debug.q_ctx) {
      const same = !debug.q_ctx || debug.q_ctx === debug.q_last;
      const html = [];
      const label = (text) => `<div class="q-label">${escapeHtml(text)}</div>`;

      if (debug.q_last) {
        html.push(label(same ? 'Ваш вопрос — он же запрос для поиска' : 'Ваш вопрос'));
        html.push(`<pre class="q">${escapeHtml(debug.q_last)}</pre>`);
      }
      if (!same) {
        html.push(label('Запрос для поиска'));
        html.push(queryParts(debug));
      }

      add(section('Запросы', html.join('')));
    }

    // Источники
    if (Array.isArray(debug.sources) && debug.sources.length) {
      const items = debug.sources
        .map((item) => renderSource(item))
        .join('');
      add(section('Документы базы знаний', `<ul class="src-list">${items}</ul>`));
    }

    els.debugBody.innerHTML = parts.join('');
  }

  /**
   * Запрос для поиска по частям: видно, что он собран из реплик человека
   * и последнего вопроса консультанта. Старые записи хранят только
   * склеенный запрос — их показываем одним блоком.
   */
  function queryParts(debug) {
    if (typeof debug.q_user !== 'string') {
      return `<pre class="q">${escapeHtml(debug.q_ctx || '')}</pre>`;
    }

    const parts = [['Ваши реплики', debug.q_user]];
    if (debug.q_ask) parts.push(['Вопрос консультанта', debug.q_ask]);

    return parts
      .filter(([, text]) => text && text.trim())
      .map(([role, text]) => `<div class="q-part">
        <div class="q-part-label">${escapeHtml(role)}</div>
        <pre class="q">${escapeHtml(text)}</pre>
      </div>`)
      .join('');
  }

  function renderSource(item) {
    if (typeof item === 'string') {
      return `<li class="src">${escapeHtml(item)}</li>`;
    }
    const used = item.used === true;
    const score = item.score != null ? Number(item.score).toFixed(3) : '—';

    // Сервер отдаёт путь списком заголовков, пустышка — готовой строкой.
    const rawPath = Array.isArray(item.path) ? item.path.join(' › ') : item.path;
    const title = rawPath || item.title || '';
    const file = item.doc || item.file || '';
    const lines = item.line_start
      ? `${item.line_start}${item.line_end && item.line_end !== item.line_start ? '–' + item.line_end : ''}`
      : '';
    const under = [file, lines].filter(Boolean).join(' · ');

    // Сам фрагмент: по нему видно, за что документ получил свой балл.
    const text = typeof item.text === 'string' ? item.text.trim() : '';
    const limit = 220;
    const short = text.length > limit ? `${text.slice(0, limit).trimEnd()}…` : text;
    const rest = text.length > limit
      ? `<details class="src-full"><summary>Показать целиком</summary><pre class="src-chunk">${escapeHtml(text)}</pre></details>`
      : '';

    return `<li class="src" data-used="${used}">
      <span class="src-score">${score}</span>
      <div class="src-path">${escapeHtml(title || file || 'Без заголовка')}</div>
      ${title && under ? `<div class="src-file">${escapeHtml(under)}</div>` : ''}
      ${short ? `<div class="src-text">${escapeHtml(short)}</div>${rest}` : ''}
    </li>`;
  }

  function section(title, body) {
    return `<div class="dbg-section"><h3>${escapeHtml(title)}</h3>${body}</div>`;
  }

  function kvBlock(obj, total) {
    // Числа — это миллисекунды, их форматируем. Текстовые значения
    // (режим, причина, продукты) выводим как есть, иначе они пропадают.
    const cell = (v) => (typeof v === 'number' ? formatMs(v) : escapeHtml(String(v)));
    const rows = Object.entries(obj || {})
      .filter(([, v]) => v != null && v !== '')
      .map(([k, v]) => `<dt>${escapeHtml(labelFor(k))}</dt><dd>${cell(v)}</dd>`)
      .join('');
    const totalRow = total != null
      ? `<dt>Всего</dt><dd>${formatMs(total)}</dd>`
      : '';
    return `<dl class="kv">${rows}${totalRow}</dl>`;
  }

  function labelFor(key) {
    return {
      retrieval: 'Поиск',
      generation: 'Ответ модели',
      total: 'Всего',
      'prompt_tokens': 'Токенов на вход',
      'completion_tokens': 'Токенов на выход',
    }[key] || key;
  }

  function chips(items) {
    return `<div class="chip-row">${items
      .map((t) => `<span class="chip chip-on">${escapeHtml(t)}</span>`)
      .join('')}</div>`;
  }

  function escapeHtml(value) {
    return String(value)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  // ======================================================================
  //  ДИАЛОГИ
  // ======================================================================

  async function openSessions() {
    await openDrawer('sessions');
    els.sessionsBody.innerHTML = '<p class="empty">Загрузка…</p>';
    try {
      const data = await api.sessions();
      const list = Array.isArray(data) ? data : data.sessions || [];
      renderSessions(list);
    } catch (error) {
      els.sessionsBody.innerHTML = '';
      const p = document.createElement('p');
      p.className = 'empty';
      p.textContent = error instanceof ApiError && error.status === 0
        ? 'Нет связи с сервером.'
        : `Не удалось загрузить список: ${error.message}`;
      els.sessionsBody.appendChild(p);
    }
  }

  function renderSessions(list) {
    if (!list.length) {
      els.sessionsBody.innerHTML = '<p class="empty">Пока ни одного диалога.</p>';
      return;
    }

    els.sessionsBody.replaceChildren();
    list.forEach((item) => {
      const id = item.session_id || item.id;
      const count = item.message_count ?? 0;
      const hasLead = item.lead_id != null || item.has_lead === true;

      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'session';
      if (id === state.sessionId) btn.setAttribute('aria-current', 'true');

      const top = document.createElement('div');
      top.className = 'session-top';

      const when = document.createElement('span');
      when.className = 'session-when';
      when.textContent = formatDate(item.created_at);

      if (hasLead) {
        const flag = document.createElement('span');
        flag.className = 'lead-flag';
        flag.textContent = 'заявка';
        top.append(flag, when);
      } else {
        top.appendChild(when);
      }

      const preview = document.createElement('div');
      preview.className = 'session-preview';
      preview.textContent = count
        ? `Сообщений: ${count}`
        : (item.preview || 'Без сообщений');

      btn.append(top, preview);
      btn.addEventListener('click', () => openSession(id));
      els.sessionsBody.appendChild(btn);
    });
  }

  async function openSession(id) {
    els.sessionsBody.innerHTML = '<p class="empty">Загрузка…</p>';
    try {
      const data = await api.session(id);
      const messages = data.messages || [];

      clearLog();
      if (!messages.length) {
        addSystemNote('В этом диалоге нет сообщений.');
      } else {
        messages.forEach((m) => {
          const role = m.role === 'user' ? 'user' : 'bot';
          addMessage(role, m.content, {
            mode: role === 'bot' ? m.mode : undefined,
            ms: role === 'bot' ? m.latency_ms : undefined,
          });
        });
      }

      // Просмотр прошлого диалога — только чтение, без отправки сообщений.
      state.viewingId = id === state.sessionId ? null : id;
      applyComposerState();
      els.viewBanner.hidden = state.viewingId === null;

      closeDrawer();
      scrollToEnd();
    } catch (error) {
      els.sessionsBody.innerHTML = '';
      const p = document.createElement('p');
      p.className = 'empty';
      p.textContent = `Не удалось открыть диалог: ${error.message}`;
      els.sessionsBody.appendChild(p);
    }
  }

  function formatDate(value) {
    if (!value) return '';
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return '';
    const today = new Date();
    const sameDay = date.toDateString() === today.toDateString();
    return sameDay
      ? date.toLocaleTimeString('ru-RU', { hour: '2-digit', minute: '2-digit' })
      : date.toLocaleDateString('ru-RU', { day: '2-digit', month: '2-digit' });
  }

  // ======================================================================
  //  ПАНЕЛИ
  // ======================================================================

  async function openDrawer(name) {
    const panel = els[name];
    if (!panel) return;

    // Открыта может быть только одна панель: иначе они наложатся друг на друга.
    els.debug.hidden = true;
    els.sessions.hidden = true;

    panel.hidden = false;
    els.scrim.hidden = false;

    // Фокус уходит в панель — с клавиатуры можно листать содержимое.
    const focusable = panel.querySelector('button, [href], input');
    if (focusable) focusable.focus();

    if (name === 'debug') {
      els.btnDebug.setAttribute('aria-pressed', 'true');
      state.debugOn = true;
      if (state.lastDebug) renderDebug(state.lastDebug);
    }
  }

  function closeDrawer() {
    const wasDebug = !els.debug.hidden;

    els.debug.hidden = true;
    els.sessions.hidden = true;
    els.scrim.hidden = true;
    els.btnDebug.setAttribute('aria-pressed', 'false');
    state.debugOn = false;

    // Возвращаем фокус туда, откуда панель открыли.
    if (wasDebug) els.btnDebug.focus();
    else if (state.viewingId === null) els.input.focus();
  }

  function toggleDebug() {
    if (els.debug.hidden) {
      openDrawer('debug');
    } else {
      closeDrawer();
    }
  }

  // ======================================================================
  //  СОБЫТИЯ
  // ======================================================================

  els.form.addEventListener('submit', (event) => {
    event.preventDefault();
    const text = els.input.value;
    els.input.value = '';
    autosize();
    send(text);
  });

  els.input.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      els.form.requestSubmit();
    }
  });

  els.input.addEventListener('input', autosize);

  function autosize() {
    els.input.style.height = 'auto';
    els.input.style.height = `${Math.min(els.input.scrollHeight, 160)}px`;
  }

  els.btnDebug.addEventListener('click', toggleDebug);
  els.btnSessions.addEventListener('click', openSessions);
  els.scrim.addEventListener('click', closeDrawer);
  els.btnBack.addEventListener('click', backToCurrent);

  document.querySelectorAll('[data-close]').forEach((btn) => {
    btn.addEventListener('click', closeDrawer);
  });

  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') closeDrawer();
  });

  els.reset.addEventListener('click', () => resetDialog());

  async function resetDialog() {
    if (state.busy) return;

    let freshId = null;
    try {
      if (state.sessionId) {
        const data = await api.reset(state.sessionId);
        freshId = data.session_id || data.id || null;
      }
    } catch (error) {
      // Нет связи — начинаем заново локально. Остальные ошибки показываем.
      if (!(error instanceof ApiError && error.status === 0)) {
        handleError(error);
        return;
      }
    }

    state.leadOffered = false;
    state.leadDone = false;
    state.lastDebug = null;

    if (freshId) {
      state.sessionId = freshId;
      localStorage.setItem(STORAGE_KEY, freshId);
    } else {
      state.sessionId = null;
      localStorage.removeItem(STORAGE_KEY);
    }

    state.viewingId = null;
    state.currentMessages = [];
    els.viewBanner.hidden = true;
    clearLog();
    els.debugBody.innerHTML =
      '<p class="empty">Задайте вопрос — здесь появится диагностика ответа.</p>';
    applyComposerState();
    els.input.focus();
    state.greeted = false;  // новый диалог снова начинается с приветствия
    state.pendingLead = false;
    greet();
    closeDrawer();
  }

  /** Вернуться из просмотра прошлого диалога к текущему. */
  function backToCurrent() {
    if (state.viewingId === null) return;
    state.viewingId = null;
    els.viewBanner.hidden = true;
    applyComposerState();
    restoreCurrentLog();
    els.input.focus();
  }

  /** Перерисовывает ленту текущего диалога (после возврата из просмотра). */
  function restoreCurrentLog() {
    clearLog();
    if (!state.currentMessages.length) {
      greet();
      return;
    }
    addMessage('bot', GREETING);
    state.currentMessages.forEach((m) => {
      addMessage(m.role, m.content, { mode: m.mode, ms: m.latency_ms });
    });

    // Карточка контактов перерисовывается, только если её ещё не заполнили.
    // Флаг снимаем, иначе offerLead() посчитает, что карточка уже показана.
    if (state.leadOffered && !state.leadDone) {
      state.leadOffered = false;
      offerLead();
    }
  }

  // ======================================================================
  //  СВЯЗЬ
  // ======================================================================

  window.addEventListener('online', () => {
    if (els.offline) els.offline.hidden = true;
  });

  window.addEventListener('offline', () => {
    if (els.offline) els.offline.hidden = false;
  });

  if (navigator.onLine === false && els.offline) els.offline.hidden = false;

  // ======================================================================
  //  СТАРТ
  // ======================================================================

  function greet() {
    if (state.greeted) return;
    state.greeted = true;
    addMessage('bot', GREETING);
  }

  /**
   * Поднимает переписку при открытии страницы.
   *
   * Если сессия уже была (человек обновил вкладку), история подтягивается
   * с сервера — иначе разговор обнулялся бы при каждом F5.
   */
  async function boot() {
    autosize();
    els.input.focus();

    if (!state.sessionId) {
      greet();
      try {
        await ensureSession();
      } catch {
        /* Сервер не поднят — ошибку покажем при отправке. */
      }
      return;
    }

    // Есть сохранённая сессия: пробуем восстановить её переписку.
    try {
      const data = await api.session(state.sessionId);
      const messages = data.messages || [];

      if (!messages.length) {
        greet();
        return;
      }

      // Приветствие не хранится на сервере — рисуем его первым,
      // иначе восстановленная переписка начинается «с середины».
      greet();

      messages.forEach((m) => {
        const role = m.role === 'user' ? 'user' : 'bot';
        addMessage(role, m.content, {
          mode: role === 'bot' ? m.mode : undefined,
          ms: role === 'bot' ? m.latency_ms : undefined,
        });
        state.currentMessages.push({
          role,
          content: m.content,
          mode: m.mode,
          latency_ms: m.latency_ms,
        });
        if (role === 'bot' && m.mode === 'ANSWER') state.leadOffered = true;
      });

      scrollToEnd();
    } catch (error) {
      // Сессия на сервере пропала (например, пустышку перезапустили
      // без сохранения) — начинаем разговор заново, без ошибки на экране.
      if (error instanceof ApiError && (error.status === 404 || error.status === 0)) {
        state.sessionId = null;
        localStorage.removeItem(STORAGE_KEY);
        clearLog();
        state.greeted = false;
        greet();
        ensureSession().catch(() => {});
        return;
      }
      clearLog();
      state.greeted = false;
      greet();
    }
  }

  boot();
})();
