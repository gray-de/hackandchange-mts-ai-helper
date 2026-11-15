/**
 * Проверка интерфейса на типовых сценариях.
 *
 * Поднимает заглушку сервера, открывает настоящую страницу чата в имитации
 * браузера (jsdom) и проходит те же шаги, что человек: пишет сообщение,
 * открывает отладку, оставляет заявку. Смотрит при этом на то, что видно
 * на экране, а не на внутренние функции.
 *
 * Запуск:  cd web/tests && npm install && npm test
 *
 * Браузер не нужен: jsdom — это обычная библиотека для Node, она не запускает
 * отдельный процесс и работает там, где настоящий браузер запуститься не может.
 */
import { spawn } from 'node:child_process';
import { readFileSync, rmSync, existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import net from 'node:net';
import path from 'node:path';
import { JSDOM } from 'jsdom';

const here = path.dirname(fileURLToPath(import.meta.url));
const webDir = path.resolve(here, '..');
const rootDir = path.resolve(webDir, '..');
const statePath = path.join(here, '.tmp-state.json');

const pythonExe = process.platform === 'win32'
  ? path.join(rootDir, '.venv', 'Scripts', 'python.exe')
  : path.join(rootDir, '.venv', 'bin', 'python');

const html = readFileSync(path.join(webDir, 'static', 'index.html'), 'utf8');
const appJs = readFileSync(path.join(webDir, 'static', 'app.js'), 'utf8');

// ---------------------------------------------------------------- утилиты

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function check(condition, message) {
  if (!condition) throw new Error(message);
}

async function waitFor(probe, label, timeoutMs = 15000) {
  const startedAt = Date.now();
  for (;;) {
    const value = await probe();
    if (value) return value;
    if (Date.now() - startedAt > timeoutMs) {
      throw new Error(`не дождались за ${timeoutMs} мс: ${label}`);
    }
    await sleep(40);
  }
}

/** Текст реплики без служебной подписи (режим и время). */
function bubbleText(node) {
  const bubble = node.querySelector('.bubble');
  if (!bubble) return '';
  return (bubble.childNodes[0]?.textContent || '').trim();
}

function botMessages(w) {
  return [...w.document.querySelectorAll('#log .msg-bot')];
}

function userMessages(w) {
  return [...w.document.querySelectorAll('#log .msg-user')];
}

function lastBotText(w) {
  const list = botMessages(w);
  return list.length ? bubbleText(list[list.length - 1]) : '';
}

/** Последняя реплика консультанта как элемент — для проверки метки режима. */
function lastBotNode(w) {
  const list = botMessages(w);
  return list.length ? list[list.length - 1] : null;
}

// ---------------------------------------------------------------- страница

/**
 * Открывает страницу так, как её видит человек: свежий браузер, чистые
 * сохранения, запросы уходят на заглушку.
 */
function openPage(base) {
  const dom = new JSDOM(html, {
    url: `${base}/`,
    runScripts: 'dangerously',
    pretendToBeVisual: true,
  });
  const w = dom.window;

  // В браузере адреса относительные, здесь нужен полный адрес заглушки.
  // Заодно запоминаем обращения: по ним видно, в какой диалог ушло сообщение.
  w.__calls = [];
  w.fetch = async (input, init) => {
    const url = String(input);
    w.__calls.push(`${(init && init.method) || 'GET'} ${url}`);
    return fetch(new URL(url, `${base}/`), init);
  };

  const script = w.document.createElement('script');
  script.textContent = appJs;
  w.document.body.appendChild(script);

  return w;
}

async function openReadyPage(base) {
  const w = openPage(base);
  await waitFor(
    () => botMessages(w).length > 0,
    'приветствие на странице',
  );
  return w;
}

/** Пишет сообщение и ждёт, пока появится ответ консультанта. */
async function ask(w, text) {
  const before = botMessages(w).length;
  const input = w.document.querySelector('#input');
  input.value = text;
  input.dispatchEvent(new w.Event('input', { bubbles: true }));
  w.document.querySelector('#form').dispatchEvent(
    new w.Event('submit', { bubbles: true, cancelable: true }),
  );
  await waitFor(
    () => botMessages(w).length > before,
    `ответ на «${text.slice(0, 30)}»`,
  );
  return lastBotText(w);
}

/** Подменяет ответы сервера на заданные — для проверки редких случаев. */
function fakeReplies(w, replies) {
  let index = 0;
  w.fetch = async (input, init) => {
    const url = String(input);
    if (url.includes('/messages')) {
      const reply = replies[Math.min(index, replies.length - 1)];
      index += 1;
      await sleep(10);
      return fakeResponse(reply, 201);
    }
    return fetch(new URL(url, w.location.href), init);
  };
}

/**
 * Ответ сервера в том виде, в каком его ждёт страница.
 * Собираем вручную: в имитации браузера нет встроенного Response.
 */
function fakeResponse(payload, status) {
  return {
    ok: status >= 200 && status < 300,
    status,
    async text() {
      return JSON.stringify(payload);
    },
  };
}

// ---------------------------------------------------------------- запуск

async function freePort() {
  return new Promise((resolve, reject) => {
    const server = net.createServer();
    server.on('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const { port } = server.address();
      server.close(() => resolve(port));
    });
  });
}

async function startMock() {
  if (!existsSync(pythonExe)) {
    throw new Error(`не найден Python: ${pythonExe}`);
  }
  const port = await freePort();
  rmSync(statePath, { force: true });

  const child = spawn(
    pythonExe,
    ['mock_server.py', '--port', String(port)],
    {
      cwd: webDir,
      stdio: 'ignore', // вывод не перехватываем: под песочницей это запрещено
      env: { ...process.env, MOCK_STATE_FILE: statePath },
    },
  );

  const base = `http://127.0.0.1:${port}`;
  await waitFor(async () => {
    try {
      const response = await fetch(`${base}/api/sessions`);
      return response.ok;
    } catch {
      return false;
    }
  }, 'запуск заглушки');

  return { child, base };
}

// ---------------------------------------------------------------- сценарии

const scenarios = [
  {
    name: 'Страница открывается с приветствием',
    async run(base) {
      const w = await openReadyPage(base);
      const text = lastBotText(w);
      check(text.startsWith('Здравствуйте'), `приветствие не то: «${text.slice(0, 40)}»`);
      check(!w.document.querySelector('#input').disabled, 'поле ввода заблокировано');
    },
  },

  {
    name: 'На вопрос приходит уточнение, а не пустота',
    async run(base) {
      const w = await openReadyPage(base);
      await ask(w, 'Выросли счета за свет');
      check(botMessages(w).length === 2, 'должно быть приветствие и ответ');
      const badge = lastBotNode(w).querySelector('.badge');
      check(badge && badge.textContent === 'Уточнение', `метка режима: «${badge?.textContent}»`);
    },
  },

  {
    name: 'Ответ на уточнение получает содержательный ответ',
    async run(base) {
      const w = await openReadyPage(base);
      await ask(w, 'Выросли счета за свет');
      const answer = await ask(w, 'Один объект, первая категория');
      check(answer.length > 80, `ответ слишком короткий: «${answer.slice(0, 40)}»`);
      const badge = lastBotNode(w).querySelector('.badge');
      const seen = botMessages(w)
        .map((n) => `${n.querySelector('.badge')?.textContent}:${bubbleText(n).slice(0, 25)}`)
        .join(' || ');
      check(badge && badge.textContent === 'Ответ', `метка режима: «${badge?.textContent}»; лента: ${seen}`);
    },
  },

  {
    name: 'Пока бот ждёт ответа, карточку заявки не показываем',
    async run(base) {
      const w = await openReadyPage(base);
      // Заглушка на уточнении заявку не предлагает, поэтому берём случай,
      // где сервер предлагает контакт и одновременно задаёт вопрос.
      fakeReplies(w, [
        { text: 'Есть ли у вас счётчики по цехам?', mode: 'ANSWER', suggest_lead: true },
      ]);

      const reply = await ask(w, 'Хотим расчёт');
      check(reply.trim().endsWith('?'), 'подставленный ответ должен кончаться вопросом');
      check(!w.document.querySelector('.lead-card'), 'карточка появилась, хотя бот ждёт ответа');
    },
  },

  {
    name: 'Карточка заявки появляется, когда бот закончил без вопроса',
    async run(base) {
      const w = await openReadyPage(base);
      await ask(w, 'Выросли счета за свет');
      const reply = await ask(w, 'Один объект, первая категория');
      check(!reply.trim().endsWith('?'), `ответ закончился вопросом: «${reply.slice(-60)}»; обращения: ${w.__calls.join(' → ')}`);
      check(w.document.querySelector('.lead-card'), 'карточки нет, хотя разговор закончен');
    },
  },

  {
    name: 'Отложенная карточка выходит на следующем ответе',
    async run(base) {
      const w = await openReadyPage(base);
      fakeReplies(w, [
        { text: 'Есть ли у вас счётчики по цехам?', mode: 'ANSWER', suggest_lead: true },
        { text: 'Понятно, спасибо за ответ.', mode: 'ANSWER', suggest_lead: false },
      ]);

      await ask(w, 'Хотим расчёт');
      check(!w.document.querySelector('.lead-card'), 'карточка вышла слишком рано');

      await ask(w, 'Да, счётчики есть');
      check(w.document.querySelector('.lead-card'), 'отложенная карточка не вышла');
    },
  },

  {
    name: 'Заявка отправляется и подтверждается',
    async run(base) {
      const w = await openReadyPage(base);
      await ask(w, 'Выросли счета за свет');
      await ask(w, 'Один объект, первая категория');

      const card = w.document.querySelector('.lead-card');
      check(card, 'карточки заявки нет');

      w.document.querySelector('#lead-tel').value = '+7 900 111-22-33';
      w.document.querySelector('#lead-name').value = 'Иван';
      w.document
        .querySelector('.lead-actions button[type="submit"]')
        .dispatchEvent(new w.MouseEvent('click', { bubbles: true }));

      await waitFor(
        () => w.document.querySelector('.lead-done'),
        'подтверждение заявки',
      );
      const summary = w.document.querySelector('.lead-summary');
      check(summary && summary.textContent.length > 10, 'резюме заявки пустое');
    },
  },

  {
    name: 'Заявка не уходит с коротким телефоном',
    async run(base) {
      const w = await openReadyPage(base);
      await ask(w, 'Выросли счета за свет');
      await ask(w, 'Один объект, первая категория');

      w.document.querySelector('#lead-tel').value = '123';
      w.document
        .querySelector('.lead-actions button[type="submit"]')
        .dispatchEvent(new w.MouseEvent('click', { bubbles: true }));

      await sleep(200);
      const error = w.document.querySelector('#lead-tel-error');
      check(error && error.textContent.includes('10 цифр'), 'нет подсказки про телефон');
      check(!w.document.querySelector('.lead-done'), 'заявка ушла с неполным телефоном');
    },
  },

  {
    name: 'Новый диалог очищает ленту и здоровается снова',
    async run(base) {
      const w = await openReadyPage(base);
      await ask(w, 'Выросли счета за свет');

      w.document.querySelector('#btn-reset').dispatchEvent(
        new w.MouseEvent('click', { bubbles: true }),
      );

      await waitFor(
        () => botMessages(w).length === 1 && userMessages(w).length === 0,
        'очистка ленты',
      );
      check(lastBotText(w).startsWith('Здравствуйте'), 'приветствия после сброса нет');
    },
  },

  {
    name: 'Отладка показывает значения, а не пустые строки',
    async run(base) {
      const w = await openReadyPage(base);
      await ask(w, 'Выросли счета за свет');

      w.document.querySelector('#btn-debug').dispatchEvent(
        new w.MouseEvent('click', { bubbles: true }),
      );

      const body = w.document.querySelector('#debug-body');
      await waitFor(
        () => body.querySelector('.kv'),
        'диагностика в панели',
      );

      const values = [...body.querySelectorAll('.kv dd')].map((d) => d.textContent.trim());
      check(values.length >= 4, `строк мало: ${values.length}`);
      check(values.every((v) => v.length > 0), `есть пустые значения: ${JSON.stringify(values)}`);

      const text = body.textContent;
      check(text.includes('Уточнение'), 'в отладке нет режима «Уточнение»');
      check(!text.includes('undefined'), 'в отладке проскочило «undefined»');
      check(!text.includes('NaN'), 'в отладке проскочило «NaN»');
    },
  },

  {
    name: 'Источники в отладке подписаны заголовком',
    async run(base) {
      const w = await openReadyPage(base);
      await ask(w, 'Выросли счета за свет');
      w.document.querySelector('#btn-debug').dispatchEvent(
        new w.MouseEvent('click', { bubbles: true }),
      );

      const body = w.document.querySelector('#debug-body');
      await waitFor(() => body.querySelector('.src'), 'список источников');
      const first = body.querySelector('.src');
      check(
        !first.textContent.includes('Без заголовка'),
        'источник без заголовка — путь не разобрался',
      );
    },
  },

  {
    name: 'В отладке подписаны вопрос человека и запрос для поиска',
    async run(base) {
      const w = await openReadyPage(base);
      await ask(w, 'Выросли счета за свет');

      // Сервер присылает два разных текста: что написал человек и с чем система
      // пошла в базу знаний. Без подписей это два одинаковых серых блока.
      fakeReplies(w, [{
        text: 'Счётчики проверяются по профилю нагрузки.',
        mode: 'ANSWER',
        debug: {
          q_last: 'А если два счётчика?',
          q_ctx: 'Выросли счета за свет\nА если два счётчика?\nУточню: какой у вас тариф?',
        },
      }]);
      await ask(w, 'А если два счётчика?');

      w.document.querySelector('#btn-debug').dispatchEvent(
        new w.MouseEvent('click', { bubbles: true }),
      );

      const body = w.document.querySelector('#debug-body');
      await waitFor(() => body.querySelector('.q-label'), 'подписи запросов');

      const labels = [...body.querySelectorAll('.q-label')]
        .map((node) => node.textContent.trim());
      check(labels.length === 2, `подписей ${labels.length}: ${JSON.stringify(labels)}`);
      check(labels[0] === 'Ваш вопрос', `первая подпись: «${labels[0]}»`);
      check(labels[1] === 'Запрос для поиска', `вторая подпись: «${labels[1]}»`);
    },
  },

  {
    name: 'Одинаковый запрос не дублируется',
    async run(base) {
      const w = await openReadyPage(base);
      await ask(w, 'Выросли счета за свет');

      w.document.querySelector('#btn-debug').dispatchEvent(
        new w.MouseEvent('click', { bubbles: true }),
      );

      const body = w.document.querySelector('#debug-body');
      await waitFor(() => body.querySelector('.q-label'), 'подпись запроса');

      const labels = [...body.querySelectorAll('.q-label')]
        .map((node) => node.textContent.trim());
      check(labels.length === 1, `подписей ${labels.length}: ${JSON.stringify(labels)}`);
      check(
        labels[0] === 'Ваш вопрос — он же запрос для поиска',
        `подпись: «${labels[0]}»`,
      );
      const blocks = body.querySelectorAll('pre.q');
      check(blocks.length === 1, `блоков с текстом ${blocks.length}, текст задвоился`);
    },
  },

  {
    name: 'Запрос для поиска разложен на реплики и вопрос консультанта',
    async run(base) {
      const w = await openReadyPage(base);
      await ask(w, 'Выросли счета за свет');

      // Сервер присылает запрос по частям: из чего он склеен, видно сразу.
      fakeReplies(w, [{
        text: 'Счётчики проверяются по профилю нагрузки.',
        mode: 'ANSWER',
        debug: {
          q_last: 'А если два счётчика?',
          q_ctx: 'Выросли счета за свет\nА если два счётчика?\nПодскажите, какой у вас тариф?',
          q_user: 'Выросли счета за свет\nА если два счётчика?',
          q_ask: 'Подскажите, какой у вас тариф?',
        },
      }]);
      await ask(w, 'А если два счётчика?');

      w.document.querySelector('#btn-debug').dispatchEvent(
        new w.MouseEvent('click', { bubbles: true }),
      );

      const body = w.document.querySelector('#debug-body');
      await waitFor(() => body.querySelector('.q-part'), 'части запроса');

      const roles = [...body.querySelectorAll('.q-part-label')]
        .map((node) => node.textContent.trim());
      check(roles.length === 2, `частей ${roles.length}: ${JSON.stringify(roles)}`);
      check(roles[0] === 'Ваши реплики', `первая часть: «${roles[0]}»`);
      check(roles[1] === 'Вопрос консультанта', `вторая часть: «${roles[1]}»`);

      const parts = [...body.querySelectorAll('.q-part')].map((node) => node.textContent);
      check(parts[0].includes('Выросли счета за свет'), 'в репликах нет первой фразы');
      check(parts[1].includes('какой у вас тариф'), 'в вопросе консультанта нет текста');
    },
  },

  {
    name: 'У документа видно фрагмент, из которого взят ответ',
    async run(base) {
      const w = await openReadyPage(base);
      await ask(w, 'Сколько стоит солнечная станция');

      w.document.querySelector('#btn-debug').dispatchEvent(
        new w.MouseEvent('click', { bubbles: true }),
      );

      const body = w.document.querySelector('#debug-body');
      await waitFor(() => body.querySelector('.src-text'), 'текст фрагмента');

      const excerpts = [...body.querySelectorAll('.src-text')];
      check(excerpts.length > 0, 'ни у одного документа нет фрагмента');
      check(
        excerpts[0].textContent.trim().length > 20,
        'фрагмент подозрительно короткий',
      );

      const full = body.querySelector('.src-full pre');
      check(full, 'длинный фрагмент нечем раскрыть');
      check(
        full.textContent.length > excerpts[0].textContent.length,
        'в раскрытом виде тот же обрезанный текст',
      );
    },
  },

  {
    name: 'Ошибка сервера читается по-человечески',
    async run(base) {
      const w = await openReadyPage(base);
      w.fetch = async () => fakeResponse(
        { detail: [{ msg: 'Поле обязательно', loc: ['body', 'message'] }] },
        422,
      );

      await ask(w, 'Проверка ошибки').catch(() => {});
      await waitFor(
        () => lastBotText(w).includes('Поле обязательно'),
        'понятный текст ошибки',
      );
      const text = w.document.querySelector('#log').textContent;
      check(!text.includes('[object Object]'), 'ошибка показана как [object Object]');
    },
  },

  {
    name: 'Список диалогов показывает прошлые разговоры',
    async run(base) {
      const w = await openReadyPage(base);
      await ask(w, 'Выросли счета за свет');

      w.document.querySelector('#btn-sessions').dispatchEvent(
        new w.MouseEvent('click', { bubbles: true }),
      );

      const body = w.document.querySelector('#sessions-body');
      await waitFor(() => body.querySelector('.session'), 'запись в списке диалогов');
      check(body.textContent.includes('Сообщений'), 'у записи нет числа сообщений');
    },
  },
];

// ---------------------------------------------------------------- прогон

async function main() {
  let mock;
  let failed = 0;

  try {
    mock = await startMock();
    console.log(`Заглушка сервера: ${mock.base}\n`);
  } catch (error) {
    console.error(`Не удалось поднять заглушку: ${error.message}`);
    process.exit(1);
  }

  for (const scenario of scenarios) {
    const startedAt = Date.now();
    try {
      await scenario.run(mock.base);
      const spent = ((Date.now() - startedAt) / 1000).toFixed(1);
      console.log(`  ✓ ${scenario.name}  (${spent} с)`);
    } catch (error) {
      failed += 1;
      console.log(`  ✗ ${scenario.name}`);
      console.log(`      ${error.message}`);
    }
  }

  console.log('');
  const total = scenarios.length;
  if (failed === 0) {
    console.log(`Все проверки пройдены: ${total} из ${total}.`);
  } else {
    console.log(`Не прошло: ${failed} из ${total}.`);
  }

  mock.child.kill();
  rmSync(statePath, { force: true });

  process.exit(failed === 0 ? 0 : 1);
}

main();
