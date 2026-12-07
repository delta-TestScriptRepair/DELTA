const viewDefinitions = {
  files: {
    name: '测试资料准备',
    title: '测试资料准备与格式归一化',
    step: 'STEP 01 · PREPARATION',
    description: '检查模型与输入文件的配对关系，整理统一格式的测试资料。',
  },
  errors: {
    name: '自动错误分析',
    title: '自动错误分析与错误分组',
    step: 'STEP 02 · ERROR ANALYSIS',
    description: '查看已保存的异常信息、错误类别及同组模型列表。',
  },
  inputs: {
    name: '输入缺失预修复',
    title: '输入缺失任务预修复',
    step: 'STEP 03 · INPUT GENERATION',
    description: '检查输入缺失记录，查看输入生成约定和项目现有输入函数。',
  },
  scripts: {
    name: '修复脚本生成',
    title: '按错误组生成修复脚本',
    step: 'STEP 04 · SCRIPT REGENERATION',
    description: '按轮次浏览候选修复函数，核对脚本与错误组的对应关系。',
  },
  rounds: {
    name: '多轮修复与验证',
    title: '修复应用、验证与第二轮调度',
    step: 'STEP 05 · MULTI-ROUND REPAIR',
    description: '对照程序调度顺序，理解两轮修复及验证后的对象去向。',
  },
  results: {
    name: '结果检查与归档',
    title: '批次结果检查与修复模式整理',
    step: 'STEP 06 · RESULT REVIEW',
    description: '核对当前目录中的模型、输入、候选脚本与错误记录。',
  },
};
const errorLabels = {
  'Structure Error': '结构错误',
  'Shape Error': '形状错误',
  'Type Error': '类型错误',
  'Function Error': '函数错误',
  'Attribute Error': '属性错误',
  'Import Error': '导入错误',
  'No Input Error': '输入缺失',
  'Other Error': '其他错误',
};
const state = {
  project: null,
  view: 'files',
  directory: 'input_files',
  query: '',
  errorRound: 'initial',
  selectedGroup: '',
  selectedInput: '',
  scriptRound: 'repairs',
  selectedScript: '',
  localPairs: null,
};
const element = id => document.getElementById(id);
const queryAll = selector => Array.from(document.querySelectorAll(selector));
const escapeHtml = value => String(value ?? '')
  .replaceAll('&', '&amp;')
  .replaceAll('<', '&lt;')
  .replaceAll('>', '&gt;')
  .replaceAll('"', '&quot;')
  .replaceAll("'", '&#39;');
function formatSize(bytes) {
  if (!Number.isFinite(bytes)) return '—';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}
function notify(message) {
  const toast = element('toast');
  toast.textContent = message;
  toast.hidden = false;
  clearTimeout(notify.timeout);
  notify.timeout = setTimeout(() => { toast.hidden = true; }, 2600);
}
function metrics(target, values) {
  element(target).innerHTML = values.map(item => `
    <div class="metric">
      <span class="metric-label">${escapeHtml(item.label)}</span>
      <strong class="metric-value">${escapeHtml(item.value)}</strong>
      <span class="metric-unit">${escapeHtml(item.unit ?? '')}</span>
    </div>
  `).join('');
}
function groupRecords(record) {
  return Object.entries(record ?? {}).flatMap(([type, entries]) =>
    Object.entries(entries).map(([id, value]) => ({
      id,
      type,
      message: value.message ?? '',
      models: Array.isArray(value.models) ? value.models : [],
    }))
  );
}
function setView(view, updateHash = true) {
  if (!viewDefinitions[view]) view = 'files';
  state.view = view;
  const definition = viewDefinitions[view];
  element('breadcrumb-name').textContent = definition.name;
  element('page-title').textContent = definition.title;
  element('page-step').textContent = definition.step;
  element('page-description').textContent = definition.description;
  queryAll('[data-panel]').forEach(panel => {
    panel.hidden = panel.dataset.panel !== view;
  });
  queryAll('[data-view]').forEach(button => {
    button.classList.toggle('active', button.dataset.view === view);
    button.setAttribute('aria-current', button.dataset.view === view ? 'page' : 'false');
  });
  if (updateHash) history.replaceState(null, '', `#${view}`);
  renderCurrentView();
}
function renderCurrentView() {
  if (!state.project) return;
  const renderers = {
    files: renderFiles,
    errors: renderErrors,
    inputs: renderInputs,
    scripts: renderScripts,
    rounds: renderRounds,
    results: renderResults,
  };
  renderers[state.view]();
}
function pairFiles(files) {
  const groups = new Map();
  files.forEach(file => {
    const name = file.name;
    if (!/\.(h5|pkl)$/i.test(name)) return;
    const base = name.replace(/\.(h5|pkl)$/i, '');
    const group = groups.get(base) ?? { name: base, model: null, input: null };
    if (name.toLowerCase().endsWith('.h5')) group.model = file;
    else group.input = file;
    groups.set(base, group);
  });
  return [...groups.values()].sort((a, b) => a.name.localeCompare(b.name));
}
function currentPairs() {
  if (state.localPairs) return state.localPairs;
  return pairFiles(state.project.directories[state.directory] ?? []);
}
function renderFiles() {
  const pairs = currentPairs();
  const models = pairs.filter(pair => pair.model);
  const matched = models.filter(pair => pair.input);
  const missing = models.filter(pair => !pair.input);
  metrics('file-metrics', [
    { label: '当前模型文件', value: models.length, unit: '个 .h5' },
    { label: '模型与输入配对', value: matched.length, unit: '组' },
    { label: '输入缺失', value: missing.length, unit: '个模型' },
  ]);
  const visible = pairs.filter(pair => pair.name.toLowerCase().includes(state.query.toLowerCase()));
  element('file-directory').textContent = state.localPairs ? '本地选中文件 / 仅检查配对' : `${state.directory}/`;
  element('file-table').innerHTML = visible.slice(0, 6).map(pair => `
    <tr>
      <td class="filename" title="${escapeHtml(pair.name)}">${escapeHtml(pair.name)}</td>
      <td>${pair.model ? '.h5' : '缺少模型'}</td>
      <td>${pair.input ? '.pkl' : '未找到同名输入'}</td>
      <td>${formatSize((pair.model?.size ?? 0) + (pair.input?.size ?? 0))}</td>
      <td><span class="badge ${!pair.model || !pair.input ? 'warning' : ''}">${pair.model && pair.input ? '已配对' : '待补齐'}</span></td>
    </tr>
  `).join('') || '<tr><td colspan="5" class="empty-state">当前没有匹配的模型资料</td></tr>';
  element('file-foot').textContent = `共 ${pairs.length} 组资料，当前展示 ${Math.min(visible.length, 6)} 组；文件配对检查不代表模型运行通过。`;
}
function getErrorGroups() {
  const source = state.errorRound === 'initial' ? 'error_info.json' : 'fail_error_info.json';
  return groupRecords(state.project.records[source]);
}
function renderErrors() {
  const groups = getErrorGroups();
  const models = new Set(groups.flatMap(group => group.models));
  metrics('error-metrics', [
    { label: '错误类别', value: new Set(groups.map(group => group.type)).size, unit: '类' },
    { label: '归一化错误组', value: groups.length, unit: '组' },
    { label: '记录关联模型', value: models.size, unit: '个' },
  ]);
  element('error-source').textContent = state.errorRound === 'initial' ? 'error_info.json' : 'fail_error_info.json';
  const selected = groups.find(group => group.id === state.selectedGroup) ?? groups[0];
  state.selectedGroup = selected?.id ?? '';
  element('error-groups').innerHTML = groups.map(group => `
    <button class="group-item ${group.id === state.selectedGroup ? 'active' : ''}" data-group="${escapeHtml(group.id)}">
      <strong>${escapeHtml(errorLabels[group.type] ?? group.type)}</strong>
      <small>${escapeHtml(group.id)}</small>
      <span class="group-count">关联 ${group.models.length} 个模型</span>
    </button>
  `).join('') || '<div class="empty-state">没有已保存的错误组</div>';
  element('error-detail-title').textContent = selected?.id ?? '错误详情';
  element('error-type').textContent = selected?.type ?? '无记录';
  element('error-message').textContent = selected?.message ?? '当前记录为空';
  element('error-models').innerHTML = (selected?.models ?? []).map(name => `<li>${escapeHtml(name)}</li>`).join('');
}
function missingInputModels() {
  return groupRecords(state.project.records['error_info.json'])
    .filter(group => group.type === 'No Input Error')
    .flatMap(group => group.models);
}
function findModel(name) {
  for (const [directory, files] of Object.entries(state.project.directories)) {
    const model = files.find(file => file.name === name);
    if (model) return { directory, model, input: files.find(file => file.name === name.replace(/\.h5$/, '.pkl')) };
  }
  return null;
}
function renderInputs() {
  element('input-process').innerHTML = [
    ['01', '读取输入缺失组'],
    ['02', '获取模型结构摘要'],
    ['03', '生成 build_test_input'],
    ['04', '保存输入并预测验证'],
  ].map(([number, name]) => `<div class="process-item"><span>${number}</span>${name}</div>`).join('');
  const models = missingInputModels();
  if (!models.includes(state.selectedInput)) state.selectedInput = models[0] ?? '';
  element('missing-input-list').innerHTML = models.map(name => `
    <button class="group-item ${state.selectedInput === name ? 'active' : ''}" data-input-model="${escapeHtml(name)}">
      <strong>${escapeHtml(name.replace('.h5', ''))}</strong>
      <small>历史错误记录：缺少 .pkl 输入</small>
    </button>
  `).join('') || '<div class="empty-state">没有输入缺失记录</div>';
  const found = findModel(state.selectedInput);
  const values = [
    ['模型文件', state.selectedInput || '未选择'],
    ['当前目录', found ? `${found.directory}/` : '当前目录未找到'],
    ['配套输入', found?.input ? '当前目录已存在同名 .pkl' : '当前目录未找到同名 .pkl'],
    ['函数约定', 'build_test_input() → NumPy array'],
    ['保存路径', state.selectedInput.replace(/\.h5$/, '.pkl') || '—'],
  ];
  element('input-details').innerHTML = values.map(([label, value]) => `<dt>${label}</dt><dd>${escapeHtml(value)}</dd>`).join('');
  element('input-code').textContent = state.project.inputCode || '尚无保存的输入生成样例';
}
function scriptFiles() {
  return state.project.scripts.filter(file => file.directory === state.scriptRound);
}
function renderScripts() {
  const files = scriptFiles();
  const selected = files.find(file => file.path === state.selectedScript) ?? files[0];
  state.selectedScript = selected?.path ?? '';
  element('script-count').textContent = `${files.length} 个文件`;
  element('script-list').innerHTML = files.map(file => `
    <button class="group-item ${file.path === state.selectedScript ? 'active' : ''}" data-script="${escapeHtml(file.path)}">
      <strong>${escapeHtml(file.name)}</strong>
      <small>${escapeHtml(file.directory)}/</small>
      <span class="group-count">${file.lines} 行 · ${formatSize(file.size)}</span>
    </button>
  `).join('') || '<div class="empty-state">当前轮次尚无已保存脚本</div>';
  element('script-title').textContent = selected?.name ?? '修复代码';
  element('script-meta').textContent = selected ? `${selected.path} · 读取实际文件内容` : '';
  element('script-code').textContent = selected?.content ?? '尚无脚本';
  element('download-script').disabled = !selected;
}
function renderRounds() {
  metrics('round-metrics', [
    { label: '普通修复轮次上限', value: '2', unit: '轮' },
    { label: '第一轮保存脚本', value: state.project.scripts.filter(file => file.directory === 'repairs').length, unit: '个' },
    { label: '第二轮保存脚本', value: state.project.scripts.filter(file => file.directory === 'repairs2').length, unit: '个' },
  ]);
  const rounds = [
    { number: 'ROUND 01', title: '首轮修复', source: 'error_info.json', steps: ['处理输入缺失组', '按错误组生成 repairs/*.py', '应用候选函数并保存模型', '重新加载并执行预测'], output: 'fail_error_info.json' },
    { number: 'ROUND 02', title: '反馈修复', source: 'fail_error_info.json', steps: ['再次处理输入缺失组', '生成第二轮 repairs2/*.py', '应用新修复函数并验证', '成功归档或保留失败对象'], output: 'failure_info.json' },
  ];
  element('round-timeline').innerHTML = rounds.map(round => `
    <div class="round-card">
      <span class="round-number">${round.number}</span><h3>${round.title}</h3>
      <code>读取 ${round.source}</code>
      <ol>${round.steps.map(step => `<li>${step}</li>`).join('')}</ol>
      <code>错误输出 ${round.output}</code>
    </div>
  `).join('');
  const checks = [
    ['模型构建', '候选函数返回可保存模型', '记录错误，保留待处理对象'],
    ['模型加载与预测', '可重新加载且预测返回 Success', '普通修复更新错误组'],
    ['第二轮预测失败', '成功对象进入 output_files', '预测失败可进入 failure_files'],
    ['缺失输入预修复', '生成输入后预测通过', '失败可能仅留在 gpt_input'],
  ];
  element('validation-table').innerHTML = checks.map(row => `<tr>${row.map(cell => `<td>${cell}</td>`).join('')}</tr>`).join('');
}
function renderResults() {
  const files = state.project.directories;
  const countModels = name => (files[name] ?? []).filter(file => file.name.endsWith('.h5')).length;
  metrics('result-metrics', [
    { label: '当前 output_files 模型', value: countModels('output_files'), unit: '个' },
    { label: '当前待处理模型', value: countModels('gpt_input'), unit: '个' },
    { label: '当前失败目录模型', value: countModels('failure_files'), unit: '个' },
  ]);
  const rows = [
    ['output_files', '执行通过对象的模型与输入', '需结合本批次清单复核'],
    ['gpt_input', '待修复或未成功处理对象', '同时检查目录残留'],
    ['failure_files', '第二轮预测失败对象', '不是全部失败的唯一清单'],
    ['repairs', '第一轮组级修复脚本', '可回看并归纳修复模式'],
    ['repairs2', '第二轮组级修复脚本', '对照最新错误记录检查'],
  ];
  element('artifact-table').innerHTML = rows.map(([directory, label, note]) => `<tr><td><code>${directory}/</code></td><td>${label}</td><td>${(files[directory] ?? []).length}</td><td>${note}</td></tr>`).join('');
  element('review-checks').innerHTML = [
    '核对模型与输入是否配套',
    '同时检查两个失败相关目录',
    '区分历史资料与当前批次',
    '修复函数供人工归纳生成规则',
  ].map(text => `<p>✓ ${text}</p>`).join('');
}
function download(name, text, type = 'text/plain') {
  const blob = new Blob([text], { type: `${type};charset=utf-8` });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
async function loadProject() {
  element('connection').textContent = '正在读取项目';
  try {
    const response = await fetch('/api/project', { cache: 'no-store' });
    if (!response.ok) throw new Error(`读取失败：${response.status}`);
    state.project = await response.json();
    element('connection').textContent = '本地资料已加载';
    element('status-text').textContent = '资料来源：DELTA-main 当前目录与已保存 JSON';
    renderCurrentView();
  } catch (error) {
    element('connection').textContent = '资料读取失败';
    element('status-text').textContent = error.message;
    notify('请使用本地启动脚本打开此界面');
  }
}
function bindEvents() {
  element('navigation').addEventListener('click', event => {
    const target = event.target.closest('[data-view]');
    if (target) setView(target.dataset.view);
  });
  element('source-tabs').addEventListener('click', event => {
    const target = event.target.closest('[data-directory]');
    if (!target) return;
    state.directory = target.dataset.directory;
    state.localPairs = null;
    queryAll('[data-directory]').forEach(button => button.classList.toggle('selected', button === target));
    renderFiles();
  });
  element('file-search').addEventListener('input', event => {
    state.query = event.target.value;
    renderFiles();
  });
  element('error-round-tabs').addEventListener('click', event => {
    const target = event.target.closest('[data-error-round]');
    if (!target) return;
    state.errorRound = target.dataset.errorRound;
    state.selectedGroup = '';
    queryAll('[data-error-round]').forEach(button => button.classList.toggle('selected', button === target));
    renderErrors();
  });
  element('error-groups').addEventListener('click', event => {
    const target = event.target.closest('[data-group]');
    if (!target) return;
    state.selectedGroup = target.dataset.group;
    renderErrors();
  });
  element('missing-input-list').addEventListener('click', event => {
    const target = event.target.closest('[data-input-model]');
    if (!target) return;
    state.selectedInput = target.dataset.inputModel;
    renderInputs();
  });
  element('script-round-tabs').addEventListener('click', event => {
    const target = event.target.closest('[data-script-round]');
    if (!target) return;
    state.scriptRound = target.dataset.scriptRound;
    state.selectedScript = '';
    queryAll('[data-script-round]').forEach(button => button.classList.toggle('selected', button === target));
    renderScripts();
  });
  element('script-list').addEventListener('click', event => {
    const target = event.target.closest('[data-script]');
    if (!target) return;
    state.selectedScript = target.dataset.script;
    renderScripts();
  });
  element('choose-files').addEventListener('click', () => element('local-files').click());
  element('local-files').addEventListener('change', event => {
    state.localPairs = pairFiles(Array.from(event.target.files));
    renderFiles();
    notify('已在浏览器中完成文件名配对检查，文件未上传');
  });
  queryAll('[data-copy]').forEach(button => button.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(element(button.dataset.copy).textContent);
      notify('代码已复制');
    } catch {
      notify('当前浏览器未允许剪贴板，请手动选中复制');
    }
  }));
  element('download-script').addEventListener('click', () => {
    const file = state.project.scripts.find(item => item.path === state.selectedScript);
    if (file) download(file.name, file.content);
  });
  element('download-summary').addEventListener('click', () => {
    if (!state.project) return;
    const summary = {
      software: state.project.software,
      view: state.view,
      directories: Object.fromEntries(Object.entries(state.project.directories).map(([name, files]) => [name, files.map(file => file.name)])),
      records: state.project.records,
      note: '当前项目文件资料摘要，不代表新执行结果',
    };
    download('DELTA-项目资料摘要.json', JSON.stringify(summary, null, 2), 'application/json');
  });
  element('refresh-project').addEventListener('click', async () => {
    state.localPairs = null;
    await loadProject();
    notify('已重新读取项目现有资料');
  });
  element('show-output-files').addEventListener('click', () => {
    state.directory = 'output_files';
    state.localPairs = null;
    setView('files');
    queryAll('[data-directory]').forEach(button => button.classList.toggle('selected', button.dataset.directory === 'output_files'));
  });
  window.addEventListener('hashchange', () => setView(location.hash.slice(1), false));
}
bindEvents();
setView(location.hash.slice(1) || 'files', false);
await loadProject();
