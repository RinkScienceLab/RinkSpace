(() => {
  'use strict';
  const byId = id => document.getElementById(id);
  const rows = Array.from(document.querySelectorAll('[data-item]'));
  const groups = Array.from(document.querySelectorAll('[data-group]'));
  const search = byId('query');
  const sorter = byId('sort');
  const eventPick = byId('event-pick');
  const choices = byId('event-choices');
  const jump = byId('jump-pick');
  const topic = byId('topic');
  if (topic) {
    const view = () => {
      for (const section of document.querySelectorAll('[data-topic]')) {
        section.hidden = section.dataset.topic !== topic.value;
      }
    };
    function openTopic() {
      const target=['#refit-replay','#refit-endpoints','#refit-peaks'].includes(location.hash) && byId(location.hash.slice(1));
      if (target) topic.value=target.dataset.topic;
      if (target || location.hash==='#refit') byId('refit').open=true;
      view();
    }
    topic.addEventListener('change', view);
    window.addEventListener('hashchange', openTopic);
    openTopic();
  }
  const audit = byId('batch-report');
  if (audit) {
    const chapter = byId('chapter');
    const follow = () => {
      const key = location.hash.slice(1);
      const target = byId(key);
      if (!target || !audit.contains(target)) return;
      audit.open = true;
      if (key.startsWith('audit-')) chapter.value = key;
      target.scrollIntoView({block:'start'});
    };
    const show = key => {
      if ('#' + key !== location.hash) location.hash = key;
      else follow();
    };
    document.querySelector('a[href="#batch-report"]').addEventListener('click', e => {
      if (e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
      e.preventDefault();
      show('batch-report');
    });
    chapter.addEventListener('change', () => show(chapter.value));
    window.addEventListener('hashchange',follow);
    if (location.hash) follow();
  }
  function compare() {
    if (!jump) return;
    const selected = Array.from(byId('list').querySelectorAll('[data-item]:not([hidden])')).map(row => row.dataset.slug);
    let shown = 0;
    for (const table of document.querySelectorAll('[data-element]')) {
      table.hidden = table.dataset.element !== jump.value;
      const body = table.querySelector('tbody');
      const entries = Array.from(body.rows);
      for (const row of entries) {
        row.hidden = !selected.includes(row.dataset.for);
        if (!row.hidden && !table.hidden) shown++;
      }
      body.append(...entries.sort((a,b) => selected.indexOf(a.dataset.for)-selected.indexOf(b.dataset.for)));
    }
    byId('no-jump').hidden = shown !== 0;
  }
  const normalize = s => s.normalize('NFKC').toLowerCase().replace(/[\s_·.]+/g,'');
  function filter() {
    const words = search.value.trim().split(/\s+/).map(normalize);
    const event = eventPick?.value || choices?.querySelector('input:checked')?.value;
    let count = 0;
    for (const row of rows) {
      const all = normalize(row.dataset.search + row.querySelector('h3').textContent);
      const other = event && row.closest('[data-event]').dataset.event !== event;
      row.hidden = other || !words.every(word => all.includes(word));
      if (!row.hidden) count++;
    }
    if (topic) {
      const shown = new Set(rows.filter(r => !r.hidden).map(r => r.querySelector('a.photo').getAttribute('href')));
      for (const row of document.querySelectorAll('[data-refit]')) row.hidden = !shown.has(row.dataset.refit);
      byId('refit').hidden = count === 0;
    }
    for (const group of groups) group.hidden = !group.querySelector('[data-item]:not([hidden])');
    byId('empty').hidden = count !== 0;
    byId('counter').textContent = count + ' / ' + rows.length + ' 套节目';
    compare();
  }
  function sort() {
    const key = sorter.value;
    const items = rows.slice().sort((a,b) => {
      if (key === 'name') return a.dataset.name.localeCompare(b.dataset.name,'zh-Hans');
      if (key === 'order') return +a.dataset.order - +b.dataset.order;
      return +b.dataset[key] - +a.dataset[key] || +a.dataset.order - +b.dataset.order;
    });
    byId('list').append(...items);
    compare();
  }
  if (sorter) {
    sorter.addEventListener('change',sort);
    sort();
  }
  search.addEventListener('input',filter);
  if (eventPick) eventPick.addEventListener('change',filter);
  if (choices) choices.addEventListener('change',filter);
  if (jump) jump.addEventListener('change',compare);
  filter();
})();
