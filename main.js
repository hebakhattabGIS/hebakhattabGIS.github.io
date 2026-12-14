{
  const menu = document.getElementById('menu');
  const links = document.getElementById('links');
  const setMenu = open => {
    links.classList.toggle('open', open);
    menu.setAttribute('aria-expanded', String(open));
    menu.textContent = open ? '✕' : '☰';
  };
  menu.addEventListener('click', () => setMenu(!links.classList.contains('open')));
  links.addEventListener('click', e => { if (e.target.closest('a')) setMenu(false); });

  // Project filters
  const buttons = [...document.querySelectorAll('.filters button')];
  const cards = [...document.querySelectorAll('#cards .card')];
  const pro = document.querySelector('.pro');
  buttons.forEach(b => b.addEventListener('click', () => {
    const f = b.dataset.f;
    buttons.forEach(x => x.setAttribute('aria-pressed', String(x === b)));
    cards.forEach(c => { c.hidden = f !== 'all' && !c.dataset.k.split(' ').includes(f); });
    pro.hidden = f === 'ai';
  }));

  // Case study views, opened by #case-... in the address
  const cases = [...document.querySelectorAll('section.case')];
  const route = () => {
    const id = location.hash.slice(1);
    const hit = cases.find(c => c.id === id);
    cases.forEach(c => { c.hidden = c !== hit; });
    document.body.classList.toggle('reading', !!hit);
    if (hit) { window.scrollTo(0, 0); hit.querySelector('h1').focus({preventScroll: true}); }
    else if (id) { const t = document.getElementById(id); if (t) t.scrollIntoView(); }
  };
  cases.forEach(c => c.querySelector('h1').setAttribute('tabindex', '-1'));
  window.addEventListener('hashchange', route);
  route();

  // Copy email
  document.querySelectorAll('[data-copy]').forEach(b => b.addEventListener('click', async () => {
    try { await navigator.clipboard.writeText(b.dataset.copy); b.textContent = 'Copied'; }
    catch { b.textContent = 'Copy failed'; }
    setTimeout(() => { b.textContent = 'Copy'; }, 2000);
  }));

  document.getElementById('year').textContent = new Date().getFullYear();
}
