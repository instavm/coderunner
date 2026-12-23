"""Fixed page scripts the broker runs in an isolated world; the model never supplies script."""

TEXT_LIMIT = 10000          # longer page text is cut, and the action is then treated as sensitive

# Broker-owned constant scripts. They run in an isolated world, so page scripts
# cannot tamper with the prototypes they use; the model never supplies script.
DESCRIBE_JS = r"""function(closest) {
  let el = this.nodeType === 1 ? this : this.parentElement;
  if (el && closest) el = el.closest('a,button,input,select,textarea,summary,[role],[onclick]') || el;
  if (!el) return null;
  let truncated = false;
  const clean = s => {
    s = String(s || '').replace(/\s+/g, ' ').trim();
    if (s.length > LIMIT) { truncated = true; s = s.slice(0, LIMIT); }
    return s;
  };
  const text = e => [e.getAttribute('aria-label'), e.getAttribute('title'), e.innerText,
                     e.tagName === 'INPUT' ? e.value : ''].map(clean).filter(Boolean).join(' / ');
  const type = (el.getAttribute('type') || '').toLowerCase();
  const field = el.tagName === 'TEXTAREA' || (el.tagName === 'INPUT' && !/^(submit|button|reset|image)$/.test(type));
  const form = el.form || el.closest('form');
  const submit = form && form.querySelector('button[type=submit],input[type=submit],input[type=image],button:not([type])');
  // Where a link goes (a page of a website, not a script): what a vague "Click Here" does is said by it.
  const link = el.closest('a[href]');
  const opens = link && /^https?:/.test(link.href) ? clean(link.href).slice(0, 300) : '';
  // Local equality check only. Neither form inputs nor page contents go into the approval or audit.
  // Bind the actual button's overrides, not just the first button in its form.
  let binding = link ? [link.href, link.target] : [];
  if (form) {
    const control = field ? submit : el;
    const action = control?.hasAttribute('formaction') ? control.formAction : form.action;
    const method = control?.hasAttribute('formmethod') ? control.formMethod : form.method;
    const target = control?.hasAttribute('formtarget') ? control.formTarget : form.target;
    const region = form.closest('[role=dialog],section,article,main') || form.parentElement || form;
    const amounts = (region.innerText || '').match(/(?:(?:[A-Z]{3}|[$€£¥₹])\s*\d[\d.,]*|\d[\d.,]*\s*(?:[A-Z]{3}\b|[$€£¥₹]))/g);
    binding.push(action, method, target, amounts);
  }
  // An element without words of its own (an icon, a box a screenshot driver clicked by point) is told by its
  // icon's label, else by the words around it: "div \"\"" told the judge and the owner nothing.
  let own = field ? clean(el.getAttribute('aria-label') || el.getAttribute('placeholder') || el.name) : text(el);
  let icon = '', around = '';
  if (!own) {
    const pic = el.querySelector('img[alt], svg title, [aria-label], [title]');
    icon = pic ? clean(pic.getAttribute('alt') || pic.getAttribute('aria-label') || pic.getAttribute('title') ||
                       pic.textContent).slice(0, 80) : '';
    // A near container's words only: the whole page, or a region of it, would say what is elsewhere.
    for (let up = el.parentElement, n = 0; up && n < 4 && !around && up !== document.body
         && up !== document.documentElement; up = up.parentElement, n++) {
      const words = String(up.innerText || '').replace(/\s+/g, ' ').trim();
      if (words.length > 400) break;
      around = words.slice(0, 160);
    }
  }
  // Sample only explicit control state, never a field value. This is checked again after hover.
  const toggles = {};
  for (const key of ['checked', 'expanded', 'selected', 'pressed']) {
    const value = el.getAttribute('aria-' + key);
    if (value === 'true' || value === 'false') toggles[key] = value === 'true';
  }
  if (el.tagName === 'INPUT' && (type === 'checkbox' || type === 'radio'))
    toggles.checked = el.checked;
  // A popup choice disappears instead of toggling. Bind it to its own
  // opener and field in this isolated world. Never return hidden values.
  let picker = null;
  const choice = el.matches('button[type=button]') && (el.dataset.value || el.dataset.date);
  const dialog = choice && choice.length <= 100 && el.closest('[role=dialog],dialog');
  if (dialog && form && dialog.parentElement && el.isConnected) {
    const group = dialog.parentElement;
    const openers = group.querySelectorAll(':scope > button[aria-haspopup=dialog]');
    const fields = group.querySelectorAll(':scope > input[type=hidden][name]');
    if (openers.length === 1 && fields.length === 1 && fields[0].form === form &&
        openers[0].form === form && openers[0].getClientRects().length) {
      const opener = openers[0], field = fields[0], label = clean(opener.innerText);
      const saved = globalThis.__crPickerState ??= new WeakMap();
      if (dialog.getClientRects().length && el.getClientRects().length && field.value !== choice) {
        // The pre-click fingerprint must change if the option is rebound
        // under the pointer while its visible label stays the same.
        binding.push(choice, label, field.name);
        saved.set(el, {dialog, field, opener, choice, label, form});
        picker = 'open';
      } else if (!dialog.getClientRects().length && field.value === choice) {
        const prior = saved.get(el);
        if (prior && prior.dialog === dialog && prior.field === field && prior.opener === opener &&
            prior.form === form && prior.choice === choice && label && prior.label !== label)
          picker = 'selected';
      }
    }
  }
  // A highlighted listbox option can already be aria-selected before
  // the click. Verify the value committed to its own visible text input.
  const list = el.matches('[role=option]') && el.parentElement;
  if (list && list.matches('[role=listbox][id]') && list.parentElement && list.isConnected &&
      list.id && list.id.length <= 128 && !/\s/.test(list.id) && list.children.length <= 100 &&
      !list.hasAttribute('aria-multiselectable') && !el.hasAttribute('aria-labelledby') &&
      list.getRootNode().querySelectorAll('#' + CSS.escape(list.id)).length === 1) {
    const group = list.parentElement;
    const inputs = group.querySelectorAll(':scope > input[role=combobox][aria-controls]');
    const box = inputs.length === 1 && inputs[0];
    if (box && box.getAttribute('aria-controls') === list.id && box.getClientRects().length &&
        !box.disabled && !box.readOnly && /^(text|search)$/.test(box.type) && box.form === form) {
      const state = globalThis.__crComboState ??= {items: new WeakMap(), serial: 0};
      const prior = state.items.get(list);
      const expanded = box.getAttribute('aria-expanded');
      const options = [...list.children];
      const labels = options.map(node => clean(node.textContent));
      const index = options.indexOf(el);
      if (expanded === 'true' && list.getClientRects().length && el.getClientRects().length &&
          !truncated && labels[index] && labels[index] === clean(el.innerText) &&
          (!el.hasAttribute('aria-label') || clean(el.getAttribute('aria-label')) === labels[index]) &&
          options.every((node, i) => node.matches('[role=option]') && labels[i].length <= 512) &&
          box.value.length <= 512) {
        // Bind both pointer checks without sending the input's value to the agent.
        if (!prior || prior.box !== box || prior.el !== el || prior.form !== form ||
            prior.value !== box.value || prior.index !== index || prior.labels.length !== labels.length ||
            labels.some((s, i) => s !== prior.labels[i])) {
          state.items.set(list, {box, el, form, value: box.value, index, labels, serial: ++state.serial});
        }
        binding.push(list.id, state.items.get(list).serial);
        picker = 'open';
      } else if (expanded === 'false' && !list.getClientRects().length && prior &&
                 prior.box === box && prior.el === el && prior.form === form && prior.index === index &&
                 !truncated && prior.labels[index] === labels[index] && box.value.length <= 512) {
        const value = clean(box.value);
        const matches = s => s === value || (s.startsWith(value) && /^ [·—–] /.test(s.slice(value.length)));
        if (value && value !== clean(prior.value) && matches(labels[index]) && prior.labels.filter(matches).length === 1)
          picker = 'selected';
      }
    }
  }
  const textFocus = (el.tagName === 'TEXTAREA' || (el.tagName === 'INPUT' && /^(|text|search|email|tel|url)$/.test(type)))
    && !el.readOnly && !el.disabled ? el.matches(':focus') : null;
  return {tag: el.tagName.toLowerCase(), type, toggles, picker, textFocus, autocomplete: (el.getAttribute('autocomplete') || '').toLowerCase(),
          suggests: el.matches('[list],[aria-autocomplete],[aria-controls],[aria-haspopup],[role="combobox"],[type="search"],[oninput],[onkeyup]'),
          text: own, icon, around, submit: submit ? text(submit) : '', opens, binding, truncated};
}""".replace("LIMIT", str(TEXT_LIMIT))
FOCUSED_JS = r"""(() => {
  let el = document.activeElement;
  while (el && el.shadowRoot && el.shadowRoot.activeElement) el = el.shadowRoot.activeElement;
  return el && el !== document.body && el !== document.documentElement ? el : null;
})()"""
# Whether a hit is the element or inside it; a click on a control's label is a click on the control. "Inside" is
# as shown and as a click's event travels: content a web component places in a slot of its own is inside the
# slot's element (Rotten Tomatoes' poster sits in a link through two such slots) though it is not its child.
CONTAINS_JS = r"""function(other) {
  for (let n = other; n; n = n.assignedSlot || n.parentNode || n.host) if (n === this) return true;
  for (const label of this.labels || []) if (label.contains(other)) return true;
  return false;
}"""
# Choose an option of a native <select>, whose popup is drawn by the OS where mouse events cannot reach it.
SELECT_OPTION_JS = r"""function(choice) {
  if (!this || this.tagName !== 'SELECT') return {ok: false, error: 'not a dropdown (<select>); click it instead'};
  // Sites pad option text with runs of non-breaking spaces ("1 \u00a0 \u00a0 (₹\u00a01,242)"), which a model
  // cannot type back: all whitespace counts as one space on both sides.
  const norm = t => String(t || '').replace(/\s+/g, ' ').trim();
  const want = norm(choice).toLowerCase();
  if (!want) return {ok: false, error: 'specify an option'};
  if (!this.isConnected || this.matches(':disabled') || this.closest('[aria-disabled="true" i]'))
    return {ok: false, error: 'dropdown is disabled'};
  const options = Array.from(this.options).filter(o => !o.matches(':disabled') && !o.closest('[aria-disabled="true" i]'));
  const label = o => norm(o.label || o.text);
  // The exact label or value first, then the text as a whole word or number of a label ("15" is "15 Sat"), and
  // only then as part of one, never for a number: "1" is not "10 Fri".
  const escaped = want.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const whole = new RegExp('(^|[^\\p{L}\\p{N}])' + escaped + '($|[^\\p{L}\\p{N}])', 'u');
  const candidates = [
    o => label(o).toLowerCase() === want,
    o => o.value.toLowerCase() === want,
    o => whole.test(label(o).toLowerCase()),
    o => !/^[\d\s.,:/-]+$/.test(want) && label(o).toLowerCase().includes(want)
  ];
  let match;
  for (const test of candidates) {
    const matches = options.filter(test);
    if (matches.length > 1)
      return {ok: false, error: 'more than one matching option', options: matches.slice(0, 60).map(label)};
    if (matches.length) { match = matches[0]; break; }
  }
  if (!match) return {ok: false, error: 'no such option', options: options.slice(0, 60).map(label)};
  // Two labels can share a form value. Select the actual option and keep
  // any other selections in a multiple-choice list.
  const selected = label(match), value = match.value;
  match.selected = true;
  this.dispatchEvent(new Event('input', {bubbles: true}));
  if (!this.isConnected || !match.selected || match.closest('select') !== this ||
      this.matches(':disabled') || match.matches(':disabled') || match.closest('[aria-disabled="true" i]') ||
      label(match) !== selected || match.value !== value)
    return {ok: false, dispatched: true, error: 'selection changed during input. Check the page before continuing.'};
  this.dispatchEvent(new Event('change', {bubbles: true}));
  return {ok: true, selected, value};
}"""

# A change handler can reset the choice or redraw the form. Check the original
# control after the page settles, without sending either event a second time.
SELECTION_KEPT_JS = r"""function(label, value) {
  return this.isConnected && Array.from(this.selectedOptions).some(o =>
    o.value === value && (o.label || o.text || '').replace(/\s+/g, ' ').trim() === label);
}"""

OPTIONS_JS = r"""function() {
  return this && this.tagName === 'SELECT'
    ? Array.from(this.options).filter(o => !o.matches(':disabled') && !o.closest('[aria-disabled="true" i]'))
        .slice(0, 60).map(o => (o.label || o.text || '').replace(/\s+/g, ' ').trim())
    : null;
}"""

# A slider is set, not typed into. A range input takes the value through the element's own setter and hears
# the events a drag sends (in the isolated world a framework's own value tracker still sees the change); a
# slider drawn with ARIA reports where it stands, and is moved with arrow keys by the caller.
SLIDER_JS = r"""function(value) {
  const aria = (name) => this.getAttribute('aria-' + name);
  if (this.tagName === 'INPUT' && this.type === 'range' && value !== null) {
    const min = Number(this.min || 0), max = Number(this.max || 100);
    const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
    set.call(this, String(Math.min(max, Math.max(min, Number(value)))));
    this.dispatchEvent(new Event('input', {bubbles: true}));
    this.dispatchEvent(new Event('change', {bubbles: true}));
  }
  const range = this.tagName === 'INPUT' && this.type === 'range';
  const number = (text) => (text === null || text === '' ? null : Number(text));
  return {range, now: number(range ? this.value : aria('valuenow')),
          min: number(range ? (this.min || '0') : aria('valuemin')),
          max: number(range ? (this.max || '100') : aria('valuemax')),
          text: aria('valuetext') || ''};
}"""
# A browser's own date or time field takes its value in one fixed form (2031-03-14, 07:30), set through the
# element's own setter with the events typing sends; typed text does not reach its day, month and year parts.
# A value the field refuses would empty it, so it is put back as it was. The field is read again after the
# events too: a page's own change handler can reset it at once (taken, then not kept).
DATE_FIELD_JS = r"""function(value) {
  if (this.tagName !== 'INPUT') return {ok: false, value: ''};
  const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
  const old = this.value;
  set.call(this, value);
  if (this.value !== value) {
    set.call(this, old);
    return {ok: false, value: this.value, min: this.min, max: this.max};
  }
  this.dispatchEvent(new Event('input', {bubbles: true}));
  this.dispatchEvent(new Event('change', {bubbles: true}));
  return {ok: this.value === value, taken: true, value: this.value,
          valid: this.validity ? this.validity.valid : true, min: this.min, max: this.max};
}"""
# What a field holds now, whether it is still in the page and whether it has the focus: read after the page
# settled, to tell a value kept from one a reactive form reset later.
FIELD_NOW_JS = r"""function() {
  const root = this.getRootNode ? this.getRootNode() : document;
  return {connected: this.isConnected, value: typeof this.value === 'string' ? this.value : '',
          focused: !!root && root.activeElement === this};
}"""
# Keep the original value and selection in the isolated world. Chromium
# indexes selections in UTF-16, including for text containing emoji.
INSERTION_JS = r"""function(text) {
  const start = this.selectionStart, end = this.selectionEnd;
  if (start == null || end == null) return null;
  return {text: this.value.slice(0, start) + text + this.value.slice(end)};
}"""
# Check the planned edit along with focus. Return only the outcome.
FIELD_FOCUSED_JS = r"""function(expected) {
  let active = document.activeElement;
  while (active && active.shadowRoot && active.shadowRoot.activeElement) active = active.shadowRoot.activeElement;
  if (!this.isConnected || !(this === active || this.contains(active))) return false;
  if (expected && this.value !== expected.text) return 'changed';
  return true;
}"""
# The text of a field and of the focused element, to tell whether typed text went in anywhere.
FIELD_TEXT_JS = r"""function() {
  const read = e => !e ? '' : (typeof e.value === 'string' && /^(INPUT|TEXTAREA)$/.test(e.tagName) ? e.value : e.innerText || '');
  let focused = document.activeElement;
  while (focused && focused.shadowRoot && focused.shadowRoot.activeElement) focused = focused.shadowRoot.activeElement;
  return read(this) + '\u0000' + (focused === this ? '' : read(focused));
}"""
SELECT_ALL_JS = r"""function() {
  try { if (typeof this.select === 'function') { this.select(); return; } } catch (e) {}
  const range = document.createRange(); range.selectNodeContents(this);
  const selection = getSelection(); selection.removeAllRanges(); selection.addRange(range);
}"""
# Resolves once the page has stopped changing its content (or did not start), so results include what a
# click or typed text brings in from the network. Attribute changes are ignored: animations never stop.
# Waits until the page's text has stopped changing: its visible text (innerText) keeps its length, give or take a
# ticking clock, for `quiet` ms with the document parsed (loaded: with its load event fired). Until the text
# first changes, at most `start` ms (began: it counts as changed from the start, as after a navigation); at most
# `most` ms in all. Animations and carousels that only move things no longer hold it to the limit, as any DOM
# change did. The text is measured only after the DOM changed, and less often where measuring is slow.
SETTLE_JS = r"""function(start, quiet, most, began, loaded) {
  return new Promise(resolve => {
    const t0 = performance.now();
    let cost = 0, dirty = false;
    const measure = () => {
      const a = performance.now();
      const n = document.body ? document.body.innerText.length : 0;
      cost = performance.now() - a;
      dirty = false;
      return n;
    };
    let anchor = measure(), since = t0, changed = false;
    const observer = new MutationObserver(() => { dirty = true; });
    observer.observe(document, {subtree: true, childList: true, characterData: true, attributes: true});
    const done = (state) => { observer.disconnect(); resolve({state, changed, text: anchor}); };
    const check = () => {
      const now = performance.now();
      const n = dirty ? measure() : anchor;
      // a change of more than TEXT_SAME (broker.py) characters
      if (Math.abs(n - anchor) > 8 + anchor * 0.002) { anchor = n; since = now; changed = true; began = true; }
      if (now - t0 >= most) return done('most');
      const ready = loaded ? document.readyState === 'complete' : document.readyState !== 'loading';
      if (began && now - since >= quiet && ready) return done('quiet');
      if (!began && now - t0 >= start) return done('still');
      setTimeout(check, Math.max(100, cost * 5));
    };
    setTimeout(check, 100);
  });
}"""
# Scrolls whatever scrolls at the middle of the window (a results list, a dialog, or the page) by script:
# synthetic wheel events wait for the compositor and hang when the window is hidden or busy.
SCROLL_JS = r"""function(dx, dy) {
  const scrolls = el => {
    const style = getComputedStyle(el);
    return (dy && /(auto|scroll|overlay)/.test(style.overflowY) && el.scrollHeight > el.clientHeight + 1)
      || (dx && /(auto|scroll|overlay)/.test(style.overflowX) && el.scrollWidth > el.clientWidth + 1);
  };
  let el = document.elementFromPoint(innerWidth / 2, innerHeight / 2);
  while (el && el !== document.body && el !== document.documentElement && !scrolls(el)) el = el.parentElement;
  if (!el || el === document.body || el === document.documentElement) el = document.scrollingElement || document.documentElement;
  const before = [el.scrollLeft, el.scrollTop];
  el.scrollBy({left: dx, top: dy, behavior: 'instant'});
  const range = Math.max(el.scrollHeight - el.clientHeight, 1);
  return {moved: el.scrollLeft !== before[0] || el.scrollTop !== before[1],
          percent: Math.round(100 * el.scrollTop / range)};
}"""
# The page's main repeated list (search results, products, flights, movie tiles, table rows): the group of
# siblings built alike (tag and classes, numbers in class names aside: item-3, s-result-4) with the most text. Scored on
# textContent, which costs no layout; only the chosen group is measured and read as shown.
LIST_JS = r"""function(start, count, limit) {
  const sig = e => e.tagName + '.' + Array.from(e.classList).map(c => c.replace(/\d+/g, '#')).sort().join('.');
  const clean = s => String(s || '').replace(/\s+/g, ' ').trim();
  // Lists built from web components live inside open shadow roots too (Rotten Tomatoes' tiles).
  const parents = [];
  const walk = root => {
    for (const el of root.querySelectorAll('*')) {
      parents.push(el);
      if (el.shadowRoot) walk(el.shadowRoot);
    }
  };
  walk(document.body || document.documentElement);
  // An item is shown when it or a child has a box: wrappers with display: contents have none of their own.
  // Only shown items count, so a hidden menu with more text (Rotten Tomatoes' header) cannot win.
  const boxed = e => { const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0; };
  const shownItem = e => boxed(e) || Array.from(e.children).some(boxed);
  let best = null, bestScore = 0;
  for (const parent of parents) {
    if (parent.children.length < 3) continue;
    const groups = new Map();
    for (const kid of parent.children) {
      if (/^(SCRIPT|STYLE|TEMPLATE|NOSCRIPT)$/.test(kid.tagName)) continue;
      const key = sig(kid);
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(kid);
    }
    for (const items of groups.values()) {
      if (items.length < 3) continue;
      const sized = items.filter(e => clean(e.textContent).length >= 15);
      if (sized.length < 3) continue;
      const shown = sized.filter(shownItem);
      if (shown.length < 3) continue;
      const score = shown.reduce((a, e) => a + Math.min(clean(e.textContent).length, 400), 0);
      if (score > bestScore) { bestScore = score; best = shown; }
    }
  }
  if (!best) return {total: 0, items: [], links: []};
  // An item's link is one that is shown and read out (a product's picture link is often hidden from screen
  // readers, Amazon, and so has no number in the page text): its title's link, in or around its heading, else
  // its first link that does not go back into the site's own image or video search. A search result's thumbnail
  // comes before its title in some results, and its image-search link was shown and clicked for the result.
  const read = a => !a.closest('[aria-hidden="true"]') && boxed(a);
  const heading = 'h1,h2,h3,h4,h5,h6,[role="heading"]';
  const titled = (a, e) => { const h = a.closest(heading); return (h && e.contains(h)) || a.querySelector(heading); };
  const pictures = a => a.origin === location.origin && /^\/(images|videos)(\/|$)/i.test(a.pathname);
  const shown = best.slice(start, start + count);
  const all = shown.map(e => (e.matches('a[href]') ? [e] : []).concat(Array.from(e.querySelectorAll('a[href]'))));
  const links = all.map((found, i) => found.find(a => read(a) && titled(a, shown[i]))
                                      || found.find(a => read(a) && !pictures(a)) || found.find(read) || null);
  const items = shown.map((e, i) => ({text: clean(e.innerText || e.textContent).slice(0, limit),
                                      href: (links[i] || all[i][0] || {}).href || ''}));
  return {total: best.length, items, links};      // the links themselves, for the numbers the page text gives them
}"""
# The element at a point and its ancestors, nearest first (through slots and shadow roots, as for CONTAINS_JS),
# for actions a model places by coordinates on a screenshot. A label stands for its control: a click on a label
# is a click on the control, and sites draw radios and checkboxes inside the label beside a hidden input.
ANCESTORS_JS = r"""function() {
  const out = [];
  for (let n = this.nodeType === 1 ? this : this.parentElement; n && out.length < 40;
       n = n.assignedSlot || n.parentElement || (n.getRootNode && n.getRootNode().host) || null) {
    out.push(n);
    if (n.localName === 'label' && n.control) out.push(n.control);
  }
  return out;
}"""
