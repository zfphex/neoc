// Neolang Docs - Zero-Dependency Search & Interactive UI Engine
(function() {
  'use strict';

  document.addEventListener('DOMContentLoaded', () => {
    initCopyButtons();
    initSearch();
    initSidebarScroll();
  });

  // 1. Copy-to-clipboard for code blocks
  function initCopyButtons() {
    document.querySelectorAll('.example-wrap').forEach(wrap => {
      let btn = wrap.querySelector('.copy-button');
      if (!btn) {
        btn = document.createElement('button');
        btn.className = 'copy-button';
        btn.textContent = 'Copy';
        wrap.appendChild(btn);
      }
      btn.addEventListener('click', () => {
        const code = wrap.querySelector('pre code');
        if (!code) return;
        const text = code.innerText || code.textContent;
        navigator.clipboard.writeText(text).then(() => {
          btn.textContent = 'Copied!';
          btn.classList.add('copied');
          setTimeout(() => {
            btn.textContent = 'Copy';
            btn.classList.remove('copied');
          }, 2000);
        });
      });
    });
  }

  // Helper to resolve relative path from current page to docs root
  function getRootPrefix() {
    const css = document.querySelector('link[rel="stylesheet"][href*="style.css"]');
    if (css) {
      const href = css.getAttribute('href');
      const idx = href.indexOf('style.css');
      if (idx !== -1) {
        return href.substring(0, idx); // "" at root, "../" in subdirectories
      }
    }
    // Fallback based on pathname
    if (window.location.pathname.includes('/lang/') || window.location.pathname.includes('/std/')) {
      return '../';
    }
    return '';
  }

  // 2. Client-side Search Modal Engine
  function initSearch() {
    const backdrop = document.createElement('div');
    backdrop.className = 'search-modal-backdrop';
    backdrop.innerHTML = `
      <div class="search-modal">
        <div class="search-modal-header">
          <input type="text" id="global-search-input" placeholder="Type to search items, types, functions, keywords..." autocomplete="off" spellcheck="false" />
        </div>
        <ul class="search-results-list" id="global-search-results"></ul>
      </div>
    `;
    document.body.appendChild(backdrop);

    const input = backdrop.querySelector('#global-search-input');
    const resultsList = backdrop.querySelector('#global-search-results');
    const sidebarSearchInputs = document.querySelectorAll('.sidebar-search-input');

    let selectedIndex = -1;
    let currentResults = [];

    function openSearch(initialQuery = '') {
      backdrop.classList.add('open');
      input.value = initialQuery;
      input.focus();
      renderResults(searchIndex(initialQuery));
    }

    function closeSearch() {
      backdrop.classList.remove('open');
      input.value = '';
      currentResults = [];
      selectedIndex = -1;
    }

    // Hotkey triggers
    window.addEventListener('keydown', (e) => {
      // 'S' or '/' to open search (unless in an active input)
      if ((e.key === 's' || e.key === 'S' || e.key === '/') && !['INPUT', 'TEXTAREA'].includes(document.activeElement.tagName)) {
        e.preventDefault();
        openSearch();
      } else if (e.key === 'Escape' && backdrop.classList.contains('open')) {
        e.preventDefault();
        closeSearch();
      } else if (backdrop.classList.contains('open')) {
        if (e.key === 'ArrowDown') {
          e.preventDefault();
          if (currentResults.length > 0) {
            selectedIndex = (selectedIndex + 1) % currentResults.length;
            updateSelection();
          }
        } else if (e.key === 'ArrowUp') {
          e.preventDefault();
          if (currentResults.length > 0) {
            selectedIndex = (selectedIndex - 1 + currentResults.length) % currentResults.length;
            updateSelection();
          }
        } else if (e.key === 'Enter') {
          e.preventDefault();
          if (selectedIndex >= 0 && selectedIndex < currentResults.length) {
            window.location.href = getRootPrefix() + currentResults[selectedIndex].url;
          }
        }
      }
    });

    sidebarSearchInputs.forEach(si => {
      si.addEventListener('focus', () => {
        openSearch(si.value);
        si.blur();
      });
    });

    backdrop.addEventListener('click', (e) => {
      if (e.target === backdrop) closeSearch();
    });

    input.addEventListener('input', () => {
      const q = input.value.trim();
      currentResults = searchIndex(q);
      selectedIndex = currentResults.length > 0 ? 0 : -1;
      renderResults(currentResults);
    });

    function searchIndex(query) {
      if (!window.NEOLANG_SEARCH_INDEX || !query) {
        return (window.NEOLANG_SEARCH_INDEX || []).slice(0, 15);
      }
      const q = query.toLowerCase();
      return window.NEOLANG_SEARCH_INDEX.filter(item => {
        return item.name.toLowerCase().includes(q) ||
               item.category.toLowerCase().includes(q) ||
               (item.desc && item.desc.toLowerCase().includes(q));
      }).slice(0, 25);
    }

    function renderResults(results) {
      resultsList.innerHTML = '';
      if (results.length === 0) {
        resultsList.innerHTML = `<li style="padding: 16px 18px; color: var(--text-muted); font-size: 13.5px;">No matching items found</li>`;
        return;
      }
      results.forEach((item, idx) => {
        const li = document.createElement('li');
        li.className = 'search-result-item' + (idx === selectedIndex ? ' selected' : '');
        li.innerHTML = `
          <div>
            <div class="search-result-name">${escapeHtml(item.name)}</div>
            <div class="search-result-desc">${escapeHtml(item.desc || '')}</div>
          </div>
          <span class="search-result-badge">${escapeHtml(item.category)}</span>
        `;
        li.addEventListener('click', () => {
          window.location.href = getRootPrefix() + item.url;
        });
        resultsList.appendChild(li);
      });
    }

    function updateSelection() {
      const items = resultsList.querySelectorAll('.search-result-item');
      items.forEach((item, idx) => {
        if (idx === selectedIndex) {
          item.classList.add('selected');
          item.scrollIntoView({ block: 'nearest' });
        } else {
          item.classList.remove('selected');
        }
      });
    }

    function escapeHtml(str) {
      return str.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    }
  }

  // 3. Preserve sidebar scroll position across page navigation
  function initSidebarScroll() {
    const sidebar = document.querySelector('nav.sidebar');
    if (!sidebar) return;

    const saved = sessionStorage.getItem('neolang-sidebar-scroll');
    if (saved !== null) {
      sidebar.scrollTop = parseInt(saved, 10);
    }

    const saveScroll = () => {
      sessionStorage.setItem('neolang-sidebar-scroll', sidebar.scrollTop);
    };

    sidebar.addEventListener('scroll', saveScroll, { passive: true });
    window.addEventListener('beforeunload', saveScroll);
  }
})();
