import "./vendor/foliate-js/view.js";

(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  let view = null;
  let currentJobId = "";
  let currentUrl = "";
  let currentMeta = null;
  let flowMode = "scrolled"; // "scrolled" | "paginated"
  let fontScalePct = 100;
  let pageListByNum = new Map(); // integer printed page -> href
  let tocHrefs = [];
  let openingPromise = null;
  let lastRelocateInfo = "";
  let lastSyncNote = "";

  function setStatus(text, isWarn = false, isErr = false) {
    const el = $("epub-status-bar");
    if (!el) return;
    el.textContent = text;
    el.classList.toggle("warn", Boolean(isWarn));
    el.classList.toggle("err", Boolean(isErr));
  }

  function refreshStatus() {
    if (lastSyncNote) {
      setStatus(`${lastSyncNote}${lastRelocateInfo ? " · " + lastRelocateInfo : ""}`, true, false);
    } else if (lastRelocateInfo) {
      setStatus(lastRelocateInfo, false, false);
    }
  }

  function applyReaderStyles() {
    if (!view || !view.renderer || typeof view.renderer.setStyles !== "function") return;
    if (view.isFixedLayout) return;
    const pct = Math.max(70, Math.min(200, fontScalePct));
    // Only adjust reading scale & comfortable canvas margin — preserve the EPUB's real typography!
    view.renderer.setStyles(`
      @namespace epub "http://www.idpf.org/2007/ops";
      html { font-size: ${pct}% !important; }
      body { background: #fdfcf8; color: #1b1917; }
    `);
  }

  function applyFlowMode() {
    if (!view || !view.renderer || view.isFixedLayout) {
      const btn = $("epub-btn-flow");
      if (btn) btn.textContent = view?.isFixedLayout ? "FXL" : "Scrolled";
      return;
    }
    view.renderer.setAttribute("flow", flowMode);
    if (flowMode === "paginated") {
      view.renderer.setAttribute("max-column-count", "1");
    }
    const btn = $("epub-btn-flow");
    if (btn) btn.textContent = flowMode === "scrolled" ? "Scrolled" : "Paginated";
  }

  function flattenToc(items, depth = 0, out = []) {
    if (!Array.isArray(items)) return out;
    for (const it of items) {
      if (!it) continue;
      out.push({ label: String(it.label || "(untitled)").trim(), href: it.href || "", depth });
      if (Array.isArray(it.subitems) && it.subitems.length) {
        flattenToc(it.subitems, depth + 1, out);
      }
    }
    return out;
  }

  function populateToc(book) {
    const sel = $("epub-toc-sel");
    if (!sel) return;
    sel.innerHTML = "";
    tocHrefs = flattenToc(book?.toc || []);
    if (!tocHrefs.length) {
      // Fall back to spine items if book has no TOC entries
      const sections = book?.sections || [];
      sections.forEach((sec, idx) => {
        const o = document.createElement("option");
        o.value = String(idx);
        o.textContent = `Section ${idx + 1}`;
        sel.appendChild(o);
      });
      return;
    }
    for (const item of tocHrefs) {
      const o = document.createElement("option");
      o.value = item.href;
      const prefix = item.depth > 0 ? "\u00a0\u00a0".repeat(Math.min(item.depth, 4)) + "↳ " : "";
      o.textContent = `${prefix}${item.label}`;
      sel.appendChild(o);
    }
  }

  function buildPageListMap(book) {
    pageListByNum = new Map();
    const list = book?.pageList || [];
    for (const item of list) {
      if (!item || !item.href) continue;
      const m = String(item.label || "").trim().match(/\d+/);
      if (m) {
        const num = parseInt(m[0], 10);
        if (!Number.isNaN(num) && !pageListByNum.has(num)) {
          pageListByNum.set(num, item.href);
        }
      }
    }
  }

  function destroy() {
    if (view) {
      try { view.close(); } catch {}
      try { view.remove(); } catch {}
      view = null;
    }
    currentJobId = "";
    currentUrl = "";
    currentMeta = null;
    pageListByNum = new Map();
    tocHrefs = [];
    lastRelocateInfo = "";
    lastSyncNote = "";
  }

  async function openEpub(jobId, url, meta = null) {
    if (openingPromise && currentJobId === jobId && currentUrl === url) {
      return openingPromise;
    }
    if (view && currentJobId === jobId && currentUrl === url) {
      if (meta) currentMeta = meta;
      return true;
    }

    destroy();
    const host = $("foliate-host");
    if (!host) return false;
    host.innerHTML = "";
    currentJobId = jobId;
    currentUrl = url;
    currentMeta = meta || {};
    setStatus("Loading EPUB3 archive in foliate-js reader…", false, false);

    openingPromise = (async () => {
      try {
        const el = document.createElement("foliate-view");
        el.style.width = "100%";
        el.style.height = "100%";
        el.style.display = "block";
        host.appendChild(el);
        view = el;

        view.addEventListener("relocate", (e) => {
          const d = e.detail || {};
          const parts = [];
          if (d.pageItem && d.pageItem.label) parts.push(`p. ${d.pageItem.label}`);
          if (d.tocItem && d.tocItem.label) parts.push(String(d.tocItem.label).trim().slice(0, 48));
          if (typeof d.fraction === "number") parts.push(`${Math.round(d.fraction * 100)}%`);
          lastRelocateInfo = parts.join(" · ") || "Loaded";
          refreshStatus();
          // Keep TOC dropdown reflecting current section when possible
          const sel = $("epub-toc-sel");
          if (sel && d.tocItem && d.tocItem.href) {
            const match = Array.from(sel.options).find((o) => o.value === d.tocItem.href);
            if (match) sel.value = match.value;
          }
        });

        await view.open(url);
        const book = view.book;
        populateToc(book);
        buildPageListMap(book);
        applyFlowMode();
        applyReaderStyles();
        await view.init({ showTextStart: false });
        // Ensure page 1 (cover/title) renders right away instead of skipping ahead
        try { await view.goTo(0); } catch {}
        const nSec = (book?.sections || []).length;
        const nPl = pageListByNum.size;
        lastRelocateInfo = `${nSec} spine docs · ${nPl} page-list anchors${view.isFixedLayout ? " · FXL" : ""}`;
        lastSyncNote = "";
        refreshStatus();
        return true;
      } catch (err) {
        const msg = err && err.message ? err.message : String(err);
        setStatus(`EPUB reader failed to load: ${msg}`, false, true);
        console.error("[Pdf2EpubReader]", err);
        return false;
      } finally {
        openingPromise = null;
      }
    })();
    return openingPromise;
  }

  async function syncToPdfPage(pdfPage, totalPdfPages, offsetOverride = undefined) {
    if (!view || !view.book) return;
    if (openingPromise) await openingPromise;
    const syncChk = $("epub-sync-toggle");
    if (syncChk && !syncChk.checked) return;

    const total = Math.max(1, Number(totalPdfPages || currentMeta?.kept_pages || currentMeta?.n_pages || 1));
    const pg = Math.max(1, Number(pdfPage || 1));
    const sections = view.book.sections || [];
    lastSyncNote = "";

    // Explicit front cover / back cover endpoints
    if (pg === 1 && sections.length > 0) {
      await view.goTo(0);
      lastSyncNote = "PDF p. 1 → cover/first doc";
      refreshStatus();
      return;
    }
    if (pg >= total && sections.length > 0) {
      await view.goTo(sections.length - 1);
      lastSyncNote = `PDF p. ${pg} → last doc`;
      refreshStatus();
      return;
    }

    // Fixed-layout EPUBs usually map 1:1 by spine index
    if (view.isFixedLayout && sections.length > 0) {
      const idx = Math.max(0, Math.min(sections.length - 1, pg - 1));
      await view.goTo(idx);
      lastSyncNote = `FXL spine ${idx + 1}/${sections.length}`;
      refreshStatus();
      return;
    }

    const offset = offsetOverride !== undefined ? offsetOverride : currentMeta?.offset_pdf_minus_printed;
    if (offset === null || offset === undefined || Number.isNaN(Number(offset))) {
      lastSyncNote = `PDF p. ${pg}: no inferred offset — browse freely via TOC / ◀ ▶`;
      refreshStatus();
      return;
    }

    const targetPrinted = pg - Number(offset);
    if (targetPrinted >= 1 && pageListByNum.has(targetPrinted)) {
      const href = pageListByNum.get(targetPrinted);
      await view.goTo(href);
      lastSyncNote = "";
      refreshStatus();
      return;
    }

    // Never lie by dumping pg_1 on unnumbered front matter!
    lastSyncNote = `No exact page-list anchor for printed p. ${targetPrinted} (PDF p. ${pg})`;
    refreshStatus();
  }

  function wireControls() {
    $("epub-btn-prev")?.addEventListener("click", async () => {
      if (!view) return;
      lastSyncNote = "";
      try { await view.prev(); } catch {}
    });
    $("epub-btn-next")?.addEventListener("click", async () => {
      if (!view) return;
      lastSyncNote = "";
      try { await view.next(); } catch {}
    });
    $("epub-toc-sel")?.addEventListener("change", async (e) => {
      if (!view) return;
      const val = e.target.value;
      lastSyncNote = "";
      try {
        if (/^\d+$/.test(val)) await view.goTo(parseInt(val, 10));
        else if (val) await view.goTo(val);
      } catch (err) {
        setStatus(`Navigation error: ${err.message || err}`, false, true);
      }
    });
    $("epub-btn-flow")?.addEventListener("click", async () => {
      flowMode = flowMode === "scrolled" ? "paginated" : "scrolled";
      applyFlowMode();
      applyReaderStyles();
    });
    $("epub-btn-font-dec")?.addEventListener("click", () => {
      fontScalePct = Math.max(70, fontScalePct - 10);
      applyReaderStyles();
    });
    $("epub-btn-font-inc")?.addEventListener("click", () => {
      fontScalePct = Math.min(200, fontScalePct + 10);
      applyReaderStyles();
    });
  }

  function setVisible(show) {
    const shell = $("epub-reader-shell");
    if (shell) shell.classList.toggle("hidden", !show);
    const sb = $("scroll-b");
    if (sb) sb.classList.toggle("hidden", show);
    const tb = $("tag-b");
    if (tb) tb.classList.toggle("hidden", show);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", wireControls);
  } else {
    wireControls();
  }

  window.Pdf2EpubReader = {
    openEpub,
    syncToPdfPage,
    destroy,
    setVisible,
    isOpen: () => Boolean(view && currentJobId),
    getCurrentJobId: () => currentJobId,
  };
})();
