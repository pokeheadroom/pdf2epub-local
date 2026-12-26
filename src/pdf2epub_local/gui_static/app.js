(() => {
  "use strict";

  const TOKEN = document.querySelector('meta[name="pdf2epub-token"]').getAttribute("content") || "";
  const apiHeaders = { "Content-Type": "application/json", "X-PDF2EPUB-Token": TOKEN };

  let appState = { jobs: [], running: false, output_dir: "", toolset_dir: "", vlm_status: {}, saved_options: {} };
  let activeJobId = "";
  let vlmPromptDismissed = false;
  let retryTargetJobId = "";
  let optionsHydrated = false;
  let viewMode = "onion"; // "onion" | "wipe" | "side"
  let zoom = 1.0;
  let wipePct = 50;
  let blinkShowingA = false;
  let baseNaturalW = 600;
  let baseNaturalH = 850;
  let syncingScroll = false;

  const $ = (id) => document.getElementById(id);

  async function apiGet(path) {
    const r = await fetch(path, { headers: { "X-PDF2EPUB-Token": TOKEN } });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    return r.json();
  }
  async function apiPost(path, body = {}) {
    const r = await fetch(path, { method: "POST", headers: apiHeaders, body: JSON.stringify(body) });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    return r.json();
  }

  // ---- Tabs ----
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
      document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $("tab-" + btn.dataset.tab).classList.add("active");
      if (btn.dataset.tab === "toolset") loadToolset(false);
      if (btn.dataset.tab === "compare") refreshCompareStage();
    });
  });

  // ---- Queue & Convert ----
  async function addFilesFlow() {
    try {
      const res = await apiPost("/api/dialog/pick-files");
      if (res.paths && res.paths.length) {
        await apiPost("/api/queue/add-files", { paths: res.paths });
        await pollState();
      }
    } catch {
      $("manual-path-row").classList.remove("hidden");
      $("manual-path-input").focus();
    }
  }

  async function addFolderFlow() {
    try {
      const res = await apiPost("/api/dialog/pick-folder");
      if (res.folder) {
        await apiPost("/api/queue/add-folder", { folder: res.folder, recursive: $("chk-recursive").checked });
        await pollState();
      }
    } catch {
      $("manual-path-row").classList.remove("hidden");
      $("manual-path-input").focus();
    }
  }

  async function addImageFolderFlow() {
    try {
      const res = await apiPost("/api/dialog/pick-folder");
      if (res.folder) {
        await apiPost("/api/queue/add-image-folder", { folder: res.folder, recursive: $("chk-recursive").checked });
        await pollState();
      }
    } catch {
      $("manual-path-row").classList.remove("hidden");
      $("manual-path-input").focus();
    }
  }

  let presetMap = {};
  (async () => {
    try {
      const res = await apiGet("/api/presets");
      for (const p of res.presets || []) presetMap[p.name] = p;
    } catch {}
  })();
  $("opt-preset")?.addEventListener("change", () => {
    const p = presetMap[$("opt-preset").value];
    if (!p) return;
    if (p.mode) $("opt-mode").value = p.mode;
    if (p.ocr_mode) $("opt-ocr").value = p.ocr_mode;
    if (p.ocr_engine && $("opt-engine")) $("opt-engine").value = p.ocr_engine;
    if (p.dpi) $("opt-dpi").value = String(p.dpi);
    const bleed = p.bleed_strength || p.bleed_clean;
    if (bleed) $("opt-bleed").value = bleed;
    $("opt-dewarp").checked = Boolean(p.do_dewarp ?? p.dewarp);
    $("opt-no-covers").checked = Boolean(p.no_covers);
  });

  $("btn-add-files").addEventListener("click", addFilesFlow);
  $("btn-add-folder").addEventListener("click", addFolderFlow);
  $("btn-add-image-folder").addEventListener("click", addImageFolderFlow);
  $("btn-manual-add-file").addEventListener("click", async () => {
    const p = $("manual-path-input").value.trim();
    if (!p) return;
    await apiPost("/api/queue/add-files", { paths: [p] });
    $("manual-path-input").value = "";
    await pollState();
  });
  $("btn-manual-add-folder").addEventListener("click", async () => {
    const p = $("manual-path-input").value.trim();
    if (!p) return;
    await apiPost("/api/queue/add-folder", { folder: p, recursive: $("chk-recursive").checked });
    $("manual-path-input").value = "";
    await pollState();
  });
  $("btn-manual-add-image-folder").addEventListener("click", async () => {
    const p = $("manual-path-input").value.trim();
    if (!p) return;
    await apiPost("/api/queue/add-image-folder", { folder: p, recursive: $("chk-recursive").checked });
    $("manual-path-input").value = "";
    await pollState();
  });
  $("btn-pick-output").addEventListener("click", async () => {
    try {
      const res = await apiPost("/api/dialog/pick-output");
      if (res.folder) $("opt-output-dir").value = res.folder;
    } catch {
      $("opt-output-dir").focus();
    }
  });
  $("btn-clear-queue").addEventListener("click", async () => {
    await apiPost("/api/queue/clear");
    await pollState();
  });
  function collectGlobalOptions(engineOverride = null) {
    return {
      preset: $("opt-preset").value,
      mode: $("opt-mode").value,
      ocr_mode: $("opt-ocr").value,
      ocr_engine: engineOverride || ($("opt-engine") ? $("opt-engine").value : "auto"),
      dpi: parseInt($("opt-dpi").value, 10) || 280,
      workers: parseInt($("opt-workers").value, 10) || 4,
      bleed_clean: $("opt-bleed").value,
      dewarp: $("opt-dewarp").checked,
      no_covers: $("opt-no-covers").checked,
      use_cache: $("opt-cache").checked,
      output_dir: $("opt-output-dir").value.trim(),
    };
  }

  async function executeStartQueue(engineOverride = null) {
    await apiPost("/api/jobs/start", collectGlobalOptions(engineOverride));
    await pollState();
  }

  function formatOverrideSummary(ov) {
    if (!ov || typeof ov !== "object") return "";
    const parts = [];
    if (ov.mode && ov.mode !== "auto") parts.push(`mode=${ov.mode}`);
    if (ov.preset && ov.preset !== "auto") parts.push(`preset=${ov.preset}`);
    if (ov.ocr_engine && ov.ocr_engine !== "auto") parts.push(`engine=${ov.ocr_engine}`);
    if (ov.ocr_mode && ov.ocr_mode !== "always") parts.push(`ocr=${ov.ocr_mode}`);
    if (ov.dpi && Number(ov.dpi) !== 280) parts.push(`${ov.dpi}dpi`);
    if (ov.bleed_clean && ov.bleed_clean !== "soft") parts.push(`bleed=${ov.bleed_clean}`);
    if (ov.dewarp === true) parts.push("dewarp");
    if (ov.no_covers === true) parts.push("no-covers");
    if (ov.use_cache === false) parts.push("fresh-cache");
    return parts.join(" · ");
  }

  function openRetryModal(job) {
    const modal = $("retry-modal");
    if (!modal || !job) return;
    retryTargetJobId = job.job_id;
    const ov = job.config_override || {};
    const glob = collectGlobalOptions();
    const isRerun = job.status === "done";
    const titleEl = $("retry-modal-title");
    if (titleEl) titleEl.textContent = isRerun ? "Rerun Document with Custom Config" : "Retry Document with Custom Config";
    $("retry-modal-file").textContent = `${job.filename} (${job.n_pages || "?"} pp.)`;
    const badge = $("retry-modal-badge");
    if (badge) {
      badge.textContent = isRerun
        ? "Completed"
        : (job.retry_count ? `Retry #${job.retry_count + 1}` : (job.status === "error" ? "Failed" : job.status));
      badge.className = "pill " + (isRerun ? "ok" : (job.status === "error" ? "err" : "warn"));
    }
    const errEl = $("retry-modal-err");
    if (job.error) {
      errEl.textContent = job.error;
      errEl.classList.remove("hidden");
    } else {
      errEl.textContent = "";
      errEl.classList.add("hidden");
    }
    $("retry-preset").value = ov.preset || glob.preset || "auto";
    $("retry-mode").value = ov.mode || glob.mode || "auto";
    $("retry-engine").value = ov.ocr_engine || glob.ocr_engine || "auto";
    $("retry-ocr").value = ov.ocr_mode || glob.ocr_mode || "always";
    $("retry-dpi").value = ov.dpi != null ? ov.dpi : (glob.dpi || 280);
    $("retry-bleed").value = ov.bleed_clean || glob.bleed_clean || "soft";
    $("retry-dewarp").checked = ov.dewarp != null ? Boolean(ov.dewarp) : Boolean(glob.dewarp);
    $("retry-no-covers").checked = ov.no_covers != null ? Boolean(ov.no_covers) : Boolean(glob.no_covers);
    // Default Use Cache to false on failed or completed reruns so updated logic always runs fresh
    $("retry-cache").checked = ov.use_cache != null ? Boolean(ov.use_cache) : (job.status !== "error" && !isRerun);
    $("retry-move-end").checked = true;
    const qBtn = $("btn-retry-queue");
    if (qBtn) qBtn.textContent = isRerun ? "Queue Rerun" : "Queue Retry";
    const nowBtn = $("btn-retry-now");
    if (nowBtn) nowBtn.textContent = appState.running ? "Queue Behind Active" : (isRerun ? "Rerun Now" : "Retry Now");
    modal.classList.remove("hidden");
  }

  function closeRetryModal() {
    const modal = $("retry-modal");
    if (modal) modal.classList.add("hidden");
    retryTargetJobId = "";
  }

  async function submitRetryModal(autoStart) {
    if (!retryTargetJobId) return;
    const jobId = retryTargetJobId;
    const configOverride = {
      preset: $("retry-preset").value,
      mode: $("retry-mode").value,
      ocr_engine: $("retry-engine").value,
      ocr_mode: $("retry-ocr").value,
      dpi: parseInt($("retry-dpi").value, 10) || 280,
      bleed_clean: $("retry-bleed").value,
      dewarp: $("retry-dewarp").checked,
      no_covers: $("retry-no-covers").checked,
      use_cache: $("retry-cache").checked,
    };
    const moveToEnd = $("retry-move-end").checked;
    closeRetryModal();
    await apiPost("/api/queue/retry", {
      job_id: jobId,
      config_override: configOverride,
      move_to_end: moveToEnd,
      auto_start: Boolean(autoStart),
      global_opts: collectGlobalOptions(),
    });
    await pollState();
  }

  if ($("btn-retry-cancel")) $("btn-retry-cancel").addEventListener("click", closeRetryModal);
  if ($("btn-retry-queue")) $("btn-retry-queue").addEventListener("click", () => submitRetryModal(false));
  if ($("btn-retry-now")) $("btn-retry-now").addEventListener("click", () => submitRetryModal(true));
  if ($("retry-modal")) {
    $("retry-modal").addEventListener("click", (e) => {
      if (e.target === $("retry-modal")) closeRetryModal();
    });
  }

  function findStrongVlmRec() {
    const queued = (appState.jobs || []).filter((j) => j.status === "queued" && j.vlm_recommendation && j.vlm_recommendation.recommended);
    return queued.length ? queued[0] : null;
  }

  function updateVlmRecBanner() {
    const el = $("vlm-rec-banner");
    if (!el) return;
    const eng = $("opt-engine") ? $("opt-engine").value : "auto";
    if (eng !== "auto" || vlmPromptDismissed) {
      el.classList.add("hidden");
      return;
    }
    const recJob = (appState.jobs || []).find((j) => j.vlm_recommendation && j.vlm_recommendation.recommended && j.status !== "done");
    if (!recJob) {
      el.classList.add("hidden");
      return;
    }
    const rec = recJob.vlm_recommendation;
    const installed = Boolean(rec.installed || (appState.vlm_status && appState.vlm_status.glm_ocr));
    el.classList.remove("hidden");
    el.classList.toggle("installed", installed);
    if (installed) {
      el.innerHTML = `
        <div class="rec-banner-copy">
          <div><span class="pill ok">Recommended</span> <strong>GLM-OCR Q8_0 (MIT) active under Auto</strong> <span class="muted small">(${escapeHtml(recJob.filename)})</span></div>
          <div class="muted small">${escapeHtml(rec.reason || "")}</div>
        </div>
        <div class="btn-group">
          <button id="btn-rec-switch-classic" class="btn sm ghost">Use Classic OCR</button>
          <button id="btn-rec-dismiss" class="btn sm">Keep GLM-OCR</button>
        </div>`;
      $("btn-rec-switch-classic").onclick = () => { $("opt-engine").value = "classic"; updateVlmRecBanner(); };
      $("btn-rec-dismiss").onclick = () => { vlmPromptDismissed = true; el.classList.add("hidden"); };
    } else {
      el.innerHTML = `
        <div class="rec-banner-copy">
          <div><span class="pill warn">Recommended</span> <strong>Install local GLM-OCR Q8_0 (1.37 GB, MIT)</strong> <span class="muted small">(${escapeHtml(recJob.filename)})</span></div>
          <div class="muted small">${escapeHtml(rec.reason || "")}</div>
        </div>
        <div class="btn-group">
          <button id="btn-rec-use-classic" class="btn sm ghost">Use Classic OCR</button>
          <button id="btn-rec-fetch-glm" class="btn sm accent">Fetch GLM-OCR (Tab 3)</button>
        </div>`;
      $("btn-rec-use-classic").onclick = () => { $("opt-engine").value = "classic"; updateVlmRecBanner(); };
      $("btn-rec-fetch-glm").onclick = async () => {
        document.querySelector('.tab[data-tab="toolset"]').click();
        await apiPost("/api/toolset/download", { include_vlm: true, vlm_model: "glm-ocr" });
        pollToolsetDownload();
      };
    }
  }

  $("opt-engine")?.addEventListener("change", () => {
    if ($("opt-engine").value === "auto") vlmPromptDismissed = false;
    updateVlmRecBanner();
  });

  $("btn-start").addEventListener("click", async () => {
    const eng = $("opt-engine") ? $("opt-engine").value : "auto";
    const recJob = eng === "auto" && !vlmPromptDismissed ? findStrongVlmRec() : null;
    if (recJob && !(appState.vlm_status && appState.vlm_status.glm_ocr)) {
      $("vlm-modal-body").textContent = `${recJob.filename}: ${recJob.vlm_recommendation.reason} You can fetch GLM-OCR Q8_0 (1.37 GB, MIT) locally in Tab 3 now, or continue with classic CPU OCR.`;
      $("vlm-rec-modal").classList.remove("hidden");
      return;
    }
    await executeStartQueue();
  });
  $("btn-vlm-modal-cancel")?.addEventListener("click", () => $("vlm-rec-modal").classList.add("hidden"));
  $("btn-vlm-modal-classic")?.addEventListener("click", async () => {
    $("vlm-rec-modal").classList.add("hidden");
    vlmPromptDismissed = true;
    await executeStartQueue("classic");
  });
  $("btn-vlm-modal-fetch")?.addEventListener("click", async () => {
    $("vlm-rec-modal").classList.add("hidden");
    document.querySelector('.tab[data-tab="toolset"]').click();
    await apiPost("/api/toolset/download", { include_vlm: true, vlm_model: "glm-ocr" });
    pollToolsetDownload();
  });

  // ---- Setup Wizard & In-Place Updater ----
  function collectCurrentOptions() {
    return {
      preset: $("opt-preset").value,
      mode: $("opt-mode").value,
      ocr_mode: $("opt-ocr").value,
      ocr_engine: $("opt-engine") ? $("opt-engine").value : "auto",
      dpi: parseInt($("opt-dpi").value, 10) || 280,
      workers: parseInt($("opt-workers").value, 10) || 6,
      bleed_clean: $("opt-bleed").value,
      dewarp: $("opt-dewarp").checked,
      no_covers: $("opt-no-covers").checked,
      use_cache: $("opt-cache").checked,
      output_dir: $("opt-output-dir").value.trim(),
    };
  }
  function hydrateSavedOptions(opts) {
    if (optionsHydrated || !opts || !Object.keys(opts).length) return;
    optionsHydrated = true;
    if (opts.preset && $("opt-preset")) $("opt-preset").value = opts.preset;
    if (opts.mode && $("opt-mode")) $("opt-mode").value = opts.mode;
    if (opts.ocr_mode && $("opt-ocr")) $("opt-ocr").value = opts.ocr_mode;
    if (opts.ocr_engine && $("opt-engine")) $("opt-engine").value = opts.ocr_engine;
    if (opts.dpi && $("opt-dpi")) $("opt-dpi").value = String(opts.dpi);
    if (opts.workers && $("opt-workers")) $("opt-workers").value = String(opts.workers);
    if (opts.bleed_clean && $("opt-bleed")) $("opt-bleed").value = opts.bleed_clean;
    if (opts.dewarp != null && $("opt-dewarp")) $("opt-dewarp").checked = Boolean(opts.dewarp);
    if (opts.no_covers != null && $("opt-no-covers")) $("opt-no-covers").checked = Boolean(opts.no_covers);
    if (opts.use_cache != null && $("opt-cache")) $("opt-cache").checked = Boolean(opts.use_cache);
    if (opts.output_dir && $("opt-output-dir")) $("opt-output-dir").value = opts.output_dir;
  }
  for (const oid of ["opt-preset", "opt-mode", "opt-ocr", "opt-engine", "opt-dpi", "opt-workers", "opt-bleed", "opt-dewarp", "opt-no-covers", "opt-cache", "opt-output-dir"]) {
    $(oid)?.addEventListener("change", () => {
      apiPost("/api/options/save", collectCurrentOptions()).catch(() => {});
    });
  }

  function renderUpdateModalMeta() {
    if ($("upd-cur-ver") && appState.version) $("upd-cur-ver").textContent = `v${appState.version}`;
    const kind = appState.is_frozen ? (appState.is_portable ? "Portable" : "Installed") : "Source / Python";
    const preset = (appState.install_state && appState.install_state.selected_preset) || "recommended";
    if ($("upd-paths")) {
      $("upd-paths").innerHTML = `Mode: <strong>${escapeHtml(kind)}</strong> · Tool preset: <strong>${escapeHtml(preset)}</strong><br/>Persistent tools &amp; progress: <code>${escapeHtml(appState.data_root || "—")}</code>`;
    }
  }
  $("btn-setup-updates")?.addEventListener("click", () => {
    renderUpdateModalMeta();
    $("update-modal").classList.remove("hidden");
  });
  $("btn-upd-close")?.addEventListener("click", () => $("update-modal").classList.add("hidden"));
  $("btn-open-wizard")?.addEventListener("click", () => { window.location.href = "/wizard"; });
  $("btn-upd-check")?.addEventListener("click", async () => {
    const box = $("upd-status-box");
    const notesEl = $("upd-notes");
    const btnApply = $("btn-upd-apply");
    box.textContent = "Checking GitHub Releases…";
    notesEl.classList.add("hidden");
    btnApply.classList.add("hidden");
    try {
      const info = await apiPost("/api/updates/check");
      if (info.update_available) {
        const mb = info.asset_size ? `${(info.asset_size / (1024 * 1024)).toFixed(1)} MB` : "zip";
        const sha = info.expected_sha256 ? `SHA-256 ${info.expected_sha256.slice(0, 12)}…` : "missing checksum";
        box.innerHTML = `<strong style="color:#6ee7b7;">Update available: v${escapeHtml(info.latest_version)}</strong> (${escapeHtml(mb)} · ${escapeHtml(sha)}). Your downloaded models, dictionaries, and job progress will be preserved.`;
        if (info.notes) { notesEl.textContent = info.notes; notesEl.classList.remove("hidden"); }
        if (info.asset_url && info.expected_sha256) btnApply.classList.remove("hidden");
        const topBtn = $("btn-setup-updates");
        if (topBtn) { topBtn.textContent = `Update v${info.latest_version}`; topBtn.classList.add("accent"); topBtn.classList.remove("ghost"); }
      } else {
        box.textContent = `Up to date — running latest release v${info.current_version || appState.version}.`;
      }
    } catch (err) {
      box.textContent = `Update check failed: ${err.message || err}`;
    }
  });
  $("btn-upd-apply")?.addEventListener("click", async () => {
    $("btn-upd-apply").disabled = true;
    $("upd-prog-wrap").classList.remove("hidden");
    await apiPost("/api/updates/apply");
    const timer = setInterval(async () => {
      try {
        const st = await apiGet("/api/updates/status");
        const p = st.update_progress || {};
        $("upd-prog-lbl").textContent = p.label || p.status || "";
        $("upd-prog-pct").textContent = `${Math.round(p.pct || 0)}%`;
        $("upd-prog-fill").style.width = `${p.pct || 0}%`;
        if (["ready_restart", "source_only", "error", "idle"].includes(p.status)) {
          clearInterval(timer);
          if (p.status === "error") $("upd-status-box").textContent = `Update error: ${p.error}`;
          else $("upd-status-box").textContent = p.label;
          $("btn-upd-apply").disabled = false;
        }
      } catch {
        clearInterval(timer);
      }
    }, 500);
  });
  $("btn-stop").addEventListener("click", async () => {
    await apiPost("/api/jobs/stop");
    await pollState();
  });

  function showPreflightCard(pf, jobId) {
    const el = $("queue-preflight-card");
    el.classList.remove("hidden");
    const lc = pf.layer_counts || {};
    const ty = pf.typography_sample || {};
    const cx = pf.complexity || null;
    const cxPill = cx
      ? `<span class="pill info" title="${escapeHtml((cx.reasons || []).join("; "))}">Design: ${escapeHtml(cx.classification || "")} (${cx.score}/100 → ${escapeHtml(cx.recommended_output || "")})</span>`
      : "";
    const warnHtml = (pf.warnings || []).length
      ? `<div class="muted small" style="color:#fcd34d;margin-top:6px;">${pf.warnings.map((w) => "• " + escapeHtml(w)).join("<br/>")}</div>`
      : "";
    const headings = (ty.bold_headings_sample || []).slice(0, 6).map((h) => `p.${h.pdf_page} (${h.font_size}pt): ${escapeHtml(h.text)}`).join(" · ");
    el.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
        <div><strong>Pre-flight: ${escapeHtml(pf.filename || "")}</strong>
          <span class="pill info">${escapeHtml(pf.archetype || "")}</span>
          <span class="pill ver">${escapeHtml(pf.recommended_route || "")}</span>
          ${cxPill}
          <span class="pill ${pf.ocr_needed_pages_est <= 5 ? "ok" : "warn"}">OCR est: ${pf.ocr_needed_pages_est}/${pf.n_pages} pp.</span>
          <span class="pill">${escapeHtml(pf.estimated_runtime || "")}</span>
        </div>
        <button id="btn-pf-inspect" class="btn sm primary">Open Overlay p.${pf.suggested_inspect_page || 1}</button>
      </div>
      <div class="muted small" style="margin-top:6px;">
        ${escapeHtml(pf.ocr_reason || "")}<br/>
        Layers: text-only <strong>${lc.native_text_only || 0}</strong> · native-img <strong>${lc.native_separated || 0}</strong> · flattened <strong>${lc.flattened_raster || 0}</strong> · blank <strong>${lc.blank || 0}</strong> |
        Bookmarks: <strong>${pf.bookmarks_count || 0}</strong> |
        PDF Links: <strong>${pf.total_links || 0}</strong> (${pf.internal_links || 0} internal on ${pf.pages_with_links || 0} pp.) |
        Sampled styles: bold <strong>${ty.bold_lines || 0}</strong>, italic <strong>${ty.italic_lines || 0}</strong>
        ${headings ? `<br/>Headings sample: ${headings}` : ""}
      </div>
      ${warnHtml}`;
    const btn = $("btn-pf-inspect");
    if (btn && jobId) {
      btn.onclick = () => {
        activeJobId = jobId;
        syncJobSelector();
        $("cmp-target-type").value = "page";
        $("cmp-layer-a").value = "raw";
        $("cmp-layer-b").value = "overlay";
        $("cmp-page").value = String(pf.suggested_inspect_page || 1);
        toggleTargetTypeUI();
        document.querySelector('.tab[data-tab="compare"]').click();
      };
    }
  }

  function showAuditFeedback(res) {
    const el = $("queue-audit-feedback");
    el.classList.remove("hidden");
    const ok = Boolean(res.ok);
    el.style.borderColor = ok ? "var(--accent)" : "var(--danger)";
    el.style.color = ok ? "#6ee7b7" : "#fca5a5";
    if (ok) {
      el.textContent = `Text audit PASS (${res.epub}): scanned ${res.xhtml_scanned} XHTML files / ${res.pages_scanned} page slices — 0 spaced-letter anomalies found.`;
    } else {
      const pgs = (res.flagged_pages || []).slice(0, 12).map((p) => `p.${p.printed_page}`).join(", ");
      const files = (res.flagged_files || []).slice(0, 6).map((f) => f.file.replace(/^OEBPS\//, "")).join(", ");
      const parts = [`Text audit FAIL (${res.epub}): ${res.flagged_pages_count || 0} flagged page(s), ${res.flagged_files_count || 0} flagged file(s)`];
      if (pgs) parts.push(`Pages: ${pgs}${res.flagged_pages_count > 12 ? ", …" : ""}`);
      if (files) parts.push(`Files: ${files}`);
      if (res.opf_description) parts.push("OPF dc:description flagged");
      el.textContent = parts.join(" · ");
    }
  }

  async function runStandaloneAudit(epubPath) {
    try {
      const res = await apiPost("/api/audit/epub", { path: epubPath });
      showAuditFeedback(res);
      $("manual-epub-row").classList.add("hidden");
    } catch (err) {
      const el = $("queue-audit-feedback");
      el.classList.remove("hidden");
      el.style.borderColor = "var(--danger)";
      el.style.color = "#fca5a5";
      el.textContent = `Audit error: ${err.message || err}`;
    }
  }

  $("btn-audit-epub").addEventListener("click", async () => {
    try {
      const picked = await apiPost("/api/dialog/pick-epub");
      if (picked.path) await runStandaloneAudit(picked.path);
    } catch {
      $("manual-epub-row").classList.remove("hidden");
      $("manual-epub-input").focus();
    }
  });
  $("btn-manual-audit-go").addEventListener("click", async () => {
    const p = $("manual-epub-input").value.trim();
    if (!p) return;
    await runStandaloneAudit(p);
    $("manual-epub-input").value = "";
  });
  $("btn-manual-audit-cancel").addEventListener("click", () => {
    $("manual-epub-row").classList.add("hidden");
  });

  function badgeClassForStatus(st) {
    if (st === "done") return "ok";
    if (st === "running") return "warn";
    if (st === "error") return "err";
    return "";
  }

  function renderQueue() {
    const tbody = $("queue-tbody");
    const jobs = appState.jobs || [];
    if (!jobs.length) {
      tbody.innerHTML = '<tr><td colspan="7" class="empty-cell">No PDFs or image folders loaded yet. Click <strong>+ Add PDF Files</strong>, <strong>+ Add PDF Folder</strong>, or <strong>+ Add Image Folder</strong> to begin.</td></tr>';
    } else {
      tbody.innerHTML = "";
      for (const j of jobs) {
        const tr = document.createElement("tr");
        const ec = j.epubcheck || {};
        let ecHtml = '<span class="muted">—</span>';
        if (ec.ok) ecHtml = `<span class="pill ok">PASS (${ec.errors || 0}E/${ec.warnings || 0}W)</span>`;
        else if (ec.skipped) ecHtml = `<span class="pill warn">Skipped</span>`;
        else if (ec.fatal || ec.errors) ecHtml = `<span class="pill err">FAIL (${ec.errors}E)</span>`;
        if (j.audit_ok === true) ecHtml += ' <span class="pill ok">Text OK</span>';
        else if (j.audit_ok === false) ecHtml += ` <span class="pill err">Spaced: ${j.audit_flagged_pages_count || 0}p/${j.audit_flagged_files_count || 0}f</span>`;

        const mets = [];
        if (j.words) mets.push(`${j.words.toLocaleString()}w`);
        if (j.toc_links != null && j.toc_total) mets.push(`TOC ${j.toc_links}/${j.toc_total}`);
        if (j.fn_links != null && j.fn_total) mets.push(`FN ${j.fn_links}/${j.fn_total}`);
        if (j.figures != null) mets.push(`${j.figures} figs`);
        if (j.epub_size_mb != null) mets.push(`${j.epub_size_mb} MB`);

        const tdName = document.createElement("td");
        tdName.innerHTML = `<strong>${escapeHtml(j.filename)}</strong><div class="muted small">${j.size_mb} MB</div>`;
        const tdPg = document.createElement("td");
        tdPg.textContent = j.n_pages || "—";
        const tdArch = document.createElement("td");
        tdArch.innerHTML = `<span class="pill info">${escapeHtml(j.archetype || "pending")}</span>`;
        const tdSt = document.createElement("td");
        const ovSummary = formatOverrideSummary(j.config_override);
        const retryTag = j.retry_count ? ` <span class="pill info">Retry #${j.retry_count}</span>` : "";
        const ovTag = ovSummary ? `<div><span class="pill override-pill">${escapeHtml(ovSummary)}</span></div>` : "";
        tdSt.innerHTML = `<span class="pill ${badgeClassForStatus(j.status)}">${escapeHtml(j.stage || j.status)}</span>` + retryTag + (j.elapsed_s ? ` <span class="muted small">${j.elapsed_s}s</span>` : "") + ovTag + (j.error ? `<div class="muted small" style="color:#fca5a5">${escapeHtml(j.error)}</div>` : "");
        const tdMet = document.createElement("td");
        tdMet.textContent = mets.length ? mets.join(" · ") : "—";
        const tdEc = document.createElement("td");
        tdEc.innerHTML = ecHtml;
        const tdAct = document.createElement("td");
        tdAct.className = "actions-cell";
        const bPre = document.createElement("button");
        bPre.className = "btn sm";
        bPre.textContent = "Pre-flight";
        bPre.disabled = j.input_kind === "image_folder" && !j.has_inspect_pdf;
        bPre.onclick = async () => {
          bPre.disabled = true;
          try {
            const pf = await apiPost("/api/preflight", { job_id: j.job_id });
            showPreflightCard(pf, j.job_id);
            await pollState();
          } finally {
            bPre.disabled = j.input_kind === "image_folder" && !j.has_inspect_pdf;
          }
        };
        const bInsp = document.createElement("button");
        bInsp.className = "btn sm";
        bInsp.textContent = "Inspect";
        bInsp.disabled = j.input_kind === "image_folder" && !j.has_inspect_pdf;
        bInsp.onclick = () => {
          activeJobId = j.job_id;
          syncJobSelector();
          document.querySelector('.tab[data-tab="compare"]').click();
        };
        const bAud = document.createElement("button");
        bAud.className = "btn sm ghost";
        bAud.textContent = "Audit";
        bAud.disabled = !j.has_epub;
        bAud.onclick = async () => {
          const res = await apiPost("/api/audit/epub", { job_id: j.job_id });
          showAuditFeedback(res);
          await pollState();
        };
        const bDel = document.createElement("button");
        bDel.className = "btn sm ghost";
        bDel.textContent = "×";
        bDel.onclick = async () => {
          await apiPost("/api/queue/remove", { job_id: j.job_id });
          await pollState();
        };
        if (j.status === "error" || j.status === "stopped") {
          const bRetry = document.createElement("button");
          bRetry.className = "btn sm accent";
          bRetry.textContent = "Retry…";
          bRetry.title = "Retry this document with custom conversion settings without blocking the queue";
          bRetry.onclick = () => openRetryModal(j);
          tdAct.append(bRetry, " ", bPre, " ", bInsp, " ", bAud, " ", bDel);
        } else if (j.status === "done") {
          const bRerun = document.createElement("button");
          bRerun.className = "btn sm";
          bRerun.textContent = "Rerun…";
          bRerun.title = "Rerun this completed document (defaults to fresh run without cache) with optional custom settings";
          bRerun.onclick = () => openRetryModal(j);
          tdAct.append(bRerun, " ", bPre, " ", bInsp, " ", bAud, " ", bDel);
        } else {
          tdAct.append(bPre, " ", bInsp, " ", bAud, " ", bDel);
        }
        tr.append(tdName, tdPg, tdArch, tdSt, tdMet, tdEc, tdAct);
        tbody.appendChild(tr);
      }
    }

    if (appState.version) { document.querySelectorAll(".brand-name .pill.ver, #upd-cur-ver").forEach((el) => { el.textContent = `v${appState.version}`; }); }
    $("btn-start").disabled = appState.running || !jobs.some((j) => j.status === "queued");
    $("btn-stop").disabled = !appState.running;
    if (!$("opt-output-dir").value && appState.output_dir) $("opt-output-dir").value = appState.output_dir;

    const dot = $("global-status-dot");
    dot.className = "dot " + (appState.running ? "running" : "idle");
    const active = jobs.find((j) => j.job_id === appState.active_job_id);
    $("global-status-text").textContent = appState.running ? `Running: ${active ? active.stage : "…"}` : "Ready";
    $("log-stage-badge").textContent = active ? active.stage : (appState.running ? "Working" : "Idle");

    const consoleEl = $("log-console");
    const atBottom = consoleEl.scrollHeight - consoleEl.scrollTop - consoleEl.clientHeight < 30;
    consoleEl.textContent = (appState.logs || []).join("\n");
    if (atBottom) consoleEl.scrollTop = consoleEl.scrollHeight;

    updateVlmRecBanner();
    syncJobSelector();
  }

  function syncJobSelector() {
    const sel = $("cmp-job");
    const jobs = appState.jobs || [];
    const prev = activeJobId || sel.value;
    sel.innerHTML = "";
    for (const j of jobs) {
      const o = document.createElement("option");
      o.value = j.job_id;
      o.textContent = `${j.filename} (${j.n_pages} pp.)`;
      sel.appendChild(o);
    }
    if (jobs.some((j) => j.job_id === prev)) sel.value = prev;
    else if (jobs.length) sel.value = jobs[0].job_id;
    activeJobId = sel.value || "";

    const cur = jobs.find((j) => j.job_id === activeJobId);
    if (cur) {
      const totalPages = Math.max(1, cur.kept_pages || cur.n_pages || 1);
      $("cmp-page").max = totalPages;
      $("cmp-page-total").textContent = `/ ${totalPages}`;
      const psel = $("cmp-pano");
      const oldP = psel.value;
      psel.innerHTML = "";
      for (const p of cur.panoramas || []) {
        const o = document.createElement("option");
        o.value = p;
        o.textContent = p;
        psel.appendChild(o);
      }
      if ((cur.panoramas || []).includes(oldP)) psel.value = oldP;
      const pills = $("cmp-recovery-pills");
      pills.innerHTML = "";
      if ((cur.audit_flagged_pages || []).length) {
        const lbl = document.createElement("span");
        lbl.className = "muted small";
        lbl.textContent = "Spaced letters:";
        pills.appendChild(lbl);
        for (const pno of cur.audit_flagged_pages.slice(0, 18)) {
          const b = document.createElement("button");
          b.className = "jump-pill err";
          b.textContent = `p. ${pno}`;
          b.onclick = () => {
            $("cmp-target-type").value = "page";
            $("cmp-page").value = String(pno);
            toggleTargetTypeUI();
            refreshCompareStage();
          };
          pills.appendChild(b);
        }
      }
      if ((cur.recovery_pages || []).length) {
        const lbl = document.createElement("span");
        lbl.className = "muted small";
        lbl.textContent = "Jump to recovered:";
        pills.appendChild(lbl);
        for (const pno of cur.recovery_pages.slice(0, 18)) {
          const b = document.createElement("button");
          b.className = "jump-pill";
          b.textContent = `p. ${pno}`;
          b.onclick = () => {
            $("cmp-target-type").value = "page";
            $("cmp-page").value = String(pno);
            toggleTargetTypeUI();
            refreshCompareStage();
          };
          pills.appendChild(b);
        }
      }
    }
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  // ---- Compare & Onion Skin ----
  function toggleTargetTypeUI() {
    const isPano = $("cmp-target-type").value === "panorama";
    $("cmp-page-nav").classList.toggle("hidden", isPano);
    $("cmp-pano-wrap").classList.toggle("hidden", !isPano);
    $("cmp-layer-a").parentElement.classList.toggle("hidden", isPano);
    $("cmp-layer-b").parentElement.classList.toggle("hidden", isPano);
  }

  $("cmp-job").addEventListener("change", () => { activeJobId = $("cmp-job").value; $("cmp-page").value = "1"; syncJobSelector(); refreshCompareStage(); });
  $("cmp-target-type").addEventListener("change", () => { toggleTargetTypeUI(); refreshCompareStage(); });
  $("cmp-pano").addEventListener("change", refreshCompareStage);
  $("cmp-layer-a").addEventListener("change", refreshCompareStage);
  $("cmp-layer-b").addEventListener("change", refreshCompareStage);
  $("cmp-page").addEventListener("change", refreshCompareStage);
  $("btn-prev-page").addEventListener("click", () => {
    const v = Math.max(1, (parseInt($("cmp-page").value, 10) || 1) - 1);
    $("cmp-page").value = String(v);
    refreshCompareStage();
  });
  $("btn-next-page").addEventListener("click", () => {
    const mx = parseInt($("cmp-page").max, 10) || 1;
    const v = Math.min(mx, (parseInt($("cmp-page").value, 10) || 1) + 1);
    $("cmp-page").value = String(v);
    refreshCompareStage();
  });

  document.querySelectorAll(".seg-btn").forEach((b) => {
    b.addEventListener("click", () => {
      document.querySelectorAll(".seg-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      viewMode = b.dataset.mode;
      refreshCompareStage();
    });
  });

  $("cmp-opacity").addEventListener("input", () => {
    $("cmp-opacity-val").textContent = `${$("cmp-opacity").value}%`;
    applyLayerVisuals();
  });
  $("cmp-blend").addEventListener("change", applyLayerVisuals);
  $("btn-blink").addEventListener("click", () => {
    blinkShowingA = !blinkShowingA;
    applyLayerVisuals();
  });

  document.addEventListener("keydown", (ev) => {
    if (!$("tab-compare").classList.contains("active")) return;
    if (["INPUT", "SELECT", "TEXTAREA"].includes((ev.target || {}).tagName)) return;
    if (ev.code === "Space" && viewMode === "onion") {
      ev.preventDefault();
      blinkShowingA = !blinkShowingA;
      applyLayerVisuals();
    }
  });

  function applyZoom() {
    zoom = Math.max(0.4, Math.min(4.0, zoom));
    $("cmp-zoom-val").textContent = `${Math.round(zoom * 100)}%`;
    const shell = $("cmp-stage-shell");
    const availH = Math.max(260, shell.clientHeight - 36);
    const availW = Math.max(260, (viewMode === "side" ? shell.clientWidth / 2 : shell.clientWidth) - 40);
    const aspect = baseNaturalW / Math.max(1, baseNaturalH);
    let fitH = availH;
    let fitW = fitH * aspect;
    if (fitW > availW) {
      fitW = availW;
      fitH = fitW / Math.max(0.05, aspect);
    }
    const w = Math.round(fitW * zoom);
    const h = Math.round(fitH * zoom);

    const stack = $("cmp-stack");
    stack.style.width = `${w}px`;
    stack.style.height = `${h}px`;

    for (const id of ["img-a-side", "img-b-side"]) {
      const el = $(id);
      if (el) {
        el.style.width = `${w}px`;
        el.style.height = `${h}px`;
      }
    }
  }

  $("btn-zoom-in").addEventListener("click", () => { zoom *= 1.2; applyZoom(); });
  $("btn-zoom-out").addEventListener("click", () => { zoom /= 1.2; applyZoom(); });
  $("btn-zoom-reset").addEventListener("click", () => { zoom = 1.0; applyZoom(); });

  // Ctrl+wheel zoom inside compare stage
  for (const el of [$("cmp-overlay-wrap"), $("scroll-a"), $("scroll-b")]) {
    el.addEventListener("wheel", (ev) => {
      if (ev.ctrlKey) {
        ev.preventDefault();
        zoom *= ev.deltaY < 0 ? 1.12 : 1 / 1.12;
        applyZoom();
      }
    }, { passive: false });
  }

  // Synchronized scroll in Side-by-Side mode (ONLY for pixel-matched image layers, never reflowed EPUB3!)
  function syncScroll(src, dst) {
    src.addEventListener("scroll", () => {
      if (syncingScroll) return;
      if ($("cmp-layer-b")?.value === "epub" && $("cmp-target-type")?.value !== "panorama") return;
      syncingScroll = true;
      dst.scrollTop = src.scrollTop;
      dst.scrollLeft = src.scrollLeft;
      requestAnimationFrame(() => { syncingScroll = false; });
    });
  }
  syncScroll($("scroll-a"), $("scroll-b"));
  syncScroll($("scroll-b"), $("scroll-a"));

  // Split curtain drag
  let draggingWipe = false;
  $("wipe-handle").addEventListener("pointerdown", (ev) => {
    draggingWipe = true;
    $("wipe-handle").setPointerCapture(ev.pointerId);
  });
  document.addEventListener("pointermove", (ev) => {
    if (!draggingWipe) return;
    const rect = $("cmp-stack").getBoundingClientRect();
    wipePct = Math.max(0, Math.min(100, ((ev.clientX - rect.left) / Math.max(1, rect.width)) * 100));
    applyLayerVisuals();
  });
  document.addEventListener("pointerup", () => { draggingWipe = false; });

  function applyViewMode() {
    const hasJob = Boolean(activeJobId);
    $("cmp-empty").classList.toggle("hidden", hasJob);
    $("cmp-overlay-wrap").classList.toggle("hidden", !hasJob || viewMode === "side");
    $("cmp-side-wrap").classList.toggle("hidden", !hasJob || viewMode !== "side");
    $("onion-controls").classList.toggle("hidden", viewMode !== "onion");
    $("wipe-handle").classList.toggle("hidden", viewMode !== "wipe");
    applyLayerVisuals();
    applyZoom();
  }

  function applyLayerVisuals() {
    const clip = $("layer-b-clip");
    const handle = $("wipe-handle");
    const blend = $("cmp-blend").value;
    const op = blinkShowingA ? 0 : (parseInt($("cmp-opacity").value, 10) || 0) / 100;

    if (viewMode === "onion") {
      clip.style.clipPath = "none";
      clip.style.opacity = String(op);
      clip.style.mixBlendMode = blend;
      $("btn-blink").textContent = blinkShowingA ? "Showing A (Space)" : "Blink A↔B (Space)";
    } else if (viewMode === "wipe") {
      clip.style.opacity = "1";
      clip.style.mixBlendMode = "normal";
      clip.style.clipPath = `inset(0 0 0 ${wipePct}%)`;
      handle.style.left = `${wipePct}%`;
    }
  }

  async function refreshCompareStage() {
    if (!activeJobId) { applyViewMode(); return; }
    const isPano = $("cmp-target-type").value === "panorama";
    const job = (appState.jobs || []).find((j) => j.job_id === activeJobId);
    if (!job) { applyViewMode(); return; }

    let urlA = "", urlB = "", isEpubB = false;
    if (isPano) {
      const pname = $("cmp-pano").value || (job.panoramas || [])[0];
      if (!pname) { $("cmp-metrics").textContent = "No stitched panoramas available for this book."; return; }
      urlA = `/api/inspect/panorama?job_id=${encodeURIComponent(activeJobId)}&name=${encodeURIComponent(pname)}&variant=raw&token=${encodeURIComponent(TOKEN)}`;
      urlB = `/api/inspect/panorama?job_id=${encodeURIComponent(activeJobId)}&name=${encodeURIComponent(pname)}&variant=eq&token=${encodeURIComponent(TOKEN)}`;
      $("tag-a").textContent = "Panorama Raw";
      $("tag-b").textContent = "Panorama Equalized";
      $("cmp-metrics").textContent = `Comparing ${pname}: raw unstitched spread vs halo-free seam-equalized output.`;
    } else {
      const pg = Math.max(1, parseInt($("cmp-page").value, 10) || 1);
      const lA = $("cmp-layer-a").value;
      const lB = $("cmp-layer-b").value;
      urlA = `/api/inspect/pdf-page?job_id=${encodeURIComponent(activeJobId)}&page=${pg}&layer=${encodeURIComponent(lA)}&dpi=150&token=${encodeURIComponent(TOKEN)}`;
      $("tag-a").textContent = $("cmp-layer-a").selectedOptions[0].textContent;
      $("tag-b").textContent = $("cmp-layer-b").selectedOptions[0].textContent;
      if (lB === "epub") {
        isEpubB = true;
        // Real EPUB3 reader (foliate-js) always runs in Side-by-Side mode so it never gets squished/overlaid
        if (viewMode !== "side") {
          viewMode = "side";
          document.querySelectorAll(".seg-btn").forEach((x) => x.classList.toggle("active", x.dataset.mode === "side"));
        }
      } else {
        urlB = `/api/inspect/pdf-page?job_id=${encodeURIComponent(activeJobId)}&page=${pg}&layer=${encodeURIComponent(lB)}&dpi=150&token=${encodeURIComponent(TOKEN)}`;
      }
      apiGet(`/api/inspect/diff-summary?job_id=${encodeURIComponent(activeJobId)}&page=${pg}`).then((info) => {
        const parts = [
          `<span class="pill info">p. ${info.pdf_page}</span>`,
          `<span>Mode: <strong>${escapeHtml(info.layer_mode || "raw")}</strong></span>`,
          `<span>Lines: <strong>${info.line_count}</strong></span>`,
          `<span>Bold: <strong>${info.bold_lines || 0}</strong></span>`,
          `<span>Italic: <strong>${info.italic_lines || 0}</strong></span>`,
          `<span>Links: <strong>${info.pdf_links || 0}</strong></span>`,
          `<span>Conf: <strong>${info.avg_conf}%</strong></span>`,
          `<span>Figures: <strong>${info.figure_count}</strong></span>`,
        ];
        if (info.recovery_event) {
          const ev = info.recovery_event;
          parts.push(`<span class="pill warn">Recovered: ${escapeHtml(ev.winner_recipe || "")} (${ev.baseline_score} → ${ev.winner_score})</span>`);
        }
        if (info.spacing_anomaly && info.spacing_anomaly.flagged) {
          parts.push(`<span class="pill err">Spaced letters (${Math.round((info.spacing_anomaly.single_alpha_ratio || 0) * 100)}% 1-char)</span>`);
        }
        $("cmp-metrics").innerHTML = parts.join("");
      }).catch(() => {});
    }

    const onLoadBase = (ev) => {
      if (ev.target.naturalWidth && ev.target.naturalHeight) {
        baseNaturalW = ev.target.naturalWidth;
        baseNaturalH = ev.target.naturalHeight;
        applyZoom();
      }
    };
    const isSide = viewMode === "side";
    $("img-a-ov").onload = onLoadBase;
    $("img-a-side").onload = onLoadBase;
    if (isSide) {
      $("img-a-side").src = urlA;
    } else {
      $("img-a-ov").src = urlA;
    }

    $("img-b-ov").classList.toggle("hidden", isEpubB);
    $("img-b-side").classList.toggle("hidden", isEpubB);
    $("iframe-b-ov").classList.toggle("hidden", true);
    if (window.Pdf2EpubReader) window.Pdf2EpubReader.setVisible(isEpubB && viewMode === "side");

    if (isEpubB) {
      applyViewMode();
      const pg = Math.max(1, parseInt($("cmp-page").value, 10) || 1);
      const totalPg = Math.max(1, job.kept_pages || job.n_pages || 1);
      if (window.Pdf2EpubReader) {
        const meta = await apiGet(`/api/inspect/epub-meta?job_id=${encodeURIComponent(activeJobId)}`);
        if (!meta.available) {
          window.Pdf2EpubReader.destroy();
          const st = $("epub-status-bar");
          if (st) { st.textContent = "Run conversion first to open EPUB3 in reader."; st.classList.add("warn"); }
        } else {
          const epubUrl = `/api/inspect/epub-file?job_id=${encodeURIComponent(activeJobId)}&token=${encodeURIComponent(TOKEN)}`;
          await window.Pdf2EpubReader.openEpub(activeJobId, epubUrl, meta);
          await window.Pdf2EpubReader.syncToPdfPage(pg, totalPg, meta.offset_pdf_minus_printed);
        }
      }
      return;
    } else {
      if (isSide) $("img-b-side").src = urlB;
      else $("img-b-ov").src = urlB;
    }

    applyViewMode();
  }

  // ---- Toolset & Models ----
  let pendingImportAsset = null;

  function showToolsetFeedback(msg, isError = false) {
    const el = $("ts-import-feedback");
    el.classList.remove("hidden");
    el.style.borderColor = isError ? "var(--danger)" : "var(--accent)";
    el.style.color = isError ? "#fca5a5" : "#6ee7b7";
    el.textContent = msg;
  }

  function renderToolsetLog(events) {
    const box = $("ts-debug-log");
    if (!events || !events.length) {
      box.textContent = "No toolset diagnostics recorded yet. Download attempts, mirror failovers, rejected local imports, and runtime load errors appear here.";
      return;
    }
    box.textContent = events.map((e) => `[${e.ts}] [${(e.level || "info").toUpperCase()}] ${e.component} · ${e.action}: ${e.detail}`).join("\n");
    box.scrollTop = box.scrollHeight;
  }

  async function submitLocalImport(assetId, filePath) {
    const allowAlt = $("ts-allow-alt-hash").checked;
    const resp = await fetch("/api/toolset/import", {
      method: "POST",
      headers: apiHeaders,
      body: JSON.stringify({ asset_id: assetId, path: filePath, allow_alt_hash: allowAlt }),
    });
    const res = await resp.json();
    if (!resp.ok || !res.ok) {
      showToolsetFeedback(`Import rejected: ${res.error || ("HTTP " + resp.status)}`, true);
    } else {
      showToolsetFeedback(`Imported ${assetId}: ${res.detail || "OK"}`, false);
      $("ts-manual-import-row").classList.add("hidden");
    }
    await loadToolset(false);
  }

  async function loadToolset(verifyHashes = false) {
    const data = await apiGet(`/api/toolset?verify=${verifyHashes ? 1 : 0}`);
    $("ts-dir").textContent = data.toolset_dir || "—";

    const ex = $("ts-extras");
    ex.innerHTML = `<span class="muted small">Providers:</span>` +
      (data.onnx_providers || ["CPUExecutionProvider"]).map((p) => `<span class="pill ver">${escapeHtml(p)}</span>`).join("") +
      `<span class="muted small" style="margin-left:10px;">Optional extras:</span>` +
      Object.entries(data.python_extras || {}).map(([k, ok]) => `<span class="pill ${ok ? "ok" : "warn"}">${escapeHtml(k)}: ${ok ? "OK" : "missing"}</span>`).join("");

    const tbody = $("ts-assets-tbody");
    tbody.innerHTML = "";
    for (const a of data.assets || []) {
      const tr = document.createElement("tr");
      const shaLabel = a.sha256_ok === true ? '<span class="pill ok">Verified</span>' : (a.sha256_ok === false ? `<span class="pill err" title="${escapeHtml(a.verify_msg || "")}">Mismatch</span>` : (a.sha256 ? '<span class="muted small">Pinned</span>' : '<span class="muted small">—</span>'));
      const mirrorSel = document.createElement("select");
      mirrorSel.style.maxWidth = "180px";
      const optAuto = document.createElement("option");
      optAuto.value = "auto";
      optAuto.textContent = a.sources && a.sources.length > 1 ? `Auto (${a.sources.length} mirrors)` : "Primary URL";
      mirrorSel.appendChild(optAuto);
      (a.sources || []).forEach((s, idx) => {
        const o = document.createElement("option");
        o.value = String(idx);
        o.textContent = `${idx + 1}. ${s.label}`;
        mirrorSel.appendChild(o);
      });

      tr.innerHTML = `
        <td><strong>${escapeHtml(a.label)}</strong>${a.optional ? ' <span class="pill info">optional</span>' : ""}<div class="muted small">${escapeHtml(a.description)}</div></td>
        <td><span class="pill">${escapeHtml(a.license)}</span></td>
        <td>${a.size_mb.toFixed(1)} MB</td>
        <td class="src-cell"></td>
        <td><span class="pill ${a.installed ? "ok" : "warn"}">${a.installed ? escapeHtml(a.source) : "missing"}</span></td>
        <td>${shaLabel}</td>
        <td class="actions-cell"></td>`;
      tr.querySelector(".src-cell").appendChild(mirrorSel);
      const actCell = tr.querySelector(".actions-cell");

      const btn = document.createElement("button");
      btn.className = "btn sm";
      btn.textContent = a.installed ? "Re-fetch" : "Download";
      btn.onclick = async () => {
        const si = mirrorSel.value === "auto" ? null : parseInt(mirrorSel.value, 10);
        await apiPost("/api/toolset/download", { asset_ids: [a.asset_id], force: a.installed, source_index: si });
        pollToolsetDownload();
      };

      const btnImp = document.createElement("button");
      btnImp.className = "btn sm ghost";
      btnImp.textContent = "Import File…";
      btnImp.title = `Point to a local ${ (a.accepted_exts || []).join(" / ") } file`;
      btnImp.onclick = async () => {
        pendingImportAsset = a;
        try {
          const picked = await apiPost("/api/dialog/pick-asset-file", { exts: a.accepted_exts || [] });
          if (picked.path) await submitLocalImport(a.asset_id, picked.path);
        } catch {
          $("ts-manual-import-lbl").textContent = `Import ${a.label}:`;
          $("ts-manual-import-row").classList.remove("hidden");
          $("ts-manual-import-path").focus();
        }
      };

      actCell.append(btn, " ", btnImp);
      tbody.appendChild(tr);
    }

    const extEl = $("ts-externals");
    extEl.innerHTML = "";
    for (const e of data.external_tools || []) {
      const card = document.createElement("div");
      card.className = "ext-card";
      card.innerHTML = `<div><strong>${escapeHtml(e.label)}</strong> <span class="pill ${e.installed ? "ok" : "warn"}">${e.installed ? "Installed" : "Not found"}</span><div class="muted small">${escapeHtml(e.note)}</div></div><a href="${escapeHtml(e.url)}" target="_blank" rel="noopener noreferrer">Official site →</a>`;
      extEl.appendChild(card);
    }

    renderToolsetLog(data.debug_log || []);
    $("btn-ts-download").disabled = !(data.missing_asset_ids || []).length;
    const vs = data.vlm_status || {};
    if ($("btn-ts-download-vlm")) $("btn-ts-download-vlm").disabled = Boolean(vs.glm_ocr);
    if ($("btn-ts-download-paddle")) $("btn-ts-download-paddle").disabled = Boolean(vs.paddle_vl);
  }

  $("btn-ts-manual-import-go").addEventListener("click", async () => {
    if (!pendingImportAsset) return;
    const p = $("ts-manual-import-path").value.trim();
    if (!p) return;
    await submitLocalImport(pendingImportAsset.asset_id, p);
    $("ts-manual-import-path").value = "";
  });
  $("btn-ts-manual-import-cancel").addEventListener("click", () => {
    $("ts-manual-import-row").classList.add("hidden");
    pendingImportAsset = null;
  });
  $("btn-ts-log-refresh").addEventListener("click", async () => {
    const res = await apiGet("/api/toolset/log");
    renderToolsetLog(res.events || []);
  });
  $("btn-ts-log-clear").addEventListener("click", async () => {
    await apiPost("/api/toolset/log/clear");
    renderToolsetLog([]);
  });

  $("btn-ts-refresh").addEventListener("click", () => loadToolset(true));
  $("btn-ts-download").addEventListener("click", async () => {
    await apiPost("/api/toolset/download", {});
    pollToolsetDownload();
  });
  $("btn-ts-download-vlm")?.addEventListener("click", async () => {
    await apiPost("/api/toolset/download", { include_vlm: true, vlm_model: "glm-ocr" });
    pollToolsetDownload();
  });
  $("btn-ts-download-paddle")?.addEventListener("click", async () => {
    await apiPost("/api/toolset/download", { include_vlm: true, vlm_model: "paddle-vl" });
    pollToolsetDownload();
  });

  async function pollToolsetDownload() {
    $("ts-dl-bar-wrap").classList.remove("hidden");
    const timer = setInterval(async () => {
      try {
        const data = await apiGet("/api/toolset?verify=0");
        const dl = data.download || {};
        $("ts-dl-label").textContent = dl.status === "error" ? `Error: ${dl.error}` : `${dl.label || dl.status}`;
        $("ts-dl-pct").textContent = `${dl.pct || 0}%`;
        $("ts-dl-fill").style.width = `${dl.pct || 0}%`;
        renderToolsetLog(data.debug_log || []);
        if (dl.status === "done" || dl.status === "error" || dl.status === "idle") {
          clearInterval(timer);
          if (dl.status === "error") showToolsetFeedback(dl.error || "Download failed — check debug log below.", true);
          else if (dl.status === "done") showToolsetFeedback("Toolset download complete.", false);
          await loadToolset(true);
        }
      } catch {
        clearInterval(timer);
      }
    }, 500);
  }

  async function pollState() {
    try {
      appState = await apiGet("/api/state");
      hydrateSavedOptions(appState.saved_options);
      renderQueue();
    } catch { /* ignore transient */ }
  }

  window.addEventListener("resize", () => { if ($("tab-compare").classList.contains("active")) applyZoom(); });
  pollState();
  setInterval(pollState, 1200);
})();
