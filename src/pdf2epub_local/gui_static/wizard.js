(() => {
  "use strict";
  const TOKEN = document.querySelector('meta[name="pdf2epub-token"]').getAttribute("content") || "";
  const headers = { "Content-Type": "application/json", "X-PDF2EPUB-Token": TOKEN };
  const $ = (id) => document.getElementById(id);

  let initData = null;
  let curStep = 1;
  let selectedBranch = "fresh";
  let selectedPreset = "recommended";
  let selectedGroups = new Set();

  function esc(s) {
    return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  function showStep(n) {
    curStep = n;
    document.querySelectorAll(".step-pane").forEach((el, i) => el.classList.toggle("active", i + 1 === n));
    document.querySelectorAll(".step").forEach((el) => {
      const sn = parseInt(el.dataset.step, 10);
      el.classList.toggle("active", sn === n);
      el.classList.toggle("done", sn < n);
    });
    $("btn-back").disabled = n === 1 || n >= 3;
    $("btn-next").classList.toggle("hidden", n !== 1);
    $("btn-install").classList.toggle("hidden", n !== 2);
    $("btn-launch").classList.toggle("hidden", n !== 4);
  }

  function calcTotalSize() {
    let total = 0;
    for (const g of (initData && initData.groups) || []) {
      if (selectedGroups.has(g.id) && !g.installed) total += g.size_mb;
    }
    $("total-size").textContent = total > 0 ? `~${total >= 1000 ? (total / 1024).toFixed(2) + " GB" : total.toFixed(1) + " MB"} to download` : "All selected tools installed";
  }

  function applyPreset(pid) {
    selectedPreset = pid;
    const caps = initData.capabilities || {};
    let grpList = [];
    if (pid === "recommended") {
      grpList = caps.recommended_groups || ["core_onnx", "tessdata", "epubcheck"];
    } else {
      const p = (initData.presets || []).find((x) => x.id === pid);
      grpList = p ? p.groups : [];
    }
    selectedGroups = new Set(grpList);
    renderPresets();
    renderGroups();
    calcTotalSize();
  }

  function renderCompat() {
    const c = initData.capabilities || {};
    const pills = [
      `<span class="muted small">Detected on this PC:</span>`,
      c.has_nvidia
        ? `<span class="pill ok">NVIDIA CUDA OK${c.nvidia_vram_mb ? ` (${(c.nvidia_vram_mb / 1024).toFixed(1)} GB)` : ""}</span>`
        : `<span class="pill warn">No NVIDIA CUDA GPU</span>`,
      c.has_vulkan ? `<span class="pill ok">Vulkan Ready</span>` : `<span class="pill">No Vulkan DLL</span>`,
      `<span class="pill info">${c.free_disk_gb || 0} GB Free Disk</span>`,
      c.tesseract_found ? `<span class="pill ok">Tesseract OK</span>` : `<span class="pill warn">Tesseract missing</span>`,
      c.java_found ? `<span class="pill ok">Java OK</span>` : `<span class="pill">Java optional</span>`,
    ];
    $("compat-strip").innerHTML = pills.join("");
    $("rec-reason").textContent = c.recommended_reason || "";
  }

  function renderPresets() {
    const c = initData.capabilities || {};
    const wrap = $("preset-cards");
    wrap.innerHTML = "";
    for (const p of initData.presets || []) {
      const isRec = p.id === "recommended" || p.id === c.recommended_preset_id;
      const incompatibleCuda = p.requires_gpu === "nvidia" && !c.has_nvidia;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-card" + (selectedPreset === p.id ? " selected" : "");
      const badge = p.id === "recommended"
        ? '<span class="pill ok">Recommended</span>'
        : incompatibleCuda
          ? '<span class="pill warn">Needs NVIDIA</span>'
          : (isRec ? '<span class="pill info">Matches PC</span>' : "");
      btn.innerHTML = `<div class="p-head"><span>${esc(p.label)}</span>${badge}</div><div class="p-desc">${esc(p.description)}</div>`;
      btn.onclick = () => applyPreset(p.id);
      wrap.appendChild(btn);
    }
  }

  function renderGroups() {
    const wrap = $("group-list");
    wrap.innerHTML = "";
    for (const g of initData.groups || []) {
      const row = document.createElement("label");
      row.className = "group-item" + (g.compatible ? "" : " incompatible");
      const checked = selectedGroups.has(g.id);
      const statusBadge = g.installed ? '<span class="pill ok">Installed</span>' : `<span class="pill">${g.size_mb >= 1000 ? (g.size_mb / 1024).toFixed(2) + " GB" : g.size_mb.toFixed(1) + " MB"}</span>`;
      const warnBadge = !g.compatible ? `<span class="pill warn">${esc(g.compat_note)}</span>` : "";
      row.innerHTML = `
        <input type="checkbox" ${checked ? "checked" : ""} />
        <div class="group-meta">
          <div class="group-head"><span>${esc(g.label)}</span><span class="pill">${esc(g.license)}</span>${statusBadge}${warnBadge}</div>
          <div class="muted small" style="margin-top:2px;">${esc(g.description)}</div>
        </div>`;
      row.querySelector("input").addEventListener("change", (ev) => {
        selectedPreset = "custom";
        if (ev.target.checked) selectedGroups.add(g.id);
        else selectedGroups.delete(g.id);
        renderPresets();
        calcTotalSize();
      });
      wrap.appendChild(row);
    }
  }

  async function loadInit() {
    const r = await fetch("/api/wizard/init", { headers: { "X-PDF2EPUB-Token": TOKEN } });
    initData = await r.json();
    $("wiz-ver").textContent = `v${initData.version}`;
    $("wiz-mode").textContent = initData.mode === "modify" ? "Modify Tools" : "Installer";
    if (initData.mode === "install" && initData.existing_install) {
      $("branch-picker").classList.remove("hidden");
      const fromV = initData.existing_version ? `v${initData.existing_version}` : "current install";
      $("wiz-welcome-title").textContent = "Existing Installation Detected";
      $("wiz-welcome-sub").textContent = `Found ${fromV} on this PC. Choose Quick Update to refresh the app while keeping all downloaded models and progress, or Fresh Install to reconfigure tools.`;
      $("branch-update-desc").textContent = `Updates ${fromV} -> v${initData.version} in-place and skips Step 2 (Tools). All downloaded models, dictionaries, and job progress stay untouched.`;
      setBranch("update");
    } else {
      setBranch("fresh");
    }
    $("wiz-install-dir").value = initData.install_dir || "";
    $("wiz-data-root").textContent = initData.data_root || "";
    if (initData.mode === "modify") {
      $("install-dir-wrap").classList.add("hidden");
      $("shortcut-options").classList.add("hidden");
      $("btn-install").textContent = "Apply Tool Changes";
    }
    if (initData.has_sibling_zip) {
      const sn = $("wiz-source-note");
      sn.classList.remove("hidden");
      sn.textContent = `Local release package detected next to Setup: ${initData.sibling_zip_name} (offline app install).`;
    }
    renderCompat();
    const recId = (initData.saved_state && initData.saved_state.wizard_completed && initData.saved_state.selected_groups && initData.saved_state.selected_groups.length)
      ? null
      : "recommended";
    if (recId) applyPreset("recommended");
    else {
      selectedPreset = initData.saved_state.selected_preset || "custom";
      selectedGroups = new Set(initData.saved_state.selected_groups);
      renderPresets();
      renderGroups();
      calcTotalSize();
    }
  }

  async function sendRecoveryAction(action, extra = {}) {
    $("wiz-recovery-card").classList.add("hidden");
    await fetch("/api/wizard/action", {
      method: "POST",
      headers,
      body: JSON.stringify({ action, ...extra }),
    });
    setTimeout(pollProgress, 250);
  }

  $("btn-recov-retry")?.addEventListener("click", () => sendRecoveryAction("retry"));
  $("btn-recov-skip")?.addEventListener("click", () => sendRecoveryAction("skip"));
  $("btn-recov-skip-all")?.addEventListener("click", () => sendRecoveryAction("skip_all"));
  $("btn-recov-import")?.addEventListener("click", () => {
    const fp = $("recov-file-path").value.trim();
    if (!fp) { $("recov-file-path").focus(); return; }
    sendRecoveryAction("import", { path: fp, allow_alt_hash: $("recov-alt-hash").checked });
  });
  $("btn-recov-browse")?.addEventListener("click", async () => {
    const exts = (lastFailedAsset && lastFailedAsset.accepted_exts) || [];
    const r = await fetch("/api/wizard/pick-file", { method: "POST", headers, body: JSON.stringify({ exts }) });
    const data = await r.json();
    if (data.path) $("recov-file-path").value = data.path;
  });

  let lastFailedAsset = null;

  async function pollProgress() {
    const r = await fetch("/api/wizard/progress", { headers: { "X-PDF2EPUB-Token": TOKEN } });
    const p = await r.json();
    $("prog-label").textContent = p.label || p.status;
    $("prog-pct").textContent = `${Math.round(p.pct || 0)}%`;
    $("prog-fill").style.width = `${p.pct || 0}%`;
    const logEl = $("wiz-log");
    logEl.textContent = (p.logs || []).join("\n");
    logEl.scrollTop = logEl.scrollHeight;
    if (p.status === "waiting_action" && p.failed_asset) {
      lastFailedAsset = p.failed_asset;
      const fa = p.failed_asset;
      $("recov-title").textContent = `Could not download: ${fa.label || fa.asset_id}`;
      const exts = (fa.accepted_exts || []).join(", ");
      const shaHint = fa.sha256 ? ` · SHA-256 ${fa.sha256.slice(0, 12)}…` : "";
      $("recov-meta").textContent = `${fa.mirror_count || 0} mirrors tried${exts ? " · " + exts : ""}${shaHint}`;
      $("recov-err").textContent = `${fa.error || ""} — Expected file: ${fa.filename || fa.asset_id}. You can retry, import a local file manually, or skip and finish later in Toolset & Models.`;
      $("wiz-recovery-card").classList.remove("hidden");
      return;
    }
    $("wiz-recovery-card").classList.add("hidden");
    if (p.status === "error") {
      $("wiz-error").classList.remove("hidden");
      $("wiz-error").textContent = p.error || "Unknown error occurred.";
      $("btn-back").disabled = false;
      return;
    }
    if (p.status === "done") {
      const skipped = p.skipped_assets || [];
      const skipTile = skipped.length
        ? `<div class="done-tile" style="grid-column:1 / -1;border-color:rgba(245,158,11,0.45);"><strong>Skipped Tools (${skipped.length})</strong><div class="muted small">You can download or import manually anytime in <em>Toolset &amp; Models</em>: ${esc(skipped.join(", "))}</div></div>`
        : "";
      $("done-details").innerHTML = `
        <div class="done-tile"><strong>Version Installed</strong><div class="muted small">v${esc(initData.version)}</div></div>
        <div class="done-tile"><strong>Selected Preset</strong><div class="muted small">${esc(selectedPreset)}</div></div>
        <div class="done-tile"><strong>Tools &amp; Progress Kept In</strong><div class="muted small" style="word-break:break-all;">${esc(initData.data_root)}</div></div>
        <div class="done-tile"><strong>Future Updates</strong><div class="muted small">Click <em>Setup &amp; Updates</em> inside the app to update in-place without losing tools or job history.</div></div>
        ${skipTile}`;
      showStep(4);
      return;
    }
    setTimeout(pollProgress, 450);
  }


  function setBranch(branch) {
    selectedBranch = branch;
    const isUpd = branch === "update";
    $("branch-update")?.classList.toggle("selected", isUpd);
    $("branch-fresh")?.classList.toggle("selected", !isUpd);
    const step2Pill = document.querySelector('.step[data-step="2"]');
    if (step2Pill) step2Pill.classList.toggle("skipped", isUpd);
    if (initData && initData.mode === "install") {
      $("wiz-mode").textContent = isUpd ? "Update" : "Installer";
      $("btn-next").textContent = isUpd ? `Update to v${initData.version} ->` : "Continue ->";
      $("btn-next").classList.toggle("accent", isUpd);
      $("btn-next").classList.toggle("primary", !isUpd);
    }
  }

  $("branch-update")?.addEventListener("click", () => setBranch("update"));
  $("branch-fresh")?.addEventListener("click", () => setBranch("fresh"));

  async function runWizardStart(action) {
    $("wiz-error").classList.add("hidden");
    showStep(3);
    await fetch("/api/wizard/start", {
      method: "POST",
      headers,
      body: JSON.stringify({
        action,
        install_dir: $("wiz-install-dir").value.trim(),
        preset: selectedPreset,
        groups: action === "update" ? [] : Array.from(selectedGroups),
        desktop_shortcut: $("chk-desktop").checked,
        start_menu_shortcut: $("chk-start-menu").checked,
        auto_check_updates: $("chk-auto-upd").checked,
      }),
    });
    pollProgress();
  }

  $("btn-next").addEventListener("click", () => {
    if (initData && initData.mode === "install" && selectedBranch === "update") {
      runWizardStart("update");
    } else {
      showStep(2);
    }
  });
  $("btn-back").addEventListener("click", () => showStep(Math.max(1, curStep === 3 ? (selectedBranch === "update" ? 1 : 2) : curStep - 1)));
  $("btn-install").addEventListener("click", () => runWizardStart("fresh"));
  $("btn-launch").addEventListener("click", async () => {
    await fetch("/api/wizard/launch", { method: "POST", headers, body: "{}" });
    if (initData && initData.mode === "modify") {
      window.location.href = "/";
    }
  });

  loadInit();
})();
