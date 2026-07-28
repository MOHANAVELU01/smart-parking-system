// ---------------------------------------------------------------------------
// Live video streams
//
// Delegates to webrtc_view.js, which picks WebRTC (video + canvas overlay) or
// MJPEG (server-rendered <img>) per camera based on /api/stream_config.
// ---------------------------------------------------------------------------
function connectCameraStream(camId) {
  const imgEl = document.getElementById(`video-${camId}`);
  if (!imgEl) return;

  const sidebarDotEl = document.getElementById(`sidebar-dot-${camId}`);
  const dotEl = document.getElementById(`dot-${camId}`);

  window.ParkingStream.connectCamera({
    camId,
    videoEl: document.getElementById(`rtc-${camId}`),
    canvasEl: document.getElementById(`canvas-${camId}`),
    imgEl,
    msgEl: document.getElementById(`msg-${camId}`),
    dotEl,
    connLabelEl: document.getElementById(`connlabel-${camId}`),
  }).then(() => {
    // The sidebar dot mirrors the tile's connection dot.
    if (sidebarDotEl && dotEl) {
      const sync = () => {
        const live = dotEl.classList.contains("connected");
        sidebarDotEl.classList.toggle("connected", live);
        sidebarDotEl.classList.toggle("disconnected", !live);
      };
      sync();
      setInterval(sync, 2000);
    }
  });
}

if (window.CAMERAS && window.ParkingStream) {
  window.CAMERAS.forEach(connectCameraStream);
}

// ---------------------------------------------------------------------------
// Stats polling (dashboard page only)
// ---------------------------------------------------------------------------
async function refreshStats() {
  const insideEl = document.getElementById("stat-inside");
  if (!insideEl) return;

  try {
    const res = await fetch("/api/stats");
    if (res.status === 401) { window.location.href = "/login"; return; }
    const data = await res.json();

    document.getElementById("stat-inside").textContent = data.vehicles_inside;
    document.getElementById("stat-entry").textContent = data.total_entry;
    document.getElementById("stat-exit").textContent = data.total_exit;
    document.getElementById("stat-free").textContent = data.slots.free;
    document.getElementById("stat-occupied").textContent = data.slots.occupied;

    data.per_camera.forEach(cam => {
      const el = document.getElementById(`mini-${cam.cam_id}`);
      if (!el) return;
      el.innerHTML = `
        <span>In <b>${cam.entry_count}</b></span>
        <span>Out <b>${cam.exit_count}</b></span>
        <span>Slots <b>${cam.slots_occupied}/${cam.slots_total}</b></span>
      `;
    });

    document.querySelectorAll(".type-pill").forEach(pill => {
      // A pill reports either a fine-grained type or a wheel-count group.
      const count = pill.dataset.group
        ? (data.group_counts || {})[pill.dataset.group] || 0
        : data.type_counts[pill.dataset.type] || 0;
      pill.querySelector("b").textContent = count;
    });
  } catch (e) {
    // network hiccup
  }
}

if (document.getElementById("stat-inside")) {
  refreshStats();
  setInterval(refreshStats, 2000);
}

// ---------------------------------------------------------------------------
// Recent activity feed
// ---------------------------------------------------------------------------
async function refreshActivity() {
  const listEl = document.getElementById("activity-list");
  if (!listEl) return;

  try {
    const res = await fetch("/api/events");
    if (res.status === 401) { window.location.href = "/login"; return; }
    const events = await res.json();

    if (!events.length) {
      listEl.innerHTML = `<div class="empty-state">No activity yet — entries and exits will appear here.</div>`;
      return;
    }

    listEl.innerHTML = `
      <table class="data-table">
        <thead><tr><th>Type</th><th>Vehicle</th><th>Camera</th><th>Track ID</th><th>Time</th></tr></thead>
        <tbody>
          ${events.map(ev => {
            const time = new Date(ev.timestamp * 1000).toLocaleTimeString();
            return `
              <tr>
                <td><span class="badge ${ev.event_type}">${ev.event_type}</span></td>
                <td>${ev.vehicle_type || "Unknown"}</td>
                <td>${ev.cam_id}</td>
                <td>${ev.track_id}</td>
                <td>${time}</td>
              </tr>
            `;
          }).join("")}
        </tbody>
      </table>
    `;
  } catch (e) {}
}

if (document.getElementById("activity-list")) {
  refreshActivity();
  setInterval(refreshActivity, 3000);
}

// ---------------------------------------------------------------------------
// Fullscreen
// ---------------------------------------------------------------------------
function toggleFullscreen(wrapId) {
  const wrap = document.getElementById(wrapId);
  if (!wrap) return;

  const isFullscreen = wrap.classList.contains("is-fullscreen");
  if (isFullscreen) {
    wrap.classList.remove("is-fullscreen");
    document.body.classList.remove("fullscreen-lock");
  } else {
    document.querySelectorAll(".cam-video-wrap.is-fullscreen").forEach(el => {
      el.classList.remove("is-fullscreen");
    });
    wrap.classList.add("is-fullscreen");
    document.body.classList.add("fullscreen-lock");
  }
}

document.querySelectorAll(".fullscreen-btn").forEach(btn => {
  btn.addEventListener("click", (e) => {
    e.stopPropagation();
    toggleFullscreen(btn.dataset.target);
  });
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    document.querySelectorAll(".cam-video-wrap.is-fullscreen").forEach(el => {
      el.classList.remove("is-fullscreen");
    });
    document.body.classList.remove("fullscreen-lock");
  }
});


// ---------------------------------------------------------------------------
// Camera Management Modal
// ---------------------------------------------------------------------------
function setupCameraModal() {
  const overlay = document.getElementById("add-camera-overlay");
  const openBtns = [
    document.getElementById("add-camera-btn"),
    document.getElementById("add-camera-btn-fallback"),
  ].filter(Boolean);
  
  if (!overlay) return;

  const closeBtn = document.getElementById("add-camera-close");
  const cancelBtn = document.getElementById("add-camera-cancel");
  const saveBtn = document.getElementById("add-camera-save");
  const nameInput = document.getElementById("add-camera-name");
  const urlInput = document.getElementById("add-camera-url");
  const errorEl = document.getElementById("add-camera-error");
  const titleEl = document.querySelector(".modal-head h3");
  
  let currentEditId = null;

  function openModal(editId=null, editName="", editUrl="") {
    currentEditId = editId;
    titleEl.textContent = editId ? "Edit Camera" : "Add Camera";
    nameInput.value = editName;
    urlInput.value = editUrl;
    errorEl.classList.remove("visible");
    errorEl.textContent = "";
    overlay.classList.add("open");
    nameInput.focus();
  }

  function closeModal() {
    overlay.classList.remove("open");
    currentEditId = null;
  }

  openBtns.forEach(btn => btn.addEventListener("click", () => openModal()));
  closeBtn && closeBtn.addEventListener("click", closeModal);
  cancelBtn && cancelBtn.addEventListener("click", closeModal);
  
  // Wire up Edit buttons on existing cards
  document.querySelectorAll(".btn-edit-camera").forEach(btn => {
    btn.addEventListener("click", () => {
      openModal(btn.dataset.camId, btn.dataset.camName, btn.dataset.camUrl);
    });
  });

  async function saveCamera() {
    const name = nameInput.value.trim();
    const url = urlInput.value.trim();

    if (!name || !url) {
      errorEl.textContent = "Both camera name and camera URL are required.";
      errorEl.classList.add("visible");
      return;
    }

    saveBtn.disabled = true;
    saveBtn.textContent = "Saving…";
    
    try {
      const method = currentEditId ? "PUT" : "POST";
      const endpoint = currentEditId ? `/api/cameras/${currentEditId}` : "/api/cameras";
      
      const res = await fetch(endpoint, {
        method: method,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, url, enabled: true }),
      });
      const data = await res.json();
      if (!res.ok) {
        errorEl.textContent = data.error || "Could not save camera.";
        errorEl.classList.add("visible");
        return;
      }
      window.location.reload();
    } catch (e) {
      errorEl.textContent = "Network error — please try again.";
      errorEl.classList.add("visible");
    } finally {
      saveBtn.disabled = false;
      saveBtn.textContent = "Save";
    }
  }

  saveBtn && saveBtn.addEventListener("click", saveCamera);
}
setupCameraModal();

document.querySelectorAll(".btn-remove-camera").forEach(btn => {
  btn.addEventListener("click", async () => {
    const camId = btn.dataset.camId;
    const camName = btn.dataset.camName || camId;
    const confirmed = confirm(`Remove "${camName}" completely?`);
    if (!confirmed) return;

    btn.disabled = true;
    btn.textContent = "Removing…";

    try {
      const res = await fetch(`/api/cameras/${camId}`, { method: "DELETE" });
      if (!res.ok) {
        alert("Could not remove camera.");
        btn.disabled = false;
        btn.textContent = "Remove";
        return;
      }
      window.location.reload();
    } catch (e) {
      alert("Network error.");
      btn.disabled = false;
    }
  });
});