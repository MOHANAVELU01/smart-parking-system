// ---------------------------------------------------------------------------
// Single-camera live view + interactive counting-line editor.
//
// Line editor behavior (per spec):
//   - Clicking the line opens a popup: Horizontal / Vertical.
//   - Once an orientation is set, the line can only be dragged along the
//     axis that matches its role as a gate across the driveway:
//       horizontal line -> drag up/down only (its Y position is what matters)
//       vertical line   -> drag left/right only (its X position is what matters)
//   - Dragging doesn't save immediately; a confirmation bar appears with
//     Save/Cancel so an accidental drag doesn't silently change live counting.
// ---------------------------------------------------------------------------

const camId = window.CAM_ID;
const videoEl = document.getElementById("cam-video");
const canvasEl = document.getElementById("line-canvas");
const ctx = canvasEl.getContext("2d");

let lineConfig = { orientation: "horizontal", position: 0.5 }; // last SAVED config from server
let draftPosition = null;   // uncommitted drag position, or null if no pending change

function resizeCanvas() {
  canvasEl.width = videoEl.clientWidth;
  canvasEl.height = videoEl.clientHeight;
  drawLine();
}

function currentPosition() {
  return draftPosition !== null ? draftPosition : lineConfig.position;
}

function drawLine() {
  ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
  const pos = currentPosition();
  const isDraft = draftPosition !== null;

  ctx.strokeStyle = isDraft ? "#d97706" : "#facc15";
  ctx.lineWidth = 3;
  ctx.beginPath();
  if (lineConfig.orientation === "horizontal") {
    const y = pos * canvasEl.height;
    ctx.moveTo(0, y);
    ctx.lineTo(canvasEl.width, y);
  } else {
    const x = pos * canvasEl.width;
    ctx.moveTo(x, 0);
    ctx.lineTo(x, canvasEl.height);
  }
  ctx.stroke();
}

async function loadLineConfig() {
  const res = await fetch(`/api/lines/${camId}`);
  if (res.status === 401) { window.location.href = "/login"; return; }
  lineConfig = await res.json();
  drawLine();
}

videoEl.onload = resizeCanvas;
window.addEventListener("resize", resizeCanvas);

// ---------------------------------------------------------------------------
// Interactive line editing (drag-to-move, click-for-orientation-popup,
// save/cancel bar) is enabled for all users.
// ---------------------------------------------------------------------------
const popupEl = document.getElementById("line-popup");
const saveBarEl = document.getElementById("save-line-bar");
const saveDetailEl = document.getElementById("save-line-detail");
const saveBtnEl = document.getElementById("save-line-btn");
const cancelBtnEl = document.getElementById("cancel-line-btn");

if (popupEl && saveBarEl) {

  let isDragging = false;
  let popupOpen = false;
  const LINE_HIT_TOLERANCE_PX = 10;

  function isNearLine(x, y) {
    const pos = currentPosition();
    if (lineConfig.orientation === "horizontal") {
      return Math.abs(y - pos * canvasEl.height) <= LINE_HIT_TOLERANCE_PX;
    } else {
      return Math.abs(x - pos * canvasEl.width) <= LINE_HIT_TOLERANCE_PX;
    }
  }

  function showPopup(clientX, clientY) {
    const wrapRect = document.getElementById("video-wrap").getBoundingClientRect();
    popupEl.style.left = `${clientX - wrapRect.left}px`;
    popupEl.style.top = `${clientY - wrapRect.top}px`;
    popupEl.style.display = "block";
    popupOpen = true;
  }

  function hidePopup() {
    popupEl.style.display = "none";
    popupOpen = false;
  }

  canvasEl.addEventListener("click", (e) => {
    if (isDragging) return; // a drag-release also fires a click in some browsers; ignore it
    const rect = canvasEl.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    if (isNearLine(x, y)) {
      showPopup(e.clientX, e.clientY);
    } else {
      hidePopup();
    }
  });

  popupEl.querySelectorAll("button").forEach(btn => {
    btn.addEventListener("click", () => {
      const orientation = btn.dataset.orientation;
      if (orientation !== lineConfig.orientation) {
        // Changing orientation resets to the middle of the new axis — a
        // horizontal position doesn't mean anything as a vertical position.
        draftPosition = 0.5;
        lineConfig.orientation = orientation;
        showSaveBar();
        drawLine();
      }
      hidePopup();
    });
  });

  document.addEventListener("click", (e) => {
    if (popupOpen && !popupEl.contains(e.target) && e.target !== canvasEl) {
      hidePopup();
    }
  });

  // --- Axis-locked dragging ---
  canvasEl.addEventListener("mousedown", (e) => {
    const rect = canvasEl.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    if (isNearLine(x, y)) {
      isDragging = true;
      canvasEl.style.cursor = lineConfig.orientation === "horizontal" ? "ns-resize" : "ew-resize";
    }
  });

  window.addEventListener("mousemove", (e) => {
    if (!isDragging) return;
    const rect = canvasEl.getBoundingClientRect();
    let newPos;
    if (lineConfig.orientation === "horizontal") {
      const y = e.clientY - rect.top;
      newPos = Math.max(0, Math.min(1, y / canvasEl.height));
    } else {
      const x = e.clientX - rect.left;
      newPos = Math.max(0, Math.min(1, x / canvasEl.width));
    }
    draftPosition = newPos;
    drawLine();
    showSaveBar();
  });

  window.addEventListener("mouseup", () => {
    if (isDragging) {
      isDragging = false;
      canvasEl.style.cursor = "default";
    }
  });

  function showSaveBar() {
    saveBarEl.style.display = "flex";
    const pct = Math.round(currentPosition() * 100);
    saveDetailEl.textContent = `${lineConfig.orientation}, ${pct}% ${lineConfig.orientation === "horizontal" ? "from top" : "from left"}`;
  }

  saveBtnEl.addEventListener("click", async () => {
    const newPosition = currentPosition();
    await fetch(`/api/lines/${camId}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ orientation: lineConfig.orientation, position: newPosition }),
    });
    lineConfig.position = newPosition;
    draftPosition = null;
    saveBarEl.style.display = "none";
    drawLine();
  });

  cancelBtnEl.addEventListener("click", async () => {
    draftPosition = null;
    saveBarEl.style.display = "none";
    await loadLineConfig(); // revert orientation too, in case it was changed
    drawLine();
  });
}

// ---------------------------------------------------------------------------
// Fullscreen-on-hover (this page has its own script file and does not load
// app.js, so the toggle logic lives here too rather than being silently
// missing on this page).
// ---------------------------------------------------------------------------
const fullscreenBtn = document.querySelector('.fullscreen-btn[data-target="video-wrap"]');
const videoWrapEl = document.getElementById("video-wrap");

if (fullscreenBtn && videoWrapEl) {
  fullscreenBtn.addEventListener("click", (e) => {
    e.stopPropagation(); // don't let this click also trigger the line-popup-close handler below
    videoWrapEl.classList.toggle("is-fullscreen");
    document.body.classList.toggle("fullscreen-lock", videoWrapEl.classList.contains("is-fullscreen"));
    // The video element's displayed size changes immediately on entering/
    // exiting fullscreen, so the line-position canvas (which is sized to
    // match it) needs to be resized right away too, not just on the next
    // window resize event.
    resizeCanvas();
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && videoWrapEl.classList.contains("is-fullscreen")) {
      videoWrapEl.classList.remove("is-fullscreen");
      document.body.classList.remove("fullscreen-lock");
      resizeCanvas();
    }
  });
}

// ---------------------------------------------------------------------------
// Live video stream
//
// Delegates to webrtc_view.js, which picks WebRTC (video + overlay canvas) or
// MJPEG (server-rendered <img>) based on /api/stream_config. #line-canvas is
// untouched by either path -- it is the interactive counting-line editor and
// must stay on top and clickable in both modes.
// ---------------------------------------------------------------------------
function connectStream() {
  if (!window.ParkingStream) {
    console.error("webrtc_view.js did not load; live view unavailable");
    return;
  }
  window.ParkingStream.connectCamera({
    camId,
    videoEl: document.getElementById("cam-rtc"),
    canvasEl: document.getElementById("overlay-canvas"),
    imgEl: videoEl,
    msgEl: null,
    dotEl: null,
    connLabelEl: null,
  }).then(() => resizeCanvas());

  // The line editor sizes itself against the displayed media box, which only
  // settles once the first frame arrives.
  window.addEventListener("resize", resizeCanvas);
  const rtc = document.getElementById("cam-rtc");
  if (rtc) rtc.addEventListener("loadedmetadata", resizeCanvas);
  videoEl.addEventListener("load", resizeCanvas);
}

// ---------------------------------------------------------------------------
// Per-camera stats polling
// ---------------------------------------------------------------------------
async function refreshCamStats() {
  try {
    const res = await fetch("/api/stats");
    if (res.status === 401) { window.location.href = "/login"; return; }
    const data = await res.json();
    const cam = data.per_camera.find(c => c.cam_id === camId);
    if (!cam) return;
    document.getElementById("cam-inside").textContent = cam.vehicles_inside;
    document.getElementById("cam-entry").textContent = cam.entry_count;
    document.getElementById("cam-exit").textContent = cam.exit_count;
    document.getElementById("cam-latency").textContent = `${cam.inference_ms} ms`;
  } catch (e) {
    // retry next interval
  }
}

loadLineConfig();
connectStream();
refreshCamStats();
setInterval(refreshCamStats, 2000);