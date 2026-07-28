// ---------------------------------------------------------------------------
// WebRTC playback + client-side canvas overlay.
//
// Replaces the MJPEG path (server draws boxes into the frame, re-encodes a JPEG
// per client, pushes it over a websocket) with:
//    <video>  -- compressed video straight from MediaMTX over WebRTC
//    <canvas> -- boxes drawn here, from a small JSON geometry feed
//
// The per-client JPEG encode on the server and the matching decode in the
// browser both disappear; what crosses the wire for the overlay is a few
// hundred bytes of normalized coordinates.
//
// Falls back to MJPEG automatically when MediaMTX is not reachable, so the app
// still works on a machine where it was never installed. /api/stream_config
// decides which mode applies, per camera.
// ---------------------------------------------------------------------------

/**
 * Negotiate WHEP (WebRTC-HTTP Egress Protocol) against MediaMTX.
 * The exchange is a single POST: our SDP offer in, MediaMTX's SDP answer back.
 */
async function startWhep(videoEl, whepUrl) {
  const pc = new RTCPeerConnection({
    // A parking system is on the LAN, both ends on the same network, so there
    // is nothing for a STUN server to discover. Omitting it avoids a pointless
    // round trip to the internet (and works in an air-gapped install).
    iceServers: [],
  });

  // We only ever receive here; declaring recvonly up front keeps the offer
  // small and stops the browser asking for camera/mic permission.
  pc.addTransceiver("video", { direction: "recvonly" });
  pc.addTransceiver("audio", { direction: "recvonly" });

  const stream = new MediaStream();
  pc.ontrack = (ev) => {
    stream.addTrack(ev.track);
    videoEl.srcObject = stream;
  };

  const offer = await pc.createOffer();
  await pc.setLocalDescription(offer);

  // Wait for ICE gathering so the offer carries its candidates inline --
  // MediaMTX's WHEP endpoint expects a complete offer, not trickled candidates.
  await new Promise((resolve) => {
    if (pc.iceGatheringState === "complete") return resolve();
    const check = () => {
      if (pc.iceGatheringState === "complete") {
        pc.removeEventListener("icegatheringstatechange", check);
        resolve();
      }
    };
    pc.addEventListener("icegatheringstatechange", check);
    // Don't hang forever if a candidate source is slow or unreachable.
    setTimeout(resolve, 2000);
  });

  const res = await fetch(whepUrl, {
    method: "POST",
    headers: { "Content-Type": "application/sdp" },
    body: pc.localDescription.sdp,
  });
  if (!res.ok) {
    pc.close();
    throw new Error(`WHEP negotiation failed: ${res.status} ${res.statusText}`);
  }

  const answer = await res.text();
  await pc.setRemoteDescription({ type: "answer", sdp: answer });
  return pc;
}

/**
 * Draws the overlay JSON onto a canvas sized to the video's displayed box.
 * All incoming coordinates are 0-1, so this works at any element size without
 * knowing the camera resolution.
 */
class OverlayRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.data = null;
    // id -> currently DRAWN box, eased toward the last box the server sent.
    this.anim = new Map();
    this.lastDraw = 0;
  }

  update(data) {
    // Store the server's boxes as TARGETS. draw() eases the drawn box toward
    // them every animation frame.
    //
    // Assigning straight to this.data made every box jump: geometry arrives
    // only as fast as detection runs (often 1-4 FPS on CPU), so a moving
    // vehicle's box teleported several times its own width, sat still, then
    // teleported again. Easing turns those few updates into continuous motion
    // at the browser's own 60 FPS.
    this.data = data;

    const seen = new Set();
    for (const t of (data && data.tracks) || []) {
      seen.add(t.id);
      const cur = this.anim.get(t.id);
      if (!cur) {
        // First sighting: start ON the target, so a new vehicle does not slide
        // in from wherever the previous box happened to be.
        this.anim.set(t.id, { box: t.box.slice(), target: t.box.slice() });
      } else {
        cur.target = t.box.slice();
      }
    }
    // Forget vehicles that have left, so the map cannot grow without bound.
    for (const id of this.anim.keys()) {
      if (!seen.has(id)) this.anim.delete(id);
    }
  }

  /** Ease each drawn box toward its target. dt-based so the speed of the
   *  animation does not depend on the viewer's frame rate. */
  _animate(dt) {
    // Time constant: how quickly a box closes the gap to its target. 90ms
    // looks responsive without visibly lagging a fast vehicle.
    const k = 1 - Math.exp(-dt / 0.09);
    for (const s of this.anim.values()) {
      for (let i = 0; i < 4; i++) {
        const gap = s.target[i] - s.box[i];
        // Snap when very close, otherwise the box creeps forever and burns
        // paint time on sub-pixel movement.
        s.box[i] = Math.abs(gap) < 0.0005 ? s.target[i] : s.box[i] + gap * k;
      }
    }
  }

  /** The smoothed box for a track, falling back to the raw one. */
  _boxFor(t) {
    const s = this.anim.get(t.id);
    return s ? s.box : t.box;
  }

  resize() {
    const rect = this.canvas.getBoundingClientRect();
    // Match the backing store to the device pixel ratio, or lines render blurry
    // on a HiDPI screen.
    const dpr = window.devicePixelRatio || 1;
    const w = Math.round(rect.width * dpr);
    const h = Math.round(rect.height * dpr);
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
  }

  draw() {
    this.resize();
    const ctx = this.ctx;
    const W = this.canvas.width;
    const H = this.canvas.height;
    ctx.clearRect(0, 0, W, H);
    if (!this.data) return;

    // Advance the box animation on the browser's clock, independent of how
    // often the server manages to send new geometry.
    const now = performance.now();
    const dt = this.lastDraw ? Math.min((now - this.lastDraw) / 1000, 0.25) : 0;
    this.lastDraw = now;
    if (dt > 0) this._animate(dt);

    const d = this.data;
    const scale = (W / 1280) || 1;   // keep text/line weight sane at any size
    const fontPx = Math.max(10, Math.round(12 * scale));

    // --- Focus areas -------------------------------------------------------
    ctx.lineWidth = Math.max(1, 2 * scale);
    ctx.strokeStyle = "#00ff00";
    (d.masks || []).forEach((pts) => {
      if (!pts || pts.length < 3) return;
      ctx.beginPath();
      pts.forEach(([x, y], i) => (i ? ctx.lineTo(x * W, y * H) : ctx.moveTo(x * W, y * H)));
      ctx.closePath();
      ctx.stroke();
    });

    // --- Slots -------------------------------------------------------------
    (d.slots || []).forEach((slot) => {
      const pts = slot.points || [];
      if (pts.length < 3) return;
      ctx.strokeStyle = slot.occupied ? "#ff3b30" : "#00c853";
      ctx.lineWidth = Math.max(1, 2 * scale);
      ctx.beginPath();
      pts.forEach(([x, y], i) => (i ? ctx.lineTo(x * W, y * H) : ctx.moveTo(x * W, y * H)));
      ctx.closePath();
      ctx.stroke();

      ctx.fillStyle = slot.occupied ? "#ff3b30" : "#00c853";
      ctx.font = `${fontPx}px system-ui, sans-serif`;
      ctx.fillText(`${slot.id}: ${slot.occupied ? "OCCUPIED" : "FREE"}`,
                   pts[0][0] * W, pts[0][1] * H - 3);
    });

    // --- Counting line -----------------------------------------------------
    if (d.line) {
      ctx.strokeStyle = "#00ffff";
      ctx.lineWidth = Math.max(1, 2 * scale);
      ctx.beginPath();
      if (d.line.orientation === "horizontal") {
        const y = d.line.position * H;
        ctx.moveTo(0, y); ctx.lineTo(W, y);
      } else {
        const x = d.line.position * W;
        ctx.moveTo(x, 0); ctx.lineTo(x, H);
      }
      ctx.stroke();
    }

    // --- Tracks ------------------------------------------------------------
    ctx.font = `${fontPx}px system-ui, sans-serif`;
    (d.tracks || []).forEach((t) => {
      // Smoothed box, not the raw one -- see update()/_animate().
      const [x1, y1, x2, y2] = this._boxFor(t);
      const px = x1 * W, py = y1 * H;
      const pw = (x2 - x1) * W, ph = (y2 - y1) * H;

      // A parking violation overrides the per-type colour, matching what the
      // server-side overlay and the alert snapshot both do.
      const colour = t.flag ? "#ff0000" : (t.color || "#cccccc");
      ctx.strokeStyle = colour;
      // Thin, fixed-weight box (1px normal, 2px for a flagged violation) that
      // does NOT thicken as the canvas scales up. Coordinates are snapped to
      // the pixel grid with a 0.5 offset so a 1px stroke lands on one crisp
      // line instead of being smeared across two rows -- that smear is what
      // made the boxes look broken/faded at 1080p.
      ctx.lineWidth = t.flag ? 2 : 1;
      const rx = Math.round(px) + 0.5, ry = Math.round(py) + 0.5;
      ctx.strokeRect(rx, ry, Math.round(pw), Math.round(ph));

      const parts = [`ID ${t.id}`, t.type];
      if (t.pushed) parts.push("(pushed)");
      if (t.door_open) parts.push("[DOOR OPEN]");
      if (t.flag) parts.push(`[${t.flag}]`);
      const label = parts.join(" ");

      const tw = ctx.measureText(label).width;
      ctx.fillStyle = "rgba(0,0,0,0.75)";
      ctx.fillRect(px, Math.max(py - fontPx - 6, 0), tw + 8, fontPx + 6);
      ctx.fillStyle = colour;
      ctx.fillText(label, px + 4, Math.max(py - 5, fontPx));

      if (t.plate) {
        const pl = `PLATE: ${t.plate}`;
        const plw = ctx.measureText(pl).width;
        ctx.fillStyle = "rgba(0,0,0,0.75)";
        ctx.fillRect(px, py + ph + 2, plw + 8, fontPx + 6);
        ctx.fillStyle = "#00ffff";
        ctx.fillText(pl, px + 4, py + ph + fontPx + 4);
      }
    });
  }
}

/**
 * Wire up one camera tile. Chooses WebRTC or MJPEG based on /api/stream_config.
 *
 * @param {object} opts
 *   camId, videoEl (<video>), imgEl (<img> fallback), canvasEl, msgEl, dotEl
 */
async function connectCamera(opts) {
  const { camId, videoEl, imgEl, canvasEl, msgEl, dotEl, connLabelEl } = opts;

  const setStatus = (text, connected) => {
    if (connLabelEl) connLabelEl.textContent = text;
    if (dotEl) dotEl.classList.toggle("connected", !!connected);
    if (msgEl) {
      if (connected) {
        msgEl.classList.add("hidden");
      } else {
        msgEl.textContent = text;
        msgEl.classList.remove("hidden");
      }
    }
  };

  let cfg;
  try {
    const res = await fetch(`/api/stream_config/${camId}`);
    cfg = await res.json();
  } catch (e) {
    cfg = { mode: "mjpeg", stream_ws: `/ws/stream/${camId}` };
  }

  if (cfg.mode === "webrtc" && videoEl) {
    try {
      await startWhep(videoEl, cfg.whep_url);
      videoEl.style.display = "block";
      if (imgEl) imgEl.style.display = "none";
      setStatus("Live (WebRTC)", true);
      startOverlaySocket(camId, canvasEl);
      return "webrtc";
    } catch (e) {
      // A WebRTC failure must not leave a blank tile -- drop to MJPEG, which
      // needs nothing beyond the app itself.
      console.warn(`[${camId}] WebRTC failed, falling back to MJPEG:`, e);
    }
  }

  if (canvasEl) canvasEl.style.display = "none";
  if (videoEl) videoEl.style.display = "none";
  if (imgEl) imgEl.style.display = "block";
  connectMjpeg(camId, imgEl, msgEl, dotEl, connLabelEl);
  return "mjpeg";
}

function startOverlaySocket(camId, canvasEl) {
  if (!canvasEl) return;
  const renderer = new OverlayRenderer(canvasEl);
  canvasEl.style.display = "block";

  // Render on the browser's own frame clock rather than on message arrival, so
  // the boxes stay smooth even though geometry arrives at OVERLAY_PUSH_FPS.
  let running = true;
  const tick = () => {
    if (!running) return;
    renderer.draw();
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);

  const connect = () => {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/overlay/${camId}`);
    ws.onmessage = (ev) => {
      try { renderer.update(JSON.parse(ev.data)); } catch (e) {}
    };
    ws.onclose = () => setTimeout(connect, 2000);
    ws.onerror = () => ws.close();
  };
  connect();

  return () => { running = false; };
}

/** Original server-rendered MJPEG path, kept as the fallback. */
function connectMjpeg(camId, imgEl, msgEl, dotEl, connLabelEl) {
  if (!imgEl) return;
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/stream/${camId}`);
  ws.binaryType = "blob";
  let lastUrl = null;

  ws.onopen = () => {
    if (dotEl) dotEl.classList.add("connected");
    if (connLabelEl) connLabelEl.textContent = "Live";
  };
  ws.onmessage = (ev) => {
    if (msgEl) msgEl.classList.add("hidden");
    const url = URL.createObjectURL(ev.data);
    imgEl.src = url;
    if (lastUrl) URL.revokeObjectURL(lastUrl);
    lastUrl = url;
  };
  ws.onclose = () => {
    if (dotEl) dotEl.classList.remove("connected");
    if (connLabelEl) connLabelEl.textContent = "Reconnecting";
    if (msgEl) { msgEl.textContent = "Reconnecting…"; msgEl.classList.remove("hidden"); }
    setTimeout(() => connectMjpeg(camId, imgEl, msgEl, dotEl, connLabelEl), 1500);
  };
  ws.onerror = () => ws.close();
}

window.ParkingStream = { connectCamera, startWhep, OverlayRenderer };
