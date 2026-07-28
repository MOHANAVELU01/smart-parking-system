// ---------------------------------------------------------------------------
// Notifications: bell dropdown, real-time websocket, and top-right toasts.
//
// Loaded from _sidebar.html rather than app.js so it runs on EVERY admin page.
// Previously this lived in app.js, which only dashboard.html loads -- a
// blacklist request arriving while the admin sat on /blacklist or /alerts
// produced no popup at all.
//
// The bell dropdown self-guards on #bell-icon-wrapper (only the dashboard
// renders one); the socket and toasts run regardless.
// ---------------------------------------------------------------------------
function setupNotifications() {
  // The bell markup lives in dashboard.html's page-header, which renders AFTER
  // the sidebar that loads this file -- and most pages have no bell at all.
  // So every bell reference below is optional, and the websocket/toast half
  // must not be gated on it: a request arriving while the admin is on
  // /blacklist has to pop regardless.
  const bellWrapper = document.getElementById("bell-icon-wrapper");
  const bellBtn = document.querySelector(".bell-icon-btn");
  const dropdown = document.getElementById("notification-dropdown");
  const badge = document.getElementById("notification-badge");
  const notifList = document.getElementById("notification-list");
  const hasBell = !!(bellWrapper && bellBtn && dropdown && notifList);

  let dropdownOpen = false;

  if (hasBell) {
    bellBtn.addEventListener("click", () => {
      dropdownOpen = !dropdownOpen;
      dropdown.classList.toggle("open", dropdownOpen);
      if (dropdownOpen) loadNotifications();
    });

    document.addEventListener("click", (e) => {
      if (dropdownOpen && !bellWrapper.contains(e.target)) {
        dropdown.classList.remove("open");
        dropdownOpen = false;
      }
    });
  }

  async function loadNotifications() {
    if (!hasBell) return;
    try {
      const res = await fetch("/api/notifications");
      const notifs = await res.json();

      const unreadCount = notifs.filter(n => !n.is_read).length;
      updateBadge(unreadCount);

      if (!notifs.length) {
        notifList.innerHTML = `<div class="empty-state">No new notifications</div>`;
        return;
      }

      notifList.innerHTML = notifs.map(n => {
        const time = new Date(n.timestamp * 1000).toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'});
        const isDoorOpen = n.type === 'door_open';
        const isCameraAlert = ['door_open','bike_fallen','irregular_parking'].includes(n.type);
        const isBlacklistReq = n.type === 'blacklist_request' && n.link && n.link.startsWith('request_id:');

        const iconMap = {
          door_open: '🚗',
          bike_fallen: '🏍',
          irregular_parking: '⚠️',
          blacklist_request: '🔴',
          blacklist: '🔴',
          default: '🔔'
        };
        const icon = iconMap[n.type] || iconMap.default;
        const rowBg = isDoorOpen ? 'background:#fffbeb;border-left:3px solid #f59e0b;' : '';

        return `
          <div class="notification-item ${n.is_read ? '' : 'unread'}" data-id="${n.id}" data-link="${(!isBlacklistReq && n.link) ? n.link : ''}" style="${rowBg}">
            <div style="flex:1;">
              <div style="font-size:13px; font-weight:500; margin-bottom:2px;">${icon} ${n.message}</div>
              <div style="font-size:11px; color:var(--text-faint);">${time} &nbsp;&bull;&nbsp; ${n.type.replace(/_/g,' ').toUpperCase()}</div>
              ${isCameraAlert && n.link && n.link.startsWith('/camera/') ?
                `<a href="${n.link}" style="display:inline-block;margin-top:6px;padding:3px 10px;background:#0284c7;color:#fff;border-radius:5px;font-size:11px;font-weight:700;text-decoration:none;" onclick="event.stopPropagation()">
                  📷 View Camera
                </a>` : ''}
              ${isBlacklistReq ?
                `<div style="margin-top: 5px;">
                  <button class="btn-sm" style="background:var(--success);border:none;color:white;margin-right:5px;padding:4px 8px;" onclick="handleBlacklistRequest(${n.link.split(':')[1]}, 'accept', event)">Accept</button>
                  <button class="btn-sm" style="background:var(--danger);border:none;color:white;padding:4px 8px;" onclick="handleBlacklistRequest(${n.link.split(':')[1]}, 'reject', event)">Reject</button>
                 </div>` : ''}
            </div>
          </div>
        `;
      }).join('');
      
      // Add click handlers
      notifList.querySelectorAll('.notification-item').forEach(item => {
        item.addEventListener('click', async () => {
          const id = item.dataset.id;
          const link = item.dataset.link;
          if (item.classList.contains('unread')) {
            await fetch(`/api/notifications/${id}/read`, {method: 'POST'});
          }
          if (link) window.location.href = link;
        });
      });
    } catch (e) {
      console.error("Failed to load notifications", e);
    }
  }

  // Define globally so inline onclick handlers in the notification HTML can reach it
  window.handleBlacklistRequest = async function(reqId, action, event) {
    event.stopPropagation(); // prevent clicking the notification row
    try {
      const res = await fetch(`/api/blacklist/request/${reqId}/${action}`, {
        method: 'POST'
      });
      const data = await res.json();
      if (res.ok) {
        // Find and mark this notification as read to clear it
        const row = event.target.closest('.notification-item');
        if (row && row.dataset.id) {
          await fetch(`/api/notifications/${row.dataset.id}/read`, {method: 'POST'});
        }
        loadNotifications();
        if (window.location.pathname === '/blacklist') {
          window.location.reload();
        } else {
          alert(`Request ${action}ed successfully.`);
        }
      } else {
        alert(data.error || "Action failed");
      }
    } catch (e) {
      alert("Network error.");
    }
  };

  function updateBadge(count) {
    if (!badge) return;   // pages without a bell still run the socket
    if (count > 0) {
      badge.textContent = count > 99 ? '99+' : count;
      badge.style.display = 'flex';
    } else {
      badge.style.display = 'none';
    }
  }

  const markAllBtn = document.getElementById("mark-all-read");
  if (markAllBtn) {
    markAllBtn.addEventListener("click", async () => {
      const unread = Array.from(notifList.querySelectorAll('.notification-item.unread'));
      for (const item of unread) {
        await fetch(`/api/notifications/${item.dataset.id}/read`, {method: 'POST'});
        item.classList.remove('unread');
      }
      updateBadge(0);
    });
  }

  // --- Real-time toasts -----------------------------------------------------
  // Deduped by notification id rather than by a time window: the socket
  // reconnects on any network blip and re-delivers, and an id-based guard is
  // the only thing that reliably stops the same request popping twice.
  const toastedIds = new Set();
  let toastPrimed = false;

  // Prime from an explicit fetch at load, NOT from the first socket message.
  // Priming on the first message would swallow the very first real event --
  // exactly the one the admin most needs to see.
  function primeToasts() {
    return fetch("/api/notifications")
      .then(r => r.json())
      .then(notifs => {
        const unread = notifs.filter(n => !n.is_read);
        unread.forEach(n => toastedIds.add(n.id));
        updateBadge(unread.length);
        toastPrimed = true;
      })
      .catch(() => { toastPrimed = true; });
  }

  function pollAndToast() {
    if (!toastPrimed) return;   // still priming; the next ping will catch up
    fetch("/api/notifications").then(r => r.json()).then(notifs => {
      const unread = notifs.filter(n => !n.is_read);
      updateBadge(unread.length);
      // Oldest first, so multiple arrivals stack in the order they happened.
      unread.slice().reverse().forEach(n => {
        if (toastedIds.has(n.id)) return;
        toastedIds.add(n.id);
        // A blacklisted vehicle is a security event, not a routine notice:
        // it gets a large centre-screen alert that must be dismissed, on top
        // of the normal corner toast, so it cannot be missed.
        if (n.type === "blacklist") {
          showCenterAlert(n);
        } else {
          showToast(n);
        }
      });
    }).catch(() => {});
  }

  function connectSocket() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/notifications`);
    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data);
        if (msg.type !== "notification_update") return;
        if (dropdownOpen) loadNotifications();
        pollAndToast();
      } catch (e) {}
    };
    // The server drops this socket on restart; without reconnecting, the admin
    // silently stops receiving popups until they reload the page.
    ws.onclose = () => setTimeout(connectSocket, 3000);
    ws.onerror = () => ws.close();
  }

  // Let the toast's accept/reject buttons refresh the bell without a reload.
  window.__reloadNotifications = loadNotifications;

  primeToasts().then(() => {
    connectSocket();
    loadNotifications();
  });
}

// The sidebar loads this file before the dashboard's bell markup exists, so
// initialisation has to wait for the parsed document.
if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", setupNotifications);
} else {
  setupNotifications();
}

function escapeHtml(s) {
  const d = document.createElement("div");
  d.textContent = s == null ? "" : String(s);
  return d.innerHTML;
}

function dismissToast(toast) {
  if (!toast || toast.dataset.closing === "1") return;
  toast.dataset.closing = "1";
  toast.style.opacity = "0";
  toast.style.transform = "translateX(12px)";
  setTimeout(() => toast.remove(), 250);
}

function playAlertSound() {
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "sawtooth";
    osc.frequency.setValueAtTime(880, ctx.currentTime);
    osc.frequency.exponentialRampToValueAtTime(440, ctx.currentTime + 0.3);
    gain.gain.setValueAtTime(0.3, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.01, ctx.currentTime + 0.3);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + 0.3);
  } catch (e) {}
}

/**
 * Large centre-screen alert for a blacklisted vehicle. Deliberately modal and
 * attention-grabbing (dark backdrop, red banner, pulse) because it is a
 * security event the operator must acknowledge, unlike the routine corner
 * toasts. Auto-dismisses after a while so an unattended dashboard does not stay
 * blocked forever, but stays long enough to be seen.
 */
function showCenterAlert(notif) {
  playAlertSound();

  // Only one at a time: if several blacklisted vehicles arrive together, reuse
  // the open alert and just refresh its text rather than stacking modals.
  let backdrop = document.getElementById("blacklist-center-alert");
  if (backdrop) {
    const body = backdrop.querySelector(".bl-alert-msg");
    if (body) body.textContent = notif.message;
    return;
  }

  backdrop = document.createElement("div");
  backdrop.id = "blacklist-center-alert";
  backdrop.style.cssText =
    "position:fixed;inset:0;z-index:100000;display:flex;align-items:center;" +
    "justify-content:center;background:rgba(0,0,0,.65);" +
    "animation:blFade .2s ease;";

  const link = (notif.link && notif.link.startsWith("/")) ? notif.link : null;
  const snapshotUrl = notif.snapshot ? `/media/snapshots/${notif.snapshot}` : null;

  const card = document.createElement("div");
  card.style.cssText =
    "width:min(92vw,480px);background:#fff;border-radius:14px;overflow:hidden;" +
    "box-shadow:0 24px 60px -12px rgba(0,0,0,.6);text-align:center;";
  card.innerHTML = `
    <div style="background:#dc2626;color:#fff;padding:18px 20px;
                animation:blPulse 1s ease-in-out infinite;">
      <div style="font-size:32px;line-height:1;">🚨</div>
      <div style="font-weight:800;font-size:16px;letter-spacing:.04em;
                  text-transform:uppercase;margin-top:6px;">Blacklisted Vehicle Detected</div>
    </div>
    <div style="padding:20px;">
      ${snapshotUrl ? `<img src="${snapshotUrl}" alt="Blacklisted Vehicle" style="width:100%;max-height:220px;object-fit:cover;border-radius:8px;margin-bottom:12px;border:1px solid #e2e8f0;">` : ""}
      <div class="bl-alert-msg" style="color:#0f172a;font-size:14px;
           line-height:1.5;word-break:break-word;font-weight:500;">${escapeHtml(notif.message)}</div>
      <div style="display:flex;gap:10px;justify-content:center;margin-top:18px;">
        ${link ? `<a href="${link}" class="bl-alert-view"
              style="padding:9px 18px;border-radius:8px;background:#dc2626;color:#fff;
                     text-decoration:none;font-weight:600;font-size:13px;">View camera</a>` : ""}
        <button class="bl-alert-close"
              style="padding:9px 18px;border-radius:8px;border:1px solid #cbd5e1;
                     background:#fff;color:#334155;font-weight:600;font-size:13px;
                     cursor:pointer;">Dismiss</button>
      </div>
    </div>`;

  backdrop.appendChild(card);
  document.body.appendChild(backdrop);

  if (!document.getElementById("bl-alert-keyframes")) {
    const st = document.createElement("style");
    st.id = "bl-alert-keyframes";
    st.textContent =
      "@keyframes blFade{from{opacity:0}to{opacity:1}}" +
      "@keyframes blPulse{0%,100%{filter:brightness(1)}50%{filter:brightness(1.18)}}";
    document.head.appendChild(st);
  }

  const close = () => { try { backdrop.remove(); } catch (e) {} };
  card.querySelector(".bl-alert-close").addEventListener("click", close);
  backdrop.addEventListener("click", (e) => { if (e.target === backdrop) close(); });
  setTimeout(close, 25000);
}

/**
 * Small top-right toast. Blacklist requests get inline ✓ / ✗ controls so the
 * admin can action them without leaving the page; everything else gets a link.
 * Takes the whole notification object because the request id lives in `link`
 * as "request_id:<n>".
 */
function showToast(notif) {
  let container = document.getElementById("toast-container");
  if (!container) {
    container = document.createElement("div");
    container.id = "toast-container";
    container.style.cssText =
      "position:fixed;top:16px;right:16px;z-index:9999;display:flex;" +
      "flex-direction:column;gap:8px;max-width:calc(100vw - 32px);";
    document.body.appendChild(container);
  }

  const isRequest = notif.type === "blacklist_request" &&
                    notif.link && notif.link.startsWith("request_id:");
  const reqId = isRequest ? notif.link.split(":")[1] : null;

  const accent = isRequest ? "#dc2626" : "var(--primary)";
  const toast = document.createElement("div");
  toast.style.cssText =
    "background:#fff;color:#0f172a;padding:10px 12px;border-radius:8px;" +
    "box-shadow:0 8px 20px -6px rgba(0,0,0,.25);border-left:3px solid " + accent + ";" +
    "width:300px;font-size:13px;line-height:1.35;display:flex;gap:10px;" +
    "align-items:flex-start;opacity:0;transform:translateX(12px);" +
    "transition:opacity .25s ease,transform .25s ease;";

  const title = isRequest ? "Blacklist request" : "Notification";
  const controls = isRequest
    ? `<div style="display:flex;gap:6px;flex-shrink:0;">
         <button class="toast-accept" title="Approve — add to blacklist" aria-label="Approve"
           style="width:26px;height:26px;border:none;border-radius:6px;cursor:pointer;
                  background:#16a34a;color:#fff;font-size:14px;line-height:1;">&#10003;</button>
         <button class="toast-reject" title="Reject — do not blacklist" aria-label="Reject"
           style="width:26px;height:26px;border:none;border-radius:6px;cursor:pointer;
                  background:#dc2626;color:#fff;font-size:14px;line-height:1;">&#10007;</button>
       </div>`
    : `<button class="toast-close" aria-label="Dismiss"
         style="border:none;background:none;cursor:pointer;color:#94a3b8;
                font-size:16px;line-height:1;flex-shrink:0;">&times;</button>`;

  toast.innerHTML = `
    <div style="flex:1;min-width:0;">
      <div style="font-weight:700;color:${accent};font-size:11px;
                  text-transform:uppercase;letter-spacing:.03em;margin-bottom:2px;">${title}</div>
      <div style="color:#334155;word-break:break-word;">${escapeHtml(notif.message)}</div>
      <div class="toast-status" style="font-size:11px;margin-top:4px;"></div>
    </div>
    ${controls}
  `;

  container.appendChild(toast);
  requestAnimationFrame(() => {
    toast.style.opacity = "1";
    toast.style.transform = "translateX(0)";
  });

  const closeBtn = toast.querySelector(".toast-close");
  if (closeBtn) closeBtn.addEventListener("click", () => dismissToast(toast));

  if (isRequest) {
    const statusEl = toast.querySelector(".toast-status");
    const btns = toast.querySelectorAll("button");

    const act = async (action) => {
      btns.forEach(b => b.disabled = true);
      statusEl.textContent = "Working…";
      statusEl.style.color = "#64748b";
      try {
        const res = await fetch(`/api/blacklist/request/${reqId}/${action}`, { method: "POST" });
        const data = await res.json().catch(() => ({}));
        if (res.ok && data.ok) {
          const ok = action === "accept";
          statusEl.textContent = ok ? "✓ Added to blacklist" : "✗ Request rejected";
          statusEl.style.color = ok ? "#16a34a" : "#dc2626";
          toast.querySelectorAll("button").forEach(b => b.remove());
          // Clear the bell entry too, so an actioned request stops showing unread.
          await fetch(`/api/notifications/${notif.id}/read`, { method: "POST" });
          if (window.__reloadNotifications) window.__reloadNotifications();
          setTimeout(() => dismissToast(toast), 2500);
          // If the admin is looking at the blacklist page, refresh it so the
          // pending table and the active list both reflect the decision.
          if (window.location.pathname === "/blacklist") {
            setTimeout(() => window.location.reload(), 900);
          }
        } else {
          statusEl.textContent = data.error || "Action failed";
          statusEl.style.color = "#dc2626";
          btns.forEach(b => b.disabled = false);
        }
      } catch (e) {
        statusEl.textContent = "Network error";
        statusEl.style.color = "#dc2626";
        btns.forEach(b => b.disabled = false);
      }
    };

    toast.querySelector(".toast-accept").addEventListener("click", () => act("accept"));
    toast.querySelector(".toast-reject").addEventListener("click", () => act("reject"));
    // Deliberately no auto-dismiss: an approval decision should not time out.
  } else {
    setTimeout(() => dismissToast(toast), 10000);
  }
}
