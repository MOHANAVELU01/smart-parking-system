// ---------------------------------------------------------------------------
// Blacklist a vehicle directly from the live camera view.
//
// Polls the vehicles currently tracked on this camera and offers each one an
// "Add to blacklist" action (Admin) or "Submit Request" action (User).
// Plate and vehicle type come from the tracker, so the user/admin never has to
// read a plate off the screen and retype it — and the server attaches the current
// frame (with the vehicle boxed) as evidence.
// ---------------------------------------------------------------------------
(function () {
  const listEl = document.getElementById("live-vehicles");
  if (!listEl || !window.CAM_ID) return;

  const overlay = document.getElementById("bl-overlay");
  const modalTitleEl = document.getElementById("bl-modal-title");
  const plateEl = document.getElementById("bl-plate");
  const hintEl = document.getElementById("bl-plate-hint");
  const driverEl = document.getElementById("bl-driver");
  const reasonEl = document.getElementById("bl-reason");
  const errEl = document.getElementById("bl-error");
  const saveBtn = document.getElementById("bl-save");

  const isAdmin = window.USER_ROLE === "admin";
  let pending = null;   // {track_id, vehicle_type, plate}

  function esc(s) {
    const d = document.createElement("div");
    d.textContent = s == null ? "" : String(s);
    return d.innerHTML;
  }

  function openModal(v) {
    pending = v;
    if (modalTitleEl) {
      modalTitleEl.textContent = isAdmin ? "Add to Blacklist" : "Submit Blacklist Request";
    }
    if (saveBtn) {
      saveBtn.textContent = isAdmin ? "Add to Blacklist" : "Submit Request";
    }
    plateEl.value = v.plate || "";
    hintEl.textContent = v.plate
      ? `Read automatically from ${v.vehicle_type} (track ${v.track_id}).`
      : "OCR has not read this vehicle's plate yet — type it manually.";
    driverEl.value = "";
    reasonEl.value = "";
    errEl.textContent = "";
    errEl.classList.remove("visible");
    overlay.classList.add("open");
    (v.plate ? reasonEl : plateEl).focus();
  }

  function closeModal() {
    overlay.classList.remove("open");
    pending = null;
  }

  document.getElementById("bl-close").addEventListener("click", closeModal);
  document.getElementById("bl-cancel").addEventListener("click", closeModal);
  plateEl.addEventListener("input", () => {
    plateEl.value = plateEl.value.toUpperCase();
  });

  saveBtn.addEventListener("click", async () => {
    if (!pending) return;
    const plate = plateEl.value.trim().toUpperCase();
    const reason = reasonEl.value.trim();

    if (!plate) {
      errEl.textContent = "Number plate is required.";
      errEl.classList.add("visible");
      return;
    }
    if (!reason) {
      errEl.textContent = "Reason is required.";
      errEl.classList.add("visible");
      return;
    }

    saveBtn.disabled = true;
    saveBtn.textContent = isAdmin ? "Adding…" : "Submitting…";
    const endpoint = isAdmin ? "/api/blacklist/from_track" : "/api/blacklist/request_from_track";

    try {
      const res = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          cam_id: window.CAM_ID,
          track_id: pending.track_id,
          plate,
          driver: driverEl.value.trim(),
          reason,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (res.ok && data.ok) {
        closeModal();
        refresh();
      } else {
        errEl.textContent = data.error || "Could not process request.";
        errEl.classList.add("visible");
      }
    } catch (e) {
      errEl.textContent = "Network error.";
      errEl.classList.add("visible");
    } finally {
      saveBtn.disabled = false;
      saveBtn.textContent = isAdmin ? "Add to Blacklist" : "Submit Request";
    }
  });

  function render(vehicles) {
    if (!vehicles.length) {
      listEl.innerHTML =
        '<div class="empty-state" style="padding:14px;">No vehicles currently detected.</div>';
      return;
    }

    const btnLabel = isAdmin ? "Add to blacklist" : "Request blacklist";

    listEl.innerHTML = `
      <table class="data-table">
        <thead>
          <tr><th>Track</th><th>Type</th><th>Plate</th><th>State</th><th>Action</th></tr>
        </thead>
        <tbody>
          ${vehicles.map(v => `
            <tr>
              <td>${v.track_id}</td>
              <td>${esc(v.vehicle_type)}</td>
              <td>${v.plate
                    ? `<b>${esc(v.plate)}</b>`
                    : '<span style="color:var(--text-faint);font-size:11px;">reading…</span>'}</td>
              <td style="font-size:11px;color:var(--text-faint);">
                ${v.stationary ? "parked" : "moving"}
              </td>
              <td>
                ${v.blacklisted
                  ? '<span style="color:#dc2626;font-weight:600;font-size:11px;">Already blacklisted</span>'
                  : `<button class="btn-sm bl-add-btn" data-track="${v.track_id}">${btnLabel}</button>`}
              </td>
            </tr>`).join("")}
        </tbody>
      </table>`;

    listEl.querySelectorAll(".bl-add-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        const id = parseInt(btn.dataset.track, 10);
        const v = vehicles.find(x => x.track_id === id);
        if (v) openModal(v);
      });
    });
  }

  async function refresh() {
    if (overlay.classList.contains("open")) return;
    try {
      const res = await fetch(`/api/live/vehicles/${window.CAM_ID}`);
      if (!res.ok) return;
      const data = await res.json();
      render(data.vehicles || []);
    } catch (e) { /* transient */ }
  }

  refresh();
  setInterval(refresh, 2000);
})();
