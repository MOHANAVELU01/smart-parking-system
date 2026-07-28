// ---------------------------------------------------------------------------
// Snapshot lightbox — shared by the alerts, misparking and blacklist-alert
// pages. Each of those renders `.view-snap-btn` links carrying the snapshot
// filename in data-snap; the file itself is served by /media/snapshots/<name>
// (see serve_snapshot in app/main.py — these live under data/, which Flask's
// static handler does not reach).
// ---------------------------------------------------------------------------
(function () {
  let overlay = null;

  function buildOverlay() {
    overlay = document.createElement("div");
    overlay.id = "snapshot-overlay";
    overlay.style.cssText =
      "position:fixed;inset:0;z-index:10000;background:rgba(15,23,42,.82);" +
      "display:none;align-items:center;justify-content:center;padding:24px;";

    overlay.innerHTML = `
      <figure style="margin:0;max-width:min(1100px,94vw);max-height:92vh;display:flex;
                     flex-direction:column;background:#0f172a;border-radius:10px;
                     overflow:hidden;box-shadow:0 20px 50px -12px rgba(0,0,0,.6);">
        <figcaption style="display:flex;justify-content:space-between;align-items:center;
                           gap:16px;padding:10px 14px;color:#e2e8f0;font-size:13px;
                           font-family:system-ui,sans-serif;">
          <span id="snapshot-caption" style="overflow:hidden;text-overflow:ellipsis;
                white-space:nowrap;"></span>
          <span style="display:flex;gap:10px;align-items:center;flex-shrink:0;">
            <a id="snapshot-open" href="#" target="_blank" rel="noopener"
               style="color:#38bdf8;text-decoration:none;font-size:12px;">Open original</a>
            <button id="snapshot-close" aria-label="Close"
                    style="border:none;background:none;color:#94a3b8;font-size:22px;
                           line-height:1;cursor:pointer;">&times;</button>
          </span>
        </figcaption>
        <img id="snapshot-image" alt="Alert snapshot"
             style="max-width:100%;max-height:calc(92vh - 44px);object-fit:contain;
                    background:#000;display:block;">
      </figure>
    `;
    document.body.appendChild(overlay);

    overlay.addEventListener("click", (e) => {
      // Click the backdrop (not the figure) to dismiss.
      if (e.target === overlay) close();
    });
    overlay.querySelector("#snapshot-close").addEventListener("click", close);
  }

  function close() {
    if (!overlay) return;
    overlay.style.display = "none";
    // Drop the src so a large image isn't held in memory while hidden.
    overlay.querySelector("#snapshot-image").src = "";
  }

  function open(filename, caption) {
    if (!overlay) buildOverlay();
    const url = `/media/snapshots/${encodeURIComponent(filename)}`;
    const img = overlay.querySelector("#snapshot-image");

    img.onerror = () => {
      overlay.querySelector("#snapshot-caption").textContent =
        `Snapshot unavailable — ${filename} is missing from the snapshots folder.`;
    };
    img.src = url;

    overlay.querySelector("#snapshot-caption").textContent = caption || filename;
    overlay.querySelector("#snapshot-open").href = url;
    overlay.style.display = "flex";
  }

  document.addEventListener("DOMContentLoaded", () => {
    document.querySelectorAll(".view-snap-btn").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.preventDefault();
        const snap = btn.dataset.snap;
        if (!snap) return;
        // Row context makes the lightbox caption useful (which vehicle, which slot).
        const row = btn.closest("tr");
        const caption = row ? row.dataset.caption || "" : "";
        open(snap, caption);
      });
    });
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") close();
  });
})();
