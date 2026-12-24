(() => {
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");
  const fileName = document.getElementById("fileName");
  const runBtn = document.getElementById("runBtn");
  const resetBtn = document.getElementById("resetBtn");
  const conf = document.getElementById("conf");
  const stride = document.getElementById("stride");
  const confVal = document.getElementById("confVal");
  const strideVal = document.getElementById("strideVal");
  const overlay = document.getElementById("overlay");
  const overlayText = document.getElementById("overlayText");
  const results = document.getElementById("results");

  let selectedFile = null;

  const setFile = (file) => {
    if (!file) return;
    if (!file.type.startsWith("video/")) {
      alert("Please choose a video file.");
      return;
    }
    selectedFile = file;
    fileName.textContent = file.name;
    runBtn.disabled = false;
  };

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("change", () => setFile(fileInput.files[0]));

  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });
  dropzone.addEventListener("drop", (e) => setFile(e.dataTransfer.files[0]));

  conf.addEventListener("input", () => {
    confVal.textContent = Number(conf.value).toFixed(2);
  });
  stride.addEventListener("input", () => {
    strideVal.textContent = stride.value;
  });

  resetBtn.addEventListener("click", () => {
    selectedFile = null;
    fileInput.value = "";
    fileName.textContent = "No file selected";
    runBtn.disabled = true;
    results.classList.remove("visible");
    document.getElementById("csvLink").hidden = true;
  });

  const showOverlay = (msg) => {
    overlayText.textContent = msg;
    overlay.classList.add("visible");
  };
  const hideOverlay = () => overlay.classList.remove("visible");

  const renderResults = (data) => {
    document.getElementById("mProcessed").textContent = data.processed;
    document.getElementById("mWithDet").textContent = data.frames_with_det;
    document.getElementById("mTracks").textContent = data.unique_tracks ?? 0;
    document.getElementById("mLanes").textContent = data.frames_with_lanes ?? 0;
    document.getElementById("mClasses").textContent = data.classes.length;
    document.getElementById("mViolations").textContent = data.violations_count ?? 0;

    const video = document.getElementById("resultVideo");
    video.src = data.video_url + "?t=" + Date.now();
    video.setAttribute("playsinline", "true");
    video.load();
    video.muted = true;
    video.play().catch(() => {});

    const dl = document.getElementById("downloadLink");
    dl.href = data.video_url;
    dl.download = data.download_name || "tracked.mp4";

    const csv = document.getElementById("csvLink");
    if (data.csv_url) {
      csv.href = data.csv_url;
      csv.download = "violations_table.csv";
      csv.hidden = false;
    } else {
      csv.hidden = true;
    }

    const trackList = document.getElementById("trackList");
    trackList.innerHTML = "";
    const tracks = data.tracks || [];
    if (!tracks.length) {
      trackList.innerHTML = "<div class='track-item'><span>No stable tracks found</span></div>";
    } else {
      tracks.slice(0, 40).forEach((t) => {
        const row = document.createElement("div");
        row.className = t.violation ? "track-item is-violation" : "track-item";
        const spd = t.avg_speed_kmh != null ? ` · ~${Math.round(t.avg_speed_kmh)} km/h` : "";
        const viol = t.violation ? ` · ${t.violation}` : "";
        const plate = t.plate_text ? ` · ${t.plate_text}` : "";
        row.innerHTML = `<strong>${t.label}</strong><span>${t.frames_seen} frames${spd}${viol}${plate}</span>`;
        trackList.appendChild(row);
      });
    }

    const violationList = document.getElementById("violationList");
    violationList.innerHTML = "";
    const violations = data.violations || [];
    if (!violations.length) {
      violationList.innerHTML = "<div class='track-item'><span>No violations detected on this clip</span></div>";
    } else {
      violations.forEach((v) => {
        const row = document.createElement("div");
        row.className = "track-item is-violation";
        const law = (v.law_name || "violation").replaceAll("_", " ");
        const plate = v.plate_text ? v.plate_text : "plate unreadable";
        const crop = v.plate_url ? `<img class="plate-crop" src="${v.plate_url}" alt="Plate crop for track ${v.track_id}" />` : "";
        row.innerHTML = `<strong>${v.vehicle_class} #${v.track_id}</strong><span>${law} · frame ${v.frame_idx} · ${v.speed_kmh} / ${v.speed_limit_kmh} km/h · ${plate}</span>${crop}`;
        violationList.appendChild(row);
      });
    }

    const bars = document.getElementById("bars");
    bars.innerHTML = "";
    const max = Math.max(...data.classes.map((c) => c.count), 1);
    data.classes.forEach((c) => {
      const row = document.createElement("div");
      row.className = "bar-row";
      row.innerHTML = `
        <span title="${c.name}">${c.name}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${(100 * c.count) / max}%"></div></div>
        <b>${c.count}</b>
      `;
      bars.appendChild(row);
    });

    const frames = document.getElementById("frames");
    frames.innerHTML = "";
    data.previews.forEach((p) => {
      const ids = (p.track_ids || []).join(", ");
      const fig = document.createElement("figure");
      fig.className = p.violation ? "frame is-violation" : "frame";
      fig.innerHTML = `
        <img src="${p.url}" alt="Tracked frame ${p.frame_index}" loading="lazy" />
        <figcaption>Frame ${p.frame_index} · ${p.detections} object(s)${ids ? ` · IDs ${ids}` : ""}${p.violation ? " · violation" : ""}</figcaption>
      `;
      frames.appendChild(fig);
    });

    results.classList.add("visible");
    results.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  runBtn.addEventListener("click", async () => {
    if (!selectedFile) return;
    const form = new FormData();
    form.append("video", selectedFile);
    form.append("conf", conf.value);
    form.append("vid_stride", stride.value);

    runBtn.disabled = true;
    showOverlay("Detecting, tracking, and finding lane lines…");

    try {
      const res = await fetch("/api/detect", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Tracking failed");
      renderResults(data);
    } catch (err) {
      alert(err.message || "Something went wrong");
    } finally {
      hideOverlay();
      runBtn.disabled = !selectedFile;
    }
  });
})();
