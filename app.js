const $ = (id) => document.getElementById(id);
const samplePath = "assets/bengaluru.jpg";
const types = [
  "image/jpeg",
  "image/png",
  "image/webp",
  "video/mp4",
  "video/quicktime",
  "video/webm",
];
let selected = null,
  mediaUrl = "",
  report = null,
  pictures = [],
  busy = false;
function clearResults() {
  $("preview").alt = "Selected road photograph";
  report = null;
  pictures = [];
  $("results").hidden = true;
  $("frames").replaceChildren();
  $("stage").textContent = "Original";
  $("preview").hidden = Boolean(selected?.type.startsWith("video/"));
  $("clip").hidden = !$("preview").hidden;
  if (!$("preview").hidden) $("preview").src = mediaUrl || samplePath;
}
function selectMedia(file) {
  if (busy) return;
  if (file && !types.includes(file.type)) {
    $("status").textContent = "Choose a JPG, PNG, WebP, MP4, MOV or WebM file.";
    return;
  }
  const video = Boolean(file?.type.startsWith("video/")),
    sizeLimit = video ? 200 : 25;
  if (file && file.size > sizeLimit * 1024 * 1024) {
    $("status").textContent =
      "Choose a file smaller than " + sizeLimit + " MB.";
    return;
  }
  selected = file;
  $("clip").removeAttribute("src");
  $("clip").load();
  if (mediaUrl) URL.revokeObjectURL(mediaUrl);
  mediaUrl = file ? URL.createObjectURL(file) : "";
  if (video) $("clip").src = mediaUrl;
  $("videoOptions").hidden = !video;
  $("sample").hidden = !file;
  $("name").textContent = file?.name || "Bengaluru sample photograph";
  clearResults();
  $("status").textContent = "Ready to inspect " + $("name").textContent + ".";
}
$("browse").onclick = () => $("media").click();
$("media").onchange = () => {
  if ($("media").files.length) selectMedia($("media").files[0]);
  $("media").value = "";
};
$("sample").onclick = () => selectMedia(null);
for (const name of ["dragover", "dragleave", "drop"])
  $("drop").addEventListener(name, (event) => {
    event.preventDefault();
    $("drop").classList.toggle("drag", name === "dragover" && !busy);
    if (name === "drop" && event.dataTransfer.files.length)
      selectMedia(event.dataTransfer.files[0]);
  });
function settingsChanged() {
  clearResults();
  $("status").textContent =
    "Settings updated. Run detection to inspect this media.";
}
$("threshold").oninput = () => {
  $("percent").textContent = $("threshold").value + "%";
  settingsChanged();
};
$("interval").onchange = settingsChanged;
$("limit").onchange = settingsChanged;
let engine;
function loadRuntime() {
  if (window.ort) return Promise.resolve();
  if (!engine)
    engine = new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = runtimeBase + "ort.min.js";
      script.onload = resolve;
      script.onerror = () => {
        engine = null;
        script.remove();
        reject(
          new Error(
            "The detection engine could not download. Check your connection and try again.",
          ),
        );
      };
      document.head.append(script);
    });
  return engine;
}
function mediaEvent(video, name, action) {
  return new Promise((resolve, reject) => {
    const finish = (error) => {
      clearTimeout(timer);
      video.removeEventListener(name, ready);
      video.removeEventListener("error", failed);
      error ? reject(error) : resolve();
    };
    const ready = () => finish(),
      failed = () =>
        finish(
          new Error(
            "This video could not be decoded. Try a short MP4 or WebM clip.",
          ),
        );
    const timer = setTimeout(failed, 20000);
    video.addEventListener(name, ready);
    video.addEventListener("error", failed);
    action();
  });
}
async function run() {
  if (busy) return;
  busy = true;
  $("controls").disabled = true;
  clearResults();
  $("run").textContent = "Inspecting…";
  $("stage").textContent = "Processing";
  $("status").textContent =
    "Loading the detector. The first download can take a moment.";
  const threshold = Number($("threshold").value) / 100;
  const frames = [],
    images = [];
  async function inspect(source, w, h, time) {
    const result = await infer(source, w, h, threshold);
    frames.push({
      timestamp_seconds: time,
      width: w,
      height: h,
      detections: result.detections,
    });
    images.push(result.annotated);
  }
  try {
    await loadRuntime();
    await loadModel();
    const video = Boolean(selected?.type.startsWith("video/"));
    if (video) {
      const player = document.createElement("video");
      player.muted = true;
      player.preload = "auto";
      player.playsInline = true;
      try {
        await mediaEvent(player, "loadeddata", () => {
          player.src = mediaUrl;
        });
        if (!Number.isFinite(player.duration) || player.duration <= 0)
          throw new Error(
            "The clip has no readable duration. Try another file.",
          );
        const step = Number($("interval").value),
          count = Math.min(
            Number($("limit").value),
            Math.ceil(player.duration / step),
          );
        for (let i = 0; i < count; i++) {
          const t = i * step;
          if (t !== player.currentTime)
            await mediaEvent(player, "seeked", () => {
              player.currentTime = t;
            });
          $("status").textContent =
            "Inspecting frame " + (i + 1) + " of " + count + "…";
          await inspect(player, player.videoWidth, player.videoHeight, t);
        }
      } finally {
        player.removeAttribute("src");
        player.load();
      }
    } else {
      const image = new Image();
      image.src = mediaUrl || samplePath;
      try {
        await image.decode();
      } catch {
        throw new Error("This image could not be decoded. Try another photo.");
      }
      $("status").textContent = "Inspecting the photograph…";
      await inspect(image, image.naturalWidth, image.naturalHeight, null);
    }
    pictures = images;
    report = {
      project: "PotholeAI",
      model: "YOLOv8",
      source: $("name").textContent,
      minimum_confidence: threshold,
      media_type: video ? "video" : "image",
      frames,
    };
    for (const [i, frame] of frames.entries())
      $("frames").add(
        new Option(
          i + 1 + " · " + (frame.timestamp_seconds ?? 0) + " s",
          String(i),
        ),
      );
    $("framesLabel").hidden = !video;
    $("results").hidden = false;
    showFrame(0);
    const total = frames.reduce((sum, f) => sum + f.detections.length, 0);
    $("status").textContent = video
      ? total + " predictions across " + frames.length + " sampled frames."
      : "Inspection complete.";
  } catch (error) {
    $("stage").textContent = "Try again";
    $("status").textContent = error.message;
  } finally {
    busy = false;
    $("controls").disabled = false;
    $("run").textContent = "Run detection →";
  }
}
function showFrame(i) {
  const frame = report.frames[i];
  $("preview").src = pictures[i];
  $("preview").hidden = false;
  $("clip").hidden = true;
  $("preview").alt =
    "Inspection result with " + frame.detections.length + " marked regions";
  $("stage").textContent = "Model output";
  $("saveImage").href = pictures[i];
  const scores = frame.detections.map(
    (d) => Math.round(d.confidence * 100) + "%",
  );
  $("scores").textContent = scores.length
    ? "Marked regions (" + scores.length + ") · " + scores.join(", ")
    : "No regions met the selected confidence threshold.";
}
$("frames").onchange = () => showFrame(Number($("frames").value));
$("run").onclick = run;
$("saveJson").onclick = () => {
  if (!report) return;
  const url = URL.createObjectURL(
    new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }),
  );
  const link = document.createElement("a");
  link.href = url;
  link.download = "pothole-inspection.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};
$("viewMarks").onclick = () => {
  const overlay = $("overlay");
  overlay.hidden = !overlay.hidden;
  $("viewMarks").textContent = overlay.hidden ? "Show mark" : "Hide mark";
  $("viewMarks").setAttribute("aria-pressed", String(!overlay.hidden));
};

// Reveal the field note once as the reader reaches it.
const noteTitle = document.querySelector(".notes h2");
if (
  "IntersectionObserver" in window &&
  !matchMedia("(prefers-reduced-motion: reduce)").matches
) {
  const words = [];
  for (const node of [...noteTitle.childNodes]) {
    if (node.nodeType !== Node.TEXT_NODE) continue;
    const fragment = document.createDocumentFragment();
    for (const word of node.textContent.trim().split(/\s+/).filter(Boolean)) {
      const span = document.createElement("span");
      span.textContent = word;
      span.className = "note-word";
      span.style.transitionDelay = words.length * 60 + "ms";
      words.push(span);
      fragment.append(span, " ");
    }
    node.replaceWith(fragment);
  }
  const observer = new IntersectionObserver((entries) => {
    if (entries.some((entry) => entry.isIntersecting)) {
      noteTitle.classList.add("visible");
      observer.disconnect();
    }
  });
  observer.observe(noteTitle);
}
