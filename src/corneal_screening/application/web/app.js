// KERASCAN ring review: upload one photograph, run the local analysis service,
// and draw the returned ring coordinates over the photograph as vectors.

const SVG_NS = "http://www.w3.org/2000/svg";
const MAX_FILE_BYTES = 16 * 1024 * 1024;
const PATIENT_CODE = /^(?:P|SYNTHETIC|synthetic-subject-|demo-)[0-9]+$/;
const GLYPH_BINS = 72;
// Display grouping only: how much of the circle a track was observed on.
const NEAR_COMPLETE = 0.8;
const PARTIAL = 0.45;
const BANDS = {
  full: "Near-complete",
  part: "Partial",
  arc: "Short arc",
};
const TALLY = { full: "near-complete", part: "partial", arc: "short arcs" };

const STATUS = {
  MANUAL_REVIEW: ["Manual review required", "warning"],
  RECAPTURE_REQUIRED: ["Recapture required", "serious"],
  PENTACAM_EVALUATION_RECOMMENDED: ["Pentacam evaluation recommended", "serious"],
  BLOCKED: ["Blocked", "critical"],
  SCREEN_NEGATIVE: ["Screen negative", "neutral"],
};

const REASONS = {
  MOCK_MODE: "Mock mode: the image was not analysed.",
  ANALYSIS_NOT_PERFORMED: "No analysis was performed.",
  CALIBRATION_UNVALIDATED: "The device calibration has not been validated.",
  CALIBRATION_MISSING: "The device has no calibration.",
  CALIBRATION_INVALID: "The device calibration is invalid.",
  DEVICE_UNKNOWN: "The device is not registered.",
  DEVICE_CONFIGURATION_MISMATCH: "The device configuration does not match.",
  IMAGE_EMPTY: "The image file is empty.",
  IMAGE_CORRUPT: "The image file is damaged.",
  IMAGE_UNSUPPORTED_FORMAT: "The image format is not supported.",
  IMAGE_EXTENSION_CONTENT_MISMATCH: "The file extension does not match its content.",
  IMAGE_TOO_LARGE: "The image file is too large.",
  IMAGE_DIMENSIONS_EXCEEDED: "The image dimensions are too large.",
  IMAGE_READ_ERROR: "The image could not be read.",
  INVALID_METADATA: "The capture details are invalid.",
  CLINICAL_OUTPUT_BLOCKED: "Clinical output is blocked for this prototype.",
  STAGE_NOT_IMPLEMENTED: "A pipeline stage is not implemented.",
  CENTRE_NOT_FOUND: "No pattern centre was found.",
  CENTRE_UNRELIABLE: "The pattern centre is unreliable.",
  RING_CANDIDATES_NOT_FOUND: "No ring candidates were found.",
  RING_TRACKING_INSUFFICIENT: "Too few rings could be traced round the circle.",
  POLAR_SAMPLING_FAILED: "Polar sampling failed.",
  SEGMENTATION_MODEL_UNAVAILABLE: "The ring network model is not installed.",
  RING_PATTERN_NOT_FOUND: "No ring pattern was found.",
};

const ICONS = {
  check: "M3.5 8.5l3 3 6-7",
  cross: "M4.5 4.5l7 7M11.5 4.5l-7 7",
  dash: "M4.5 8h7",
  warning: "M12 3.2 21.6 20H2.4ZM12 9.8v4.6M12 17.2v.1",
  blocked: "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18M5.8 5.8l12.4 12.4",
  info: "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18M12 11v5.5M12 7.6v.1",
};

const $ = (id) => document.getElementById(id);
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

const state = {
  file: null,
  photoUrl: null,
  width: 0,
  height: 0,
  view: { scale: 1, x: 0, y: 0 },
  fit: "frame",
  result: null,
  rings: [],
  patternBox: null,
  hovered: null,
  selected: null,
  request: null,
  reviewUrls: [],
};

// ---------- small DOM helpers ----------

function h(tag, attributes = {}, ...children) {
  const element = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) {
    if (value === null || value === undefined || value === false) continue;
    if (name === "class") element.className = value;
    else if (name === "text") element.textContent = value;
    else element.setAttribute(name, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    element.append(child);
  }
  return element;
}

function s(tag, attributes = {}, ...children) {
  const element = document.createElementNS(SVG_NS, tag);
  for (const [name, value] of Object.entries(attributes)) {
    if (value !== null && value !== undefined) element.setAttribute(name, value);
  }
  element.append(...children);
  return element;
}

function icon(name, size = 16, className = "icon") {
  return s(
    "svg",
    { class: className, viewBox: `0 0 ${size} ${size}`, "aria-hidden": "true" },
    s("path", { d: ICONS[name] }),
  );
}

const number = (value, digits = 1) =>
  value === null || value === undefined || Number.isNaN(value)
    ? "–"
    : Number(value).toLocaleString("en", {
        minimumFractionDigits: digits,
        maximumFractionDigits: digits,
      });
const percent = (fraction, digits = 0) =>
  fraction === null || fraction === undefined ? "–" : `${number(fraction * 100, digits)}%`;
const plural = (count, one, many = `${one}s`) => `${count} ${count === 1 ? one : many}`;
const words = (code) => code.toLowerCase().replaceAll("_", " ");
const sentence = (code) => words(code).replace(/^./, (c) => c.toUpperCase());

function bandOf(coverage) {
  if (coverage >= NEAR_COMPLETE) return "full";
  return coverage >= PARTIAL ? "part" : "arc";
}

// ---------- analysis service ----------

const endpoint = (path) => new URL(`../${path}`, document.baseURI);

async function connect() {
  const service = $("service");
  service.dataset.state = "connecting";
  $("service-text").textContent = "Connecting to the analysis service";
  $("service-retry").hidden = true;
  try {
    const [health, listing] = await Promise.all(
      ["health", "devices"].map(async (path) => {
        const response = await fetch(endpoint(path), { cache: "no-store" });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        return response.json();
      }),
    );
    service.dataset.state = "ready";
    $("service-text").textContent = `Analysis service ready · v${health.software_version}`;
    fillDevices(listing.devices || []);
  } catch {
    serviceDown();
  }
}

function serviceDown() {
  $("service").dataset.state = "down";
  $("service-text").textContent = "Analysis service not reachable";
  $("service-retry").hidden = false;
  if (!$("device").value) {
    $("device").replaceChildren(h("option", { value: "", text: "No devices loaded" }));
  }
}

function fillDevices(devices) {
  const select = $("device");
  const previous = select.value;
  const options = devices.map((device) =>
    h("option", {
      value: device.device_version,
      text: `${device.device_version} · ${device.display_name}`,
      "data-calibration": device.calibration_status,
    }),
  );
  if (devices.length !== 1) {
    options.unshift(
      h("option", {
        value: "",
        text: devices.length ? "Select a device" : "No devices registered",
      }),
    );
  }
  select.replaceChildren(...options);
  if (devices.some((device) => device.device_version === previous)) select.value = previous;
  showCalibration();
}

function showCalibration() {
  const option = $("device").selectedOptions[0];
  const status = option?.dataset.calibration;
  $("device-hint").hidden = !status;
  if (status) $("device-hint").textContent = `Calibration: ${words(status)}.`;
}

// ---------- photograph ----------

function setError(id, message) {
  const element = $(`${id}-error`);
  element.textContent = message || "";
  element.hidden = !message;
}

function choosePhoto(file) {
  const extension = (file.name.match(/\.[^.]+$/) || [""])[0].toLowerCase();
  if (![".jpg", ".jpeg", ".png"].includes(extension)) {
    return photoProblem("Choose a JPEG or PNG photograph.");
  }
  if (file.size === 0) return photoProblem("This file is empty. Choose another photograph.");
  if (file.size > MAX_FILE_BYTES) {
    return photoProblem(
      `This file is ${number(file.size / 1048576)} MB. The limit is 16 MB.`,
    );
  }

  const url = URL.createObjectURL(file);
  // The service analyses the stored pixels and ignores any camera rotation tag.
  // naturalWidth follows the tag, so measure the laid-out, untagged size instead.
  const probe = h("img", { class: "measure", alt: "" });
  probe.onload = () => {
    document.body.append(probe);
    const width = probe.offsetWidth;
    const height = probe.offsetHeight;
    probe.remove();
    if (state.photoUrl) URL.revokeObjectURL(state.photoUrl);
    state.file = file;
    state.photoUrl = url;
    clearResult();
    $("photo").src = url;
    setFrame(width, height);
    $("canvas").hidden = false;
    $("stage-empty").hidden = true;
    $("stage").dataset.state = "ready";
    for (const id of ["zoom-in", "zoom-out", "zoom-fit"]) $(id).disabled = false;
    fitTo("frame", false);

    $("file-name").textContent = file.name;
    $("file-meta").textContent =
      `${width} × ${height} px · ${number(file.size / 1048576)} MB`;
    document.querySelector(".dropzone-empty").hidden = true;
    document.querySelector(".dropzone-file").hidden = false;
    $("dropzone").dataset.filled = "true";
    $("dropzone").dataset.invalid = "false";
    setError("photo", "");
  };
  probe.onerror = () => {
    URL.revokeObjectURL(url);
    photoProblem("This file could not be opened as an image. It may be damaged.");
  };
  probe.src = url;
}

function photoProblem(message) {
  $("dropzone").dataset.invalid = "true";
  setError("photo", message);
}

function setFrame(width, height) {
  state.width = width;
  state.height = height;
  $("overlay").setAttribute("viewBox", `0 0 ${width} ${height}`);
}

// ---------- view: zoom and pan ----------

function stageSize() {
  const box = $("stage").getBoundingClientRect();
  return { width: box.width, height: box.height };
}

function applyView() {
  const { scale, x, y } = state.view;
  const canvas = $("canvas");
  canvas.style.width = `${state.width * scale}px`;
  canvas.style.height = `${state.height * scale}px`;
  canvas.style.transform = `translate(${x}px, ${y}px)`;
  $("zoom-value").textContent = `${Math.round(scale * 100)}%`;
}

function boxFor(target) {
  if (target === "pattern" && state.patternBox) return state.patternBox;
  return [0, 0, state.width, state.height];
}

function viewFor(target) {
  const [x0, y0, x1, y1] = boxFor(target);
  const stage = stageSize();
  const margin = target === "pattern" ? 28 : 16;
  const scale = Math.min(
    (stage.width - 2 * margin) / (x1 - x0),
    (stage.height - 2 * margin) / (y1 - y0),
    16,
  );
  return {
    scale,
    x: (stage.width - (x1 - x0) * scale) / 2 - x0 * scale,
    y: (stage.height - (y1 - y0) * scale) / 2 - y0 * scale,
  };
}

let viewAnimation = 0;

function fitTo(target, animate = true) {
  if (!state.width) return;
  state.fit = target;
  moveView(viewFor(target), animate);
}

function moveView(next, animate) {
  cancelAnimationFrame(viewAnimation);
  if (!animate || reducedMotion.matches) {
    state.view = next;
    applyView();
    return;
  }
  const from = { ...state.view };
  const started = performance.now();
  const step = (now) => {
    const t = Math.min((now - started) / 420, 1);
    const eased = 1 - (1 - t) ** 4;
    // Interpolate scale geometrically so the zoom feels even.
    const scale = from.scale * (next.scale / from.scale) ** eased;
    state.view = {
      scale,
      x: from.x + (next.x - from.x) * eased,
      y: from.y + (next.y - from.y) * eased,
    };
    applyView();
    if (t < 1) viewAnimation = requestAnimationFrame(step);
  };
  viewAnimation = requestAnimationFrame(step);
}

function zoomAt(px, py, factor) {
  if (!state.width) return;
  cancelAnimationFrame(viewAnimation);
  const minimum = Math.min(viewFor("frame").scale * 0.5, 1);
  const scale = Math.min(Math.max(state.view.scale * factor, minimum), 16);
  const ratio = scale / state.view.scale;
  state.view = {
    scale,
    x: px - (px - state.view.x) * ratio,
    y: py - (py - state.view.y) * ratio,
  };
  state.fit = null;
  applyView();
}

function zoomCentre(factor) {
  const stage = stageSize();
  zoomAt(stage.width / 2, stage.height / 2, factor);
}

function panBy(dx, dy) {
  cancelAnimationFrame(viewAnimation);
  state.view.x += dx;
  state.view.y += dy;
  state.fit = null;
  applyView();
}

function bindStage() {
  const stage = $("stage");
  const pointers = new Map();
  let moved = 0;
  let pinch = null;

  const local = (event) => {
    const box = stage.getBoundingClientRect();
    return { x: event.clientX - box.left, y: event.clientY - box.top };
  };

  stage.addEventListener(
    "wheel",
    (event) => {
      if (!state.width) return;
      event.preventDefault();
      const point = local(event);
      zoomAt(point.x, point.y, Math.exp(-event.deltaY * (event.ctrlKey ? 0.01 : 0.0016)));
    },
    { passive: false },
  );

  stage.addEventListener("pointerdown", (event) => {
    if (!state.width || event.button !== 0) return;
    stage.setPointerCapture(event.pointerId);
    pointers.set(event.pointerId, local(event));
    moved = 0;
    hideTooltip();
    if (pointers.size === 2) {
      const [a, b] = [...pointers.values()];
      pinch = Math.hypot(a.x - b.x, a.y - b.y);
    }
  });

  stage.addEventListener("pointermove", (event) => {
    const point = local(event);
    const previous = pointers.get(event.pointerId);
    if (!previous) {
      hoverAt(event, point);
      return;
    }
    pointers.set(event.pointerId, point);
    if (pointers.size === 1) {
      moved += Math.abs(point.x - previous.x) + Math.abs(point.y - previous.y);
      if (moved > 4) stage.dataset.dragging = "true";
      panBy(point.x - previous.x, point.y - previous.y);
    } else if (pointers.size === 2 && pinch) {
      const [a, b] = [...pointers.values()];
      const distance = Math.hypot(a.x - b.x, a.y - b.y);
      zoomAt((a.x + b.x) / 2, (a.y + b.y) / 2, distance / pinch);
      pinch = distance;
      moved = 99;
    }
  });

  const release = (event) => {
    if (!pointers.delete(event.pointerId)) return;
    pinch = null;
    stage.dataset.dragging = "false";
    if (event.type === "pointerup" && moved <= 4) {
      // Pointer capture retargets the click, so hit-test the track here.
      const group = document
        .elementFromPoint(event.clientX, event.clientY)
        ?.closest?.(".ring-group");
      select(group ? Number(group.dataset.index) : null, true);
    }
  };
  stage.addEventListener("pointerup", release);
  stage.addEventListener("pointercancel", release);
  stage.addEventListener("pointerleave", () => {
    if (!pointers.size) hover(null);
  });

  stage.addEventListener("keydown", (event) => {
    if (!state.width || event.ctrlKey || event.metaKey || event.altKey) return;
    const pan = { ArrowLeft: [64, 0], ArrowRight: [-64, 0], ArrowUp: [0, 64], ArrowDown: [0, -64] };
    if (event.key in pan) panBy(...pan[event.key]);
    else if (event.key === "+" || event.key === "=") zoomCentre(1.3);
    else if (event.key === "-" || event.key === "_") zoomCentre(1 / 1.3);
    else if (event.key === "0") fitTo("frame");
    else if (event.key.toLowerCase() === "t" && !$("layer-traces").disabled) $("layer-traces").click();
    else if (event.key === "Escape") select(null);
    else return;
    event.preventDefault();
  });

  new ResizeObserver(() => {
    if (state.width && state.fit) fitTo(state.fit, false);
  }).observe(stage);
}

// ---------- tracks: one model for every method ----------

function pathLength(points) {
  let total = 0;
  for (let i = 1; i < points.length; i += 1) {
    total += Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]);
  }
  return total;
}

function tracksFromImageSpace(rings) {
  return rings.rings.map((ring) => ({
    index: ring.ordered_index,
    coverage: ring.angular_coverage_fraction,
    segments: ring.observed_segments,
    links: (ring.inferred_links || []).map((link) =>
      link.display_path?.length
        ? link.display_path
        : [
            [link.start.x_px, link.start.y_px],
            [link.end.x_px, link.end.y_px],
          ],
    ),
    lengthPx: ring.visible_length_px,
    inferredPx: ring.inferred_length_px,
    measure: ring.median_local_spacing_px,
    probability: ring.mean_ridge_probability,
  }));
}

function tracksFromPolar(tracking, centre) {
  const angles = tracking.angle_samples_deg || [];
  return tracking.rings.map((ring) => {
    const segments = [];
    let current = null;
    ring.radii_px.forEach((radius, i) => {
      if (!ring.validity_mask[i] || radius === null) {
        current = null;
        return;
      }
      const angle = (angles[i] * Math.PI) / 180;
      const point = [centre.x + radius * Math.cos(angle), centre.y + radius * Math.sin(angle)];
      if (current) current.push(point);
      else segments.push((current = [point]));
    });
    // The samples wrap: join the last run to the first when both ends are valid.
    const last = ring.validity_mask.length - 1;
    if (segments.length > 1 && ring.validity_mask[0] && ring.validity_mask[last]) {
      segments[0] = segments.pop().concat(segments[0]);
    } else if (segments.length === 1 && ring.validity_mask.every(Boolean)) {
      segments[0].push(segments[0][0]);
    }
    return {
      index: ring.ordered_index,
      coverage: ring.coverage_fraction,
      segments,
      links: [],
      lengthPx: segments.reduce((total, segment) => total + pathLength(segment), 0),
      inferredPx: 0,
      measure: ring.mean_radius_px,
      asymmetry: ring.radius_asymmetry_px,
    };
  });
}

function readTracks(result) {
  const imageSpace = result.image_space_rings;
  if (imageSpace?.rings?.length) {
    const core = imageSpace.pattern_core;
    return {
      rings: tracksFromImageSpace(imageSpace),
      core: core ? { x: core.x_px, y: core.y_px } : null,
      region: imageSpace.analysed_region_xyxy || null,
      measureLabel: "Spacing",
      measureTitle: "Median distance to the neighbouring track, in pixels",
    };
  }
  const tracking = result.ring_tracking;
  const centre = result.centre_information;
  if (tracking?.rings?.length && centre?.x_px !== null && centre?.x_px !== undefined) {
    const core = { x: centre.x_px, y: centre.y_px };
    return {
      rings: tracksFromPolar(tracking, core),
      core,
      region: null,
      measureLabel: "Radius",
      measureTitle: "Mean distance from the estimated centre, in pixels",
    };
  }
  return { rings: [], core: null, region: null };
}

function describe(tracks) {
  const points = tracks.rings.flatMap((ring) => ring.segments.flat());
  if (!points.length) return null;
  const core = tracks.core || {
    x: points.reduce((sum, p) => sum + p[0], 0) / points.length,
    y: points.reduce((sum, p) => sum + p[1], 0) / points.length,
  };
  const binOf = (p) =>
    Math.floor((((Math.atan2(p[1] - core.y, p[0] - core.x) / (2 * Math.PI)) + 1) % 1) * GLYPH_BINS) %
    GLYPH_BINS;
  for (const ring of tracks.rings) {
    ring.band = bandOf(ring.coverage);
    ring.bins = new Uint8Array(GLYPH_BINS);
    for (const segment of ring.segments) {
      let previous = null;
      for (const point of segment) {
        const bin = binOf(point);
        ring.bins[bin] = 1;
        // Fill the short way round between neighbouring points of one segment.
        if (previous !== null && previous !== bin) {
          const forward = (bin - previous + GLYPH_BINS) % GLYPH_BINS;
          const step = forward <= GLYPH_BINS / 2 ? 1 : -1;
          const count = step === 1 ? forward : GLYPH_BINS - forward;
          if (count <= 6) {
            for (let k = 1; k < count; k += 1) {
              ring.bins[(previous + step * k + GLYPH_BINS) % GLYPH_BINS] = 1;
            }
          }
        }
        previous = bin;
      }
    }
  }
  // Frame the traced rings themselves; the analysed region is often much larger.
  const xs = points.map((p) => p[0]);
  const ys = points.map((p) => p[1]);
  const pad = 0.16 * Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys));
  return [
    Math.max(Math.min(...xs) - pad, 0),
    Math.max(Math.min(...ys) - pad, 0),
    Math.min(Math.max(...xs) + pad, state.width),
    Math.min(Math.max(...ys) + pad, state.height),
  ];
}

// ---------- overlay ----------

const pathData = (lines) =>
  lines
    .filter((line) => line.length > 1)
    .map((line) => `M${line.map((p) => `${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join("L")}`)
    .join("");

function drawOverlay(tracks) {
  const overlay = $("overlay");
  const nodes = [];
  if (tracks.region) {
    const [x0, y0, x1, y1] = tracks.region;
    nodes.push(s("rect", { class: "region", x: x0, y: y0, width: x1 - x0, height: y1 - y0 }));
  }
  if (tracks.core && tracks.rings.length) {
    const { x, y } = tracks.core;
    nodes.push(s("path", { class: "core", d: `M${x - 5} ${y}H${x + 5}M${x} ${y - 5}V${y + 5}` }));
  }
  tracks.rings.forEach((ring, order) => {
    const observed = pathData(ring.segments);
    const group = s("g", { class: "ring-group", "data-index": ring.index, "data-band": ring.band });
    group.style.setProperty("--i", order);
    group.append(s("path", { class: `track ${ring.band}`, d: observed, pathLength: 1 }));
    if (ring.links.length) {
      group.append(s("path", { class: `track-link ${ring.band}`, d: pathData(ring.links) }));
    }
    group.append(s("path", { class: "track-hit", d: observed }));
    nodes.push(group);
  });
  overlay.replaceChildren(...nodes);

  if (tracks.rings.length && !reducedMotion.matches) {
    overlay.dataset.reveal = "true";
    // Dashes exist only while the tracks draw in; afterwards they are solid.
    setTimeout(() => delete overlay.dataset.reveal, tracks.rings.length * 28 + 900);
  }
}

function setLayer(id, attribute, pressed) {
  const button = $(id);
  button.setAttribute("aria-pressed", String(pressed));
  if (attribute === "dim") $("canvas").dataset.dim = String(pressed);
  else $("overlay").dataset[attribute] = String(pressed);
}

const LAYERS = [
  ["layer-traces", "traces"],
  ["layer-arcs", "arcs"],
  ["layer-links", "links"],
  ["layer-region", "region"],
  ["layer-dim", "dim"],
];

function enableLayers(tracks) {
  const available = {
    "layer-traces": tracks.rings.length > 0,
    "layer-arcs": tracks.rings.some((ring) => ring.band === "arc"),
    "layer-links": tracks.rings.some((ring) => ring.links.length),
    "layer-region": Boolean(tracks.region || tracks.core) && tracks.rings.length > 0,
    "layer-dim": tracks.rings.length > 0,
  };
  for (const [id, attribute] of LAYERS) {
    $(id).disabled = !available[id];
    setLayer(id, attribute, available[id]);
  }
  $("zoom-pattern").disabled = !tracks.rings.length;
  $("legend").hidden = !tracks.rings.length;
}

// ---------- hover and selection, shared by the photograph and the table ----------

function refreshFocus() {
  const active = state.hovered ?? state.selected;
  const overlay = $("overlay");
  if (active === null) delete overlay.dataset.focus;
  else overlay.dataset.focus = "true";
  for (const node of document.querySelectorAll(".ring-group, .tracks tbody tr")) {
    const index = Number(node.dataset.index);
    node.dataset.active = String(index === active);
    if (node.tagName === "TR") node.setAttribute("aria-selected", String(index === state.selected));
  }
}

function hover(index) {
  if (state.hovered === index) return;
  state.hovered = index;
  if (index === null) hideTooltip();
  refreshFocus();
}

function select(index, reveal = false) {
  state.selected = index !== null && index === state.selected ? null : index;
  refreshFocus();
  if (reveal && state.selected !== null) {
    document
      .querySelector(`.tracks tr[data-index="${state.selected}"]`)
      ?.scrollIntoView({ block: "nearest" });
  }
}

function hoverAt(event, point) {
  const group = event.target.closest?.(".ring-group");
  if (!group) return hover(null);
  const ring = state.rings.find((item) => item.index === Number(group.dataset.index));
  hover(ring.index);
  const tooltip = $("tooltip");
  tooltip.replaceChildren(
    h("strong", { text: `Track ${ring.index} · ${BANDS[ring.band]}` }),
    h("span", {
      text: `${percent(ring.coverage)} of the circle observed, ${number(ring.lengthPx, 0)} px traced`,
    }),
  );
  tooltip.hidden = false;
  const stage = stageSize();
  const left = Math.min(point.x + 14, stage.width - tooltip.offsetWidth - 8);
  const below = point.y + 18 + tooltip.offsetHeight < stage.height;
  tooltip.style.transform = `translate(${Math.max(left, 8)}px, ${
    below ? point.y + 18 : point.y - tooltip.offsetHeight - 12
  }px)`;
}

function hideTooltip() {
  $("tooltip").hidden = true;
}

// ---------- results panel ----------

function arcGlyph(ring) {
  const glyph = s("svg", { class: `arc-glyph ${ring.band}`, viewBox: "0 0 22 22", "aria-hidden": "true" });
  glyph.append(s("circle", { class: "rim", cx: 11, cy: 11, r: 8 }));
  if (ring.bins.every(Boolean)) {
    glyph.append(s("circle", { class: "seen", cx: 11, cy: 11, r: 8 }));
    return glyph;
  }
  const at = (bin) => {
    const angle = (bin / GLYPH_BINS) * 2 * Math.PI;
    return `${(11 + 8 * Math.cos(angle)).toFixed(2)} ${(11 + 8 * Math.sin(angle)).toFixed(2)}`;
  };
  // Start after a gap so a run that wraps past 0° is drawn as one arc.
  const start = ring.bins.findIndex((seen, i) => seen && !ring.bins[(i - 1 + GLYPH_BINS) % GLYPH_BINS]);
  let d = "";
  for (let k = 0; k < GLYPH_BINS && start >= 0; k += 1) {
    const bin = (start + k) % GLYPH_BINS;
    if (!ring.bins[bin]) continue;
    let run = 1;
    while (k + run < GLYPH_BINS && ring.bins[(start + k + run) % GLYPH_BINS]) run += 1;
    d += `M${at(bin)}A8 8 0 ${run > GLYPH_BINS / 2 ? 1 : 0} 1 ${at(bin + run)}`;
    k += run - 1;
  }
  glyph.append(s("path", { class: "seen", d }));
  return glyph;
}

function trackTable(tracks) {
  const rows = tracks.rings.map((ring) => {
    const fill = h("span", { class: `meter-fill ${ring.band}` });
    fill.style.width = `${Math.round(ring.coverage * 100)}%`;
    const row = h(
      "tr",
      { "data-index": ring.index, tabindex: 0, "aria-selected": "false" },
      h("td", { class: "idx", text: ring.index }),
      h("td", { class: "glyph" }, arcGlyph(ring)),
      h(
        "td",
        {},
        h(
          "div",
          { class: "meter" },
          h("span", { class: "meter-track" }, fill),
          h("span", { class: "meter-value", text: percent(ring.coverage) }),
        ),
        h("span", { class: "visually-hidden", text: BANDS[ring.band] }),
      ),
      h("td", { class: "r", text: number(ring.lengthPx, 0) }),
      h("td", { class: "r", text: number(ring.measure, 1) }),
    );
    row.addEventListener("pointerenter", () => hover(ring.index));
    row.addEventListener("pointerleave", () => hover(null));
    row.addEventListener("click", () => select(ring.index));
    row.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        select(ring.index);
      }
    });
    return row;
  });
  return h(
    "table",
    { class: "tracks" },
    h(
      "thead",
      {},
      h(
        "tr",
        {},
        h("th", { scope: "col", text: "#" }),
        h("th", { scope: "col" }, h("span", { class: "visually-hidden", text: "Observed arcs" })),
        h("th", { scope: "col", text: "Circle observed" }),
        h("th", { scope: "col", class: "r", text: "Length, px" }),
        h("th", { scope: "col", class: "r", title: tracks.measureTitle, text: `${tracks.measureLabel}, px` }),
      ),
    ),
    h("tbody", {}, rows),
  );
}

function tracksSection(result, tracks) {
  const imageSpace = result.image_space_rings;
  const version = imageSpace?.algorithm_version || result.processing_configuration_version;
  const head = h(
    "div",
    { class: "section-head" },
    h("h3", { class: "section-title", text: "Traced rings" }),
    version && h("span", { class: "section-aside mono", text: version }),
  );

  if (!tracks.rings.length) {
    const failures = [
      ...(imageSpace?.failure_reasons || []),
      ...(result.ring_tracking?.failure_reasons || []),
    ];
    let title = "No rings were traced";
    let text = failures.length
      ? `${failures.map((code) => REASONS[code] || sentence(code)).join(" ")} Check that the reflected rings are in focus and inside the frame, then recapture.`
      : "Check that the reflected rings are in focus and inside the frame, then recapture.";
    if (result.analysis_mode === "MOCK") {
      title = "Mock mode does not trace rings";
      text = "Choose a tracking method on the left to analyse this photograph.";
    }
    return h("section", { class: "section" }, head, h("div", { class: "callout" }, h("strong", { text: title }), text));
  }

  // Arcs were traced but too few run round to be a ring pattern: they are
  // shown for review, and must not read as a tracked result.
  const unconfirmed = Boolean(imageSpace) && imageSpace.status !== "TRACKED";
  const warning =
    unconfirmed &&
    h(
      "div",
      { class: "callout", "data-tone": "warning" },
      h("strong", {}, icon("warning", 24), "Ring pattern not confirmed"),
      "Only arcs were traced: too few run far enough round the circle to be a ring pattern. They are shown for review only. Check that the reflected rings are in focus, the eye is open and the pattern is inside the frame, then recapture.",
    );
  const count = (band) => tracks.rings.filter((ring) => ring.band === band).length;
  const tally = h(
    "p",
    { class: "tally" },
    h("span", {}, h("b", { text: tracks.rings.length }), ` ${tracks.rings.length === 1 ? "track" : "tracks"}`),
    ...Object.keys(BANDS).map((band) =>
      h("span", { class: "key" }, h("i", { class: `swatch ${band}` }), h("b", { text: count(band) }), ` ${TALLY[band]}`),
    ),
  );
  const note =
    imageSpace?.pattern_core_note ||
    (result.analysis_mode === "EXPERIMENTAL"
      ? "Tracks are sampled on rays about one estimated centre. Tracks observed on less than 45% of the circle are not reported by this method."
      : null);
  return h(
    "section",
    { class: "section" },
    head,
    warning,
    tally,
    trackTable(tracks),
    note && h("p", { class: "hint", text: note }),
  );
}

function facts(pairs) {
  return h(
    "dl",
    { class: "facts" },
    pairs
      .filter((pair) => pair && pair[1] !== null && pair[1] !== undefined && pair[1] !== "")
      .flatMap(([label, value, mono]) => [h("dt", { text: label }), h("dd", { class: mono ? "mono" : null, text: value })]),
  );
}

function measurementsSection(result) {
  const features = result.features || {};
  const centre = result.centre_information || {};
  const imageSpace = result.image_space_rings;
  const pairs = [];
  if (imageSpace?.rings?.length) {
    pairs.push(
      ["Typical ring spacing", imageSpace.ring_period_px ? `${number(imageSpace.ring_period_px)} px` : null],
      ["Rejected fragments", imageSpace.rejected_fragment_count],
      ["Ambiguous track ends", imageSpace.ambiguous_end_count],
      ["Rejected links", imageSpace.rejected_link_count],
    );
  }
  if (centre.status === "DETECTED") {
    pairs.push(["Estimated centre", `${number(centre.x_px)}, ${number(centre.y_px)} px`]);
  }
  if (features.status === "EXTRACTED") {
    pairs.push(
      ["Mean ring spacing", `${number(features.mean_ring_spacing_px, 2)} px`],
      ["Spacing variation (SD)", `${number(features.ring_spacing_stddev_px, 2)} px`],
      ["Mean radial asymmetry", `${number(features.mean_radial_asymmetry_px, 2)} px`],
    );
  }
  if (!pairs.some((pair) => pair[1] !== null && pair[1] !== undefined)) return null;
  return h(
    "section",
    { class: "section" },
    h(
      "div",
      { class: "section-head" },
      h("h3", { class: "section-title", text: "Pixel measurements" }),
      h("span", { class: "section-aside", text: "Image pixels, uncalibrated" }),
    ),
    facts(pairs),
  );
}

function imageSection(result) {
  const quality = result.quality_measurements || {};
  const measured = quality.status === "MEASURED";
  return h(
    "section",
    { class: "section" },
    h(
      "div",
      { class: "section-head" },
      h("h3", { class: "section-title", text: "Image statistics" }),
      measured && h("span", { class: "section-aside", text: "No validated thresholds" }),
    ),
    facts([
      quality.image_width_px && ["Frame", `${quality.image_width_px} × ${quality.image_height_px} px · ${quality.source_format || ""}`],
      measured && ["Sharpness (Laplacian variance)", number(quality.blur_laplacian_variance)],
      measured && ["Mean brightness", `${number(quality.brightness_mean)} of 255`],
      measured && ["Contrast (SD)", number(quality.contrast_stddev)],
      measured && ["Underexposed pixels", percent(quality.underexposed_pixel_fraction, 1)],
      measured && ["Saturated pixels", percent(quality.saturated_pixel_fraction, 1)],
      quality.visible_ring_coverage_fraction !== null &&
        quality.visible_ring_coverage_fraction !== undefined && [
          "Sectors with rings",
          `${quality.sector_count - quality.missing_sector_count} of ${quality.sector_count}`,
        ],
      !measured && ["Statistics", "Not measured in this mode"],
    ]),
  );
}

function stagesSection(result) {
  const stages = result.stage_execution || [];
  const failed = stages.filter((stage) => stage.state === "FAILED" || stage.state === "BLOCKED").length;
  const ran = stages.filter((stage) => stage.state !== "NOT_RUN").length;
  const stateIcon = { PASSED: "check", FAILED: "cross", BLOCKED: "cross", NOT_RUN: "dash" };
  return h(
    "details",
    { class: "section", open: failed > 0 && result.status !== "MANUAL_REVIEW" },
    h(
      "summary",
      {},
      "Pipeline stages",
      h("span", {
        class: "section-aside",
        text: `${ran} of ${stages.length} ran${failed ? `, ${failed} failed` : ""}`,
      }),
    ),
    h(
      "ol",
      { class: "stage-list" },
      stages.map((stage) =>
        h(
          "li",
          { "data-state": stage.state },
          icon(stateIcon[stage.state] || "dash"),
          h(
            "span",
            { class: "stage-name" },
            sentence(stage.stage_name),
            h("span", { class: "stage-state", text: words(stage.state) }),
          ),
          h("span", { class: "stage-message", text: stage.message }),
        ),
      ),
    ),
  );
}

function reviewImagesSection(result) {
  for (const url of state.reviewUrls) URL.revokeObjectURL(url);
  state.reviewUrls = [];
  const images = (result.artifact_references || []).filter((artifact) => artifact.data_base64);
  if (!images.length) return null;
  const links = images.map((artifact) => {
    const bytes = Uint8Array.from(atob(artifact.data_base64), (c) => c.charCodeAt(0));
    const url = URL.createObjectURL(new Blob([bytes], { type: artifact.media_type || "image/png" }));
    state.reviewUrls.push(url);
    const label = sentence(artifact.artifact_type || "review image");
    return h("a", { href: url, target: "_blank", rel: "noopener" }, h("img", { src: url, alt: "", loading: "lazy" }), label);
  });
  return h(
    "details",
    { class: "section" },
    h("summary", {}, "Service review images", h("span", { class: "section-aside", text: plural(images.length, "image") })),
    h("div", { class: "review-images" }, links),
  );
}

function recordSection(result, seconds) {
  const when = (value) => (value ? new Date(value).toLocaleString() : null);
  return h(
    "details",
    { class: "section" },
    h("summary", {}, "Record", h("span", { class: "section-aside", text: "For reproducing this analysis" })),
    facts([
      ["Analysis ID", result.analysis_id, true],
      ["Analysed", `${when(result.timestamp)} (${number(seconds)} s)`],
      ["Patient code", result.anonymous_patient_id, true],
      ["Eye", result.eye],
      ["Session", result.capture_session_id, true],
      ["Operator", result.operator_id, true],
      ["Captured", when(result.capture_timestamp)],
      ["Method", result.analysis_mode, true],
      ["Processing version", result.processing_configuration_version, true],
      ["Software", `v${result.software_version} · schema ${result.schema_version}`],
      ["Device", result.device_version, true],
      ["Calibration", `${words(result.calibration_status || "unknown")}${result.calibration_identifier ? ` · ${result.calibration_identifier}` : ""}`],
      ["Image SHA-256", result.original_image_sha256, true],
      ["Device configuration", result.device_configuration_hash, true],
      ["Model SHA-256", result.image_space_rings?.model_sha256, true],
    ]),
  );
}

function downloadResult(result) {
  const blob = new Blob([JSON.stringify(result, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = h("a", {
    href: url,
    download: `kerascan_${result.anonymous_patient_id}_${result.eye}_${result.analysis_id.slice(0, 8)}.json`,
  });
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function renderResult(result, seconds) {
  const tracks = readTracks(result);
  const quality = result.quality_measurements || {};
  if (quality.image_width_px && quality.image_height_px) {
    setFrame(quality.image_width_px, quality.image_height_px);
  }
  state.result = result;
  state.rings = tracks.rings;
  state.patternBox = describe(tracks);
  state.hovered = null;
  state.selected = null;

  drawOverlay(tracks);
  enableLayers(tracks);
  refreshFocus();
  fitTo(tracks.rings.length ? "pattern" : "frame");

  const [title, tone] = STATUS[result.status] || [sentence(result.status || "Unknown status"), "neutral"];
  const toneIcon = { warning: "warning", serious: "warning", critical: "blocked", neutral: "info" }[tone];
  const download = h("button", { type: "button", class: "button small", text: "Download result (JSON)" });
  download.addEventListener("click", () => downloadResult(result));

  const sections = [
    h(
      "div",
      { class: "status", "data-tone": tone },
      icon(toneIcon, 24, "status-icon"),
      h("p", { class: "status-title", text: title }),
      h("p", { class: "status-message", text: result.message }),
      (result.reason_codes || []).length > 0 &&
        h(
          "ul",
          { class: "reasons" },
          result.reason_codes.map((code) =>
            h("li", {}, h("span", { text: REASONS[code] || sentence(code) }), h("code", { text: code })),
          ),
        ),
    ),
    tracksSection(result, tracks),
    measurementsSection(result),
    imageSection(result),
    stagesSection(result),
    reviewImagesSection(result),
    recordSection(result, seconds),
    h("div", { class: "actions" }, download),
    h("p", { class: "disclaimer", text: result.screening_disclaimer }),
  ];
  $("results-body").replaceChildren(...sections.filter(Boolean));

  const near = tracks.rings.filter((ring) => ring.band === "full").length;
  const unconfirmed = result.image_space_rings && result.image_space_rings.status !== "TRACKED";
  let summary = `${title}. No rings were traced.`;
  if (tracks.rings.length) {
    summary = unconfirmed
      ? `${title}. Ring pattern not confirmed: ${plural(tracks.rings.length, "arc")} shown for review only.`
      : `${title}. ${plural(tracks.rings.length, "track")} traced, ${near} near-complete.`;
  }
  $("live").textContent = summary;
  if (window.matchMedia("(max-width: 799px)").matches) {
    document.querySelector(".viewer").scrollIntoView({
      behavior: reducedMotion.matches ? "auto" : "smooth",
      block: "start",
    });
  }
}

function clearResult() {
  state.result = null;
  state.rings = [];
  state.patternBox = null;
  state.hovered = null;
  state.selected = null;
  $("overlay").replaceChildren();
  delete $("overlay").dataset.focus;
  enableLayers({ rings: [], core: null, region: null });
  hideTooltip();
  $("live").textContent = "";
  $("results-body").replaceChildren(
    h(
      "div",
      { class: "results-empty" },
      h("p", { text: "Nothing analysed yet." }),
      h("p", {
        class: "hint",
        text: "A result lists every traced ring with how much of its circle was observed, the image statistics, each pipeline stage and the record needed to reproduce it.",
      }),
    ),
  );
}

// ---------- form ----------

const FIELDS = {
  anonymous_patient_id: "patient",
  capture_session_id: "session",
  operator_id: "operator",
  device_version: "device",
  capture_timestamp: "captured",
  eye: "eye",
};

function localTimestamp(value) {
  if (!value || Number.isNaN(new Date(value).getTime())) return null;
  const offset = -new Date(value).getTimezoneOffset();
  const pad = (n) => String(Math.abs(n)).padStart(2, "0");
  return `${value.length === 16 ? `${value}:00` : value}${offset >= 0 ? "+" : "-"}${pad(Math.trunc(Math.abs(offset) / 60))}:${pad(Math.abs(offset) % 60)}`;
}

function setFieldError(id, message) {
  setError(id, message);
  if (id === "eye") $("eye-group").dataset.invalid = String(Boolean(message));
  else if (id === "photo") $("dropzone").dataset.invalid = String(Boolean(message));
  else $(id).setAttribute("aria-invalid", String(Boolean(message)));
}

function validate(form) {
  const data = new FormData(form);
  const text = (name) => String(data.get(name) || "").trim();
  const patient = text("anonymous_patient_id");
  const problems = {
    photo: state.file ? "" : "Choose a photograph to analyse.",
    patient: !patient
      ? "Enter the patient code."
      : PATIENT_CODE.test(patient)
        ? ""
        : "Use a project-issued code such as P001.",
    eye: data.get("eye") ? "" : "Select the eye.",
    session: text("capture_session_id") ? "" : "Enter the session ID.",
    operator: text("operator_id") ? "" : "Enter the operator ID.",
    device: text("device_version") ? "" : "Select the device.",
    captured: localTimestamp(text("capture_timestamp")) ? "" : "Enter the capture date and time.",
  };
  let first = null;
  for (const [id, message] of Object.entries(problems)) {
    setFieldError(id, message);
    if (message && !first) first = id;
  }
  setError("form", "");
  if (first) {
    const target = { photo: $("photo-input"), eye: form.elements.eye[0] }[first] || $(first);
    target.focus();
    return null;
  }
  return {
    schema_version: "1.1.0",
    anonymous_patient_id: patient,
    eye: data.get("eye"),
    capture_session_id: text("capture_session_id"),
    device_version: text("device_version"),
    operator_id: text("operator_id"),
    capture_timestamp: localTimestamp(text("capture_timestamp")),
    analysis_mode: data.get("analysis_mode"),
  };
}

function setBusy(busy) {
  $("run").disabled = busy;
  $("run").dataset.busy = String(busy);
  $("cancel").hidden = !busy;
  $("scan").hidden = !busy;
  if (!busy) $("run-label").textContent = "Analyse photograph";
}

async function analyse(event) {
  event.preventDefault();
  const metadata = validate(event.target);
  if (!metadata || state.request) return;

  const body = new FormData();
  body.append("metadata", JSON.stringify(metadata));
  // The service only reads the extension, so the original file name stays here.
  const extension = state.file.name.match(/\.[^.]+$/)[0].toLowerCase();
  body.append("image", state.file, `capture${extension}`);
  const url = endpoint("analyze");
  if ($("include-overlays").checked) url.searchParams.set("include_overlays", "true");

  const controller = new AbortController();
  state.request = controller;
  const started = performance.now();
  const elapsed = () => (performance.now() - started) / 1000;
  setBusy(true);
  $("run-label").textContent = "Analysing";
  const timer = setInterval(() => {
    $("run-label").textContent = `Analysing · ${Math.round(elapsed())} s`;
  }, 1000);

  try {
    const response = await fetch(url, { method: "POST", body, signal: controller.signal });
    const payload = await response.json().catch(() => null);
    if (response.ok && payload) renderResult(payload, elapsed());
    else showFailure(response.status, payload);
  } catch (error) {
    if (error.name !== "AbortError") {
      setError("form", "The analysis service did not respond. Check that it is running, then try again.");
      serviceDown();
    }
  } finally {
    clearInterval(timer);
    state.request = null;
    setBusy(false);
  }
}

function showFailure(status, payload) {
  const detail = [payload?.message, payload?.instruction].filter(Boolean).join(". ");
  if (status === 422 && payload?.errors?.length) {
    let unplaced = "";
    for (const problem of payload.errors) {
      const id = FIELDS[problem.location?.[0]];
      if (id) setFieldError(id, sentence(problem.message));
      else unplaced += `${problem.location?.join(".") || "metadata"}: ${problem.message}. `;
    }
    setError("form", unplaced || "Some capture details were not accepted. See the marked fields.");
  } else if (status === 413) {
    setFieldError("photo", detail || "This photograph is too large for the service.");
  } else if (status === 503) {
    setError("form", "The analysis service is busy with another photograph. Try again in a moment.");
  } else {
    setError("form", detail || `The analysis failed (HTTP ${status}). Try again.`);
  }
}

// ---------- wiring ----------

function bindPhotoInput() {
  const input = $("photo-input");
  input.addEventListener("change", () => {
    if (input.files[0]) choosePhoto(input.files[0]);
    input.value = "";
  });

  let depth = 0;
  const hasFiles = (event) => [...(event.dataTransfer?.types || [])].includes("Files");
  window.addEventListener("dragenter", (event) => {
    if (!hasFiles(event)) return;
    depth += 1;
    $("drop-veil").hidden = false;
  });
  window.addEventListener("dragover", (event) => {
    if (hasFiles(event)) event.preventDefault();
  });
  window.addEventListener("dragleave", (event) => {
    if (!hasFiles(event)) return;
    depth = Math.max(depth - 1, 0);
    if (!depth) $("drop-veil").hidden = true;
  });
  window.addEventListener("drop", (event) => {
    if (!hasFiles(event)) return;
    event.preventDefault();
    depth = 0;
    $("drop-veil").hidden = true;
    if (event.dataTransfer.files[0]) choosePhoto(event.dataTransfer.files[0]);
  });
}

function start() {
  const now = new Date();
  const pad = (n) => String(n).padStart(2, "0");
  $("captured").value =
    `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}T${pad(now.getHours())}:${pad(now.getMinutes())}:${pad(now.getSeconds())}`;
  $("captured-hint").textContent = `Local time, UTC${localTimestamp($("captured").value).slice(-6)}.`;

  bindPhotoInput();
  bindStage();
  $("capture-form").addEventListener("submit", analyse);
  $("cancel").addEventListener("click", () => state.request?.abort());
  $("service-retry").addEventListener("click", connect);
  $("device").addEventListener("change", showCalibration);

  for (const [id, attribute] of LAYERS) {
    $(id).addEventListener("click", () =>
      setLayer(id, attribute, $(id).getAttribute("aria-pressed") !== "true"),
    );
  }
  $("zoom-in").addEventListener("click", () => zoomCentre(1.4));
  $("zoom-out").addEventListener("click", () => zoomCentre(1 / 1.4));
  $("zoom-fit").addEventListener("click", () => fitTo("frame"));
  $("zoom-pattern").addEventListener("click", () => fitTo("pattern"));

  for (const [name, id] of Object.entries(FIELDS)) {
    for (const control of document.getElementsByName(name)) {
      control.addEventListener("input", () => setFieldError(id, ""));
    }
  }
  connect();
}

start();
