/* CF-DEMO #21 — 3D Cognitive Memory Explorer front end.
 *
 * Every fact rendered here arrives from the Python/Relate backend: the node
 * set, the relationships, the recall routes and the verification verdicts are
 * produced by the accepted memory stack, never by this file.
 */

(function () {
  "use strict";

  var STATE = {
    nodes: [],
    links: [],
    nodeById: new Map(),
    linkByPair: new Map(),
    activeNodes: new Set(),
    routeLinks: new Set(),
    routeNodeIds: new Set(),
    selected: null,
    knownNodes: new Set(),
    entering: new Map(),
    verification: []
  };

  var Graph = null;
  var labelLayer = document.getElementById("labels");
  var labelNodes = new Map();
  var glowTexture = null;
  var toastTimer = null;
  var motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
  var motionPaused = motionQuery.matches;
  var routeTimers = [];
  var graphReady = false;
  var fitPending = false;
  var graphSignature = "";
  var labelsVisible = true;
  var hiddenTypes = new Set();
  var connectedNodes = new Set();
  var hoveredNode = null;
  var pollBusy = false;
  var searchTerm = "";
  var viewMode = "graph";
  var hiddenCategories = new Set();
  var settings = { nodeSize: 1, linkDist: 1, glow: 1, charge: -120, speed: 1,
                   showLinks: true, autoRotate: false, physics: true };
  var modalOpener = null;

  // ---------------------------------------------------------------- utils

  function $(id) { return document.getElementById(id); }

  function toast(message, kind) {
    var node = $("toast");
    node.textContent = message;
    node.className = "toast" + (kind ? " " + kind : "");
    node.hidden = false;
    if (toastTimer) { clearTimeout(toastTimer); }
    toastTimer = setTimeout(function () { node.hidden = true; }, 4200);
  }

  function request(method, path, body) {
    var controller = new AbortController();
    var timer = setTimeout(function () { controller.abort(); }, 60000);
    var options = { method: method, signal: controller.signal, credentials: "same-origin" };
    if (body !== undefined) {
      options.headers = { "Content-Type": "application/json" };
      options.body = JSON.stringify(body);
    }
    return fetch(path, options).then(async function (response) {
      var payload = await response.json();
      if (!response.ok) { throw new Error(payload.error || "HTTP " + response.status); }
      return payload;
    }).finally(function () { clearTimeout(timer); });
  }

  // Every adapter method reaches the Python API. There is no client fixture,
  // generated hash, inferred verification verdict or fabricated activity.
  var API = Object.freeze({
    loadGraph: function () { return request("GET", "/api/graph"); },
    getMemory: function (id) { return request("GET", "/api/memory?id=" + encodeURIComponent(id)); },
    createMemory: function (data) { return request("POST", "/api/memory", data); },
    recall: function (cue, goal) { return request("POST", "/api/recall", {cue: cue, goal: goal}); },
    verifyEvidence: function (solutionId) { return request("POST", "/api/verify", {solution_id: solutionId}); },
    getActivity: function () { return request("GET", "/api/activity"); },
    getProjects: function () { return request("GET", "/api/projects"); },
    getSnapshots: function () { return request("GET", "/api/snapshots"); }
  });
  window.ContextForgeAPI = API;

  function shortHash(value) {
    if (!value) { return "—"; }
    return value.length > 22 ? value.slice(0, 12) + "…" + value.slice(-8) : value;
  }

  function pairKey(a, b) { return a + "|" + b; }

  function linkEndpoints(link) {
    var source = link.source && link.source.id !== undefined ? link.source.id : link.source;
    var target = link.target && link.target.id !== undefined ? link.target.id : link.target;
    return [source, target];
  }

  // ------------------------------------------------------- three materials

  function getGlowTexture() {
    if (glowTexture) { return glowTexture; }
    var size = 128;
    var canvas = document.createElement("canvas");
    canvas.width = size;
    canvas.height = size;
    var context = canvas.getContext("2d");
    var gradient = context.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
    gradient.addColorStop(0.0, "rgba(255,255,255,1)");
    gradient.addColorStop(0.22, "rgba(255,255,255,0.55)");
    gradient.addColorStop(0.55, "rgba(255,255,255,0.13)");
    gradient.addColorStop(1.0, "rgba(255,255,255,0)");
    context.fillStyle = gradient;
    context.fillRect(0, 0, size, size);
    glowTexture = new THREE.CanvasTexture(canvas);
    glowTexture.needsUpdate = true;
    return glowTexture;
  }

  function buildNodeObject(node) {
    var group = new THREE.Group();
    var core = new THREE.Mesh(
      new THREE.SphereGeometry((node.radius || 4) * (node.group === "entity" ? 1.15 : 0.85), 24, 18),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(node.color), transparent: true, opacity: 0.96 })
    );
    group.add(core);
    var halo = new THREE.Sprite(new THREE.SpriteMaterial({
      map: getGlowTexture(),
      color: new THREE.Color(node.color),
      transparent: true,
      opacity: node.group === "observation" ? 0.24 : 0.5,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      depthTest: true
    }));
    var haloSize = (node.radius || 4) * 5.2;
    halo.scale.set(haloSize, haloSize, 1);
    group.add(halo);
    group.userData.core = core;
    group.userData.halo = halo;
    group.userData.baseHalo = haloSize;
    group.userData.baseColor = node.color;
    // The soft sprite must not intercept clicks intended for a nearby core.
    halo.raycast = function () {};
    return group;
  }

  // ------------------------------------------------------------ projection

  function transform4(matrix, x, y, z) {
    var e = matrix.elements;
    return [
      e[0] * x + e[4] * y + e[8] * z + e[12],
      e[1] * x + e[5] * y + e[9] * z + e[13],
      e[2] * x + e[6] * y + e[10] * z + e[14],
      e[3] * x + e[7] * y + e[11] * z + e[15]
    ];
  }

  function projectNode(node) {
    if (!Graph) { return null; }
    var camera = typeof Graph.camera === "function" ? Graph.camera() : Graph.camera;
    if (!camera || !camera.matrixWorldInverse || !camera.projectionMatrix) { return null; }
    if (node.x === undefined) { return null; }
    // Project the rendered object, not the simulation's next position. Use the
    // graph's camera/viewport conversion so canvas and labels share coordinates.
    camera.updateMatrixWorld();
    var position = node.__threeObj ? node.__threeObj.position : node;
    var view = transform4(camera.matrixWorldInverse, position.x, position.y, position.z);
    if (view[3] === 0) { return null; }
    var clip = transform4(camera.projectionMatrix, view[0], view[1], view[2]);
    if (clip[3] === 0) { return null; }
    var ndcX = clip[0] / clip[3];
    var ndcY = clip[1] / clip[3];
    var ndcZ = clip[2] / clip[3];
    var point = Graph.graph2ScreenCoords(position.x, position.y, position.z);
    return {
      x: point.x, y: point.y,
      visible: clip[3] > 0 && ndcZ > -1 && ndcZ < 1 && ndcX > -1 && ndcX < 1 && ndcY > -1 && ndcY < 1
    };
  }

  // --------------------------------------------------------------- labels

  function labelFor(node) {
    var existing = labelNodes.get(node.id);
    if (!existing) {
      var element = document.createElement("div");
      element.className = "node-label";
      element.textContent = node.label.replace(/^[^·]+ · /, "");
      element.dataset.nodeId = node.id;
      element.style.setProperty("--node-color", node.color);
      labelLayer.appendChild(element);
      existing = element;
      labelNodes.set(node.id, element);
    }
    return existing;
  }

  function shouldLabel(node) {
    if (!labelsVisible || !nodeVisible(node)) { return false; }
    if (STATE.selected === node || hoveredNode === node) { return true; }
    if (node.group === "entity") { return true; }
    if (node.group === "episode") { return STATE.activeNodes.has(node.id); }
    return false;
  }

  function syncLabels() {
    var occupied = [];
    var host = $("graph");
    var width = host.clientWidth;
    var height = host.clientHeight;
    STATE.nodes.slice().sort(function (a, b) {
      return Number(b === STATE.selected || STATE.activeNodes.has(b.id)) - Number(a === STATE.selected || STATE.activeNodes.has(a.id));
    }).forEach(function (node) {
      if (!shouldLabel(node)) {
        var hidden = labelNodes.get(node.id);
        if (hidden) { hidden.style.display = "none"; }
        return;
      }
      var element = labelFor(node);
      var point = projectNode(node);
      if (!point || !point.visible) { element.style.display = "none"; return; }
      element.style.display = "block";
      var labelWidth = element.offsetWidth;
      var x = point.x + 13;
      if (x + labelWidth > width - 4) { x = point.x - labelWidth - 13; }
      var y = Math.max(2, Math.min(height - 22, point.y - 10));
      var box = { x: x, y: y, right: x + labelWidth, bottom: y + 22 };
      var priority = node === STATE.selected || node === hoveredNode;
      var collision = occupied.some(function (other) { return box.x < other.right + 4 && box.right + 4 > other.x && box.y < other.bottom && box.bottom > other.y; });
      if (collision && !priority) { element.style.display = "none"; return; }
      occupied.push(box);
      element.dataset.x = point.x.toFixed(2);
      element.dataset.y = point.y.toFixed(2);
      element.style.transform = "translate(" + x.toFixed(1) + "px," + y.toFixed(1) + "px)";
      element.classList.toggle("active", STATE.activeNodes.has(node.id));
      element.classList.toggle("selected", STATE.selected === node);
      element.classList.toggle("dimmed", nodeDimmed(node));
    });
  }

  // ---------------------------------------------------------------- graph

  function nodeColor(node) {
    if (STATE.activeNodes.has(node.id)) { return "#ffffff"; }
    return node.color;
  }

  function linkColor(link) {
    var endpoints = linkEndpoints(link);
    if (STATE.routeLinks.has(pairKey(endpoints[0], endpoints[1])) ||
        STATE.routeLinks.has(pairKey(endpoints[1], endpoints[0]))) {
      return "rgba(255,255,255,0.95)";
    }
    if (hasFocus() && (!focused(endpoints[0]) || !focused(endpoints[1]))) { return "rgba(100,120,150,0.07)"; }
    if (STATE.selected && (endpoints[0] === STATE.selected.id || endpoints[1] === STATE.selected.id)) { return "rgba(192,180,236,0.8)"; }
    if (link.kind === "RELATES") { return "rgba(150,133,203,0.58)"; }
    if (link.kind === "EVIDENCE" || link.kind === "OBSERVATION_SOURCE") {
      return "rgba(146,123,192,0.34)";
    }
    if (link.kind === "EPISODE_SOURCE") { return "rgba(76,154,255,0.40)"; }
    return "rgba(115,140,175,0.29)";
  }

  function particleColor(link) {
    var endpoints = linkEndpoints(link);
    if (STATE.routeLinks.has(pairKey(endpoints[0], endpoints[1])) ||
        STATE.routeLinks.has(pairKey(endpoints[1], endpoints[0]))) {
      return "#ffffff";
    }
    return "rgba(0,0,0,0)";
  }

  function buildGraph() {
    var container = $("graph");
    Graph = ForceGraph3D({ controlType: "orbit" })(container)
      .backgroundColor("#000000")
      .showNavInfo(false)
      .warmupTicks(100)
      .cooldownTicks(motionPaused ? 0 : 100)
      .nodeVisibility(nodeVisible)
      .linkVisibility(linkVisible)
      .nodeVal(function () { return 1; })
      .nodeColor(nodeColor)
      .nodeThreeObject(function (node) {
        try {
          return buildNodeObject(node);
        } catch (error) {
          console.warn("custom node object unavailable", error);
          return undefined;
        }
      })
      .nodeLabel(function (node) {
        return "<div style='font-family:system-ui;font-size:12px'>" +
          "<b>" + escapeHtml(node.label) + "</b><br>" +
          "<span style='opacity:.7'>" + escapeHtml(node.category) + " · " +
          escapeHtml(node.group) + "</span></div>";
      })
      .linkColor(linkColor)
      .linkWidth(linkWidth)
      .linkOpacity(0.9)
      .linkDirectionalParticles(function (link) { return isRoute(link) && !motionPaused ? 4 : 0; })
      .linkDirectionalParticleColor(particleColor)
      .linkDirectionalParticleWidth(2.6)
      .linkDirectionalParticleSpeed(0.012)
      .onNodeClick(function (node) { selectNode(node); })
      .onBackgroundClick(clearSelection)
      .onLinkClick(function (link) { showLink(link); })
      .onNodeHover(function (node) {
        hoveredNode = node;
        container.style.cursor = node ? "pointer" : "default";
      })
      .onEngineTick(function () { graphReady = true; })
      .onEngineStop(function () { graphReady = true; if (fitPending) { fitPending = false; fitGraph(); } });

    Graph.d3Force("charge").strength(function (node) { return node.group === "entity" ? -230 : -28; });
    Graph.d3Force("link").distance(function (link) { return link.kind === "RELATES" ? 105 : 42; });
    // Spatial gravity contains disconnected provenance without inventing edges.
    Graph.d3Force("workspace-center", function (alpha) {
      STATE.nodes.forEach(function (node) {
        node.vx -= (node.x || 0) * alpha * 0.018;
        node.vy -= (node.y || 0) * alpha * 0.018;
        node.vz -= (node.z || 0) * alpha * 0.018;
      });
    });
    Graph.controls().enableDamping = !motionPaused;
    Graph.controls().dampingFactor = 0.12;
    Graph.controls().rotateSpeed = 0.6;
    Graph.controls().zoomSpeed = 0.8;
    Graph.controls().minDistance = 70;
    Graph.controls().maxDistance = 3000;
    resizeGraph();
    new ResizeObserver(function () { resizeGraph(); if (graphReady) { fitGraph(); } }).observe(container);
  }

  function isRoute(link) {
    var ends = linkEndpoints(link);
    return STATE.routeLinks.has(pairKey(ends[0], ends[1])) ||
      STATE.routeLinks.has(pairKey(ends[1], ends[0]));
  }

  function resizeGraph() {
    if (!Graph) { return; }
    var host = $("graph");
    Graph.width(host.clientWidth).height(host.clientHeight);
    syncLabels();
  }

  function semanticCategory(node) {
    if (["DOCUMENT", "EVIDENCE", "SOURCE", "OBSERVATION"].includes(node.category)) { return "document"; }
    if (node.category === "FAILURE") { return "failure"; }
    if (node.category === "UNCERTAIN") { return "uncertain"; }
    if (node.category === "OUTCOME") {
      var verdict = typeof node.detail.verification === "string" ? node.detail.verification : node.detail.verification?.verdict;
      return verdict === "REUSE" ? "success" : "uncertain";
    }
    return "task";
  }
  function nodeVisible(node) {
    return !hiddenTypes.has(node.group) && !hiddenCategories.has(semanticCategory(node)) &&
      (viewMode !== "episodic" || node.group === "episode") &&
      (!searchTerm || [node.id, node.label, JSON.stringify(node.detail || {})].join(" ").toLowerCase().includes(searchTerm));
  }
  function linkVisible(link) { return settings.showLinks && linkEndpoints(link).every(function (id) { var node = STATE.nodeById.get(id); return node && nodeVisible(node); }); }
  function hasFocus() { return connectedNodes.size > 0 || STATE.activeNodes.size > 0 || STATE.routeNodeIds.size > 0; }
  function focused(id) { return connectedNodes.has(id) || STATE.activeNodes.has(id) || STATE.routeNodeIds.has(id); }
  function nodeDimmed(node) { return hasFocus() && !focused(node.id); }
  function linkWidth(link) { return isRoute(link) ? 2 : link.kind === "RELATES" ? 1.2 : 0.65; }
  function fitGraph() {
    if (!Graph || !graphReady || !STATE.nodes.some(nodeVisible)) { return; }
    var nodes = STATE.nodes.filter(function (node) { return nodeVisible(node) && Number.isFinite(node.x); });
    if (!nodes.length) { return; }
    var bounds = new THREE.Box3();
    nodes.forEach(function (node) { bounds.expandByPoint(new THREE.Vector3(node.x, node.y, node.z)); });
    var center = bounds.getCenter(new THREE.Vector3());
    var camera = Graph.camera();
    var direction = new THREE.Vector3().subVectors(camera.position, Graph.controls().target).normalize();
    var inverseRotation = camera.quaternion.clone().invert();
    var tanV = Math.tan(camera.fov * Math.PI / 360);
    var host = $("graph");
    // Fit each point in camera space, including its depth. The library's box
    // fit can clip near-camera nodes in a deep network. Reserve label space.
    var tanH = tanV * camera.aspect * Math.max(0.35, (host.clientWidth - 180) / host.clientWidth);
    tanV *= Math.max(0.35, (host.clientHeight - 58) / host.clientHeight);
    var distance = 80;
    nodes.forEach(function (node) {
      var local = new THREE.Vector3(node.x, node.y, node.z).sub(center).applyQuaternion(inverseRotation);
      var radius = (node.radius || 4) * 1.2;
      distance = Math.max(distance, local.z + (Math.abs(local.x) + radius) / tanH, local.z + (Math.abs(local.y) + radius) / tanV);
    });
    var position = direction.multiplyScalar(distance).add(center);
    Graph.cameraPosition(position, center, motionPaused ? 0 : 550);
  }
  function updateGraphStyle() {
    if (!Graph) { return; }
    Graph.nodeVisibility(nodeVisible).linkVisibility(linkVisible).linkColor(linkColor).linkWidth(linkWidth);
    Graph.linkDirectionalParticleColor(particleColor).linkDirectionalParticles(function (link) { return isRoute(link) && linkVisible(link) && !motionPaused ? 4 : 0; });
    $("graph-empty").hidden = STATE.nodes.length === 0 || STATE.nodes.some(nodeVisible);
    var visible = STATE.nodes.filter(nodeVisible).length;
    $("view-status").textContent = visible + " / " + STATE.nodes.length + " nodes visible";
  }

  function updateMotion() {
    $("btn-motion").textContent = motionPaused ? "Resume motion" : "Pause motion";
    $("btn-motion").setAttribute("aria-pressed", String(motionPaused));
    // Reheating before graphData's deferred update creates an undefined layout.
    if (!Graph || !graphReady) { return; }
    Graph.linkDirectionalParticles(function (link) { return isRoute(link) && linkVisible(link) && !motionPaused ? 4 : 0; });
    Graph.controls().enableDamping = !motionPaused;
    if (motionPaused) {
      cancelRouteTimers();
      STATE.entering.clear();
      Graph.cooldownTicks(0);
      STATE.nodes.forEach(function (node) {
        if (node.__threeObj) {
          var data = node.__threeObj.userData;
          data.halo.scale.set(data.baseHalo, data.baseHalo, 1);
        }
      });
    } else { Graph.cooldownTicks(settings.physics ? 100 : 0); }
  }

  function cancelRouteTimers() {
    routeTimers.forEach(clearTimeout);
    routeTimers = [];
  }

  function escapeHtml(value) {
    var text = String(value === undefined || value === null ? "" : value);
    return text
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  // -------------------------------------------------------------- refresh

  function applyState(payload) {
    var signature = JSON.stringify([payload.nodes, payload.links]);
    var initial = STATE.knownNodes.size === 0;
    var previous = STATE.nodeById;
    STATE.nodes = (payload.nodes || []).map(function (node) {
      var old = previous.get(node.id);
      if (!old) { return node; }
      // Retain simulation coordinates and Three objects on refresh.
      Object.assign(old, node);
      return old;
    });
    STATE.links = payload.links || [];
    STATE.nodeById = new Map();
    STATE.nodes.forEach(function (node) { STATE.nodeById.set(node.id, node); });

    var fresh = [];
    STATE.nodes.forEach(function (node) {
      if (!STATE.knownNodes.has(node.id)) {
        fresh.push(node);
        STATE.knownNodes.add(node.id);
      }
    });

    STATE.linkByPair.clear();
    STATE.links.forEach(function (link) {
      var endpoints = linkEndpoints(link);
      STATE.linkByPair.set(pairKey(endpoints[0], endpoints[1]), link);
      STATE.linkByPair.set(pairKey(endpoints[1], endpoints[0]), link);
    });

    if (Graph && signature !== graphSignature) {
      graphSignature = signature;
      fitPending = true;
      Graph.graphData({ nodes: STATE.nodes, links: STATE.links });
      Graph.nodeColor(nodeColor);
      Graph.linkColor(linkColor);
      Graph.linkDirectionalParticleColor(particleColor);
      // Replaced/removed records must not leave detached DOM labels behind.
      labelNodes.forEach(function (element, id) { if (!STATE.nodeById.has(id)) { element.remove(); labelNodes.delete(id); } });
    }

    fresh.forEach(function (node) {
      if (motionPaused || initial) { return; }
      STATE.entering.set(node.id, performance.now());
    });

    renderStatus(payload);
    renderStats(payload.stats || {});
    renderVerification(payload.verifications || []);
    renderSuggestions(payload.suggestions || []);
    renderFilters();
    updateGraphStyle();
    $("graph-summary").textContent = STATE.nodes.length + " nodes · " + STATE.links.length + " relationships · persisted evidence";
    $("connection-status").classList.remove("offline");
    $("connection-status").replaceChildren(document.createElement("i"), document.createTextNode("Relate connected"));
    $("footer-status").textContent = "Relate connected · CF-DEMO #21";
    var picker = $("input-node");
    var picked = picker.value;
    picker.replaceChildren(new Option("Choose a stored node…", ""));
    STATE.nodes.forEach(function (node) { picker.add(new Option(node.label + " · " + node.group, node.id)); });
    picker.value = picked;
    if (STATE.selected && STATE.nodeById.has(STATE.selected.id)) {
      STATE.selected = STATE.nodeById.get(STATE.selected.id);
      showNode(STATE.selected);
    }
  }

  function refresh() {
    return Promise.all([API.loadGraph(), API.getActivity(), API.getProjects(), API.getSnapshots()])
      .then(function (results) {
        applyState(results[0]);
        renderTimeline(results[1].entries);
        var projects = $("project-select");
        projects.replaceChildren();
        results[2].projects.forEach(function (item) { projects.add(new Option(item.name, item.id)); });
        if (!projects.options.length) { projects.add(new Option("No stored project", "")); }
        var snapshots = $("snapshot-select");
        snapshots.replaceChildren();
        results[3].snapshots.forEach(function (item) {
          var option = new Option(item.name, item.id, item.active, item.active);
          // A historical projection needs a separately accepted API contract.
          // List real snapshots, but never silently show current data as history.
          option.disabled = !item.active;
          if (!item.active) { option.title = "Historical graph view is not implemented"; }
          snapshots.add(option);
        });
        if (!snapshots.options.length) { snapshots.add(new Option("No stored snapshot", "")); }
        $("loading-overlay").hidden = true;
        return results[0];
      });
  }

  // --------------------------------------------------------------- panels

  function renderStatus(payload) {
    $("nav-count-graph").textContent = String(STATE.nodes.length);
    $("nav-count-episodic").textContent = String(payload.stats?.episodes || 0);
    $("stat-stored").textContent = String(payload.stats?.episodes || 0);
    $("stat-verified").textContent = String((payload.verifications || []).filter(function (report) { return report.verdict === "REUSE"; }).length);
    $("dataset-label").textContent = payload.seeded ? "Persisted demonstration data · Relate" : "Empty Relate store. Restart without --no-seed to import the demo.";
  }

  function renderStats(stats) {
    var adjacency = new Map(STATE.nodes.map(function (node) { return [node.id, []]; }));
    var pairs = new Set();
    STATE.links.forEach(function (link) {
      var ends = linkEndpoints(link);
      if (adjacency.has(ends[0]) && adjacency.has(ends[1])) {
        adjacency.get(ends[0]).push(ends[1]); adjacency.get(ends[1]).push(ends[0]);
        if (ends[0] !== ends[1]) { pairs.add(JSON.stringify(ends)); }
      }
    });
    var seen = new Set(), components = 0;
    adjacency.forEach(function (_, id) {
      if (seen.has(id)) { return; }
      components += 1;
      var stack = [id];
      while (stack.length) {
        var current = stack.pop();
        if (seen.has(current)) { continue; }
        seen.add(current); adjacency.get(current).forEach(function (other) { if (!seen.has(other)) stack.push(other); });
      }
    });
    var n = STATE.nodes.length;
    var entries = [["Nodes", n], ["Edges", STATE.links.length], ["Components", components],
                   ["Density", n > 1 ? (pairs.size / (n * (n - 1))).toFixed(3) : "0.000"]];
    $("stats-grid").innerHTML = entries.map(function (entry) {
      return "<div class='stat'><div class='value'>" + escapeHtml(entry[1]) + "</div><div class='label'>" + entry[0] + "</div></div>";
    }).join("");
  }

  function renderTimeline(entries) {
    var list = $("timeline");
    list.innerHTML = entries.slice(-45).reverse().map(function (entry) {
      var date = new Date(entry.at);
      var when = isNaN(date.getTime()) ? "—" : date.toLocaleTimeString([], { hour12: false });
      var level = entry.level === "success" ? "success" : entry.level === "error" ? "error" : "";
      return "<li class='" + level + "'><span class='when'>" + escapeHtml(when) +
        "</span><span class='msg' title='" + escapeHtml(entry.message || "") + "'>" + escapeHtml(entry.message || "") + " <small>(" + escapeHtml(entry.persistence || "session") + ")</small></span></li>";
    }).join("");
  }

  function renderFilters() {
    var groups = [["entity", "Entities"], ["episode", "Episodes"], ["source", "Sources"], ["observation", "Observations"], ["context", "Contexts"], ["snapshot", "Snapshots"]];
    var root = $("type-filters");
    if (!root.children.length) {
      root.innerHTML = groups.map(function (entry) {
        return "<label class='type-filter'><input type='checkbox' checked value='" + entry[0] + "'><span>" + entry[1] + "</span><span class='count'></span></label>";
      }).join("");
      root.addEventListener("change", function (event) {
        if (event.target.checked) { hiddenTypes.delete(event.target.value); }
        else { hiddenTypes.add(event.target.value); }
        updateGraphStyle();
        fitGraph();
      });
    }
    root.querySelectorAll("input").forEach(function (input) {
      input.checked = !hiddenTypes.has(input.value);
      input.parentElement.querySelector(".count").textContent = STATE.nodes.filter(function (node) { return node.group === input.value; }).length;
    });
  }

  function renderVerification(reports) {
    STATE.verification = reports;
    $("verify-list").innerHTML = reports.map(function (report) {
      var verdict = report.verdict || "UNAVAILABLE";
      var sub = report.claim_status
        ? report.claim_status.replace(/_/g, " ").toLowerCase()
        : (report.error || "");
      return "<div class='verify-row'><div><div class='target'>" +
        escapeHtml(report.solution_id) + "</div><div class='sub'>" + escapeHtml(sub) +
        "</div><button type='button' data-verify='" + escapeHtml(report.solution_id) + "'>Verify again</button></div><span class='badge " + escapeHtml(verdict) + "'>" +
        escapeHtml(verdict) + "</span></div>";
    }).join("") || "<div class='empty-note'>No verification targets evaluated.</div>";
  }

  function renderSuggestions(suggestions) {
    $("suggestions").innerHTML = suggestions.map(function (item, index) {
      return "<button type='button' class='suggestion' data-index='" + index + "'>" +
        escapeHtml(item.label) + "</button>";
    }).join("");
    Array.prototype.forEach.call($("suggestions").querySelectorAll(".suggestion"),
      function (button) {
        button.addEventListener("click", function () {
          var item = suggestions[Number(button.getAttribute("data-index"))];
          $("input-cue").value = item.cue;
          $("input-goal").value = item.goal;
          runRecall();
        });
      });
  }

  // ------------------------------------------------------------ inspection

  function selectNode(node) {
    STATE.selected = node;
    connectedNodes = new Set([node.id]);
    STATE.links.forEach(function (link) {
      var ends = linkEndpoints(link);
      if (ends.indexOf(node.id) !== -1) { ends.forEach(function (id) { connectedNodes.add(id); }); }
    });
    $("selection-strip").hidden = false;
    $("selection-text").textContent = node.label + " · " + (connectedNodes.size - 1) + " connections";
    updateGraphStyle();
    if (document.body.classList.contains("right-collapsed") && !document.body.classList.contains("presenting")) { togglePanel("right", false); }
    $("input-node").value = node.id;
    showNode(node);
    API.getMemory(node.id).then(function (result) {
      if (STATE.selected?.id !== node.id) { return; }
      showNode(Object.assign({}, result.memory, { related: result.related }));
    }).catch(function (error) { if (STATE.selected?.id === node.id) toast("Inspector: " + error.message, "error"); });
    if (node.group === "entity") {
      $("input-bind").checked = true;
      $("input-bind").disabled = false;
      $("input-bind").parentElement.querySelector("span").textContent =
        "Bind to selected evidence: " + node.label;
    } else {
      $("input-bind").checked = false;
      $("input-bind").disabled = true;
      $("input-bind").parentElement.querySelector("span").textContent =
        "Bind to the selected evidence node";
    }
  }

  function clearSelection() {
    STATE.selected = null;
    connectedNodes.clear();
    $("input-node").value = "";
    $("inspect-empty").hidden = false;
    $("inspect-body").hidden = true;
    $("selection-strip").hidden = true;
    $("input-bind").checked = false;
    $("input-bind").disabled = true;
    $("input-bind").parentElement.querySelector("span").textContent = "Bind to the selected evidence node";
    updateGraphStyle();
  }

  function focusNode(node) {
    if (!Graph) { return; }
    var camera = Graph.camera().position;
    var target = Graph.controls().target;
    var direction = new THREE.Vector3(camera.x - target.x, camera.y - target.y, camera.z - target.z).normalize().multiplyScalar(180);
    Graph.cameraPosition({ x: node.x + direction.x, y: node.y + direction.y, z: node.z + direction.z }, node, motionPaused ? 0 : 650);
  }

  function showNode(node) {
    if (!node.related) {
      node = Object.assign({}, node, { related: STATE.links.filter(function (link) {
        return linkEndpoints(link).includes(node.id);
      }).map(function (link) {
        var ends = linkEndpoints(link);
        var other = STATE.nodeById.get(ends[0] === node.id ? ends[1] : ends[0]);
        return other ? {id:other.id, label:other.label, relation:link.relation} : null;
      }).filter(Boolean) });
    }
    var detail = node.detail || {};
    var rows = [];
    var provenance = [];
    function row(key, value) {
      if (value === undefined || value === null || value === "") { return; }
      var technical = /id$|sha256|hash|archive|context key|components|producer|model|environment/.test(key);
      (technical ? provenance : rows).push("<dt>" + escapeHtml(key) + "</dt><dd" + (technical ? " class='hash'" : "") + ">" + escapeHtml(value) + "</dd>");
    }
    row("kind", detail.kind);
    row("category", node.category);
    row("group", node.group);
    row("entity id", detail.entity_id);
    row("node id", detail.node_id);
    row("relationship", detail.relationship_id);
    row("relation", detail.relation);
    row("task", detail.task_id);
    row("environment", detail.environment_id);
    row("model", detail.model_id);
    row("components", detail.component_versions ? JSON.stringify(detail.component_versions) : null);
    row("sequence", detail.sequence);
    row("event kind", detail.event_kind);
    row("observed at", detail.observed_at);
    row("origin", detail.origin);
    row("event id", detail.event_id);
    row("producer", detail.producer_id);
    row("snapshot", detail.admitted_snapshot_id || detail.observed_snapshot_id || detail.snapshot_id);
    row("source file", detail.source_file);
    row("locator", detail.source_location);
    row("sha256", detail.source_sha256 || detail.sha256);
    row("archive ref", detail.archive_ref);
    row("archive size", detail.archive_size ? detail.archive_size + " bytes" : null);
    row("content hash", detail.content_hash);
    row("context key", detail.context_key);
    row("verification", typeof detail.verification === "string" ? detail.verification :
      detail.verification ? detail.verification.verdict + " · " + detail.verification.result : null);

    $("inspect-empty").hidden = true;
    $("inspect-body").hidden = false;
    $("inspect-body").innerHTML =
      "<p class='detail-kind'>" + escapeHtml(node.category) + "</p>" +
      "<p class='detail-title'>" + escapeHtml(node.label) + "</p>" +
      "<button id='btn-focus-node' type='button' class='ghost-button'>⌖ Focus this memory</button>" +
      "<dl class='detail-table'>" + rows.join("") + "</dl>" +
      (provenance.length ? "<details class='provenance-details'><summary>Identifiers & provenance</summary><dl class='detail-table'>" + provenance.join("") + "</dl></details>" : "") +
      (detail.payload
        ? "<div class='detail-payload'>" + escapeHtml(detail.payload) + "</div>"
        : "");
    $("btn-focus-node").addEventListener("click", function () { focusNode(STATE.nodeById.get(node.id) || node); });
    if (node.related?.length) {
      var list = document.createElement("div"); list.className = "related-list";
      node.related.forEach(function (related) {
        var button = document.createElement("button"); button.className = "related-item";
        var name = document.createElement("span"); name.textContent = related.label;
        var relation = document.createElement("span"); relation.textContent = related.relation;
        button.append(name, relation);
        button.addEventListener("click", function () { var other = STATE.nodeById.get(related.id); if (other) selectNode(other); });
        list.appendChild(button);
      });
      $("inspect-body").appendChild(list);
    }
  }

  function showLink(link) {
    if (document.body.classList.contains("right-collapsed") && !document.body.classList.contains("presenting")) { togglePanel("right", false); }
    var endpoints = linkEndpoints(link);
    $("inspect-empty").hidden = true;
    $("inspect-body").hidden = false;
    $("inspect-body").innerHTML =
      "<p class='detail-kind'>stored relationship</p>" +
      "<p class='detail-title'>" + escapeHtml(link.relation || link.kind) + "</p>" +
      "<dl class='detail-table'>" +
      "<dt>type</dt><dd>" + escapeHtml(link.kind) + "</dd>" +
      "<dt>label</dt><dd>" + escapeHtml(link.label || "—") + "</dd>" +
      "<dt>source</dt><dd>" + escapeHtml(endpoints[0]) + "</dd>" +
      "<dt>target</dt><dd>" + escapeHtml(endpoints[1]) + "</dd>" +
      "<dt>confidence</dt><dd>" + escapeHtml(link.confidence === undefined ? "—" : link.confidence) + "</dd>" +
      "</dl>";
  }

  // ---------------------------------------------------------------- recall

  function runRecall() {
    if ($("btn-recall").disabled) { return; }
    var cue = $("input-cue").value.trim();
    if (!cue) { toast("Enter a retrieval cue.", "error"); return; }
    var goal = $("input-goal").value;
    $("btn-recall").disabled = true;
    $("btn-recall").textContent = "Recalling…";
    API.recall(cue, goal)
      .then(function (result) {
        applyRecall(result);
        toast("Recall " + result.status + " · " + result.recalled.length + " episodes", "success");
        refresh().catch(function () {});
      })
      .catch(function (error) { toast("Recall failed: " + error.message, "error"); })
      .then(function () { $("btn-recall").disabled = false; $("btn-recall").textContent = "Execute Recall"; });
  }

  function applyRecall(result) {
    cancelRouteTimers();
    STATE.activeNodes = new Set();
    STATE.routeLinks = new Set();
    STATE.routeNodeIds = new Set();

    (result.seeds || []).forEach(function (seed) { STATE.activeNodes.add(seed.episode); });
    (result.recalled || []).forEach(function (item) { STATE.activeNodes.add(item.episode); });
    (result.routes || []).forEach(function (route) {
      route.nodes.forEach(function (id) { STATE.routeNodeIds.add(id); });
      route.steps.forEach(function (step) {
        STATE.routeLinks.add(pairKey(step.from, step.to));
      });
    });

    if (Graph) {
      Graph.nodeColor(nodeColor);
      Graph.linkColor(linkColor);
      Graph.linkDirectionalParticleColor(particleColor);
      Graph.linkDirectionalParticles(function (link) { return isRoute(link) && !motionPaused ? 4 : 0; });
      Graph.linkWidth(linkWidth);
    }
    updateGraphStyle();
    animateRoute();

    var block = $("recall-result");
    block.hidden = false;
    var trace = result.trace || {};
    var html = "<div>status <b class='" + (result.status === "OK" ? "ok" : "warn") + "'>" +
      escapeHtml(result.status) + "</b> · seeds <b>" + (result.seeds || []).length +
      "</b> · recalled <b>" + (result.recalled || []).length + "</b></div>" +
      "<div class='mono'>visited " + escapeHtml(trace.visited) + " · edges " + escapeHtml(trace.edges_scanned) +
      " · evidence " + escapeHtml(trace.evidence_refs) + " · marker " + escapeHtml(trace.marker || "") +
      "</div>";
    (result.routes || []).forEach(function (route) {
      html += "<div class='route'>" + escapeHtml(route.route_type || "evidence") + " · " + route.nodes.map(function (id, index) {
        return (index ? " → " : "") + "<b>" + escapeHtml(id.split(":")[0]) + "</b>:" +
          escapeHtml(id.split(":")[1].slice(0, 10));
      }).join("") + "</div>";
    });
    (result.recalled || []).forEach(function (item) {
      html += "<div class='recalled-memory'>" + escapeHtml(item.payload) + "</div>";
    });
    (result.gaps || []).forEach(function (gap) {
      html += "<div class='warn'>gap " + escapeHtml(gap.code) + "</div>";
    });
    block.innerHTML = html;
  }

  function animateRoute() {
    if (!Graph || motionPaused) { return; }
    var data = Graph.graphData();
    (data.links || []).forEach(function (link) {
      var endpoints = linkEndpoints(link);
      var onRoute = STATE.routeLinks.has(pairKey(endpoints[0], endpoints[1])) ||
        STATE.routeLinks.has(pairKey(endpoints[1], endpoints[0]));
      if (!onRoute) { return; }
      for (var index = 0; index < 14; index += 1) {
        (function (delay) {
          routeTimers.push(setTimeout(function () { if (!motionPaused && isRoute(link)) { Graph.emitParticle(link); } }, delay));
        })(index * 90);
      }
    });
  }

  function clearRecall() {
    cancelRouteTimers();
    STATE.activeNodes = new Set();
    STATE.routeLinks = new Set();
    STATE.routeNodeIds = new Set();
    if (Graph) {
      Graph.nodeColor(nodeColor);
      Graph.linkColor(linkColor);
      Graph.linkDirectionalParticleColor(particleColor);
      Graph.linkDirectionalParticles(0);
    }
    $("recall-result").hidden = true;
    $("recall-result").innerHTML = "";
    updateGraphStyle();
  }

  // --------------------------------------------------------------- memories

  function storeMemory() {
    if ($("btn-store").disabled) { return; }
    var text = $("input-memory").value;
    var title = $("input-title").value.trim();
    if (title) { text = title + "\n\n" + text; }
    if (!text.trim()) {
      toast("Enter a memory before storing it.", "error");
      $("input-memory").focus();
      return;
    }
    var bind = $("input-bind").checked && STATE.selected && STATE.selected.group === "entity";
    var payload = { text: text, task_id: $("input-task").value };
    if (bind) { payload.source_entity_id = STATE.selected.detail.entity_id; }
    $("btn-store").disabled = true;
    $("btn-store").textContent = "Storing…";
    API.createMemory(payload)
      .then(function (receipt) {
        $("input-memory").value = "";
        $("input-title").value = "";
        var block = $("store-result");
        block.hidden = false;
        block.innerHTML = "<div class='ok'>stored</div>" +
          "<div class='mono'>event " + escapeHtml(receipt.event_key.slice(0, 16)) +
          "… · sequence " + escapeHtml(receipt.sequence) + " · " + escapeHtml(receipt.disposition) + "</div>";
        toast("Memory stored as episode #" + receipt.sequence, "success");
        return refresh().catch(function (error) {
          toast("Memory is stored. Refresh the graph to retry loading it: " + error.message, "error");
        });
      })
      .catch(function (error) { toast("Store failed: " + error.message, "error"); })
      .then(function () { $("btn-store").disabled = false; $("btn-store").textContent = "Store memory"; });
  }

  // ------------------------------------------------------------ animation

  function animate() {
    var now = performance.now();
    STATE.entering.forEach(function (started, id) {
      var node = STATE.nodeById.get(id);
      if (!node || !Graph) { STATE.entering.delete(id); return; }
      var object = Graph.graphData && node.__threeObj;
      var progress = Math.min(1, (now - started) / 1400);
      if (object) { object.scale.setScalar((0.9 + 0.1 * progress) * settings.nodeSize); }
      if (progress >= 1) {
        STATE.entering.delete(id);
        if (object && object.userData && object.userData.halo) {
          object.scale.setScalar(settings.nodeSize);
        }
      }
    });

    // Active nodes keep a brighter halo.
    STATE.nodes.forEach(function (node) {
      var object = node.__threeObj;
      if (!object || !object.userData || !object.userData.halo) { return; }
      if (!STATE.entering.has(node.id)) object.scale.setScalar(settings.nodeSize);
      var isActive = STATE.activeNodes.has(node.id);
      var dimmed = nodeDimmed(node);
      object.userData.core.material.color.set(isActive ? "#ffffff" : node.color);
      object.userData.core.material.opacity = dimmed ? 0.17 : 0.96;
      object.userData.halo.material.opacity = (dimmed ? 0.035 : (node.group === "observation" ? 0.24 : 0.5)) * settings.glow;
      var target = (isActive || STATE.selected === node ? 1.35 : 1) * object.userData.baseHalo;
      var current = object.userData.halo.scale.x;
      var next = motionPaused ? target : current + (target - current) * 0.12;
      object.userData.halo.scale.set(next, next, 1);
    });

    syncLabels();
    requestAnimationFrame(animate);
  }

  // --------------------------------------------------------------- startup

  function setMemoryTab(name) {
    if (name === "store") {
      modalOpener = document.activeElement;
      $("new-memory-modal").hidden = false;
      $("input-title").focus();
    } else { $("panel-query").hidden = false; $("panel-verify").hidden = true; }
  }
  function closeModal() {
    $("new-memory-modal").hidden = true;
    if (modalOpener?.isConnected) modalOpener.focus();
  }

  function togglePanel(side, collapsed) {
    var value = collapsed === undefined ? !document.body.classList.contains(side + "-collapsed") : collapsed;
    document.body.classList.toggle(side + "-collapsed", value);
    $("btn-" + side + "-panel").setAttribute("aria-expanded", String(!value));
  }

  function setPresentation(enabled) {
    if (enabled === document.body.classList.contains("presenting")) { return; }
    document.body.classList.toggle("presenting", enabled);
    $("btn-present").setAttribute("aria-pressed", String(enabled));
    $("btn-present").querySelector("span").textContent = enabled ? "Exit presentation" : "Present";
    $("btn-present-ws").textContent = enabled ? "Exit presentation" : "▣ Present";
    // Fullscreen is optional: the distraction-free layout also works when a
    // browser or embedded environment declines the native fullscreen request.
    if (enabled && document.documentElement.requestFullscreen) {
      document.documentElement.requestFullscreen().catch(function () {});
    } else if (!enabled && document.fullscreenElement) {
      document.exitFullscreen().catch(function () {});
    }
  }

  function pollState() {
    if (document.hidden || pollBusy || $("btn-store").disabled || $("btn-recall").disabled) { return; }
    pollBusy = true;
    refresh().catch(function () {
      $("connection-status").classList.add("offline");
      $("connection-status").replaceChildren(document.createElement("i"), document.createTextNode("Disconnected"));
      $("footer-status").textContent = "Connection interrupted · retrying";
    }).finally(function () { pollBusy = false; });
  }

  function applyGraphSettings(reheat) {
    if (!Graph) return;
    Graph.d3Force("charge").strength(function (node) { return settings.charge * (node.group === "entity" ? 1.9 : 0.23); });
    Graph.d3Force("link").distance(function (link) { return (link.kind === "RELATES" ? 105 : 42) * settings.linkDist; });
    Graph.controls().autoRotate = settings.autoRotate && !motionPaused;
    Graph.controls().autoRotateSpeed = 0.3 * settings.speed;
    Graph.linkDirectionalParticleSpeed(0.012 * settings.speed);
    Graph.cooldownTicks(settings.physics && !motionPaused ? 100 : 0);
    if (reheat && graphReady && settings.physics && !motionPaused) Graph.d3ReheatSimulation();
    updateGraphStyle();
  }
  function bindEvents() {
    $("btn-recall").addEventListener("click", runRecall);
    $("btn-clear-recall").addEventListener("click", clearRecall);
    $("btn-store").addEventListener("click", storeMemory);
    $("tab-store").addEventListener("click", function () { setMemoryTab("store"); });
    document.querySelectorAll("[data-close-modal]").forEach(function (button) { button.addEventListener("click", closeModal); });
    $("new-memory-modal").addEventListener("click", function (event) { if (event.target === this) closeModal(); });
    document.querySelectorAll("[data-close-panel]").forEach(function (button) { button.addEventListener("click", function () { $("panel-query").hidden = true; $("panel-verify").hidden = true; }); });
    document.querySelectorAll("[data-view]").forEach(function (button) {
      button.addEventListener("click", function () {
        document.querySelectorAll("[data-view]").forEach(function (item) { item.classList.toggle("active", item === button); });
        var view = button.dataset.view;
        $("panel-query").hidden = view !== "recall";
        $("panel-verify").hidden = view !== "evidence";
        viewMode = view === "episodic" ? "episodic" : "graph";
        updateGraphStyle(); fitGraph();
        if (window.innerWidth <= 850) togglePanel("left", true);
      });
    });
    $("btn-reseed").addEventListener("click", function () {
      this.disabled = true;
      refresh().then(function () { toast("Graph refreshed from Relate", "success"); })
        .catch(connectionError).finally(function () { $("btn-reseed").disabled = false; });
    });
    $("btn-retry").addEventListener("click", function () { refresh().catch(connectionError); });
    $("input-node").addEventListener("change", function () { var node = STATE.nodeById.get(this.value); if (node) selectNode(node); else clearSelection(); });
    $("btn-motion").addEventListener("click", function () { motionPaused = !motionPaused; updateMotion(); applyGraphSettings(false); });
    motionQuery.addEventListener("change", function () { motionPaused = motionQuery.matches; updateMotion(); applyGraphSettings(false); });
    $("btn-fit").addEventListener("click", fitGraph);
    $("btn-focus").addEventListener("click", function () { if (STATE.selected) focusNode(STATE.selected); else toast("Select a node first"); });
    $("btn-reset-camera").addEventListener("click", function () { if (Graph) { Graph.cameraPosition({x:0,y:0,z:1000}, {x:0,y:0,z:0}, 0); fitGraph(); } });
    ["btn-clear-selection", "btn-clear-strip"].forEach(function (id) { $(id).addEventListener("click", clearSelection); });
    ["left", "right"].forEach(function (side) { $("btn-" + side + "-panel").addEventListener("click", function () { togglePanel(side); }); });
    ["btn-present", "btn-present-ws"].forEach(function (id) { $(id).addEventListener("click", function () { setPresentation(!document.body.classList.contains("presenting")); }); });
    $("btn-labels").addEventListener("click", function () { labelsVisible = !labelsVisible; this.setAttribute("aria-pressed", String(labelsVisible)); this.setAttribute("aria-checked", String(labelsVisible)); syncLabels(); });
    $("btn-all-types").addEventListener("click", function () { hiddenTypes.clear(); renderFilters(); updateGraphStyle(); fitGraph(); });
    $("btn-settings").addEventListener("click", function () { togglePanel("left", false); $("graph-settings").open = true; $("ctrl-node-size").focus(); });
    $("bottom-header").addEventListener("click", function () { document.body.classList.toggle("activity-collapsed"); this.setAttribute("aria-expanded", String(!document.body.classList.contains("activity-collapsed"))); });
    [["node-size", "nodeSize"], ["link-dist", "linkDist"], ["glow", "glow"], ["charge", "charge"], ["speed", "speed"]].forEach(function (entry) {
      $("ctrl-" + entry[0]).addEventListener("input", function () { settings[entry[1]] = Number(this.value); $("val-" + entry[0]).textContent = entry[1] === "charge" ? this.value : Number(this.value).toFixed(1); applyGraphSettings(entry[1] === "charge" || entry[1] === "linkDist"); });
    });
    [["links", "showLinks"], ["rotate", "autoRotate"], ["physics", "physics"]].forEach(function (entry) {
      $("toggle-" + entry[0]).addEventListener("click", function () { settings[entry[1]] = !settings[entry[1]]; this.setAttribute("aria-checked", String(settings[entry[1]])); applyGraphSettings(entry[1] === "physics"); });
    });
    document.querySelectorAll("[data-category]").forEach(function (button) { button.addEventListener("click", function () { var category = button.dataset.category; if (hiddenCategories.has(category)) hiddenCategories.delete(category); else hiddenCategories.add(category); button.classList.toggle("on", !hiddenCategories.has(category)); button.setAttribute("aria-pressed", String(!hiddenCategories.has(category))); updateGraphStyle(); fitGraph(); }); });
    ["global-search", "ws-search"].forEach(function (id) { $(id).addEventListener("input", function () { searchTerm = this.value.toLowerCase().trim(); $(id === "global-search" ? "ws-search" : "global-search").value = this.value; updateGraphStyle(); fitGraph(); }); });
    $("verify-list").addEventListener("click", function (event) {
      var button = event.target.closest("[data-verify]"); if (!button) return;
      button.disabled = true;
      API.verifyEvidence(button.dataset.verify).then(function (report) { toast("Verification: " + report.verdict); return refresh(); }).catch(function (error) { toast(error.message, "error"); }).finally(function () { button.disabled = false; });
    });
    ["project-select", "snapshot-select"].forEach(function (id) { $(id).addEventListener("change", function () { refresh().catch(connectionError); }); });
    document.addEventListener("fullscreenchange", function () { if (!document.fullscreenElement) setPresentation(false); });
    document.addEventListener("keydown", function (event) {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") { event.preventDefault(); $(window.innerWidth <= 850 ? "ws-search" : "global-search").focus(); return; }
      if (event.key === "Escape") {
        if (!$("new-memory-modal").hidden) { closeModal(); return; }
        $("panel-query").hidden = true; $("panel-verify").hidden = true;
        if (document.body.classList.contains("presenting")) setPresentation(false); else { clearSelection(); clearRecall(); }
      }
      if (!$("new-memory-modal").hidden && event.key === "Tab") {
        var focusable = Array.from($("panel-compose").querySelectorAll("button:not(:disabled),input:not(:disabled),textarea:not(:disabled),select:not(:disabled)"));
        var first = focusable[0], last = focusable[focusable.length - 1];
        if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last.focus(); }
        if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first.focus(); }
      }
      if (event.target.matches("input,textarea,select,[contenteditable=true]") || event.ctrlKey || event.metaKey || event.altKey || !$("new-memory-modal").hidden) return;
      if (event.key.toLowerCase() === "f") { event.preventDefault(); fitGraph(); }
      if (event.key.toLowerCase() === "p") { event.preventDefault(); setPresentation(!document.body.classList.contains("presenting")); }
    });
    ["in", "out"].forEach(function (direction) { $("btn-zoom-" + direction).addEventListener("click", function () { if (!Graph) return; var camera = Graph.camera(), target = Graph.controls().target, factor = direction === "in" ? .8 : 1.25; Graph.cameraPosition({x:target.x+(camera.position.x-target.x)*factor,y:target.y+(camera.position.y-target.y)*factor,z:target.z+(camera.position.z-target.z)*factor}, target, motionPaused ? 0 : 250); }); });
    window.addEventListener("resize", resizeGraph);
  }

  function connectionError(error) {
    $("connection-status").classList.add("offline");
    $("connection-status").replaceChildren(document.createElement("i"), document.createTextNode("Disconnected"));
    $("footer-status").textContent = "Connection interrupted";
    $("loading-status").textContent = "Connection failed: " + error.message;
    $("btn-retry").hidden = false;
    toast("Connection failed: " + error.message, "error");
  }

  function start() {
    bindEvents(); $("input-bind").disabled = true;
    if (window.innerWidth <= 850) { togglePanel("left", true); togglePanel("right", true); }
    try { buildGraph(); } catch (error) { $("graph-error").hidden = false; console.warn("3D renderer unavailable", error); }
    updateMotion(); requestAnimationFrame(animate);
    refresh().catch(connectionError);
    setInterval(pollState, 8000);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", start);
  } else {
    start();
  }
})();
