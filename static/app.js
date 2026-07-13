"use strict";

const role = document.body.dataset.role;
const flash = document.getElementById("flash");

function notify(message, kind = "success") {
  if (!flash) return;
  flash.textContent = message;
  flash.className = `alert ${kind}`;
  flash.hidden = false;
  window.setTimeout(() => { flash.hidden = true; }, 4500);
}

async function api(url, options = {}) {
  const config = { ...options, headers: { ...(options.headers || {}) } };
  if (config.body && typeof config.body !== "string") {
    config.headers["Content-Type"] = "application/json";
    config.body = JSON.stringify(config.body);
  }
  const response = await fetch(url, config);
  const data = await response.json().catch(() => ({ message: `HTTP ${response.status}` }));
  if (!response.ok) throw new Error(data.message || `HTTP ${response.status}`);
  return data;
}

function formObject(form) {
  return Object.fromEntries(new FormData(form).entries());
}

function bindForm(id, endpoint) {
  const form = document.getElementById(id);
  if (!form) return;
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const button = form.querySelector("button"); button.disabled = true;
    try { await api(endpoint, { method: "POST", body: formObject(form) }); location.reload(); }
    catch (error) { notify(error.message, "error"); button.disabled = false; }
  });
}

if (role === "admin") {
  document.querySelectorAll(".nav-link").forEach((button) => button.addEventListener("click", () => {
    document.querySelectorAll(".nav-link,.tab-panel").forEach((node) => node.classList.remove("active"));
    button.classList.add("active"); document.getElementById(`tab-${button.dataset.tab}`).classList.add("active");
  }));
  bindForm("student-form", "/api/admin/students");
  bindForm("teacher-form", "/api/admin/teachers");
  bindForm("class-form", "/api/admin/classes");
  document.querySelectorAll(".student-toggle").forEach((button) => button.onclick = async () => {
    try { await api(`/api/admin/students/${button.dataset.id}`, { method: "PUT", body: { active: Number(button.dataset.active) } }); location.reload(); }
    catch (error) { notify(error.message, "error"); }
  });
  document.querySelectorAll(".student-class").forEach((select) => select.onchange = async () => {
    try { await api(`/api/admin/students/${select.dataset.id}`, { method: "PUT", body: { class_id: select.value || null } }); notify("Student enrollment updated."); }
    catch (error) { notify(error.message, "error"); }
  });
  document.querySelectorAll(".student-edit").forEach((button) => button.onclick = async () => {
    const student_code = prompt("Student code", button.dataset.code); if (student_code === null) return;
    const full_name = prompt("Full name", button.dataset.name); if (full_name === null) return;
    try { await api(`/api/admin/students/${button.dataset.id}`, { method: "PUT", body: { student_code, full_name } }); location.reload(); }
    catch (error) { notify(error.message, "error"); }
  });
  document.querySelectorAll(".teacher-toggle").forEach((button) => button.onclick = async () => {
    try { await api(`/api/admin/teachers/${button.dataset.id}`, { method: "PUT", body: { active: Number(button.dataset.active) } }); location.reload(); }
    catch (error) { notify(error.message, "error"); }
  });
  document.querySelectorAll(".teacher-edit").forEach((button) => button.onclick = async () => {
    const teacher_code = prompt("Teacher code", button.dataset.code); if (teacher_code === null) return;
    const full_name = prompt("Full name", button.dataset.name); if (full_name === null) return;
    try { await api(`/api/admin/teachers/${button.dataset.id}`, { method: "PUT", body: { teacher_code, full_name } }); location.reload(); }
    catch (error) { notify(error.message, "error"); }
  });
  document.querySelectorAll(".class-teacher").forEach((select) => select.onchange = async () => {
    try { await api(`/api/admin/classes/${select.dataset.id}`, { method: "PUT", body: { teacher_id: select.value || null } }); notify("Teacher assignment updated."); }
    catch (error) { notify(error.message, "error"); }
  });
  document.querySelectorAll(".class-edit").forEach((button) => button.onclick = async () => {
    const class_code = prompt("Class code", button.dataset.code); if (class_code === null) return;
    const class_name = prompt("Class name", button.dataset.name); if (class_name === null) return;
    try { await api(`/api/admin/classes/${button.dataset.id}`, { method: "PUT", body: { class_code, class_name } }); location.reload(); }
    catch (error) { notify(error.message, "error"); }
  });
  document.querySelectorAll(".map-form").forEach((form) => form.onsubmit = async (event) => {
    event.preventDefault();
    try { await api("/api/admin/identities/map", { method: "POST", body: formObject(form) }); location.reload(); }
    catch (error) { notify(error.message, "error"); }
  });
  document.querySelectorAll(".delete-record").forEach((button) => button.onclick = async () => {
    if (!confirm("Delete this attendance record?")) return;
    try { await api(`/api/attendance/${button.dataset.id}`, { method: "DELETE" }); location.reload(); }
    catch (error) { notify(error.message, "error"); }
  });
  document.querySelectorAll(".admin-correct").forEach((button) => button.onclick = async () => {
    try { await api("/api/attendance/manual", { method: "POST", body: { session_id: button.dataset.session, student_id: button.dataset.student, status: button.dataset.status } }); location.reload(); }
    catch (error) { notify(error.message, "error"); }
  });
  document.getElementById("reset-demo")?.addEventListener("click", async () => {
    if (!confirm("Reset all accounts, classes, sessions, and attendance to seeded demo data?")) return;
    try { await api("/api/admin/reset", { method: "POST" }); location.href = "/login"; }
    catch (error) { notify(error.message, "error"); }
  });
}

let mediaStream = null;
let recognitionTimer = null;
let recognitionBusy = false;
let currentSessionId = null;
const video = document.getElementById("video");
const canvas = document.getElementById("capture-canvas");
const cameraButton = document.getElementById("camera-button");
const placeholder = document.getElementById("camera-placeholder");
const processing = document.getElementById("processing-indicator");

const statusMessages = {
  RECOGNIZED: "Identity matched. Hold steady for confirmation.", UNKNOWN: "Face is not enrolled or the match is ambiguous.",
  NO_FACE: "No face detected. Look toward the camera.", MULTIPLE_FACES: "Keep only one person in frame.",
  LOW_QUALITY: "Improve lighting, focus, or move closer.", ALREADY_ATTENDED: "Attendance was already recorded.",
  SESSION_CLOSED: "This attendance session is closed.", ERROR: "Recognition request failed."
};

function setRecognition(result) {
  const card = document.getElementById("recognition-card");
  if (!card) return;
  const status = result.status || "ERROR";
  card.className = `recognition ${status.toLowerCase()}`;
  document.getElementById("status-label").textContent = status.replaceAll("_", " ");
  document.getElementById("student-name").textContent = result.student_name || (status === "UNKNOWN" ? "Unknown person" : "Face check");
  document.getElementById("similarity").textContent = result.similarity == null ? "—" : `${(Number(result.similarity) * 100).toFixed(1)}% similarity`;
  document.getElementById("guidance").textContent = result.message || statusMessages[status] || "Try again.";
  const count = Number(result.consecutive_count || 0), required = Number(result.required_count || card.dataset.required || document.getElementById("live-panel")?.dataset.required || 3);
  document.getElementById("frame-count").textContent = `${count} / ${required}`;
  document.getElementById("confirmation-progress").style.width = `${Math.min(100, count / required * 100)}%`;
}

async function startCamera() {
  if (!currentSessionId) { notify("Select an open attendance session first.", "warning"); return; }
  if (mediaStream) { stopCamera(); return; }
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
    video.srcObject = mediaStream; await video.play(); placeholder.hidden = true; cameraButton.textContent = "Stop camera";
    captureLoop();
  } catch (error) { notify(`Camera unavailable: ${error.message}`, "error"); setRecognition({ status: "ERROR", message: "Camera permission was denied or no camera is available." }); }
}

function stopCamera() {
  if (recognitionTimer) clearTimeout(recognitionTimer);
  recognitionTimer = null; mediaStream?.getTracks().forEach((track) => track.stop()); mediaStream = null;
  if (video) video.srcObject = null; if (placeholder) placeholder.hidden = false; if (cameraButton) cameraButton.textContent = role === "student" ? "Enable camera and attend" : "Enable camera";
}

async function captureLoop() {
  if (!mediaStream) return;
  if (!recognitionBusy && video.readyState >= 2) {
    recognitionBusy = true; processing.hidden = false;
    try {
      canvas.width = video.videoWidth || 640; canvas.height = video.videoHeight || 480;
      canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
      const image = canvas.toDataURL("image/jpeg", 0.86);
      const result = await api("/api/recognize", { method: "POST", body: { session_id: currentSessionId, image } });
      setRecognition(result);
      if (result.attendance_recorded || result.status === "ALREADY_ATTENDED") {
        if (role === "teacher") await loadAttendance(currentSessionId); else stopCamera();
      }
      if (result.status === "SESSION_CLOSED") stopCamera();
    } catch (error) { setRecognition({ status: "ERROR", message: error.message }); }
    finally { recognitionBusy = false; processing.hidden = true; }
  }
  if (mediaStream) recognitionTimer = setTimeout(captureLoop, 500);
}

cameraButton?.addEventListener("click", startCamera);
window.addEventListener("beforeunload", stopCamera);

function makeStat(label, value) {
  const article = document.createElement("article"), span = document.createElement("span"), strong = document.createElement("strong");
  span.textContent = label; strong.textContent = value; article.append(span, strong); return article;
}

async function loadAttendance(sessionId) {
  try {
    const data = await api(`/api/attendance/${sessionId}`);
    const stats = document.getElementById("session-stats");
    if (stats) stats.replaceChildren(makeStat("Total", data.stats.total), makeStat("Present", data.stats.present), makeStat("Absent", data.stats.absent), makeStat("Rate", `${data.stats.percentage}%`));
    const body = document.getElementById("attendance-body");
    if (body) {
      body.replaceChildren(...data.records.map((record) => {
        const row = document.createElement("tr");
        [record.full_name, record.status, record.check_in_time || "—", record.method || "—"].forEach((value) => { const cell = document.createElement("td"); cell.textContent = value; row.appendChild(cell); });
        const actions = document.createElement("td");
        ["PRESENT", "ABSENT"].forEach((status) => { const button = document.createElement("button"); button.className = `button small ${status === "ABSENT" ? "danger" : ""}`; button.textContent = status === "PRESENT" ? "Present" : "Absent"; button.onclick = async () => { await api("/api/attendance/manual", { method: "POST", body: { session_id: sessionId, student_id: record.student_id, status } }); await loadAttendance(sessionId); }; actions.appendChild(button); });
        if (record.record_id) { const del = document.createElement("button"); del.className = "button small"; del.textContent = "Clear"; del.onclick = async () => { await api(`/api/attendance/${record.record_id}`, { method: "DELETE" }); await loadAttendance(sessionId); }; actions.appendChild(del); }
        row.appendChild(actions); return row;
      }));
    }
    return data;
  } catch (error) { notify(error.message, "error"); return null; }
}

if (role === "teacher") {
  const sessionForm = document.getElementById("session-form");
  const today = new Date(); sessionForm.elements.session_date.value = today.toISOString().slice(0, 10); sessionForm.elements.start_time.value = today.toTimeString().slice(0, 5);
  sessionForm.onsubmit = async (event) => { event.preventDefault(); try { await api("/api/sessions/create", { method: "POST", body: formObject(sessionForm) }); location.reload(); } catch (error) { notify(error.message, "error"); } };
  document.querySelectorAll(".open-session").forEach((button) => button.onclick = async () => { try { await api(`/api/sessions/${button.dataset.id}/open`, { method: "POST" }); location.reload(); } catch (error) { notify(error.message, "error"); } });
  document.querySelectorAll(".close-session").forEach((button) => button.onclick = async () => { try { await api(`/api/sessions/${button.dataset.id}/close`, { method: "POST" }); stopCamera(); location.reload(); } catch (error) { notify(error.message, "error"); } });
  document.querySelectorAll(".view-session").forEach((button) => button.onclick = async () => {
    currentSessionId = Number(button.dataset.id); const data = await loadAttendance(currentSessionId); if (!data) return;
    const panel = document.getElementById("live-panel"); panel.hidden = false; document.getElementById("live-title").textContent = `${data.session.subject_name} · ${data.session.class_code}`;
    cameraButton.disabled = data.session.status !== "OPEN"; panel.scrollIntoView({ behavior: "smooth" });
  });
}

if (role === "student") {
  const selector = document.getElementById("student-session");
  if (selector) { currentSessionId = Number(selector.value); selector.onchange = () => { stopCamera(); currentSessionId = Number(selector.value); }; }
}
