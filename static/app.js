"use strict";

const role = document.body.dataset.role || "public";
const demoMode = document.body.dataset.demoMode === "1";
const csrfToken = document.querySelector('meta[name="csrf-token"]')?.content || "";
const storedTheme = localStorage.getItem("fptu-theme");
const preferredDark = window.matchMedia?.("(prefers-color-scheme: dark)").matches;
document.documentElement.dataset.theme = storedTheme || (preferredDark ? "dark" : "light");

document.querySelectorAll(".theme-toggle").forEach((button) => {
  button.addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("fptu-theme", next);
  });
});

function notify(message, kind = "info") {
  const toast = document.getElementById("toast");
  if (!toast) return;
  toast.textContent = message;
  toast.className = `toast ${kind}`;
  toast.hidden = false;
  window.clearTimeout(notify.timer);
  notify.timer = window.setTimeout(() => { toast.hidden = true; }, 4200);
}

async function api(url, options = {}) {
  const config = { ...options, headers: { ...(options.headers || {}) } };
  if ((config.method || "GET").toUpperCase() !== "GET") {
    config.headers["X-CSRF-Token"] = csrfToken;
  }
  if (config.body && typeof config.body !== "string") {
    config.headers["Content-Type"] = "application/json";
    config.body = JSON.stringify(config.body);
  }
  const response = await fetch(url, config);
  const data = await response.json().catch(() => ({ message: `HTTP ${response.status}` }));
  if (!response.ok) throw new Error(data.message || `HTTP ${response.status}`);
  return data;
}

document.getElementById("demo-reset-button")?.addEventListener("click", async (event) => {
  const button = event.currentTarget;
  button.disabled = true;
  button.textContent = "…";
  try {
    const result = await api("/api/demo/reset", { method: "POST", body: {} });
    notify(result.message);
    window.setTimeout(() => { window.location.href = role === "teacher" ? "/teacher" : "/student"; }, 650);
  } catch (error) {
    notify(error.message, "error");
    button.disabled = false;
    button.textContent = "↺";
  }
});

document.querySelectorAll("[data-demo]").forEach((button) => {
  button.addEventListener("click", () => {
    const [email, password] = button.dataset.demo.split("|");
    document.querySelector('[name="email"]').value = email;
    document.querySelector('[name="password"]').value = password;
    document.querySelector('[name="email"]').focus();
  });
});

document.querySelector(".password-toggle")?.addEventListener("click", (event) => {
  const input = document.querySelector('[name="password"]');
  const visible = input.type === "text";
  input.type = visible ? "password" : "text";
  event.currentTarget.textContent = visible ? "Hiện" : "Ẩn";
  event.currentTarget.setAttribute("aria-label", visible ? "Hiện mật khẩu" : "Ẩn mật khẩu");
});

document.getElementById("sync-button")?.addEventListener("click", async (event) => {
  const button = event.currentTarget;
  button.classList.add("syncing");
  try {
    const result = await api("/api/schedule/sync");
    notify(result.message);
  } catch (error) {
    notify(error.message, "error");
  } finally {
    window.setTimeout(() => button.classList.remove("syncing"), 450);
  }
});

const statusCopy = {
  RECOGNIZED: ["KHUÔN MẶT ĐÃ KHỚP", "Giữ yên để tiếp tục xác nhận."],
  UNKNOWN: ["CHƯA NHẬN DIỆN", "Khuôn mặt chưa đủ tin cậy hoặc không có trong danh sách."],
  NO_FACE: ["KHÔNG THẤY KHUÔN MẶT", "Hãy đưa khuôn mặt vào giữa khung hình."],
  MULTIPLE_FACES: ["CÓ NHIỀU KHUÔN MẶT", "Chỉ để một người trong khung camera."],
  LOW_QUALITY: ["KHUNG HÌNH CHƯA ĐẠT", "Tăng ánh sáng, giữ yên và di chuyển lại gần camera."],
  SELF_MISMATCH: ["SAI TÀI KHOẢN", "Khuôn mặt không thuộc sinh viên đang đăng nhập."],
  LIVENESS_REQUIRED: ["CẦN KIỂM TRA SỐNG", "Thực hiện cử chỉ được yêu cầu."],
  LIVENESS_FAILED: ["CHƯA XÁC NHẬN SỐNG", "Thử thách đã hết hạn. Hãy bắt đầu lại."],
  ALREADY_ATTENDED: ["ĐÃ ĐIỂM DANH", "Buổi học này đã có bản ghi của bạn."],
  SESSION_CLOSED: ["PHIÊN ĐÃ ĐÓNG", "Không thể ghi nhận ngoài thời gian điểm danh."],
  ERROR: ["CÓ LỖI XẢY RA", "Không thể xử lý khung hình này."],
};

let mediaStream = null;
let recognitionTimer = null;
let recognitionBusy = false;
let livenessMode = false;
let manualSubmitting = false;
const video = document.getElementById("video");
const canvas = document.getElementById("capture-canvas");
const cameraButton = document.getElementById("camera-button");
const placeholder = document.getElementById("camera-placeholder");
const processing = document.getElementById("processing-indicator");
const entryId = Number(document.body.dataset.entryId || 0);
const manualRequestButton = document.getElementById("manual-request-button");

function setStep(id, state) {
  const step = document.getElementById(id);
  if (!step) return;
  step.classList.toggle("active", state === "active");
  step.classList.toggle("complete", state === "complete");
}

function setRecognition(result) {
  const card = document.getElementById("recognition-card");
  if (!card) return;
  const status = result.status || "ERROR";
  const fallback = statusCopy[status] || statusCopy.ERROR;
  card.className = `recognition-card ${status.toLowerCase()}`;
  document.getElementById("status-label").textContent = fallback[0];
  document.getElementById("student-name").textContent = result.student_name || (status === "UNKNOWN" ? "Chưa xác định" : "Kiểm tra khuôn mặt");
  document.getElementById("guidance").textContent = result.message || fallback[1];
  document.getElementById("similarity").textContent = result.similarity == null ? "—" : `${(Number(result.similarity) * 100).toFixed(1)}%`;

  livenessMode = result.phase === "LIVENESS" || status === "LIVENESS_REQUIRED";
  const count = livenessMode ? Number(result.liveness_progress || 0) : Number(result.scan_elapsed_seconds || 0);
  const required = livenessMode ? Number(result.liveness_required_seconds || 2) : Number(result.scan_required_seconds || card.dataset.required || 5);
  const capturedPoses = new Set(result.pose_captured || []);
  document.querySelectorAll("#pose-sequence [data-pose]").forEach((item) => {
    const code = item.dataset.pose;
    item.classList.toggle("complete", capturedPoses.has(code));
    item.classList.toggle("active", !capturedPoses.has(code) && result.pose_target === code);
    const marker = item.querySelector("b");
    if (marker) marker.textContent = capturedPoses.has(code) ? "✓" : ({ FRONT: "1", LEFT: "2", RIGHT: "3" }[code] || "•");
  });
  if (livenessMode) {
    document.getElementById("frame-count").textContent = `${count.toFixed(1)}s / ${required.toFixed(0)}s`;
    document.getElementById("confirmation-progress").style.width = `${Math.min(100, count / required * 100)}%`;
  } else {
    document.getElementById("frame-count").textContent = `${count.toFixed(1)}s / ${required.toFixed(0)}s · ${capturedPoses.size}/3 góc`;
    const combinedProgress = Math.min(count / required, capturedPoses.size / 3) * 100;
    document.getElementById("confirmation-progress").style.width = `${Math.min(100, combinedProgress)}%`;
  }

  const livePanel = document.getElementById("liveness-panel");
  const complete = result.phase === "COMPLETE" && result.liveness_passed;
  livePanel.hidden = !(livenessMode || complete);
  document.getElementById("challenge-label").textContent = complete ? "Đã xác nhận" : (result.challenge_label || "Đang chờ");
  document.getElementById("challenge-instruction").textContent = complete ? "Đã hoàn thành cả chớp mắt và mỉm cười." : (result.challenge_instruction || "—");
  document.getElementById("challenge-step-label").textContent = complete ? "HOÀN THÀNH 2 / 2" : `Yêu cầu ${Number(result.challenge_step || 1)} / ${Number(result.challenge_total || 2)}`;
  document.getElementById("challenge-timer").textContent = complete ? "✓" : `${Number(result.challenge_seconds_remaining ?? 2).toFixed(1)}s`;
  const completedCodes = new Set(result.completed_challenge_codes || []);
  const sequence = result.challenge_sequence || [];
  const sequenceElement = document.getElementById("challenge-sequence");
  if (sequenceElement && sequence.length) {
    sequenceElement.replaceChildren(...sequence.map((item, index) => {
      const badge = document.createElement("span");
      const done = complete || completedCodes.has(item.code);
      badge.className = done ? "complete" : item.code === result.challenge_code ? "active" : "";
      badge.textContent = `${done ? "✓" : index + 1} ${item.label}`;
      return badge;
    }));
  }

  const identityVerified = Boolean(result.identity_confirmed || complete);
  document.getElementById("gate-identity")?.classList.toggle("verified", identityVerified);
  document.getElementById("gate-liveness")?.classList.toggle("verified", Boolean(result.liveness_passed));
  setStep("step-face", identityVerified ? "complete" : "active");
  setStep("step-live", complete ? "complete" : livenessMode ? "active" : "idle");
  setStep("step-done", result.attendance_recorded ? "complete" : "idle");
}

async function startCamera() {
  if (!entryId) return;
  if (mediaStream) {
    stopCamera();
    return;
  }
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 720 }, height: { ideal: 540 } },
      audio: false,
    });
    video.srcObject = mediaStream;
    await video.play();
    placeholder.hidden = true;
    video.closest(".video-shell").classList.add("camera-on");
    cameraButton.textContent = "Dừng camera";
    if (manualRequestButton) manualRequestButton.textContent = "Chụp và gửi ảnh hiện tại";
    setStep("step-face", "active");
    captureLoop();
  } catch (error) {
    notify("Không thể mở camera. Hãy kiểm tra quyền truy cập của trình duyệt.", "error");
    setRecognition({ status: "ERROR", message: error.message });
  }
}

function stopCamera() {
  if (recognitionTimer) window.clearTimeout(recognitionTimer);
  recognitionTimer = null;
  livenessMode = false;
  mediaStream?.getTracks().forEach((track) => track.stop());
  mediaStream = null;
  if (video) video.srcObject = null;
  if (placeholder) placeholder.hidden = false;
  video?.closest(".video-shell")?.classList.remove("camera-on");
  if (cameraButton) cameraButton.textContent = "Bật camera và bắt đầu";
  if (manualRequestButton) manualRequestButton.textContent = "Yêu cầu điểm danh bằng tay";
}

async function captureLoop() {
  if (!mediaStream) return;
  if (!recognitionBusy && !manualSubmitting && video.readyState >= 2) {
    recognitionBusy = true;
    processing.hidden = false;
    try {
      canvas.width = video.videoWidth || 720;
      canvas.height = video.videoHeight || 540;
      canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
      const image = canvas.toDataURL("image/jpeg", .86);
      const result = await api("/api/recognize", { method: "POST", body: { entry_id: entryId, image } });
      setRecognition(result);
      if (result.attendance_recorded) {
        stopCamera();
        notify("Điểm danh thành công. Đang tạo biên nhận…");
        window.setTimeout(() => window.location.reload(), 1000);
        return;
      }
      if (result.status === "SESSION_CLOSED") stopCamera();
    } catch (error) {
      setRecognition({ status: "ERROR", message: error.message });
    } finally {
      recognitionBusy = false;
      processing.hidden = true;
    }
  }
  if (mediaStream) recognitionTimer = window.setTimeout(captureLoop, livenessMode ? 250 : 520);
}

cameraButton?.addEventListener("click", startCamera);
window.addEventListener("beforeunload", stopCamera);

let demoBypassRunning = false;
const demoWait = (milliseconds) => new Promise((resolve) => window.setTimeout(resolve, milliseconds));

async function runDemoBypass() {
  if (!demoMode || !entryId || demoBypassRunning || !document.getElementById("recognition-card")) return;
  demoBypassRunning = true;
  stopCamera();
  const name = document.querySelector(".user-chip strong")?.textContent?.trim() || "Sinh viên demo";
  const code = document.querySelector(".user-chip small")?.textContent?.trim() || "HE204078";
  const poseLabels = { FRONT: "Chính diện", LEFT: "Quay trái", RIGHT: "Quay phải" };
  const poseStates = [
    { elapsed: 1.7, captured: ["FRONT"], target: "LEFT" },
    { elapsed: 3.4, captured: ["FRONT", "LEFT"], target: "RIGHT" },
    { elapsed: 5.0, captured: ["FRONT", "LEFT", "RIGHT"], target: null },
  ];
  try {
    notify("Demo skip: đang mô phỏng nhận diện và các bước xác thực…");
    for (const state of poseStates) {
      setRecognition({
        status: "RECOGNIZED", phase: "IDENTITY", student_name: name, student_code: code,
        similarity: .99, identity_confirmed: state.elapsed >= 5,
        scan_elapsed_seconds: state.elapsed, scan_required_seconds: 5,
        pose_captured: state.captured, pose_required: Object.keys(poseLabels),
        pose_labels: poseLabels, pose_target: state.target,
        message: state.target ? `Đã chụp ${state.captured.length}/3 góc. Đang chuyển góc tiếp theo…` : "Đã thu đủ ba góc khuôn mặt.",
      });
      await demoWait(520);
    }
    const sequence = [{ code: "BLINK", label: "Chớp cả hai mắt" }, { code: "SMILE", label: "Mỉm cười" }];
    for (const [index, challenge] of sequence.entries()) {
      for (const progress of [0, 1, 2]) {
        setRecognition({
          status: "LIVENESS_REQUIRED", phase: "LIVENESS", student_name: name,
          student_code: code, similarity: .99, identity_confirmed: true,
          liveness_passed: false, liveness_progress: progress, liveness_required_seconds: 2,
          challenge_code: challenge.code, challenge_label: challenge.label,
          challenge_instruction: `${challenge.label} · xác nhận tự động trong chế độ demo.`,
          challenge_seconds_remaining: 2 - progress, challenge_step: index + 1,
          challenge_total: 2, challenge_sequence: sequence,
          completed_challenge_codes: sequence.slice(0, index).map((item) => item.code),
          pose_captured: Object.keys(poseLabels), pose_required: Object.keys(poseLabels),
          pose_labels: poseLabels, message: "Đang mô phỏng yêu cầu chống giả mạo…",
        });
        await demoWait(350);
      }
    }
    const result = await api("/api/demo/bypass", { method: "POST", body: { entry_id: entryId } });
    setRecognition(result);
    notify("Demo skip hoàn tất. Bản ghi đã được gắn nhãn mô phỏng.");
    window.setTimeout(() => window.location.reload(), 1000);
  } catch (error) {
    notify(error.message, "error");
  } finally {
    demoBypassRunning = false;
  }
}

document.addEventListener("keydown", (event) => {
  const tag = event.target?.tagName?.toLowerCase();
  if (event.key.toLowerCase() !== "q" || event.repeat || ["input", "textarea", "select"].includes(tag)) return;
  if (!demoMode || !entryId) return;
  event.preventDefault();
  runDemoBypass();
});

manualRequestButton?.addEventListener("click", async () => {
  if (!mediaStream) {
    await startCamera();
    if (mediaStream) notify("Camera đã bật. Căn khuôn mặt chính diện rồi bấm nút yêu cầu lần nữa.");
    return;
  }
  if (video.readyState < 2) {
    notify("Camera chưa sẵn sàng. Hãy chờ một chút.", "error");
    return;
  }
  manualSubmitting = true;
  manualRequestButton.disabled = true;
  manualRequestButton.textContent = "Đang kiểm tra ảnh…";
  try {
    canvas.width = video.videoWidth || 720;
    canvas.height = video.videoHeight || 540;
    canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
    const image = canvas.toDataURL("image/jpeg", .9);
    const result = await api("/api/manual-requests", {
      method: "POST", body: { entry_id: entryId, image },
    });
    notify(result.message);
    stopCamera();
    window.setTimeout(() => window.location.reload(), 700);
  } catch (error) {
    notify(error.message, "error");
    manualRequestButton.disabled = false;
    manualRequestButton.textContent = "Chụp lại và gửi yêu cầu";
  } finally {
    manualSubmitting = false;
  }
});

function statCard(label, value) {
  const article = document.createElement("article");
  const span = document.createElement("span");
  const strong = document.createElement("strong");
  span.textContent = label;
  strong.textContent = value;
  article.append(span, strong);
  return article;
}

async function openMonitor(entry) {
  const panel = document.getElementById("monitor");
  try {
    const data = await api(`/api/attendance/${entry}`);
    document.getElementById("monitor-title").textContent = `${data.entry.subject_code} · Danh sách lớp`;
    document.getElementById("monitor-subtitle").textContent = `${data.entry.session_date} · Slot ${data.entry.slot_number} · ${data.entry.room}`;
    document.getElementById("monitor-stats").replaceChildren(
      statCard("Sĩ số", data.stats.total), statCard("Có mặt", data.stats.present),
      statCard("Vắng mặt", data.stats.absent), statCard("Chưa điểm danh", data.stats.unmarked),
      statCard("Tỷ lệ", `${data.stats.percentage}%`),
    );
    const rows = data.records.map((record) => {
      const row = document.createElement("tr");
      const values = [
        `${record.student_code}|${record.full_name}`,
        record.status === "PRESENT" ? "Có mặt" : record.status === "ABSENT" ? "Vắng mặt" : "Chưa điểm danh",
        record.checked_in_at ? record.checked_in_at.replace("T", " ") : "—",
        record.record_id ? (record.method === "DEMO_BYPASS" ? "Demo skip · phím Q" : (["MANUAL_REVIEW", "TEACHER_MANUAL"].includes(record.method) ? "Giảng viên điểm danh bằng tay" : "Face + active liveness")) : "—",
        record.similarity == null ? "—" : `${(Number(record.similarity) * 100).toFixed(1)}%`,
      ];
      values.forEach((value, index) => {
        const cell = document.createElement("td");
        if (index === 0) {
          const [code, name] = value.split("|");
          const wrapper = document.createElement("div");
          const faces = document.createElement("div");
          const copy = document.createElement("div");
          const strong = document.createElement("strong");
          const small = document.createElement("small");
          wrapper.className = "roster-student";
          faces.className = "roster-face-pair";
          const addFace = (src, label, alt, captured = false) => {
            const figure = document.createElement("figure");
            const portrait = document.createElement("img");
            const caption = document.createElement("figcaption");
            figure.className = captured ? "captured" : "dataset";
            portrait.className = "student-portrait";
            portrait.src = src;
            portrait.alt = alt;
            portrait.loading = "lazy";
            caption.textContent = label;
            figure.append(portrait, caption);
            faces.appendChild(figure);
          };
          addFace(`/api/students/${record.student_id}/portrait`, "Dataset", `Ảnh thẻ dataset của ${name}`);
          const capturedAngles = [
            ["front", "Chính diện", record.has_front_snapshot],
            ["left", "Góc trái", record.has_left_snapshot],
            ["right", "Góc phải", record.has_right_snapshot],
          ];
          if (record.record_id && capturedAngles.some((item) => item[2])) {
            capturedAngles.forEach(([angle, label, available]) => {
              if (available) addFace(`/api/attendance-records/${record.record_id}/snapshot/${angle}`, label, `${label} của ${name} lúc điểm danh`, true);
            });
          } else {
            const empty = document.createElement("span");
            empty.className = "snapshot-empty";
            empty.innerHTML = "<b>—</b><small>Chưa điểm danh</small>";
            faces.appendChild(empty);
          }
          strong.textContent = name;
          small.textContent = code;
          copy.append(strong, small);
          wrapper.append(faces, copy);
          cell.appendChild(wrapper);
        } else if (index === 1) {
          const badge = document.createElement("span");
          badge.className = `status-badge ${record.status === "PRESENT" ? "success" : record.status === "ABSENT" ? "danger" : "neutral"}`;
          badge.textContent = value;
          cell.appendChild(badge);
        } else {
          cell.textContent = value;
        }
        row.appendChild(cell);
      });
      const action = document.createElement("td");
      const controls = document.createElement("div");
      controls.className = "attendance-status-controls";
      const setManualStatus = async (status, button) => {
        controls.querySelectorAll("button").forEach((item) => { item.disabled = true; });
        try {
          const result = await api("/api/attendance/manual", {
            method: "POST",
            body: { entry_id: Number(entry), student_id: record.student_id, status },
          });
          notify(result.message);
          await openMonitor(entry);
        } catch (error) {
          notify(error.message, "error");
          controls.querySelectorAll("button").forEach((item) => { item.disabled = false; });
        }
      };
      const presentButton = document.createElement("button");
      presentButton.className = `status-button present ${record.status === "PRESENT" ? "active" : ""}`;
      presentButton.type = "button";
      presentButton.textContent = "Present";
      presentButton.addEventListener("click", () => setManualStatus("PRESENT", presentButton));
      const absentButton = document.createElement("button");
      absentButton.className = `status-button absent ${record.status === "ABSENT" ? "active" : ""}`;
      absentButton.type = "button";
      absentButton.textContent = "Absent";
      absentButton.addEventListener("click", () => setManualStatus("ABSENT", absentButton));
      controls.append(presentButton, absentButton);
      action.appendChild(controls);
      if (record.manual_request_status === "PENDING") {
        const button = document.createElement("button");
        button.className = "review-request-link";
        button.type = "button";
        button.textContent = "Xem yêu cầu đối chiếu ↗";
        button.addEventListener("click", () => {
          const card = document.getElementById(`manual-request-${record.manual_request_id}`);
          card?.scrollIntoView({ behavior: "smooth", block: "center" });
        });
        action.appendChild(button);
      }
      row.appendChild(action);
      return row;
    });
    document.getElementById("roster-body").replaceChildren(...rows);
    panel.hidden = false;
    panel.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    notify(error.message, "error");
  }
}

document.querySelectorAll(".monitor-button").forEach((button) => {
  button.addEventListener("click", () => openMonitor(button.dataset.entry));
});
document.getElementById("close-monitor")?.addEventListener("click", () => {
  document.getElementById("monitor").hidden = true;
});

async function reviewManualRequest(card, decision) {
  const buttons = card.querySelectorAll("button");
  buttons.forEach((button) => { button.disabled = true; });
  const note = card.querySelector("textarea").value.trim();
  try {
    const result = await api(`/api/manual-requests/${card.dataset.request}/review`, {
      method: "POST", body: { decision, note },
    });
    notify(result.message);
    window.setTimeout(() => window.location.reload(), 650);
  } catch (error) {
    notify(error.message, "error");
    buttons.forEach((button) => { button.disabled = false; });
  }
}

document.querySelectorAll(".manual-review-card").forEach((card) => {
  card.querySelector(".approve-request")?.addEventListener("click", () => reviewManualRequest(card, "APPROVED"));
  card.querySelector(".reject-request")?.addEventListener("click", () => reviewManualRequest(card, "REJECTED"));
});
