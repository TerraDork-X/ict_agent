const byId = id => document.getElementById(id);
const view = byId("view"), action = byId("action"), mode = byId("mode");
const state = byId("state"), cue = byId("cue"), info = byId("info");
const preview = byId("preview");
const sample = byId("sample"), demo = byId("demo"), sourceLabel = byId("source-label");
let token = location.hash.slice(1);
try {
  if (token) sessionStorage.setItem("visionguide-pairing", token);
  else token = sessionStorage.getItem("visionguide-pairing") || "";
} catch {
  // A complete pairing link still works if Safari disables session storage.
}
const canvas = document.createElement("canvas");
const labels = {limited_visibility:"斑马线区域疑似被遮挡", uncertain_geometry:"斑马线定位不稳定",
  unknown:"当前无法确认", estimated:"已估计斑马线位置", visible:"识别到盲道", turn:"可见盲道疑似转弯", possible_gap:"可见盲道疑似中断", possible_occlusion:"盲道疑似被占用", branching:"可见盲道疑似分叉"};
let current = null;
let lastNotice = "尚未开始识别。";
byId("repeat").onclick = () => say(lastNotice);
function announce(message) {
  lastNotice = message;
  if (cue.textContent !== message) cue.textContent = message;
  say(message);
}

async function post(path, session, body, signal) {
  const response = await fetch(path, {method:"POST", headers:{
    Authorization:"Bearer " + token, "X-Session":session || ""}, body, signal, keepalive:path === "/end"});
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "连接失败，请重新开始。");
  return result;
}
async function postWithTimeout(path, session, timeout) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeout);
  try {
    return await post(path, session, null, controller.signal);
  } finally {
    clearTimeout(timer);
  }
}

function say(text) {
  if (!window.speechSynthesis) return;
  speechSynthesis.cancel();
  const voice = new SpeechSynthesisUtterance(text);
  voice.lang = "zh-CN";
  speechSynthesis.speak(voice);
}
function end(message) {
  const call = current;
  if (!call) return;
  current = null;
  call.controller.abort();
  clearTimeout(call.timer);
  call.stream?.getTracks().forEach(track => track.stop());
  view.srcObject = null;
  delete preview.dataset.live;
  sample.hidden = true;
  sourceLabel.textContent = "后置摄像头";
  if (call.startRequest) {
    demo.disabled = action.disabled = true;
    call.startRequest.then(result => postWithTimeout("/end", result.session, 3000))
      .catch(() => {}).finally(() => { demo.disabled = action.disabled = false; });
  } else {
    demo.disabled = false;
  }
  window.speechSynthesis?.cancel();
  mode.disabled = false;
  action.textContent = "开始视频辅助";
  action.classList.remove("active");
  state.dataset.phase = "idle";
  state.textContent = "已结束";
  info.textContent = "";
  announce(message);
}
async function step(call) {
  if (current !== call) return;
  const started = performance.now();
  const ratio = Math.min(1, 876 / Math.max(view.videoWidth, view.videoHeight));
  canvas.width = Math.round(view.videoWidth * ratio);
  canvas.height = Math.round(view.videoHeight * ratio);
  canvas.getContext("2d").drawImage(view, 0, 0, canvas.width, canvas.height);
  const jpeg = await new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", .79));
  if (current !== call) return;
  if (!jpeg) throw new Error("无法读取画面，请重新连接。");
  const data = await post("/frame", call.session, jpeg, call.controller.signal);
  if (current !== call) return;
  const delay = Math.round(performance.now() - started);
  if (delay > 2500) {
    if (!call.stale) announce("画面返回较慢，本帧提醒已跳过。");
    call.stale = true;
  } else {
    if (call.stale && !data.speech) announce("画面识别已恢复。");
    call.stale = false;
    const status = labels[data.status] || (mode.value === "tactile" && data.tactile ? "检测到盲道" : "当前无法确认");
    if (data.speech) announce(data.speech);
    else {
      if (cue.textContent !== status) cue.textContent = status;
      lastNotice = status;
    }
  }
  info.textContent = "已分析 " + (data.frame + 1) + " 帧 · 本帧检测目标 " + data.objects + " 个 · 往返 " + delay + " 毫秒" +
    (mode.value === "crosswalk" && !call.stale ? " · 行人灯候选 " + (data.signal_candidate || "无法确认") : "");
}
async function start(useSample = false) {
  const call = {controller:new AbortController()};
  current = call;
  mode.disabled = true;
  demo.disabled = true;
  sample.hidden = true;
  state.dataset.phase = "connecting";
  state.textContent = "连接中";
  action.textContent = "结束视频辅助";
  action.classList.add("active");
  try {
    if (!token) throw new Error("请使用服务器终端显示的完整配对链接。");
    if (!useSample && !navigator.mediaDevices?.getUserMedia) throw new Error("摄像头需要可信 HTTPS 或 USB 本地连接。");
    say("正在连接");
    call.timer = setTimeout(() => {
      if (current === call) end("连接超时，请重新开始。");
    }, 12000);
    if (!useSample) {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio:false, video:{facingMode:{ideal:"environment"},width:{ideal:876},height:{ideal:657}}
      });
      if (current !== call) { stream.getTracks().forEach(track => track.stop()); return; }
      call.stream = stream;
      stream.getVideoTracks()[0].onended = () => {
        if (current === call) end("摄像头已断开。");
      };
      view.srcObject = stream;
      await view.play();
      if (current !== call) return;
      preview.dataset.live = "true";
    }
    // The start response is needed to release the server session even after Stop.
    call.startRequest = postWithTimeout("/start/" + (useSample ? "crosswalk" : mode.value), "", 12000);
    const result = await call.startRequest;
    if (current !== call) return;
    call.session = result.session;
    if (useSample) {
      const photo = await fetch("/sample.jpg", {signal:call.controller.signal});
      if (!photo.ok) throw new Error("路口样图暂时无法读取。");
      const blob = await photo.blob();
      const data = await post("/frame", call.session, blob, call.controller.signal);
      if (current !== call) return;
      end(data.speech || labels[data.status] || "样图识别完成。");
      sample.hidden = false;
      sourceLabel.textContent = "项目样图 · 非实时画面";
      preview.dataset.live = "sample";
      state.textContent = "样图已完成";
      info.textContent = "检测目标 " + data.objects + " 个 · 行人灯候选 " + (data.signal_candidate || "无法确认");
      return;
    }
    clearTimeout(call.timer);
    state.dataset.phase = "live";
    state.textContent = "识别中";
    announce("摄像头已连接，开始识别。");
    while (current === call) {
      call.timer = setTimeout(() => {if (current === call) end("识别超时，请检查网络再重新开始。");}, 12000);
      await step(call);
      clearTimeout(call.timer);
      await new Promise(resolve => setTimeout(resolve, 170));
    }
  } catch (error) {
    if (current === call) end(error.name === "NotAllowedError" ? "摄像头权限未开启，请在浏览器里允许访问。" : error.message);
  }
}
action.onclick = () => current ? end("视频辅助已结束。") : start();
demo.onclick = () => { if (!current) start(true); };
window.addEventListener("offline", () => end("网络已断开，识别已结束。"));
document.addEventListener("visibilitychange", () => {if (document.hidden) end("切换到后台，视频辅助已结束。");});
window.addEventListener("pagehide", () => end("视频辅助已结束。"));
