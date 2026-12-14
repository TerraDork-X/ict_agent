"use strict";
const byId = id => document.getElementById(id);
const video = byId("video"), overlay = byId("overlay"), stage = byId("stage");
const frequency = byId("frequency"), seek = byId("seek"), intervalSeconds = byId("intervalSeconds");
const data = window.demoData;
const labels = {red:"红灯",green:"绿灯",walk_white:"白色行走图标",no_target_signal:"暂无法确认",
    initial_unseen:"未找到可确认的行人信号灯",lost_after_lock:"暂时无法确认行人信号灯"};
const isUncertain = state => state!=="red" && state!=="green" && state!=="walk_white";
const eventNames = {nav:"路线提示",old_signal:"旧倒计时",camera_fault:"摄像头中断",
    bike:"疑似自行车占用",bike_repeat:"重复自行车提示",bike_upgrade:"风险升级"};
const actionNames = {started:"开始播报",interrupted:"已打断",cancelled:"已取消",
    duplicate:"已去重",expired:"已过期",finished:"已播完"};
const scope = {
    imported:"本次导入视频的识别结果。自动找灯使用灯体模板和红绿行人图形特征。",
    countdown:"实拍回放已校准到 10 秒。首次确认后按设定间隔读出当前数字，屏幕熄灭后播报结束。素材来源 Pexels。",
    signal:"实拍识别回放。素材来源 Pexels。",
    vehicles:"实拍跟踪回放。画面保留模型的车辆框和跟踪编号。",
    scheduler:"模拟事件回放。展示过期提醒丢弃、紧急打断、重复提示抑制和风险升级。"
};
try {
    frequency.value = localStorage.getItem("ict.frequency") || "standard";
    intervalSeconds.value = localStorage.getItem("ict.intervalSeconds") || "2";
} catch {}
if (!frequency.value) frequency.value = "standard";
let mode = "countdown", audio, buffers = {}, loading, source, audioKey, replaying = false;
let speakingNumber = false;
let uploadedVideoUrl;
let simulated = 0, simAnchor = 0, simRunning = false, lastEventKey;

function stopAudio() {
    if (source) {
        try { source.stop(); } catch {}
        source = null;
    }
    if (speakingNumber) {
        window.speechSynthesis?.cancel();
        speakingNumber = false;
    }
    audioKey = undefined;
    replaying = false;
}

async function enableAudio() {
    if (!audio) audio = new AudioContext();
    await audio.resume();
    if (!loading) {
        loading = Promise.all(Object.entries(window.demoAudio).map(async ([key, encoded]) => {
            const bytes = Uint8Array.from(atob(encoded), char => char.charCodeAt(0));
            buffers[key] = await audio.decodeAudioData(bytes.buffer);
        }));
    }
    await loading;
}

function now() {
    return mode === "scheduler" ? Math.min(8, simulated + (simRunning ? (performance.now()-simAnchor)/1000 : 0))
                                : video.currentTime;
}

function duration() {
    return mode === "scheduler" ? 8 : Number.isFinite(video.duration) ? video.duration : 0;
}

function running() {
    return mode === "scheduler" ? simRunning : !video.paused && !video.ended;
}

const intervals = {low:5, standard:3, high:1};
const intervalPlans = new Map();

function requestedInterval() {
    return intervals[frequency.value] || Math.min(30, Math.max(1, Math.round(Number(intervalSeconds.value) || 2)));
}

function countdownTimeline(interval, clip, imported) {
    const cacheKey = (imported ? "upload:" : "demo:") + interval;
    if (intervalPlans.has(cacheKey)) return intervalPlans.get(cacheKey);
    const cues = [], events = [];
    const terminal = clip.cues.filter(cue => cue[3] === "audio_countdown/end");
    let lastSpoken, lastReading, lastSpokenAt = -Infinity;
    for (let i=1; i<clip.frames.length; i++) {
        const [time,state,seconds] = clip.frames[i];
        const previous = clip.frames[i-1];
        if (isUncertain(state) || !seconds || previous[2] !== seconds || previous[1] !== state) continue;
        if (lastReading !== undefined && seconds >= lastReading + 3) {
            lastSpoken = undefined;
            lastSpokenAt = -Infinity;
        }
        lastReading = seconds;
        // Tolerate one video frame of quantization at an interval boundary.
        if (imported) {
            if (seconds === lastSpoken || time-lastSpokenAt < interval-.045) continue;
        } else if (lastSpoken !== undefined && lastSpoken-seconds < interval) continue;
        const key = "audio_interval/" + seconds;
        const length = window.intervalAudioLengths[key] || .95;
        const text = "剩余 " + seconds + " 秒";
        const lost = clip.frames.slice(i+1).find(frame => isUncertain(frame[1]));
        const finish = Math.min(time+length,lost ? lost[0] : Infinity);
        if (finish <= time) continue;
        cues.push([time,finish,text,key]);
        lastSpoken=seconds;
        lastSpokenAt=time;
    }
    const stateCues = imported ? clip.cues.filter(cue => cue[3].startsWith("audio_vision/")) : [];
    for (const cue of stateCues) {
        const isLampColor = cue[3] === "audio_vision/red" || cue[3] === "audio_vision/green";
        if (!isLampColor || !cues.some(next => Math.abs(next[0]-cue[0]) < .15)) cues.push([...cue]);
    }
    cues.push(...terminal.map(cue => [...cue]));
    cues.sort((a,b)=>a[0]-b[0]);
    for (let i=0; i<cues.length; i++) {
        const cue=cues[i];
        const plannedEnd=cue[1];
        if (cues[i+1]) cue[1]=Math.min(cue[1],cues[i+1][0]);
        if (cue[1]<=cue[0]) continue;
        events.push([cue[0],"started",cue[3],cue[2]],
            [cue[1],cue[1]<plannedEnd?"interrupted":"finished",cue[3],cue[2]]);
    }
    events.sort((a,b)=>a[0]-b[0]);
    const plan = {cues:cues.filter(cue=>cue[1]>cue[0]),events};
    intervalPlans.set(cacheKey,plan);
    return plan;
}

function timeline() {
    if (mode === "countdown" || mode === "imported")
        return countdownTimeline(requestedInterval(),data[mode],mode === "imported");
    return data[mode];
}

function speakNumber(cue) {
    if (!window.speechSynthesis || !window.SpeechSynthesisUtterance) return;
    const utterance = new SpeechSynthesisUtterance(cue[3].split("/").at(-1) + "秒");
    utterance.lang = "zh-CN";
    utterance.rate = 1.1;
    utterance.volume = 1;
    speakingNumber = true;
    window.speechSynthesis.speak(utterance);
}

function lastBefore(rows, time) {
    let lo = 0, hi = rows.length;
    while (lo < hi) {
        const middle = (lo + hi) >> 1;
        if (rows[middle][0] <= time) lo = middle + 1;
        else hi = middle;
    }
    return lo - 1;
}

function connectSpeechOutput(source) {
    const gain = audio.createGain();
    gain.gain.value = 1.6;
    const compressor = audio.createDynamicsCompressor();
    compressor.threshold.value = -4;
    compressor.knee.value = 0;
    compressor.ratio.value = 12;
    source.connect(gain).connect(compressor).connect(audio.destination);
}

function syncSound(cue, time) {
    if (replaying) return;
    if (!cue || !running() || video.seeking && mode !== "scheduler") {
        if (source || audioKey) stopAudio();
        return;
    }
    if (cue === audioKey || !audio || audio.state !== "running") return;
    if (!buffers[cue[3]] && cue[3].startsWith("audio_interval/")) {
        stopAudio();
        if (time - cue[0] < .25) speakNumber(cue);
        audioKey = cue;
        return;
    }
    if (!buffers[cue[3]]) return;
    stopAudio();
    const offset = Math.max(0, time - cue[0]);
    const span = Math.min(cue[1] - time, buffers[cue[3]].duration - offset);
    if (span <= 0) return;
    source = audio.createBufferSource();
    source.buffer = buffers[cue[3]];
    connectSpeechOutput(source);
    source.start(0, offset, span);
    audioKey = cue;
}

function draw(frame) {
    const w = stage.clientWidth, h = stage.clientHeight, dpi = window.devicePixelRatio || 1;
    if (overlay.width !== Math.round(w * dpi) || overlay.height !== Math.round(h * dpi)) {
        overlay.width = Math.round(w * dpi);
        overlay.height = Math.round(h * dpi);
    }
    const ctx = overlay.getContext("2d");
    ctx.setTransform(dpi,0,0,dpi,0,0);
    ctx.clearRect(0,0,w,h);
    if (!frame || !video.videoWidth || mode === "vehicles" || mode === "scheduler") return;
    const scale = Math.min(w/video.videoWidth,h/video.videoHeight);
    const left = (w - video.videoWidth*scale)/2, top = (h - video.videoHeight*scale)/2;
    [[frame[3],"#f4ce79","行人灯"],[frame[4],"#77e8cf","倒计时"]].forEach(([box,color,title]) => {
        if (!box) return;
        const [x,y,right,bottom]=box;
        const px=left+x*scale, py=top+y*scale;
        ctx.strokeStyle=color;
        ctx.lineWidth=2;
        ctx.strokeRect(px,py,(right-x)*scale,(bottom-y)*scale);
        ctx.font="13px Microsoft YaHei UI, sans-serif";
        const textW=ctx.measureText(title).width+9, textY=Math.max(0,py-18);
        ctx.fillStyle=color; ctx.fillRect(px,textY,textW,18);
        ctx.fillStyle="#10151c"; ctx.fillText(title,px+4,textY+14);
    });
}

function showEvents(events, time) {
    const index=lastBefore(events,time), key=mode+"/"+requestedInterval()+"/"+index;
    if (key === lastEventKey) return;
    lastEventKey=key;
    const list=byId("events");
    list.replaceChildren();
    const visible=events.slice(0,index+1).filter(row => actionNames[row[1]]).slice(-12).reverse();
    visible.forEach(([t,act,id,text]) => {
        const li=document.createElement("li"), clock=document.createElement("time"), value=document.createElement("span");
        clock.textContent=t.toFixed(2); value.textContent=actionNames[act]+" · "+(text || eventNames[id] || id);
        li.append(clock,value); list.append(li);
    });
}

function render() {
    let time=now();
    if (mode==="scheduler" && simRunning && time>=8) { simulated=8; simRunning=false; time=8; }
    const current=timeline();
    const frame=data[mode].frames?.[lastBefore(data[mode].frames,time)];
    const cue=current.cues.find(([start,finish]) => start<=time && time<finish);
    syncSound(cue,time);
    seek.max=duration();
    if (document.activeElement!==seek || running()) seek.value=time;
    byId("clock").textContent=time.toFixed(2)+" / "+duration().toFixed(2)+" 秒";
    byId("play").textContent=running()?"暂停":time>=duration() && duration()>0?"重新播放":"开始";
    byId("repeat").disabled=!current.cues.some(([start]) => start<=time);
    byId("stateLabel").textContent=mode==="vehicles"?"跟踪目标":mode==="scheduler"?"场景":"行人灯";
    byId("state").textContent=mode==="vehicles"? (frame?frame[1]+" 个":"—") :
        mode==="scheduler"?"模拟调度":frame?labels[frame[1]]||"—":"—";
    byId("seconds").textContent=frame?.[2]!=null ? frame[2]+" 秒":"—";
    byId("speech").textContent=cue?.[2] || "—";
    byId("simStrong").textContent=cue?.[2] || (time>=8?"演示结束":"等待事件");
    showEvents(current.events,time);
    draw(frame);
}

function jump(time) {
    stopAudio();
    if (mode==="scheduler") { simulated=time; simAnchor=performance.now(); }
    else if (Number.isFinite(video.duration)) video.currentTime=time;
    seek.value=time;
    render();
}

function selectMode(value) {
    stopAudio();
    video.pause();
    simRunning=false; simulated=0;
    mode=value;
    document.querySelectorAll("[data-mode]").forEach(button => button.setAttribute("aria-pressed",String(button.dataset.mode===mode)));
    frequency.disabled=mode!=="countdown" && mode!=="imported";
    byId("customFrequency").hidden=frequency.disabled || frequency.value!=="custom";
    byId("scope").textContent=scope[mode];
    byId("status").textContent="";
    byId("sim").hidden=mode!=="scheduler";
    video.hidden=mode==="scheduler";
    if (data[mode].video) { video.src=data[mode].video; video.load(); }
    else { video.removeAttribute("src"); video.load(); }
    seek.value=0;
    render();
}

async function start() {
    const activeMode=mode;
    try {
        if (timeline().cues.length) await enableAudio();
        if (activeMode!==mode) return;
        if (now()>=duration() && duration()>0) jump(0);
        if (mode==="scheduler") { simAnchor=performance.now(); simRunning=true; }
        else await video.play();
        byId("status").textContent="";
        render();
    } catch {
        byId("status").textContent="无法开始回放。请检查视频和演示页是否放在同一个文件夹。";
    }
}

function pause() {
    if (mode==="scheduler") { simulated=now(); simRunning=false; }
    else video.pause();
    stopAudio();
    render();
}

byId("play").onclick=() => running()?pause():start();
byId("again").onclick=() => { jump(0); start(); };
byId("repeat").onclick=async () => {
    const activeMode=mode, time=now();
    const cue=timeline().cues.filter(([start]) => start<=time).at(-1);
    if (!cue) return;
    pause();
    try {
        await enableAudio();
        if (activeMode!==mode) return;
        stopAudio();
        if (!buffers[cue[3]]) {
            speakNumber(cue);
            return;
        }
        replaying=true;
        source=audio.createBufferSource();
        source.buffer=buffers[cue[3]];
        connectSpeechOutput(source);
        source.onended=() => { replaying=false; byId("status").textContent=""; };
        source.start();
        byId("status").textContent="重听 · "+cue[2];
    } catch { byId("status").textContent="语音暂时无法播放。"; }
};
seek.oninput=() => jump(Number(seek.value));
function updateFrequency() {
    byId("customFrequency").hidden=frequency.disabled || frequency.value!=="custom";
    intervalSeconds.value=requestedInterval() === intervals[frequency.value] ? intervalSeconds.value : requestedInterval();
    try {
        localStorage.setItem("ict.frequency",frequency.value);
        localStorage.setItem("ict.intervalSeconds",intervalSeconds.value);
    } catch {}
    stopAudio();
    render();
}
frequency.onchange=updateFrequency;
intervalSeconds.onchange=updateFrequency;
for (const button of document.querySelectorAll("[data-mode]")) button.onclick=() => selectMode(button.dataset.mode);
for (const event of ["loadedmetadata","seeked","pause","play","ended"]) video.addEventListener(event,render);
video.addEventListener("error", () => {
    if (mode!=="scheduler") byId("status").textContent="暂时无法读取演示视频。";
});
byId("importVideo").onclick = () => {
    const status = byId("importStatus");
    status.hidden = false;
    if (location.protocol === "file:") {
        status.textContent = "导入识别需要本机服务。请运行演示目录上一级的 Start-Demo.cmd。";
        return;
    }
    byId("videoFile").click();
};
byId("videoFile").onchange = async event => {
    const [file] = event.target.files;
    event.target.value = "";
    if (!file) return;
    pause();
    const button = byId("importVideo");
    const status = byId("importStatus");
    if (!file.name.toLowerCase().endsWith(".mp4") || file.size > 100*1024*1024) {
        status.textContent = "请选择不超过 100 MB 的 MP4 视频。";
        return;
    }
    button.disabled = true;
    status.textContent = "正在本机识别 " + file.name + "…";
    try {
        const response = await fetch("/analyze", {method:"POST", headers:{"X-ICT-Demo":"local-video"},body:file});
        const result = await response.json();
        if (!response.ok) throw new Error(result.error);
        const oldUrl = uploadedVideoUrl;
        uploadedVideoUrl = URL.createObjectURL(file);
        data.imported = {...result,video:uploadedVideoUrl};
        intervalPlans.clear();
        byId("importedMode").hidden = false;
        selectMode("imported");
        if (oldUrl) URL.revokeObjectURL(oldUrl);
        status.textContent = result.located
            ? file.name + " 已处理，共 " + result.frames.length + " 帧。"
            : file.name + " 已处理。未找到可确认的行人信号灯。";
    } catch (error) {
        status.textContent = error.message || "识别失败，请检查本机服务。";
    } finally {
        button.disabled = false;
    }
};
selectMode("countdown");
function step() {
    if (running()) render();
    requestAnimationFrame(step);
}
requestAnimationFrame(step);
window.addEventListener("resize",render);
