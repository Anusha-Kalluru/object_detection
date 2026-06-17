const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

const result = document.getElementById("result");
const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const voiceToggleBtn = document.getElementById("voiceToggle");

// Image elements
const imgYolo = document.getElementById("img-yolo");
const imgPreprocessed = document.getElementById("img-preprocessed");
const imgEdges = document.getElementById("img-edges");
const imgSegmented = document.getElementById("img-segmented");
const imgColor = document.getElementById("img-color");
const imgHist = document.getElementById("img-hist");

// UI Elements for performance
const processTimeText = document.getElementById("process-time");
const speedTag = document.getElementById("speed-tag");

// 1. GLOBAL STATE
let stream = null;
let isStreaming = false;
let isVoiceEnabled = true;
let lastSpokenNormalized = ""; 
let lastSpokenTime = 0;
const SPEECH_COOLDOWN = 4000;

// -----------------------------------
// STREAM CONTROL
// -----------------------------------

async function startCapture() {
    try {
        // Unlock browser Audio Policy
        window.speechSynthesis.speak(new SpeechSynthesisUtterance(""));

        result.innerText = "Initializing system...";
        stream = await navigator.mediaDevices.getUserMedia({ video: true });
        video.srcObject = stream;

        isStreaming = true;
        startBtn.disabled = true;
        stopBtn.disabled = false;
        speedTag.style.display = "inline-block";

        video.onloadedmetadata = () => {
            captureFrameLoop();
        };
    } catch (err) {
        result.innerText = "Error accessing camera: " + err.message;
    }
}

function stopCapture() {
    isStreaming = false; 
    if (stream) {
        stream.getTracks().forEach(track => track.stop());
        stream = null;
    }

    window.speechSynthesis.cancel();
    startBtn.disabled = false;
    stopBtn.disabled = true;
    speedTag.style.display = "none";
    result.innerText = "System Idle.";
    document.getElementById("count-card").style.display = "none";
}

// -----------------------------------
// CONTINUOUS CAPTURE LOOP
// -----------------------------------

function captureFrameLoop() {
    if (!isStreaming) return;

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    ctx.drawImage(video, 0, 0);

    canvas.toBlob(async (blob) => {
        if (!blob || !isStreaming) return;

        let formData = new FormData();
        formData.append("file", blob, "frame.jpg");

        const startTime = performance.now();

        try {
            let res = await fetch("http://127.0.0.1:8000/detect", {
                method: "POST",
                body: formData
            });

            if (!isStreaming) return;
            let data = await res.json();
            if (!isStreaming) return;

            const endTime = performance.now();
            processTimeText.innerText = Math.round(endTime - startTime);

            // Update Images
            if (data.images) {
                imgYolo.src = "data:image/jpeg;base64," + data.images.original_yolo;
                if (imgPreprocessed) imgPreprocessed.src = "data:image/jpeg;base64," + data.images.preprocessed;
                if (imgEdges) imgEdges.src = "data:image/jpeg;base64," + data.images.edges;
                if (imgSegmented) imgSegmented.src = "data:image/jpeg;base64," + data.images.segmented;
                if (imgColor) imgColor.src = "data:image/jpeg;base64," + data.images.color;
                if (imgHist) imgHist.src = "data:image/jpeg;base64," + data.images.histogram;
            }

            if (isStreaming) {
                handleSpeech(data.detections);
                updateObjectCounts(data.counts);
            }

        } catch (error) {
            console.error("Error detecting:", error);
            if (isStreaming) result.innerText = "Connection lost.";
        }

        if (isStreaming) {
            setTimeout(captureFrameLoop, 100);
        }
    }, "image/jpeg", 0.7);
}

// -----------------------------------
// AUDIO & SPEECH SYSTEM
// -----------------------------------

function handleSpeech(detections) {
    if (!isStreaming || !detections || detections.length === 0) {
        if (isStreaming) result.innerHTML = "Scanning for objects...";
        return;
    }

    if (window.speechSynthesis.speaking) return;

    // Update UI text for user with colors and icons
    let displayHtml = detections.map(d => {
        if (d.warning) {
            return `<span style="color: #ff4d4d; font-weight: bold;">⚠️ Warning! ${d.label} very close (${d.distance}m)</span>`;
        }
        return `<span>${d.label} (${d.distance}m)</span>`;
    }).join(", ");
    
    result.innerHTML = "Detected: " + displayHtml;

    let top2 = detections.slice(0, 2);
    let sentenceParts = [];
    let normalizedParts = [];

    top2.forEach(d => {
        let dist = d.distance.toFixed(1);
        if (d.warning) {
            sentenceParts.push(`Warning! ${d.label} is very close`);
            normalizedParts.push(`warning-${d.label}`);
        } else {
            sentenceParts.push(`${d.label} at ${dist} meters`);
            normalizedParts.push(`${d.label}`);
        }
    });

    let sentence = sentenceParts.join(", ");
    let normalized = normalizedParts.join(",");
    let now = Date.now();

    if (normalized === lastSpokenNormalized && (now - lastSpokenTime < SPEECH_COOLDOWN)) {
        return;
    }

    speak(sentence);
    lastSpokenNormalized = normalized;
    lastSpokenTime = now;
}

function speak(text) {
    if (!isStreaming || !isVoiceEnabled) return;
    let utterance = new SpeechSynthesisUtterance(text);
    window.speechSynthesis.speak(utterance);
}

// -----------------------------------
// IMAGE UPLOAD FEATURE
// -----------------------------------

async function uploadImage() {
    const fileInput = document.getElementById("fileInput");
    if (fileInput.files.length === 0) {
        alert("Please select an image first.");
        return;
    }

    const formData = new FormData();
    formData.append("file", fileInput.files[0]);
    result.innerText = "Analyzing image...";

    try {
        const response = await fetch("http://127.0.0.1:8000/detect-image", {
            method: "POST",
            body: formData
        });

        const data = await response.json();
        if (data.error) {
            result.innerText = "Error: " + data.error;
            return;
        }

        imgYolo.src = "data:image/jpeg;base64," + data.image;
        updateObjectCounts(data.counts);

        if (data.detections.length === 0) {
            result.innerHTML = "No objects found in image.";
        } else {
            let displayHtml = data.detections.map(d => {
                if (d.warning) {
                    return `<span style="color: #ff4d4d; font-weight: bold;">⚠️ Warning! ${d.label} very close (${d.distance}m)</span>`;
                }
                return `<span>${d.label} (${d.distance}m)</span>`;
            }).join(", ");
            
            result.innerHTML = "Analysis: " + displayHtml;
            
            let sentence = data.detections.slice(0, 2).map(d => {
                return d.warning ? `Warning! ${d.label} is very close` : `${d.label}`;
            }).join(", ");
            
            isVoiceEnabled && speak("Found in image: " + sentence);
        }
    } catch (error) {
        result.innerText = "Upload failed.";
    }
}

// -----------------------------------
// UI CONTROLS
// -----------------------------------

voiceToggleBtn.onclick = () => {
    isVoiceEnabled = !isVoiceEnabled;
    if (!isVoiceEnabled) {
        window.speechSynthesis.cancel();
        voiceToggleBtn.innerText = "🔇 Voice OFF";
        voiceToggleBtn.classList.add("btn-ghost");
        voiceToggleBtn.classList.remove("btn-secondary");
    } else {
        voiceToggleBtn.innerText = "🔊 Voice ON";
        voiceToggleBtn.classList.add("btn-secondary");
        voiceToggleBtn.classList.remove("btn-ghost");
    }
};

function toggleAdvanced() {
    const advancedView = document.getElementById("advancedView");
    const toggleBtn = document.getElementById("toggleBtn");
    
    if (advancedView.style.display === "none") {
        advancedView.style.display = "grid";
        toggleBtn.innerText = "⚙️ Hide Advanced View";
        toggleBtn.classList.add("btn-secondary");
        toggleBtn.classList.remove("btn-ghost");
    } else {
        advancedView.style.display = "none";
        toggleBtn.innerText = "⚙️ Show Advanced Processing";
        toggleBtn.classList.add("btn-ghost");
        toggleBtn.classList.remove("btn-secondary");
    }
}

function updateObjectCounts(counts) {
    const countDiv = document.getElementById("objectCount");
    const countCard = document.getElementById("count-card");
    
    if (!counts || Object.keys(counts).length === 0) {
        countCard.style.display = "none";
        return;
    }

    countCard.style.display = "block";
    let html = "";
    for (let label in counts) {
        html += `
            <div class="count-item">
                <span class="count-label">${label}</span>
                <span class="count-value">${counts[label]}</span>
            </div>
        `;
    }
    countDiv.innerHTML = html;
}