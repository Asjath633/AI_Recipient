/**
 * CampusVoice-AI — Frontend Script
 * Handles text chat, voice recording, and API communication.
 */

const chatArea = document.getElementById("chatArea");
const textInput = document.getElementById("textInput");
const sendBtn = document.getElementById("sendBtn");
const voiceBtn = document.getElementById("voiceBtn");

let mediaRecorder = null;
let audioChunks = [];
let isRecording = false;

// --- Chat Functions ---

function addMessage(content, role = "user") {
    // Remove welcome message if present
    const welcome = chatArea.querySelector(".welcome-message");
    if (welcome) welcome.remove();

    const msg = document.createElement("div");
    msg.classList.add("message", role);

    const label = document.createElement("div");
    label.classList.add("label");
    label.textContent = role === "user" ? "You" : "CampusVoice";

    const text = document.createElement("div");
    text.textContent = content;

    msg.appendChild(label);
    msg.appendChild(text);
    chatArea.appendChild(msg);
    chatArea.scrollTop = chatArea.scrollHeight;
}

function showTyping() {
    const indicator = document.createElement("div");
    indicator.classList.add("typing-indicator");
    indicator.id = "typingIndicator";
    indicator.innerHTML = "<span></span><span></span><span></span>";
    chatArea.appendChild(indicator);
    chatArea.scrollTop = chatArea.scrollHeight;
}

function hideTyping() {
    const indicator = document.getElementById("typingIndicator");
    if (indicator) indicator.remove();
}

// --- Text Chat ---

async function sendTextQuery(query) {
    addMessage(query, "user");
    showTyping();

    try {
        const res = await fetch("/api/chat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ query }),
        });

        const data = await res.json();
        hideTyping();

        if (res.ok) {
            addMessage(data.response, "assistant");
        } else {
            addMessage("Sorry, something went wrong. Please try again.", "assistant");
        }
    } catch (err) {
        hideTyping();
        addMessage("Connection error. Please check if the server is running.", "assistant");
    }
}

sendBtn.addEventListener("click", () => {
    const query = textInput.value.trim();
    if (query) {
        sendTextQuery(query);
        textInput.value = "";
    }
});

textInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
        sendBtn.click();
    }
});

// --- Voice Recording ---

voiceBtn.addEventListener("click", async () => {
    if (isRecording) {
        stopRecording();
    } else {
        startRecording();
    }
});

async function startRecording() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        mediaRecorder = new MediaRecorder(stream);
        audioChunks = [];

        mediaRecorder.ondataavailable = (e) => audioChunks.push(e.data);
        mediaRecorder.onstop = () => sendAudio();

        mediaRecorder.start();
        isRecording = true;
        voiceBtn.classList.add("recording");
    } catch (err) {
        addMessage("Microphone access denied. Please allow mic permissions.", "assistant");
    }
}

function stopRecording() {
    if (mediaRecorder && mediaRecorder.state !== "inactive") {
        mediaRecorder.stop();
        mediaRecorder.stream.getTracks().forEach((t) => t.stop());
    }
    isRecording = false;
    voiceBtn.classList.remove("recording");
}

async function sendAudio() {
    const blob = new Blob(audioChunks, { type: "audio/webm" });
    const formData = new FormData();
    formData.append("audio", blob, "recording.webm");

    addMessage("🎤 [Voice message sent]", "user");
    showTyping();

    try {
        const res = await fetch("/api/voice", {
            method: "POST",
            body: formData,
        });

        const data = await res.json();
        hideTyping();

        if (res.ok) {
            addMessage(`📝 "${data.transcript}"`, "user");
            addMessage(data.response, "assistant");

            // Play audio if available
            if (data.audio_base64) {
                const audio = new Audio(`data:audio/mpeg;base64,${data.audio_base64}`);
                audio.play().catch(() => {});
            }
        } else {
            console.error("[Voice] Server error:", data);
            const detail = data.detail || "Unknown error";
            addMessage(`Could not process voice input: ${detail}`, "assistant");
        }
    } catch (err) {
        hideTyping();
        console.error("[Voice] Connection error:", err);
        addMessage("Connection error during voice processing.", "assistant");
    }
}
