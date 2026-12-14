let lastResult = null;
let chatMessages = [];
let foodoraThreadId = sessionStorage.getItem("foodora_thread_id") || null;

function createChatbotUI() {
  if (document.getElementById("chatBtn")) return;
  const btn = document.createElement("button");
  btn.id = "chatBtn";
  btn.innerHTML = "🤖";
  btn.onclick = toggleChat;
  btn.style.cssText = "position:fixed;bottom:20px;right:20px;width:60px;height:60px;border-radius:50%;background:#ff6b35;color:white;font-size:28px;border:none;cursor:pointer;z-index:9999;box-shadow:0 4px 15px rgba(0,0,0,0.3);";
  document.body.appendChild(btn);

  const win = document.createElement("div");
  win.id = "chatWindow";
  win.style.cssText = "display:none;position:fixed;bottom:90px;right:20px;width:320px;max-width:90vw;height:450px;background:white;border-radius:15px;flex-direction:column;overflow:hidden;z-index:9999;box-shadow:0 8px 25px rgba(0,0,0,0.3);";
  win.innerHTML = `
    <div style="background:#ff6b35;color:white;padding:12px;font-weight:bold;display:flex;justify-content:space-between;align-items:center;">
      <span>🤖 FOODORA Assistant · Gemini AI</span>
      <span style="display:flex;gap:12px;align-items:center">
        <button onclick="exportFoodoraChat()" title="Download chat PDF" style="border:0;border-radius:8px;padding:4px 7px;cursor:pointer;background:white;color:#ff6b35;font-weight:bold">PDF</button>
        <span onclick="toggleChat()" style="cursor:pointer;">✕</span>
      </span>
    </div>
    <div style="padding:8px;display:flex;gap:5px;flex-wrap:wrap;background:#fff5f0;">
      <button onclick="sendQuick('Best seller dishes')" style="padding:5px 10px;border-radius:15px;border:1px solid #ff6b35;background:white;cursor:pointer;">Best Seller</button>
      <button onclick="sendQuick('Show vegetarian food')" style="padding:5px 10px;border-radius:15px;border:1px solid #ff6b35;background:white;cursor:pointer;">Veg</button>
      <button onclick="sendQuick('What offers are available?')" style="padding:5px 10px;border-radius:15px;border:1px solid #ff6b35;background:white;cursor:pointer;">Offers</button>
    </div>
    <div id="chatBody" style="flex:1;padding:10px;overflow-y:auto;display:flex;flex-direction:column;gap:8px;background:#fafafa;"></div>
    <div style="display:flex;padding:8px;gap:5px;border-top:1px solid #eee;">
      <input id="chatInput" placeholder="Ask about FOODORA..." onkeydown="if(event.key==='Enter') sendChat()" style="flex:1;padding:8px;border:1px solid #ddd;border-radius:20px;outline:none;">
      <button id="chatSendBtn" onclick="sendChat()" style="background:#ff6b35;color:white;border:none;padding:8px 15px;border-radius:20px;cursor:pointer;">Send</button>
    </div>`;
  document.body.appendChild(win);
  addMsg("Hi! I'm your FOODORA Gemini assistant. Ask me about menu items, prices, restaurants, offers, and website features.", "bot");
}

function toggleChat() {
  const w = document.getElementById("chatWindow");
  if (!w) return;
  w.style.display = (w.style.display === "none" || w.style.display === "") ? "flex" : "none";
}

function addMsg(text, who) {
  const body = document.getElementById("chatBody");
  if (!body) return;
  const d = document.createElement("div");
  d.style.cssText = who === "bot"
    ? "background:white;padding:8px 12px;border-radius:12px;max-width:85%;align-self:flex-start;box-shadow:0 1px 3px rgba(0,0,0,0.1);font-size:14px;white-space:pre-wrap;"
    : "background:#ff6b35;color:white;padding:8px 12px;border-radius:12px;max-width:85%;align-self:flex-end;font-size:14px;white-space:pre-wrap;";
  d.innerText = text;
  body.appendChild(d);
  body.scrollTop = body.scrollHeight;
}

function sendQuick(text) {
  const input = document.getElementById("chatInput");
  input.value = text;
  sendChat();
}

async function sendChat() {
  const input = document.getElementById("chatInput");
  const sendButton = document.getElementById("chatSendBtn");
  const question = input.value.trim();
  if (!question || sendButton.disabled) return;

  addMsg(question, "user");
  chatMessages.push({ role: "user", content: question });
  input.value = "";
  sendButton.disabled = true;
  sendButton.textContent = "...";
  addMsg("Thinking...", "bot");

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: question, thread_id: foodoraThreadId })
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Assistant is temporarily unavailable.");
    foodoraThreadId = data.thread_id || foodoraThreadId;
    if (foodoraThreadId) sessionStorage.setItem("foodora_thread_id", foodoraThreadId);

    const body = document.getElementById("chatBody");
    if (body && body.lastElementChild && body.lastElementChild.innerText === "Thinking...") {
      body.removeChild(body.lastElementChild);
    }
    const reply = data.reply || "Information Not Found";
    addMsg(reply, "bot");
    chatMessages.push({ role: "assistant", content: reply });
  } catch (error) {
    const body = document.getElementById("chatBody");
    if (body && body.lastElementChild && body.lastElementChild.innerText === "Thinking...") {
      body.removeChild(body.lastElementChild);
    }
    addMsg("Sorry, FOODORA AI is unavailable right now. Please try again in a moment.", "bot");
    console.error("FOODORA chat error:", error);
  } finally {
    sendButton.disabled = false;
    sendButton.textContent = "Send";
    input.focus();
  }
}

async function exportFoodoraChat() {
  if (!chatMessages.length) {
    addMsg("Start a conversation first, then you can export it as PDF.", "bot");
    return;
  }
  try {
    const response = await fetch("/api/chat/pdf", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages: chatMessages })
    });
    if (!response.ok) throw new Error("PDF generation failed.");
    const blob = await response.blob();
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "FOODORA_Chat.pdf";
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  } catch (error) {
    addMsg("Unable to generate the PDF right now. Please try again.", "bot");
    console.error("FOODORA PDF error:", error);
  }
}

createChatbotUI();
