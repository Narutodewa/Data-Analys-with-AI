// Worker Cloudflare: menyajikan antarmuka statis dan meneruskan permintaan AI.
// Key hanya ada di secret Worker, tidak pernah dikirim ke browser.
const MAX_PROMPT = 60000;   // karakter
const MAX_TOKENS = 2000;

const json = (o, status = 200) => new Response(JSON.stringify(o), { status, headers: { "content-type": "application/json; charset=utf-8", "cache-control": "no-store" } });

function cfg(env) {
  const provider = (env.AI_PROVIDER || "openai").toLowerCase() === "anthropic" ? "anthropic" : "openai";
  const key = provider === "anthropic" ? env.ANTHROPIC_API_KEY : env.OPENAI_API_KEY;
  const model = env.AI_MODEL || (provider === "anthropic" ? "claude-sonnet-5-5" : "gpt-4o-mini");
  const base = (env.OPENAI_BASE_URL || "https://api.openai.com/v1").replace(/\/$/, "");
  return { provider, key, model, base, enabled: !!key };
}

async function complete(c, prompt, maxTokens) {
  let r, data;
  if (c.provider === "anthropic") {
    r = await fetch("https://api.anthropic.com/v1/messages", {
      method: "POST",
      headers: { "x-api-key": c.key, "anthropic-version": "2023-06-01", "content-type": "application/json" },
      body: JSON.stringify({ model: c.model, max_tokens: maxTokens, messages: [{ role: "user", content: prompt }] }),
    });
  } else {
    r = await fetch(c.base + "/chat/completions", {
      method: "POST",
      headers: { authorization: "Bearer " + c.key, "content-type": "application/json" },
      body: JSON.stringify({ model: c.model, max_tokens: maxTokens, messages: [{ role: "user", content: prompt }] }),
    });
  }
  try { data = await r.json(); } catch { data = {}; }
  if (!r.ok) {
    const m = data && data.error && (data.error.message || data.error);
    throw new Error(`Penyedia AI menolak permintaan (${r.status}): ${typeof m === "string" ? m : "tanpa pesan"}`);
  }
  return c.provider === "anthropic"
    ? (data.content || []).map((b) => b.text || "").join("")
    : (data.choices && data.choices[0] && data.choices[0].message && data.choices[0].message.content) || "";
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const c = cfg(env);
    if (url.pathname === "/api/ai/status" && request.method === "GET")
      return json({ enabled: c.enabled, provider: c.provider, model: c.model, ml: false });
    if (url.pathname === "/api/llm" && request.method === "POST") {
      if (!c.enabled) return json({ detail: "AI belum dikonfigurasi di server (secret API key belum diisi)." }, 503);
      let body;
      try { body = await request.json(); } catch { return json({ detail: "Permintaan tidak valid." }, 400); }
      const prompt = String(body.prompt || "");
      if (!prompt || prompt.length > MAX_PROMPT) return json({ detail: "Prompt kosong atau terlalu panjang." }, 400);
      const maxTokens = Math.min(Math.max(parseInt(body.max_tokens, 10) || 1800, 1), MAX_TOKENS);
      try { return json({ text: await complete(c, prompt, maxTokens) }); }
      catch (e) { return json({ detail: String(e.message || e) }, 502); }
    }
    if (url.pathname.startsWith("/api/")) return json({ detail: "Fitur ini butuh server Python penuh." }, 501);
    return env.ASSETS.fetch(request);
  },
};
