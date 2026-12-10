import {
  AI_HOST, SAFE_TEXT, MAX_BODY_BYTES, isObject,
  safeError, invalid, abortReason, drain, secretsOf,
  redactError, redactErrorDetails, ERROR_PROTOCOL_FIELDS,
  bearerRejected, safeHeaders, streamHeaders, SSE_ENCODER, messageFor, owns,
} from "./transport.js"

const DEPLOYMENT_PATH = /^\/v2\/inference\/deployments\/[A-Za-z0-9_-]+$/
const MODEL_NAME = /^[A-Za-z0-9._-]+$/

/**
 * Validate a native Google Gemini generateContent / streamGenerateContent
 * request body. Preserves standard Gemini fields (contents, systemInstruction,
 * tools, toolConfig, generationConfig, safetySettings, cachedContent, labels)
 * and enforces per-model image input gating.
 * @param {unknown} body
 * @param {*} [entry]
 * @returns {Record<string, unknown>}
 */
export function validateRequest(body, entry) {
  const allowImage = entry?.capabilities?.image === true
  if (!isObject(body)) throw invalid("The request body must be a JSON object.")
  if (!Array.isArray(body.contents) || body.contents.length === 0) {
    throw invalid("The \"contents\" parameter must be a non-empty array.")
  }
  for (const item of body.contents) {
    if (!isObject(item) || !Array.isArray(item.parts)) {
      throw invalid("Each item in \"contents\" must be an object with a \"parts\" array.")
    }
    if (!allowImage) {
      for (const part of item.parts) {
        if (!isObject(part)) continue
        const inline = isObject(part.inlineData) ? part.inlineData : (isObject(part.inline_data) ? part.inline_data : null)
        const mime = inline ? (inline.mimeType ?? inline.mime_type) : undefined
        if (typeof mime === "string" && /^image\//i.test(mime)) {
          throw invalid("Image content is not supported for this model.")
        }
      }
    }
  }
  const out = { ...body }
  delete out.model
  return out
}

/**
 * Validate the eligible deployment and resolve the Vertex AI Gemini route.
 * @param {*} entry
 * @param {string} [aiRoot]
 * @param {boolean} [stream]
 * @returns {string}
 */
function targetURL(entry, aiRoot, stream) {
  const raw = entry?.deploymentURL
  const reject = () => safeError("inference-destination", { status: 502 })
  if (typeof raw !== "string" || !/^https:\/\//i.test(raw) ||
      /[\x00-\x20\x7f-\x9f\\\s?#]/.test(raw) || /%(?:2f|5c|2e)/i.test(raw)) throw reject()
  let url
  try { url = new URL(raw) } catch { throw reject() }
  if (url.protocol !== "https:" || url.username || url.password || url.port || url.search || url.hash) throw reject()
  if (!AI_HOST.test(url.hostname)) throw reject()
  if (typeof aiRoot === "string" && aiRoot && url.origin !== aiRoot) throw reject()
  if (!DEPLOYMENT_PATH.test(url.pathname) || raw !== url.origin + url.pathname) throw reject()
  if (typeof entry?.modelName !== "string" || !MODEL_NAME.test(entry.modelName)) throw reject()
  const action = stream ? ":streamGenerateContent?alt=sse" : ":generateContent"
  return `${raw}/models/${entry.modelName}${action}`
}

function redactFailure(native, secrets) {
  if (Array.isArray(native)) return native.map(item => redactFailure(item, secrets))
  if (isObject(native) && "error" in native) {
    const out = Object.create(null)
    for (const key of Object.keys(native)) {
      out[key] = key === "error"
        ? redactError(native.error, secrets)
        : ERROR_PROTOCOL_FIELDS.has(key) ? native[key] : redactErrorDetails(native[key], secrets)
    }
    return out
  }
  return redactError(native, secrets)
}

async function readNative(response, signal) {
  if (!response.body) throw safeError("inference-response")
  let bytes
  try {
    bytes = await drain(response.body, signal, MAX_BODY_BYTES, () => safeError("inference-response", { status: 502, message: messageFor("inference-response") }))
  } catch (error) {
    if (signal?.aborted) throw abortReason(signal)
    if (owns(error)) throw error
    throw safeError("inference-response")
  }
  try {
    return JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes))
  } catch {
    throw safeError("inference-response")
  }
}

function geminiErrorEvent(code) {
  return `data: ${JSON.stringify({ error: { code: 502, status: "UNAVAILABLE", message: messageFor(code) } })}\n\n`
}

/**
 * Bounded, incremental SSE relay for Vertex AI Gemini :streamGenerateContent?alt=sse.
 * Unlike OpenAI Responses, Gemini SSE terminates cleanly on EOF once at least
 * one valid JSON frame has been relayed.
 * @param {ReadableStream<Uint8Array>} upstream
 * @param {AbortSignal | undefined} signal
 * @param {string[]} secrets
 * @returns {ReadableStream<Uint8Array>}
 */
function geminiSSERelay(upstream, signal, secrets) {
  const reader = upstream.getReader()
  const decoder = new TextDecoder("utf-8", { fatal: true })
  let chunk = new Uint8Array(0)
  let cursor = 0
  let skipLF = false
  let lineEmpty = true
  let frameBytes = 0
  /** @type {Uint8Array[]} */
  let parts = []
  let emitted = 0
  let finished = false
  let released = false
  let onAbort = () => {}

  const release = () => {
    if (released) return
    released = true
    signal?.removeEventListener("abort", onAbort)
    void reader.cancel().catch(() => {})
    reader.releaseLock()
    chunk = new Uint8Array(0)
    parts = []
  }

  const fail = (output, code) => {
    finished = true
    release()
    output.enqueue(SSE_ENCODER.encode(geminiErrorEvent(code)))
    output.close()
  }

  const takeFrame = () => {
    let start = cursor
    while (cursor < chunk.length) {
      const byte = chunk[cursor++]
      if (skipLF) {
        skipLF = false
        if (byte === 10) {
          if (!frameBytes) start = cursor
          else if (++frameBytes > MAX_BODY_BYTES) throw safeError("inference-response")
          continue
        }
      }
      if (++frameBytes > MAX_BODY_BYTES) throw safeError("inference-response")
      if (byte !== 10 && byte !== 13) { lineEmpty = false; continue }
      skipLF = byte === 13
      if (lineEmpty) {
        parts.push(chunk.subarray(start, cursor))
        const text = parts.map(part => decoder.decode(part, { stream: true })).join("") + decoder.decode()
        parts = []
        frameBytes = 0
        return text
      }
      lineEmpty = true
    }
    if (cursor > start) parts.push(chunk.subarray(start, cursor))
    return null
  }

  const parseAndEmit = (raw, output) => {
    const lines = raw.split(/\r\n|\r|\n/)
    const data = []
    for (const line of lines) {
      const colon = line.indexOf(":")
      const field = colon < 0 ? line : line.slice(0, colon)
      let value = colon < 0 ? "" : line.slice(colon + 1)
      if (value.startsWith(" ")) value = value.slice(1)
      if (field === "data") data.push(value)
    }
    if (!data.length) return false
    let event
    try { event = JSON.parse(data.join("\n")) } catch { throw safeError("inference-response") }
    if (!isObject(event)) throw safeError("inference-response")
    let text
    if (event.error != null) {
      const redacted = redactFailure(event, secrets)
      text = "data: " + JSON.stringify(redacted) + "\n\n"
    } else {
      text = raw.replace(/\r\n|\r/g, "\n")
      if (!text.endsWith("\n\n")) text = text.replace(/\n*$/, "\n\n")
    }
    emitted++
    output.enqueue(SSE_ENCODER.encode(text))
    if (event.error != null) {
      finished = true
      release()
      output.close()
    }
    return true
  }

  return new ReadableStream({
    start(output) {
      onAbort = () => {
        if (finished) return
        finished = true
        release()
        output.error(safeError("inference-cancelled"))
      }
      signal?.addEventListener("abort", onAbort, { once: true })
      if (signal?.aborted) onAbort()
    },
    async pull(output) {
      if (finished) { output.close(); return }
      try {
        for (;;) {
          const raw = takeFrame()
          if (raw !== null) {
            if (parseAndEmit(raw, output)) return
            continue
          }
          let next
          try { next = await reader.read() }
          catch {
            if (!finished) fail(output, "inference-network")
            return
          }
          if (finished) return
          if (next.done) {
            if (parts.length > 0) {
              const tail = parts.map(part => decoder.decode(part, { stream: true })).join("") + decoder.decode()
              parts = []
              frameBytes = 0
              if (tail.trim()) parseAndEmit(tail, output)
            }
            if (finished) return
            if (emitted === 0) {
              fail(output, "inference-response")
              return
            }
            finished = true
            release()
            output.close()
            return
          }
          chunk = next.value
          cursor = 0
        }
      } catch {
        if (!finished) fail(output, "inference-response")
      }
    },
    cancel() {
      finished = true
      release()
    },
  }, { highWaterMark: 0 })
}

/**
 * Perform one account-authenticated Vertex AI Gemini inference call and return
 * native Gemini JSON or incremental SSE.
 * @param {{ entry: *, body: Record<string, unknown>, stream?: boolean, credentials: *, token: *, signal?: AbortSignal, extraSecrets?: string[], rejectedToken?: () => void }} args
 * @returns {Promise<Response>}
 */
export async function dispatch({ entry, body, stream = true, credentials, token, signal, extraSecrets, rejectedToken: onRejectedToken } = /** @type {*} */ ({})) {
  if (signal?.aborted) throw abortReason(signal)

  const url = targetURL(entry, credentials?.aiRoot, stream === true)
  const bearer = token?.value
  if (typeof bearer !== "string" || !SAFE_TEXT.test(bearer)) throw safeError("internal", { status: 500 })
  const resourceGroup = credentials?.resourceGroup
  if (typeof resourceGroup !== "string" || !SAFE_TEXT.test(resourceGroup)) throw safeError("internal", { status: 500 })

  const headers = {
    "content-type": "application/json",
    accept: stream ? "text/event-stream" : "application/json",
    authorization: "Bearer " + bearer,
    "AI-Resource-Group": resourceGroup,
  }
  const payload = JSON.stringify(body)

  const fetchImpl = globalThis.fetch
  let response
  try {
    response = await fetchImpl(url, { method: "POST", redirect: "error", headers, body: payload, signal })
  } catch {
    if (signal?.aborted) throw abortReason(signal)
    throw safeError("inference-network")
  }

  if (signal?.aborted) {
    void response.body?.cancel().catch(() => {})
    throw abortReason(signal)
  }

  if (response.redirected || response.type === "opaqueredirect" ||
      (response.status >= 300 && response.status < 400) ||
      (response.url && response.url !== url)) {
    void response.body?.cancel().catch(() => {})
    throw safeError("inference-redirect")
  }

  const rejectedToken = response.status === 401 && bearerRejected(response.headers.get("www-authenticate"))
  if (rejectedToken && typeof onRejectedToken === "function") onRejectedToken()

  if (stream && response.ok) {
    const contentType = response.headers.get("content-type") || ""
    if (!response.body || !/^text\/event-stream(?:\s*;|\s*$)/i.test(contentType)) {
      void response.body?.cancel().catch(() => {})
      throw safeError("inference-response")
    }
    const relayStream = geminiSSERelay(response.body, signal, secretsOf(credentials, token, extraSecrets))
    return new Response(relayStream, { status: response.status, headers: streamHeaders() })
  }

  let native
  try {
    native = await readNative(response, signal)
  } catch (error) {
    if (signal?.aborted) throw abortReason(signal)
    if (!response.ok) {
      const fallback = JSON.stringify({ error: { code: "inference-response", message: messageFor("inference-response") } })
      return new Response(fallback, { status: response.status, headers: safeHeaders(response) })
    }
    throw error
  }

  if (response.ok && !isObject(native)) throw safeError("inference-response")

  const failed = !response.ok || (isObject(native) && native.error != null)
  const serialized = failed
    ? JSON.stringify(redactFailure(native, secretsOf(credentials, token, extraSecrets)))
    : JSON.stringify(native)

  return new Response(serialized, { status: response.status, headers: safeHeaders(response) })
}
