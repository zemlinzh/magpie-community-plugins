import {
  AI_HOST, SAFE_TEXT, MAX_BODY_BYTES, isObject,
  safeError, invalid, abortReason, drain, secretsOf,
  redactError, redactErrorDetails, ERROR_PROTOCOL_FIELDS,
  bearerRejected, safeHeaders, messageFor, owns,
} from "./transport.js"

const DEPLOYMENT_PATH = /^\/v2\/inference\/deployments\/[A-Za-z0-9_-]+$/
const MODEL_NAME = /^[A-Za-z0-9._-]+$/
const DEFAULT_AZURE_EMBED_API_VERSION = "2024-02-01"
const GEMINI_EMBED_CONCURRENCY = 4

function validateInput(input, kind) {
  if (typeof input === "string") return
  if (!Array.isArray(input) || input.length === 0) {
    throw invalid("The \"input\" parameter must be a string or a non-empty array.")
  }
  if (input.every(item => typeof item === "string")) return
  if (kind === "azure-openai") {
    const isIntArray = arr => Array.isArray(arr) && arr.length > 0 && arr.every(n => Number.isInteger(n))
    if (isIntArray(input) || input.every(isIntArray)) return
  }
  throw invalid("The \"input\" parameter contains an unsupported item type.")
}

/**
 * Validate an OpenAI-shaped /v1/embeddings request for either an azure-openai
 * or gcp-vertexai embedding deployment.
 * @param {unknown} body
 * @param {*} [entry]
 * @returns {Record<string, unknown>}
 */
export function validateRequest(body, entry) {
  if (!isObject(body)) throw invalid("The request body must be a JSON object.")
  if (typeof body.model !== "string" || !body.model || /[\x00-\x1f\x7f]/.test(body.model)) {
    throw invalid("The \"model\" parameter must be a non-empty string.")
  }
  const kind = entry?.embeddingKind
  validateInput(body.input, kind)

  const out = { model: body.model, input: body.input }
  if ("dimensions" in body && body.dimensions !== undefined) {
    if (typeof body.dimensions !== "number" || !Number.isInteger(body.dimensions) || body.dimensions <= 0) {
      throw invalid("The \"dimensions\" parameter must be a positive integer.")
    }
    out.dimensions = body.dimensions
  }
  if ("encoding_format" in body && body.encoding_format !== undefined) {
    if (body.encoding_format !== "float" && body.encoding_format !== "base64") {
      throw invalid("The \"encoding_format\" parameter must be \"float\" or \"base64\".")
    }
    out.encoding_format = body.encoding_format
  }
  if ("user" in body && body.user !== undefined) {
    if (typeof body.user !== "string") throw invalid("The \"user\" parameter must be a string.")
    out.user = body.user
  }
  if ("task_type" in body && body.task_type !== undefined) {
    if (typeof body.task_type !== "string") throw invalid("The \"task_type\" parameter must be a string.")
    out.task_type = body.task_type
  }
  return out
}

function checkedDeploymentURL(entry, aiRoot) {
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
  return raw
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

async function postJSON(url, payload, { bearer, resourceGroup, signal, onRejectedToken }) {
  const headers = {
    "content-type": "application/json",
    accept: "application/json",
    authorization: "Bearer " + bearer,
    "AI-Resource-Group": resourceGroup,
  }
  const fetchImpl = globalThis.fetch
  let response
  try {
    response = await fetchImpl(url, { method: "POST", redirect: "error", headers, body: JSON.stringify(payload), signal })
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
  return response
}

function encodeFloat32Base64(values) {
  const f32 = new Float32Array(values.length)
  for (let i = 0; i < values.length; i++) f32[i] = values[i]
  return Buffer.from(f32.buffer, f32.byteOffset, f32.byteLength).toString("base64")
}

async function errorResponse(response, signal, secrets) {
  let native
  try {
    native = await readNative(response, signal)
  } catch (error) {
    if (signal?.aborted) throw abortReason(signal)
    const fallback = JSON.stringify({ error: { code: "inference-response", message: messageFor("inference-response") } })
    return new Response(fallback, { status: response.status, headers: safeHeaders(response) })
  }
  return new Response(JSON.stringify(redactFailure(native, secrets)), { status: response.status, headers: safeHeaders(response) })
}

async function dispatchAzureOpenAI({ entry, body, baseURL, bearer, resourceGroup, signal, secrets, onRejectedToken }) {
  const apiVersion = entry?.routePolicy?.apiVersion || DEFAULT_AZURE_EMBED_API_VERSION
  const url = `${baseURL}/embeddings?api-version=${encodeURIComponent(apiVersion)}`
  const payload = { input: body.input }
  if (body.dimensions !== undefined) payload.dimensions = body.dimensions
  if (body.encoding_format !== undefined) payload.encoding_format = body.encoding_format
  if (body.user !== undefined) payload.user = body.user

  const response = await postJSON(url, payload, { bearer, resourceGroup, signal, onRejectedToken })
  if (!response.ok) return errorResponse(response, signal, secrets)

  const native = await readNative(response, signal)
  if (!isObject(native) || !Array.isArray(native.data)) throw safeError("inference-response")
  const normalized = native.model ? native : { ...native, model: entry.canonicalID }
  return new Response(JSON.stringify(normalized), { status: response.status, headers: safeHeaders(response) })
}

async function dispatchVertexAI({ entry, body, baseURL, bearer, resourceGroup, signal, secrets, onRejectedToken }) {
  if (typeof entry?.modelName !== "string" || !MODEL_NAME.test(entry.modelName)) {
    throw safeError("inference-destination", { status: 502 })
  }
  const url = `${baseURL}/models/${entry.modelName}:embedContent`
  const texts = typeof body.input === "string" ? [body.input] : body.input
  const results = new Array(texts.length)
  let next = 0
  let failedResponse = null
  let failedError = null
  const localAbort = new AbortController()
  const onParentAbort = () => localAbort.abort(abortReason(signal))
  signal?.addEventListener("abort", onParentAbort, { once: true })
  if (signal?.aborted) onParentAbort()

  async function worker() {
    while (failedResponse === null && failedError === null && !localAbort.signal.aborted) {
      const index = next++
      if (index >= texts.length) return
      const payload = { content: { parts: [{ text: texts[index] }] } }
      if (body.dimensions !== undefined) payload.outputDimensionality = body.dimensions
      if (body.task_type !== undefined) payload.taskType = body.task_type
      try {
        const response = await postJSON(url, payload, { bearer, resourceGroup, signal: localAbort.signal, onRejectedToken })
        if (!response.ok) {
          if (failedResponse === null && failedError === null) {
            failedResponse = await errorResponse(response, localAbort.signal, secrets)
            localAbort.abort(safeError("inference-cancelled"))
          } else {
            void response.body?.cancel().catch(() => {})
          }
          return
        }
        const native = await readNative(response, localAbort.signal)
        const values = native?.embedding?.values
        if (!Array.isArray(values) || !values.every(v => typeof v === "number" && Number.isFinite(v))) {
          throw safeError("inference-response")
        }
        const tokenCount = native?.embedding?.statistics?.token_count
        results[index] = {
          embedding: body.encoding_format === "base64" ? encodeFloat32Base64(values) : values,
          tokens: typeof tokenCount === "number" && Number.isFinite(tokenCount) ? Math.max(0, Math.floor(tokenCount)) : 0,
        }
      } catch (error) {
        if (failedResponse === null && failedError === null) {
          failedError = signal?.aborted ? abortReason(signal) : error
          localAbort.abort(safeError("inference-cancelled"))
        }
        return
      }
    }
  }

  try {
    const workers = []
    for (let i = 0; i < Math.min(GEMINI_EMBED_CONCURRENCY, texts.length); i++) workers.push(worker())
    await Promise.all(workers)
  } finally {
    signal?.removeEventListener("abort", onParentAbort)
  }

  if (failedResponse !== null) return failedResponse
  if (failedError !== null) throw failedError

  let totalTokens = 0
  const data = results.map((item, index) => {
    totalTokens += item.tokens
    return { object: "embedding", index, embedding: item.embedding }
  })

  const out = {
    object: "list",
    data,
    model: entry.canonicalID,
    usage: { prompt_tokens: totalTokens, total_tokens: totalTokens },
  }
  return new Response(JSON.stringify(out), {
    status: 200,
    headers: new Headers({ "content-type": "application/json", "x-magpie-sign-in": "kept" }),
  })
}

/**
 * Dispatch an OpenAI-shaped /v1/embeddings call to either an Azure OpenAI or
 * GCP Vertex AI SAP AI Core deployment.
 * @param {{ entry: *, body: Record<string, unknown>, credentials: *, token: *, signal?: AbortSignal, extraSecrets?: string[], rejectedToken?: () => void }} args
 * @returns {Promise<Response>}
 */
export async function dispatch({ entry, body, credentials, token, signal, extraSecrets, rejectedToken: onRejectedToken } = /** @type {*} */ ({})) {
  if (signal?.aborted) throw abortReason(signal)

  const baseURL = checkedDeploymentURL(entry, credentials?.aiRoot)
  const bearer = token?.value
  if (typeof bearer !== "string" || !SAFE_TEXT.test(bearer)) throw safeError("internal", { status: 500 })
  const resourceGroup = credentials?.resourceGroup
  if (typeof resourceGroup !== "string" || !SAFE_TEXT.test(resourceGroup)) throw safeError("internal", { status: 500 })

  const secrets = secretsOf(credentials, token, extraSecrets)
  if (entry?.embeddingKind === "azure-openai") {
    return dispatchAzureOpenAI({ entry, body, baseURL, bearer, resourceGroup, signal, secrets, onRejectedToken })
  }
  if (entry?.embeddingKind === "gcp-vertexai") {
    return dispatchVertexAI({ entry, body, baseURL, bearer, resourceGroup, signal, secrets, onRejectedToken })
  }
  throw safeError("inference-destination", { status: 502 })
}
