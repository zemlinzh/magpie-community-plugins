import test from "node:test"
import assert from "node:assert/strict"
import fs from "node:fs/promises"
import os from "node:os"
import path from "node:path"
import { resolveDeployment, projectModels } from "../src/discovery.js"
import { SAPAICorePlugin } from "../src/index.js"

const AI_ROOT = "https://api.ai.prod.us10.hana.ondemand.com"
const AUTH_ROOT = "https://tenant.authentication.us10.hana.ondemand.com"

const makeDeployment = (id, modelName, version, configurationId) => ({
  id,
  status: "RUNNING",
  scenarioId: "foundation-models",
  configurationId,
  deploymentUrl: `${AI_ROOT}/v2/inference/deployments/${id}`,
  details: { resources: { backendDetails: { model: { name: modelName, version } } } },
})

const makeConfig = (id, executableId, modelName, modelVersion) => ({
  id,
  scenarioId: "foundation-models",
  executableId,
  parameterBindings: [
    { key: "modelName", value: modelName },
    { key: "modelVersion", value: modelVersion },
  ],
})

const CATALOG = {
  count: 3,
  resources: [
    {
      model: "gemini-4-neon",
      executableId: "gcp-vertexai",
      displayName: "Gemini 4 Neon",
      provider: "Google",
      allowedScenarios: [{ scenarioId: "foundation-models", executableId: "gcp-vertexai" }],
      versions: [{
        name: "001",
        isLatest: true,
        deprecated: false,
        retirementDate: "",
        contextLength: 1048576,
        inputTypes: ["text", "image", "audio", "video"],
        capabilities: ["text-generation", "image-recognition", "speech-to-text", "reasoning"],
        streamingSupported: true,
      }],
    },
    {
      model: "gemini-embedding-2",
      executableId: "gcp-vertexai",
      displayName: "Gemini Embedding 2",
      provider: "Google",
      allowedScenarios: [{ scenarioId: "foundation-models", executableId: "gcp-vertexai" }],
      versions: [{
        name: "001",
        isLatest: true,
        deprecated: false,
        retirementDate: "",
        contextLength: 8192,
        inputTypes: ["text", "image", "audio", "video"],
        capabilities: ["embedding"],
        streamingSupported: false,
      }],
    },
    {
      model: "text-embedding-3-large",
      executableId: "azure-openai",
      displayName: "Text Embedding 3 Large",
      provider: "OpenAI",
      allowedScenarios: [{ scenarioId: "foundation-models", executableId: "azure-openai" }],
      versions: [{
        name: "1",
        isLatest: true,
        deprecated: false,
        retirementDate: "",
        contextLength: 8192,
        inputTypes: ["text"],
        capabilities: ["embedding"],
        streamingSupported: false,
      }],
    },
  ],
}

test("resolves gcp-vertexai Gemini generation and both Vertex AI / Azure OpenAI embedding deployments", () => {
  const gem = resolveDeployment({
    deployment: makeDeployment("dep-gem", "gemini-4-neon", "001", "cfg-gem"),
    configuration: makeConfig("cfg-gem", "gcp-vertexai", "gemini-4-neon", "001"),
    catalog: CATALOG,
    aiRoot: AI_ROOT,
  })
  assert.equal(gem.protocol, "gemini")
  assert.equal(gem.canonicalID, "gemini-4-neon")
  assert.equal(gem.displayLabel, "Gemini 4 Neon")
  assert.equal(gem.apiNpm, "@ai-sdk/google")
  assert.equal(gem.capabilities.reasoning, true)
  assert.equal(gem.capabilities.image, true)

  const gemEmb = resolveDeployment({
    deployment: makeDeployment("dep-gemb", "gemini-embedding-2", "001", "cfg-gemb"),
    configuration: makeConfig("cfg-gemb", "gcp-vertexai", "gemini-embedding-2", "001"),
    catalog: CATALOG,
    aiRoot: AI_ROOT,
  })
  assert.equal(gemEmb.protocol, "embeddings")
  assert.equal(gemEmb.embeddingKind, "gcp-vertexai")
  assert.equal(gemEmb.canonicalID, "gemini-embedding-2")
  assert.equal(gemEmb.capabilities.text, false)
  assert.equal(gemEmb.capabilities.embedding, true)

  const oaiEmb = resolveDeployment({
    deployment: makeDeployment("dep-oemb", "text-embedding-3-large", "1", "cfg-oemb"),
    configuration: makeConfig("cfg-oemb", "azure-openai", "text-embedding-3-large", "1"),
    catalog: CATALOG,
    aiRoot: AI_ROOT,
  })
  assert.equal(oaiEmb.protocol, "embeddings")
  assert.equal(oaiEmb.embeddingKind, "azure-openai")
  assert.equal(oaiEmb.canonicalID, "text-embedding-3-large")
  assert.equal(oaiEmb.capabilities.text, false)
  assert.equal(oaiEmb.capabilities.embedding, true)

  const projected = projectModels({
    "gemini-4-neon": gem,
    "gemini-embedding-2": gemEmb,
    "text-embedding-3-large": oaiEmb,
  })
  assert.equal(projected["gemini-4-neon"].api.npm, "@ai-sdk/google")
  assert.equal(projected["gemini-4-neon"].capabilities.reasoning, true)
  assert.equal(projected["gemini-4-neon"].capabilities.output.text, true)
  assert.equal(projected["gemini-4-neon"].limit.context, 1048576)

  assert.equal(projected["gemini-embedding-2"].capabilities.output.text, false)
  assert.equal(projected["gemini-embedding-2"].capabilities.toolcall, false)
  assert.equal(projected["text-embedding-3-large"].capabilities.output.text, false)
  assert.equal(projected["text-embedding-3-large"].capabilities.toolcall, false)
})

test("dispatches Gemini SSE/JSON and both Azure OpenAI and Vertex AI embeddings end-to-end", async () => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), "sap-aicore-gem-"))
  const credFile = path.join(dir, "creds.json")
  await fs.writeFile(credFile, JSON.stringify({
    authUrl: AUTH_ROOT,
    baseUrl: AI_ROOT,
    clientId: "sb-test-id",
    clientSecret: "super-secret-value",
    resourceGroup: "default",
  }))

  const seen = []
  const origFetch = globalThis.fetch
  globalThis.fetch = async (url, init) => {
    const u = String(url)
    seen.push({ url: u, body: init?.body ? String(init.body) : "" })
    if (u === `${AUTH_ROOT}/oauth/token`) {
      return new Response(JSON.stringify({ access_token: "tok-secret-123", expires_in: 3600, token_type: "bearer" }), {
        status: 200, headers: { "content-type": "application/json" },
      })
    }
    if (u.startsWith(`${AI_ROOT}/v2/lm/deployments`)) {
      const skip = Number(new URL(u).searchParams.get("$skip") || "0")
      const resources = skip > 0 ? [] : [
        makeDeployment("dep-gem", "gemini-4-neon", "001", "cfg-gem"),
        makeDeployment("dep-gemb", "gemini-embedding-2", "001", "cfg-gemb"),
        makeDeployment("dep-oemb", "text-embedding-3-large", "1", "cfg-oemb"),
      ]
      return new Response(JSON.stringify({
        count: 3,
        resources,
      }), { status: 200, headers: { "content-type": "application/json" } })
    }
    if (u === `${AI_ROOT}/v2/lm/configurations/cfg-gem`) {
      return new Response(JSON.stringify(makeConfig("cfg-gem", "gcp-vertexai", "gemini-4-neon", "001")), {
        status: 200, headers: { "content-type": "application/json" },
      })
    }
    if (u === `${AI_ROOT}/v2/lm/configurations/cfg-gemb`) {
      return new Response(JSON.stringify(makeConfig("cfg-gemb", "gcp-vertexai", "gemini-embedding-2", "001")), {
        status: 200, headers: { "content-type": "application/json" },
      })
    }
    if (u === `${AI_ROOT}/v2/lm/configurations/cfg-oemb`) {
      return new Response(JSON.stringify(makeConfig("cfg-oemb", "azure-openai", "text-embedding-3-large", "1")), {
        status: 200, headers: { "content-type": "application/json" },
      })
    }
    if (u === `${AI_ROOT}/v2/lm/scenarios/foundation-models/models`) {
      return new Response(JSON.stringify(CATALOG), { status: 200, headers: { "content-type": "application/json" } })
    }
    if (u === `${AI_ROOT}/v2/inference/deployments/dep-gem/models/gemini-4-neon:streamGenerateContent?alt=sse`) {
      const sse =
        `data: ${JSON.stringify({ candidates: [{ content: { role: "model", parts: [{ text: "Hello " }] } }] })}\n\n` +
        `data: ${JSON.stringify({ candidates: [{ content: { role: "model", parts: [{ text: "Gemini" }] }, finishReason: "STOP" }], usageMetadata: { promptTokenCount: 4, candidatesTokenCount: 2 } })}\n\n`
      return new Response(sse, { status: 200, headers: { "content-type": "text/event-stream; charset=utf-8" } })
    }
    if (u === `${AI_ROOT}/v2/inference/deployments/dep-gem/models/gemini-4-neon:generateContent`) {
      return new Response(JSON.stringify({
        candidates: [{ content: { role: "model", parts: [{ text: "OK" }] }, finishReason: "STOP" }],
      }), { status: 200, headers: { "content-type": "application/json" } })
    }
    if (u === `${AI_ROOT}/v2/inference/deployments/dep-oemb/embeddings?api-version=2024-02-01`) {
      return new Response(JSON.stringify({
        object: "list",
        data: [{ object: "embedding", index: 0, embedding: [0.1, 0.2] }],
        model: "text-embedding-3-large",
        usage: { prompt_tokens: 2, total_tokens: 2 },
      }), { status: 200, headers: { "content-type": "application/json" } })
    }
    if (u === `${AI_ROOT}/v2/inference/deployments/dep-gemb/models/gemini-embedding-2:embedContent`) {
      const parsed = JSON.parse(String(init.body))
      const text = parsed.content.parts[0].text
      return new Response(JSON.stringify({
        embedding: {
          values: text === "a" ? [0.25, -0.5] : [0.75, 0.125],
          statistics: { token_count: 3 },
        },
      }), { status: 200, headers: { "content-type": "application/json" } })
    }
    return new Response("not found: " + u, { status: 404 })
  }

  try {
    const plugin = await SAPAICorePlugin({})
    const authRes = await plugin.auth.methods[0].authorize({ credentialFile: credFile })
    assert.equal(authRes.type, "success")
    const stored = { type: "api", key: authRes.key, metadata: authRes.metadata }
    const loaded = await plugin.auth.loader(async () => stored)

    // 1. Gemini streaming SSE (exact Magpie pluginFetch URL)
    const sseRes = await loaded.fetch(`${AI_ROOT}/models/gemini-4-neon:streamGenerateContent?alt=sse`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ contents: [{ role: "user", parts: [{ text: "hi" }] }] }),
    })
    assert.equal(sseRes.status, 200)
    assert.match(sseRes.headers.get("content-type"), /^text\/event-stream/)
    const sseText = await sseRes.text()
    assert.ok(sseText.includes('"Hello "') && sseText.includes('"Gemini"'))

    // 2. Gemini non-streaming JSON
    const jsonRes = await loaded.fetch(`${AI_ROOT}/models/gemini-4-neon:generateContent`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ contents: [{ role: "user", parts: [{ text: "hi" }] }] }),
    })
    assert.equal(jsonRes.status, 200)
    const jsonBody = await jsonRes.json()
    assert.equal(jsonBody.candidates[0].content.parts[0].text, "OK")

    // 3. Azure OpenAI embedding
    const oaiRes = await loaded.fetch(`${AI_ROOT}/embeddings`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ model: "text-embedding-3-large", input: "hello", dimensions: 2 }),
    })
    assert.equal(oaiRes.status, 200)
    const oaiBody = await oaiRes.json()
    assert.deepEqual(oaiBody.data[0].embedding, [0.1, 0.2])

    // 4. Vertex AI Gemini embedding (array input + dimensions)
    const gemEmbRes = await loaded.fetch(`${AI_ROOT}/embeddings`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ model: "gemini-embedding-2", input: ["a", "b"], dimensions: 2 }),
    })
    assert.equal(gemEmbRes.status, 200)
    const gemEmbBody = await gemEmbRes.json()
    assert.equal(gemEmbBody.object, "list")
    assert.equal(gemEmbBody.model, "gemini-embedding-2")
    assert.deepEqual(gemEmbBody.data[0].embedding, [0.25, -0.5])
    assert.deepEqual(gemEmbBody.data[1].embedding, [0.75, 0.125])
    assert.equal(gemEmbBody.usage.prompt_tokens, 6)

    // 5. Vertex AI Gemini embedding with base64 encoding_format
    const b64Res = await loaded.fetch(`${AI_ROOT}/embeddings`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ model: "gemini-embedding-2", input: "a", encoding_format: "base64" }),
    })
    assert.equal(b64Res.status, 200)
    const b64Body = await b64Res.json()
    const rawBuf = Buffer.from(b64Body.data[0].embedding, "base64")
    const floats = new Float32Array(rawBuf.buffer, rawBuf.byteOffset, rawBuf.byteLength / 4)
    assert.deepEqual([...floats], [0.25, -0.5])

    // 6. Protocol mismatch refused with 400
    const badRes = await loaded.fetch(`${AI_ROOT}/responses`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ model: "gemini-4-neon", input: "hi" }),
    })
    assert.equal(badRes.status, 400)
  } finally {
    globalThis.fetch = origFetch
    await fs.rm(dir, { recursive: true, force: true })
  }
})
