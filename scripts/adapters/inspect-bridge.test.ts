import assert from "node:assert/strict";
import test from "node:test";
import { Type } from "typebox";
import type { Context, Model, Tool } from "@earendil-works/pi-ai";
import { createBridgeStreamFn } from "./inspect-bridge.ts";

type MockReply = { body: Record<string, unknown>; status?: number };

function asRecord(value: unknown): Record<string, unknown> {
	assert.ok(value && typeof value === "object" && !Array.isArray(value));
	return value as Record<string, unknown>;
}

function createMockFetch(replies: readonly MockReply[]) {
	const requests: Record<string, unknown>[] = [];
	const originalFetch = globalThis.fetch;
	let replyIndex = 0;
	globalThis.fetch = async (_input, init) => {
		if (typeof init?.body !== "string") throw new Error("bridge test expected a JSON request body");
		const body: unknown = JSON.parse(init.body);
		requests.push(asRecord(body));
		const reply = replies[replyIndex++];
		if (!reply) throw new Error("bridge test ran out of mock responses");
		return new Response(JSON.stringify(reply.body), {
			status: reply.status ?? 200,
			headers: { "content-type": "application/json" },
		});
	};
	return { requests, restore: () => { globalThis.fetch = originalFetch; } };
}

const model: Model<"openai-completions"> = {
	id: "gemma-test",
	name: "Gemma test",
	api: "openai-completions",
	provider: "inspect-bridge",
	baseUrl: "http://inspect.invalid/v1",
	reasoning: false,
	input: ["text"],
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	contextWindow: 65536,
	maxTokens: 1024,
};

const config = {
	baseUrl: model.baseUrl,
	apiKey: "test-key",
	model: model.id,
	maxTokens: null,
	temperature: 0,
	seed: 0,
	enableThinking: false,
};

const readTool: Tool = {
	name: "read",
	description: "Read an exact document range",
	parameters: Type.Object({ path: Type.String() }),
};

const bashTool: Tool = {
	name: "bash",
	description: "Run a bounded search",
	parameters: Type.Object({ command: Type.String() }),
};

const toolContext: Context = {
	systemPrompt: "Use the tools, then return JSON.",
	messages: [{ role: "user", content: "Find the answer.", timestamp: 0 }],
	tools: [readTool, bashTool],
};

function response(content: unknown, finishReason: string, toolCalls?: unknown[]): Record<string, unknown> {
	return {
		choices: [{ message: { content, ...(toolCalls ? { tool_calls: toolCalls } : {}) }, finish_reason: finishReason }],
		usage: { prompt_tokens: 10, completion_tokens: 2, total_tokens: 12 },
	};
}

test("bridge maps all Inspect length aliases and preserves normal stop reasons", async () => {
	const aliases = ["length", "max_tokens", "model_length"];
	const mock = createMockFetch([
		...aliases.map((alias) => ({ body: response("truncated", alias) })),
		{ body: response(null, "tool_calls", [{ id: "call_read", function: { name: "read", arguments: '{"path":"doc.md"}' } }]) },
		{ body: response("complete", "stop") },
	]);
	try {
		for (const alias of aliases) {
			const stream = await createBridgeStreamFn(config)(model, { messages: [] });
			const message = await stream.result();
			assert.equal(message.stopReason, "length");
			assert.equal(message.rawStopReason, alias);
		}

		const toolStream = await createBridgeStreamFn(config)(model, { messages: [] });
		const toolMessage = await toolStream.result();
		assert.equal(toolMessage.stopReason, "toolUse");
		assert.equal(toolMessage.rawStopReason, "tool_calls");
		assert.deepEqual(toolMessage.content, [{ type: "toolCall", id: "call_read", name: "read", arguments: { path: "doc.md" } }]);

		const stopStream = await createBridgeStreamFn(config)(model, { messages: [] });
		const stopMessage = await stopStream.result();
		assert.equal(stopMessage.stopReason, "stop");
		assert.equal(stopMessage.rawStopReason, "stop");
	} finally {
		mock.restore();
	}
});

test("bridge encodes HTTP failures as error messages", async () => {
	const mock = createMockFetch([{ status: 503, body: { error: { message: "backend unavailable" } } }]);
	try {
		const stream = await createBridgeStreamFn(config)(model, { messages: [] });
		const message = await stream.result();
		assert.equal(message.stopReason, "error");
		assert.match(message.errorMessage ?? "", /backend unavailable/);
	} finally {
		mock.restore();
	}
});

test("bridge hides schemas for disabled tools and preserves normal request parameters", async () => {
	const mock = createMockFetch([
		{ body: response("ignored", "stop", [{ id: "late", function: { name: "read", arguments: '{"path":"doc.md"}' } }]) },
		{ body: response("complete", "stop") },
	]);
	try {
		const disabledStream = await createBridgeStreamFn(config)(model, toolContext, { toolChoice: "none" });
		const disabledMessage = await disabledStream.result();
		assert.equal(disabledMessage.stopReason, "stop");
		assert.equal(disabledMessage.content.find((part) => part.type === "toolCall"), undefined);
		assert.match(disabledMessage.content[0]?.type === "text" ? disabledMessage.content[0].text : "", /blocked_tool_calls/);

		const disabledRequest = mock.requests[0];
		assert.deepEqual(disabledRequest.tools, []);
		assert.equal(disabledRequest.tool_choice, "none");
		assert.equal(disabledRequest.temperature, 0);
		assert.equal(disabledRequest.seed, 0);
		assert.deepEqual(disabledRequest.chat_template_kwargs, { enable_thinking: false });

		const normalStream = await createBridgeStreamFn(config)(model, toolContext);
		const normalMessage = await normalStream.result();
		assert.equal(normalMessage.stopReason, "stop");
		const normalRequest = mock.requests[1];
		assert.equal(normalRequest.tool_choice, "auto");
		assert.ok(Array.isArray(normalRequest.tools));
		const normalTools = normalRequest.tools as unknown[];
		assert.equal(normalTools.length, 2);
		assert.equal(asRecord(asRecord(normalTools[0]).function).name, "read");
		assert.equal(asRecord(asRecord(normalTools[1]).function).name, "bash");
	} finally {
		mock.restore();
	}
});
