import assert from "node:assert/strict";
import test from "node:test";
import { Type } from "typebox";
import type { Context, Model, Tool } from "@earendil-works/pi-ai";
import { createBridgeStreamFn, parseXmlToolCalls } from "./inspect-bridge.ts";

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

test("bridge classifies vLLM 400-over-length context overflow payload as error instead of truncation", async () => {
	const overflowJson = JSON.stringify({
		object: "error",
		message: "You passed 65537 input tokens and requested 0 output tokens. However, the model's context length is 65536 tokens.",
		type: "BadRequestError",
		param: null,
		code: 400,
	});
	const mock = createMockFetch([
		{
			body: {
				usage: { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 },
				choices: [{ finish_reason: "length", message: { content: overflowJson } }],
			},
		},
	]);
	try {
		const stream = await createBridgeStreamFn(config)(model, { messages: [] });
		const message = await stream.result();
		assert.equal(message.stopReason, "error");
		assert.match(message.errorMessage ?? "", /You passed 65537 input tokens/);
		assert.equal((message.usage as typeof message.usage & { usageAvailable?: boolean }).usageAvailable, false);
	} finally {
		mock.restore();
	}
});

test("bridge round-trips interleaved reasoning_content across multi-turn tool calls", async () => {
	const mock = createMockFetch([
		{
			body: {
				usage: { prompt_tokens: 100, completion_tokens: 20, total_tokens: 120 },
				choices: [
					{
						finish_reason: "tool_calls",
						message: {
							content: "",
							reasoning_content: "think step 1",
							tool_calls: [{ id: "c1", function: { name: "read", arguments: '{"path":"doc.md"}' } }],
						},
					},
				],
			},
		},
		{
			body: {
				usage: { prompt_tokens: 200, completion_tokens: 15, total_tokens: 215 },
				choices: [{ finish_reason: "stop", message: { content: '{"ranked_doc_ids":["doc"]}', reasoning_content: "think step 2" } }],
			},
		},
	]);
	try {
		const stream1 = await createBridgeStreamFn(config)(model, toolContext);
		const msg1 = await stream1.result();
		assert.equal(msg1.stopReason, "toolUse");
		assert.deepEqual(msg1.content[0], { type: "thinking", thinking: "think step 1" });
		assert.equal(msg1.content[1]?.type, "toolCall");

		const stream2 = await createBridgeStreamFn(config)(model, {
			...toolContext,
			messages: [
				...toolContext.messages,
				msg1,
				{
					role: "toolResult",
					toolCallId: "c1",
					toolName: "read",
					content: [{ type: "text", text: "doc body" }],
					isError: false,
					timestamp: Date.now(),
				},
			],
		});
		const msg2 = await stream2.result();
		assert.equal(msg2.stopReason, "stop");
		assert.deepEqual(msg2.content[0], { type: "thinking", thinking: "think step 2" });
		const sentMessages = mock.requests[1].messages as Array<Record<string, unknown>>;
		const assistantTurn = sentMessages.find((m) => m.role === "assistant");
		assert.equal(assistantTurn?.reasoning_content, "think step 1");
		assert.equal(assistantTurn?.content, null);
	} finally {
		mock.restore();
	}
});

const numericReadTool: Tool = {
	name: "read",
	description: "Read a document",
	parameters: Type.Object({
		path: Type.String(),
		offset: Type.Optional(Type.Integer()),
		limit: Type.Optional(Type.Integer()),
	}),
};

const numericToolContext: Context = {
	systemPrompt: "Use the tools, then return JSON.",
	messages: [{ role: "user", content: "Find the answer.", timestamp: 0 }],
	tools: [numericReadTool, bashTool],
};

test("bridge recovers parallel XML tool calls from reasoning_content when content is whitespace-only", async () => {
	const reasoning = [
		"I should inspect these two candidate documents.",
		"<tool_call>",
		"<function=read>",
		"<parameter=path>",
		"/workspace/corpus/d000001.md",
		"</parameter>",
		"<parameter=offset>",
		"0",
		"</parameter>",
		"<parameter=limit>",
		"5000",
		"</parameter>",
		"</function>",
		"</tool_call>",
		"<tool_call>",
		"<function=read>",
		"<parameter=path>",
		"/workspace/corpus/d000002.md",
		"</parameter>",
		"</function>",
		"</tool_call>",
	].join("\n");
	const mock = createMockFetch([
		{
			body: {
				usage: { prompt_tokens: 100, completion_tokens: 50, total_tokens: 150 },
				choices: [{ finish_reason: "stop", message: { content: "\n", reasoning_content: reasoning } }],
			},
		},
	]);
	try {
		const stream = await createBridgeStreamFn(config)(model, numericToolContext);
		const msg = await stream.result();
		assert.equal(msg.stopReason, "toolUse");
		assert.equal(msg.content.filter((p) => p.type === "text").length, 0);
		assert.deepEqual(msg.content[0], {
			type: "thinking",
			thinking: "I should inspect these two candidate documents.",
		});
		const calls = msg.content.filter((p) => p.type === "toolCall");
		assert.equal(calls.length, 2);
		assert.equal(calls[0]?.name, "read");
		assert.deepEqual(calls[0]?.arguments, {
			path: "/workspace/corpus/d000001.md",
			offset: 0,
			limit: 5000,
		});
		assert.equal(calls[1]?.name, "read");
		assert.deepEqual(calls[1]?.arguments, { path: "/workspace/corpus/d000002.md" });
	} finally {
		mock.restore();
	}
});

test("bridge does not recover XML tool calls from reasoning_content when content has non-whitespace text", async () => {
	const reasoning =
		'Thinking first.\n<tool_call>\n<function=read>\n<parameter=path>\n/workspace/corpus/d000001.md\n</parameter>\n</function>\n</tool_call>';
	const mock = createMockFetch([
		{
			body: {
				usage: { prompt_tokens: 100, completion_tokens: 20, total_tokens: 120 },
				choices: [
					{
						finish_reason: "stop",
						message: { content: '{"ranked_doc_ids":["d000001"]}', reasoning_content: reasoning },
					},
				],
			},
		},
	]);
	try {
		const stream = await createBridgeStreamFn(config)(model, numericToolContext);
		const msg = await stream.result();
		assert.equal(msg.stopReason, "stop");
		assert.equal(msg.content.filter((p) => p.type === "toolCall").length, 0);
		assert.deepEqual(msg.content[0], { type: "thinking", thinking: reasoning });
		assert.deepEqual(msg.content[1], { type: "text", text: '{"ranked_doc_ids":["d000001"]}' });
	} finally {
		mock.restore();
	}
});

test("bridge never recovers XML tool calls when toolChoice is none or finish_reason is length", async () => {
	const xmlText =
		'<tool_call>\n<function=read>\n<parameter=path>\n/workspace/corpus/d000001.md\n</parameter>\n</function>\n</tool_call>';
	const mock = createMockFetch([
		{ body: { usage: { prompt_tokens: 50, completion_tokens: 10, total_tokens: 60 }, choices: [{ finish_reason: "stop", message: { content: xmlText } }] } },
		{ body: { usage: { prompt_tokens: 50, completion_tokens: 10, total_tokens: 60 }, choices: [{ finish_reason: "stop", message: { content: "\n", reasoning_content: xmlText } }] } },
		{ body: { usage: { prompt_tokens: 50, completion_tokens: 10, total_tokens: 60 }, choices: [{ finish_reason: "length", message: { content: "\n", reasoning_content: xmlText } }] } },
	]);
	try {
		const m1 = await (await createBridgeStreamFn(config)(model, numericToolContext, { toolChoice: "none" })).result();
		assert.equal(m1.stopReason, "stop");
		assert.equal(m1.content.filter((p) => p.type === "toolCall").length, 0);

		const m2 = await (await createBridgeStreamFn(config)(model, numericToolContext, { toolChoice: "none" })).result();
		assert.equal(m2.stopReason, "stop");
		assert.equal(m2.content.filter((p) => p.type === "toolCall").length, 0);

		const m3 = await (await createBridgeStreamFn(config)(model, numericToolContext)).result();
		assert.equal(m3.stopReason, "length");
		assert.equal(m3.content.filter((p) => p.type === "toolCall").length, 0);
	} finally {
		mock.restore();
	}
});

test("bridge recovers XML bash tool calls from content fallback and preserves unknown params/rejects unknown tools", async () => {
	const unknownParsed = parseXmlToolCalls(
		'<tool_call>\n<function=unknown_tool>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=read>\n<parameter=file_path>\n/workspace/corpus/d000001.md\n</parameter>\n</function>\n</tool_call>',
		numericToolContext.tools,
	);
	assert.equal(unknownParsed.toolCalls.length, 1);
	assert.equal(unknownParsed.toolCalls[0]?.name, "read");
	assert.deepEqual(unknownParsed.toolCalls[0]?.arguments, { file_path: "/workspace/corpus/d000001.md" });

	const contentXml =
		'<tool_call>\n<function=bash>\n<parameter=command>\ngrep -rn "foo" /workspace/corpus/ 2>/dev/null | head -n 5\n</parameter>\n<parameter=timeout_seconds>\n15\n</parameter>\n</function>\n</tool_call>';
	const bashWithTimeout: Tool = {
		name: "bash",
		description: "Run bash",
		parameters: Type.Object({ command: Type.String(), timeout_seconds: Type.Optional(Type.Number()) }),
	};
	const mock = createMockFetch([
		{ body: { usage: { prompt_tokens: 50, completion_tokens: 20, total_tokens: 70 }, choices: [{ finish_reason: "stop", message: { content: contentXml } }] } },
	]);
	try {
		const msg = await (
			await createBridgeStreamFn(config)(model, { ...numericToolContext, tools: [numericReadTool, bashWithTimeout] })
		).result();
		assert.equal(msg.stopReason, "toolUse");
		const calls = msg.content.filter((p) => p.type === "toolCall");
		assert.equal(calls.length, 1);
		assert.equal(calls[0]?.name, "bash");
		assert.deepEqual(calls[0]?.arguments, {
			command: 'grep -rn "foo" /workspace/corpus/ 2>/dev/null | head -n 5',
			timeout_seconds: 15,
		});
	} finally {
		mock.restore();
	}
});
