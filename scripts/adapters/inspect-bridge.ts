import { createHash } from "node:crypto";
import type { StreamFn } from "@earendil-works/pi-agent-core";
import {
	createAssistantMessageEventStream,
	fauxToolCall,
	type Api,
	type AssistantMessage,
	type Context,
	type Message,
	type Model,
	type SimpleStreamOptions,
	type ThinkingContent,
	type Tool,
	type ToolCall,
	type Usage,
} from "@earendil-works/pi-ai";

export type ParsedUsage = { available: boolean; value: Usage };

export type InspectBridgeConfig = {
	baseUrl: string;
	apiKey: string;
	model: string;
	maxTokens: number | null;
	temperature: number;
	seed: number;
	enableThinking: boolean;
	contextPreflight?: (model: Model<Api>, context: Context) => void;
};

export function emptyUsage(): Usage {
	return {
		input: 0,
		output: 0,
		cacheRead: 0,
		cacheWrite: 0,
		totalTokens: 0,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
	};
}

function numberOrUndefined(value: unknown): number | undefined {
	return typeof value === "number" && Number.isSafeInteger(value) && value >= 0 ? value : undefined;
}

export function parseUsage(raw: unknown): ParsedUsage {
	if (!raw || typeof raw !== "object") return { available: false, value: emptyUsage() };
	const payload = raw as Record<string, unknown>;
	const input = numberOrUndefined(payload.input ?? payload.prompt_tokens ?? payload.input_tokens);
	const output = numberOrUndefined(payload.output ?? payload.completion_tokens ?? payload.output_tokens);
	const promptDetails = payload.prompt_tokens_details;
	const promptDetailsCacheRead =
		promptDetails && typeof promptDetails === "object"
			? (promptDetails as Record<string, unknown>).cached_tokens
			: undefined;
	const cacheRead =
		numberOrUndefined(
			payload.cacheRead ??
				payload.cache_read_tokens ??
				payload.cache_read ??
				payload.cache_read_input_tokens ??
				promptDetailsCacheRead,
		) ?? 0;
	const cacheWrite =
		numberOrUndefined(
			payload.cacheWrite ?? payload.cache_write_tokens ?? payload.cache_write ?? payload.cache_creation_input_tokens,
		) ?? 0;
	if (input === undefined || output === undefined) return { available: false, value: emptyUsage() };
	const hasExplicitTotal = Object.hasOwn(payload, "total_tokens") || Object.hasOwn(payload, "totalTokens");
	const explicitTotal = hasExplicitTotal
		? numberOrUndefined(Object.hasOwn(payload, "total_tokens") ? payload.total_tokens : payload.totalTokens)
		: undefined;
	if (hasExplicitTotal && explicitTotal === undefined) return { available: false, value: emptyUsage() };
	const componentTotal = input + output;
	if (!Number.isSafeInteger(componentTotal) || (explicitTotal !== undefined && explicitTotal < componentTotal)) {
		return { available: false, value: emptyUsage() };
	}
	// Some bridges expose prompt_tokens after cache discounting while total_tokens
	// still reflects the full logical request. Restore that logical input from
	// the total; adding cache or reasoning fields would double count it.
	const logicalInput = explicitTotal === undefined ? input : explicitTotal - output;
	return {
		available: true,
		value: {
			...emptyUsage(),
			input: logicalInput,
			output,
			cacheRead,
			cacheWrite,
			totalTokens: logicalInput + output,
		},
	};
}

export function unavailableUsage(): Usage & { usageAvailable: false } {
	return { ...emptyUsage(), usageAvailable: false };
}

export function availableUsage(value: Usage): Usage & { usageAvailable: true } {
	return { ...value, usageAvailable: true };
}

export function stripModelNoise(text: string): string {
	return text
		.trim()
		.replace(/^(?:(?:<think>[\s\S]*?<\/think>|<<content-internal>[\s\S]*?<\/content-internal>>)\s*)+/, "")
		.trim();
}

export function parseAdaptedJson(text: string): unknown {
	try {
		return JSON.parse(text);
	} catch {
		// Only adapt text outside JSON. Literal thinking tags inside an ID or
		// shell argument belong to the model's payload and must remain intact.
		return JSON.parse(stripModelNoise(text));
	}
}

export function parsePseudoToolCall(text: string): ToolCall | undefined {
	try {
		const value = parseAdaptedJson(text);
		if (!value || typeof value !== "object" || Array.isArray(value)) return undefined;
		const parsed = value as Record<string, unknown>;
		if (
			(parsed.name === "read" || parsed.name === "bash") &&
			parsed.arguments &&
			typeof parsed.arguments === "object"
		) {
			return fauxToolCall(parsed.name, parsed.arguments as Record<string, unknown>);
		}
	} catch {
		return undefined;
	}
	return undefined;
}

function resolveSchemaType(paramSchema: unknown): string | undefined {
	if (!paramSchema || typeof paramSchema !== "object" || Array.isArray(paramSchema)) return undefined;
	const schema = paramSchema as Record<string, unknown>;
	if (typeof schema.type === "string") return schema.type.trim().toLowerCase();
	if (Array.isArray(schema.anyOf)) {
		for (const variant of schema.anyOf) {
			if (variant && typeof variant === "object" && !Array.isArray(variant)) {
				const variantType = (variant as Record<string, unknown>).type;
				if (typeof variantType === "string" && variantType.trim().toLowerCase() !== "null") {
					return variantType.trim().toLowerCase();
				}
			}
		}
	}
	return undefined;
}

function convertXmlParamValue(rawValue: string, paramSchema: unknown): unknown {
	if (rawValue.toLowerCase() === "null") return null;
	const paramType = resolveSchemaType(paramSchema);
	if (!paramType) return rawValue;
	const trimmed = rawValue.trim();
	if (paramType === "integer") {
		return /^-?\d+$/.test(trimmed) ? Number.parseInt(trimmed, 10) : rawValue;
	}
	if (paramType === "number") {
		if (trimmed !== "") {
			const parsed = Number(trimmed);
			if (Number.isFinite(parsed)) return parsed;
		}
		return rawValue;
	}
	if (paramType === "boolean") {
		const lowered = trimmed.toLowerCase();
		if (lowered === "true") return true;
		if (lowered === "false") return false;
		return rawValue;
	}
	if (paramType === "object" || paramType === "array") {
		try {
			return JSON.parse(rawValue);
		} catch {
			return rawValue;
		}
	}
	return rawValue;
}

function buildAllowedToolSchemas(tools?: readonly Tool[]): Map<string, Record<string, unknown>> {
	const allowed = new Map<string, Record<string, unknown>>();
	if (tools === undefined) {
		allowed.set("read", {});
		allowed.set("bash", {});
		return allowed;
	}
	for (const tool of tools) {
		const params = tool.parameters as unknown;
		const props =
			params && typeof params === "object" && !Array.isArray(params) && "properties" in params
				? (params as { properties?: unknown }).properties
				: undefined;
		allowed.set(
			tool.name,
			props && typeof props === "object" && !Array.isArray(props) ? (props as Record<string, unknown>) : {},
		);
	}
	return allowed;
}

export function parseXmlToolCalls(
	text: string,
	tools?: readonly Tool[],
): { toolCalls: ToolCall[]; remainingText: string } {
	if (!text.includes("<tool_call>")) {
		return { toolCalls: [], remainingText: text };
	}
	const allowedTools = buildAllowedToolSchemas(tools);
	const toolCallBlockRegex = /<tool_call>([\s\S]*?)<\/tool_call>/g;
	const functionRegex = /<function=([^>\s]+)>([\s\S]*?)<\/function>/g;
	const parameterRegex = /<parameter=([^>\s]+)>([\s\S]*?)<\/parameter>/g;
	const toolCalls: ToolCall[] = [];
	const parts: string[] = [];
	let lastIndex = 0;

	for (const blockMatch of text.matchAll(toolCallBlockRegex)) {
		const blockStart = blockMatch.index ?? 0;
		const blockFull = blockMatch[0];
		const blockBody = blockMatch[1];
		const blockCalls: ToolCall[] = [];

		for (const fnMatch of blockBody.matchAll(functionRegex)) {
			const functionName = fnMatch[1];
			const paramProps = allowedTools.get(functionName);
			if (!paramProps) continue;
			const fnBody = fnMatch[2];
			const args: Record<string, unknown> = {};
			for (const paramMatch of fnBody.matchAll(parameterRegex)) {
				const paramName = paramMatch[1];
				let paramValue = paramMatch[2];
				if (paramValue.startsWith("\r\n")) paramValue = paramValue.slice(2);
				else if (paramValue.startsWith("\n")) paramValue = paramValue.slice(1);
				if (paramValue.endsWith("\r\n")) paramValue = paramValue.slice(0, -2);
				else if (paramValue.endsWith("\n")) paramValue = paramValue.slice(0, -1);
				args[paramName] = convertXmlParamValue(paramValue, paramProps[paramName]);
			}
			const index = toolCalls.length + blockCalls.length;
			const id = `tool_xml_${createHash("sha1").update(JSON.stringify([index, functionName, args])).digest("hex").slice(0, 12)}`;
			blockCalls.push(fauxToolCall(functionName, args, { id }));
		}

		if (blockCalls.length > 0) {
			parts.push(text.slice(lastIndex, blockStart));
			lastIndex = blockStart + blockFull.length;
			toolCalls.push(...blockCalls);
		}
	}

	if (toolCalls.length === 0) {
		return { toolCalls: [], remainingText: text };
	}
	parts.push(text.slice(lastIndex));
	return { toolCalls, remainingText: parts.join("") };
}

function textOf(content: Message["content"] | AssistantMessage["content"]): string {
	if (typeof content === "string") return content;
	return content
		.map((part) => {
			if (part.type === "text") return part.text;
			if (part.type === "toolCall") return `[toolCall:${part.name}]`;
			return "";
		})
		.filter(Boolean)
		.join("\n");
}

export function toOpenAIMessages(context: Context): Record<string, unknown>[] {
	const messages: Record<string, unknown>[] = [];
	if (context.systemPrompt) messages.push({ role: "system", content: context.systemPrompt });
	for (const message of context.messages) {
		if (message.role === "user") {
			messages.push({ role: "user", content: textOf(message.content) });
		} else if (message.role === "assistant") {
			const text = textOf(message.content).replace(/\[toolCall:[^\]]+\]/g, "").trim();
			const thinking = message.content
				.filter((part): part is ThinkingContent => part.type === "thinking")
				.map((part) => part.thinking)
				.filter(Boolean)
				.join("\n");
			const toolCalls = message.content
				.filter((part): part is ToolCall => part.type === "toolCall")
				.map((part) => ({
					id: part.id,
					type: "function",
					function: { name: part.name, arguments: JSON.stringify(part.arguments ?? {}) },
				}));
			messages.push({
				role: "assistant",
				content: text || null,
				...(thinking ? { reasoning_content: thinking } : {}),
				...(toolCalls.length ? { tool_calls: toolCalls } : {}),
			});
		} else if (message.role === "toolResult") {
			messages.push({
				role: "tool",
				tool_call_id: message.toolCallId,
				name: message.toolName,
				content: textOf(message.content),
			});
		}
	}
	return messages;
}

export function toOpenAITools(tools: readonly Tool[] | undefined): Record<string, unknown>[] {
	return (tools ?? []).map((tool) => ({
		type: "function",
		function: {
			name: tool.name,
			description: tool.description,
			parameters: tool.parameters,
		},
	}));
}

type BridgePayload = {
	usage?: unknown;
	choices?: Array<{
		finish_reason?: string;
		message?: {
			content?: unknown;
			reasoning_content?: unknown;
			reasoning?: unknown;
			tool_calls?: Array<{ id?: string; function?: { name?: string; arguments?: string } }>;
		};
	}>;
};

function isContextOverflowPayload(
	rawContent: unknown,
	responseUsage: ParsedUsage,
	finishReason: string | undefined,
	hasToolCalls: boolean,
): boolean {
	if (hasToolCalls || typeof rawContent !== "string") return false;
	const trimmed = rawContent.trim();
	if (!trimmed) return false;
	const zeroOrMissingUsage = !responseUsage.available || responseUsage.value.totalTokens === 0;
	if (!zeroOrMissingUsage) return false;
	const lowered = trimmed.toLowerCase();
	const hasOverflowPhrase =
		(lowered.includes("you passed") && lowered.includes("input tokens")) ||
		(lowered.includes("context") &&
			(lowered.includes("maximum context length") ||
				lowered.includes("context_length_exceeded") ||
				lowered.includes("overflow")));
	if (!hasOverflowPhrase) return false;
	try {
		const parsed = JSON.parse(trimmed) as Record<string, unknown>;
		if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
			const err =
				parsed.error && typeof parsed.error === "object"
					? (parsed.error as Record<string, unknown>)
					: parsed;
			if (parsed.object === "error" || err.code === 400 || err.type === "BadRequestError") {
				return true;
			}
		}
	} catch {
		// Fall through to finishReason-gated raw overflow text detection.
	}
	return finishReason === "length" || finishReason === "max_tokens" || finishReason === "model_length";
}

export function createBridgeStreamFn(config: InspectBridgeConfig): StreamFn {
	return async (model, context, options?: SimpleStreamOptions) => {
		const stream = createAssistantMessageEventStream();
		queueMicrotask(async () => {
			try {
				config.contextPreflight?.(model, context);
				const baseUrl = config.baseUrl.replace(/\/+$/, "");
				const readOnly = context.tools?.length === 1 && context.tools[0].name === "read";
				const toolsDisabled = options?.toolChoice === "none";
				const request = {
					model: config.model,
					messages: toOpenAIMessages(context),
					tools: toolsDisabled ? [] : toOpenAITools(context.tools),
					tool_choice: toolsDisabled
						? "none"
						: readOnly ? { type: "function", function: { name: "read" } } : "auto",
					...(config.maxTokens === null ? {} : { max_tokens: config.maxTokens }),
					temperature: config.temperature,
					seed: config.seed,
					chat_template_kwargs: { enable_thinking: config.enableThinking },
				};
				const response = await fetch(`${baseUrl}/chat/completions`, {
					method: "POST",
					headers: {
						"content-type": "application/json",
						authorization: `Bearer ${config.apiKey}`,
					},
					body: JSON.stringify(request),
					signal: options?.signal,
				});
				const payload = await response.json() as BridgePayload;
				if (!response.ok) throw new Error(JSON.stringify(payload));
				const choice = payload.choices?.[0];
				const output = choice?.message ?? {};
				const responseUsage = parseUsage(payload.usage);
				if (isContextOverflowPayload(output.content, responseUsage, choice?.finish_reason, Boolean(output.tool_calls?.length))) {
					const overflowMessage: AssistantMessage = {
						role: "assistant",
						content: [{ type: "text", text: "" }],
						api: model.api,
						provider: model.provider,
						model: model.id,
						usage: unavailableUsage(),
						stopReason: "error",
						errorMessage: String(output.content),
						timestamp: Date.now(),
					};
					stream.push({ type: "error", reason: "error", error: overflowMessage });
					stream.end(overflowMessage);
					return;
				}
				const content: AssistantMessage["content"] = [];
				const rawReasoning =
					typeof output.reasoning_content === "string"
						? output.reasoning_content
						: typeof output.reasoning === "string"
							? output.reasoning
							: "";
				if (rawReasoning) {
					content.push({ type: "thinking", thinking: rawReasoning });
				}
				if (typeof output.content === "string" && output.content) {
					content.push({ type: "text", text: output.content });
				}
				// A backend that ignores tool_choice must not execute a late tool call.
				// Preserve the response and its usage as an invalid final for repair.
				if (toolsDisabled && output.tool_calls?.length) {
					content.splice(0, content.length, { type: "text", text: JSON.stringify({ blocked_tool_calls: output.tool_calls }) });
				}
				for (const toolCall of toolsDisabled ? [] : output.tool_calls ?? []) {
					if (!toolCall.function?.name) throw new Error("backend returned a tool call without a name");
					const rawArgs = toolCall.function.arguments ?? "{}";
					let parsedArgs: Record<string, unknown> = {};
					try {
						parsedArgs = JSON.parse(rawArgs) as Record<string, unknown>;
					} catch {
						parsedArgs = { raw_arguments: rawArgs };
					}
					content.push({
						type: "toolCall",
						id: toolCall.id ?? `tool_${createHash("sha1").update(JSON.stringify(toolCall)).digest("hex").slice(0, 12)}`,
						name: toolCall.function.name,
						arguments: parsedArgs,
					});
				}
				const isLengthTruncated =
					choice?.finish_reason === "length" ||
					choice?.finish_reason === "max_tokens" ||
					choice?.finish_reason === "model_length";
				const textIndex = content.findIndex((part) => part.type === "text");
				const pseudoToolCall =
					!toolsDisabled &&
					!isLengthTruncated &&
					!output.tool_calls?.length &&
					textIndex >= 0 &&
					content.filter((part) => part.type === "text").length === 1
						? parsePseudoToolCall((content[textIndex] as { type: "text"; text: string }).text)
						: undefined;
				if (pseudoToolCall) content.splice(textIndex, 1, pseudoToolCall);
				if (
					!toolsDisabled &&
					!isLengthTruncated &&
					!output.tool_calls?.length &&
					!content.some((part) => part.type === "toolCall")
				) {
					if (textIndex >= 0) {
						const textPart = content[textIndex] as { type: "text"; text: string };
						if (textPart.text.includes("<tool_call>")) {
							const { toolCalls: xmlCalls, remainingText } = parseXmlToolCalls(textPart.text, context.tools);
							if (xmlCalls.length > 0) {
								if (remainingText.trim()) {
									content.splice(textIndex, 1, { type: "text", text: remainingText.trim() });
								} else {
									content.splice(textIndex, 1);
								}
								content.push(...xmlCalls);
							}
						}
					}
					const hasVisibleText = content.some((part) => part.type === "text" && part.text.trim().length > 0);
					if (!content.some((part) => part.type === "toolCall") && !hasVisibleText && rawReasoning.includes("<tool_call>")) {
						const { toolCalls: xmlCalls, remainingText } = parseXmlToolCalls(rawReasoning, context.tools);
						if (xmlCalls.length > 0) {
							for (let idx = content.length - 1; idx >= 0; idx--) {
								const part = content[idx];
								if (part.type === "text") {
									content.splice(idx, 1);
								} else if (part.type === "thinking") {
									if (remainingText.trim()) {
										content.splice(idx, 1, { type: "thinking", thinking: remainingText.trim() });
									} else {
										content.splice(idx, 1);
									}
								}
							}
							content.push(...xmlCalls);
						}
					}
				}
				const stopReason: AssistantMessage["stopReason"] =
					isLengthTruncated
					? "length"
					: content.some((part) => part.type === "toolCall") ? "toolUse" : "stop";
				const message: AssistantMessage = {
					role: "assistant",
					content,
					api: model.api,
					provider: model.provider,
					model: model.id,
					usage: responseUsage.available ? availableUsage(responseUsage.value) : unavailableUsage(),
					stopReason,
					rawStopReason: choice?.finish_reason,
					timestamp: Date.now(),
				};
				stream.push({ type: "done", reason: stopReason, message });
				stream.end(message);
			} catch (error) {
				const message: AssistantMessage = {
					role: "assistant",
					content: [{ type: "text", text: "" }],
					api: model.api,
					provider: model.provider,
					model: model.id,
					usage: unavailableUsage(),
					stopReason: "error",
					errorMessage: error instanceof Error ? error.message : String(error),
					timestamp: Date.now(),
				};
				stream.push({ type: "error", reason: "error", error: message });
				stream.end(message);
			}
		});
		return stream;
	};
}
