#!/usr/bin/env node
import { createHash } from "node:crypto";
import { spawn } from "node:child_process";
import { constants as fsConstants, existsSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { access, lstat, mkdir, mkdtemp, readFile, readdir, realpath, rm, stat } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, dirname, join, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { Agent, type AgentEvent, type AgentTool, type AgentToolResult, type StreamFn } from "@earendil-works/pi-agent-core";
import {
	createAssistantMessageEventStream,
	fauxAssistantMessage,
	fauxToolCall,
	type Api,
	type AssistantMessage,
	type Context,
	type Message,
	type Model,
	type ToolCall,
} from "@earendil-works/pi-ai";
import { Unsafe } from "typebox";
import { Value } from "typebox/value";
import type { TSchema } from "typebox";
import {
	availableUsage,
	createBridgeStreamFn,
	emptyUsage,
	parseUsage,
	stripModelNoise,
	unavailableUsage,
} from "./adapters/inspect-bridge.ts";
export { createBridgeStreamFn, parseUsage } from "./adapters/inspect-bridge.ts";
import { parseRuntimeJson, type FrozenRuntimeDescriptor, validateRuntimeDescriptor } from "./dci-runtime.ts";
import { createTokenCounter } from "./adapters/token-count.ts";
import { forecastTokenBudget, V2_FINAL_ISSUES } from "./adapters/budget.ts";

type CanonicalToolDefinition = {
	name: string;
	description: string;
	input_schema: TSchema;
	result_max_bytes: number;
};

type BudgetControlPolicy = {
	version: string;
	reserve_tokens: number;
	dynamic_reserve?: boolean;
	tokenizer_reserve?: boolean;
	forecast_bytes_per_token?: number;
	forecast_request_safety_tokens?: number;
	repeat_threshold: number;
	max_search_turns_without_read: number;
	max_search_turns?: number;
	max_tool_invocations?: number;
	max_final_repair_turns?: number;
	max_agent_steps?: number;
	max_required_read_turns: number;
	initial_prompt: string;
	loop_prompt: string;
	read_prompt: string;
	resume_prompt: string;
	final_prompt: string;
	final_repair_prompt: string;
};

type GuardrailsPolicy = {
	version: "neutral-guardrails-v1";
	status_footer: boolean;
	soft_repeat_threshold: number;
	hard_repeat_threshold: number;
	ping_pong_soft_cycles: number;
	ping_pong_hard_cycles: number;
	context_finalize_ratio: number;
	max_turns: number;
	graceful_finalization: boolean;
};

type ExecutionPolicy = {
	mode: "unbudgeted";
	max_trajectory_tokens: number;
	sample_timeout_seconds: number;
	guardrails?: GuardrailsPolicy;
};

type CandidatePoolPolicy = {
	schema_version: string;
	profile: string;
	tier: string;
	capacity: number;
	max_total_model_tokens: number | null;
	reserve_tokens?: number;
	context_window: number;
	max_model_output_tokens: number | null;
	max_final_output_tokens: number | null;
	sample_timeout_seconds: number | null;
	max_search_turns?: number;
	max_tool_invocations?: number;
	max_final_repair_turns?: number;
	max_agent_steps?: number | null;
	tool_result_max_bytes?: number;
	execution_policy?: ExecutionPolicy;
	id_policy: Record<string, unknown>;
	retriever: Record<string, unknown>;
};

type CanonicalContract = {
	evaluation_track?: "document" | "code";
	benchmark_contract_version: string;
	protocol_profile?: string;
	candidate_pool?: CandidatePoolPolicy;
	budget_control?: BudgetControlPolicy;
	execution_policy?: ExecutionPolicy;
	search_policy?: { version: string; ripgrep_config: string; prompt: string };
	context_policy?: { max_total_model_tokens?: number | null; context_window?: number; [key: string]: unknown };
	pi_final_result_version: string;
	trajectory_schema_version: string;
	top_k: number;
	max_agent_steps: number | null;
	max_final_repair_turns: number;
	sample_timeout_seconds: number | null;
	tool_result_max_bytes: number;
	max_scratch_bytes: number;
	max_total_model_tokens: number | null;
	max_final_output_tokens: number | null;
	max_model_output_tokens: number | null;
	generation_config: { temperature: number; max_tokens: number | null; seed: number; enable_thinking: boolean };
	max_corpus_document_bytes: number;
	tool_allowlist: string[];
	tool_definitions: CanonicalToolDefinition[];
	failure_kinds: string[];
	final_answer_schema: Record<string, unknown>;
	termination_condition?: Record<string, unknown>;
	system_prompt: string;
	query_prompt_template: string;
	task_instruction_template: string;
	repair_prompt_template: string;
	graceful_final_prompt_template?: string;
	document_id_policy?: Record<string, unknown>;
	tool_output_policy?: Record<string, unknown>;
};

type DocumentPoolConfig = {
	schema_version: string;
	scope: string;
	id_policy: Record<string, unknown>;
	retriever: Record<string, unknown>;
	prompt_policy: Record<string, string>;
	profiles: Record<string, { tier: string }>;
	tiers: Record<string, Record<string, unknown>>;
	execution_policy?: ExecutionPolicy;
};

function positiveDocumentPoolInt(value: unknown, field: string): number {
	if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 1) {
		throw new Error(`Document pool ${field} must be a positive integer`);
	}
	return value;
}

function requiredDocumentPoolString(value: unknown, field: string): string {
	if (typeof value !== "string" || !value) throw new Error(`Document pool ${field} must be a non-empty string`);
	return value;
}

function rewriteDocumentIdPrompt(prompt: string, example: string): string {
	const source = "l%27exemple.md";
	const marker = "has original ID report.md.";
	let rewritten = prompt;
	let start = 0;
	while (true) {
		const sourceIndex = rewritten.indexOf(source, start);
		if (sourceIndex < 0) break;
		const markerIndex = rewritten.indexOf(marker, sourceIndex);
		if (markerIndex < 0) throw new Error("Legacy ID prompt example is incomplete");
		const end = markerIndex + marker.length;
		rewritten = `${rewritten.slice(0, sourceIndex)}${example}.${rewritten.slice(end)}`;
		start = sourceIndex + example.length + 1;
	}
	for (const [old, replacement] of [
		["original document IDs", "document IDs"],
		["original document ID", "document ID"],
		["original document ids", "document ids"],
		["original document id", "document id"],
		["original corpus IDs", "corpus document IDs"],
		["original corpus ID", "corpus document ID"],
		["original IDs", "document IDs"],
		["original ID", "document ID"],
		["original doc_id", "doc_id"],
	] as const) {
		rewritten = rewritten.replaceAll(old, replacement);
	}
	return rewritten;
}

function resolveDocumentPool(profileName: string, tierReference: string): {
	candidatePool: CandidatePoolPolicy;
	budgetControl?: Pick<BudgetControlPolicy, "reserve_tokens" | "initial_prompt" | "final_prompt" | "final_repair_prompt">;
	idPromptExample: string;
	repairPromptTemplate?: string;
	gracefulFinalPromptTemplate?: string;
} {
	const isV2 = profileName === "lite" || profileName === "full" || profileName.startsWith("document-pool-v2-") ||
		tierReference === "lite" || tierReference === "full" || tierReference.startsWith("document-pool-v2-");
	const configPath = join(dirname(CONTRACT_PATH), isV2 ? "document_pools_v2.json" : "document_pools.json");
	const config = JSON.parse(readFileSync(configPath, "utf8")) as DocumentPoolConfig;
	if (config.schema_version !== (isV2 ? "document-pool-v2" : "document-pool-v1") || config.scope !== "dataset-neutral") {
		throw new Error("Unsupported document pool configuration");
	}
	const profile = config.profiles[profileName];
	const referenceTier = tierReference.startsWith("document-pool-v2-") ? tierReference.slice("document-pool-v2-".length) : tierReference;
	if (!profile || (tierReference !== profileName && profile.tier !== referenceTier)) {
		throw new Error(`Document pool profile ${profileName} does not resolve to ${tierReference}`);
	}
	const tier = config.tiers[profile.tier];
	if (!tier) throw new Error(`Missing document pool tier: ${profile.tier}`);
	const unbudgeted = isV2 && config.execution_policy?.mode === "unbudgeted";
	const capacity = positiveDocumentPoolInt(tier.capacity, `${profile.tier}.capacity`);
	let maxTotal: number | null;
	if (unbudgeted) {
		if (tier.max_total_model_tokens !== null) throw new Error("Unbudgeted document pools must not declare a cumulative token limit");
		maxTotal = null;
	} else {
		maxTotal = positiveDocumentPoolInt(tier.max_total_model_tokens, `${profile.tier}.max_total_model_tokens`);
	}
	const rawTokenBudget = process.env.DCI_DOCUMENT_TOKEN_BUDGET;
	if (isV2) {
		if (unbudgeted) {
			if (rawTokenBudget !== undefined) throw new Error("DCI_DOCUMENT_TOKEN_BUDGET was removed for unbudgeted document evaluation");
		} else {
			if (rawTokenBudget !== undefined && !["32000", "64000", "96000"].includes(rawTokenBudget)) {
				throw new Error("DCI_DOCUMENT_TOKEN_BUDGET must be one of 32000, 64000, or 96000");
			}
			maxTotal = rawTokenBudget === undefined ? maxTotal : Number(rawTokenBudget);
		}
	} else if (rawTokenBudget !== undefined) {
		throw new Error("DCI_DOCUMENT_TOKEN_BUDGET is only valid for document-pool-v2 profiles");
	}
	const reserveRaw = tier.reserve_tokens;
	let reserve: number | undefined;
	if (unbudgeted) {
		if (reserveRaw !== undefined) throw new Error("Unbudgeted document pools must not declare reserve_tokens");
	} else if (isV2) {
		if (typeof reserveRaw !== "number" || !Number.isSafeInteger(reserveRaw) || reserveRaw < 0) {
			throw new Error(`Document pool ${profile.tier} reserve must be a non-negative integer`);
		}
		reserve = reserveRaw;
	} else {
		reserve = positiveDocumentPoolInt(reserveRaw, `${profile.tier}.reserve_tokens`);
	}
	const contextWindow = positiveDocumentPoolInt(tier.context_window, `${profile.tier}.context_window`);
	const maxModelOutput = unbudgeted && tier.max_model_output_tokens === null ? null :
		positiveDocumentPoolInt(tier.max_model_output_tokens, `${profile.tier}.max_model_output_tokens`);
	const maxFinalOutput = unbudgeted && tier.max_final_output_tokens === null ? null :
		positiveDocumentPoolInt(tier.max_final_output_tokens, `${profile.tier}.max_final_output_tokens`);
	const timeout = tier.sample_timeout_seconds === null
		? null
		: positiveDocumentPoolInt(tier.sample_timeout_seconds, `${profile.tier}.sample_timeout_seconds`);
	const expectedTimeout = unbudgeted ? config.execution_policy?.sample_timeout_seconds : isV2 ? null : 600;
	if (contextWindow !== 65536 || (!unbudgeted && (maxModelOutput !== 1024 || maxFinalOutput !== 1024)) || timeout !== expectedTimeout) {
		throw new Error("Document pool limits changed outside the candidate-pool budget contract");
	}
	const maxSearchTurns = isV2 && !unbudgeted ? positiveDocumentPoolInt(tier.max_search_turns, `${profile.tier}.max_search_turns`) : undefined;
	const maxToolInvocations = isV2 && !unbudgeted ? positiveDocumentPoolInt(tier.max_tool_invocations, `${profile.tier}.max_tool_invocations`) : undefined;
	const maxFinalRepairTurns = isV2 ? positiveDocumentPoolInt(tier.max_final_repair_turns, `${profile.tier}.max_final_repair_turns`) : undefined;
	const maxAgentSteps = isV2
		? unbudgeted && tier.max_agent_steps === null ? null : positiveDocumentPoolInt(tier.max_agent_steps, `${profile.tier}.max_agent_steps`)
		: undefined;
	const toolResultMaxBytes = isV2 ? positiveDocumentPoolInt(tier.tool_result_max_bytes, `${profile.tier}.tool_result_max_bytes`) : undefined;
	if (isV2 && !unbudgeted && (maxSearchTurns !== 12 || maxToolInvocations !== 24 || maxFinalRepairTurns !== 1 || maxAgentSteps !== 14 || toolResultMaxBytes !== 8192)) {
		throw new Error("Document pool v2 controls changed outside the candidate-pool budget contract");
	}
	if (reserve !== undefined && maxTotal !== null && reserve > maxTotal) throw new Error(`Document pool ${profile.tier} reserve exceeds total budget`);
	const idPolicy = config.id_policy;
	if (idPolicy.version !== "short-document-id-v1") {
		throw new Error("Document pool id_policy must declare short document aliases");
	}
	const idPromptExample = requiredDocumentPoolString(idPolicy.filename_to_id_example, "id_policy.filename_to_id_example");
	if (idPromptExample !== "d000001.md -> d000001") throw new Error("Document pool short ID example is invalid");
	const promptPolicy = config.prompt_policy;
	const finalRepairPrompt = requiredDocumentPoolString(promptPolicy.final_repair_prompt, "prompt_policy.final_repair_prompt");
	let finalGracefulPrompt: string | undefined;
	let budgetControl: Pick<BudgetControlPolicy, "reserve_tokens" | "initial_prompt" | "final_prompt" | "final_repair_prompt"> | undefined;
	if (unbudgeted) {
		if (!finalRepairPrompt.includes(idPromptExample)) throw new Error("Document pool repair prompt does not match the short ID policy");
		finalGracefulPrompt = requiredDocumentPoolString(promptPolicy.final_graceful_prompt, "prompt_policy.final_graceful_prompt");
		if (!finalGracefulPrompt.includes(idPromptExample)) throw new Error("Document pool graceful final prompt does not match the short ID policy");
		const guardrails = config.execution_policy?.guardrails as Record<string, unknown> | undefined;
		if (!guardrails || typeof guardrails !== "object" || guardrails.version !== "neutral-guardrails-v1") {
			throw new Error("Document pool execution_policy.guardrails must declare version neutral-guardrails-v1");
		}
		if (typeof guardrails.status_footer !== "boolean" || typeof guardrails.graceful_finalization !== "boolean") {
			throw new Error("Document pool guardrails booleans are invalid");
		}
		const softRepeat = positiveDocumentPoolInt(guardrails.soft_repeat_threshold, "guardrails.soft_repeat_threshold");
		const hardRepeat = positiveDocumentPoolInt(guardrails.hard_repeat_threshold, "guardrails.hard_repeat_threshold");
		const pingSoft = positiveDocumentPoolInt(guardrails.ping_pong_soft_cycles, "guardrails.ping_pong_soft_cycles");
		const pingHard = positiveDocumentPoolInt(guardrails.ping_pong_hard_cycles, "guardrails.ping_pong_hard_cycles");
		positiveDocumentPoolInt(guardrails.max_turns, "guardrails.max_turns");
		if (hardRepeat <= softRepeat || pingHard <= pingSoft) {
			throw new Error("Document pool guardrails hard thresholds must exceed soft thresholds");
		}
		const ratio = guardrails.context_finalize_ratio;
		if (typeof ratio !== "number" || !Number.isFinite(ratio) || ratio < 0.5 || ratio > 1.0) {
			throw new Error("Document pool guardrails.context_finalize_ratio must be in [0.5, 1.0]");
		}
	} else {
		const initialTemplate = requiredDocumentPoolString(promptPolicy.initial_prompt_template, "prompt_policy.initial_prompt_template");
		const finalPrompt = requiredDocumentPoolString(promptPolicy.final_prompt, "prompt_policy.final_prompt");
		if (!initialTemplate.includes("{max_total_model_tokens}") || !finalPrompt.includes(idPromptExample) || !finalRepairPrompt.includes(idPromptExample)) {
			throw new Error("Document pool prompts do not match the short ID and budget policy");
		}
		budgetControl = {
			reserve_tokens: reserve!,
			initial_prompt: initialTemplate.replace("{max_total_model_tokens}", String(maxTotal)),
			final_prompt: finalPrompt,
			final_repair_prompt: finalRepairPrompt,
		};
	}
	const resolvedProfile = isV2 ? `document-pool-v2-${profile.tier}` : profileName;
	return {
		candidatePool: {
			schema_version: config.schema_version,
			profile: resolvedProfile,
			tier: profile.tier,
			capacity,
			max_total_model_tokens: maxTotal,
			...(reserve !== undefined ? { reserve_tokens: reserve } : {}),
			context_window: contextWindow,
			max_model_output_tokens: maxModelOutput,
			max_final_output_tokens: maxFinalOutput,
			sample_timeout_seconds: timeout,
			...(isV2 ? {
				...(maxSearchTurns !== undefined ? { max_search_turns: maxSearchTurns } : {}),
				...(maxToolInvocations !== undefined ? { max_tool_invocations: maxToolInvocations } : {}),
				max_final_repair_turns: maxFinalRepairTurns,
				max_agent_steps: maxAgentSteps,
				tool_result_max_bytes: toolResultMaxBytes,
			} : {}),
			...(unbudgeted ? { execution_policy: config.execution_policy } : {}),
			id_policy: config.id_policy,
			retriever: config.retriever,
		},
		...(budgetControl ? { budgetControl } : {}),
		idPromptExample,
		...(unbudgeted ? { repairPromptTemplate: finalRepairPrompt, gracefulFinalPromptTemplate: finalGracefulPrompt } : {}),
	};
}

const CONTRACT_PATH = resolve(dirname(fileURLToPath(import.meta.url)), "../../dci_bench/protocol/contract.json");
const EVALUATION_TRACK = process.env.DCI_EVALUATION_TRACK ?? "document";
if (EVALUATION_TRACK !== "document" && EVALUATION_TRACK !== "code") throw new Error("Unknown DCI_EVALUATION_TRACK");
const codeContractPath = process.env.DCI_CODE_RUNTIME_CONTRACT;
if (EVALUATION_TRACK === "code" && !codeContractPath) throw new Error("Code evaluation requires DCI_CODE_RUNTIME_CONTRACT");
export const DEFAULT_CONTRACT = JSON.parse(readFileSync(EVALUATION_TRACK === "code" ? codeContractPath! : CONTRACT_PATH, "utf8")) as CanonicalContract;
if (EVALUATION_TRACK === "code" && (DEFAULT_CONTRACT.evaluation_track !== "code" || DEFAULT_CONTRACT.budget_control)) {
	throw new Error("Code runtime contract must declare evaluation_track=code and must not copy document budget_control");
}
const PROTOCOL_PROFILE = EVALUATION_TRACK === "code" ? "code-v1" : process.env.DCI_PROTOCOL_PROFILE ?? "v3";
if (process.env.DCI_DOCUMENT_TOKEN_BUDGET !== undefined &&
	(PROTOCOL_PROFILE === "v3" || (PROTOCOL_PROFILE !== "lite" && PROTOCOL_PROFILE !== "full" && !PROTOCOL_PROFILE.startsWith("document-pool-v2-")))) {
	throw new Error("DCI_DOCUMENT_TOKEN_BUDGET is only valid for document-pool-v2 profiles");
}
if (EVALUATION_TRACK === "document" && PROTOCOL_PROFILE !== "v3") {
	const profiles = JSON.parse(readFileSync(join(dirname(CONTRACT_PATH), "pilot_profiles.json"), "utf8")) as Record<
		string,
		{ benchmark_contract_version?: string; generation_config?: Partial<CanonicalContract["generation_config"]>; budget_control?: string;
			budget_control_overrides?: Partial<BudgetControlPolicy>; policy?: BudgetControlPolicy;
			search_policy?: string | CanonicalContract["search_policy"]; candidate_pool?: string }
	>;
	const profile = profiles[PROTOCOL_PROFILE];
	if (!profile || PROTOCOL_PROFILE.startsWith("_")) throw new Error(`Unknown DCI_PROTOCOL_PROFILE: ${PROTOCOL_PROFILE}`);
	DEFAULT_CONTRACT.benchmark_contract_version = profile.benchmark_contract_version ?? "dci-mvp-v3.3-pilot";
	DEFAULT_CONTRACT.protocol_profile = PROTOCOL_PROFILE;
	Object.assign(DEFAULT_CONTRACT.generation_config, profile.generation_config ?? {});
	if (profile.budget_control) {
		const policy = profiles[profile.budget_control].policy;
		if (!policy) throw new Error(`Missing budget policy: ${profile.budget_control}`);
		DEFAULT_CONTRACT.budget_control = { ...policy, ...profile.budget_control_overrides };
	}
	if (typeof profile.search_policy === "string") {
		const policy = profiles[profile.search_policy].search_policy;
		if (!policy || typeof policy === "string") throw new Error(`Missing search policy: ${profile.search_policy}`);
		DEFAULT_CONTRACT.search_policy = { ...policy };
		if (readFileSync(join(dirname(CONTRACT_PATH), "stable-rg.conf"), "utf8") !== policy.ripgrep_config) {
			throw new Error("stable-rg.conf does not match the protocol search policy");
		}
	}
	if (profile.candidate_pool) {
		const resolved = resolveDocumentPool(PROTOCOL_PROFILE, profile.candidate_pool);
		if (!DEFAULT_CONTRACT.context_policy) throw new Error("Candidate-pool profiles require context_policy");
		const unbudgeted = resolved.candidatePool.execution_policy?.mode === "unbudgeted";
		if (!unbudgeted && !DEFAULT_CONTRACT.budget_control) throw new Error("Candidate-pool profiles require budget_control");
		DEFAULT_CONTRACT.candidate_pool = resolved.candidatePool;
		DEFAULT_CONTRACT.max_total_model_tokens = resolved.candidatePool.max_total_model_tokens;
		DEFAULT_CONTRACT.context_policy.context_window = resolved.candidatePool.context_window;
		if (unbudgeted) {
			delete DEFAULT_CONTRACT.budget_control;
			DEFAULT_CONTRACT.execution_policy = resolved.candidatePool.execution_policy;
			delete DEFAULT_CONTRACT.context_policy.max_total_model_tokens;
			delete DEFAULT_CONTRACT.context_policy.cumulative_limit_semantics;
			DEFAULT_CONTRACT.context_policy.trajectory_token_method = "final_request_input_plus_output";
			DEFAULT_CONTRACT.context_policy.usage_accounting = "provider usage is reporting and billing only; replayed history is not a trajectory budget";
			DEFAULT_CONTRACT.termination_condition = {
				success: "first valid final JSON containing existing corpus IDs after a nonempty read receipt",
				failure: "trajectory safety limit, sample timeout, context overflow, tool or model failure, or invalid final after one repair; no forced finalization",
			};
			DEFAULT_CONTRACT.repair_prompt_template = resolved.repairPromptTemplate!;
			DEFAULT_CONTRACT.graceful_final_prompt_template = resolved.gracefulFinalPromptTemplate!;
		} else {
			DEFAULT_CONTRACT.context_policy.max_total_model_tokens = resolved.candidatePool.max_total_model_tokens;
			Object.assign(DEFAULT_CONTRACT.budget_control!, resolved.budgetControl!);
		}
		if (resolved.candidatePool.schema_version === "document-pool-v2") {
			DEFAULT_CONTRACT.max_agent_steps = resolved.candidatePool.max_agent_steps!;
			DEFAULT_CONTRACT.max_final_repair_turns = resolved.candidatePool.max_final_repair_turns!;
			DEFAULT_CONTRACT.sample_timeout_seconds = resolved.candidatePool.sample_timeout_seconds;
			DEFAULT_CONTRACT.tool_result_max_bytes = resolved.candidatePool.tool_result_max_bytes!;
			DEFAULT_CONTRACT.max_model_output_tokens = resolved.candidatePool.max_model_output_tokens;
			DEFAULT_CONTRACT.max_final_output_tokens = resolved.candidatePool.max_final_output_tokens;
			DEFAULT_CONTRACT.generation_config.max_tokens = resolved.candidatePool.max_model_output_tokens;
			if (DEFAULT_CONTRACT.context_policy) {
				DEFAULT_CONTRACT.context_policy.max_model_output_tokens = resolved.candidatePool.max_model_output_tokens;
				DEFAULT_CONTRACT.context_policy.max_final_output_tokens = resolved.candidatePool.max_final_output_tokens;
			}
			if (!unbudgeted) Object.assign(DEFAULT_CONTRACT.budget_control!, {
				max_search_turns: resolved.candidatePool.max_search_turns,
				max_tool_invocations: resolved.candidatePool.max_tool_invocations,
				max_final_repair_turns: resolved.candidatePool.max_final_repair_turns,
				max_agent_steps: resolved.candidatePool.max_agent_steps,
			});
			if (DEFAULT_CONTRACT.tool_output_policy) {
				DEFAULT_CONTRACT.tool_output_policy.max_bytes_including_status_and_marker = resolved.candidatePool.tool_result_max_bytes;
			}
			for (const tool of DEFAULT_CONTRACT.tool_definitions) {
				tool.result_max_bytes = resolved.candidatePool.tool_result_max_bytes!;
				tool.description = tool.description.replaceAll("20000 UTF-8 bytes", `${resolved.candidatePool.tool_result_max_bytes} UTF-8 bytes`);
			}
		}
		for (const key of ["system_prompt", "query_prompt_template", "repair_prompt_template", "graceful_final_prompt_template"] as const) {
			if (DEFAULT_CONTRACT[key] !== undefined) {
				DEFAULT_CONTRACT[key] = rewriteDocumentIdPrompt(DEFAULT_CONTRACT[key]!, resolved.idPromptExample);
			}
		}
		for (const tool of DEFAULT_CONTRACT.tool_definitions) {
			tool.description = rewriteDocumentIdPrompt(tool.description, resolved.idPromptExample);
		}
		if (!unbudgeted) for (const key of ["initial_prompt", "loop_prompt", "read_prompt", "resume_prompt", "final_prompt", "final_repair_prompt"] as const) {
			DEFAULT_CONTRACT.budget_control![key] = rewriteDocumentIdPrompt(
				DEFAULT_CONTRACT.budget_control![key], resolved.idPromptExample,
			);
		}
		if (DEFAULT_CONTRACT.document_id_policy) {
			for (const [key, value] of Object.entries(DEFAULT_CONTRACT.document_id_policy)) {
				if (typeof value === "string") DEFAULT_CONTRACT.document_id_policy[key] = rewriteDocumentIdPrompt(value, resolved.idPromptExample);
			}
		}
	}
}
const EXECUTION_POLICY = DEFAULT_CONTRACT.execution_policy;
const IS_UNBUDGETED = EXECUTION_POLICY?.mode === "unbudgeted";
export const CONTRACT_SHA256 = createHash("sha256").update(JSON.stringify(sortJsonKeys(DEFAULT_CONTRACT))).digest("hex");
if (process.env.DCI_PROTOCOL_CONTRACT_SHA256 && process.env.DCI_PROTOCOL_CONTRACT_SHA256 !== CONTRACT_SHA256) {
	throw new Error("Python/Pi protocol contract hash mismatch");
}
const PROCESS_STARTED_AT = Date.now();

function monotonicNow(): bigint {
	return process.hrtime.bigint();
}

function elapsedSeconds(start: bigint): number {
	return Math.max(0, Number(monotonicNow() - start) / 1_000_000_000);
}

type Args = {
	codeFiles?: string;
	preflightOnly: boolean;
	queryFile: string;
	taskInstructionFile?: string;
	workspace: string;
	output: string;
	trace?: string;
	modelProvider: "bridge" | "mock";
	mockScript?: string;
	openaiBaseUrl: string;
	openaiApiKey: string;
	model: string;
	maxAgentSteps: number | null;
	contextWindow: number;
	timeoutSeconds: number | null;
	deadlineAtMs?: number;
	runtime?: FrozenRuntimeDescriptor;
};

type MockStep =
	| { type: "tool_call"; name: string; arguments: Record<string, unknown>; id?: string; usage?: MockUsage }
	| { type: "tool_calls"; calls: Array<{ name: string; arguments: Record<string, unknown>; id?: string }>; usage?: MockUsage }
	| { type: "final"; text: string; usage?: MockUsage; stopReason?: "stop" | "length" };

type MockUsage = {
	input?: number;
	output?: number;
	cacheRead?: number;
	cacheWrite?: number;
	cache_read?: number;
	cache_write?: number;
	input_tokens?: number;
	output_tokens?: number;
	prompt_tokens?: number;
	completion_tokens?: number;
	total_tokens?: number;
	totalTokens?: number;
};

type UsageSummary = {
	available: boolean;
	input_tokens: number | null;
	output_tokens: number | null;
	cache_read_tokens: number | null;
	cache_write_tokens: number | null;
	total_tokens: number | null;
	total_model_tokens: number | null;
	turns: number;
	observed_turns?: number;
	observed_input_tokens?: number;
	observed_output_tokens?: number;
	observed_total_tokens?: number;
};

type FailureKind = CanonicalContract["failure_kinds"][number];

type StructuredFailure = { kind: Exclude<FailureKind, "none">; message: string } | null;

function sortJsonKeys(value: unknown): unknown {
	if (Array.isArray(value)) return value.map(sortJsonKeys);
	if (value !== null && typeof value === "object") {
		const record = value as Record<string, unknown>;
		return Object.fromEntries(Object.keys(record).sort().map((key) => [key, sortJsonKeys(record[key])]));
	}
	return value;
}

function prettyJson(value: unknown): string {
	return `${JSON.stringify(sortJsonKeys(value), null, 2)}\n`;
}

function makeFailure(kind: Exclude<FailureKind, "none">, message: string): StructuredFailure {
	if (!DEFAULT_CONTRACT.failure_kinds.includes(kind)) {
		throw new Error(`Canonical contract does not allow failure kind ${kind}`);
	}
	return { kind, message };
}

function readMessageUsage(message: AssistantMessage): ReturnType<typeof parseUsage> {
	const messageWithMarker = message as AssistantMessage & { usageAvailable?: unknown };
	const usageWithMarker = message.usage as AssistantMessage["usage"] & { usageAvailable?: unknown };
	if (
		messageWithMarker.usageAvailable === false ||
		usageWithMarker.usageAvailable === false ||
		message.stopReason === "error" ||
		message.stopReason === "aborted"
	) {
		return { available: false, value: emptyUsage() };
	}
	const parsed = parseUsage(message.usage);
	return { available: parsed.available, value: parsed.value };
}

type TrajectoryMeasurement = {
	trajectory_tokens: number | null;
	trajectory_input_tokens: number | null;
	trajectory_output_tokens: number | null;
	trajectory_token_method: "final_request_input_plus_output" | null;
	trajectory_measurement_available: boolean;
};

function trajectoryMeasurement(messages: readonly Message[]): TrajectoryMeasurement {
	const last = messages.at(-1);
	if (!last || last.role !== "assistant") {
		return {
			trajectory_tokens: null,
			trajectory_input_tokens: null,
			trajectory_output_tokens: null,
			trajectory_token_method: null,
			trajectory_measurement_available: false,
		};
	}
	const usage = readMessageUsage(last);
	if (!usage.available) {
		return {
			trajectory_tokens: null,
			trajectory_input_tokens: null,
			trajectory_output_tokens: null,
			trajectory_token_method: null,
			trajectory_measurement_available: false,
		};
	}
	return {
		trajectory_tokens: usage.value.input + usage.value.output,
		trajectory_input_tokens: usage.value.input,
		trajectory_output_tokens: usage.value.output,
		trajectory_token_method: "final_request_input_plus_output",
		trajectory_measurement_available: true,
	};
}

function usageSummary(messages: readonly Message[], totalModelTokens: number): UsageSummary {
	const assistantMessages = messages.filter((message): message is AssistantMessage => message.role === "assistant");
	const usages = assistantMessages.map(readMessageUsage);
	const available = usages.every((item) => item.available);
	const input = available ? usages.reduce((sum, item) => sum + item.value.input, 0) : null;
	const output = available ? usages.reduce((sum, item) => sum + item.value.output, 0) : null;
	const cacheRead = available ? usages.reduce((sum, item) => sum + item.value.cacheRead, 0) : null;
	const cacheWrite = available ? usages.reduce((sum, item) => sum + item.value.cacheWrite, 0) : null;
	const total = available ? usages.reduce((sum, item) => sum + item.value.totalTokens, 0) : null;
	if (available) {
		return {
			available,
			input_tokens: input,
			output_tokens: output,
			cache_read_tokens: cacheRead,
			cache_write_tokens: cacheWrite,
			total_tokens: total,
			total_model_tokens: totalModelTokens,
			turns: assistantMessages.length,
		};
	}
	const observedUsages = usages.filter((item) => item.available);
	const observedInput = observedUsages.reduce((sum, item) => sum + item.value.input, 0);
	const observedOutput = observedUsages.reduce((sum, item) => sum + item.value.output, 0);
	const observedTotal = observedUsages.reduce((sum, item) => sum + item.value.totalTokens, 0);
	return {
		available,
		input_tokens: input,
		output_tokens: output,
		cache_read_tokens: cacheRead,
		cache_write_tokens: cacheWrite,
		total_tokens: total,
		total_model_tokens: null,
		turns: assistantMessages.length,
		observed_turns: observedUsages.length,
		observed_input_tokens: observedInput,
		observed_output_tokens: observedOutput,
		observed_total_tokens: observedTotal,
	};
}

function usageByTurn(messages: readonly Message[]): Array<Record<string, number | boolean | null>> {
	let turn = 0;
	return messages.flatMap((message) => {
		if (message.role !== "assistant") return [];
		turn++;
		const current = readMessageUsage(message);
		return [
			{
				turn,
				available: current.available,
				input_tokens: current.available ? current.value.input : null,
				output_tokens: current.available ? current.value.output : null,
				total_tokens: current.available ? current.value.totalTokens : null,
			},
		];
	});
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

export function parseTimeoutSeconds(
	value: string | true | undefined,
	fallback: number | null,
	allowUnlimited: boolean,
): number | null {
	const timeoutValue = value ?? (fallback === null ? "none" : String(fallback));
	const timeoutText = typeof timeoutValue === "string" ? timeoutValue.trim().toLowerCase() : "";
	if (timeoutText === "none" || timeoutText === "null") {
		if (!allowUnlimited) throw new Error("--timeout-seconds must be positive");
		return null;
	}
	const timeoutSeconds = typeof timeoutValue === "string" ? Number(timeoutValue) : NaN;
	if (timeoutSeconds !== null && (!Number.isFinite(timeoutSeconds) || timeoutSeconds <= 0)) {
		throw new Error(`--timeout-seconds must be positive${allowUnlimited ? " or none" : ""}`);
	}
	return timeoutSeconds;
}

function parseArgs(argv: string[]): Args {
	const values = new Map<string, string | true>();
	for (let index = 0; index < argv.length; index++) {
		const arg = argv[index];
		if (!arg.startsWith("--")) throw new Error(`Unexpected positional argument: ${arg}`);
		const key = arg.slice(2);
		const next = argv[index + 1];
		if (!next || next.startsWith("--")) {
			values.set(key, true);
		} else {
			values.set(key, next);
			index++;
		}
	}
	const required = (key: string): string => {
		const value = values.get(key);
		if (typeof value !== "string" || !value) throw new Error(`Missing --${key}`);
		return value;
	};
	const positiveInt = (key: string, fallback: number): number => {
		const value = values.get(key);
		if (value === undefined) return fallback;
		if (typeof value !== "string") throw new Error(`--${key} requires an integer value`);
		const parsed = Number.parseInt(value, 10);
		if (!Number.isSafeInteger(parsed) || parsed < 1) throw new Error(`--${key} must be a positive integer`);
		return parsed;
	};
	const runtimeOptionKeys = [...values.keys()].filter((key) => key === "runtime" || (key.startsWith("runtime-") && key !== "runtime-json"));
	if (runtimeOptionKeys.length > 0) {
		throw new Error(`Unsupported runtime option ${runtimeOptionKeys[0]}; use --runtime-json '<JSON>'`);
	}
	const runtimeJson = values.get("runtime-json");
	if (runtimeJson !== undefined && typeof runtimeJson !== "string") throw new Error("--runtime-json requires a JSON value");
	if (EVALUATION_TRACK === "code" && runtimeJson !== undefined) {
		throw new Error("Frozen RootFS runtime is supported only for document evaluation; omit --runtime-json for Code Track");
	}
	const preflightOnly = values.has("preflight-only");
	if (EVALUATION_TRACK !== "code" && values.has("code-files")) throw new Error("--code-files requires code evaluation");
	const timeoutSeconds = parseTimeoutSeconds(
		values.get("timeout-seconds"),
		EXECUTION_POLICY?.sample_timeout_seconds ?? DEFAULT_CONTRACT.sample_timeout_seconds,
		DEFAULT_CONTRACT.candidate_pool?.sample_timeout_seconds === null,
	);
	if (EXECUTION_POLICY && timeoutSeconds !== null && timeoutSeconds > EXECUTION_POLICY.sample_timeout_seconds) {
		throw new Error(`--timeout-seconds cannot exceed the contract limit ${EXECUTION_POLICY.sample_timeout_seconds}`);
	}
	const trajectoryLimitValue = values.get("max-trajectory-tokens");
	if (trajectoryLimitValue !== undefined) {
		if (!EXECUTION_POLICY) throw new Error("--max-trajectory-tokens requires an unbudgeted document contract");
		if (typeof trajectoryLimitValue !== "string") throw new Error("--max-trajectory-tokens requires a positive integer");
		const trajectoryLimit = Number(trajectoryLimitValue);
		if (!Number.isSafeInteger(trajectoryLimit) || trajectoryLimit < 1) {
			throw new Error("--max-trajectory-tokens must be a positive integer");
		}
		if (trajectoryLimit !== EXECUTION_POLICY.max_trajectory_tokens) {
			throw new Error(`--max-trajectory-tokens must match the contract value ${EXECUTION_POLICY.max_trajectory_tokens}`);
		}
	}
	const deadlineValue = values.get("deadline-at-ms");
	const deadlineAtMs = deadlineValue === undefined ? undefined : typeof deadlineValue === "string" ? Number(deadlineValue) : NaN;
	if (deadlineAtMs !== undefined && (!Number.isFinite(deadlineAtMs) || deadlineAtMs <= 0)) {
		throw new Error("--deadline-at-ms must be a positive epoch timestamp");
	}
	const defaultContextWindow = DEFAULT_CONTRACT.candidate_pool?.context_window ?? DEFAULT_CONTRACT.context_policy?.context_window ??
		(typeof DEFAULT_CONTRACT.max_total_model_tokens === "number" ? DEFAULT_CONTRACT.max_total_model_tokens : 65536);
	const maxAgentStepsValue = values.get("max-agent-steps");
	let maxAgentSteps: number | null;
	if (maxAgentStepsValue === undefined) {
		maxAgentSteps = DEFAULT_CONTRACT.max_agent_steps;
	} else if (typeof maxAgentStepsValue === "string" && (maxAgentStepsValue === "none" || maxAgentStepsValue === "null") &&
		DEFAULT_CONTRACT.max_agent_steps === null) {
		maxAgentSteps = null;
	} else {
		if (typeof maxAgentStepsValue !== "string") throw new Error("--max-agent-steps requires an integer value");
		const parsed = Number.parseInt(maxAgentStepsValue, 10);
		if (!Number.isSafeInteger(parsed) || parsed < 1) throw new Error("--max-agent-steps must be a positive integer or none");
		maxAgentSteps = parsed;
	}
	return {
		codeFiles: EVALUATION_TRACK === "code" ? required("code-files") : undefined,
		preflightOnly,
		queryFile: preflightOnly ? "" : required("query-file"),
		taskInstructionFile:
			typeof values.get("task-instruction-file") === "string" ? String(values.get("task-instruction-file")) : undefined,
		workspace: required("workspace"),
		output: preflightOnly ? "" : required("output"),
		trace: typeof values.get("trace") === "string" ? String(values.get("trace")) : undefined,
		modelProvider: values.get("mock-script") ? "mock" : "bridge",
		mockScript: typeof values.get("mock-script") === "string" ? String(values.get("mock-script")) : undefined,
		openaiBaseUrl: String(values.get("openai-base-url") ?? process.env.OPENAI_BASE_URL ?? "http://localhost:13131/v1"),
		openaiApiKey: String(values.get("openai-api-key") ?? process.env.OPENAI_API_KEY ?? "inspect"),
		model: String(values.get("model") ?? "inspect"),
		maxAgentSteps,
		contextWindow: positiveInt("context-window", defaultContextWindow),
		timeoutSeconds,
		deadlineAtMs,
		runtime: runtimeJson === undefined ? undefined : parseRuntimeJson(runtimeJson),
	};
}

function toolDefinition(name: string): CanonicalToolDefinition {
	const definition = DEFAULT_CONTRACT.tool_definitions.find((item) => item.name === name);
	if (!definition) throw new Error(`Canonical contract is missing the ${name} tool definition`);
	return definition;
}

type ReadToolArguments = { path: string; offset?: number; limit?: number };
type BashToolArguments = { command: string; timeout_seconds?: number };

const readDefinition = toolDefinition("read");
const bashDefinition = toolDefinition("bash");
const readSchema = Unsafe<ReadToolArguments>(readDefinition.input_schema);
const bashSchema = Unsafe<BashToolArguments>(bashDefinition.input_schema);

export function utf8Prefix(text: string, maxBytes: number): string {
	const bytes = Buffer.from(text, "utf8");
	if (bytes.length <= maxBytes) return text;
	let end = Math.max(0, maxBytes);
	while (end > 0 && (bytes[end] & 0xc0) === 0x80) end--;
	return bytes.subarray(0, end).toString("utf8");
}

export function truncate(text: string, maxBytes = DEFAULT_CONTRACT.tool_result_max_bytes): string {
	if (Buffer.byteLength(text, "utf8") <= maxBytes) return text;
	const marker = "\n[truncated]";
	return utf8Prefix(text, Math.max(0, maxBytes - Buffer.byteLength(marker))) + marker;
}

export type RepeatLoopStatus =
	| { kind: "none"; streak: 0; cycles: 0; soft: false; hard: false }
	| { kind: "1-cycle"; streak: number; cycles: 0; soft: boolean; hard: boolean }
	| { kind: "2-cycle"; streak: 0; cycles: number; soft: boolean; hard: boolean };

export function detectRepeatLoop(
	turnSignatures: readonly string[],
	guardrails: Pick<GuardrailsPolicy, "soft_repeat_threshold" | "hard_repeat_threshold" | "ping_pong_soft_cycles" | "ping_pong_hard_cycles">,
): RepeatLoopStatus {
	const len = turnSignatures.length;
	if (len === 0) return { kind: "none", streak: 0, cycles: 0, soft: false, hard: false };
	const last = turnSignatures[len - 1];
	let streak = 1;
	while (streak < len && turnSignatures[len - 1 - streak] === last) {
		streak++;
	}
	if (streak >= guardrails.soft_repeat_threshold) {
		return {
			kind: "1-cycle",
			streak,
			cycles: 0,
			soft: streak >= guardrails.soft_repeat_threshold && streak < guardrails.hard_repeat_threshold,
			hard: streak >= guardrails.hard_repeat_threshold,
		};
	}
	if (len >= 4) {
		const b = turnSignatures[len - 1];
		const a = turnSignatures[len - 2];
		if (a !== b) {
			let cycles = 0;
			while (len - 2 * (cycles + 1) >= 0) {
				const idxB = len - 1 - 2 * cycles;
				const idxA = len - 2 - 2 * cycles;
				if (turnSignatures[idxB] === b && turnSignatures[idxA] === a) {
					cycles++;
				} else {
					break;
				}
			}
			if (cycles >= guardrails.ping_pong_soft_cycles) {
				return {
					kind: "2-cycle",
					streak: 0,
					cycles,
					soft: cycles >= guardrails.ping_pong_soft_cycles && cycles < guardrails.ping_pong_hard_cycles,
					hard: cycles >= guardrails.ping_pong_hard_cycles,
				};
			}
		}
	}
	return { kind: "none", streak: 0, cycles: 0, soft: false, hard: false };
}

export function appendToolAnnotations(
	content: AgentToolResult<unknown>["content"],
	annotations: readonly string[],
	maxBytes = DEFAULT_CONTRACT.tool_result_max_bytes,
): AgentToolResult<unknown>["content"] {
	if (annotations.length === 0) return content;
	const footer = annotations.join("\n");
	const footerBlock = `\n${footer}`;
	const footerBytes = Buffer.byteLength(footerBlock, "utf8");
	const textIndex = content.findIndex((part): part is { type: "text"; text: string } => part.type === "text");
	if (textIndex < 0) {
		return [...content, { type: "text", text: footer }];
	}
	const body = (content[textIndex] as { type: "text"; text: string }).text;
	const combined = `${body}${footerBlock}`;
	const annotated = Buffer.byteLength(combined, "utf8") <= maxBytes
		? combined
		: `${truncate(body, Math.max(0, maxBytes - footerBytes))}${footerBlock}`;
	return content.map((part, idx) => (idx === textIndex ? { type: "text", text: annotated } : part));
}

function writeJsonAtomicSync(path: string, payload: unknown): void {
	const temporary = `${path}.${process.pid}.tmp`;
	writeFileSync(temporary, prettyJson(payload), "utf8");
	renameSync(temporary, path);
}

async function directoryUsageBytes(root: string): Promise<number> {
	let total = 0;
	const pending = [root];
	while (pending.length > 0) {
		const directory = pending.pop();
		if (!directory) continue;
		let entries;
		try {
			entries = await readdir(directory, { withFileTypes: true });
		} catch (error) {
			const code = error instanceof Error && "code" in error ? error.code : undefined;
			if (code === "ENOENT") continue;
			throw error;
		}
		for (const entry of entries) {
			const path = join(directory, entry.name);
			let info;
			try {
				info = await lstat(path);
			} catch (error) {
				const code = error instanceof Error && "code" in error ? error.code : undefined;
				if (code === "ENOENT") continue;
				throw error;
			}
			total += Math.max(info.size, info.blocks * 512);
			if (total > DEFAULT_CONTRACT.max_scratch_bytes) return total;
			if (info.isDirectory() && !info.isSymbolicLink()) pending.push(path);
		}
	}
	return total;
}

async function findExecutable(name: string): Promise<string | undefined> {
	for (const directory of (process.env.PATH ?? "/usr/bin:/bin").split(":")) {
		if (!directory) continue;
		const candidate = join(directory, name);
		try {
			await access(candidate, fsConstants.X_OK);
			return await realpath(candidate);
		} catch {
			// Try the next PATH entry.
		}
	}
	return undefined;
}

async function validateTrustedExecutable(path: string, label: string): Promise<string> {
	const canonical = await realpath(path);
	const info = await stat(canonical);
	if (!info.isFile() || info.uid !== 0 || (info.mode & 0o022) !== 0) {
		throw new Error(`${label} must resolve to a root-owned executable that is not group/world writable: ${canonical}`);
	}
	await access(canonical, fsConstants.X_OK);
	return canonical;
}

export type CorpusSandbox = {
	workspace: string;
	corpus: string;
	bwrap: string;
	rg?: string;
	rgConfig?: string;
	codeFiles?: CodeFiles;
	runtime?: FrozenRuntimeDescriptor;
};

type CodeFileMetadata = { sha256: string; line_count: number; content_tokens?: number };
type CodeFiles = Record<string, CodeFileMetadata>;
type CodeSpan = { path: string; start_line: number; end_line: number };
type CodeOutput = { ranked_files: string[]; abstain: boolean; spans?: CodeSpan[] };

function exactCodePath(value: unknown): value is string {
	return typeof value === "string" && value.length > 0 && !/[\\\u0000-\u001f\u007f]/.test(value) &&
		!value.split("/").some((part) => part === "" || part === "." || part === "..") && !/^[A-Za-z]:/.test(value);
}

function sourceLines(text: string): string[] {
	if (!text) return [];
	const lines = text.split("\n");
	if (text.endsWith("\n")) lines.pop();
	return lines;
}

export function parseCodeFiles(value: unknown): CodeFiles {
	if (!value || typeof value !== "object" || Array.isArray(value) || Object.keys(value).length === 0) {
		throw new Error("Code file manifest must be a nonempty object");
	}
	const files = Object.create(null) as CodeFiles;
	for (const [path, raw] of Object.entries(value)) {
		if (!exactCodePath(path) || !raw || typeof raw !== "object" || Array.isArray(raw)) throw new Error(`Invalid code file: ${path}`);
		const metadata = raw as Record<string, unknown>;
		if (Object.keys(metadata).some((key) => !["sha256", "line_count", "content_tokens"].includes(key)) ||
			typeof metadata.sha256 !== "string" || !/^[a-f0-9]{64}$/.test(metadata.sha256) ||
			typeof metadata.line_count !== "number" || !Number.isSafeInteger(metadata.line_count) || metadata.line_count < 0 ||
			(metadata.content_tokens !== undefined && (typeof metadata.content_tokens !== "number" ||
				!Number.isSafeInteger(metadata.content_tokens) || metadata.content_tokens < 0))) {
			throw new Error(`Invalid code file metadata: ${path}`);
		}
		files[path] = metadata as CodeFileMetadata;
	}
	return files;
}

export async function validateCodeCorpus(corpus: string, files: CodeFiles): Promise<void> {
	const pending = [""];
	const seen = new Set<string>();
	while (pending.length) {
		const relative = pending.pop()!;
		for (const entry of await readdir(join(corpus, relative), { withFileTypes: true })) {
			const path = relative ? `${relative}/${entry.name}` : entry.name;
			const info = await lstat(join(corpus, path));
			if (info.isSymbolicLink()) throw new Error(`Code corpus rejects symlinks: ${path}`);
			if (info.isDirectory()) {
				if (!Object.keys(files).some((file) => file.startsWith(`${path}/`))) throw new Error(`Unexpected code corpus directory: ${path}`);
				pending.push(path);
				continue;
			}
			if (!info.isFile() || info.nlink !== 1) throw new Error(`Code corpus requires regular files without hard links: ${path}`);
			if (!Object.hasOwn(files, path)) throw new Error(`Unexpected code corpus file: ${path}`);
			if (info.size > DEFAULT_CONTRACT.max_corpus_document_bytes) throw new Error(`Code corpus file exceeds the size limit: ${path}`);
			const bytes = await readFile(join(corpus, path));
			const text = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(bytes);
			if (createHash("sha256").update(bytes).digest("hex") !== files[path].sha256 || sourceLines(text).length !== files[path].line_count) {
				throw new Error(`Code corpus hash or LF line count mismatch: ${path}`);
			}
			seen.add(path);
		}
	}
	for (const path of Object.keys(files)) if (!seen.has(path)) throw new Error(`Missing code corpus file: ${path}`);
}

async function validateCorpusSandbox(
	workspace: string,
	codeFiles?: CodeFiles,
	runtime?: FrozenRuntimeDescriptor,
): Promise<CorpusSandbox> {
	const resolvedWorkspace = await realpath(workspace);
	const corpus = resolve(resolvedWorkspace, "corpus");
	const corpusInfo = await lstat(corpus);
	if (corpusInfo.isSymbolicLink() || !corpusInfo.isDirectory()) {
		throw new Error(`Corpus must be a real directory: ${corpus}`);
	}
	if (codeFiles) await validateCodeCorpus(corpus, codeFiles);
	else for (const entry of await readdir(corpus, { withFileTypes: true })) {
		if (entry.isSymbolicLink() || !entry.isFile()) {
			throw new Error(`Corpus entries must be regular files, found: ${entry.name}`);
		}
		if (!entry.name.endsWith(".md")) {
			throw new Error(`Corpus entries must be markdown files, found: ${entry.name}`);
		}
		const entryInfo = await lstat(join(corpus, entry.name));
		if (entryInfo.nlink !== 1) {
			throw new Error(`Corpus entries must not be hard links, found: ${entry.name}`);
		}
		if (entryInfo.size > DEFAULT_CONTRACT.max_corpus_document_bytes) {
			throw new Error(`Corpus document exceeds the size limit: ${entry.name}`);
		}
	}
	try {
		await access("/usr/bin/bwrap", fsConstants.X_OK);
	} catch {
		throw new Error("bubblewrap is required for corpus isolation; install it with: apt install -y bubblewrap");
	}
	const bwrap = await validateTrustedExecutable("/usr/bin/bwrap", "bubblewrap");
	if (bwrap !== "/usr/bin/bwrap") {
		throw new Error(`bubblewrap must resolve to the expected system path: ${bwrap}`);
	}
	const rgCandidate = runtime ? undefined : DEFAULT_CONTRACT.search_policy ? "/usr/bin/rg" : await findExecutable("rg");
	let rg: string | undefined;
	if (rgCandidate) {
		try {
			rg = await validateTrustedExecutable(rgCandidate, "ripgrep");
		} catch {
			// grep remains available from the read-only system mount.
		}
	}
	if (!runtime && DEFAULT_CONTRACT.search_policy && !rg) throw new Error("stable-rg requires a trusted ripgrep executable");
	return { workspace: resolvedWorkspace, corpus: await realpath(corpus), bwrap, rg, codeFiles, runtime,
		rgConfig: DEFAULT_CONTRACT.search_policy ? join(dirname(CONTRACT_PATH), "stable-rg.conf") : undefined };
}

export function sandboxArgs(sandbox: CorpusSandbox, scratch: string, command: string): string[] {
	const runtime = sandbox.runtime;
	const args = [
		"--unshare-user",
		"--uid",
		"65534",
		"--gid",
		"65534",
		"--unshare-pid",
		"--unshare-net",
		"--unshare-ipc",
		"--unshare-uts",
		"--new-session",
		"--die-with-parent",
		"--cap-drop",
		"ALL",
		"--hostname",
		"dci-sample",
	];
	if (runtime) {
		args.push("--ro-bind", runtime.rootfs_path, "/");
	} else {
		args.push(
			"--dir",
			"/usr",
			"--ro-bind",
			"/usr/bin",
			"/usr/bin",
			"--ro-bind",
			"/usr/lib",
			"/usr/lib",
			"--ro-bind",
			"/usr/lib64",
			"/usr/lib64",
			"--symlink",
			"usr/bin",
			"/bin",
			"--symlink",
			"usr/lib",
			"/lib",
			"--symlink",
			"usr/lib64",
			"/lib64",
		);
	}
	args.push(
		"--dev",
		"/dev",
		"--dir",
		"/workspace",
		"--ro-bind",
		sandbox.corpus,
		"/workspace/corpus",
	);
	if (runtime) {
		args.push(
			"--dir",
			"/scratch",
			"--bind",
			scratch,
			"/scratch",
		);
		if (!existsSync(join(runtime.rootfs_path, "tmp"))) args.push("--dir", "/tmp");
		args.push("--bind", join(scratch, "tmp"), "/tmp", "--dir", "/sandbox-bin");
	} else {
		args.push("--bind", scratch, "/scratch", "--dir", "/sandbox-bin");
	}
	if (!runtime && sandbox.rg) args.push("--ro-bind", sandbox.rg, "/sandbox-bin/rg");
	if (sandbox.rgConfig) args.push("--ro-bind", sandbox.rgConfig, "/sandbox-bin/rg.conf",
		"--setenv", "RIPGREP_CONFIG_PATH", "/sandbox-bin/rg.conf");
	args.push(
		"--chdir",
		"/workspace",
		"--setenv",
		"PATH",
		runtime ? "/usr/bin:/bin" : "/sandbox-bin:/usr/bin:/bin",
		"--setenv",
		"HOME",
		"/scratch",
		"--setenv",
		"DCI_WORKSPACE",
		"/workspace",
		"--setenv",
		"DCI_CORPUS",
		"/workspace/corpus",
		"--setenv",
		"DCI_SCRATCH",
		"/scratch",
		"--setenv",
		"TMPDIR",
		runtime ? "/tmp" : "/scratch/tmp",
		...(runtime ? [
			"--setenv", "LANG", "C.UTF-8",
			"--setenv", "LC_ALL", "C.UTF-8",
			"--setenv", "TZ", "UTC",
		] : []),
		"/bin/bash",
		"--noprofile",
		"--norc",
		"-c",
		"umask 077 && ulimit -S -n 256 && ulimit -H -n 256 && ulimit -S -u 128 && ulimit -H -u 128 && ulimit -S -f 2048 && ulimit -H -f 2048 && ulimit -S -v 1048576 && ulimit -H -v 1048576 && ulimit -S -t 60 && ulimit -H -t 60 && exec /bin/bash --noprofile --norc -c \"$1\"",
		"dci-sandbox",
		command,
	);
	return args;
}

function shellQuote(value: string): string {
	return `'${value.replaceAll("'", "'\"'\"'")}'`;
}

async function runSandboxPreflight(sandbox: CorpusSandbox): Promise<void> {
	const scratch = await mkdtemp(join(tmpdir(), "dci-bench-preflight-"));
	const hostSentinelDirectory = sandbox.runtime ? await mkdtemp(join(tmpdir(), "dci-bench-host-sentinel-")) : undefined;
	const hostSentinel = hostSentinelDirectory ? join(hostSentinelDirectory, "host-only") : undefined;
	try {
		await mkdir(join(scratch, "tmp"), { mode: 0o700 });
		if (hostSentinel) writeFileSync(hostSentinel, "host-only\n", { encoding: "utf8", mode: 0o600 });
		const command = sandbox.runtime
			? [
				"test -r /workspace/corpus",
				"test -x /bin/bash && test -x /usr/bin/rg",
				"test -w /scratch && test -w /tmp && test \"$TMPDIR\" = /tmp",
				"touch /scratch/.dci-preflight-scratch && rm /scratch/.dci-preflight-scratch",
				"touch /tmp/.dci-preflight-tmp && test -e /scratch/tmp/.dci-preflight-tmp && rm /tmp/.dci-preflight-tmp",
				"touch /scratch/tmp/.dci-preflight-tmp2 && test -e /tmp/.dci-preflight-tmp2 && rm /scratch/tmp/.dci-preflight-tmp2",
				"if touch /workspace/corpus/.dci-preflight-write; then rm -f /workspace/corpus/.dci-preflight-write; exit 1; fi",
				"if touch /usr/bin/.dci-preflight-write; then rm -f /usr/bin/.dci-preflight-write; exit 1; fi",
				"test ! -e /proc/1/cmdline",
				...(hostSentinel ? [`test ! -e ${shellQuote(hostSentinel)}`] : []),
				...(sandbox.rgConfig ? ["test -r \"$RIPGREP_CONFIG_PATH\"", "test ! -w \"$RIPGREP_CONFIG_PATH\"", "rg --files /workspace/corpus >/dev/null"] : []),
			].join(" && ")
			: "test -r /workspace/corpus && test ! -e /mnt && test ! -e /root && test ! -e /proc && test ! -e /tmp && test -w /scratch && test -w \"$TMPDIR\"" +
				(sandbox.rgConfig ? " && test -r \"$RIPGREP_CONFIG_PATH\" && test ! -w \"$RIPGREP_CONFIG_PATH\" && rg --files /workspace/corpus >/dev/null" : "");
		const result = await new Promise<{ code: number; stderr: string }>((resolvePromise, reject) => {
			const proc = spawn(sandbox.bwrap, sandboxArgs(sandbox, scratch, command), {
				env: { PATH: "/usr/bin:/bin", LANG: "C.UTF-8", LC_ALL: "C.UTF-8" },
				stdio: ["ignore", "ignore", "pipe"],
			});
			const stderr: Buffer[] = [];
			proc.stderr.on("data", (chunk) => stderr.push(Buffer.from(chunk)));
			proc.on("error", reject);
			proc.on("close", (code) => resolvePromise({ code: code ?? -1, stderr: Buffer.concat(stderr).toString("utf8") }));
		});
		if (result.code !== 0) {
			throw new Error(`bubblewrap corpus sandbox preflight failed: ${result.stderr.trim() || `exit ${result.code}`}`);
		}
	} finally {
		await rm(scratch, { recursive: true, force: true });
		if (hostSentinelDirectory) await rm(hostSentinelDirectory, { recursive: true, force: true });
	}
}

type EvidenceState = {
	bodyReadFiles: Set<string>;
	contentSearchCommands: string[];
	readReceipts: Array<{ path: string; doc_id?: string; offset_codepoints?: number; returned_codepoints?: number;
		start_line?: number; end_line?: number; last_line_complete?: boolean; returned_bytes: number; content_sha256: string }>;
};

type BashTiming = { wallSeconds: number; calls: number };

export type BashResultStatus = "success" | "nonzero_exit" | "error" | "terminated";

export function classifyBashResult(
	exitCode: number,
	terminationReason: string,
): BashResultStatus {
	if (terminationReason) return "terminated";
	if (exitCode === 0) return "success";
	// grep and rg commonly use status 1 for no matches. Preserve that nonfatal
	// status without guessing whether a compound command's final status came
	// from a search or a later command; the exact exit code and stderr remain in
	// the tool result for the model to interpret.
	if (exitCode === 1) return "nonzero_exit";
	return "error";
}

// Recover IDs only from trusted workspace filenames, never from submitted IDs.
// This preserves original IDs such as report.md, a%2Fb and 100% exactly.
export function corpusDocumentIds(filenames: string[]): { ids: Set<string>; aliases: Map<string, string> } {
	const ids = new Set<string>();
	const aliases = new Map<string, string>();
	for (const filename of filenames) {
		if (!filename.endsWith(".md")) throw new Error(`Not a corpus filename: ${filename}`);
		const stem = filename.slice(0, -3);
		const id = decodeURIComponent(stem);
		if (!id || ids.has(id)) throw new Error(`Empty or duplicate original corpus ID: ${filename}`);
		ids.add(id);
		aliases.set(filename, id);
		aliases.set(stem, id);
	}
	return { ids, aliases };
}

const MAX_FINAL_DIAGNOSTIC_BYTES = 4000;

export function documentIdIssue(parsed: ParsedFinal, corpusIds: ReturnType<typeof corpusDocumentIds>): string | undefined {
	const unknown = parsed.ranked_doc_ids.filter((id) => !corpusIds.ids.has(id));
	if (!unknown.length) return undefined;
	if (DEFAULT_CONTRACT.budget_control?.tokenizer_reserve) return V2_FINAL_ISSUES[2];
	const hints = unknown.flatMap((id) => {
		const original = corpusIds.aliases.get(id);
		return original === undefined ? [] : [{ submitted: id, doc_id: original }];
	});
	return truncate(`Unknown original document IDs: ${JSON.stringify(unknown)}. ` +
		`Exact filename-to-doc_id mappings: ${JSON.stringify(hints)}. Copy original doc_id values; do not submit filenames.`, MAX_FINAL_DIAGNOSTIC_BYTES);
}

function workspaceRelativePath(workspace: string, path: string): string {
	const workspaceRoot = resolve(workspace);
	const full = resolve(path);
	return full === workspaceRoot || !full.startsWith(`${workspaceRoot}/`) ? full : full.slice(workspaceRoot.length + 1);
}

function hasBodyEvidence(evidence: EvidenceState): boolean {
	return evidence.readReceipts.length > 0;
}

async function resolveCorpusPath(sandbox: CorpusSandbox, requested: string): Promise<string> {
	// Search commands commonly cd into corpus and return bare filenames. Treat
	// only a single literal .md filename as corpus-relative; never decode it or
	// rebase paths containing directories/traversal into the corpus.
	const filename = requested.startsWith("./") ? requested.slice(2) : requested;
	const bareFilename = filename.endsWith(".md") && basename(filename) === filename &&
		!filename.includes("\\") && !filename.includes("\0");
	const mapped = requested === "/workspace/corpus" || requested.startsWith("/workspace/corpus/")
		? `${sandbox.corpus}${requested.slice("/workspace/corpus".length)}`
		: bareFilename ? join(sandbox.corpus, filename) : requested;
	const full = mapped.startsWith("/") ? resolve(mapped) : resolve(sandbox.workspace, mapped);
	if (full !== sandbox.corpus && !full.startsWith(`${sandbox.corpus}${sep}`)) {
		throw new Error(`Path escapes corpus: ${requested}. Use an exact corpus filename or /workspace/corpus/<filename>.md; shell cd does not change read paths.`);
	}
	const info = await lstat(full).catch((error: unknown) => {
		if (error instanceof Error && "code" in error && error.code === "ENOENT") {
			throw new Error(`Corpus path not found: ${requested}. Copy the exact filename from search results, including its .md suffix and percent escapes; /workspace/corpus/<filename> is also accepted.`);
		}
		throw error;
	});
	if (info.isSymbolicLink()) throw new Error(`Symlinks are not allowed in corpus reads: ${requested}`);
	if (!info.isDirectory() && (!info.isFile() || info.nlink !== 1)) {
		throw new Error(`Corpus reads require a regular file without hard links: ${requested}`);
	}
	const canonical = await realpath(full);
	if (canonical !== sandbox.corpus && !canonical.startsWith(`${sandbox.corpus}${sep}`)) {
		throw new Error(`Path escapes corpus after symlink resolution: ${requested}`);
	}
	return canonical;
}

export function createReadTool(sandbox: CorpusSandbox, evidence: EvidenceState): AgentTool<typeof readSchema> {
	return {
		name: "read",
		label: "read",
		description: readDefinition.description,
		parameters: readSchema,
		executionMode: "sequential",
		prepareArguments: (args) => Value.Parse(readSchema, args),
		execute: async (_toolCallId, params) => {
			const path = await resolveCorpusPath(sandbox, params.path);
			const info = await stat(path);
			if (info.isDirectory()) {
				const entries = (await readdir(path)).sort();
				const text = truncate(entries.join("\n"));
				return {
					content: [{ type: "text", text }],
					details: { path: "/workspace/corpus", entries: entries.length, bodyEvidence: false },
				};
			}
			if (!info.isFile()) throw new Error(`Corpus read requires a regular file: ${params.path}`);
			if (info.nlink !== 1) throw new Error(`Corpus read rejects hard-linked files: ${params.path}`);
			if (info.size > DEFAULT_CONTRACT.max_corpus_document_bytes) {
				throw new Error(`Corpus document exceeds the size limit: ${params.path}`);
			}
			const raw = await readFile(path, "utf8");
			const offset = Math.max(0, Math.floor(params.offset ?? 0));
			const limit = Math.max(1, Math.floor(params.limit ?? DEFAULT_CONTRACT.tool_result_max_bytes));
			const selected = Array.from(raw).slice(offset, offset + limit).join("");
			const docId = decodeURIComponent(basename(path).slice(0, -3));
			const header = `${JSON.stringify({ doc_id: docId })}\n`;
			const bodyBytes = DEFAULT_CONTRACT.tool_result_max_bytes - Buffer.byteLength(header);
			const text = header + truncate(selected, bodyBytes);
			const visibleContent = Buffer.byteLength(selected) > bodyBytes
				? utf8Prefix(selected, bodyBytes - Buffer.byteLength("\n[truncated]"))
				: selected;
			const relativePath = workspaceRelativePath(sandbox.workspace, path);
			const bodyEvidence = visibleContent.trim().length > 0;
			const receipt = bodyEvidence ? {
				path: `/workspace/${relativePath}`,
				doc_id: docId,
				offset_codepoints: offset,
				returned_codepoints: Array.from(visibleContent).length,
				returned_bytes: Buffer.byteLength(visibleContent),
				content_sha256: createHash("sha256").update(visibleContent).digest("hex"),
			} : undefined;
			if (receipt) {
				evidence.bodyReadFiles.add(relativePath);
				evidence.readReceipts.push(receipt);
			}
			return {
				content: [{ type: "text", text }],
				details: { path: `/workspace/${relativePath}`, doc_id: docId, bytes: Buffer.byteLength(text), bodyEvidence, receipt },
			};
		},
	};
}

type CodeReadArguments = { path: string; start_line?: number; end_line?: number };
const codeReadSchema = Unsafe<CodeReadArguments>(EVALUATION_TRACK === "code" ? readDefinition.input_schema : {
	type: "object", additionalProperties: false, required: ["path"], properties: {
		path: { type: "string", minLength: 1 }, start_line: { type: "integer", minimum: 1 },
		end_line: { type: "integer", minimum: 1 },
	},
});

export function createCodeReadTool(sandbox: CorpusSandbox, evidence: EvidenceState): AgentTool<typeof codeReadSchema> {
	return {
		name: "read", label: "read", description: EVALUATION_TRACK === "code" ? readDefinition.description :
			"Read exact repository paths using 1-based inclusive source line ranges.",
		parameters: codeReadSchema, executionMode: "sequential",
		prepareArguments: (args) => Value.Parse(codeReadSchema, args),
		execute: async (_toolCallId, params) => {
			const files = sandbox.codeFiles;
			if (!files) throw new Error("Code read requires a validated file manifest");
			const requested = params.path;
			const path = Object.hasOwn(files, requested) ? requested : requested.startsWith("/workspace/corpus/")
				? requested.slice("/workspace/corpus/".length) : requested.startsWith("corpus/") ? requested.slice("corpus/".length) : requested;
			if (!exactCodePath(path) || !Object.hasOwn(files, path)) throw new Error(`Unknown exact repository path: ${requested}`);
			let full = sandbox.corpus;
			for (const part of path.split("/")) {
				full = join(full, part);
				if ((await lstat(full)).isSymbolicLink()) throw new Error(`Code read rejects symlinks: ${path}`);
			}
			const info = await lstat(full);
			if (!info.isFile() || info.nlink !== 1 || info.size > DEFAULT_CONTRACT.max_corpus_document_bytes) {
				throw new Error(`Code read requires a bounded regular file without hard links: ${path}`);
			}
			const bytes = await readFile(full);
			if (createHash("sha256").update(bytes).digest("hex") !== files[path].sha256) throw new Error(`Code file changed: ${path}`);
			const raw = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(bytes);
			const lines = sourceLines(raw);
			const start = params.start_line ?? 1;
			const end = params.end_line ?? lines.length;
			if (!Number.isSafeInteger(start) || start < 1 || !Number.isSafeInteger(end) ||
				(end < start && !(lines.length === 0 && start === 1 && params.end_line === undefined)) || end > lines.length || start > Math.max(1, lines.length)) {
				throw new Error(`Invalid source line range for ${path}`);
			}
			const selected = lines.slice(start - 1, end).join("\n");
			// Reserve metadata space before truncating source bytes. A partial last
			// line is explicit and must never be mistaken for a fully read line.
			const headerReserve = Buffer.byteLength(JSON.stringify({ path, start_line: start, end_line: end, last_line_complete: false })) + 2;
			const bodyBudget = DEFAULT_CONTRACT.tool_result_max_bytes - headerReserve;
			if (bodyBudget <= Buffer.byteLength("\n[truncated]")) throw new Error("Code path metadata exceeds the output byte limit");
			const clipped = Buffer.byteLength(selected) > bodyBudget;
			const visible = clipped ? utf8Prefix(selected, bodyBudget - Buffer.byteLength("\n[truncated]")) : selected;
			const returnedEnd = !clipped ? end : visible.length ? start + sourceLines(visible).length - 1 : start - 1;
			const complete = !clipped || visible.endsWith("\n");
			const header = JSON.stringify({ path, start_line: start, end_line: returnedEnd, last_line_complete: complete });
			const text = `${header}\n${visible}${clipped ? "\n[truncated]" : ""}`;
			const bodyEvidence = visible.trim().length > 0;
			const receipt = bodyEvidence ? { path, start_line: start, end_line: returnedEnd, last_line_complete: complete,
				returned_bytes: Buffer.byteLength(visible), content_sha256: createHash("sha256").update(visible).digest("hex") } : undefined;
			if (receipt) { evidence.bodyReadFiles.add(`corpus/${path}`); evidence.readReceipts.push(receipt); }
			return { content: [{ type: "text", text }], details: { path, bytes: Buffer.byteLength(text), bodyEvidence, receipt } };
		},
	};
}

export function createBashTool(
	sandbox: CorpusSandbox,
	scratch: string,
	evidence: EvidenceState,
	bashTiming?: BashTiming,
): AgentTool<typeof bashSchema> {
	return {
		name: "bash",
		label: "bash",
		description: bashDefinition.description,
		parameters: bashSchema,
		executionMode: "sequential",
		prepareArguments: (args) => Value.Parse(bashSchema, args),
		execute: async (_toolCallId, params, signal) => {
			const bashStarted = bashTiming ? monotonicNow() : undefined;
			if (bashTiming) bashTiming.calls++;
			const timeoutMs = Math.min(60, Math.max(1, Math.floor(params.timeout_seconds ?? 10))) * 1000;
			const controller = new AbortController();
			const timeout = setTimeout(() => controller.abort(), timeoutMs);
			const combined = signal ? AbortSignal.any([signal, controller.signal]) : controller.signal;
			try {
				const proc = spawn(sandbox.bwrap, sandboxArgs(sandbox, scratch, params.command), {
					env: { PATH: "/usr/bin:/bin", LANG: "C.UTF-8", LC_ALL: "C.UTF-8" },
					// An unwritten stdin pipe makes pathless rg wait for input instead of searching cwd.
					stdio: ["ignore", "pipe", "pipe"],
					detached: true,
				});
				const stdoutChunks: Buffer[] = [];
				const stderrChunks: Buffer[] = [];
				let capturedBytes = 0;
				let outputLimitExceeded = false;
				let scratchLimitExceeded = false;
				let terminationRequested = false;
				const terminateProcessGroup = () => {
					if (terminationRequested) return;
					terminationRequested = true;
					try {
						if (proc.pid !== undefined) process.kill(-proc.pid, "SIGKILL");
						else proc.kill("SIGKILL");
					} catch {
						proc.kill("SIGKILL");
					}
				};
				const appendBounded = (chunks: Buffer[], chunk: Buffer): void => {
					const remaining = DEFAULT_CONTRACT.tool_result_max_bytes - capturedBytes;
					if (remaining > 0) chunks.push(chunk.subarray(0, remaining));
					capturedBytes += chunk.length;
					if (capturedBytes > DEFAULT_CONTRACT.tool_result_max_bytes && !outputLimitExceeded) {
						outputLimitExceeded = true;
						terminateProcessGroup();
					}
				};
				proc.stdout.on("data", (chunk) => {
					appendBounded(stdoutChunks, Buffer.from(chunk));
				});
				proc.stderr.on("data", (chunk) => {
					appendBounded(stderrChunks, Buffer.from(chunk));
				});
				let scratchCheck: Promise<void> | undefined;
				let scratchMonitorError: unknown;
				const checkScratchLimit = async () => {
					if ((await directoryUsageBytes(scratch)) > DEFAULT_CONTRACT.max_scratch_bytes) {
						scratchLimitExceeded = true;
						terminateProcessGroup();
					}
				};
				const scratchMonitor = setInterval(() => {
					if (scratchCheck) return;
					scratchCheck = checkScratchLimit()
						.catch((error: unknown) => {
							scratchMonitorError = error;
							terminateProcessGroup();
						})
						.finally(() => {
							scratchCheck = undefined;
						});
				}, 100);
				combined.addEventListener("abort", terminateProcessGroup, { once: true });
				if (combined.aborted) terminateProcessGroup();
				let exitCode: number;
				try {
					exitCode = await new Promise<number>((resolvePromise, reject) => {
						proc.on("error", reject);
						proc.on("close", (code) => resolvePromise(code ?? -1));
					});
				} finally {
					clearInterval(scratchMonitor);
					combined.removeEventListener("abort", terminateProcessGroup);
					if (scratchCheck) await scratchCheck;
				}
				if (scratchMonitorError) throw scratchMonitorError;
				await checkScratchLimit();
				const stdout = new TextDecoder("utf-8", { fatal: false }).decode(Buffer.concat(stdoutChunks), { stream: true });
				const stderr = new TextDecoder("utf-8", { fatal: false }).decode(Buffer.concat(stderrChunks), { stream: true });
				const terminationReason = outputLimitExceeded
					? "[output limit exceeded; process terminated]"
					: scratchLimitExceeded
						? "[scratch limit exceeded; process terminated]"
					: controller.signal.aborted
						? "[timeout exceeded; process terminated]"
						: signal?.aborted
							? "[aborted; process terminated]"
							: "";
				const status = classifyBashResult(exitCode, terminationReason);
				const commandOutput = truncate([stdout, stderr ? `STDERR:\n${stderr}` : ""].filter(Boolean).join("\n"), DEFAULT_CONTRACT.tool_result_max_bytes - 256);
				const text = truncate([commandOutput || "[stdout/stderr empty]", terminationReason, `exit_code=${exitCode}`, `status=${status}`].filter(Boolean).join("\n"));
				const bodyEvidence = false; // Arbitrary shell text is never proof of a corpus read.
				return { content: [{ type: "text", text }], details: { exitCode, status, bodyEvidence }, terminate: false };
			} finally {
				clearTimeout(timeout);
				if (bashTiming && bashStarted !== undefined) bashTiming.wallSeconds += elapsedSeconds(bashStarted);
			}
		},
	};
}

function finalAnswerFrom(
	messages: readonly { role: string; content?: Message["content"] | AssistantMessage["content"] }[],
): string {
	for (const message of [...messages].reverse()) {
		if (message.role === "assistant" && message.content !== undefined) {
			const text = textOf(message.content).trim();
			if (text) return text;
		}
	}
	return "";
}

type ParsedFinal = {
	ranked_doc_ids: string[];
	adapter?: string;
};

function parseRankedIds(value: unknown): string[] | undefined {
	if (
		Array.isArray(value) &&
		value.length > 0 &&
		value.length <= DEFAULT_CONTRACT.top_k &&
		value.every((item: unknown) => typeof item === "string" && item.length > 0)
	) {
		const ranked = value as string[];
		if (new Set(ranked).size === ranked.length) return ranked;
	}
	return undefined;
}

export function parseFinalJson(text: string): ParsedFinal | undefined {
	try {
		const source = stripModelNoise(text);
		const lines = source.split(/\r?\n/);
		const fenced = lines.length >= 3 && /^```json[ \t]*$/.test(lines[0]) && /^```[ \t]*$/.test(lines.at(-1)!);
		const value: unknown = JSON.parse(fenced ? lines.slice(1, -1).join("\n") : source);
		const sourceAdapter = fenced ? "json_code_fence" : undefined;
		if (!value || typeof value !== "object" || Array.isArray(value)) return undefined;
		const parsed = value as Record<string, unknown>;
		const strictRanked = parseRankedIds(parsed?.ranked_doc_ids);
		if (
			parsed &&
			typeof parsed === "object" &&
			Object.keys(parsed).length === 1 &&
			strictRanked
		) {
			return { ranked_doc_ids: strictRanked, ...(sourceAdapter ? { adapter: sourceAdapter } : {}) };
		}
		const topDocuments = parseRankedIds(parsed?.top_documents);
		if (
			parsed &&
			typeof parsed === "object" &&
			Object.keys(parsed).length === 1 &&
			topDocuments
		) {
			const adapter = [sourceAdapter, "top_documents_to_ranked_doc_ids"].filter(Boolean).join("+");
			return {
				ranked_doc_ids: topDocuments,
				...(adapter ? { adapter } : {}),
			};
		}
	} catch {
		return undefined;
	}
	return undefined;
}

function finalAcceptanceIssue(parsed: ParsedFinal | undefined, evidence: EvidenceState, corpusIds: ReturnType<typeof corpusDocumentIds>): string | undefined {
	if (!parsed) return "final answer did not match DCI ranked_doc_ids JSON schema";
	if (!hasBodyEvidence(evidence)) {
		return "final answer requires a nonempty corpus read tool receipt";
	}
	return documentIdIssue(parsed, corpusIds);
}

export function parseCodeFinalJson(text: string, files: CodeFiles, maxFiles = DEFAULT_CONTRACT.top_k): CodeOutput | undefined {
	try {
		let source = text;
		try { JSON.parse(source); } catch { source = stripModelNoise(source); }
		const value: unknown = JSON.parse(source);
		// JSON.parse silently accepts duplicate object keys. The host scorer is
		// strict, so reject ambiguous payloads here before reporting success.
		const tokens = source.match(/"(?:\\.|[^"\\])*"|[{}\[\]:,]/g) ?? [];
		const objects: Array<Set<string> | null> = [];
		for (let index = 0; index < tokens.length; index++) {
			const token = tokens[index];
			if (token === "{") objects.push(new Set());
			else if (token === "[") objects.push(null);
			else if (token === "}" || token === "]") objects.pop();
			else if (token.startsWith('"') && tokens[index + 1] === ":") {
				const keys = objects[objects.length - 1];
				const key = JSON.parse(token) as string;
				if (keys?.has(key)) return undefined;
				keys?.add(key);
			}
		}
		if (!value || typeof value !== "object" || Array.isArray(value)) return undefined;
		const parsed = value as Record<string, unknown>;
		if (Object.keys(parsed).some((key) => !["ranked_files", "abstain", "spans"].includes(key)) ||
			!Array.isArray(parsed.ranked_files) || parsed.ranked_files.length > maxFiles ||
			!parsed.ranked_files.every((path: unknown) => exactCodePath(path) && Object.hasOwn(files, path)) ||
			new Set(parsed.ranked_files).size !== parsed.ranked_files.length || typeof parsed.abstain !== "boolean" ||
			parsed.abstain !== (parsed.ranked_files.length === 0)) return undefined;
		if (parsed.spans !== undefined) {
			if (!Array.isArray(parsed.spans)) return undefined;
			for (const span of parsed.spans) {
				if (!span || typeof span !== "object" || Array.isArray(span)) return undefined;
				const row = span as Record<string, unknown>;
				if (Object.keys(row).length !== 3 || !exactCodePath(row.path) || !parsed.ranked_files.includes(row.path) ||
					typeof row.start_line !== "number" || !Number.isSafeInteger(row.start_line) || row.start_line < 1 ||
					typeof row.end_line !== "number" || !Number.isSafeInteger(row.end_line) || row.end_line < row.start_line ||
					row.end_line > files[row.path].line_count) return undefined;
			}
		}
		return parsed as CodeOutput;
	} catch { return undefined; }
}

type RuntimeFinal = ParsedFinal | CodeOutput;

function parseRuntimeFinal(text: string, sandbox: CorpusSandbox): RuntimeFinal | undefined {
	return sandbox.codeFiles ? parseCodeFinalJson(text, sandbox.codeFiles) : parseFinalJson(text);
}

function runtimeFinalIssue(parsed: RuntimeFinal | undefined, evidence: EvidenceState,
	corpusIds: ReturnType<typeof corpusDocumentIds> | undefined): string | undefined {
	if (!corpusIds) {
		if (!parsed || !("ranked_files" in parsed)) return "final answer must contain exact ranked_files, abstain, and optional valid source spans";
		return hasBodyEvidence(evidence) ? undefined : "final answer, including abstention, requires a nonempty source read tool receipt";
	}
	return finalAcceptanceIssue(parsed as ParsedFinal | undefined, evidence, corpusIds);
}

function createModel(provider: Args["modelProvider"], id: string, baseUrl: string, contextWindow: number): Model<Api> {
	return {
		id,
		name: id,
		api: provider === "mock" ? "mock" : "openai-completions",
		provider: provider === "mock" ? "mock" : "inspect-bridge",
		baseUrl,
		reasoning: false,
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow,
		maxTokens: DEFAULT_CONTRACT.max_model_output_tokens ?? 1024,
	};
}

const CONTEXT_SAFETY_TOKENS = 4096;
const LOW_BUDGET_FINAL_REASON = "remaining budget reserved for final submission";

function estimateNextInputTokens(context: Context, conservative = false, bytesPerToken = 1): number {
	let lastUsageIndex = -1;
	let estimated = 0;
	for (let index = context.messages.length - 1; index >= 0; index--) {
		const message = context.messages[index];
		if (message.role !== "assistant") continue;
		const current = readMessageUsage(message);
		if (!current.available) continue;
		lastUsageIndex = index;
		estimated = current.value.totalTokens;
		break;
	}
	const trailingMessages = context.messages.slice(lastUsageIndex + 1);
	const trailingSize = trailingMessages.reduce((total, message) => total +
		(conservative ? Buffer.byteLength(textOf(message.content), "utf8") : textOf(message.content).length), 0);
	if (lastUsageIndex < 0) {
		estimated += Math.ceil((context.systemPrompt?.length ?? 0) / 4);
		estimated += Math.ceil(JSON.stringify(context.tools ?? []).length / 4);
	}
	return estimated + Math.ceil(trailingSize / (conservative ? bytesPerToken : 4));
}

export function estimateBudgetReserve(context: Context, policy: Pick<BudgetControlPolicy,
	"reserve_tokens" | "forecast_bytes_per_token" | "forecast_request_safety_tokens"> &
	Partial<Pick<BudgetControlPolicy, "dynamic_reserve" | "final_prompt" | "final_repair_prompt" | "read_prompt">>,
	{ needsRead = false, continuationPrompt = "" } = {}) {
	// Defaults preserve the v5 control arm exactly. Calibration affects only
	// early finalization, never the conservative pre-dispatch or actual-usage guards.
	const bytesPerToken = policy.forecast_bytes_per_token ?? 1;
	const safetyTokens = policy.forecast_request_safety_tokens ?? CONTEXT_SAFETY_TOKENS;
	if (!Number.isFinite(bytesPerToken) || bytesPerToken <= 0 || !Number.isSafeInteger(safetyTokens) || safetyTokens < 0) {
		throw new Error("Invalid budget forecast parameters");
	}
	const nextInput = estimateNextInputTokens(context, true, bytesPerToken);
	const maxOutputTokens = DEFAULT_CONTRACT.max_model_output_tokens ?? 1024;
	const requestOverhead = maxOutputTokens + safetyTokens;
	const nextRequest = nextInput + requestOverhead;
	const toolGrowth = Math.ceil(DEFAULT_CONTRACT.tool_result_max_bytes / bytesPerToken);
	let reserve: number;
	let finalReserve: number | undefined;
	let requiredReadReserve: number | undefined;
	if (policy.dynamic_reserve) {
		// Decide whether ANOTHER search is affordable, not merely whether we can
		// finalize now. Replay the new output, tool result and control prompts in
		// every later request. These forecasts never add to measured token usage.
		const output = maxOutputTokens;
		// Use rendered prompt bounds: the low-budget reason is the longest
		// finalization reason, and ID diagnostics are capped at 4000 UTF-8 bytes.
		const remainingDigits = String(DEFAULT_CONTRACT.max_total_model_tokens);
		const finalPrompt = Math.ceil(Buffer.byteLength((policy.final_prompt ?? "")
			.replace("{reason}", LOW_BUDGET_FINAL_REASON).replace("{remaining_tokens}", remainingDigits), "utf8") / bytesPerToken);
		const repairPrompt = Math.ceil(Buffer.byteLength((policy.final_repair_prompt ?? "")
			.replace("{reason}", " ".repeat(MAX_FINAL_DIAGNOSTIC_BYTES)), "utf8") / bytesPerToken);
		const readPrompt = Math.ceil(Buffer.byteLength((policy.read_prompt ?? "")
			.replace("{remaining_tokens}", remainingDigits), "utf8") / bytesPerToken);
		const continuation = Math.ceil(Buffer.byteLength(continuationPrompt, "utf8") / bytesPerToken);
		finalReserve = (nextInput + finalPrompt + requestOverhead) +
			(nextInput + finalPrompt + output + repairPrompt + requestOverhead);
		const readGrowth = readPrompt + output + toolGrowth;
		requiredReadReserve = nextInput + readPrompt + requestOverhead + finalReserve + 2 * readGrowth;
		const searchGrowth = continuation + output + toolGrowth;
		// Without body evidence, preserve a read before final/repair as well.
		// One capped tool result per future turn is a forecast, not a guarantee
		// for arbitrary tool arrays; observed usage and dispatch guards still apply.
		reserve = Math.max(policy.reserve_tokens, nextRequest + continuation +
			(needsRead ? requiredReadReserve + 3 * searchGrowth : finalReserve + 2 * searchGrowth));
	} else {
		// Preserve the v5 control arm exactly: reserve one search/read, final
		// submission and one repair, including the next tool result replay.
		const afterSearchInput = nextInput + maxOutputTokens + toolGrowth;
		reserve = Math.max(policy.reserve_tokens,
			nextRequest + (afterSearchInput + requestOverhead) +
			(afterSearchInput + maxOutputTokens + requestOverhead));
	}
	return { nextInput, nextRequest, toolGrowth, safetyTokens, bytesPerToken, reserve,
		...(policy.dynamic_reserve ? { finalReserve, requiredReadReserve } : {}) };
}

function failureFromAgentError(message: string): StructuredFailure {
	const lowered = message.toLowerCase();
	if (
		(lowered.includes("context") && (lowered.includes("length") || lowered.includes("overflow"))) ||
		lowered.includes("dci_context_window_preflight") ||
		(lowered.includes("you passed") && lowered.includes("input tokens"))
	) {
		return makeFailure("context_overflow", message);
	}
	return makeFailure("agent_error", message);
}

async function createMockStreamFn(mockScript: string): Promise<StreamFn> {
	const steps = JSON.parse(await readFile(mockScript, "utf8")) as MockStep[];
	let callIndex = 0;
	return async (model) => {
		const stream = createAssistantMessageEventStream();
		queueMicrotask(() => {
			const step = steps[callIndex++];
			if (!step) {
				const msg = fauxAssistantMessage("No mock response queued", { stopReason: "error" });
				stream.push({ type: "error", reason: "error", error: msg });
				stream.end(msg);
				return;
			}
			const message = step.type === "final"
				? fauxAssistantMessage(step.text, { stopReason: step.stopReason ?? "stop" })
				: fauxAssistantMessage(
					(step.type === "tool_call" ? [step] : step.calls).map((call) =>
						fauxToolCall(call.name, call.arguments, { id: call.id })),
					{ stopReason: "toolUse" },
				);
			message.provider = model.provider;
			message.model = model.id;
			message.api = model.api;
			const stepUsage = parseUsage(step.usage);
			message.usage = stepUsage.available ? availableUsage(stepUsage.value) : unavailableUsage();
			stream.push({ type: "done", reason: message.stopReason === "toolUse" ? "toolUse" : "stop", message });
			stream.end(message);
		});
		return stream;
	};
}

function buildPrompt(query: string, taskInstruction: string): string {
	const instruction = taskInstruction.trim();
	const instructionBlock = instruction
		? DEFAULT_CONTRACT.task_instruction_template.replace("{task_instruction}", instruction)
		: "";
	const prompt = DEFAULT_CONTRACT.query_prompt_template
		.replace("{query}", query)
		.replace("{task_instruction_block}", instructionBlock);
	return [prompt, DEFAULT_CONTRACT.budget_control?.initial_prompt, DEFAULT_CONTRACT.search_policy?.prompt]
		.filter((part) => part !== undefined).join("\n\n");
}

function buildRepairPrompt(reason: string, finalizing: boolean): string {
	const template = finalizing && DEFAULT_CONTRACT.budget_control
		? DEFAULT_CONTRACT.budget_control.final_repair_prompt
		: DEFAULT_CONTRACT.repair_prompt_template;
	return template.replace("{reason}", reason);
}

function redactArgv(argv: string[]): string[] {
	const secretFlags = new Set(["--openai-api-key", "--api-key", "--token"]);
	let redactNext = false;
	return argv.map((arg) => {
		if (redactNext) {
			redactNext = false;
			return "[redacted]";
		}
		if (secretFlags.has(arg)) {
			redactNext = true;
			return arg;
		}
		const matchingFlag = [...secretFlags].find((flag) => arg.startsWith(`${flag}=`));
		return matchingFlag ? `${matchingFlag}=[redacted]` : arg;
	});
}

async function main() {
	const args = parseArgs(process.argv.slice(2));
	const runtime = args.runtime ? validateRuntimeDescriptor(args.runtime) : undefined;
	const deadlineAt = args.timeoutSeconds === null
		? args.deadlineAtMs
		: Math.min(PROCESS_STARTED_AT + args.timeoutSeconds * 1000, args.deadlineAtMs ?? Infinity);
	const codeFiles = args.codeFiles ? parseCodeFiles(JSON.parse(await readFile(resolve(args.codeFiles), "utf8"))) : undefined;
	const isV2 = DEFAULT_CONTRACT.candidate_pool?.schema_version === "document-pool-v2";
	const sandboxValidateStarted = isV2 ? monotonicNow() : undefined;
	const sandbox = await validateCorpusSandbox(resolve(args.workspace), codeFiles, runtime);
	const sandboxValidateSeconds = sandboxValidateStarted === undefined ? 0 : elapsedSeconds(sandboxValidateStarted);
	if (codeFiles) {
		for (const metadataPath of [args.codeFiles!, codeContractPath!]) {
			const canonical = await realpath(metadataPath);
			if (canonical === sandbox.corpus || canonical.startsWith(`${sandbox.corpus}${sep}`)) {
				throw new Error("Code runtime metadata must remain outside the tool-visible corpus");
			}
		}
	}
	const sandboxPreflightStarted = isV2 ? monotonicNow() : undefined;
	await runSandboxPreflight(sandbox);
	const sandboxPreflightSeconds = sandboxPreflightStarted === undefined ? 0 : elapsedSeconds(sandboxPreflightStarted);
	if (args.preflightOnly) {
		console.log(`bubblewrap corpus sandbox preflight passed: ${sandbox.corpus}`);
		return;
	}

	const scratch = await mkdtemp(join(tmpdir(), "dci-bench-sample-"));
	let tokenCounter: ReturnType<typeof createTokenCounter> | undefined;
	let deadlineTimer: ReturnType<typeof setTimeout> | undefined;
	let onTerminate: (() => void) | undefined;
	const output = resolve(args.output);
	const trace = args.trace ? resolve(args.trace) : undefined;
	try {
		await mkdir(join(scratch, "tmp"), { mode: 0o700 });
		const query = await readFile(resolve(args.queryFile), "utf8");
		const taskInstruction = args.taskInstructionFile
			? (await readFile(resolve(args.taskInstructionFile), "utf8")).trim()
			: "";
		await mkdir(dirname(output), { recursive: true });
		if (trace) await mkdir(dirname(trace), { recursive: true });

		let turns = 0;
		let totalModelTokens = 0;
		let trajectoryInputTokens: number | null = null;
		let trajectoryOutputTokens: number | null = null;
		let structuredFailure: StructuredFailure = null;
		const events: unknown[] = [];
		const evidence: EvidenceState = { bodyReadFiles: new Set(), contentSearchCommands: [], readReceipts: [] };
		const corpusIds = codeFiles ? undefined : corpusDocumentIds(await readdir(sandbox.corpus));
		const repairReasons: string[] = [];
		const budgetPolicy = DEFAULT_CONTRACT.budget_control;
		if (!IS_UNBUDGETED && budgetPolicy?.tokenizer_reserve && args.modelProvider !== "mock") tokenCounter = createTokenCounter();
		const bashTiming: BashTiming | undefined = isV2 ? { wallSeconds: 0, calls: 0 } : undefined;
		const stageTiming = isV2 ? () => ({
			sandbox_validate_seconds: sandboxValidateSeconds,
			sandbox_preflight_seconds: sandboxPreflightSeconds,
			bash_wall_seconds: bashTiming!.wallSeconds,
			bash_calls: bashTiming!.calls,
		}) : undefined;
		const controlEvents: Array<Record<string, unknown>> = [];
		const tokenChecks: Array<Record<string, unknown>> = [];
		let dispatchedInput: number | undefined;
		let finalizing = false;
		let requiringRead = false;
		let requiredReadTurns = 0;
		let lastToolSignature = "";
		let identicalCalls = 0;
		let pendingControl: string | undefined;
		let searchTurns = 0;
		let toolInvocationAttempts = 0;
		let toolInvocations = 0;
		const model = createModel(args.modelProvider, args.model, args.openaiBaseUrl, args.contextWindow);
		const baseStreamFn =
			args.modelProvider === "mock" ? await createMockStreamFn(args.mockScript!) : createBridgeStreamFn({
				baseUrl: args.openaiBaseUrl,
				apiKey: args.openaiApiKey,
				model: args.model,
				maxTokens: DEFAULT_CONTRACT.max_model_output_tokens,
				temperature: DEFAULT_CONTRACT.generation_config.temperature,
				seed: DEFAULT_CONTRACT.generation_config.seed,
				enableThinking: DEFAULT_CONTRACT.generation_config.enable_thinking,
				contextPreflight: (currentModel, context) => {
					if (IS_UNBUDGETED || tokenCounter) return; // The provider owns context validation for unbudgeted runs.
					const estimatedInputTokens = estimateNextInputTokens(context);
					if (
						estimatedInputTokens + (DEFAULT_CONTRACT.max_model_output_tokens ?? 1024) + CONTEXT_SAFETY_TOKENS >
						currentModel.contextWindow
					) {
						throw new Error(
							`DCI_CONTEXT_WINDOW_PREFLIGHT: estimated input ${estimatedInputTokens} plus ` +
								`${DEFAULT_CONTRACT.max_model_output_tokens ?? 1024} output and ${CONTEXT_SAFETY_TOKENS} safety tokens ` +
								`exceeds model context window ${currentModel.contextWindow}`,
						);
					}
				},
			});
		const readTool = codeFiles ? createCodeReadTool(sandbox, evidence) : createReadTool(sandbox, evidence);
		const searchTools = [readTool, createBashTool(sandbox, scratch, evidence, bashTiming)];
		const guardrails = IS_UNBUDGETED ? EXECUTION_POLICY?.guardrails : undefined;
		const turnToolSignatures: string[] = [];
		let recordedAssistantRef: AssistantMessage | undefined;
		let seenCallsInTurn = 0;
		let currentTurnRepeat: RepeatLoopStatus = { kind: "none", streak: 0, cycles: 0, soft: false, hard: false };
		const agent = new Agent({
			streamFn: async (currentModel, context, options) => {
				if (tokenCounter) {
					dispatchedInput = await tokenCounter.count(context);
					const maxOutputTokens = DEFAULT_CONTRACT.max_model_output_tokens ?? 1024;
					const required = dispatchedInput + maxOutputTokens;
					const remaining = DEFAULT_CONTRACT.max_total_model_tokens! - totalModelTokens;
					tokenChecks.push({ turn: turns + 1, predicted_input: dispatchedInput, remaining_tokens: remaining,
						source: tokenCounter.source, dispatched: required <= remaining && required <= currentModel.contextWindow });
					if (required > remaining || required > currentModel.contextWindow) {
						structuredFailure = makeFailure(required > remaining ? "token_limit" : "context_overflow",
							`tokenized input ${dispatchedInput} plus output cap ${maxOutputTokens} cannot fit`);
						throw new Error(structuredFailure!.message);
					}
				}
				return baseStreamFn(currentModel, context, {
					...options, ...(finalizing ? { toolChoice: "none" as const } : {}),
				});
			},
			initialState: {
				systemPrompt: DEFAULT_CONTRACT.system_prompt,
				model,
				thinkingLevel: "off",
				tools: searchTools,
			},
			toolExecution: "sequential",
			beforeToolCall: async () => {
				const maxToolInvocations = budgetPolicy?.max_tool_invocations;
				if (maxToolInvocations !== undefined && toolInvocationAttempts > maxToolInvocations) {
					return { block: true, terminate: true, reason: "v2 tool invocation cap reached before execution" };
				}
				return undefined;
			},
			afterToolCall: async ({ assistantMessage, toolCall, result, isError }) => {
				const bashError =
					toolCall.name === "bash" &&
					!isError &&
					(["error", "terminated"] as BashResultStatus[]).includes((result.details as { status: BashResultStatus }).status);
				if (!IS_UNBUDGETED || !guardrails) {
					return bashError ? { isError: true } : undefined;
				}
				const calls = assistantMessage.content.filter((part): part is ToolCall => part.type === "toolCall");
				if (assistantMessage !== recordedAssistantRef) {
					recordedAssistantRef = assistantMessage;
					seenCallsInTurn = 0;
					const callSigs = calls.map((call) => JSON.stringify([call.name, sortJsonKeys(call.arguments)]));
					turnToolSignatures.push(JSON.stringify(callSigs));
					currentTurnRepeat = detectRepeatLoop(turnToolSignatures, guardrails);
				}
				seenCallsInTurn++;
				const isLastCallInTurn = seenCallsInTurn >= calls.length;
				const annotations: string[] = [];
				if (isLastCallInTurn) {
					if (guardrails.status_footer) {
						const currentTurn = turns + 1;
						const msgUsage = readMessageUsage(assistantMessage);
						const usedTokens = msgUsage.available ? msgUsage.value.input + msgUsage.value.output : null;
						const contextLabel = usedTokens !== null
							? `${usedTokens}/${args.contextWindow} (${Math.round((usedTokens * 100) / args.contextWindow)}%)`
							: `unknown/${args.contextWindow}`;
						annotations.push(`[status: turn=${currentTurn}/${guardrails.max_turns} | context=${contextLabel}]`);
					}
					if (currentTurnRepeat.kind === "1-cycle" && currentTurnRepeat.soft) {
						annotations.push(
							"[guardrail] Identical tool call repeated across consecutive turns without new information. Inspect the returned output, refine your search terms or parameters, or move toward your final answer.",
						);
					} else if (currentTurnRepeat.kind === "2-cycle" && currentTurnRepeat.soft) {
						annotations.push(
							"[guardrail] Alternating A-B-A-B tool call cycle detected. Stop repeating the same two calls and explore new evidence or finalize your answer.",
						);
					}
				}
				const updatedContent = annotations.length > 0 ? appendToolAnnotations(result.content, annotations) : undefined;
				if (!bashError && !updatedContent) return undefined;
				return {
					...(bashError ? { isError: true } : {}),
					...(updatedContent ? { content: updatedContent } : {}),
				};
			},
			shouldStopAfterTurn: async ({ message, context }) => {
				turns++;
				if (structuredFailure) return true;
				const currentUsage = readMessageUsage(message);
				if (!currentUsage.available && !IS_UNBUDGETED) {
					structuredFailure = makeFailure(
						"usage_unavailable",
						`model usage was missing or incomplete on assistant turn ${turns}`,
					);
					return true;
				}
				if (currentUsage.available) totalModelTokens += currentUsage.value.totalTokens;
				if (IS_UNBUDGETED && currentUsage.available) {
					trajectoryInputTokens = currentUsage.value.input;
					trajectoryOutputTokens = currentUsage.value.output;
				} else if (IS_UNBUDGETED) {
					trajectoryInputTokens = null;
					trajectoryOutputTokens = null;
					if (message.stopReason === "error") {
						structuredFailure = failureFromAgentError(message.errorMessage ?? "model returned an error without usage");
						return true;
					}
				}
				if (IS_UNBUDGETED && message.stopReason === "length") {
					structuredFailure = makeFailure(
						"agent_error",
						"assistant stop_reason=length before a valid final answer; raw model output is retained and no repair is attempted",
					);
					return true;
				}
				if (tokenCounter && dispatchedInput !== undefined) {
					Object.assign(tokenChecks[tokenChecks.length - 1], { actual_input: currentUsage.value.input,
						input_delta: currentUsage.value.input - dispatchedInput });
					if (currentUsage.value.input !== dispatchedInput) {
						structuredFailure = makeFailure("agent_error", `tokenizer/usage mismatch: predicted ${dispatchedInput}, actual ${currentUsage.value.input}`);
						return true;
					}
				}
				if (deadlineAt !== undefined && Date.now() >= deadlineAt) {
					structuredFailure = makeFailure("timeout", "sample wall deadline reached before final acceptance");
					return true;
				}
				if (DEFAULT_CONTRACT.max_model_output_tokens !== null && currentUsage.value.output > DEFAULT_CONTRACT.max_model_output_tokens) {
					structuredFailure = makeFailure("agent_error", "backend exceeded per-turn output token limit");
					return true;
				}
				if (IS_UNBUDGETED && EXECUTION_POLICY && trajectoryInputTokens !== null && trajectoryOutputTokens !== null &&
					trajectoryInputTokens + trajectoryOutputTokens >= EXECUTION_POLICY.max_trajectory_tokens) {
					structuredFailure = makeFailure(
						"token_limit",
						`final provider request input/output tokens reached trajectory limit ${EXECUTION_POLICY.max_trajectory_tokens}`,
					);
					return true;
				}
				if (!IS_UNBUDGETED && DEFAULT_CONTRACT.max_total_model_tokens !== null && totalModelTokens >= DEFAULT_CONTRACT.max_total_model_tokens) {
					structuredFailure = makeFailure(
						"token_limit",
						`cumulative model input/output tokens reached ${DEFAULT_CONTRACT.max_total_model_tokens}`,
					);
					return true;
				}
				const parsed = parseRuntimeFinal(finalAnswerFrom(context.messages), sandbox);
				if (parsed && hasBodyEvidence(evidence)) {
					// Any ID/schema repair after a completed retrieval must not restart searching.
					if (budgetPolicy || isV2) finalizing = true;
					return true;
				}
				if (IS_UNBUDGETED && !message.content.some((part) => part.type === "toolCall")) {
					finalizing = true;
					return true;
				}
				if (args.maxAgentSteps !== null && turns >= args.maxAgentSteps) {
					structuredFailure = makeFailure(
						"max_agent_steps",
						"max_agent_steps reached before an acceptable final answer",
					);
					return true;
				}
				if (finalizing) return true;
				if (IS_UNBUDGETED && guardrails) {
					const usedTokens = currentUsage.available ? currentUsage.value.input + currentUsage.value.output : null;
					const contextRatio = usedTokens !== null ? usedTokens / args.contextWindow : null;
					const contextTriggered = contextRatio !== null && contextRatio >= guardrails.context_finalize_ratio;
					const turnCapTriggered = turns >= guardrails.max_turns;
					const repeatHardTriggered = recordedAssistantRef === message && currentTurnRepeat.hard;
					if (repeatHardTriggered || contextTriggered || turnCapTriggered) {
						const reason = repeatHardTriggered
							? (currentTurnRepeat.kind === "2-cycle"
								? "repeated alternating ping-pong tool call loop"
								: "identical tool call repeated past hard limit")
							: contextTriggered
								? `context usage reached ${Math.round(contextRatio! * 100)}% of ${args.contextWindow}-token window`
								: `maximum turn limit ${guardrails.max_turns} reached`;
						const hasEvidence = hasBodyEvidence(evidence);
						if (hasEvidence && guardrails.graceful_finalization && DEFAULT_CONTRACT.graceful_final_prompt_template) {
							finalizing = true;
							pendingControl = DEFAULT_CONTRACT.graceful_final_prompt_template.replace("{reason}", reason);
							controlEvents.push({
								action: "graceful_finalize",
								reason,
								turn: turns,
								...(contextRatio !== null ? { context_ratio: Number(contextRatio.toFixed(4)) } : {}),
								...(repeatHardTriggered ? { repeat: currentTurnRepeat } : {}),
								tool_choice: "none",
							});
							return true;
						}
						const failureKind: Exclude<FailureKind, "none"> = repeatHardTriggered
							? "tool_failure"
							: contextTriggered
								? "context_overflow"
								: "max_agent_steps";
						structuredFailure = makeFailure(
							failureKind,
							hasEvidence
								? `unbudgeted guardrail stopped execution: ${reason}`
								: `unbudgeted guardrail stopped execution before a nonempty corpus read receipt: ${reason}`,
						);
						return true;
					}
				}
				if (budgetPolicy) {
					const calls = message.content.filter((part): part is ToolCall => part.type === "toolCall");
					const v2Budget = budgetPolicy.max_search_turns !== undefined;
					if (calls.length > 0 && (v2Budget || !requiringRead)) searchTurns++;
					const maxSearchTurns = budgetPolicy.max_search_turns;
					const maxToolInvocations = budgetPolicy.max_tool_invocations;
					const searchCapReached = maxSearchTurns !== undefined && searchTurns >= maxSearchTurns;
					const toolCapReached = maxToolInvocations !== undefined && toolInvocations >= maxToolInvocations;
					for (const call of calls) {
						const signature = JSON.stringify([call.name, sortJsonKeys(call.arguments)]);
						identicalCalls = signature === lastToolSignature ? identicalCalls + 1 : 1;
						lastToolSignature = signature;
					}
					const remaining = DEFAULT_CONTRACT.max_total_model_tokens! - totalModelTokens;
					const hasEvidence = hasBodyEvidence(evidence);
					const countedContext = { ...context, tools: searchTools, messages: context.messages.filter((item): item is Message =>
						item.role === "assistant" || item.role === "user" || item.role === "toolResult") };
					const forecastOptions = {
						needsRead: !hasEvidence,
						continuationPrompt: requiringRead && hasEvidence
							? budgetPolicy.resume_prompt.replace("{remaining_tokens}", String(remaining)) : "",
					};
					const forecast = tokenCounter ? await forecastTokenBudget(countedContext, budgetPolicy, tokenCounter.count,
						{ ...forecastOptions, remaining, futureToolResults: Math.max(1, calls.length) })
						: estimateBudgetReserve(countedContext, budgetPolicy, forecastOptions);
					const { nextRequest, reserve } = forecast;
					const repeating = calls.length > 0 && identicalCalls >= budgetPolicy.repeat_threshold;
					const lowBudget = remaining <= reserve;
					const remainingSeconds = deadlineAt === undefined ? null : Math.max(0, (deadlineAt - Date.now()) / 1000);
					if (toolCapReached && !hasEvidence) {
						structuredFailure = makeFailure("tool_failure", "v2 tool invocation cap reached before a nonempty corpus read receipt");
						return true;
					}
					if (v2Budget && searchCapReached && !hasEvidence) {
						structuredFailure = makeFailure("tool_failure", "v2 search assistant turn cap reached before a nonempty corpus read receipt");
						return true;
					}
					if (hasEvidence && (searchCapReached || toolCapReached)) {
						requiringRead = false;
						finalizing = true;
						const reason = searchCapReached ? "maximum search assistant turns reached" : "maximum tool invocations reached";
						pendingControl = budgetPolicy.final_prompt.replace("{reason}", reason).replace("{remaining_tokens}", String(remaining));
						controlEvents.push({ action: "finalize", reason, turn: turns, remaining_tokens: remaining,
							reserve_tokens: reserve, forecast, remaining_seconds: remainingSeconds, tool_invocations: toolInvocations,
							search_turns: searchTurns, tool_choice: "none" });
						return true;
					}
					// Time is a hard timeout only. It must not alter the search policy
					// or turn a slow first request into a forced final answer.
					if (hasEvidence && requiringRead && !lowBudget && !searchCapReached && !toolCapReached) {
						requiringRead = false;
						requiredReadTurns = 0;
						identicalCalls = 0;
						lastToolSignature = "";
						pendingControl = budgetPolicy.resume_prompt.replace("{remaining_tokens}", String(remaining));
						controlEvents.push({ action: "resume_search", reason: "required corpus read completed with budget remaining",
							turn: turns, remaining_tokens: remaining, reserve_tokens: reserve, forecast,
							remaining_seconds: remainingSeconds,
							allowed_tools: ["read", "bash"], tool_choice: "auto" });
						return true;
					}
					if (hasEvidence && (repeating || lowBudget)) {
						const reason = repeating ? "identical tool calls repeated" : LOW_BUDGET_FINAL_REASON;
						requiringRead = false;
						finalizing = true;
						pendingControl = budgetPolicy.final_prompt.replace("{reason}", reason).replace("{remaining_tokens}", String(remaining));
						controlEvents.push({ action: "finalize", reason, turn: turns, remaining_tokens: remaining, reserve_tokens: reserve, forecast,
							remaining_seconds: remainingSeconds, tool_choice: "none" });
						return true;
					}
					if (remaining <= nextRequest) {
						structuredFailure = makeFailure("token_limit", "remaining cumulative budget cannot safely fund another model request");
						return true;
					}
					if (requiringRead) {
						requiredReadTurns++;
						if (requiredReadTurns >= budgetPolicy.max_required_read_turns) {
							structuredFailure = makeFailure("tool_failure", "required read phase ended without a nonempty corpus read receipt");
						} else {
							pendingControl = budgetPolicy.read_prompt.replace("{remaining_tokens}", String(remaining));
						}
						return true;
					}
					if (!hasEvidence && (repeating || lowBudget || searchCapReached || turns >= budgetPolicy.max_search_turns_without_read)) {
						requiringRead = true;
						pendingControl = budgetPolicy.read_prompt.replace("{remaining_tokens}", String(remaining));
						controlEvents.push({ action: "require_read", reason: repeating ? "repeated_tool" : lowBudget ? "low_budget" : "search_turn_limit",
							turn: turns, remaining_tokens: remaining, reserve_tokens: reserve, forecast, remaining_seconds: remainingSeconds,
							allowed_tools: ["read"], tool_choice: "read" });
						return true;
					}
				}
				return false;
			},
		});
		const startedAt = new Date().toISOString();
		onTerminate = () => {
			structuredFailure = makeFailure("timeout", "sample deadline or termination signal reached");
			agent.abort();
		};
		process.once("SIGTERM", onTerminate);
		process.once("SIGINT", onTerminate);
		if (deadlineAt !== undefined) {
			const remainingMs = deadlineAt - Date.now();
			deadlineTimer = setTimeout(onTerminate, Math.max(1, remainingMs));
		}
		const persistTrace = () => {
			if (!trace) return;
			const messages = agent.state.messages.filter((message): message is Message =>
				message.role === "assistant" || message.role === "user" || message.role === "toolResult");
			const observedTokens = messages.reduce((sum, message) => message.role === "assistant"
				? sum + readMessageUsage(message).value.totalTokens : sum, 0);
			const trajectory = IS_UNBUDGETED && EXECUTION_POLICY ? trajectoryMeasurement(messages) : undefined;
			writeJsonAtomicSync(trace, {
				...(codeFiles ? { evaluation_track: "code" } : {}),
				schema_version: DEFAULT_CONTRACT.trajectory_schema_version,
				contract_version: DEFAULT_CONTRACT.benchmark_contract_version,
				protocol_profile: PROTOCOL_PROFILE, base_contract_sha256: CONTRACT_SHA256, control_events: controlEvents,
				token_checks: tokenChecks,
				started_at: startedAt, updated_at: new Date().toISOString(), partial: true,
				inspect_sandbox: "local", tool_sandbox: "bubblewrap",
				...(runtime ? { agent_runtime: runtime.identity } : {}),
				task_instruction: taskInstruction, failure: structuredFailure,
				usage_summary: usageSummary(messages, observedTokens), usage_by_turn: usageByTurn(messages),
				...(trajectory ? {
					execution_policy: EXECUTION_POLICY,
					...trajectory,
				} : {}),
				events, messages, body_evidence: { read_receipts: evidence.readReceipts },
				...(stageTiming ? { stage_timing: stageTiming() } : {}),
				});
		};
		persistTrace();
		agent.subscribe((event: AgentEvent) => {
			if (event.type === "tool_execution_start") {
				toolInvocationAttempts++;
				toolInvocations = budgetPolicy?.max_tool_invocations === undefined
					? toolInvocationAttempts
					: Math.min(toolInvocationAttempts, budgetPolicy.max_tool_invocations);
			}
			if (event.type === "turn_end" || event.type === "tool_execution_start" || event.type === "tool_execution_end") {
				events.push(event);
			}
			if (event.type !== "message_update") persistTrace();
		});
		const promptWithControls = async (prompt: string, repairReason?: string) => {
			let nextPrompt: string | undefined = prompt;
			while (nextPrompt && !structuredFailure) {
				pendingControl = undefined;
				if (deadlineAt !== undefined && Date.now() >= deadlineAt) {
					structuredFailure = makeFailure("timeout", "sample wall deadline reached before model request");
					break;
				}
				// Restrict execution as well as the advertised tools: a backend that
				// ignores the requested tool choice must not resume bash searches.
				agent.state.tools = finalizing ? [] : requiringRead ? [readTool] : searchTools;
				try {
					if (budgetPolicy && totalModelTokens > 0) {
						const messages = agent.state.messages.filter((item): item is Message =>
							item.role === "assistant" || item.role === "user" || item.role === "toolResult");
						const maxOutputTokens = DEFAULT_CONTRACT.max_model_output_tokens ?? 1024;
						const estimated = tokenCounter ? await tokenCounter.count({ systemPrompt: agent.state.systemPrompt,
							tools: agent.state.tools, messages: [...messages, { role: "user", content: nextPrompt, timestamp: 0 }] }) +
							maxOutputTokens : estimateNextInputTokens({ messages }, true) + Buffer.byteLength(nextPrompt, "utf8") +
							maxOutputTokens + CONTEXT_SAFETY_TOKENS;
						if (estimated > DEFAULT_CONTRACT.max_total_model_tokens! - totalModelTokens) {
							structuredFailure = makeFailure("token_limit", "remaining cumulative budget cannot safely fund finalization or repair");
							break;
						}
					}
					// A repair blocked by the deadline or token guard was not attempted.
					if (repairReason !== undefined) {
						repairReasons.push(repairReason);
						repairReason = undefined;
					}
					await agent.prompt(nextPrompt);
				} catch (error) {
					structuredFailure ??= failureFromAgentError(String(error));
				}
				nextPrompt = pendingControl;
			}
		};
		await promptWithControls(buildPrompt(query, taskInstruction));
		const assistantMessages = agent.state.messages.filter(
			(message): message is AssistantMessage => message.role === "assistant",
		);
		const unavailableUsageMessage = assistantMessages.find((message) => !readMessageUsage(message).available);
		if (!structuredFailure && unavailableUsageMessage?.stopReason === "error") {
			structuredFailure = failureFromAgentError(unavailableUsageMessage.errorMessage ?? "agent returned an error");
		}
		if (!structuredFailure && unavailableUsageMessage && !IS_UNBUDGETED) {
			structuredFailure = makeFailure("usage_unavailable", "model usage was missing or incomplete");
		}
		let finalText = finalAnswerFrom(agent.state.messages);
		let parsed = parseRuntimeFinal(finalText, sandbox);
		let finalIssue = runtimeFinalIssue(parsed, evidence, corpusIds);
		// V2 repair of a submitted answer must not reopen retrieval merely
		// because its JSON failed to parse. ID repairs already finalize above.
		if (IS_UNBUDGETED || (isV2 && hasBodyEvidence(evidence))) finalizing = true;
		while (
			!structuredFailure &&
			finalIssue &&
			(args.maxAgentSteps === null || turns < args.maxAgentSteps) &&
			repairReasons.length < DEFAULT_CONTRACT.max_final_repair_turns
		) {
			await promptWithControls(buildRepairPrompt(finalIssue, finalizing), finalIssue);
			const repairAssistantMessages = agent.state.messages.filter(
				(message): message is AssistantMessage => message.role === "assistant",
			);
			const repairUnavailableUsageMessage = repairAssistantMessages.find((message) => !readMessageUsage(message).available);
			if (!structuredFailure && repairUnavailableUsageMessage?.stopReason === "error") {
				structuredFailure = failureFromAgentError(
					repairUnavailableUsageMessage.errorMessage ?? "agent returned an error",
				);
			}
			if (!structuredFailure && repairUnavailableUsageMessage && !IS_UNBUDGETED) {
				structuredFailure = makeFailure("usage_unavailable", "model usage was missing or incomplete");
			}
			finalText = finalAnswerFrom(agent.state.messages);
			parsed = parseRuntimeFinal(finalText, sandbox);
			finalIssue = runtimeFinalIssue(parsed, evidence, corpusIds);
		}
		const acceptedParsed = !structuredFailure && parsed !== undefined && finalIssue === undefined ? parsed : undefined;
		const toolCalls = budgetPolicy?.max_tool_invocations !== undefined
			? toolInvocations
			: agent.state.messages.filter((message) => message.role === "toolResult").length;
		const failure = structuredFailure ??
			(acceptedParsed
				? null
				: makeFailure("invalid_json", finalIssue ?? "final answer did not match the DCI ranked_doc_ids JSON schema"));
		const messageSnapshot = agent.state.messages.filter(
			(message): message is Message => message.role === "assistant" || message.role === "user" || message.role === "toolResult",
		);
		const usage = usageSummary(messageSnapshot, totalModelTokens);
		const trajectory = IS_UNBUDGETED && EXECUTION_POLICY ? trajectoryMeasurement(messageSnapshot) : undefined;
		const completedAt = new Date().toISOString();
		const result = {
			pi_result_version: DEFAULT_CONTRACT.pi_final_result_version,
			contract_version: DEFAULT_CONTRACT.benchmark_contract_version,
			protocol_profile: PROTOCOL_PROFILE,
			base_contract_sha256: CONTRACT_SHA256,
			control_events: controlEvents,
			token_checks: tokenChecks,
			started_at: startedAt,
			completed_at: completedAt,
			valid_output: acceptedParsed !== undefined,
			failure_reason: failure?.message ?? null,
			failure,
			ranked_doc_ids: acceptedParsed && "ranked_doc_ids" in acceptedParsed ? acceptedParsed.ranked_doc_ids : [],
			...(codeFiles ? { evaluation_track: "code", code_output: acceptedParsed && "ranked_files" in acceptedParsed ? acceptedParsed : null } : {}),
			raw_final_text: finalText,
			agent_steps: turns,
			tool_calls: toolCalls,
			...(budgetPolicy?.max_tool_invocations !== undefined ? { tool_invocations: toolInvocations, search_turns: searchTurns } : {}),
			final_output_adapter: acceptedParsed && "adapter" in acceptedParsed ? acceptedParsed.adapter : null,
			repair_attempts: repairReasons.length,
			repair_reasons: repairReasons,
			usage_summary: usage,
			usage,
			...(trajectory ? {
				execution_policy: EXECUTION_POLICY,
				...trajectory,
			} : {}),
			...(stageTiming ? { stage_timing: stageTiming() } : {}),
			body_evidence: {
				read_files: [...evidence.bodyReadFiles].sort(),
				content_search_commands: evidence.contentSearchCommands,
				read_receipts: evidence.readReceipts,
			},
			model_provider: model.provider,
			model: model.id,
			inspect_sandbox: "local",
			tool_sandbox: "bubblewrap",
			...(runtime ? { agent_runtime: runtime.identity } : {}),
			contract: {
				benchmark_contract_version: DEFAULT_CONTRACT.benchmark_contract_version,
				task_instruction: taskInstruction,
				top_k: DEFAULT_CONTRACT.top_k,
				max_agent_steps: args.maxAgentSteps,
				context_window: args.contextWindow,
				max_total_model_tokens: DEFAULT_CONTRACT.max_total_model_tokens,
				max_final_output_tokens: DEFAULT_CONTRACT.max_final_output_tokens,
				max_model_output_tokens: DEFAULT_CONTRACT.max_model_output_tokens,
				...(EXECUTION_POLICY ? { execution_policy: EXECUTION_POLICY } : {}),
				generation_config: DEFAULT_CONTRACT.generation_config,
				...(DEFAULT_CONTRACT.candidate_pool ? { candidate_pool: DEFAULT_CONTRACT.candidate_pool } : {}),
				...(budgetPolicy ? { budget_control: budgetPolicy } : {}),
				...(DEFAULT_CONTRACT.search_policy ? { search_policy: DEFAULT_CONTRACT.search_policy } : {}),
				max_final_repair_turns: DEFAULT_CONTRACT.max_final_repair_turns,
				sample_timeout_seconds: args.timeoutSeconds,
				tool_result_max_bytes: DEFAULT_CONTRACT.tool_result_max_bytes,
				tool_allowlist: DEFAULT_CONTRACT.tool_allowlist,
				tool_sandbox: "bubblewrap",
				max_scratch_bytes: DEFAULT_CONTRACT.max_scratch_bytes,
				...(DEFAULT_CONTRACT.candidate_pool?.max_search_turns !== undefined ? {
					max_search_turns: DEFAULT_CONTRACT.candidate_pool.max_search_turns,
					max_tool_invocations: DEFAULT_CONTRACT.candidate_pool.max_tool_invocations,
				} : {}),
			},
		};
		writeJsonAtomicSync(output, result);
		if (trace) {
			writeJsonAtomicSync(
				trace,
				{
					...(codeFiles ? { evaluation_track: "code" } : {}),
					schema_version: DEFAULT_CONTRACT.trajectory_schema_version,
					argv: redactArgv(process.argv.slice(2)),
					cwd: process.cwd(),
					workspace: sandbox.workspace,
					output,
					inspect_sandbox: "local",
					tool_sandbox: "bubblewrap",
					...(runtime ? { agent_runtime: runtime.identity } : {}),
					contract_version: DEFAULT_CONTRACT.benchmark_contract_version,
					protocol_profile: PROTOCOL_PROFILE,
					base_contract_sha256: CONTRACT_SHA256,
					control_events: controlEvents,
					token_checks: tokenChecks,
					task_instruction: taskInstruction,
					started_at: startedAt,
					completed_at: completedAt,
					failure,
					usage_summary: usage,
					usage,
					...(trajectory ? {
						execution_policy: EXECUTION_POLICY,
						...trajectory,
					} : {}),
					usage_by_turn: usageByTurn(messageSnapshot),
					...(stageTiming ? { stage_timing: stageTiming() } : {}),
					body_evidence: result.body_evidence,
					events,
					messages: agent.state.messages,
					},
			);
		}
		if (!acceptedParsed) {
			console.error(`Invalid DCI final answer from ${basename(fileURLToPath(import.meta.url))}: ${finalText}`);
			process.exitCode = 2;
		}
	} finally {
		tokenCounter?.close();
		if (deadlineTimer) clearTimeout(deadlineTimer);
		if (onTerminate) { process.off("SIGTERM", onTerminate); process.off("SIGINT", onTerminate); }
		await rm(scratch, { recursive: true, force: true });
	}
}

if (resolve(process.argv[1] ?? "") === fileURLToPath(import.meta.url)) main().catch((error) => {
	console.error(error);
	process.exit(1);
});
