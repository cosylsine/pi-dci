import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { createHash } from "node:crypto";
import { chmod, cp, link, mkdtemp, mkdir, readFile, realpath, rm, symlink, writeFile } from "node:fs/promises";
import { spawn } from "node:child_process";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";
import { fauxAssistantMessage, type Context, type Model } from "@earendil-works/pi-ai";
import { appendToolAnnotations, classifyBashResult, corpusDocumentIds, createBashTool, createBridgeStreamFn, createReadTool, detectRepeatLoop, documentIdIssue, estimateBudgetReserve, parseFinalJson, parseTimeoutSeconds, parseUsage, sandboxArgs, truncate, utf8Prefix, type CorpusSandbox } from "./dci-run.ts";
import { parseAdaptedJson, parsePseudoToolCall, stripModelNoise } from "./adapters/inspect-bridge.ts";
import { parseRuntimeJson, validateRuntimeDescriptor, type FrozenRuntimeDescriptor } from "./dci-runtime.ts";

const PI_ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DCI_RUN = join(dirname(fileURLToPath(import.meta.url)), "dci-run.ts");

type MockUsage = {
	input?: number;
	output?: number;
	cacheRead?: number;
	cacheWrite?: number;
	total_tokens?: number;
	totalTokens?: number;
};
type MockStep =
	| { type: "tool_call"; name: string; arguments: Record<string, unknown>; id?: string; usage?: MockUsage }
	| { type: "tool_calls"; calls: Array<{ name: string; arguments: Record<string, unknown>; id?: string }>; usage?: MockUsage }
	| { type: "final"; text: string; usage?: MockUsage; stopReason?: "stop" | "length" };

type TraceEvent = { type?: string; toolName?: string; isError?: boolean };
type StageTiming = {
	sandbox_validate_seconds?: unknown;
	sandbox_preflight_seconds?: unknown;
	bash_wall_seconds?: unknown;
	bash_calls?: unknown;
};
type ControlEvent = { remaining_seconds?: unknown; action?: string; turn?: number; remaining_tokens?: number;
	forecast?: { finalReserve: number; requiredReadReserve: number; reserve: number } };
type RunnerResult = Record<string, unknown> & {
	failure?: { kind?: string; message?: string } | null;
	contract?: { sample_timeout_seconds?: unknown };
	execution_policy?: { mode?: unknown; max_trajectory_tokens?: unknown; sample_timeout_seconds?: unknown };
	trajectory_tokens?: unknown;
	trajectory_input_tokens?: unknown;
	trajectory_output_tokens?: unknown;
	trajectory_token_method?: unknown;
	trajectory_measurement_available?: unknown;
	token_checks?: Array<Record<string, unknown>>;
	control_events?: ControlEvent[];
	usage_summary?: {
		available?: unknown;
		input_tokens?: unknown;
		output_tokens?: unknown;
		cache_read_tokens?: unknown;
		cache_write_tokens?: unknown;
		total_tokens?: unknown;
		total_model_tokens?: unknown;
		observed_turns?: unknown;
		observed_input_tokens?: unknown;
		observed_output_tokens?: unknown;
		observed_total_tokens?: unknown;
	};
	stage_timing?: StageTiming;
	body_evidence?: { read_receipts?: unknown[] };
	agent_runtime?: Record<string, unknown>;
	trace?: {
		trajectory_tokens?: unknown;
		trajectory_input_tokens?: unknown;
		trajectory_output_tokens?: unknown;
		trajectory_token_method?: unknown;
		trajectory_measurement_available?: unknown;
		messages?: Array<{ role?: string; toolName?: string; isError?: boolean; stopReason?: string; content?: unknown }>;
		events?: TraceEvent[];
		stage_timing?: StageTiming;
		control_events?: ControlEvent[];
		usage_by_turn?: Array<Record<string, unknown>>;
		agent_runtime?: Record<string, unknown>;
	};
};

type FrozenRuntimeFixture = {
	root: string;
	rootfs: string;
	ready: string;
	descriptor: FrozenRuntimeDescriptor;
};

async function createFrozenRuntimeFixture(): Promise<FrozenRuntimeFixture> {
	const root = await mkdtemp(join(tmpdir(), "dci-frozen-runtime-test-"));
	const rootfs = join(root, "rootfs");
	const ready = join(root, "READY.json");
	await mkdir(join(rootfs, "usr/bin"), { recursive: true });
	for (const tool of ["bash", "rg"]) {
		const destination = join(rootfs, "usr/bin", tool);
		await cp(`/usr/bin/${tool}`, destination);
		await chmod(destination, 0o555);
	}
	await chmod(rootfs, 0o555);
	const hash = async (path: string) => createHash("sha256").update(await readFile(path)).digest("hex");
	const identity = {
		schema_version: "dci-agent-runtime-v1",
		mode: "frozen-rootfs",
		image_digest: `sha256:${"1".repeat(64)}`,
		platform: "linux/amd64",
		rootfs_tree_sha256: "2".repeat(64),
		tool_policy: "open",
		filesystem_policy: "dci-bwrap-frozen-ro-v1",
		runtime_policy_sha256: "3".repeat(64),
	} as const;
	await writeFile(ready, JSON.stringify({
		schema_version: "dci-rootfs-ready-v1",
		content_identity: {
			image_digest: identity.image_digest,
			platform: identity.platform,
			rootfs_tree_sha256: identity.rootfs_tree_sha256,
		},
		tools: {
			bash: { path: "usr/bin/bash", sha256: await hash(join(rootfs, "usr/bin/bash")), version: "fixture-bash" },
			rg: { path: "usr/bin/rg", sha256: await hash(join(rootfs, "usr/bin/rg")), version: "fixture-rg" },
		},
	}), { mode: 0o444 });
	return {
		root,
		rootfs,
		ready,
		descriptor: parseRuntimeJson(JSON.stringify({ identity, rootfs_path: rootfs })),
	};
}

async function runV2Mock(
	steps: MockStep[],
	timeoutSeconds: string | null = "30",
	runtime?: FrozenRuntimeDescriptor,
	deadlineAtMs?: number,
): Promise<RunnerResult> {
	const root = await mkdtemp(join(tmpdir(), "dci-v2-transcript-"));
	try {
		const workspace = join(root, "workspace");
		await mkdir(join(workspace, "corpus"), { recursive: true });
		await writeFile(join(workspace, "corpus", "doc.md"), "Relevant document body\n", "utf8");
		const query = join(root, "query.txt");
		const mock = join(root, "mock.json");
		const output = join(root, "result.json");
		const trace = join(root, "trace.json");
		await writeFile(query, "Find the relevant document", "utf8");
		await writeFile(mock, JSON.stringify(steps), "utf8");
		const environment: NodeJS.ProcessEnv = { ...process.env, DCI_PROTOCOL_PROFILE: "document-pool-v2-lite" };
		delete environment.DCI_PROTOCOL_CONTRACT_SHA256;
		delete environment.DCI_DOCUMENT_TOKEN_BUDGET;
		const timeoutArgs = timeoutSeconds === null ? [] : ["--timeout-seconds", timeoutSeconds];
		const runtimeArgs = runtime ? ["--runtime-json", JSON.stringify(runtime)] : [];
		const deadlineArgs = deadlineAtMs === undefined ? [] : ["--deadline-at-ms", String(deadlineAtMs)];
		const child = spawn(process.execPath, ["--import", "tsx", DCI_RUN,
			"--query-file", query, "--workspace", workspace, "--output", output,
			"--trace", trace, "--mock-script", mock, "--model", "mock", ...runtimeArgs, ...timeoutArgs, ...deadlineArgs],
			{ cwd: PI_ROOT, env: environment, stdio: ["ignore", "pipe", "pipe"] });
		let stdout = "";
		let stderr = "";
		child.stdout.on("data", (chunk: Buffer) => { stdout += chunk.toString("utf8"); });
		child.stderr.on("data", (chunk: Buffer) => { stderr += chunk.toString("utf8"); });
		const code = await new Promise<number>((resolve, reject) => {
			child.on("error", reject);
			child.on("close", (status) => resolve(status ?? -1));
		});
		assert.ok(code === 0 || code === 2, `unexpected runner exit ${code}: ${stderr || stdout}`);
		assert.ok(existsSync(output), `runner produced no result (${code}): ${stderr || stdout}`);
		const result = JSON.parse(await readFile(output, "utf8")) as RunnerResult;
		result.trace = JSON.parse(await readFile(trace, "utf8")) as RunnerResult["trace"];
		return result;
	} finally {
		await rm(root, { recursive: true, force: true });
	}
}

test("calibrated reserve uses observed usage and UTF-8 growth while preserving the v5 baseline", () => {
	const assistant = fauxAssistantMessage("tool call");
	assistant.usage = { ...assistant.usage, input: 5000, output: 100, totalTokens: 5100 };
	const context: Context = { messages: [
		{ role: "user", content: "already included in observed usage".repeat(1000), timestamp: 0 },
		assistant,
		{ role: "toolResult", toolCallId: "read", toolName: "read", content: [{ type: "text", text: "正文😀" }], isError: false, timestamp: 0 },
	] };
	const baseline = estimateBudgetReserve(context, { reserve_tokens: 32000 });
	const calibrated = estimateBudgetReserve(context, {
		reserve_tokens: 32000, forecast_bytes_per_token: 2, forecast_request_safety_tokens: 1024,
	});
	assert.equal(baseline.nextInput, 5110);
	assert.equal(baseline.reserve, 73762);
	assert.equal(calibrated.nextInput, 5105);
	assert.equal(calibrated.reserve, 44531);
	assert.ok(baseline.reserve > 60000 && calibrated.reserve < 60000);
	assert.equal(estimateBudgetReserve({ messages: [] }, {
		reserve_tokens: 32000, forecast_bytes_per_token: 2, forecast_request_safety_tokens: 1024,
	}).reserve, 32000);
	for (const ratio of [0, -1, Number.NaN]) {
		assert.throws(() => estimateBudgetReserve(context, { reserve_tokens: 32000, forecast_bytes_per_token: ratio }));
	}
});

test("timeout parser accepts unlimited aliases and preserves positive limits", () => {
	assert.equal(parseTimeoutSeconds(undefined, null, true), null);
	assert.equal(parseTimeoutSeconds("none", 600, true), null);
	assert.equal(parseTimeoutSeconds("NULL", 600, true), null);
	assert.equal(parseTimeoutSeconds("12.5", null, true), 12.5);
	assert.equal(parseTimeoutSeconds(undefined, 600, false), 600);
	assert.throws(() => parseTimeoutSeconds("none", 600, false), /must be positive$/);
	assert.throws(() => parseTimeoutSeconds(true, 600, true), /positive or none/);
	assert.throws(() => parseTimeoutSeconds("0", 600, true), /positive or none/);
});

test("usage normalization keeps explicit logical totals and rejects invalid totals", () => {
	const cached = parseUsage({
		prompt_tokens: 200,
		completion_tokens: 100,
		total_tokens: 1100,
		prompt_tokens_details: { cached_tokens: 800 },
	});
	assert.equal(cached.available, true);
	assert.equal(cached.value.input + cached.value.output, cached.value.totalTokens);
	assert.deepEqual(cached.value, {
		input: 1000,
		output: 100,
		cacheRead: 800,
		cacheWrite: 0,
		totalTokens: 1100,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
	});
	assert.equal(parseUsage({ prompt_tokens: 10, completion_tokens: 2, total_tokens: 12 }).value.totalTokens, 12);
	assert.equal(parseUsage({ prompt_tokens: 10, completion_tokens: 2 }).value.totalTokens, 12);
	for (const total_tokens of [null, "1100", -1, 11, 1.5, Number.NaN]) {
		assert.equal(parseUsage({ prompt_tokens: 10, completion_tokens: 2, total_tokens }).available, false);
	}
});

test("read accepts exact corpus filenames without decoding or opening paths outside corpus", async () => {
	const workspace = await mkdtemp(join(tmpdir(), "dci-path-test-"));
	try {
		const corpus = join(workspace, "corpus");
		await mkdir(corpus);
		await writeFile(join(corpus, "report.md.md"), "Inside corpus");
		await writeFile(join(workspace, "report.md.md"), "Outside corpus");
		await writeFile(join(corpus, "a%252Fb.md"), "Literal encoded filename");
		await writeFile(join(corpus, "%2E%2E%2Foutside.md"), "Literal traversal-like ID");
		await writeFile(join(workspace, "outside.md"), "Outside secret");
		await symlink(join(workspace, "outside.md"), join(corpus, "symlink.md"));
		await link(join(workspace, "outside.md"), join(corpus, "hardlink.md"));
		const evidence = { bodyReadFiles: new Set<string>(), contentSearchCommands: [], readReceipts: [] };
		const tool = createReadTool({ workspace, corpus, bwrap: "/unused" }, evidence);
		for (const path of ["report.md.md", "./report.md.md", "corpus/report.md.md", "/workspace/corpus/report.md.md"]) {
			const result = await tool.execute("read", { path });
			assert.deepEqual(result.content, [{ type: "text", text: '{"doc_id":"report.md"}\nInside corpus' }]);
		}
		for (const path of ["../outside.md", "corpus/../../outside.md", "/workspace/corpus/../outside.md", join(workspace, "outside.md")]) {
			await assert.rejects(tool.execute("read", { path }), /Path escapes corpus/);
		}
		await assert.rejects(tool.execute("read", { path: "symlink.md" }), /Symlinks are not allowed/);
		await assert.rejects(tool.execute("read", { path: "hardlink.md" }), /without hard links/);
		await assert.rejects(tool.execute("read", { path: "missing.md" }), /Copy the exact filename/);
		await tool.execute("read", { path: "a%252Fb.md" });
		await tool.execute("read", { path: "%2E%2E%2Foutside.md" });
		assert.equal(evidence.readReceipts.length, 6);
	} finally {
		await rm(workspace, { recursive: true, force: true });
	}
});

test("final parsing preserves exact original IDs, including percent signs and suffixes", () => {
	for (const id of ["report.md", "a%2Fb", "100%", ".md", "路径/😀", "<think>literal</think>"]) {
		assert.deepEqual(parseFinalJson(JSON.stringify({ ranked_doc_ids: [id] }))?.ranked_doc_ids, [id]);
	}
	for (const value of [[], [""], ["x", "x"], Array(11).fill("x"), [1]]) {
		assert.equal(parseFinalJson(JSON.stringify({ ranked_doc_ids: value })), undefined);
	}
	assert.equal(parseFinalJson('{"ranked_doc_ids":["x"],"extra":1}'), undefined);
	assert.equal(parseFinalJson('{"top_documents":["report.md"]}')?.adapter, "top_documents_to_ranked_doc_ids");
	assert.deepEqual(parseFinalJson('<think>reasoning</think>{"ranked_doc_ids":["<think>literal</think>"]}')?.ranked_doc_ids, ["<think>literal</think>"]);
});

test("final parsing accepts one complete JSON fence and rejects surrounding prose or extra fences", () => {
	const fenced = "```json\n{\"ranked_doc_ids\":[\"doc\"]}\n```";
	assert.deepEqual(parseFinalJson(fenced), { ranked_doc_ids: ["doc"], adapter: "json_code_fence" });
	assert.deepEqual(parseFinalJson(`<think>brief</think>\n${fenced}`), { ranked_doc_ids: ["doc"], adapter: "json_code_fence" });
	assert.deepEqual(parseFinalJson("```json\r\n{\"top_documents\":[\"doc\"]}\r\n```"), {
		ranked_doc_ids: ["doc"], adapter: "json_code_fence+top_documents_to_ranked_doc_ids",
	});
	for (const text of [
		`Here is the answer:\n${fenced}`,
		`${fenced}\nAdditional text`,
		"```\n{\"ranked_doc_ids\":[\"doc\"]}\n```",
		"```json\n{\"ranked_doc_ids\":[\"doc\"]}\n```\n```json\n{\"ranked_doc_ids\":[\"doc\"]}\n```",
		"```json\n{\"ranked_doc_ids\":[\"doc\"],\"extra\":true}\n```",
	]) assert.equal(parseFinalJson(text), undefined);
});

test("inspect bridge adapter strips only outer model noise and recognizes pseudo tool calls", () => {
	const source = '<think>reasoning</think>\n{"ranked_doc_ids":["<think>literal</think>"]}';
	assert.equal(stripModelNoise(source), '{"ranked_doc_ids":["<think>literal</think>"]}');
	assert.deepEqual(parseAdaptedJson(source), { ranked_doc_ids: ["<think>literal</think>"] });
	const call = parsePseudoToolCall('<think>reasoning</think>{"name":"read","arguments":{"path":"doc.md"}}');
	assert.equal(call?.type, "toolCall");
	assert.equal(call?.name, "read");
	assert.deepEqual(call?.arguments, { path: "doc.md" });
	assert.equal(parsePseudoToolCall('{"name":"write","arguments":{}}'), undefined);
});

test("UTF-8 output cap counts bytes and never slices a code point", () => {
	assert.equal(utf8Prefix("a😀é", 5), "a😀");
	assert.equal(utf8Prefix("a😀é", 4), "a");
	for (const text of ["a".repeat(40000), "é".repeat(20000), "中文😀".repeat(9000)]) {
		const output = truncate(text);
		assert.ok(Buffer.byteLength(output) <= 20000);
		assert.ok(output.endsWith("\n[truncated]"));
		assert.ok(!output.includes("�"));
	}
});

test("ID membership preserves canonical suffixes and percent escapes, and diagnoses filename aliases", () => {
	const ids = corpusDocumentIds(["report.md.md", "a%252Fb.md", "100%25.md", "l%27exemple.md", "doc.md"]);
	for (const id of ["report.md", "a%2Fb", "100%", "l'exemple", "doc"]) {
		assert.equal(documentIdIssue({ ranked_doc_ids: [id] }, ids), undefined);
	}
	for (const [alias, id] of [["report.md.md", "report.md"], ["a%252Fb", "a%2Fb"], ["l%27exemple", "l'exemple"], ["doc.md", "doc"]]) {
		assert.ok(documentIdIssue({ ranked_doc_ids: [alias] }, ids)?.includes(JSON.stringify({ submitted: alias, doc_id: id })));
	}
	assert.ok(documentIdIssue({ ranked_doc_ids: ["invented"] }, ids)?.includes("Unknown original document IDs"));
	assert.throws(() => corpusDocumentIds(["invalid%.md"]));
	const collision = corpusDocumentIds(["doc.md", "doc.md.md"]);
	assert.equal(documentIdIssue({ ranked_doc_ids: ["doc.md"] }, collision), undefined);
});

test("only visible nonempty reads create receipts; offsets count Unicode code points", async () => {
	const workspace = await mkdtemp(join(tmpdir(), "dci-read-test-"));
	try {
		const corpus = join(workspace, "corpus");
		await mkdir(corpus);
		await writeFile(join(corpus, "doc.md"), "A😀é正文");
		await writeFile(join(corpus, "blank.md"), " ".repeat(30000) + "hidden");
		const evidence = { bodyReadFiles: new Set<string>(), contentSearchCommands: [], readReceipts: [] };
		const tool = createReadTool({ workspace, corpus, bwrap: "/unused" }, evidence);
		await tool.execute("directory", { path: "/workspace/corpus" });
		await tool.execute("beyond-eof", { path: "/workspace/corpus/doc.md", offset: 99 });
		await tool.execute("blank", { path: "/workspace/corpus/blank.md", limit: 40000 });
		assert.equal(evidence.readReceipts.length, 0);
		const result = await tool.execute("content", { path: "/workspace/corpus/doc.md", offset: 1, limit: 2 });
		assert.deepEqual(result.content, [{ type: "text", text: '{"doc_id":"doc"}\n😀é' }]);
		assert.deepEqual(evidence.readReceipts, [{
			path: "/workspace/corpus/doc.md", doc_id: "doc", offset_codepoints: 1, returned_codepoints: 2,
			returned_bytes: 6, content_sha256: createHash("sha256").update("😀é").digest("hex"),
		}]);
		const capped = await tool.execute("capped", { path: "/workspace/corpus/blank.md", limit: 40000 });
		assert.ok(Buffer.byteLength(capped.content[0].type === "text" ? capped.content[0].text : "") <= 20000);
		assert.equal(evidence.readReceipts.length, 1); // ID metadata alone is not body evidence.
	} finally {
		await rm(workspace, { recursive: true, force: true });
	}
});

test("Bash preserves stdout and stderr while exposing exit status", async () => {
	assert.equal(classifyBashResult(1, ""), "nonzero_exit");
	assert.equal(classifyBashResult(2, ""), "error");
	assert.equal(classifyBashResult(-1, ""), "error");
	assert.equal(classifyBashResult(1, "[timeout exceeded; process terminated]"), "terminated");

	const root = await mkdtemp(join(tmpdir(), "dci-bash-result-test-"));
	try {
		const workspace = join(root, "workspace");
		const corpus = join(workspace, "corpus");
		const scratch = join(root, "scratch");
		const fakeBwrap = join(root, "fake-bwrap");
		await mkdir(corpus, { recursive: true });
		await mkdir(join(scratch, "tmp"), { recursive: true });
		await writeFile(fakeBwrap, "#!/bin/bash\ncommand=\"${!#}\"\nexec /bin/bash -c \"$command\"\n", "utf8");
		await chmod(fakeBwrap, 0o755);
		const evidence = { bodyReadFiles: new Set<string>(), contentSearchCommands: [], readReceipts: [] };
		const tool = createBashTool({ workspace, corpus, bwrap: fakeBwrap }, scratch, evidence);
		const result = await tool.execute("bash-result", { command: "printf OUT; printf ERR >&2; exit 1" });
		const text = result.content[0]?.type === "text" ? result.content[0].text : "";
		assert.match(text, /OUT/);
		assert.match(text, /STDERR:\nERR/);
		assert.match(text, /exit_code=1/);
		assert.match(text, /status=nonzero_exit/);
		assert.deepEqual(result.details, { exitCode: 1, status: "nonzero_exit", bodyEvidence: false });
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("v2 keeps grep no-match nonfatal and marks real Bash failures without dropping output", {
	skip: !existsSync("/usr/bin/bwrap"),
}, async () => {
	const noMatch = await runV2Mock([
		{ type: "tool_call", name: "bash", arguments: { command: "grep -q absent /workspace/corpus/doc.md" }, usage: { input: 10, output: 1 } },
		{ type: "tool_call", name: "read", arguments: { path: "doc.md" }, usage: { input: 10, output: 1 } },
		{ type: "final", text: JSON.stringify({ ranked_doc_ids: ["doc"] }), usage: { input: 10, output: 1 } },
	]);
	assert.equal(noMatch.valid_output, true);
	const noMatchEvent = noMatch.trace?.events?.find((event) => event.type === "tool_execution_end" && event.toolName === "bash");
	assert.equal(noMatchEvent?.isError, false);
	const noMatchResult = noMatch.trace?.messages?.find((message) => message.role === "toolResult" && message.toolName === "bash");
	assert.equal(noMatchResult?.isError, false);
	assert.match(JSON.stringify(noMatchResult), /status=nonzero_exit/);
	assert.match(JSON.stringify(noMatchResult), /stdout\/stderr empty/);

	const failure = await runV2Mock([
		{ type: "tool_call", name: "bash", arguments: { command: "printf OUT; printf ERR >&2; exit 7" }, usage: { input: 10, output: 1 } },
		{ type: "tool_call", name: "read", arguments: { path: "doc.md" }, usage: { input: 10, output: 1 } },
		{ type: "final", text: JSON.stringify({ ranked_doc_ids: ["doc"] }), usage: { input: 10, output: 1 } },
	]);
	assert.equal(failure.valid_output, true);
	const failureEvent = failure.trace?.events?.find((event) => event.type === "tool_execution_end" && event.toolName === "bash");
	assert.equal(failureEvent?.isError, true);
	const failureResult = failure.trace?.messages?.find((message) => message.role === "toolResult" && message.toolName === "bash");
	assert.equal(failureResult?.isError, true);
	assert.match(JSON.stringify(failureResult), /OUT/);
	assert.match(JSON.stringify(failureResult), /STDERR:\\nERR/);
});

test("bridge sends canonical generation parameters, preserves length stop, and cancels HTTP", async () => {
	const requests: Record<string, unknown>[] = [];
	let holdRequest = false;
	const server = createServer(async (request, response) => {
		const chunks: Buffer[] = [];
		for await (const chunk of request) chunks.push(Buffer.from(chunk));
		requests.push(JSON.parse(Buffer.concat(chunks).toString("utf8")));
		if (holdRequest) return;
		response.setHeader("content-type", "application/json");
		response.end(JSON.stringify({ choices: [{ message: { content: "truncated" }, finish_reason: "length" }], usage: { prompt_tokens: 10, completion_tokens: 2 } }));
	});
	await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
	try {
		const address = server.address();
		assert.ok(address && typeof address !== "string");
		const args = {
			preflightOnly: false, queryFile: "", workspace: "", output: "", modelProvider: "bridge" as const,
			openaiBaseUrl: `http://127.0.0.1:${address.port}/v1`, openaiApiKey: "test", model: "mock",
			maxAgentSteps: 10, contextWindow: 65536, timeoutSeconds: 10,
		};
		const model: Model<"openai-completions"> = { id: "mock", name: "mock", baseUrl: args.openaiBaseUrl, provider: "mock", api: "openai-completions", reasoning: false, input: ["text"], cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }, contextWindow: 65536, maxTokens: 1024 };
		const streamFn = createBridgeStreamFn({
			baseUrl: args.openaiBaseUrl, apiKey: args.openaiApiKey, model: args.model,
			maxTokens: 1024, temperature: 0, seed: 0, enableThinking: false,
		});
		const stream = await streamFn(model, { messages: [] }, { signal: AbortSignal.timeout(5000) });
		assert.equal((await stream.result()).stopReason, "length");
		assert.equal(requests[0].max_tokens, 1024);
		assert.equal(requests[0].temperature, 0);
		assert.equal(requests[0].seed, 0);
		holdRequest = true;
		const controller = new AbortController();
		const pending = await streamFn(model, { messages: [] }, { signal: controller.signal });
		setTimeout(() => controller.abort(), 100);
		assert.equal((await pending.result()).stopReason, "error");
	} finally {
		server.closeAllConnections();
		await new Promise<void>((resolve, reject) => server.close((error) => error ? reject(error) : resolve()));
	}
});

test("bridge adapter blocks disabled tools and normalizes pseudo tool responses", async () => {
	const responses = [
		{
			choices: [{ message: {
				content: "ignored",
				tool_calls: [{ id: "late", function: { name: "read", arguments: '{"path":"doc.md"}' } }],
			}, finish_reason: "length" }],
			usage: { prompt_tokens: 10, completion_tokens: 2 },
		},
		{
			choices: [{ message: { content: '<think>reasoning</think>{"name":"read","arguments":{"path":"doc.md"}}' }, finish_reason: "stop" }],
			usage: { prompt_tokens: 10, completion_tokens: 2 },
		},
		{
			choices: [{ message: { content: '<tool_call><function=read><parameter=path>doc.md</parameter></function></tool_call>' }, finish_reason: "stop" }],
			usage: { prompt_tokens: 10, completion_tokens: 2 },
		},
	];
	let responseIndex = 0;
	const requests: Record<string, unknown>[] = [];
	const server = createServer(async (request, response) => {
		const chunks: Buffer[] = [];
		for await (const chunk of request) chunks.push(Buffer.from(chunk));
		requests.push(JSON.parse(Buffer.concat(chunks).toString("utf8")));
		response.setHeader("content-type", "application/json");
		response.end(JSON.stringify(responses[responseIndex++]));
	});
	await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
	try {
		const address = server.address();
		assert.ok(address && typeof address !== "string");
		const config = {
			baseUrl: `http://127.0.0.1:${address.port}/v1`, apiKey: "test", model: "mock",
			maxTokens: 1024, temperature: 0, seed: 0, enableThinking: false,
		};
		const model: Model<"openai-completions"> = {
			id: "mock", name: "mock", baseUrl: config.baseUrl, provider: "mock", api: "openai-completions",
			reasoning: false, input: ["text"], cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			contextWindow: 65536, maxTokens: 1024,
		};
		const disabled = await createBridgeStreamFn(config)(model, { messages: [] }, { toolChoice: "none" });
		const disabledMessage = await disabled.result();
		assert.equal(disabledMessage.stopReason, "length");
		assert.equal(disabledMessage.content.find((part) => part.type === "toolCall"), undefined);
		assert.match(disabledMessage.content[0]?.type === "text" ? disabledMessage.content[0].text : "", /blocked_tool_calls/);

		const pseudo = await createBridgeStreamFn(config)(model, { messages: [] });
		const pseudoMessage = await pseudo.result();
		assert.equal(pseudoMessage.stopReason, "toolUse");
		const pseudoTool = pseudoMessage.content.find((part) => part.type === "toolCall");
		assert.equal(pseudoTool?.type, "toolCall");
		if (pseudoTool?.type === "toolCall") assert.deepEqual(pseudoTool.arguments, { path: "doc.md" });

		const xml = await createBridgeStreamFn(config)(model, { messages: [] }, { toolChoice: "none" });
		const xmlMessage = await xml.result();
		assert.equal(xmlMessage.content.find((part) => part.type === "toolCall"), undefined);
		assert.match(xmlMessage.content[0]?.type === "text" ? xmlMessage.content[0].text : "", /<tool_call>/);
		for (const index of [0, 2]) {
			assert.equal(requests[index].tool_choice, "none");
			assert.deepEqual(requests[index].tools, []);
		}
	} finally {
		server.closeAllConnections();
		await new Promise<void>((resolve, reject) => server.close((error) => error ? reject(error) : resolve()));
	}
});

test("bridge preserves Inspect cached prompt totals in the assistant usage", async () => {
	const server = createServer(async (_request, response) => {
		response.setHeader("content-type", "application/json");
		response.end(JSON.stringify({
			choices: [{ message: { content: "cached response" }, finish_reason: "stop" }],
			usage: { prompt_tokens: 200, completion_tokens: 100, total_tokens: 1100, prompt_tokens_details: { cached_tokens: 800 } },
		}));
	});
	await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
	try {
		const address = server.address();
		assert.ok(address && typeof address !== "string");
		const args = {
			preflightOnly: false, queryFile: "", workspace: "", output: "", modelProvider: "bridge" as const,
			openaiBaseUrl: `http://127.0.0.1:${address.port}/v1`, openaiApiKey: "test", model: "mock",
			maxAgentSteps: 10, contextWindow: 65536, timeoutSeconds: 10,
		};
		const model: Model<"openai-completions"> = {
			id: "mock", name: "mock", baseUrl: args.openaiBaseUrl, provider: "mock", api: "openai-completions",
			reasoning: false, input: ["text"], cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			contextWindow: 65536, maxTokens: 1024,
		};
		const stream = await createBridgeStreamFn({
			baseUrl: args.openaiBaseUrl, apiKey: args.openaiApiKey, model: args.model,
			maxTokens: 1024, temperature: 0, seed: 0, enableThinking: false,
		})(
			model,
			{ messages: [] },
			{ signal: AbortSignal.timeout(5000) },
		);
		const message = await stream.result();
		assert.equal(message.usage.input, 1000);
		assert.equal(message.usage.output, 100);
		assert.equal(message.usage.cacheRead, 800);
		assert.equal(message.usage.totalTokens, 1100);
	} finally {
		server.closeAllConnections();
		await new Promise<void>((resolve, reject) => server.close((error) => error ? reject(error) : resolve()));
	}
});

test("bridge leaves max_tokens out when unbudgeted generation is unbounded", async () => {
	let requestBody: Record<string, unknown> | undefined;
	const server = createServer(async (request, response) => {
		const chunks: Buffer[] = [];
		for await (const chunk of request) chunks.push(Buffer.from(chunk));
		requestBody = JSON.parse(Buffer.concat(chunks).toString("utf8")) as Record<string, unknown>;
		response.setHeader("content-type", "application/json");
		response.end(JSON.stringify({
			choices: [{ message: { content: "ok" }, finish_reason: "stop" }],
			usage: { prompt_tokens: 100, completion_tokens: 2048, total_tokens: 2148 },
		}));
	});
	await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
	try {
		const address = server.address();
		assert.ok(address && typeof address !== "string");
		const model: Model<"openai-completions"> = {
			id: "inspect", name: "inspect", baseUrl: `http://127.0.0.1:${address.port}/v1`, provider: "inspect-bridge", api: "openai-completions",
			reasoning: false, input: ["text"], cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			contextWindow: 65536, maxTokens: 1024,
		};
		const stream = await createBridgeStreamFn({
			baseUrl: model.baseUrl, apiKey: "test", model: model.id,
			maxTokens: null, temperature: 0, seed: 0, enableThinking: false,
		})(model, { messages: [] });
		const message = await stream.result();
		assert.equal(message.usage.output, 2048);
		assert.ok(requestBody);
		assert.equal(Object.hasOwn(requestBody!, "max_tokens"), false);
	} finally {
		server.closeAllConnections();
		await new Promise<void>((resolve, reject) => server.close((error) => error ? reject(error) : resolve()));
	}
});

test("explicit totals remain descriptive while trajectory uses only the final request", async () => {
	const cached = fauxAssistantMessage("cached response");
	cached.usage = {
		...cached.usage,
		input: 1000,
		output: 100,
		cacheRead: 800,
		totalTokens: 1100,
	};
	assert.equal(estimateBudgetReserve({ messages: [cached] }, { reserve_tokens: 0 }).nextInput, 1100);

	const result = await runV2Mock([
		{
			type: "tool_call",
			name: "read",
			arguments: { path: "doc.md" },
			usage: { input: 100, output: 1, cacheRead: 11899, total_tokens: 12000 },
		},
		{
			type: "final",
			text: JSON.stringify({ ranked_doc_ids: ["doc"] }),
			usage: { input: 100, output: 1, cacheRead: 19899, total_tokens: 20000 },
		},
	]);
	assert.equal(result.valid_output, true);
	assert.equal(result.failure, null);
	assert.equal(result.usage_summary?.input_tokens, 31998);
	assert.equal(result.usage_summary?.output_tokens, 2);
	assert.equal(result.usage_summary?.total_tokens, 32000);
	assert.equal(result.usage_summary?.total_model_tokens, 32000);
	assert.equal(result.trajectory_tokens, 20000);
	assert.equal(result.trajectory_input_tokens, 19999);
	assert.equal(result.trajectory_output_tokens, 1);
	assert.equal(result.trajectory_token_method, "final_request_input_plus_output");
	assert.equal(result.trajectory_measurement_available, true);
	assert.deepEqual(result.control_events, []);
	assert.deepEqual(result.token_checks, []);
	assert.deepEqual(result.trace?.usage_by_turn?.map((turn) => turn.total_tokens), [12000, 20000]);
});

test("frozen runtime validates the descriptor, READY identity, and tool hashes", {
	skip: !existsSync("/usr/bin/bash") || !existsSync("/usr/bin/rg"),
}, async () => {
	const fixture = await createFrozenRuntimeFixture();
	try {
		const validated = validateRuntimeDescriptor(fixture.descriptor);
		assert.equal(validated.rootfs_path, await realpath(fixture.rootfs));
		const ready = JSON.parse(await readFile(fixture.ready, "utf8")) as Record<string, unknown>;
		const readyIdentity = ready.content_identity as Record<string, unknown>;
		await chmod(fixture.rootfs, 0o755);
		assert.throws(() => validateRuntimeDescriptor(fixture.descriptor), /must be read-only/);
		await chmod(fixture.rootfs, 0o555);
		await chmod(fixture.ready, 0o644);
		assert.throws(() => validateRuntimeDescriptor(fixture.descriptor), /READY.json must be read-only/);
		await chmod(fixture.ready, 0o444);
		readyIdentity.rootfs_tree_sha256 = "4".repeat(64);
		await writeFile(fixture.ready, JSON.stringify(ready));
		assert.throws(() => validateRuntimeDescriptor(fixture.descriptor), /content_identity does not match/);
		readyIdentity.rootfs_tree_sha256 = fixture.descriptor.identity.rootfs_tree_sha256;
		await writeFile(fixture.ready, JSON.stringify(ready));
		await writeFile(join(fixture.rootfs, "usr/bin/rg"), Buffer.concat([
			await readFile(join(fixture.rootfs, "usr/bin/rg")), Buffer.from("\0"),
		]));
		assert.throws(() => validateRuntimeDescriptor(fixture.descriptor), /hash does not match/);
	} finally {
		await rm(fixture.root, { recursive: true, force: true });
	}
});

test("frozen runtime rejects malformed identity and non-absolute rootfs paths", () => {
	const identity = {
		schema_version: "dci-agent-runtime-v1",
		mode: "host-tools",
		image_digest: `sha256:${"1".repeat(64)}`,
		platform: "linux/amd64",
		rootfs_tree_sha256: "2".repeat(64),
		tool_policy: "open",
		filesystem_policy: "dci-bwrap-frozen-ro-v1",
		runtime_policy_sha256: "3".repeat(64),
	};
	assert.throws(() => parseRuntimeJson(JSON.stringify({ identity, rootfs_path: "/tmp/rootfs" })), /identity.mode/);
	identity.mode = "frozen-rootfs";
	assert.throws(() => parseRuntimeJson(JSON.stringify({ identity, rootfs_path: "relative/rootfs" })), /absolute/);
});

test("frozen sandbox mounts the rootfs and scratch tmp while host mode keeps legacy mounts", {
	skip: !existsSync("/usr/bin/bash") || !existsSync("/usr/bin/rg"),
}, async () => {
	const fixture = await createFrozenRuntimeFixture();
	try {
		const validated = validateRuntimeDescriptor(fixture.descriptor);
		const scratch = join(fixture.root, "scratch");
		const baseSandbox = {
			workspace: join(fixture.root, "workspace"),
			corpus: join(fixture.root, "workspace/corpus"),
			bwrap: "/usr/bin/bwrap",
			rg: "/usr/bin/rg",
		} satisfies CorpusSandbox;
		const frozen = sandboxArgs({ ...baseSandbox, runtime: validated }, scratch, "true");
		const frozenRootBind = frozen.indexOf("--ro-bind");
		assert.equal(frozen[frozenRootBind + 1], validated.rootfs_path);
		assert.equal(frozen[frozenRootBind + 2], "/");
		assert.ok(!frozen.some((value, index) => value === "/usr/bin" && frozen[index - 1] === "--ro-bind"));
		assert.ok(frozen.includes(join(scratch, "tmp")));
		assert.equal(frozen[frozen.indexOf("TMPDIR") + 1], "/tmp");
		assert.equal(frozen[frozen.indexOf("PATH") + 1], "/usr/bin:/bin");

		const host = sandboxArgs({ ...baseSandbox, runtime: undefined }, scratch, "true");
		assert.ok(host.some((value, index) => value === "/usr/bin" && host[index - 1] === "--ro-bind"));
		assert.ok(host.some((value, index) => value === "/usr/bin/rg" && host[index - 1] === "--ro-bind"));
		assert.equal(host[host.indexOf("TMPDIR") + 1], "/scratch/tmp");
	} finally {
		await rm(fixture.root, { recursive: true, force: true });
	}
});

test("v2 frozen rootfs runs rootfs tools and preserves read evidence", {
	skip: !process.env.DCI_TEST_FROZEN_RUNTIME_JSON || !existsSync("/usr/bin/bwrap"),
}, async () => {
	const runtime = parseRuntimeJson(process.env.DCI_TEST_FROZEN_RUNTIME_JSON!);
	const result = await runV2Mock([
		{ type: "tool_call", name: "bash", arguments: { command: "rg -q Relevant /workspace/corpus/doc.md && touch /tmp/probe && test -f /scratch/tmp/probe" }, usage: { input: 10, output: 1 } },
		{ type: "tool_call", name: "read", arguments: { path: "doc.md" }, usage: { input: 10, output: 1 } },
		{ type: "final", text: JSON.stringify({ ranked_doc_ids: ["doc"] }), usage: { input: 10, output: 1 } },
	], "30", runtime);
	assert.equal(result.valid_output, true);
	assert.deepEqual(result.agent_runtime, runtime.identity);
	assert.deepEqual(result.trace?.agent_runtime, runtime.identity);
	assert.equal(result.body_evidence?.read_receipts?.length, 1);
});

test("v2 looks ahead through another search, tool growth, final and repair prompts", () => {
	const assistant = fauxAssistantMessage("read");
	assistant.usage = { ...assistant.usage, input: 5000, output: 100, totalTokens: 5100 };
	const context: Context = { messages: [
		assistant,
		{ role: "toolResult", toolCallId: "read", toolName: "read", content: [{ type: "text", text: "正文😀" }], isError: false, timestamp: 0 },
	] };
	const policy = { reserve_tokens: 0, dynamic_reserve: true,
		final_prompt: "final 正文", final_repair_prompt: "repair", read_prompt: "read" };
	const forecast = estimateBudgetReserve(context, policy);
	assert.equal(forecast.nextInput, 5110);
	const final = 5110 + Buffer.byteLength(policy.final_prompt) + 1024 + 4096;
	const repair = final + 1024 + Buffer.byteLength(policy.final_repair_prompt);
	assert.equal(forecast.finalReserve, final + repair);
	assert.equal(forecast.reserve, forecast.nextRequest + final + repair + 2 * (1024 + forecast.toolGrowth));
	// The old condition allowed a search here although its subsequent final/repair could not fit.
	assert.ok(forecast.finalReserve! < 36325);
	assert.ok(forecast.reserve > 36325);
	const unread = estimateBudgetReserve(context, policy, { needsRead: true });
	assert.equal(unread.reserve, forecast.nextRequest + unread.requiredReadReserve! + 3 * (1024 + forecast.toolGrowth));
	assert.ok(unread.reserve > forecast.reserve);
	const resumed = estimateBudgetReserve(context, policy, { continuationPrompt: "resume" });
	assert.equal(resumed.reserve - forecast.reserve, 3 * Buffer.byteLength("resume"));
	const diagnostic = documentIdIssue({ ranked_doc_ids: ["unknown".repeat(1000)] }, corpusDocumentIds(["doc.md"]))!;
	assert.equal(Buffer.byteLength(diagnostic), 4000);
	const rendered = estimateBudgetReserve(context, { ...policy,
		final_prompt: "final {reason}", final_repair_prompt: "repair {reason}", read_prompt: "read {remaining_tokens}" });
	const finalBytes = Buffer.byteLength("final remaining budget reserved for final submission");
	assert.equal(rendered.finalReserve, 2 * (5110 + finalBytes + 5120) + 1024 + Buffer.byteLength(`repair ${diagnostic}`));
});

test("unbudgeted repairs a natural final without reopening tools", {
	skip: !existsSync("/usr/bin/bwrap"),
}, async () => {
	const result = await runV2Mock([
		{ type: "tool_call", name: "read", arguments: { path: "doc.md", limit: 3 }, usage: { input: 12000, output: 1 } },
		{ type: "tool_call", name: "read", arguments: { path: "doc.md" }, usage: { input: 13000, output: 1 } },
		{ type: "final", text: '<tool_call><function=bash><parameter=command>echo unwanted</parameter></function></tool_call>', usage: { input: 14000, output: 100 } },
		{ type: "final", text: '{"ranked_doc_ids":["doc"]}', usage: { input: 15000, output: 10 } },
	]);
	assert.equal(result.valid_output, true);
	assert.equal(result.agent_steps, 4);
	assert.equal(result.repair_attempts, 1);
	assert.equal(result.tool_calls, 2);
	assert.equal(result.trace?.events?.filter((event) => event.type === "tool_execution_start" && event.toolName === "bash").length, 0);
	assert.deepEqual(result.trace?.control_events, []);
});

test("unbudgeted accepts a fenced final while preserving raw text and adapter metadata", {
	skip: !existsSync("/usr/bin/bwrap"),
}, async () => {
	const raw = "```json\n{\"ranked_doc_ids\":[\"doc\"]}\n```";
	const result = await runV2Mock([
		{ type: "tool_call", name: "read", arguments: { path: "doc.md" }, usage: { input: 10, output: 1 } },
		{ type: "final", text: raw, usage: { input: 10, output: 1 } },
	]);
	assert.equal(result.valid_output, true);
	assert.equal(result.raw_final_text, raw);
	assert.equal(result.final_output_adapter, "json_code_fence");
	assert.equal(result.repair_attempts, 0);
});

test("unbudgeted treats a length-stopped assistant as a hard failure without repair", {
	skip: !existsSync("/usr/bin/bwrap"),
}, async () => {
	const raw = '{"ranked_doc_ids":["doc"]';
	const result = await runV2Mock([
		{ type: "tool_call", name: "read", arguments: { path: "doc.md" }, usage: { input: 10, output: 1 } },
		{ type: "final", text: raw, stopReason: "length", usage: { input: 10, output: 1 } },
	]);
	assert.equal(result.valid_output, false);
	assert.equal(result.failure?.kind, "agent_error");
	assert.match(result.failure?.message ?? "", /stop_reason=length/);
	assert.equal(result.raw_final_text, raw);
	assert.equal(result.repair_attempts, 0);
	assert.equal(result.trace?.messages?.some((message) => message.role === "assistant" && message.stopReason === "length"), true);
});

test("unbudgeted does not force read or final control prompts before repair", {
	skip: !existsSync("/usr/bin/bwrap"),
}, async () => {
	const result = await runV2Mock([
		{ type: "tool_call", name: "bash", arguments: { command: "ls /workspace/corpus" }, usage: { input: 2000, output: 10 } },
		{ type: "tool_call", name: "read", arguments: { path: "doc.md" }, usage: { input: 3000, output: 10 } },
		{ type: "final", text: "not-json", usage: { input: 4000, output: 10 } },
		{ type: "final", text: '{"ranked_doc_ids":["doc"]}', usage: { input: 5000, output: 10 } },
	]);
	assert.equal(result.valid_output, true);
	assert.equal(result.repair_attempts, 1);
	assert.equal(result.usage_summary?.total_model_tokens, 14040);
	assert.deepEqual(result.trace?.control_events, []);
});

test("unbudgeted repair is attempted without a cumulative token guard", {
	skip: !existsSync("/usr/bin/bwrap"),
}, async () => {
	const result = await runV2Mock([
		{ type: "tool_call", name: "read", arguments: { path: "doc.md" }, usage: { input: 12000, output: 1 } },
		{ type: "final", text: "not-json", usage: { input: 10000, output: 100 } },
	]);
	assert.equal(result.valid_output, false);
	assert.equal(result.failure?.kind, "agent_error");
	assert.equal(result.agent_steps, 2);
	assert.equal(result.repair_attempts, 1);
	assert.equal(result.token_checks?.length, 0);
});

test("unbudgeted continues past twelve search turns", {
	skip: !existsSync("/usr/bin/bwrap"),
}, async () => {
	const steps: MockStep[] = [];
	for (let offset = 0; offset < 13; offset++) {
		steps.push({ type: "tool_call", name: "read", arguments: { path: "doc.md", offset, limit: 4 }, usage: { input: 10, output: 1 } });
	}
	steps.push({ type: "final", text: JSON.stringify({ ranked_doc_ids: ["doc"] }), usage: { input: 10, output: 1 } });
	const result = await runV2Mock(steps);
	assert.equal(result.valid_output, true);
	assert.equal(result.search_turns, undefined);
	assert.equal(result.tool_invocations, undefined);
	assert.equal(result.agent_steps, 14);
	assert.equal(result.repair_attempts, 0);
	assert.deepEqual(result.control_events, []);
});

test("unbudgeted records the fixed sample timeout and has no control countdown", {
	skip: !existsSync("/usr/bin/bwrap"),
}, async () => {
	const steps: MockStep[] = [];
	for (let offset = 0; offset < 13; offset++) {
		steps.push({ type: "tool_call", name: "read", arguments: { path: "doc.md", offset, limit: 4 }, usage: { input: 10, output: 1 } });
	}
	steps.push({ type: "final", text: JSON.stringify({ ranked_doc_ids: ["doc"] }), usage: { input: 10, output: 1 } });
	const result = await runV2Mock(steps);
	assert.equal(result.valid_output, true);
	assert.equal(result.contract?.sample_timeout_seconds, 30);
	assert.equal(result.execution_policy?.sample_timeout_seconds, 3600);
	assert.deepEqual(result.trace?.control_events, []);
});

test("unbudgeted executes more than twenty-four tool calls and separates cumulative usage from trajectory", {
	skip: !existsSync("/usr/bin/bwrap"),
}, async () => {
	const steps: MockStep[] = [];
	for (let index = 0; index < 26; index++) {
		steps.push({ type: "tool_call", name: "read", arguments: { path: "doc.md", offset: index, limit: 4 }, usage: { input: 40000, output: 1 } });
	}
	steps.push({ type: "final", text: JSON.stringify({ ranked_doc_ids: ["doc"] }), usage: { input: 41000, output: 1 } });
	const result = await runV2Mock(steps);
	assert.equal(result.valid_output, true);
	assert.equal(result.failure, null);
	assert.equal(result.tool_calls, 26);
	assert.equal(result.agent_steps, 27);
	assert.equal(result.search_turns, undefined);
	assert.equal(result.tool_invocations, undefined);
	assert.ok((result.usage_summary?.total_model_tokens as number) > 1_000_000);
	assert.equal(result.trajectory_tokens, 41001);
	assert.ok((result.trajectory_tokens as number) < 1_000_000);
	assert.equal(result.trajectory_token_method, "final_request_input_plus_output");
});

test("v2 reports monotonic sandbox and bash stage timing", {
	skip: !existsSync("/usr/bin/bwrap"),
}, async () => {
	const result = await runV2Mock([
		{ type: "tool_call", name: "bash", arguments: { command: "true" }, usage: { input: 10, output: 1 } },
		{ type: "tool_call", name: "bash", arguments: { command: "true" }, usage: { input: 10, output: 1 } },
		{ type: "tool_call", name: "read", arguments: { path: "doc.md" }, usage: { input: 10, output: 1 } },
		{ type: "final", text: JSON.stringify({ ranked_doc_ids: ["doc"] }), usage: { input: 10, output: 1 } },
	]);
	assert.equal(result.valid_output, true);
	const timing = result.stage_timing;
	assert.ok(timing);
	for (const field of ["sandbox_validate_seconds", "sandbox_preflight_seconds", "bash_wall_seconds"] as const) {
		assert.equal(typeof timing[field], "number");
		assert.ok((timing[field] as number) >= 0);
	}
	assert.equal(timing.bash_calls, 2);
	assert.deepEqual(result.trace?.stage_timing, timing);
});

test("unbudgeted does not require a read control phase after search turns", {
	skip: !existsSync("/usr/bin/bwrap"),
}, async () => {
	const steps: MockStep[] = [];
	for (let index = 0; index < 6; index++) {
		steps.push({ type: "tool_call", name: "bash", arguments: { command: `true # search-${index}` }, usage: { input: 10, output: 1 } });
	}
	steps.push({ type: "tool_call", name: "read", arguments: { path: "doc.md" }, usage: { input: 10, output: 1 } });
	for (let index = 0; index < 5; index++) {
		steps.push({ type: "tool_call", name: "bash", arguments: { command: `true # post-read-${index}` }, usage: { input: 10, output: 1 } });
	}
	steps.push({ type: "final", text: JSON.stringify({ ranked_doc_ids: ["doc"] }), usage: { input: 10, output: 1 } });
	const result = await runV2Mock(steps);
	assert.equal(result.valid_output, true);
	assert.equal(result.search_turns, undefined);
	assert.equal(result.tool_invocations, undefined);
	assert.equal(result.agent_steps, 13);
	assert.equal(result.repair_attempts, 0);
	assert.deepEqual(result.control_events, []);
});

test("v2 permits exactly one final repair after a completed read phase", {
	skip: !existsSync("/usr/bin/bwrap"),
}, async () => {
	const read: MockStep = { type: "tool_call", name: "read", arguments: { path: "doc.md" }, usage: { input: 10, output: 1 } };
	const result = await runV2Mock([
		read, read, read,
		{ type: "final", text: "not-json", usage: { input: 10, output: 1 } },
		{ type: "final", text: JSON.stringify({ ranked_doc_ids: ["doc"] }), usage: { input: 10, output: 1 } },
	]);
	assert.equal(result.valid_output, true);
	assert.equal(result.repair_attempts, 1);
	assert.equal(result.tool_calls, 3);
});

test("unbudgeted keeps tools disabled during the only repair without evidence", {
	skip: !existsSync("/usr/bin/bwrap"),
}, async () => {
	const steps: MockStep[] = Array.from({ length: 6 }, (_, index) => ({
		type: "tool_call", name: "bash", arguments: { command: `true # search-${index}` }, usage: { input: 10, output: 1 },
	}));
	steps.push({ type: "final", text: JSON.stringify({ ranked_doc_ids: ["doc"] }), usage: { input: 10, output: 1 } });
	steps.push({ type: "final", text: JSON.stringify({ ranked_doc_ids: ["doc"] }), usage: { input: 10, output: 1 } });
	const result = await runV2Mock(steps);
	assert.equal(result.valid_output, false);
	assert.equal(result.failure?.kind, "invalid_json");
	assert.equal(result.repair_attempts, 1);
	assert.equal(result.tool_calls, 6);
});

test("unbudgeted accepts cumulative usage beyond the old 64k limit", {
	skip: !existsSync("/usr/bin/bwrap"),
}, async () => {
	const result = await runV2Mock([
		{ type: "tool_call", name: "read", arguments: { path: "doc.md" }, usage: { input: 64000, output: 1 } },
		{ type: "final", text: JSON.stringify({ ranked_doc_ids: ["doc"] }), usage: { input: 1, output: 1 } },
	]);
	assert.equal(result.valid_output, true);
	assert.equal(result.failure, null);
	assert.ok((result.usage_summary?.total_model_tokens as number) > 64000);
	assert.equal(result.trajectory_tokens, 2);
	assert.equal(result.trajectory_token_method, "final_request_input_plus_output");
});

test("unbudgeted does not reject an unexpectedly expensive read below trajectory cap", {
	skip: !existsSync("/usr/bin/bwrap"),
}, async () => {
	const result = await runV2Mock([
		{ type: "tool_call", name: "read", arguments: { path: "doc.md" }, usage: { input: 27000, output: 1 } },
		{ type: "final", text: JSON.stringify({ ranked_doc_ids: ["doc"] }), usage: { input: 10, output: 1 } },
	]);
	assert.equal(result.valid_output, true);
	assert.equal(result.failure, null);
	assert.equal(result.agent_steps, 2);
	assert.equal(result.repair_attempts, 0);
});

test("unbudgeted fails at the one-million-token trajectory guard without finalization", {
	skip: !existsSync("/usr/bin/bwrap"),
}, async () => {
	const result = await runV2Mock([
		{ type: "tool_call", name: "read", arguments: { path: "doc.md" }, usage: { input: 1_000_000, output: 0 } },
		{ type: "final", text: JSON.stringify({ ranked_doc_ids: ["doc"] }), usage: { input: 10, output: 1 } },
	]);
	assert.equal(result.valid_output, false);
	assert.equal(result.failure?.kind, "token_limit");
	assert.equal(result.failure_reason, "final provider request input/output tokens reached trajectory limit 1000000");
	assert.equal(result.agent_steps, 1);
	assert.equal(result.usage_summary?.total_model_tokens, 1_000_000);
	assert.equal(result.trajectory_tokens, null);
	assert.equal(result.trajectory_input_tokens, null);
	assert.equal(result.trajectory_output_tokens, null);
	assert.equal(result.trajectory_token_method, null);
	assert.equal(result.trajectory_measurement_available, false);
	assert.equal(result.trace?.trajectory_tokens, null);
	assert.equal(result.trace?.trajectory_token_method, null);
	assert.equal(result.trace?.trajectory_measurement_available, false);
	assert.equal(result.repair_attempts, 0);
	assert.equal(result.trace?.messages?.filter((message) => message.role === "assistant").length, 1);
});

test("unbudgeted records timeout as a hard failure without asking the model to finalize", {
	skip: !existsSync("/usr/bin/bwrap"),
}, async () => {
	const result = await runV2Mock([
		{ type: "final", text: JSON.stringify({ ranked_doc_ids: ["doc"] }), usage: { input: 10, output: 1 } },
	], "30", undefined, Date.now() - 1);
	assert.equal(result.valid_output, false);
	assert.equal(result.failure?.kind, "timeout");
	assert.equal(result.agent_steps, 0);
	assert.equal(result.repair_attempts, 0);
	assert.equal(result.trace?.messages?.filter((message) => message.role === "assistant").length, 0);
});

test("unbudgeted accepts a legal answer when one request lacks usage and reports measurement availability", {
	skip: !existsSync("/usr/bin/bwrap"),
}, async () => {
	const result = await runV2Mock([
		{ type: "tool_call", name: "read", arguments: { path: "doc.md" } },
		{ type: "final", text: JSON.stringify({ ranked_doc_ids: ["doc"] }), usage: { input: 70000, output: 2048 } },
	]);
	assert.equal(result.valid_output, true);
	assert.equal(result.failure, null);
	assert.equal(result.usage_summary?.available, false);
	assert.equal(result.usage_summary?.total_model_tokens, null);
	assert.equal(result.trajectory_tokens, 72048);
	assert.equal(result.trajectory_input_tokens, 70000);
	assert.equal(result.trajectory_output_tokens, 2048);
	assert.equal(result.trajectory_token_method, "final_request_input_plus_output");
	assert.equal(result.trajectory_measurement_available, true);
});

test("unbudgeted leaves trajectory measurement null when the final request usage is missing", {
	skip: !existsSync("/usr/bin/bwrap"),
}, async () => {
	const result = await runV2Mock([
		{ type: "tool_call", name: "read", arguments: { path: "doc.md" }, usage: { input: 100, output: 1 } },
		{ type: "final", text: JSON.stringify({ ranked_doc_ids: ["doc"] }) },
	]);
	assert.equal(result.valid_output, true);
	assert.equal(result.failure, null);
	assert.equal(result.usage_summary?.available, false);
	assert.equal(result.trajectory_tokens, null);
	assert.equal(result.trajectory_input_tokens, null);
	assert.equal(result.trajectory_output_tokens, null);
	assert.equal(result.trajectory_token_method, null);
	assert.equal(result.trajectory_measurement_available, false);
});

test("detectRepeatLoop identifies 1-cycle and 2-cycle soft and hard patterns", () => {
	const policy = {
		soft_repeat_threshold: 2,
		hard_repeat_threshold: 4,
		ping_pong_soft_cycles: 2,
		ping_pong_hard_cycles: 3,
	};
	assert.deepEqual(detectRepeatLoop(["A"], policy), { kind: "none", streak: 0, cycles: 0, soft: false, hard: false });
	assert.deepEqual(detectRepeatLoop(["A", "A"], policy), { kind: "1-cycle", streak: 2, cycles: 0, soft: true, hard: false });
	assert.deepEqual(detectRepeatLoop(["A", "A", "A", "A"], policy), { kind: "1-cycle", streak: 4, cycles: 0, soft: false, hard: true });
	assert.deepEqual(detectRepeatLoop(["A", "B", "A", "B"], policy), { kind: "2-cycle", streak: 0, cycles: 2, soft: true, hard: false });
	assert.deepEqual(detectRepeatLoop(["A", "B", "A", "B", "A", "B"], policy), { kind: "2-cycle", streak: 0, cycles: 3, soft: false, hard: true });
	assert.deepEqual(detectRepeatLoop(["A", "B", "A", "C"], policy), { kind: "none", streak: 0, cycles: 0, soft: false, hard: false });
});

test("appendToolAnnotations appends footer and respects tool_result_max_bytes", () => {
	const oversized = [{ type: "text" as const, text: "x".repeat(9000) }];
	const out = appendToolAnnotations(oversized, ["[status: turn=1/120 | context=100/65536 (0%)]"], 8192);
	const textPart = out[0];
	assert.equal(textPart.type, "text");
	if (textPart.type === "text") {
		assert.ok(Buffer.byteLength(textPart.text, "utf8") <= 8192);
		assert.ok(textPart.text.endsWith("[status: turn=1/120 | context=100/65536 (0%)]"));
	}
});

test("unbudgeted appends status footer and soft repeat guardrail without blocking recovery", {
	skip: !existsSync("/usr/bin/bwrap"),
}, async () => {
	const result = await runV2Mock([
		{ type: "tool_call", name: "bash", arguments: { command: "true" }, usage: { input: 1000, output: 20 } },
		{ type: "tool_call", name: "bash", arguments: { command: "true" }, usage: { input: 2000, output: 20 } },
		{ type: "tool_call", name: "read", arguments: { path: "doc.md" }, usage: { input: 3000, output: 20 } },
		{ type: "final", text: JSON.stringify({ ranked_doc_ids: ["doc"] }), usage: { input: 4000, output: 10 } },
	]);
	assert.equal(result.valid_output, true);
	const toolResults = (result.trace?.messages ?? []).filter((m) => m.role === "toolResult");
	const texts = toolResults.map((m) => JSON.stringify(m.content));
	assert.match(texts[0] ?? "", /\[status: turn=1\/120 \| context=1020\/65536 \(2%\)\]/);
	assert.match(texts[1] ?? "", /\[guardrail\] Identical tool call repeated/);
});

test("unbudgeted gracefully finalizes past hard repeat cap when a read receipt exists", {
	skip: !existsSync("/usr/bin/bwrap"),
}, async () => {
	const result = await runV2Mock([
		{ type: "tool_call", name: "read", arguments: { path: "doc.md" }, usage: { input: 100, output: 10 } },
		{ type: "tool_call", name: "bash", arguments: { command: "true" }, usage: { input: 200, output: 10 } },
		{ type: "tool_call", name: "bash", arguments: { command: "true" }, usage: { input: 300, output: 10 } },
		{ type: "tool_call", name: "bash", arguments: { command: "true" }, usage: { input: 400, output: 10 } },
		{ type: "tool_call", name: "bash", arguments: { command: "true" }, usage: { input: 500, output: 10 } },
		{ type: "final", text: JSON.stringify({ ranked_doc_ids: ["doc"] }), usage: { input: 600, output: 10 } },
	]);
	assert.equal(result.valid_output, true);
	assert.equal(result.failure, null);
	assert.equal(result.tool_calls, 5);
	assert.equal(result.control_events?.length, 1);
	assert.equal(result.control_events?.[0]?.action, "graceful_finalize");
});

test("unbudgeted stops hard 2-cycle ping-pong loop when no read receipt exists", {
	skip: !existsSync("/usr/bin/bwrap"),
}, async () => {
	const result = await runV2Mock([
		{ type: "tool_call", name: "bash", arguments: { command: "true # a" }, usage: { input: 100, output: 10 } },
		{ type: "tool_call", name: "bash", arguments: { command: "true # b" }, usage: { input: 200, output: 10 } },
		{ type: "tool_call", name: "bash", arguments: { command: "true # a" }, usage: { input: 300, output: 10 } },
		{ type: "tool_call", name: "bash", arguments: { command: "true # b" }, usage: { input: 400, output: 10 } },
		{ type: "tool_call", name: "bash", arguments: { command: "true # a" }, usage: { input: 500, output: 10 } },
		{ type: "tool_call", name: "bash", arguments: { command: "true # b" }, usage: { input: 600, output: 10 } },
	]);
	assert.equal(result.valid_output, false);
	assert.equal(result.failure?.kind, "tool_failure");
	assert.match(result.failure?.message ?? "", /ping-pong/i);
	assert.equal(result.tool_calls, 6);
});

test("unbudgeted preserves observed usage counts when a run stops with missing final usage", {
	skip: !existsSync("/usr/bin/bwrap"),
}, async () => {
	const result = await runV2Mock([
		{ type: "tool_call", name: "read", arguments: { path: "doc.md" }, usage: { input: 100, output: 25 } },
		{ type: "final", text: "not-json", usage: { input: 200, output: 5 } },
		{ type: "final", text: "truncated" },
	]);
	assert.equal(result.valid_output, false);
	assert.equal(result.usage_summary?.available, false);
	assert.equal(result.usage_summary?.total_model_tokens, null);
	assert.equal(result.usage_summary?.observed_turns, 2);
	assert.equal(result.usage_summary?.observed_input_tokens, 300);
	assert.equal(result.usage_summary?.observed_output_tokens, 30);
	assert.equal(result.usage_summary?.observed_total_tokens, 330);
});
