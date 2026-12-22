// LLM-free tests for child spawning, config, timeout and abort.
import assert from "node:assert/strict";
import { execFileSync, spawn } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";
import { after, beforeEach, test } from "node:test";
import { setTimeout as sleep } from "node:timers/promises";
import { fileURLToPath } from "node:url";

const agentDir = mkdtempSync(join(tmpdir(), "pi-rlm-child-test-"));
process.env.PI_CODING_AGENT_DIR = agentDir;
// getPiInvocation re-runs argv[1], so this makes every child the fake pi.
const FAKE_PI = fileURLToPath(new URL("./fake-pi.mjs", import.meta.url));
process.argv[1] = FAKE_PI;

const { runChildRlm } = await import("../src/child.ts");
const { KernelProcess } = await import("../src/kernel.ts");

const configPath = join(agentDir, "pi-rlm", "config.json");
const pidFile = join(agentDir, "pid");
mkdirSync(join(agentDir, "pi-rlm"));

const run = (prompt, options = {}) =>
	runChildRlm({ prompt, depth: 1, maxDepth: 2, extensionPath: "/rlm.ts", cwd: agentDir, ...options });
const writeConfig = (config) => writeFileSync(configPath, JSON.stringify(config));

const isAlive = (pid) => {
	try {
		process.kill(pid, 0);
		return true;
	} catch {
		return false;
	}
};
const waitFor = async (condition) => {
	for (let i = 0; i < 100 && !condition(); i++) await sleep(50);
	assert.ok(condition(), "condition not met within 5s");
};
const readPid = async () => {
	await waitFor(() => existsSync(pidFile) && readFileSync(pidFile, "utf8") !== "");
	return Number(readFileSync(pidFile, "utf8"));
};
const extensionsPassed = async () => {
	const args = JSON.parse((await run("args")).output);
	return args.filter((_, i) => args[i - 1] === "-e");
};

beforeEach(() => {
	delete process.env.PI_RLM_CHILD_EXTENSIONS;
	rmSync(configPath, { force: true });
	rmSync(pidFile, { force: true });
});
after(() => rmSync(agentDir, { recursive: true, force: true }));

test("no config loads only pi-rlm", async () => {
	assert.deepEqual(await extensionsPassed(), ["/rlm.ts"]);
});

test("config extensions load without the env var", async () => {
	writeConfig({ childExtensions: ["~/provider", "/abs"] });
	assert.deepEqual(await extensionsPassed(), ["/rlm.ts", join(homedir(), "provider"), "/abs"]);
});

test("env var overrides config, including when empty", async () => {
	writeConfig({ childExtensions: ["/from-config"] });
	process.env.PI_RLM_CHILD_EXTENSIONS = "/a, /b";
	assert.deepEqual(await extensionsPassed(), ["/rlm.ts", "/a", "/b"]);
	process.env.PI_RLM_CHILD_EXTENSIONS = "";
	assert.deepEqual(await extensionsPassed(), ["/rlm.ts"]);
});

test("invalid config names the file and field", async () => {
	writeFileSync(configPath, "{");
	await assert.rejects(run("args"), /cannot read .*config\.json/);
	writeConfig({ childExtensions: "/a" });
	await assert.rejects(run("args"), /childExtensions must be/);
	writeConfig({ childTimeoutSeconds: -1 });
	await assert.rejects(run("args"), /childTimeoutSeconds must be/);
	writeConfig({ childModel: "" });
	await assert.rejects(run("args"), /childModel must be/);
});

test("model precedence: call, then config, then parent", async () => {
	const modelPassed = async (options) => {
		const args = JSON.parse((await run("args", options)).output);
		return args[args.indexOf("--model") + 1];
	};
	assert.equal(await modelPassed({ parentModel: "p/parent" }), "p/parent");
	writeConfig({ childModel: "p/config" });
	assert.equal(await modelPassed({ parentModel: "p/parent" }), "p/config");
	assert.equal(await modelPassed({ parentModel: "p/parent", model: "p/call" }), "p/call");
});

test("child output survives a character split across chunks", async () => {
	assert.equal((await run("unicode")).output, "日本");
});

const makeKernel = (options = {}) =>
	new KernelProcess({
		pythonPath: "python3",
		kernelPath: fileURLToPath(new URL("../kernel/rlm_kernel.py", import.meta.url)),
		depth: 0,
		onRlmRequest: async () => ({ ok: true, result: "" }),
		onRefineRequest: async () => ({ scheduled: false }),
		...options,
	});

test("kernel requests survive characters split across socket chunks", async () => {
	const context = "日本語é".repeat(50_000);
	const received = [];
	const kernel = makeKernel({
		onRlmRequest: async (request) => {
			received.push(request.prompt);
			return { ok: true, result: "" };
		},
	});
	try {
		await kernel.exec("rlm_map(['p'] * 4, contexts=['日本語é' * 50_000] * 4)");
	} finally {
		await kernel.shutdown();
	}
	assert.equal(received.length, 4);
	assert.ok(received.every((prompt) => prompt === `p\n\n${context}`));
});

test("a killed kernel restores the last snapshot", async () => {
	const kernel = makeKernel({ snapshotPath: join(agentDir, "crash.pickle") });
	try {
		await kernel.exec("saved = 'keep'");
		assert.equal((await kernel.snapshotIfChanged(1024)).ok, true);
		assert.equal(await kernel.snapshotIfChanged(1024), null);
		await kernel.exec("unsaved = 1");
		process.kill(kernel.stats.pid, "SIGKILL");
		await waitFor(() => !kernel.isReady);
		const result = await kernel.exec("saved, 'unsaved' in globals()");
		assert.equal(result.result, "('keep', False)");
		assert.equal(result.restarted, true);
		assert.deepEqual(result.restoredVars, ["saved"]);
	} finally {
		await kernel.shutdown();
	}
});

test("a snapshot requested during rlm() waits for the cell", async () => {
	let snapshot;
	const kernel = makeKernel({
		snapshotPath: join(agentDir, "busy.pickle"),
		onRlmRequest: async () => {
			snapshot = kernel.snapshot();
			await sleep(100);
			return { ok: true, result: "answer" };
		},
	});
	try {
		await kernel.exec("r = rlm('x')");
		assert.deepEqual((await snapshot).saved, ["r"]);
	} finally {
		await kernel.shutdown();
	}
});

test("many parallel children share one exit listener", async () => {
	const before = process.listenerCount("exit");
	const pending = Array.from({ length: 12 }, () => run("args"));
	assert.equal(process.listenerCount("exit"), before + 1);
	assert.ok((await Promise.all(pending)).every((result) => result.ok));
	assert.equal(process.listenerCount("exit"), before);
});

test("config timeout stops a hung child", async () => {
	writeConfig({ childTimeoutSeconds: 0.5 });
	const result = await run("hang");
	assert.equal(result.ok, false);
	assert.equal(result.error, "child pi timed out after 0.5s");
});

test("per-call timeout overrides config, and 0 disables it", async () => {
	writeConfig({ childTimeoutSeconds: 0.001 });
	assert.equal((await run("args", { timeoutSeconds: 30 })).ok, true);
	assert.equal((await run("args", { timeoutSeconds: 0 })).ok, true);
});

test("abort SIGKILLs a child that ignores SIGTERM", async () => {
	const controller = new AbortController();
	const pending = run(`ignore-sigterm|${pidFile}`, { signal: controller.signal });
	const pid = await readPid();
	controller.abort();
	const result = await pending;
	assert.equal(result.error, "child pi was aborted");
	assert.equal(isAlive(pid), false);
});

test("a descendant holding the pipes does not block the timeout", async () => {
	const pending = run(`hold-pipe|${pidFile}`, { timeoutSeconds: 2 });
	const holder = await readPid();
	try {
		assert.match((await pending).error, /timed out/);
	} finally {
		process.kill(holder);
	}
});

test("children are terminated when their parent exits", async () => {
	const childUrl = new URL("../src/child.ts", import.meta.url).href;
	const script = `
		process.argv[1] = ${JSON.stringify(FAKE_PI)};
		const { runPiJson } = await import(${JSON.stringify(childUrl)});
		runPiJson([${JSON.stringify(`hold-pipe|${pidFile}`)}], { cwd: ".", timeoutSeconds: 0 });
		process.on("SIGTERM", () => process.exit(0));
	`;
	const parent = spawn(process.execPath, ["--input-type=module", "-e", script], { stdio: "ignore" });
	const holder = await readPid();
	const fakePi = Number(execFileSync("ps", ["-o", "ppid=", "-p", String(holder)], { encoding: "utf8" }));
	try {
		parent.kill("SIGTERM");
		await waitFor(() => !isAlive(fakePi));
	} finally {
		process.kill(holder);
	}
});
