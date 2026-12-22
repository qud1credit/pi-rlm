/**
 * Settings for child pi processes, read from <agent dir>/pi-rlm/config.json.
 * Read on every spawn so edits apply without a reload.
 */

import { existsSync, readFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { getAgentDir } from "@earendil-works/pi-coding-agent";

const DEFAULT_CHILD_TIMEOUT_SECONDS = 600;

export interface ChildConfig {
	extensions: string[];
	/** 0 disables the timeout */
	timeoutSeconds: number;
}

export function loadChildConfig(env: NodeJS.ProcessEnv = process.env): ChildConfig {
	const file = readConfigFile(join(getAgentDir(), "pi-rlm", "config.json"));
	// An empty env var still overrides the file, so it can switch extensions off.
	const extensions = env.PI_RLM_CHILD_EXTENSIONS?.split(",") ?? file.extensions;
	return {
		extensions: extensions
			.map((entry) => entry.trim())
			.filter(Boolean)
			.map((entry) => (entry.startsWith("~/") ? join(homedir(), entry.slice(2)) : entry)),
		timeoutSeconds: file.timeoutSeconds,
	};
}

function readConfigFile(path: string): ChildConfig {
	if (!existsSync(path)) return { extensions: [], timeoutSeconds: DEFAULT_CHILD_TIMEOUT_SECONDS };

	let parsed: unknown;
	try {
		parsed = JSON.parse(readFileSync(path, "utf8"));
	} catch (err) {
		throw new Error(`cannot read ${path}: ${err instanceof Error ? err.message : String(err)}`);
	}
	if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
		throw new Error(`${path}: expected a JSON object`);
	}

	const { childExtensions = [], childTimeoutSeconds = DEFAULT_CHILD_TIMEOUT_SECONDS } = parsed as Record<
		string,
		unknown
	>;
	if (!Array.isArray(childExtensions) || !childExtensions.every((entry) => typeof entry === "string")) {
		throw new Error(`${path}: childExtensions must be an array of paths`);
	}
	if (typeof childTimeoutSeconds !== "number" || !Number.isFinite(childTimeoutSeconds) || childTimeoutSeconds < 0) {
		throw new Error(`${path}: childTimeoutSeconds must be a number >= 0`);
	}
	return { extensions: childExtensions, timeoutSeconds: childTimeoutSeconds };
}
