// Stand-in for the pi CLI. The last argument (the prompt) selects the behavior.
import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";

const reply = (text) =>
	console.log(
		JSON.stringify({ type: "message_end", message: { role: "assistant", content: [{ type: "text", text }] } }),
	);
const hang = () => setInterval(() => {}, 1000);

const [mode, file] = process.argv.at(-1).split("|");
if (mode === "args") {
	reply(JSON.stringify(process.argv.slice(2)));
} else if (mode === "unicode") {
	const line = Buffer.from(
		`${JSON.stringify({ type: "message_end", message: { role: "assistant", content: [{ type: "text", text: "日本" }] } })}\n`,
	);
	const middleOfCharacter = line.indexOf("日") + 1;
	process.stdout.write(line.subarray(0, middleOfCharacter));
	setTimeout(() => process.stdout.write(line.subarray(middleOfCharacter)), 100);
} else if (mode === "hang") {
	hang();
} else if (mode === "ignore-sigterm") {
	process.on("SIGTERM", () => {});
	writeFileSync(file, String(process.pid));
	hang();
} else if (mode === "hold-pipe") {
	const holder = spawn(process.execPath, ["-e", "setInterval(() => {}, 1000)"], { stdio: "inherit" });
	writeFileSync(file, String(holder.pid));
	hang();
}
