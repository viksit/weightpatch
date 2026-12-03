/**
 * Example `pi` coding-agent extension (`~/.pi/agent/extensions/weightpatch.ts`).
 *
 * Connects `pi` to a local open-weights server running `weightpatch.PatchPlugin`
 * (e.g., `omlx`, `mlx-lm`, or PyTorch on `http://127.0.0.1:8088`).
 */
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const WSK_URL = process.env.WEIGHTPATCH_URL ?? "http://127.0.0.1:8088";

function budgetBar(pct: number, width = 16): string {
  const c = Math.max(0, Math.min(100, pct));
  const filled = Math.round((c / 100) * width);
  return `[${"█".repeat(filled)}${"░".repeat(width - filled)}] ${c.toFixed(1)}%`;
}

export default function (pi: ExtensionAPI) {
  pi.on("before_agent_start", async (event, ctx) => {
    if (ctx.model?.provider !== "omlx") return;
    const res = await fetch(`${WSK_URL}/v1/patches`).catch(() => null);
    if (!res?.ok) return;
    const st = await res.json();
    const active = st.active_patches ?? [];
    const summary = active.length
      ? active.map((p: any) => `${p.name} (${p.kb} KB)`).join(", ")
      : "none";
    event.systemPromptOptions.sections.weightpatch =
      `Live weight patches: ${summary} · Safety budget ${budgetBar(st.norm_budget_pct ?? 0)}. ` +
      `Use apply_weight_patch / revert_weight_patch for recurring local fixes.`;
  });

  pi.registerTool({
    name: "list_weight_patches",
    description: "Show currently active .wsk weight patches and remaining safety budget.",
    parameters: { type: "object", properties: {} },
    async execute() {
      const r = await fetch(`${WSK_URL}/v1/patches`);
      const st = await r.json();
      const active = st.active_patches ?? [];
      if (!active.length) {
        return `No live weight patches active. Safety budget: ${budgetBar(0)} (pristine weights).`;
      }
      const lines = active.map((p: any) => `  ● ${p.name} (${p.kb} KB · rank ${p.rank})`);
      return [
        `weightpatch · ${st.model_id ?? "local"} (live)`,
        `Safety budget: ${budgetBar(st.norm_budget_pct ?? 0)}`,
        ...lines,
      ].join("\n");
    },
  });

  pi.registerTool({
    name: "apply_weight_patch",
    description: "Hot-apply a verified .wsk patch file into the live local model.",
    parameters: {
      type: "object",
      properties: { path: { type: "string", description: "Path to .wsk file." } },
      required: ["path"],
    },
    async execute({ path }) {
      const r = await fetch(`${WSK_URL}/v1/patches/apply`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path }),
      });
      const res = await r.json();
      if (!r.ok) return `Failed to apply patch: ${res.error}`;
      return `✓ Applied \`${res.applied}\` live (id ${res.patch_id}, zero restart).`;
    },
  });

  pi.registerTool({
    name: "revert_weight_patch",
    description: "Bit-exact revert of an active .wsk patch.",
    parameters: {
      type: "object",
      properties: { name: { type: "string", description: "Name of active patch to revert." } },
      required: ["name"],
    },
    async execute({ name }) {
      const r = await fetch(`${WSK_URL}/v1/patches/${encodeURIComponent(name)}`, { method: "DELETE" });
      const res = await r.json();
      if (!r.ok) return `Failed to revert patch: ${res.error}`;
      return `✓ Reverted \`${res.reverted}\` — weights restored bit-exactly (0-bit drift).`;
    },
  });
}
