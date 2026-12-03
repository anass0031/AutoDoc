// Visual check of the React app with the locally installed Microsoft Edge (playwright-core, no browser download).
//   node scripts/screenshots.mjs <token> <outDir> [--ask]
import { chromium } from "playwright-core";
import { mkdirSync } from "node:fs";

const [token, out = "screenshots", ...flags] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
const browser = await chromium.launch({ channel: "msedge", headless: true });
const errors = [];

async function page(width, height) {
  const ctx = await browser.newContext({ viewport: { width, height }, deviceScaleFactor: 1 });
  const p = await ctx.newPage();
  p.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  p.on("pageerror", (e) => errors.push(String(e)));
  return p;
}

const p = await page(1600, 950);
await p.goto("http://localhost:5173/", { waitUntil: "networkidle" });
await p.waitForTimeout(1500);
await p.screenshot({ path: `${out}/01_login.png` });
await p.fill('input[type="password"]', token);
await p.click("button:has-text('Se connecter')");
await p.waitForSelector("text=Bonjour", { timeout: 60000 });
await p.waitForTimeout(2200);
await p.screenshot({ path: `${out}/02_welcome.png` });
await p.click("button[aria-haspopup='listbox']");
await p.waitForTimeout(500);
await p.screenshot({ path: `${out}/03_model_selector.png` });
await p.keyboard.press("Escape");
await p.mouse.click(10, 900);

if (flags.includes("--ask")) {
  await p.fill("textarea", "Que signifie le témoin de pression d'huile sur un Dokker ?");
  await p.waitForTimeout(300);
  await p.screenshot({ path: `${out}/04_typing.png` });
  await p.keyboard.press("Enter");
  await p.waitForTimeout(2500);
  await p.screenshot({ path: `${out}/05_thinking.png` });
  await p.waitForSelector("text=Réponse sourcée", { timeout: 240000 }).catch(() => {});
  await p.waitForTimeout(3500);
  await p.screenshot({ path: `${out}/06_answer.png` });
  const cite = p.locator("button.glow-border:has-text('page')").first();
  if (await cite.count()) {
    await cite.click();
    await p.waitForTimeout(3500);
    await p.screenshot({ path: `${out}/07_citation_modal.png` });
    await p.keyboard.press("Escape");
  }
}
for (const [label, file] of [["Véhicules", "08_vehicles"], ["Approbations", "09_approvals"], ["Notices", "10_documents"], ["Paramètres", "11_settings"]]) {
  const b = p.locator(`nav button:has-text('${label}')`).first();
  if (await b.count()) { await b.click(); await p.waitForTimeout(2500); await p.screenshot({ path: `${out}/${file}.png` }); }
}
const m = await page(390, 844);
await m.goto("http://localhost:5173/", { waitUntil: "networkidle" });
await m.fill('input[type="password"]', token);
await m.click("button:has-text('Se connecter')");
await m.waitForSelector("text=Bonjour", { timeout: 60000 });
await m.waitForTimeout(2000);
await m.screenshot({ path: `${out}/12_mobile.png` });
const overflow = await m.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
console.log(JSON.stringify({ errors, mobileHorizontalOverflow: overflow }, null, 1));
await browser.close();
