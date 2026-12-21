import { readFileSync, readdirSync, writeFileSync } from "node:fs";
const packages = JSON.parse(readFileSync("package.json", "utf8"));
const names = [
  ...Object.keys(packages.dependencies),
  "scheduler",
  "styled-jsx",
];
const notices = names.map((name) => {
  const path = "node_modules/" + name + "/";
  const file = readdirSync(path).find((n) => /^license(\.md|\.txt)?$/i.test(n));
  if (!file) throw Error("Missing attribution for " + name);
  return name + "\n" + readFileSync(path + file, "utf8");
});
writeFileSync("public/notices.txt", notices.join("\n\n"));
