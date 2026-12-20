const { execFileSync } = require("child_process");
const fs = require("fs");
const path = require("path");

function walkFiles(dir, predicate, out = []) {
  if (!fs.existsSync(dir)) return out;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const fullPath = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      walkFiles(fullPath, predicate, out);
    } else if (predicate(fullPath)) {
      out.push(fullPath);
    }
  }
  return out;
}

exports.default = async function afterPack(context) {
  if (context.electronPlatformName !== "darwin") {
    return;
  }

  // If a real Apple Developer certificate is configured, let electron-builder
  // perform full Developer ID signing and notarization instead of ad-hoc signing.
  if (process.env.CSC_LINK) {
    console.log("[afterPack] CSC_LINK detected; skipping ad-hoc signing.");
    return;
  }

  const appName = `${context.packager.appInfo.productFilename}.app`;
  const appPath = path.join(context.appOutDir, appName);

  console.log(`[afterPack] Ad-hoc signing macOS bundle: ${appPath}`);

  // Strip extended attributes (e.g. Finder info / resource forks) before signing.
  execFileSync("xattr", ["-cr", appPath], { stdio: "inherit" });

  // Explicitly ad-hoc sign unpacked native binaries (.node, .dylib, .so) so
  // Apple Silicon arm64 never rejects native modules like sharp / onnxruntime-node.
  const unpackedDir = path.join(appPath, "Contents", "Resources", "app.asar.unpacked");
  const nativeBinaries = walkFiles(unpackedDir, (file) =>
    /\.(node|dylib|so)$/i.test(file)
  );
  for (const bin of nativeBinaries) {
    execFileSync("codesign", ["--force", "--sign", "-", bin], { stdio: "inherit" });
  }

  // Deep ad-hoc sign the full .app bundle and verify the signature is valid.
  execFileSync("codesign", ["--force", "--deep", "--sign", "-", appPath], {
    stdio: "inherit",
  });
  execFileSync("codesign", ["--verify", "--deep", "--strict", appPath], {
    stdio: "inherit",
  });

  console.log(`[afterPack] Ad-hoc signature verified for ${appName}`);
};
