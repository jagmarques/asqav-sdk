// Owner-only file creation for private keys, as _private_fs.py does.

import { open, unlink } from "node:fs/promises";

/**
 * Create path, which must not exist yet, and remove it if any step fails. Resolves true when the
 * mode 0600 was checked. Windows has no such mode, there the folder's access list applies.
 */
export async function writePrivateFile(path: string, data: Uint8Array): Promise<boolean> {
  const posixModes = process.platform !== "win32";
  const problems: string[] = [];
  const attempt = async (step: () => Promise<void>): Promise<void> => {
    try {
      await step();
    } catch (err) {
      problems.push((err as Error).message);
    }
  };
  const handle = await open(path, "wx", 0o600);
  await attempt(async () => {
    if (posixModes) {
      await handle.chmod(0o600);
      if (((await handle.stat()).mode & 0o777) !== 0o600) {
        throw new Error(`refusing ${path}: file mode is not 0600`);
      }
    }
    await handle.writeFile(data);
  });
  await attempt(() => handle.close());
  if (problems.length > 0) {
    await attempt(() => unlink(path));
    throw new Error(problems.join("; "));
  }
  return posixModes;
}
