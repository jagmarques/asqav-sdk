// Real fetch puts the requested URL on a response, a made Response has none
import type { Mock } from "vitest";

const native = Object.getOwnPropertyDescriptor(Response.prototype, "url")!;

Object.defineProperty(Response.prototype, "url", {
  configurable: true,
  get(this: Response): string {
    const own = native.get!.call(this) as string;
    if (own) return own;
    const asked = (globalThis.fetch as Partial<Mock>).mock?.calls.at(-1)?.[0];
    return asked === undefined ? "" : String(asked);
  },
});
