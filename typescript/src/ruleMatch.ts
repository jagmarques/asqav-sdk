/** Policy rule globs, matched like Python's fnmatch */

const STAR = "*".codePointAt(0)!;
const ANY = "?".codePointAt(0)!;
const OPEN = "[".codePointAt(0)!;
const CLOSE = "]".codePointAt(0)!;
const BANG = "!".codePointAt(0)!;
const DASH = "-".codePointAt(0)!;
/** Marks a dash that forms a range, unlike a literal dash */
const RANGE = -1;

type Part = "*" | ((cp: number) => boolean);

const codePoints = (text: string): number[] => Array.from(text, (c) => c.codePointAt(0)!);

/** Split a set at its range dashes and drop empty ranges, as fnmatch does */
function setChunks(body: number[]): number[][] {
  const chunks: number[][] = [];
  let start = 0;
  let k = body.indexOf(DASH, body[0] === BANG ? 2 : 1);
  while (k >= 0) {
    chunks.push(body.slice(start, k));
    start = k + 1;
    k = body.indexOf(DASH, k + 3);
  }
  if (start < body.length) chunks.push(body.slice(start));
  else chunks[chunks.length - 1]!.push(DASH);
  for (let i = chunks.length - 1; i > 0; i--) {
    const before = chunks[i - 1]!;
    if (before[before.length - 1]! > chunks[i]![0]!) {
      chunks.splice(i - 1, 2, [...before.slice(0, -1), ...chunks[i]!.slice(1)]);
    }
  }
  return chunks;
}

function setTest(body: number[]): (cp: number) => boolean {
  const items = setChunks(body).flatMap((chunk, i) => (i ? [RANGE, ...chunk] : chunk));
  const negated = items[0] === BANG;
  if (negated) items.shift();
  const ranges: [number, number][] = [];
  for (let i = 0; i < items.length; i++) {
    const low = items[i] === RANGE ? DASH : items[i]!;
    if (items[i + 1] === RANGE) {
      ranges.push([low, items[i + 2]!]);
      i += 2;
    } else ranges.push([low, low]);
  }
  return (cp) => ranges.some(([low, high]) => low <= cp && cp <= high) !== negated;
}

function parseGlob(pattern: string): Part[] {
  const pat = codePoints(pattern);
  const parts: Part[] = [];
  for (let i = 0; i < pat.length; i++) {
    const c = pat[i]!;
    if (c === STAR) parts.push("*");
    else if (c === ANY) parts.push(() => true);
    else {
      const first = i + (pat[i + 1] === BANG ? 2 : 1);
      const end = c === OPEN ? pat.indexOf(CLOSE, first + (pat[first] === CLOSE ? 1 : 0)) : -1;
      if (end < 0) parts.push((cp) => cp === c);
      else {
        parts.push(setTest(pat.slice(i + 1, end)));
        i = end;
      }
    }
  }
  return parts;
}

/** True if the whole text matches the glob; case-sensitive, no RegExp */
export function globMatches(pattern: string, text: string): boolean {
  const parts = parseGlob(pattern);
  const cps = codePoints(text);
  let p = 0;
  let t = 0;
  let star = -1;
  let mark = 0;
  while (t < cps.length) {
    const part = parts[p];
    if (part === "*") {
      star = p++;
      mark = t;
    } else if (part !== undefined && part(cps[t]!)) {
      p++;
      t++;
    } else if (star >= 0) {
      p = star + 1;
      t = ++mark;
    } else return false;
  }
  while (parts[p] === "*") p++;
  return p === parts.length;
}
