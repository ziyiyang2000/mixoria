/** Character-level vocabulary and tiny procedural corpora for Mixoria demos. */

export function buildVocab(text: string): { stoi: Map<string, number>; itos: string[] } {
  const chars = [...new Set(text)].sort();
  const stoi = new Map<string, number>();
  chars.forEach((c, i) => stoi.set(c, i));
  return { stoi, itos: chars };
}

export function encode(text: string, stoi: Map<string, number>): number[] {
  const ids: number[] = [];
  for (const ch of text) {
    const id = stoi.get(ch);
    if (id === undefined) throw new Error(`unknown char ${JSON.stringify(ch)}`);
    ids.push(id);
  }
  return ids;
}

/**
 * Encode text, skipping characters outside the vocabulary instead of throwing.
 * `skipped` counts the dropped characters so the UI can say so.
 */
export function encodeSkipping(text: string, stoi: Map<string, number>): { ids: number[]; skipped: number } {
  const ids: number[] = [];
  let skipped = 0;
  for (const ch of text) {
    const id = stoi.get(ch);
    if (id === undefined) skipped++;
    else ids.push(id);
  }
  return { ids, skipped };
}

export function decode(ids: number[], itos: string[]): string {
  return ids.map((i) => itos[i] ?? "?").join("");
}

const STORIES = `Once upon a time a tiny cat sat on a mat.
The cat saw a rat and ran to the mat.
A dog saw the cat and the rat on the mat.
The sun was hot and the cat sat in the shade.
Then the dog and the cat had a nap.
A big red hen ran past the dog and the cat.
The hen had an egg and sat on the nest.
The cat woke up and saw the hen on the nest.
Once upon a time the dog ran to the hen.
The hen was mad and the dog ran back to the mat.
`;

const CODE = `def add(a, b):
    return a + b

def mul(a, b):
    return a * b

for i in range(3):
    print(add(i, 1))

x = mul(2, 3)
print(x)
`;

const NAMES = `ella aria luna mila zoey nova
kai leo nico jasper owen
mia sofia chloe harper luna
`;

export const CORPORA = {
  stories: { en: "Tiny stories", zh: "微型故事", text: STORIES },
  code: { en: "Python snippets", zh: "Python 片段", text: CODE },
  names: { en: "Invented names", zh: "虚构名字", text: NAMES },
} as const;

export type CorpusId = keyof typeof CORPORA;

export function makeBatches(
  ids: number[],
  blockSize: number,
  batchSize: number,
  start: number,
): { x: number[][]; y: number[][] } {
  const x: number[][] = [];
  const y: number[][] = [];
  let i = start;
  for (let b = 0; b < batchSize; b++) {
    if (i + blockSize + 1 > ids.length) i = 0;
    const chunk = ids.slice(i, i + blockSize + 1);
    x.push(chunk.slice(0, blockSize));
    y.push(chunk.slice(1));
    i += blockSize;
  }
  return { x, y };
}
