// ponytail: a hand-picked list, not the whole of faker (the studio does not ship it); add a name here when it is missed
export const FAKER: Record<string, string> = {
  person: "firstName lastName fullName jobTitle sex bio",
  location: "city country state streetAddress zipCode",
  company: "name catchPhrase",
  commerce: "product productName productMaterial productDescription price department",
  internet: "email username url domainName",
  number: "int float",
  date: "past future birthdate month weekday",
  helpers: "arrayElement arrayElements shuffle weightedArrayElement maybe",
  lorem: "word words sentence sentences paragraph",
  datatype: "boolean",
  string: "uuid alphanumeric numeric",
  phone: "number",
  finance: "amount currencyName",
  animal: "dog cat bird type",
  food: "dish fruit vegetable",
  color: "human",
};
const ROOTS = ["faker", "fakerPT_BR"];

/** The names that can finish what is typed just before the caret, and the piece they replace. */
export function complete(code: string, caret: number) {
  const path = /[A-Za-z_$][\w$.]*$/.exec(code.slice(0, caret))?.[0].split(".") ?? [];
  // not in the middle of a word
  if (!path.length || /^[\w$]/.test(code.slice(caret))) return { part: "", options: [] as string[] };
  const part = path.at(-1)!,
    named = (re: RegExp) => [...code.matchAll(re)].map((m) => m[1]!),
    // `const P = fakerPT_BR` makes P complete like faker
    roots = [...ROOTS, ...named(/\b(\w+)\s*=\s*faker(?:PT_BR)?\b(?!\.)/g)];
  let from: string[] = [];
  if (path.length === 1 && part.length >= 2) from = [...ROOTS, "row", "return", "const", ...named(/\b(?:const|let|function)\s+(\w+)/g)];
  else if (path.length === 2 && roots.includes(path[0]!)) from = Object.keys(FAKER);
  else if (path.length === 3 && roots.includes(path[0]!)) from = FAKER[path[1]!]?.split(" ") ?? [];
  const low = part.toLowerCase();
  return { part, options: [...new Set(from)].filter((n) => n !== part && n.toLowerCase().startsWith(low)).slice(0, 8) };
}
