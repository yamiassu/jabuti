import { expect, test } from "bun:test";
import { complete } from "./complete.ts";

const at = (code: string) => complete(code, code.length).options;

test("completes faker paths, aliases and declared names", () => {
  expect(at("faker.per")).toEqual(["person"]);
  expect(at("fakerPT_BR.person.full")).toEqual(["fullName"]);
  expect(at("const P = fakerPT_BR;\nP.location.ci")).toEqual(["city"]);
  expect(at("const title = 1; ti")).toEqual(["title"]);
  expect(at("obj.per")).toEqual([]);
  expect(at("return")).toEqual([]);
  expect(complete("faker.person", 8).options).toEqual([]);
});
