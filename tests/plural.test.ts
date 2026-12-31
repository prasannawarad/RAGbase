import { expect, it } from "vitest";
import { plural } from "@/lib/client/plural";

it("uses the singular for one only", () => {
  expect([0, 1, 2].map((n) => plural(n, "document"))).toEqual(["0 documents", "1 document", "2 documents"]);
  expect(plural(1, "query", "queries")).toBe("1 query");
  expect(plural(0, "query", "queries")).toBe("0 queries");
});
