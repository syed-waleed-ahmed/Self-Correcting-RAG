import assert from "node:assert/strict";
import { test } from "node:test";
import { ApiError, describeError } from "./errors.ts";

const id = "545417ee-0000-4000-8000-000000000000";

test("the request number stands on a line of its own, below the server's text", () => {
  const text = "The file could not be read as text (empty, encrypted or malformed).";
  assert.equal(describeError(new ApiError(422, "unreadable_document", text, id)), `${text}\nRequest 545417ee`);
  assert.equal(describeError(new ApiError(422, "unreadable_document", text)), text);
  assert.equal(describeError(new ApiError(500, "internal_error", "One.\nTwo.", id)), "One. Two.\nRequest 545417ee");
});

test("a failure with an explanation of its own needs no request number", () => {
  assert.doesNotMatch(describeError(new ApiError(404, "not_found", "Not found.", id)), /Request|\n/);
  assert.equal(
    describeError(new ApiError(429, "rate_limited", "Slow down.", id, 40)),
    "Too many requests in a short time. Try again in 40 s.",
  );
});
