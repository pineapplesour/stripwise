// Lets `node --test test/` (directory form) run the same suite as `npm test` (node --test test/*.test.mjs).
for (const f of ["./parity.test.mjs", "./signal.test.mjs"]) import(f);
