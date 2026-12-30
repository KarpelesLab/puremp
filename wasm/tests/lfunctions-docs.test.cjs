// Each Node example in the guide must run on its own from the package directory.
const assert = require('node:assert/strict');
const { execFileSync } = require('node:child_process');
const { readFileSync } = require('node:fs');
const { resolve } = require('node:path');
const test = require('node:test');

const cwd = resolve(__dirname, '..');
const guide = readFileSync(resolve(cwd, 'LFUNCTIONS.md'), 'utf8');
const examples = [...guide.matchAll(/^```js\r?\n([\s\S]*?)^```\r?$/gm)];
assert.ok(examples.length, 'expected JavaScript examples in LFUNCTIONS.md');

for (const match of examples) {
    const line = guide.slice(0, match.index).split('\n').length + 1;
    test(`LFUNCTIONS.md line ${line}`, () => {
        execFileSync(process.execPath, ['-e', match[1]], { cwd });
    });
}
