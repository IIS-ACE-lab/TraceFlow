// services/visualization/vscode_monitor/test/commands.test.js
'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { execFileSync, spawnSync } = require('child_process');
const C = require('../commands');

test('make lines quote values and drop empty ones', () => {
  assert.equal(C.makeLine('experiment', { ENV: 'dev', PROJECT: 'MY_PROJECT', QUEUE: 'peony', FORCE: '' }),
    'make experiment ENV=dev PROJECT=MY_PROJECT QUEUE=peony');
  assert.equal(C.makeLine('orchestrate', { MODEL_ID: "a b'c" }), `make orchestrate MODEL_ID='a b'\\''c'`);
  assert.equal(C.makeLine('graph', { GRAPH_ID: 64 }), 'make graph GRAPH_ID=64');
  assert.throws(() => C.makeLine('x; rm -rf /', {}), /bad make target/);
  assert.throws(() => C.makeLine('graph', { 'A;B': 1 }), /bad make variable/);
});

test('sessions, logs and the env', () => {
  assert.equal(C.session('MY_PROJECT'), 'tf-MY_PROJECT');
  assert.equal(C.session('a b/c'), 'tf-a_b_c');
  assert.equal(C.logFile('queue', { QUEUE: 'peony', ENV: 'dev' }, 'MY_PROJECT'), 'projects/MY_PROJECT/artifacts/dev/tmux_logs/peony.txt');
  assert.equal(C.logFile('orchestrate', { MODEL_ID: 'ASCAD_MLPbest', DATASET: 'ascad', ENV: 'prod' }, 'MY_PROJECT'),
    'projects/MY_PROJECT/artifacts/prod/tmux_logs/orchestrate_ASCAD_MLPbest_ascad.txt');
  assert.equal(C.logFile('queue', { QUEUE: '../x', ENV: 'dev' }, 'P'), 'projects/P/artifacts/dev/tmux_logs/.._x.txt');
  assert.throws(() => C.logFile('test', { ENV: 'dev' }, ''), /no project folder/);
  assert.throws(() => C.logFile('test', {}, 'P'), /no ENV/);
  assert.match(C.envLine('make judge'), /conda activate sca && make judge$/);
  assert.equal(C.quote("it's"), `'it'\\''s'`);
  // no sudo: a file of someone else under projects/ is named, never taken over, and the line never fails
  assert.equal(C.ownLine(), '{ f="$(find projects -not -user "$(id -u)" -print -quit 2>/dev/null)"; [ -z "$f" ] || ' +
    'echo "projects/ holds files not owned by $(id -un) (first: $f): TraceFlow cannot write or remove them"; }');
  assert.doesNotMatch(C.ownLine(), /sudo|chown/);
  assert.match(C.shortLine('make judge'), /^\{ f="\$\(find projects -not -user.*cannot write or remove them"; \} && source .*conda activate sca && make judge$/);
  assert.equal(C.logFile('orchestrate', { MODEL_ID: 'M', DATASET: 'd', ENV: 'dev', BATCH: 'peony' }, 'P'), 'projects/P/artifacts/dev/tmux_logs/peony.txt');
  assert.match(C.shortLine('make graph GRAPH_ID=83', '/repo root'), /^cd '\/repo root' && \{ f="\$\(find projects/);   // the Makefile is at the root
});

test('the busy pattern matches a running make orchestrate/experiment/test only', () => {
  const re = new RegExp(C.BUSY_PATTERN);
  assert.ok(re.test('make experiment ENV=dev PROJECT=MY_PROJECT QUEUE=peony'));
  assert.ok(re.test('make orchestrate ENV=dev PROJECT=P'));
  assert.ok(re.test('/usr/bin/make ENV=dev PROJECT=P test'));
  assert.ok(!re.test('make graph GRAPH_ID=1'));
  assert.ok(!re.test('bash -lc set -o pipefail; source x && make experiment ENV=dev'));   // the wrapper, not make
  assert.ok(!re.test('python -m pytest tests/'));
  assert.ok(!re.test("node -e assert.match(x, /make experiment ENV=dev/)"));                   // mentions it only
  assert.ok(re.test('make -C /repo experiment QUEUE=bluet'));
  assert.ok(re.test('python -m core.cli orchestrate-cmd --project MY_PROJECT --dataset ascad --model-id M --env dev'));
  assert.ok(re.test('/usr/bin/python3.10 -m core.cli test-cmd --project P'));
  assert.ok(re.test('make reproduce ENV=dev PROJECT=MY_PROJECT BATCH=peony'));
  assert.ok(re.test('make import ENV=dev PROJECT=EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_released MODEL=mlp_best_desync0_released'));                // make import starts the stack too
  assert.ok(re.test('/venv/bin/python -m core.cli train-cmd --project MY_PROJECT --env dev -n a,b'));
  assert.ok(!re.test('python -m core.cli list-cmd'));
});

const tmux = spawnSync('tmux', ['-V']).status === 0;
// The tmux test runs a line in the sca env: only where activating it works (a CI runner may have conda without it).
const conda = spawnSync('bash', ['-lc', 'source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate sca && '
  + 'python -c "import sys; sys.exit(0 if sys.prefix.rstrip(\'/\').endswith(\'/sca\') else 1)"']).status === 0;

test('tmuxStart runs the line in the env, logs it, keeps the session open', { skip: !(tmux && conda) && 'tmux, or a working sca conda env, missing', timeout: 60000 }, async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'tf-'));
  const name = `tf-test-${process.pid}`;
  try {
    execFileSync('bash', ['-c', C.tmuxStart(name, dir, `python -c "import sys; print('hi from', sys.prefix.split('/')[-1]); sys.exit(3)"`, 'projects/P/artifacts/dev/tmux_logs/q.txt')]);
    let pane = '';
    for (let i = 0; i < 100 && !pane.includes('[traceflow]'); i++) {
      await new Promise(r => setTimeout(r, 200));
      pane = execFileSync('tmux', ['capture-pane', '-p', '-S', '-', '-t', name]).toString();
    }
    assert.match(pane, /finished, exit 3/);
    assert.match(fs.readFileSync(path.join(dir, 'projects', 'P', 'artifacts', 'dev', 'tmux_logs', 'q.txt'), 'utf8'), /hi from sca/);
    const cmd = execFileSync('tmux', C.tmuxBusy(name)).toString().trim();
    assert.equal(cmd, 'bash');                                    // idle: the line has ended
  } finally {
    spawnSync('tmux', ['kill-session', '-t', name]);
  }
});

test('the container log names the container on every line, in colour, as make orchestrate does', () => {
  assert.match(C.containerLogLine(), /^c="\$\(podman ps --format/);                                       // rootless: no sudo
  assert.match(C.containerLogLine(), /podman logs -f --tail 100 "\$c" 2>&1 \| sed -u "s\/\^\/\\x1b\[1;36m\$c \|\\x1b\[0m\/"$/);
});

test('the log file gets plain text: colour codes and redrawn progress bars removed, the terminal keeps them', () => {
  const { execFileSync } = require('child_process');
  const fs = require('fs'); const os = require('os'); const path = require('path');
  const log = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'tf-')), 'q.txt');
  const shown = execFileSync('bash', ['-c',
    `printf '\\033[1;36mside |\\033[0m [INFO] epoch 1   \\n 10%%\\r100%% done\\n' | ${C.teeToLog(log)}; sleep 0.3`]).toString();
  assert.match(shown, /\x1b\[1;36m/);                                  // the terminal still sees colours
  assert.equal(fs.readFileSync(log, 'utf8'), 'side | [INFO] epoch 1\n100% done\n');
});
