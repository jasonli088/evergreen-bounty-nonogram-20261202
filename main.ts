import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const EMPTY = 1, FILLED = 2;

class Line {
  readonly stride: number;
  readonly base: number[] = [0];
  readonly span: number[];
  readonly cells: Int32Array;
  readonly runs: number[];
  readonly empty: Float64Array;
  readonly weight: Float64Array;
  readonly forward: Float64Array;
  readonly backward: Float64Array;

  constructor(cells: Int32Array, runs: number[]) {
    this.cells = cells;
    this.runs = runs;
    this.span = runs.map((length, i) => length + Number(i + 1 < runs.length));
    for (const length of this.span) this.base.push(this.base[this.base.length - 1] + length);
    this.stride = cells.length - this.base[runs.length] + 1;
    const states = (runs.length + 1) * this.stride;
    this.empty = new Float64Array(cells.length);
    this.weight = new Float64Array(states);
    this.forward = new Float64Array(states);
    this.backward = new Float64Array(states);
  }
}

class Solver {
  readonly width: number;
  readonly grid: Uint8Array;
  readonly lines: Line[];
  readonly trail: number[] = [];
  readonly queue: number[] = [];
  readonly queued: Uint8Array;
  readonly stale: Uint8Array;
  readonly values: Uint8Array;
  readonly blocked: Int32Array;
  readonly prefix: Float64Array;
  readonly white: Float64Array;
  readonly black: Float64Array;
  readonly cover: Int32Array;
  readonly rowMessage: Float64Array;
  readonly colMessage: Float64Array;
  readonly other: Int32Array;
  best: Uint8Array;
  bestCount = 0;
  left = 0;
  seed = 0;

  constructor(width: number, rows: number[][], columns: number[][]) {
    this.width = width;
    const height = rows.length;
    this.grid = new Uint8Array(width * height);
    this.best = this.grid.slice();
    this.lines = rows.map((runs, r) => new Line(Int32Array.from({ length: width }, (_, c) => r * width + c), runs));
    for (let c = 0; c < width; c++) {
      this.lines.push(new Line(Int32Array.from({ length: height }, (_, r) => r * width + c), columns[c]));
    }
    this.queued = new Uint8Array(this.lines.length);
    this.stale = this.queued.slice();
    const length = Math.max(width, height);
    this.values = new Uint8Array(length);
    this.blocked = new Int32Array(length + 1);
    this.prefix = new Float64Array(length + 1);
    this.white = new Float64Array(length);
    this.black = new Float64Array(length);
    this.cover = new Int32Array(length + 1);
    this.rowMessage = new Float64Array(this.grid.length);
    this.colMessage = new Float64Array(this.grid.length);
    this.other = Int32Array.from({ length: this.grid.length }, (_, i) => height + i % width);
  }

  enqueue(line: number) {
    if (!this.queued[line]) {
      this.queued[line] = 1;
      this.queue.push(line);
    }
  }

  set(cell: number, value: number, source = -1) {
    this.grid[cell] = value;
    this.trail.push(cell);
    const row = (cell / this.width) | 0, col = this.other[cell];
    if (row !== source) this.enqueue(row);
    if (col !== source) this.enqueue(col);
  }

  undo(depth: number) {
    this.queue.length = 0;
    this.queued.fill(0);
    while (this.trail.length > depth) {
      const cell = this.trail.pop()!;
      this.grid[cell] = 0;
      this.stale[(cell / this.width) | 0] = this.stale[this.other[cell]] = 1;
    }
  }

  // A state (run, gap) sits before the next run. Its cell index is the
  // minimum space used by earlier runs plus the number of optional blanks.
  scan(id: number, infer: boolean, incoming?: Float64Array, outgoing?: Float64Array, damping = 1) {
    const line = this.lines[id];
    const { cells, runs, base, span, stride, forward, backward, weight } = line;
    const { values, blocked, prefix, white, black, cover } = this;
    const n = cells.length, m = runs.length, end = m * stride, last = stride - 1;
    this.left -= 80 + 10 * n + weight.length * (incoming ? 18 : 8);
    if (stride <= 0) return false;
    for (let i = 0; i < n; i++) {
      const cell = cells[i];
      values[i] = this.grid[cell];
      blocked[i + 1] = blocked[i] + Number(values[i] === EMPTY);
      if (incoming) prefix[i + 1] = prefix[i] + incoming[cell];
    }
    for (let j = 0, state = 0; j < m; j++) {
      const run = runs[j], step = span[j], start = base[j];
      for (let g = 0; g < stride; g++, state++) {
        const pos = start + g, stop = pos + run;
        weight[state] = blocked[stop] === blocked[pos] && (step === run || values[stop] !== FILLED)
          ? (incoming ? Math.exp(prefix[stop] - prefix[pos]) : 1) : 0;
      }
    }
    forward.fill(0);
    forward[0] = 1;
    for (let j = 0, state = 0; j <= m; j++) {
      const start = base[j];
      for (let g = 0; g < stride; g++, state++) {
        const count = forward[state];
        if (!count) continue;
        if (g < last && values[start + g] !== FILLED) forward[state + 1] += count;
        if (j < m && weight[state]) forward[state + stride] = count * weight[state];
      }
    }
    const total = forward[end + last];
    if (!total) return false;
    white.fill(0, 0, n);
    if (incoming) black.fill(0, 0, n);
    else cover.fill(0, 0, n + 1);
    backward[end + last] = 1;
    for (let j = m; j >= 0; j--) {
      const start = base[j], run = runs[j], step = span[j];
      for (let g = last, state = j * stride + last; g >= 0; g--, state--) {
        if (state === end + last) continue;
        const count = forward[state], pos = start + g;
        if (!count) {
          backward[state] = 0;
          continue;
        }
        const blank = g < last && values[pos] !== FILLED ? backward[state + 1] : 0;
        const place = j < m && weight[state] ? weight[state] * backward[state + stride] : 0;
        backward[state] = blank + place;
        if (blank) white[pos] += count * blank;
        if (place) {
          const stop = pos + run;
          const ways = count * place;
          if (step > run) white[stop] += ways;
          if (incoming) {
            for (let i = pos; i < stop; i++) black[i] += ways;
          } else {
            cover[pos]++;
            cover[stop]--;
          }
        }
      }
    }
    if (incoming && outgoing) {
      for (let i = 0; i < n; i++) {
        if (values[i]) continue;
        const cell = cells[i];
        const message = Math.log(black[i] / white[i]) - incoming[cell];
        outgoing[cell] += damping * (Math.max(-5, Math.min(5, message)) - outgoing[cell]);
      }
    } else {
      let filled = 0;
      for (let i = 0; i < n; i++) {
        filled += cover[i];
        if (values[i]) continue;
        if (infer && (!filled || !white[i])) this.set(cells[i], filled ? FILLED : EMPTY, id);
        line.empty[i] = white[i] / total;
      }
      this.stale[id] = 0;
    }
    return true;
  }

  propagate() {
    for (let i = 0; i < this.queue.length; i++) {
      const id = this.queue[i];
      this.queued[id] = 0;
      if (this.left <= 0 || !this.scan(id, true)) return false;
    }
    this.queue.length = 0;
    if (this.trail.length > this.bestCount) {
      this.bestCount = this.trail.length;
      this.best.set(this.grid);
    }
    return true;
  }

  random() {
    let x = this.seed;
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    this.seed = x;
    return (x >>> 0) / 4294967296;
  }

  candidates(count: number, belief: boolean, noise: number, probing: boolean) {
    for (let i = 0; i < this.lines.length && this.left > 0; i++) {
      if (this.stale[i]) this.scan(i, false);
    }
    this.left -= 30 * this.grid.length;
    const cells = new Int32Array(count).fill(-1);
    const values = new Uint8Array(count);
    const scores = new Float64Array(count).fill(-Infinity);
    const h = this.lines.length - this.width;
    for (let r = 0, cell = 0; r < h; r++) {
      const row = this.lines[r].empty;
      for (let c = 0; c < this.width; c++, cell++) {
        if (this.grid[cell]) continue;
        const a = row[c], b = this.lines[h + c].empty[r];
        const odds = belief ? this.rowMessage[cell] + this.colMessage[cell] : Math.log((1 - a) * (1 - b) / (a * b));
        const score = (probing ? Math.max(Math.abs(a - 0.5), Math.abs(b - 0.5)) * 5 + Math.abs(a - b) * 2
          : Math.min(10, Math.abs(odds))) + (noise ? noise * this.random() : 0);
        for (let i = 0; i < count; i++) {
          if (score <= scores[i]) continue;
          for (let j = count - 1; j > i; j--) {
            scores[j] = scores[j - 1];
            cells[j] = cells[j - 1];
            values[j] = values[j - 1];
          }
          scores[i] = score;
          cells[i] = cell;
          values[i] = odds >= 0 ? FILLED : EMPTY;
          break;
        }
      }
    }
    return { cells, values };
  }

  beliefs(sweeps: number) {
    const h = this.lines.length - this.width;
    for (let sweep = 0; sweep < sweeps; sweep++) {
      for (let id = 0; id < this.lines.length && this.left > 0; id++) {
        const row = id < h;
        this.scan(id, false, row ? this.colMessage : this.rowMessage, row ? this.rowMessage : this.colMessage, 0.55);
      }
    }
  }

  search(budget: number, attempt: number, belief: boolean, probes: number) {
    this.left = budget;
    this.seed = Math.imul(attempt + 1, 0x9e3779b9);
    this.undo(0);
    this.rowMessage.fill(0);
    this.colMessage.fill(0);
    for (let i = 0; i < this.lines.length; i++) this.enqueue(i);
    let good = this.propagate(), guesses = 0;
    const branches: { depth: number; cell: number; alternate: number }[] = [];
    while (this.left > 0) {
      if (!good) {
        const branch = branches.pop();
        if (!branch) break;
        this.undo(branch.depth);
        this.set(branch.cell, branch.alternate);
        good = this.propagate();
        continue;
      }
      const depth = this.trail.length;
      if (depth === this.grid.length) return true;
      if (belief && (guesses & 7) === 0) this.beliefs(guesses ? 3 : 12);
      const { cells, values } = this.candidates(probes || 1, belief, attempt ? (belief ? 1.3 : 0.65) : 0, probes > 0);
      if (this.left <= 0) break;
      let cell = cells[0], value = values[0], impact = -1;
      for (let i = 0; i < probes && this.left > 0 && cells[i] >= 0; i++) {
        const variable = cells[i], first = values[i], second = first ^ 3;
        this.set(variable, first);
        const firstGood = this.propagate(), firstGain = this.trail.length - depth;
        if (firstGood && this.trail.length === this.grid.length) return true;
        this.undo(depth);
        if (this.left <= 0) break;
        this.set(variable, second);
        const secondGood = this.propagate(), secondGain = this.trail.length - depth;
        if (secondGood && this.trail.length === this.grid.length) return true;
        if (!firstGood) {
          cell = -1;
          good = secondGood;
          break;
        }
        this.undo(depth);
        if (!secondGood) {
          cell = -1;
          this.set(variable, first);
          good = this.propagate();
          break;
        }
        const score = Math.min(firstGain, secondGain) * 3 + Math.max(firstGain, secondGain);
        if (score > impact) {
          cell = variable;
          value = first;
          impact = score;
        }
      }
      if (cell >= 0 && this.left > 0) {
        branches.push({ depth, cell, alternate: value ^ 3 });
        this.set(cell, value);
        guesses++;
        good = this.propagate();
      }
    }
    return false;
  }

  output() {
    const rows = [];
    for (let start = 0; start < this.best.length; start += this.width) {
      let row = '';
      for (let i = start; i < start + this.width; i++) row += this.best[i] === FILLED ? '#' : '.';
      rows.push(row);
    }
    return rows.join('\n') + '\n';
  }
}

const input = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const output = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const puzzles = readdirSync(input, { withFileTypes: true }).filter(entry => entry.isDirectory()).map(({ name }) => {
  const [header, ...lines] = readFileSync(join(input, name, 'puzzle.txt'), 'utf8').split(/\r?\n/);
  const [width, height] = header.trim().split(/\s+/).map(Number);
  const clues = lines.slice(0, width + height).map(line => line.trim().split(/\s+/).map(Number).filter(run => run > 0));
  const solver = new Solver(width, clues.slice(0, height), clues.slice(height));
  const dir = join(output, name);
  mkdirSync(dir, { recursive: true });
  return { solver, file: join(dir, 'solution.txt'), solved: false, name };
}).sort((a, b) => a.solver.grid.length - b.solver.grid.length || a.name.localeCompare(b.name));

for (let attempt = 0; attempt < 8; attempt++) {
  for (const puzzle of puzzles) {
    if (puzzle.solved) continue;
    const { solver } = puzzle;
    const small = solver.grid.length < 1000;
    const belief = attempt % 3 === 1;
    const probes = belief ? 0 : (attempt % 3 === 0 ? 8 : 24);
    puzzle.solved = solver.search(small ? 25_000_000 : 100_000_000, attempt, belief, probes);
    if (attempt === 0 || puzzle.solved || attempt === 7) writeFileSync(puzzle.file, solver.output());
  }
}
