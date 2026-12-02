import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const EMPTY = 1, FILLED = 2;

class Line {
  readonly stride: number;
  readonly base: number[] = [0];
  readonly cells: Int32Array;
  readonly runs: number[];
  readonly empty: Float64Array;
  readonly weight: Float64Array;
  readonly forward: Float64Array;
  readonly backward: Float64Array;

  constructor(cells: Int32Array, runs: number[]) {
    this.cells = cells;
    this.runs = runs;
    for (let i = 0; i < runs.length; i++) this.base.push(this.base[i] + runs[i] + Number(i + 1 < runs.length));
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
  learning?: Learning;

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

  prepare(budget: number, attempt: number) {
    this.left = budget;
    this.seed = Math.imul(attempt + 1, 0x9e3779b9);
    this.undo(0);
    this.rowMessage.fill(0);
    this.colMessage.fill(0);
    for (let i = 0; i < this.lines.length; i++) this.enqueue(i);
  }

  set(cell: number, value: number, source = -1) {
    this.grid[cell] = value;
    this.learning?.record(cell, value, source, this.trail.length);
    this.trail.push(cell);
    const row = (cell / this.width) | 0, col = this.other[cell];
    if (row !== source) this.enqueue(row);
    if (col !== source) this.enqueue(col);
  }

  undo(depth: number) {
    this.queue.length = 0;
    this.queued.fill(0);
    if (this.learning) this.learning.checked = depth;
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
    const { cells, runs, base, stride, forward, backward, weight } = line;
    const { values, blocked, prefix, white, black, cover } = this;
    const n = cells.length, m = runs.length, end = m * stride, last = stride - 1;
    this.left -= 80 + 10 * n + weight.length * (incoming ? 18 : 8);
    if (stride <= 0) return false;
    prefix[0] = 1;
    let open = 0;
    for (let i = 0; i < n; i++) {
      const cell = cells[i];
      values[i] = this.grid[cell];
      if (!values[i]) open++;
      blocked[i + 1] = blocked[i] + Number(values[i] === EMPTY);
      if (incoming) prefix[i + 1] = values[i] ? prefix[i] : prefix[i] * Math.exp(incoming[cell]);
    }
    if (!open) {
      if (incoming) return true;
      this.stale[id] = 0;
      let run = 0, index = 0;
      for (let i = 0; i <= n; i++) {
        if (i < n && values[i] === FILLED) run++;
        else if (run) {
          if (run !== runs[index++]) return false;
          run = 0;
        }
      }
      return index === m;
    }
    for (let j = 0, state = 0; j < m; j++) {
      const run = runs[j], separator = j + 1 < m, start = base[j];
      for (let g = 0; g < stride; g++, state++) {
        const pos = start + g, stop = pos + run;
        weight[state] = blocked[stop] === blocked[pos] && (!separator || values[stop] !== FILLED)
          ? (incoming ? prefix[stop] / prefix[pos] : 1) : 0;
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
      const start = base[j], run = runs[j], separator = j + 1 < m;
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
          if (separator) white[stop] += ways;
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
    let i = 0;
    while (i < this.queue.length || (this.learning && this.learning.checked < this.trail.length)) {
      if (this.left <= 0) return false;
      if (this.learning && this.learning.checked < this.trail.length) {
        if (!this.learning.check()) return false;
      } else {
        const id = this.queue[i++];
        this.queued[id] = 0;
        if (this.scan(id, true)) continue;
        if (this.learning) this.learning.conflict = id;
        return false;
      }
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
    if (!belief || probing) {
      for (let i = 0; i < this.lines.length && this.left > 0; i++) {
        if (this.stale[i]) this.scan(i, false);
      }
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
    // Alternate row and column factors, passing damped extrinsic log odds.
    const h = this.lines.length - this.width;
    for (let sweep = 0; sweep < sweeps; sweep++) {
      for (let id = 0; id < this.lines.length && this.left > 0; id++) {
        const row = id < h;
        this.scan(id, false, row ? this.colMessage : this.rowMessage, row ? this.rowMessage : this.colMessage, 0.55);
      }
    }
  }

  search(budget: number, attempt: number, belief: boolean, probes: number, pins?: Uint8Array) {
    this.prepare(budget, attempt);
    if (pins) {
      for (let i = 0; i < pins.length; i++) if (pins[i]) this.set(i, pins[i]);
    }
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
      if (belief && (guesses & 1) === 0) this.beliefs(guesses ? 4 : 20);
      const { cells, values } = this.candidates(probes || 1, belief, attempt ? (belief ? 0.25 : 0.65) : 0, probes > 0);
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
    return this.bestCount === this.grid.length;
  }

  repair(radius: number, budget: number, attempt: number) {
    // Release cells near unresolved regions and use the same exact search.
    const pins = this.best.slice(), unknown = [];
    for (let i = 0; i < pins.length; i++) if (!pins[i]) unknown.push(i);
    for (const cell of unknown) {
      const row = (cell / this.width) | 0, col = cell % this.width;
      for (let r = Math.max(0, row - radius); r <= Math.min((pins.length / this.width) - 1, row + radius); r++) {
        const reach = radius - Math.abs(row - r);
        pins.fill(0, r * this.width + Math.max(0, col - reach), r * this.width + Math.min(this.width, col + reach + 1));
      }
    }
    return this.search(budget, attempt, radius >= 5, radius >= 5 ? 0 : 6, pins);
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

class Learning {
  readonly solver: Solver;
  readonly watched: number[][];
  readonly clauses: number[][] = [];
  readonly boundaries: number[] = [];
  readonly level: Int32Array;
  readonly source: Int32Array;
  readonly position: Int32Array;
  readonly seen: Int32Array;
  readonly phase: Uint8Array;
  readonly activity: Float64Array;
  readonly bias: Float64Array;
  checked = 0;
  conflict = -1;
  stamp = 0;
  bump = 1;

  constructor(solver: Solver) {
    this.solver = solver;
    const n = solver.grid.length;
    this.watched = Array.from({ length: n * 2 }, () => []);
    this.level = new Int32Array(n);
    this.source = new Int32Array(n);
    this.position = new Int32Array(n);
    this.seen = new Int32Array(n);
    this.phase = new Uint8Array(n);
    this.activity = new Float64Array(n);
    this.bias = new Float64Array(n);
  }

  record(cell: number, value: number, source: number, position: number) {
    this.level[cell] = this.boundaries.length;
    this.source[cell] = source;
    this.position[cell] = position;
    this.phase[cell] = value;
  }

  private add(clause: number[]) {
    const index = this.clauses.length;
    this.clauses.push(clause);
    if (clause.length > 1) {
      this.watched[clause[0]].push(index);
      this.watched[clause[1]].push(index);
    }
    return -index - 2;
  }

  check() {
    const { solver } = this;
    const cell = solver.trail[this.checked++];
    const literal = 2 * cell + (2 - solver.grid[cell]);
    const links = this.watched[literal];
    solver.left -= 8 + links.length * 20;
    let i = 0;
    while (i < links.length) {
      const index = links[i], clause = this.clauses[index];
      if (clause[0] === literal) [clause[0], clause[1]] = [clause[1], clause[0]];
      const other = clause[0], value = solver.grid[other >> 1];
      if (value === (other & 1) + 1) {
        i++;
        continue;
      }
      solver.left -= clause.length * 4;
      let j = 2;
      for (; j < clause.length; j++) {
        const replacement = clause[j], value = solver.grid[replacement >> 1];
        if (value !== (2 - (replacement & 1))) break;
      }
      if (j < clause.length) {
        clause[1] = clause[j];
        clause[j] = literal;
        this.watched[clause[1]].push(index);
        links[i] = links[links.length - 1];
        links.pop();
      } else {
        if (value) {
          this.conflict = -index - 2;
          return false;
        }
        solver.set(other >> 1, (other & 1) + 1, -index - 2);
        i++;
      }
    }
    return true;
  }

  resolve() {
    const { solver, position, level, seen } = this;
    const depth = this.boundaries.length;
    if (!depth || this.clauses.length >= 10000) return false;
    const clause = [-1];
    const stamp = ++this.stamp;
    let open = 0, cursor = solver.trail.length, reason = this.conflict, pivot = -1;
    let jump = 0;
    // Resolve the most recent assignments until one current-level literal
    // remains. A line reason uses its assignments from before the inference.
    do {
      const line = reason >= 0;
      const dependencies = line ? solver.lines[reason].cells : this.clauses[-reason - 2];
      solver.left -= 12 * dependencies.length;
      for (let i = 0; i < dependencies.length; i++) {
        const cell = line ? dependencies[i] : dependencies[i] >> 1;
        if (!solver.grid[cell] || position[cell] >= cursor || seen[cell] === stamp || !level[cell]) continue;
        seen[cell] = stamp;
        this.activity[cell] += this.bump;
        if (level[cell] === depth) open++;
        else {
          const literal = 2 * cell + (2 - solver.grid[cell]);
          clause.push(literal);
          if (level[cell] > jump) {
            jump = level[cell];
            clause[clause.length - 1] = clause[1];
            clause[1] = literal;
          }
        }
      }
      do {
        if (cursor === this.boundaries[depth - 1]) return false;
        pivot = solver.trail[--cursor];
      } while (seen[pivot] !== stamp);
      reason = this.source[pivot];
    } while (--open > 0);
    const value = solver.grid[pivot] ^ 3;
    clause[0] = 2 * pivot + value - 1;
    solver.undo(this.boundaries[jump]);
    this.boundaries.length = jump;
    solver.set(pivot, value, this.add(clause));
    this.bump *= 1.05;
    if (this.bump > 1e100) {
      this.bump *= 1e-100;
      for (let i = 0; i < this.activity.length; i++) this.activity[i] *= 1e-100;
    }
    return true;
  }

  run(budget: number, attempt: number, useBelief: boolean) {
    const { solver } = this;
    solver.prepare(budget, attempt);
    solver.learning = this;
    let conflicts = 0, restart = 64, interval = 64, decisions = 0;
    let good = solver.propagate();
    while (solver.left > 0) {
      if (!good) {
        conflicts++;
        if (!this.resolve()) break;
        good = solver.propagate();
        continue;
      }
      if (solver.trail.length === solver.grid.length) break;
      if (conflicts >= restart && this.boundaries.length) {
        solver.undo(this.boundaries[0]);
        this.boundaries.length = 0;
        interval = Math.ceil(interval * 1.35);
        restart = conflicts + interval;
      }
      if (useBelief && (!decisions || (decisions % 24 === 0 && this.boundaries.length))) solver.beliefs(decisions ? 3 : 16);
      if (!decisions) {
        for (let i = 0; i < this.bias.length; i++) this.bias[i] = solver.random() * 0.1;
      }
      let cell = -1, max = -Infinity;
      solver.left -= 16 * solver.grid.length;
      for (let i = 0; i < solver.grid.length; i++) {
        if (solver.grid[i]) continue;
        const r = (i / solver.width) | 0, c = i % solver.width;
        const a = solver.lines[r].empty[c], b = solver.lines[solver.other[i]].empty[r];
        const confidence = useBelief ? Math.abs(solver.rowMessage[i] + solver.colMessage[i]) * 0.1 : Math.abs(a + b - 1);
        const score = this.activity[i] + this.bump * (confidence + this.bias[i]) * 0.15;
        if (score > max) {
          cell = i;
          max = score;
        }
      }
      const r = (cell / solver.width) | 0, c = cell % solver.width;
      const filled = useBelief ? solver.rowMessage[cell] + solver.colMessage[cell] > 0
        : solver.lines[r].empty[c] + solver.lines[solver.other[cell]].empty[r] < 1;
      this.boundaries.push(solver.trail.length);
      solver.set(cell, this.phase[cell] || (filled ? FILLED : EMPTY));
      decisions++;
      good = solver.propagate();
    }
    solver.learning = undefined;
    return solver.bestCount === solver.grid.length;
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
  return { solver, file: join(dir, 'solution.txt'), solved: false, repaired: 0, name };
}).sort((a, b) => a.solver.grid.length - b.solver.grid.length || Number(a.name > b.name) - Number(a.name < b.name));

// The shared ceiling includes both weighted and unweighted line passes and
// leaves room for variation in execution speed without consulting a clock.
let work = 7_500_000_000;
for (const puzzle of puzzles) {
  const { solver, file } = puzzle;
  const large = solver.grid.length >= 3000;
  const budget = large ? 250_000_000 : 100_000_000;
  puzzle.solved = large ? new Learning(solver).run(budget, 0, true) : solver.search(budget, 0, false, 8);
  work -= budget - solver.left;
  writeFileSync(file, solver.output());
}

for (let round = 0; round < 4 && work > 0; round++) {
  for (const puzzle of puzzles) {
    if (puzzle.solved || work <= 0) continue;
    const { solver, file } = puzzle;
    if (solver.bestCount > puzzle.repaired && solver.bestCount >= solver.grid.length * 0.86) {
      for (const radius of [2, 4, 7, 11, 17]) {
        const budget = Math.min(work, 120_000_000);
        puzzle.solved = solver.repair(radius, budget, round < 2 ? 0 : round);
        work -= budget - solver.left;
        if (puzzle.solved || work <= 0) break;
      }
      puzzle.repaired = solver.bestCount;
    }
    if (!puzzle.solved && work > 0) {
      const budget = Math.min(work, round === 0 ? 1_200_000_000 : 800_000_000);
      puzzle.solved = round === 1
        ? new Learning(solver).run(budget, 1, false)
        : solver.search(budget, round, true, 0);
      work -= budget - solver.left;
    }
    if (puzzle.solved) writeFileSync(file, solver.output());
  }
}
for (const { solved, file, solver } of puzzles) {
  if (!solved) writeFileSync(file, solver.output());
}
