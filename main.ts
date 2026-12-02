// Deterministic nonogram solver, written from scratch.
//
// Method: exact line solving to a fixed point, then backtracking search with
// propagation. A line is solved with a small automaton DP over its block
// placements: forward reachability (plus a capped count of placements) and
// backward reachability, intersected to find the cells forced in every
// placement consistent with the cells already known. Search branches on the
// line with the fewest candidate placements (> 1) by trying each of its
// placements in turn (falling back to one cell when a line has too many
// placements to enumerate).
//
// Determinism: no wall clock, no Math.random, no environment input besides
// the input/output directory names. Work is budgeted by search nodes only,
// so two runs on the same input always produce byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Cell states in the grid.
const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Placement counts are capped here: only their order matters (fewest > 1),
// never the exact value.
const PLACEMENT_CAP = 1000000000;
// Work budgets counted in search nodes only, never in wall time. The
// large random puzzles are not solved by this search at any affordable
// node count (the kit's own reference search does not finish them
// either), so the budgets only bound the time spent failing on them;
// the solvable puzzles finish in a handful of nodes once probing works.
const NODES_PER_PUZZLE = 1500;
const NODES_TOTAL = 4000;
// A line is branched by trying each of its placements when it has at most
// this many; more than that falls back to branching on one cell.
const ENUM_LIMIT = 128;
// Probing runs at search depths up to this one, and repeats sweeps until
// a full sweep fixes nothing (at most this many sweeps per call).
const PROBE_DEPTH = 1;
const PROBE_ROUNDS = 8;
// Round 0 of probing samples at most this many unknown cells (strided)
// to judge whether probing is effective, instead of sweeping thousands
// of cells on a puzzle probing cannot help.
const PROBE_SAMPLE = 500;
// Guard against pathological recursion depth (each level assigns one cell).
const MAX_DEPTH = 4000;

let totalNodes = 0;

// One row or column: its clues and the DP automaton over its placements.
//
// States: gap j (0..k) means "j blocks placed, currently between blocks";
// (j, r) means "inside block j, r cells of it placed so far". The accepting
// state is gap k after the last cell. Transitions on an empty / filled cell
// are precomputed once per line.
class LineSolver {
  n: number;
  blocks: number[];
  k: number;
  gapK: number;
  acceptBlock: number;
  stateCount: number;
  nextEmpty: Int32Array;
  nextFilled: Int32Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  cntF: Float64Array;
  cntN: Float64Array;
  known: Int8Array;
  forced: Int8Array;
  lastCount: number;

  constructor(n: number, blocks: number[]) {
    this.n = n;
    this.blocks = blocks;
    this.k = blocks.length;
    this.gapK = this.k;
    // A placement may end with the last block touching the line's end, so
    // the completed final block is an accepting state alongside gap k.
    // (Set after `base` is built below; -1 when there are no blocks.)
    this.acceptBlock = -1;
    let s = this.k + 1;
    const base: number[] = new Array(this.k);
    for (let j = 0; j < this.k; j++) {
      base[j] = s;
      s += blocks[j];
    }
    this.stateCount = s;
    const S = s;
    if (this.k > 0) {
      this.acceptBlock = base[this.k - 1] + blocks[this.k - 1] - 1;
    }
    this.nextEmpty = new Int32Array(S).fill(-1);
    this.nextFilled = new Int32Array(S).fill(-1);
    for (let j = 0; j < this.k; j++) {
      // Gap after j blocks: stay in the gap on empty, start block j on filled.
      this.nextEmpty[j] = j;
      this.nextFilled[j] = base[j];
      for (let r = 1; r <= blocks[j]; r++) {
        const id = base[j] + (r - 1);
        if (r < blocks[j]) {
          // Still inside the block: only a filled cell continues it.
          this.nextFilled[id] = base[j] + r;
        } else {
          // Block complete: only an empty cell ends it, into gap j + 1.
          this.nextEmpty[id] = j + 1;
        }
      }
    }
    // Trailing gap: only empty cells.
    this.nextEmpty[this.k] = this.k;
    this.fwd = new Uint8Array((n + 1) * S);
    this.bwd = new Uint8Array((n + 1) * S);
    this.cntF = new Float64Array(S);
    this.cntN = new Float64Array(S);
    this.known = new Int8Array(n);
    this.forced = new Int8Array(n);
    this.lastCount = 1;
  }

  // Solve this line against `known` (0 unknown, 1 filled, 2 empty).
  // On success fills `forced` (0 = not forced, else the forced value) and
  // `lastCount` (capped number of consistent placements). Returns false
  // when no placement is consistent with the known cells.
  solve(): boolean {
    const { n, k, stateCount: S, nextEmpty, nextFilled, fwd, bwd, known, forced } = this;
    if (k === 0) {
      for (let i = 0; i < n; i++) {
        if (known[i] === FILLED) return false;
        forced[i] = known[i] === UNKNOWN ? EMPTY : 0;
      }
      this.lastCount = 1;
      return true;
    }
    // Forward reachability and placement counts, cell by cell.
    fwd.fill(0);
    fwd[0] = 1;
    this.cntF.fill(0);
    this.cntF[0] = 1;
    for (let i = 0; i < n; i++) {
      const rowF = i * S;
      const rowN = (i + 1) * S;
      const kv = known[i];
      this.cntN.fill(0);
      for (let s = 0; s < S; s++) {
        if (!fwd[rowF + s]) continue;
        const c = this.cntF[s];
        if (kv !== FILLED) {
          const e = nextEmpty[s];
          if (e >= 0) {
            fwd[rowN + e] = 1;
            let v = this.cntN[e] + c;
            if (v > PLACEMENT_CAP) v = PLACEMENT_CAP;
            this.cntN[e] = v;
          }
        }
        if (kv !== EMPTY) {
          const f = nextFilled[s];
          if (f >= 0) {
            fwd[rowN + f] = 1;
            let v = this.cntN[f] + c;
            if (v > PLACEMENT_CAP) v = PLACEMENT_CAP;
            this.cntN[f] = v;
          }
        }
      }
      this.cntF.set(this.cntN);
    }
    if (!fwd[n * S + this.gapK] && (this.acceptBlock < 0 || !fwd[n * S + this.acceptBlock])) return false;
    this.lastCount = this.cntF[this.gapK] + (this.acceptBlock >= 0 ? this.cntF[this.acceptBlock] : 0);
    if (this.lastCount > PLACEMENT_CAP) this.lastCount = PLACEMENT_CAP;
    // Backward reachability from either accepting state.
    bwd.fill(0);
    bwd[n * S + this.gapK] = 1;
    if (this.acceptBlock >= 0) bwd[n * S + this.acceptBlock] = 1;
    for (let i = n - 1; i >= 0; i--) {
      const rowC = i * S;
      const rowN = (i + 1) * S;
      const kv = known[i];
      for (let s = 0; s < S; s++) {
        let ok = 0;
        if (kv !== FILLED) {
          const e = nextEmpty[s];
          if (e >= 0 && bwd[rowN + e]) ok = 1;
        }
        if (!ok && kv !== EMPTY) {
          const f = nextFilled[s];
          if (f >= 0 && bwd[rowN + f]) ok = 1;
        }
        bwd[rowC + s] = ok;
      }
    }
    // A cell is forced when only one of its two values can appear in a
    // placement that is forward-reachable before it and backward-reachable
    // after it.
    for (let i = 0; i < n; i++) {
      const rowF = i * S;
      const rowN = (i + 1) * S;
      let canE = 0;
      let canF = 0;
      for (let s = 0; s < S; s++) {
        if (!fwd[rowF + s]) continue;
        const e = nextEmpty[s];
        if (e >= 0 && bwd[rowN + e]) canE = 1;
        const f = nextFilled[s];
        if (f >= 0 && bwd[rowN + f]) canF = 1;
        if (canE && canF) break;
      }
      if (!canE && !canF) return false;
      if (known[i] === UNKNOWN) {
        if (canE && !canF) forced[i] = EMPTY;
        else if (canF && !canE) forced[i] = FILLED;
        else forced[i] = 0;
      } else {
        forced[i] = 0;
      }
    }
    return true;
  }

  // Enumerate every placement consistent with `known`, using the fwd/bwd
  // tables from the last solve(). Returns null when there are more than
  // `limit` placements (the caller then falls back to cell branching).
  // Placements come out in a fixed order: FILLED before EMPTY at each
  // unknown cell. Only placements reaching an accepting state are listed:
  // the walk only follows a transition when the state after it is
  // backward-reachable, and bwd marks exactly the accepting states after
  // the last cell.
  enumeratePlacements(limit: number): Int8Array[] | null {
    const { n, k, stateCount: S, nextEmpty, nextFilled, bwd, known } = this;
    if (k === 0) {
      const pl = new Int8Array(n).fill(EMPTY);
      for (let i = 0; i < n; i++) if (known[i] === FILLED) return [];
      return [pl];
    }
    const out: Int8Array[] = [];
    const cur = new Int8Array(n);
    let over = false;
    const dfs = (i: number, state: number): void => {
      if (over) return;
      if (i === n) {
        out.push(cur.slice());
        if (out.length > limit) over = true;
        return;
      }
      const kv = known[i];
      if (kv !== EMPTY) {
        const f = nextFilled[state];
        if (f >= 0 && bwd[(i + 1) * S + f]) {
          cur[i] = FILLED;
          dfs(i + 1, f);
          if (over) return;
        }
      }
      if (kv !== FILLED) {
        const e = nextEmpty[state];
        if (e >= 0 && bwd[(i + 1) * S + e]) {
          cur[i] = EMPTY;
          dfs(i + 1, e);
        }
      }
    };
    dfs(0, 0);
    return over ? null : out;
  }
}

// One puzzle: the grid, one LineSolver per row then per column, and a
// worklist of lines to re-solve. A line is re-solved only when a cell on it
// changed, so propagation touches just the lines the last change affects.
class Puzzle {
  w: number;
  h: number;
  grid: Int8Array;
  lines: LineSolver[];
  queue: number[];
  qHead: number;
  inQueue: Uint8Array;
  nodes: number;
  exceeded: boolean;
  // Set false when a root probing sweep fixes almost nothing: probing is
  // then useless for this puzzle and is skipped at every depth.
  probeEffective: boolean;

  constructor(w: number, h: number, rowClues: number[][], colClues: number[][]) {
    this.w = w;
    this.h = h;
    this.grid = new Int8Array(w * h);
    this.lines = [];
    for (let r = 0; r < h; r++) this.lines.push(new LineSolver(w, rowClues[r]));
    for (let c = 0; c < w; c++) this.lines.push(new LineSolver(h, colClues[c]));
    this.queue = [];
    this.qHead = 0;
    this.inQueue = new Uint8Array(h + w);
    this.nodes = 0;
    this.exceeded = false;
    this.probeEffective = true;
  }

  enqueue(li: number): void {
    if (!this.inQueue[li]) {
      this.inQueue[li] = 1;
      this.queue.push(li);
    }
  }

  enqueueAll(): void {
    for (let li = 0; li < this.lines.length; li++) this.enqueue(li);
  }

  // Solve one line against the grid, apply the cells it forces, and enqueue
  // the crossing lines of every cell it changed. False on contradiction.
  solveLine(li: number): boolean {
    const line = this.lines[li];
    const { w, h, grid } = this;
    if (li < h) {
      const base = li * w;
      for (let i = 0; i < w; i++) line.known[i] = grid[base + i];
    } else {
      const c = li - h;
      for (let i = 0; i < h; i++) line.known[i] = grid[i * w + c];
    }
    if (!line.solve()) return false;
    const f = line.forced;
    if (li < h) {
      const base = li * w;
      for (let i = 0; i < w; i++) {
        const v = f[i];
        if (v !== 0 && grid[base + i] === UNKNOWN) {
          grid[base + i] = v;
          this.enqueue(h + i);
        }
      }
    } else {
      const c = li - h;
      for (let i = 0; i < h; i++) {
        const v = f[i];
        if (v !== 0 && grid[i * w + c] === UNKNOWN) {
          grid[i * w + c] = v;
          this.enqueue(i);
        }
      }
    }
    return true;
  }

  // Refresh one line's cached tables from the current grid without
  // changing the grid. Required before enumerating placements: the cached
  // tables may be stale from a probe trial or a failed branch whose grid
  // was restored, and enumerating from stale tables can miss the true
  // placement and wrongly prune the solution. False on contradiction.
  refreshLine(li: number): boolean {
    const line = this.lines[li];
    const { w, h, grid } = this;
    if (li < h) {
      const base = li * w;
      for (let i = 0; i < w; i++) line.known[i] = grid[base + i];
    } else {
      const c = li - h;
      for (let i = 0; i < h; i++) line.known[i] = grid[i * w + c];
    }
    return line.solve();
  }

  // Assign a whole line's placement to the grid, enqueueing the crossing
  // lines of every cell it newly determines.
  applyPlacement(li: number, pl: Int8Array): void {
    const { w, h, grid } = this;
    if (li < h) {
      const base = li * w;
      for (let i = 0; i < w; i++) {
        if (grid[base + i] === UNKNOWN) {
          grid[base + i] = pl[i];
          this.enqueue(h + i);
        }
      }
    } else {
      const c = li - h;
      for (let i = 0; i < h; i++) {
        if (grid[i * w + c] === UNKNOWN) {
          grid[i * w + c] = pl[i];
          this.enqueue(i);
        }
      }
    }
  }

  // Drain the worklist. False on contradiction.
  propagate(): boolean {
    while (this.qHead < this.queue.length) {
      const li = this.queue[this.qHead++];
      this.inQueue[li] = 0;
      if (!this.solveLine(li)) return false;
    }
    this.queue.length = 0;
    this.qHead = 0;
    return true;
  }

  // Probe every unknown cell: try both values with propagation; a value
  // that contradicts fixes the cell to the other value. Sweeps repeat
  // until a full sweep fixes nothing. Returns false when some cell
  // contradicts under both values (unsatisfiable from here). The grid is
  // left at a line-solving fixed point. When the first sweep fixes almost
  // nothing, no cascade is building and probing is ineffective for this
  // puzzle: it is switched off for the rest of the puzzle so it cannot
  // burn the budget. (A cascade starts from a handful of fixes, so the
  // first sweep is judged on whether it found any at all.)
  probe(): boolean {
    if (!this.probeEffective) return true;
    for (let round = 0; round < PROBE_ROUNDS; round++) {
      let cells: number[] = [];
      for (let i = 0; i < this.grid.length; i++) {
        if (this.grid[i] === UNKNOWN) cells.push(i);
      }
      if (cells.length === 0) return true;
      if (round === 0 && cells.length > PROBE_SAMPLE) {
        const step = cells.length / PROBE_SAMPLE;
        const sample: number[] = [];
        for (let i = 0; i < PROBE_SAMPLE; i++) sample.push(cells[Math.floor(i * step)]);
        cells = sample;
      }
      let fixed = 0;
      for (const cell of cells) {
        if (this.grid[cell] !== UNKNOWN) continue;
        const rowLi = Math.floor(cell / this.w);
        const colLi = this.h + (cell % this.w);
        const savedGrid = this.grid.slice();
        const savedQueue = this.queue.slice();
        const savedHead = this.qHead;
        const savedInQueue = this.inQueue.slice();
        const restore = (): void => {
          this.grid.set(savedGrid);
          this.queue.length = 0;
          this.queue.push(...savedQueue);
          this.qHead = savedHead;
          this.inQueue.set(savedInQueue);
        };
        this.grid[cell] = FILLED;
        this.enqueue(rowLi);
        this.enqueue(colLi);
        if (!this.propagate()) {
          // FILLED contradicts: the cell must be EMPTY.
          restore();
          this.grid[cell] = EMPTY;
          this.enqueue(rowLi);
          this.enqueue(colLi);
          if (!this.propagate()) return false;
          fixed++;
          continue;
        }
        restore();
        this.grid[cell] = EMPTY;
        this.enqueue(rowLi);
        this.enqueue(colLi);
        if (!this.propagate()) {
          // EMPTY contradicts: the cell must be FILLED.
          restore();
          this.grid[cell] = FILLED;
          this.enqueue(rowLi);
          this.enqueue(colLi);
          if (!this.propagate()) return false;
          fixed++;
          continue;
        }
        // Neither value contradicts: leave the cell unknown.
        restore();
      }
      if (round === 0 && fixed < 4) {
        this.probeEffective = false;
        return true;
      }
      if (fixed === 0) return true;
    }
    return true;
  }

  // Depth-first search with propagation at every node. At a fixed point
  // every line with unknown cells has at least two placements (one
  // placement would force the whole line), so the minimum cached placement
  // count over such lines is a valid branching choice.
  search(depth: number): boolean {
    this.nodes++;
    totalNodes++;
    if (this.nodes > NODES_PER_PUZZLE || totalNodes > NODES_TOTAL || depth > MAX_DEPTH) {
      this.exceeded = true;
      return false;
    }
    if (!this.propagate()) return false;
    if (depth <= PROBE_DEPTH && !this.probe()) return false;
    let firstUnknown = -1;
    for (let i = 0; i < this.grid.length; i++) {
      if (this.grid[i] === UNKNOWN) {
        firstUnknown = i;
        break;
      }
    }
    if (firstUnknown === -1) return true;
    let bestLine = -1;
    let bestCount = Infinity;
    for (let li = 0; li < this.lines.length; li++) {
      const line = this.lines[li];
      const n = line.n;
      let hasUnknown = false;
      if (li < this.h) {
        const base = li * this.w;
        for (let i = 0; i < n; i++) {
          if (this.grid[base + i] === UNKNOWN) {
            hasUnknown = true;
            break;
          }
        }
      } else {
        const c = li - this.h;
        for (let i = 0; i < n; i++) {
          if (this.grid[i * this.w + c] === UNKNOWN) {
            hasUnknown = true;
            break;
          }
        }
      }
      if (!hasUnknown) continue;
      const c = line.lastCount;
      if (c > 1 && c < bestCount) {
        bestCount = c;
        bestLine = li;
      }
    }
    // Branch on the chosen line: try each of its placements in turn when
    // there are few enough to enumerate, else fall back to branching on
    // the line's first unknown cell. Placements are tried in a fixed
    // order, FILLED before EMPTY at each cell.
    const savedGrid = this.grid.slice();
    const savedQueue = this.queue.slice();
    const savedHead = this.qHead;
    const savedInQueue = this.inQueue.slice();
    const restore = (): void => {
      this.grid.set(savedGrid);
      this.queue.length = 0;
      this.queue.push(...savedQueue);
      this.qHead = savedHead;
      this.inQueue.set(savedInQueue);
    };
    if (bestLine >= 0) {
      // Refresh the line's tables from the current grid first: they may
      // be stale from a restored probe trial or failed branch.
      if (!this.refreshLine(bestLine)) return false;
      const placements = this.lines[bestLine].enumeratePlacements(ENUM_LIMIT);
      if (placements !== null && placements.length > 1) {
        for (const pl of placements) {
          restore();
          this.applyPlacement(bestLine, pl);
          if (this.search(depth + 1)) return true;
          if (this.exceeded) return false;
        }
        return false;
      }
    }
    // Fallback: branch on a single cell of the chosen line (or, should
    // the choice above ever fail, the first unknown cell of the grid).
    let cell = -1;
    if (bestLine === -1) {
      cell = firstUnknown;
    } else if (bestLine < this.h) {
      const base = bestLine * this.w;
      for (let i = 0; i < this.w; i++) {
        if (this.grid[base + i] === UNKNOWN) {
          cell = base + i;
          break;
        }
      }
    } else {
      const c = bestLine - this.h;
      for (let i = 0; i < this.h; i++) {
        if (this.grid[i * this.w + c] === UNKNOWN) {
          cell = i * this.w + c;
          break;
        }
      }
    }
    const rowLi = Math.floor(cell / this.w);
    const colLi = this.h + (cell % this.w);
    this.grid[cell] = FILLED;
    this.enqueue(rowLi);
    this.enqueue(colLi);
    if (this.search(depth + 1)) return true;
    if (this.exceeded) return false;
    restore();
    this.grid[cell] = EMPTY;
    this.enqueue(rowLi);
    this.enqueue(colLi);
    if (this.search(depth + 1)) return true;
    return false;
  }
}

// puzzle.txt: first line "W H", then H lines of row clues top to bottom,
// then W lines of column clues left to right. A clue line holds the block
// lengths separated by spaces; a blank line or a lone 0 means no blocks.
function parsePuzzle(text: string): { w: number; h: number; rowClues: number[][]; colClues: number[][] } {
  const lines = text.split('\n');
  const [w, h] = lines[0]!.trim().split(/\s+/).map(Number);
  const clues: number[][] = [];
  for (let i = 1; i <= h! + w!; i++) {
    const raw = (lines[i] ?? '').trim();
    if (raw === '') {
      clues.push([]);
      continue;
    }
    clues.push(raw.split(/\s+/).map(Number).filter((v) => v !== 0));
  }
  return { w: w!, h: h!, rowClues: clues.slice(0, h!), colClues: clues.slice(h!) };
}

function solvePuzzle(w: number, h: number, rowClues: number[][], colClues: number[][]): Int8Array {
  const p = new Puzzle(w, h, rowClues, colClues);
  p.enqueueAll();
  p.search(0);
  // On success the grid is complete. On search failure (budget exhausted)
  // the grid stays partial and the unknown cells below become '.', so the
  // output is always well-formed; that puzzle simply scores 0.
  return p.grid;
}

for (const id of readdirSync(INPUT_DIR).sort()) {
  let text: string;
  try {
    text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
  } catch {
    continue;
  }
  const { w, h, rowClues, colClues } = parsePuzzle(text);
  let grid: Int8Array;
  try {
    grid = solvePuzzle(w, h, rowClues, colClues);
  } catch {
    grid = new Int8Array(w * h);
  }
  const rows: string[] = [];
  for (let r = 0; r < h; r++) {
    let s = '';
    for (let c = 0; c < w; c++) s += grid[r * w + c] === FILLED ? '#' : '.';
    rows.push(s);
  }
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), rows.join('\n') + '\n');
}
