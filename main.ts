// Nonogram solver — exact line solving, probing, depth-first search.
//
// One program answers a whole set of 10 puzzles in a single run. It is
// deterministic: no clock, no randomness, no environment-dependent choice.
// Work is budgeted in line solves, counted per puzzle, so two runs on the
// same input produce byte-identical output.
//
// Method, per puzzle:
//   1. Propagate exact per-line deductions to a fixed point (rows then
//      columns, only dirty lines re-solved).
//   2. Probe: when few cells are still unknown, try each unknown cell both
//      ways; a value that contradicts is ruled out, and cells both trials
//      agree on are fixed. Repeat until a full pass moves nothing.
//   3. Depth-first search, branching on the first unknown cell of the line
//      with the fewest unknown cells, FILLED first. The first complete
//      clue-satisfying grid wins; anything else is answered with the most
//      settled partial grid seen (unknowns written as '.').
// A line solve reuses preallocated scratch buffers instead of allocating
// fresh tables on every call — that is the main speed win over a naive
// implementation of the same algorithm.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNK = 0;
const FIL = 1;
const EMP = 2;

// Work budget (line solves) by puzzle size, max side:
// small puzzles solve in milliseconds and get a generous budget; the big
// tier (60-70 a side) is capped — burning the whole budget there bought no
// extra solves in testing, it only burns wall time for the whole set.
function budgetFor(maxSide: number): number {
  if (maxSide <= 30) return 200000;
  if (maxSide <= 50) return 200000;
  return 60000;
}
// Probing only runs while the unknown count is at most this: probing a
// mostly-unknown grid costs many trials and settles almost nothing. The
// medium tier needs a bound above ~1500 unknowns (its stuck grids sit
// there); 2500 keeps the big tier's wide-open cores out of probing.
const PROBE_MAX_UNKNOWNS = 2500;

// ---- puzzle ---------------------------------------------------------------

function parsePuzzle(text: string) {
  const lines = text.trim().split(/\r?\n/);
  const head = lines[0].trim().split(/\s+/);
  const w = Number(head[0]);
  const h = Number(head[1]);
  const clue = (s: string) => (s.trim() === '0' ? [] : s.trim().split(/\s+/).map(Number));
  return {
    w,
    h,
    rows: lines.slice(1, 1 + h).map(clue),
    cols: lines.slice(1 + h, 1 + h + w).map(clue),
  };
}

// ---- exact line solver ----------------------------------------------------
// Scratch tables, allocated once per puzzle and reused by every line solve.
// fwd[j][i]: blocks 0..j-1 fit inside cells [0, i). bwd[j][i]: blocks
// j..k-1 fit inside cells [i, L). Both are flat, row-major.
class LineTables {
  fwd: Uint8Array;
  bwd: Uint8Array;
  ePre: Int16Array;
  fPre: Int16Array;
  canE: Uint8Array;
  mark: Int32Array;
  constructor(maxLen: number, maxBlocks: number) {
    this.fwd = new Uint8Array((maxBlocks + 1) * (maxLen + 1));
    this.bwd = new Uint8Array((maxBlocks + 1) * (maxLen + 2));
    this.ePre = new Int16Array(maxLen + 1);
    this.fPre = new Int16Array(maxLen + 1);
    this.canE = new Uint8Array(maxLen);
    this.mark = new Int32Array(maxLen + 1);
  }

  // Solve one line exactly. `line` holds the current cells, `out` receives
  // the forced cells (UNK where placements disagree). False = no placement
  // of the clue fits the known cells (contradiction).
  solve(line: Int8Array, clue: number[], out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    const { fwd, bwd, ePre, fPre, canE, mark } = this;
    const W1 = L + 1;
    const W2 = L + 2;
    ePre[0] = 0;
    fPre[0] = 0;
    for (let i = 0; i < L; i++) {
      ePre[i + 1] = ePre[i] + (line[i] === EMP ? 1 : 0);
      fPre[i + 1] = fPre[i] + (line[i] === FIL ? 1 : 0);
    }
    // Forward pass: first j blocks inside the first i cells.
    // (The empty/filled prefix counts are read inline: noE(a, b) is
    // ePre[b] - ePre[a] === 0, noF(a, b) is fPre[b] - fPre[a] === 0.)
    for (let i = 0; i <= L; i++) fwd[i] = fPre[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      fwd[base] = 0; // no block fits in zero cells (stale values otherwise leak across reused tables)
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        // Cell i-1 empty: the j blocks already fit before it.
        if (fwd[base + i - 1] === 1 && line[i - 1] !== FIL) ok = 1;
        // Or block j-1 ends exactly at i.
        const s = i - len;
        if (ok === 0 && s >= 0 && ePre[i] - ePre[s] === 0) {
          if (j === 1) {
            if (fwd[s] === 1) ok = 1;
          } else if (s >= 1 && line[s - 1] !== FIL && fwd[prev + s - 1] === 1) {
            ok = 1;
          }
        }
        fwd[base + i] = ok;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;

    // Backward pass: blocks j..k-1 inside cells [i, L).
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = fPre[L] - fPre[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      bwd[base + L] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        // Cell i empty: the remaining blocks fit after it.
        if (line[i] !== FIL && bwd[base + i + 1] === 1) ok = 1;
        // Or block j starts exactly at i.
        const e = i + len;
        if (ok === 0 && e <= L && ePre[e] - ePre[i] === 0) {
          if (j === k - 1) {
            if (bwd[k * W2 + e] === 1) ok = 1;
          } else if (e < L && line[e] !== FIL && bwd[next + e + 1] === 1) {
            ok = 1;
          }
        }
        bwd[base + i] = ok;
      }
    }

    // A cell can be empty when some split of the blocks leaves it out.
    // (A cell already known filled can never be empty.)
    for (let c = 0; c < L; c++) {
      if (line[c] === FIL) {
        canE[c] = 0;
        continue;
      }
      let e = 0;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          e = 1;
          break;
        }
      }
      canE[c] = e;
    }
    // A cell is forced filled when every placement of some block covers it:
    // mark each feasible block placement's span, then sweep the running sum.
    for (let i = 0; i <= L; i++) mark[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (ePre[s + len] - ePre[s] !== 0) continue;
        const left =
          j === 0
            ? fwd[s] === 1
            : s >= 1 && line[s - 1] !== FIL && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1
            ? bwd[k * W2 + e] === 1
            : e < L && line[e] !== FIL && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        mark[s]++;
        mark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += mark[c];
      const f = run > 0;
      const e = canE[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNK : f ? FIL : EMP;
    }
    return true;
  }
}

// ---- solver ---------------------------------------------------------------

type Status = 'solved' | 'stuck' | 'contradiction' | 'budget';

class Solver {
  p: ReturnType<typeof parsePuzzle>;
  tables: LineTables;
  work = 0;
  budget: number;
  rowDirty: Uint8Array;
  colDirty: Uint8Array;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
  best: Int8Array | null = null;
  bestUnknowns = Infinity;

  constructor(p: ReturnType<typeof parsePuzzle>) {
    this.p = p;
    const maxLen = Math.max(p.w, p.h);
    let maxBlocks = 0;
    for (const c of p.rows) maxBlocks = Math.max(maxBlocks, c.length);
    for (const c of p.cols) maxBlocks = Math.max(maxBlocks, c.length);
    this.tables = new LineTables(maxLen, maxBlocks);
    this.budget = budgetFor(maxLen);
    this.rowDirty = new Uint8Array(p.h);
    this.colDirty = new Uint8Array(p.w);
    this.rowBuf = new Int8Array(p.w);
    this.rowOut = new Int8Array(p.w);
    this.colBuf = new Int8Array(p.h);
    this.colOut = new Int8Array(p.h);
  }

  countUnknown(grid: Int8Array): number {
    let n = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNK) n++;
    return n;
  }

  remember(grid: Int8Array): void {
    const n = this.countUnknown(grid);
    if (n < this.bestUnknowns) {
      this.bestUnknowns = n;
      this.best = grid.slice();
    }
  }

  // Check a complete grid against every clue.
  verify(grid: Int8Array): boolean {
    const { w, h, rows, cols } = this.p;
    const same = (a: number[], b: number[]) =>
      a.length === b.length && a.every((v, i) => v === b[i]);
    const clueOf = (cells: Int8Array) => {
      const out: number[] = [];
      let run = 0;
      for (const c of cells) {
        if (c === FIL) run++;
        else if (run > 0) {
          out.push(run);
          run = 0;
        }
      }
      if (run > 0) out.push(run);
      return out;
    };
    for (let y = 0; y < h; y++) {
      if (!same(clueOf(grid.subarray(y * w, (y + 1) * w)), rows[y])) return false;
    }
    for (let x = 0; x < w; x++) {
      const col = new Int8Array(h);
      for (let y = 0; y < h; y++) col[y] = grid[y * w + x];
      if (!same(clueOf(col), cols[x])) return false;
    }
    return true;
  }

  // Does a complete line (no unknowns) match its clue? O(L), and not
  // counted as work: a cheap run-length check.
  lineMatches(buf: Int8Array, len: number, clue: number[]): boolean {
    let bi = 0;
    let run = 0;
    for (let i = 0; i < len; i++) {
      if (buf[i] === FIL) run++;
      else if (run > 0) {
        if (bi >= clue.length || clue[bi] !== run) return false;
        bi++;
        run = 0;
      }
    }
    if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
    }
    return bi === clue.length;
  }

  // Mark exactly the rows/columns of the given cells dirty (clearing any
  // stale flags first), for a targeted re-settle after probe agreements.
  markCells(cells: number[]): void {
    this.rowDirty.fill(0);
    this.colDirty.fill(0);
    const { w } = this.p;
    for (const i of cells) {
      this.rowDirty[Math.floor(i / w)] = 1;
      this.colDirty[i % w] = 1;
    }
  }

  // Propagate exact line deductions to a fixed point. Only lines flagged
  // dirty are re-solved; seedRow/seedCol restrict the first pass to the
  // lines a trial or branch changed (the grid passed in is otherwise
  // already settled). keepFlags reuses the dirty flags the caller marked
  // instead of resetting them. Mutates grid. Returns the settle status.
  settle(grid: Int8Array, seedRow = -1, seedCol = -1, keepFlags = false): Status {
    const { w, h, rows, cols } = this.p;
    const { rowDirty, colDirty, rowBuf, rowOut, colBuf, colOut } = this;
    if (!keepFlags) {
      if (seedRow < 0) {
        rowDirty.fill(1);
        colDirty.fill(1);
      } else {
        rowDirty.fill(0);
        colDirty.fill(0);
        rowDirty[seedRow] = 1;
        colDirty[seedCol] = 1;
      }
    }
    for (;;) {
      let moved = false;
      for (let y = 0; y < h; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unk = 0;
        for (let x = 0; x < w; x++) {
          rowBuf[x] = grid[y * w + x];
          if (rowBuf[x] === UNK) unk++;
        }
        // A completed line still needs its clue checked: a trial or branch
        // can complete a line inconsistently while unknowns remain elsewhere,
        // and that must prune here instead of at the whole grid.
        if (unk === 0) {
          if (!this.lineMatches(rowBuf, w, rows[y])) return 'contradiction';
          continue;
        }
        if (++this.work > this.budget) return 'budget';
        if (!this.tables.solve(rowBuf, rows[y], rowOut)) return 'contradiction';
        for (let x = 0; x < w; x++) {
          if (rowOut[x] !== rowBuf[x]) {
            grid[y * w + x] = rowOut[x];
            colDirty[x] = 1;
            moved = true;
          }
        }
      }
      for (let x = 0; x < w; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unk = 0;
        for (let y = 0; y < h; y++) {
          colBuf[y] = grid[y * w + x];
          if (colBuf[y] === UNK) unk++;
        }
        if (unk === 0) {
          if (!this.lineMatches(colBuf, h, cols[x])) return 'contradiction';
          continue;
        }
        if (++this.work > this.budget) return 'budget';
        if (!this.tables.solve(colBuf, cols[x], colOut)) return 'contradiction';
        for (let y = 0; y < h; y++) {
          if (colOut[y] !== colBuf[y]) {
            grid[y * w + x] = colOut[y];
            rowDirty[y] = 1;
            moved = true;
          }
        }
      }
      if (!moved) break;
    }
    if (this.countUnknown(grid) === 0) {
      return this.verify(grid) ? 'solved' : 'contradiction';
    }
    return 'stuck';
  }

  // One trial: set one cell, settle from its row and column only.
  trial(grid: Int8Array, cell: number, value: number): { grid: Int8Array; status: Status } {
    const g = grid.slice();
    g[cell] = value;
    const { w } = this.p;
    const status = this.settle(g, Math.floor(cell / w), cell % w);
    return { grid: g, status };
  }

  // Line solving, then probing passes until a full pass moves nothing.
  // Mutates grid. seedRow/seedCol restrict the first settle to the lines a
  // branch changed; -1 means the whole grid (root node).
  probe(grid: Int8Array, seedRow = -1, seedCol = -1): Status {
    let status = this.settle(grid, seedRow, seedCol);
    if (status !== 'stuck') return status;
    for (;;) {
      let moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNK) continue;
        const a = this.trial(grid, cell, FIL);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        if (a.status === 'budget') return 'budget';
        const b = this.trial(grid, cell, EMP);
        if (this.work > this.budget) return 'budget';
        // Either trial's complete grid is verified, so it is adoptable
        // whatever the other trial returned.
        if (b.status === 'solved') {
          grid.set(b.grid);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') {
          return 'contradiction';
        }
        let changed = false;
        const changedCells: number[] = [];
        if (a.status === 'contradiction') {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] !== b.grid[i]) changedCells.push(i);
          }
          grid.set(b.grid);
          changed = true;
        } else if (b.status === 'contradiction') {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] !== a.grid[i]) changedCells.push(i);
          }
          grid.set(a.grid);
          changed = true;
        } else {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNK && a.grid[i] !== UNK && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i];
              changedCells.push(i);
              changed = true;
            }
          }
        }
        if (changed) {
          // Re-settle only the rows/columns the new cells touch, not the
          // whole grid.
          this.markCells(changedCells);
          const r = this.settle(grid, -1, -1, true);
          if (r !== 'stuck') return r;
        }
        if (changed) moved = true;
      }
      if (!moved) break;
    }
    return 'stuck';
  }

  // Settle one node: probe when the grid is small enough to make probing
  // pay, plain line solving otherwise. seedRow/seedCol restrict the first
  // settle to the lines a branch changed; -1 means the whole grid.
  settleNode(grid: Int8Array, seedRow = -1, seedCol = -1): Status {
    if (this.countUnknown(grid) <= PROBE_MAX_UNKNOWNS) return this.probe(grid, seedRow, seedCol);
    return this.settle(grid, seedRow, seedCol);
  }

  // First unknown cell of the line (row or column) with the fewest unknowns.
  branchCell(grid: Int8Array): number {
    const { w, h } = this.p;
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < h; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < w; x++) {
        if (grid[y * w + x] === UNK) {
          n++;
          if (first < 0) first = y * w + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    for (let x = 0; x < w; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < h; y++) {
        if (grid[y * w + x] === UNK) {
          n++;
          if (first < 0) first = y * w + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    return best;
  }

  // Depth-first search for the first complete solution. Returns it, or
  // null when the budget runs out or the tree is exhausted unsolved.
  // Iterative, on an explicit stack: the recursion depth of a naive DFS
  // equals the number of branch decisions on the deepest path, which on a
  // hard 70x70 can run to thousands of frames. A frame's `seed` is the
  // cell its parent branched on (so the frame settles only that cell's row
  // and column); `cell` is the branch cell this frame chose after settling.
  search(): Int8Array | null {
    let solution: Int8Array | null = null;
    let outOfBudget = false;
    const start = new Int8Array(this.p.w * this.p.h);
    this.remember(start);
    type Frame = { grid: Int8Array; seed: number; cell: number; next: number };
    const stack: Frame[] = [{ grid: start, seed: -1, cell: -1, next: 0 }];
    while (stack.length > 0 && !solution && !outOfBudget) {
      const frame = stack[stack.length - 1];
      if (frame.next === 0) {
        const seedRow = frame.seed < 0 ? -1 : Math.floor(frame.seed / this.p.w);
        const seedCol = frame.seed < 0 ? -1 : frame.seed % this.p.w;
        const status = this.settleNode(frame.grid, seedRow, seedCol);
        if (status === 'budget') {
          outOfBudget = true;
          break;
        }
        if (status === 'contradiction') {
          stack.pop();
          continue;
        }
        if (status === 'solved') {
          solution = frame.grid;
          break;
        }
        this.remember(frame.grid);
        frame.cell = this.branchCell(frame.grid);
        frame.next = 1;
      } else if (frame.next === 1 || frame.next === 2) {
        const value = frame.next === 1 ? FIL : EMP;
        frame.next++;
        const g = frame.grid.slice();
        g[frame.cell] = value;
        stack.push({ grid: g, seed: frame.cell, cell: -1, next: 0 });
      } else {
        stack.pop();
      }
    }
    return solution;
  }

  solve(): Int8Array {
    const found = this.search();
    if (found) return found;
    // Unsolved: the most settled partial grid seen (unknowns as '.').
    return this.best ?? new Int8Array(this.p.w * this.p.h);
  }
}

// ---- driver ----------------------------------------------------------------

function gridText(p: ReturnType<typeof parsePuzzle>, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.h; y++) {
    let row = '';
    for (let x = 0; x < p.w; x++) row += grid[y * p.w + x] === FIL ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(IN).sort()) {
  const p = parsePuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8'));
  const grid = new Solver(p).solve();
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), gridText(p, grid));
}
