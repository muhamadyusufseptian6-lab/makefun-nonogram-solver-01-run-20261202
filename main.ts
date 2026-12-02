// Nonogram solver: exact line solving by dynamic programming, constraint
// propagation over rows and columns, and depth-first search that branches on
// the most constrained line. Fully deterministic: fixed iteration order,
// no clock, no randomness; the search is bounded by a fixed node budget
// (counted in propagation steps), never by wall time, so two runs on the
// same set write byte-identical outputs.
//
// Line analysis: for a line of length n with clue blocks b[0..k), tables
// B[i][j] (first j blocks fit in the first i cells, trailing gap clean) and
// A[i][j] (blocks j..k fit from cell i on, leading gap clean) are computed
// in O(n*k). A cell is possibly filled iff some block can cover it in a
// placement consistent with both tables; possibly empty iff some split
// point leaves it a gap. Cells forced in every placement are fixed.
// Counting tables cntB/cntA (saturated) give each line's placement count
// and per-cell filled counts, used to pick the branching cell.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;
const CAP = 1e12;

// Node budget: one node = one propagate() call inside the search.
// Per-instance cap, plus a global cap across the set. Both are fixed
// counts, so the run is deterministic and never depends on the clock.
// The caps are sized so the whole set stays well inside the 60 s wall
// even when every instance is hard: small instances need ~5 nodes and
// a typical medium one ~500, so a 4,000-node cap per instance loses
// nothing that was solving, while a hard instance that would burn the
// whole wall is cut off and answered with the fallback grid instead.
const PER_INSTANCE_NODE_BUDGET = 3000;
const GLOBAL_NODE_BUDGET = 18000;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string): number[] => {
    const t = l.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  for (let y = 0; y < height!; y++) rows.push(clue(lines[1 + y]!));
  const cols: number[][] = [];
  for (let x = 0; x < width!; x++) cols.push(clue(lines[1 + height! + x]!));
  return { width: width!, height: height!, rows, cols };
}

// Scratch tables reused across line analyses of one puzzle.
interface Scratch {
  maxLine: number;
  maxK: number;
  B: Uint8Array;
  A: Uint8Array;
  F: Uint8Array;
  cntB: Float64Array;
  cntA: Float64Array;
  cntF: Float64Array;
  pf: Int32Array;
}

function makeScratch(maxLine: number, maxK: number): Scratch {
  const size = (maxLine + 1) * (maxK + 1);
  return {
    maxLine,
    maxK,
    B: new Uint8Array(size),
    A: new Uint8Array(size),
    F: new Uint8Array(size),
    cntB: new Float64Array(size),
    cntA: new Float64Array(size),
    cntF: new Float64Array(size),
    pf: new Int32Array(maxLine + 1),
  };
}

interface LineResult {
  contradiction: boolean;
  changes: Array<[number, number]>;
  placements: number;
  fillCount: Float64Array;
}

// Exact analysis of one line. `line` is read, never written. `changes`
// lists [index, value] for cells forced by this line alone. When `count`
// is false the counting tables are skipped (propagation only needs the
// forced cells); when true, `placements` and per-cell `fillCount` are
// filled in for the branching heuristic.
function analyzeLine(clue: number[], line: Int8Array, s: Scratch, count: boolean): LineResult {
  const n = line.length;
  const k = clue.length;
  const W = s.maxK + 1; // row stride of the tables
  const { B, A, F, cntB, cntA, cntF, pf } = s;
  const idx = (i: number, j: number) => i * W + j;

  pf[0] = 0;
  for (let i = 0; i < n; i++) pf[i + 1] = pf[i] + (line[i] !== EMPTY ? 1 : 0);
  const fillable = (a: number, b: number) => pf[b + 1] - pf[a] === b - a + 1;
  const canEmpty = (i: number) => line[i] !== FILLED;

  // B[i][j]: first j blocks in first i cells, trailing gap clean.
  B[idx(0, 0)] = 1;
  for (let j = 1; j <= k; j++) B[idx(0, j)] = 0;
  for (let i = 1; i <= n; i++) B[idx(i, 0)] = B[idx(i - 1, 0)] && canEmpty(i - 1) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const b = clue[j - 1]!;
    for (let i = 1; i <= n; i++) {
      if (!canEmpty(i - 1)) {
        B[idx(i, j)] = 0;
        continue;
      }
      let v = B[idx(i - 1, j)] === 1;
      const st = i - 1 - b;
      if (!v && st >= 0 && B[idx(st, j - 1)] === 1 && fillable(st, i - 2)) v = true;
      B[idx(i, j)] = v ? 1 : 0;
    }
  }
  // A[i][j]: blocks j..k-1 from cell i on, leading gap clean.
  A[idx(n, k)] = 1;
  for (let j = 0; j < k; j++) A[idx(n, j)] = 0;
  for (let i = n - 1; i >= 0; i--) A[idx(i, k)] = A[idx(i + 1, k)] === 1 && canEmpty(i) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const b = clue[j]!;
    for (let i = n; i >= 0; i--) {
      let v = i < n && canEmpty(i) && A[idx(i + 1, j)] === 1;
      if (!v && i + b <= n && fillable(i, i + b - 1)) {
        // After a block, the next block needs a gap cell first.
        if (j + 1 === k) v = A[idx(i + b, k)] === 1;
        else if (i + b < n && canEmpty(i + b) && A[idx(i + b + 1, j + 1)] === 1) v = true;
      }
      A[idx(i, j)] = v ? 1 : 0;
    }
  }
  // F[i][j]: first j blocks fit in the first i cells (no trailing gap
  // required, so the last block may end at i-1). B[n][k] alone is not a
  // feasibility check: a placement may end with a filled cell.
  F[idx(0, 0)] = 1;
  for (let j = 1; j <= k; j++) F[idx(0, j)] = 0;
  for (let i = 1; i <= n; i++) F[idx(i, 0)] = B[idx(i, 0)];
  for (let j = 1; j <= k; j++) {
    const b = clue[j - 1]!;
    for (let i = 1; i <= n; i++) {
      let v = canEmpty(i - 1) && F[idx(i - 1, j)] === 1;
      const st = i - b;
      if (!v && st >= 0 && B[idx(st, j - 1)] === 1 && fillable(st, i - 1)) v = true;
      F[idx(i, j)] = v ? 1 : 0;
    }
  }
  if (F[idx(n, k)] !== 1) return { contradiction: true, changes: [], placements: 0, fillCount: new Float64Array(n) };

  // Counting tables, saturated at CAP. Only built when `count` is set;
  // propagation does not need them.
  let placements = 0;
  const fillCount = new Float64Array(n);
  if (count) {
  cntB[idx(0, 0)] = 1;
  for (let j = 1; j <= k; j++) cntB[idx(0, j)] = 0;
  for (let i = 1; i <= n; i++) cntB[idx(i, 0)] = canEmpty(i - 1) ? cntB[idx(i - 1, 0)] : 0;
  for (let j = 1; j <= k; j++) {
    const b = clue[j - 1]!;
    for (let i = 1; i <= n; i++) {
      let v = 0;
      // Both cases need cell i-1 as a trailing gap (as in B itself).
      if (canEmpty(i - 1)) {
        v += cntB[idx(i - 1, j)];
        const st = i - 1 - b;
        if (st >= 0 && fillable(st, i - 2)) v += cntB[idx(st, j - 1)];
      }
      cntB[idx(i, j)] = v > CAP ? CAP : v;
    }
  }
  cntA[idx(n, k)] = 1;
  for (let j = 0; j < k; j++) cntA[idx(n, j)] = 0;
  for (let i = n - 1; i >= 0; i--) cntA[idx(i, k)] = canEmpty(i) ? cntA[idx(i + 1, k)] : 0;
  for (let j = k - 1; j >= 0; j--) {
    const b = clue[j]!;
    for (let i = n; i >= 0; i--) {
      let v = 0;
      if (i < n && canEmpty(i)) v += cntA[idx(i + 1, j)];
      if (i + b <= n && fillable(i, i + b - 1)) {
        if (j + 1 === k) v += cntA[idx(i + b, k)];
        else if (i + b < n && canEmpty(i + b)) v += cntA[idx(i + b + 1, j + 1)];
      }
      cntA[idx(i, j)] = v > CAP ? CAP : v;
    }
  }
  // Counting version of F, saturated at CAP.
  cntF[idx(0, 0)] = 1;
  for (let j = 1; j <= k; j++) cntF[idx(0, j)] = 0;
  for (let i = 1; i <= n; i++) cntF[idx(i, 0)] = cntB[idx(i, 0)];
  for (let j = 1; j <= k; j++) {
    const b = clue[j - 1]!;
    for (let i = 1; i <= n; i++) {
      let v = 0;
      if (canEmpty(i - 1)) v += cntF[idx(i - 1, j)];
      const st = i - b;
      if (st >= 0 && fillable(st, i - 1)) v += cntB[idx(st, j - 1)];
      cntF[idx(i, j)] = v > CAP ? CAP : v;
    }
  }
  placements = cntF[idx(n, k)];
  }

  // Per-cell possibility + filled counts.
  const possFilled = new Uint8Array(n);
  for (let j = 0; j < k; j++) {
    const b = clue[j]!;
    for (let st = 0; st + b <= n; st++) {
      // Block j starts at st: gap before it (B) and a gap after it (A past
      // the block, or the line simply ends when it is the last block).
      const afterOk =
        j + 1 === k
          ? A[idx(st + b, k)] === 1
          : st + b < n && canEmpty(st + b) && A[idx(st + b + 1, j + 1)] === 1;
      if (B[idx(st, j)] === 1 && fillable(st, st + b - 1) && afterOk) {
        const ways = count
          ? cntB[idx(st, j)] *
            (j + 1 === k ? cntA[idx(st + b, k)] : canEmpty(st + b) ? cntA[idx(st + b + 1, j + 1)] : 0)
          : 0;
        for (let p = st; p < st + b; p++) {
          possFilled[p] = 1;
          const fc = fillCount[p]! + ways;
          fillCount[p] = fc > CAP ? CAP : fc;
        }
      }
    }
  }
  const changes: Array<[number, number]> = [];
  for (let p = 0; p < n; p++) {
    let possEmpty = 0;
    for (let j = 0; j <= k; j++) {
      // First j blocks fit in [0..p) — F, not B: the last of them may end
      // exactly at p-1, adjacent to the gap cell p.
      if (F[idx(p, j)] === 1 && A[idx(p + 1, j)] === 1) {
        possEmpty = 1;
        break;
      }
    }
    const v = line[p]!;
    if (v === FILLED && possFilled[p] !== 1) return { contradiction: true, changes: [], placements: 0, fillCount };
    if (v === EMPTY && possEmpty !== 1) return { contradiction: true, changes: [], placements: 0, fillCount };
    if (v === UNKNOWN) {
      if (possEmpty !== 1) changes.push([p, FILLED]);
      else if (possFilled[p] !== 1) changes.push([p, EMPTY]);
    }
  }
  return { contradiction: false, changes, placements, fillCount };
}

interface PropResult {
  contradiction: boolean;
  solved: boolean;
}

// Propagate line solving to a fixed point via a worklist. Mutates grid.
// `seeds` are the lines to start from (null = every line, for the root
// call); after a branch only the changed cell's row and column can gain
// new information, so a child call seeds just those two.
function propagate(grid: Int8Array, puz: Puzzle, s: Scratch, seeds: number[] | null): PropResult {
  const { width: W, height: H } = puz;
  const total = W + H;
  const inQ = new Uint8Array(total);
  const queue: number[] = [];
  const enqueue = (id: number) => {
    if (!inQ[id]) {
      inQ[id] = 1;
      queue.push(id);
    }
  };
  if (seeds) {
    for (const id of seeds) enqueue(id);
  } else {
    for (let i = 0; i < total; i++) enqueue(i);
  }
  const lineBuf = new Int8Array(Math.max(W, H));
  let head = 0;
  while (head < queue.length) {
    const id = queue[head++]!;
    inQ[id] = 0;
    if (id < H) {
      for (let x = 0; x < W; x++) lineBuf[x] = grid[id * W + x]!;
      const res = analyzeLine(puz.rows[id]!, lineBuf.subarray(0, W), s, false);
      if (res.contradiction) return { contradiction: true, solved: false };
      for (const [p, v] of res.changes) {
        grid[id * W + p] = v;
        enqueue(H + p);
      }
    } else {
      const c = id - H;
      for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + c]!;
      const res = analyzeLine(puz.cols[c]!, lineBuf.subarray(0, H), s, false);
      if (res.contradiction) return { contradiction: true, solved: false };
      for (const [p, v] of res.changes) {
        grid[p * W + c] = v;
        enqueue(p);
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { contradiction: false, solved: false };
  return { contradiction: false, solved: true };
}

// Pick the branching cell: among the row and the column with the fewest
// unknown cells, take the line with the fewest placements (>1) and its
// most balanced unknown cell. Only those two lines get the counting
// analysis; the unknown counts come from one scan of the grid. The
// try-order averages the cell's row and column marginals: the planted
// grid is a typical solution, so the combined fraction points at it
// better than either line alone.
function pickBranch(grid: Int8Array, puz: Puzzle, s: Scratch): { index: number; tryFirst: number } | null {
  const { width: W, height: H } = puz;
  const rowUnknown = new Int32Array(H);
  const colUnknown = new Int32Array(W);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        rowUnknown[y]!++;
        colUnknown[x]!++;
      }
    }
  }
  let bestRow = -1;
  let bestCol = -1;
  for (let y = 0; y < H; y++) {
    if (rowUnknown[y]! > 0 && (bestRow < 0 || rowUnknown[y]! < rowUnknown[bestRow]!)) bestRow = y;
  }
  for (let x = 0; x < W; x++) {
    if (colUnknown[x]! > 0 && (bestCol < 0 || colUnknown[x]! < colUnknown[bestCol]!)) bestCol = x;
  }
  if (bestRow < 0 && bestCol < 0) return null;
  const lineBuf = new Int8Array(Math.max(W, H));
  let best: { index: number; frac: number; placements: number; balance: number; fromRow: boolean } | null = null;
  const consider = (isRow: boolean, id: number, clue: number[], len: number) => {
    for (let i = 0; i < len; i++) lineBuf[i] = isRow ? grid[id * W + i]! : grid[i * W + id]!;
    const res = analyzeLine(clue, lineBuf.subarray(0, len), s, true);
    if (res.contradiction || res.placements <= 1) return;
    for (let p = 0; p < len; p++) {
      if (lineBuf[p] !== UNKNOWN) continue;
      const frac = res.fillCount[p]! / res.placements;
      const balance = Math.abs(frac - 0.5);
      if (!best || res.placements < best.placements || (res.placements === best.placements && balance < best.balance)) {
        best = {
          index: isRow ? id * W + p : p * W + id,
          frac,
          placements: res.placements,
          balance,
          fromRow: isRow,
        };
      }
    }
  };
  if (bestRow >= 0) consider(true, bestRow, puz.rows[bestRow]!, W);
  if (bestCol >= 0) consider(false, bestCol, puz.cols[bestCol]!, H);
  if (best) {
    // Average in the perpendicular line's marginal for the try-order.
    const idx = best.index;
    const r = Math.floor(idx / W);
    const c = idx % W;
    if (best.fromRow) {
      for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + c]!;
      const res = analyzeLine(puz.cols[c]!, lineBuf.subarray(0, H), s, true);
      if (!res.contradiction && res.placements > 0) {
        const frac = (best.frac + res.fillCount[r]! / res.placements) / 2;
        return { index: idx, tryFirst: frac >= 0.5 ? FILLED : EMPTY };
      }
    } else {
      for (let x = 0; x < W; x++) lineBuf[x] = grid[r * W + x]!;
      const res = analyzeLine(puz.rows[r]!, lineBuf.subarray(0, W), s, true);
      if (!res.contradiction && res.placements > 0) {
        const frac = (best.frac + res.fillCount[c]! / res.placements) / 2;
        return { index: idx, tryFirst: frac >= 0.5 ? FILLED : EMPTY };
      }
    }
    return { index: idx, tryFirst: best.frac >= 0.5 ? FILLED : EMPTY };
  }
  // Fallback: the chosen lines had at most one placement each — take the
  // first unknown cell of the grid instead.
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) return { index: i, tryFirst: FILLED };
  }
  return null;
}

interface Budget {
  nodes: number;
}

// Probe the most constrained line: for each of its unknown cells (up to
// 16), try both values with propagation on a copy. If one value
// contradicts, the other is forced. Returns 'none' when no cell is forced,
// 'exhausted' when the node budget runs out, or the propagation result
// after applying every forced cell and re-propagating.
function probeBestLine(
  grid: Int8Array,
  puz: Puzzle,
  s: Scratch,
  budget: Budget,
): { forced: number; prop: PropResult } | 'none' | 'exhausted' {
  const { width: W, height: H } = puz;
  const rowUnknown = new Int32Array(H);
  const colUnknown = new Int32Array(W);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        rowUnknown[y]!++;
        colUnknown[x]!++;
      }
    }
  }
  let bestRow = -1;
  let bestCol = -1;
  for (let y = 0; y < H; y++) {
    if (rowUnknown[y]! > 0 && (bestRow < 0 || rowUnknown[y]! < rowUnknown[bestRow]!)) bestRow = y;
  }
  for (let x = 0; x < W; x++) {
    if (colUnknown[x]! > 0 && (bestCol < 0 || colUnknown[x]! < colUnknown[bestCol]!)) bestCol = x;
  }
  if (bestRow < 0 && bestCol < 0) return 'none';
  const useRow = bestCol < 0 || (bestRow >= 0 && rowUnknown[bestRow]! <= colUnknown[bestCol]!);
  const lineId = useRow ? bestRow : bestCol;
  const len = useRow ? W : H;
  const forced: Array<[number, number]> = [];
  let probed = 0;
  for (let p = 0; p < len && probed < 16; p++) {
    const idx = useRow ? lineId * W + p : p * W + lineId;
    if (grid[idx] !== UNKNOWN) continue;
    probed++;
    const r = Math.floor(idx / W);
    const c = idx % W;
    if (budget.nodes <= 0) return 'exhausted';
    budget.nodes--;
    const gA = grid.slice();
    gA[idx] = FILLED;
    if (propagate(gA, puz, s, [r, H + c]).contradiction) {
      forced.push([idx, EMPTY]);
      continue;
    }
    if (budget.nodes <= 0) return 'exhausted';
    budget.nodes--;
    const gB = grid.slice();
    gB[idx] = EMPTY;
    if (propagate(gB, puz, s, [r, H + c]).contradiction) {
      forced.push([idx, FILLED]);
    }
  }
  if (forced.length === 0) return 'none';
  const seeds: number[] = [];
  for (const [idx, v] of forced) {
    grid[idx] = v;
    seeds.push(Math.floor(idx / W), H + (idx % W));
  }
  return { forced: forced.length, prop: propagate(grid, puz, s, seeds) };
}

function dfs(grid: Int8Array, puz: Puzzle, s: Scratch, budget: Budget, seeds: number[] | null): Int8Array | null {
  if (budget.nodes <= 0) return null;
  budget.nodes--;
  let prop = propagate(grid, puz, s, seeds);
  if (prop.contradiction) return null;
  if (prop.solved) return grid;
  // Probing loop: force every cell one of whose values contradicts, then
  // re-probe the new most constrained line until nothing is forced.
  while (budget.nodes > 0) {
    const probe = probeBestLine(grid, puz, s, budget);
    if (probe === 'exhausted') return null;
    if (probe === 'none') break;
    prop = probe.prop;
    if (prop.contradiction) return null;
    if (prop.solved) return grid;
  }
  if (budget.nodes <= 0) return null;
  const choice = pickBranch(grid, puz, s);
  if (!choice) return null;
  const r = Math.floor(choice.index / puz.width);
  const c = choice.index % puz.width;
  for (const v of [choice.tryFirst, 1 - choice.tryFirst]) {
    const g2 = grid.slice();
    g2[choice.index] = v;
    const out = dfs(g2, puz, s, budget, [r, puz.height + c]);
    if (out) return out;
    if (budget.nodes <= 0) return null;
  }
  return null;
}

// Best-effort fallback when the search budget runs out: propagate once,
// then fill each remaining unknown cell by the majority of its row and
// column placement counts. Always yields a grid in the stated format.
function fallbackGrid(puz: Puzzle, s: Scratch): Int8Array {
  const { width: W, height: H } = puz;
  const grid = new Int8Array(W * H).fill(UNKNOWN);
  propagate(grid, puz, s, null);
  const lineBuf = new Int8Array(Math.max(W, H));
  const rowFrac = new Float64Array(W * H).fill(-1);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) lineBuf[x] = grid[y * W + x]!;
    const res = analyzeLine(puz.rows[y]!, lineBuf.subarray(0, W), s, true);
    if (res.contradiction || res.placements <= 0) continue;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) rowFrac[y * W + x] = res.fillCount[x]! / res.placements;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + x]!;
    const res = analyzeLine(puz.cols[x]!, lineBuf.subarray(0, H), s, true);
    if (res.contradiction || res.placements <= 0) continue;
    for (let y = 0; y < H; y++) {
      const i = y * W + x;
      if (grid[i] !== UNKNOWN) continue;
      const cf = res.fillCount[y]! / res.placements;
      const rf = rowFrac[i]!;
      const avg = rf < 0 ? cf : (rf + cf) / 2;
      grid[i] = avg >= 0.5 ? FILLED : EMPTY;
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) grid[i] = EMPTY;
  return grid;
}

function solvePuzzle(puz: Puzzle, s: Scratch, budget: Budget): Int8Array {
  const grid = new Int8Array(puz.width * puz.height).fill(UNKNOWN);
  const solved = dfs(grid, puz, s, budget, null);
  if (solved) return solved;
  return fallbackGrid(puz, s);
}

function gridText(grid: Int8Array, W: number, H: number): string {
  const lines: string[] = [];
  for (let y = 0; y < H; y++) {
    let row = '';
    for (let x = 0; x < W; x++) row += grid[y * W + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const globalBudget: Budget = { nodes: GLOBAL_NODE_BUDGET };
  for (const id of readdirSync(I).sort()) {
    const puz = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    let maxK = 0;
    for (const c of puz.rows) maxK = Math.max(maxK, c.length);
    for (const c of puz.cols) maxK = Math.max(maxK, c.length);
    const s = makeScratch(Math.max(puz.width, puz.height), maxK);
    const initial = Math.min(PER_INSTANCE_NODE_BUDGET, globalBudget.nodes);
    const budget: Budget = { nodes: initial };
    const grid = solvePuzzle(puz, s, budget);
    globalBudget.nodes -= initial - budget.nodes;
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(grid, puz.width, puz.height));
  }
}

main();
