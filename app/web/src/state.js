/* One shared state object for the interface. Screens read it; actions in main.js change it and call render(). */

export const S = {
  phase: 'intro',          // intro | home | upload | run | results
  ready: false,            // intro finished
  about: false,            // How it works sheet open

  file: null,              // the File chosen by the user (or fetched demo table)
  fileInfo: null,          // { name, sizeKB, rows, cols, header, preview, delimiter }
  loadingFile: false,
  fileError: '',
  rulesFile: null,         // optional rule file (File)
  mode: 'review',          // review | verified | automatic

  jobId: null,
  job: null,               // last GET /jobs/{id} response
  runStage: -1,            // visual stage index, 6 = finished
  runF: 0,                 // progress inside the visual stage, 0..1
  runDone: false,
  runError: '',
  ranOnce: false,

  summary: null,           // GET /jobs/{id}/summary
  cells: [],               // flagged cells loaded so far
  cellsTotal: 0,
  cellsPage: 1,
  filter: 'all',           // all | verified | not_verified | needs_review
  sel: null,               // selected cell key "row:column"
  resultsError: ''
};

export const REDUCED = !!(window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches);
