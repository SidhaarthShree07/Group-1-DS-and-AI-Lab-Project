/* Static copy and settings shared by the screens. Numbers in LIMITS are the M5 results on the unseen tables. */

export const STAGES = [
  { id: 'read', name: 'Read', ms: 2600, title: 'Reading the file', body: (n) => `Delimiter, encoding and size are checked, then ${n} rows arrive one after another.` },
  { id: 'detect', name: 'Detect', ms: 3800, title: 'Detectors scan every cell', body: () => 'Statistical, pattern and rule detectors sweep the table. Cells that look out of place rise as candidates.' },
  { id: 'context', name: 'Context', ms: 3800, title: 'Collecting context', body: () => 'For each candidate we gather how its column usually looks and the other rows about the same entity.' },
  { id: 'model', name: 'Model', ms: 5200, title: 'The model reads each candidate', body: () => 'Our fine tuned Gemma model answers two questions for every candidate: is it wrong, and what should it be.' },
  { id: 'gate', name: 'Gate', ms: 3800, title: 'The gate decides', body: () => 'A repair is proposed at P(error) 0.8 or more, and only when its weakest token is at least 0.9.' },
  { id: 'validate', name: 'Validate', ms: 3200, title: 'Checking against your rules', body: () => 'Where the rule file covers a column, each repair is checked on its own. Repairs it confirms light up as verified.' }
];

/* job API status -> furthest visual stage it allows (indices into STAGES; 6 = finished) */
export const MAX_STAGE = { queued: 0, detecting: 2, model: 3, gate: 5, done: 6, failed: 0 };

export const MODES = {
  review: { name: 'Safe mode', short: 'Safe mode', idx: 'A', ds: 'Nothing is applied until you accept it.', line: 'Review only. Every repair hovers above its cell until you accept it. Nothing settles on its own.', ink: '#c9d4b8', bg: '#0f110d', energy: 0.22, w: [1, 0, 0] },
  verified: { name: 'Verified only', short: 'Verified only', idx: 'B', ds: 'Applies repairs your rule file confirms.', line: 'A rule beam sweeps the grid. Only repairs your rules confirm settle into the table. The rest wait above.', ink: '#b9cfda', bg: '#0a0e11', energy: 0.4, w: [0, 1, 0] },
  automatic: { name: 'Automatic', short: 'Automatic', idx: 'C', ds: 'Applies every repair that passes the gate.', line: 'Repairs that pass the gate snap into place on their own. Only the cells the gate holds still wait for you.', ink: '#e2cfb2', bg: '#120d09', energy: 1, w: [0, 0, 1] }
};

export const STATE_LABEL = {
  verified: ['Verified', 's-v', 'd-sa'],
  not_verified: ['Not verified', 's-n', 'd-st'],
  needs_review: ['Needs review', 's-r', 'd-or']
};

export const LIMITS = [
  ['Soccer', '4.0%', 0.807, 'Typos in club, stadium and player names. Context makes them visible; dBoost reaches 0.108 here.'],
  ['German', '41.5%', 0.780, 'Empty cells and address spelling. Precision 0.976.'],
  ['Billionaire', '9.0%', 0.766, 'Empty cells, typos and rule breaks. Precision 0.938.'],
  ['Marketing', '21.3%', 0.177, 'Real category values in the wrong row. No detector sends them to the model, so recall stays low.'],
  ['Restaurant', '0.5%', 0.006, 'So few errors that false flags outnumber them. Use safe mode, or do not use it here.']
];

export const FAQ = [
  ['Will it change my table without asking?', 'Not in safe mode, which is the default. Every proposed repair waits for you to accept or reject it. The other two modes apply some repairs for you, and the table checks warn you when that looks risky.'],
  ['What is the difference between verified and not verified?', 'A verified repair was confirmed by a rule file you supplied for that column. A not verified repair passed the confidence gate, but no rule covers the column, so nothing independent has checked it.'],
  ['Do I need labelled rows?', 'No. ContextGuard needs no labels for a new table. Raha, the strongest baseline we compared against, needs 20 labelled rows.'],
  ['Which model reads the cells?', 'A fine tuned Gemma 4 E4B model. The final weights are an equal average of three fine tuned versions, chosen on validation tables only.'],
  ['When should I not rely on it?', 'On tables with very few errors, and on errors that look valid on their own, such as a real category value in the wrong row. Restaurant and Marketing above are the two examples.'],
  ['What do I get at the end?', 'A cleaned CSV with the repairs you accepted, a change log of every repair with its evidence, and a list of the cells still waiting for review.']
];

/* demo tables served from public/demo, with the rule file attached when the demo is picked */
export const DEMO_TABLES = ['beers_demo.csv', 'soccer_demo.csv', 'billionaire_demo.csv'];
/* only Beers has a rule file; Soccer and Billionaire are unseen tables and run without rules */
export const DEMO_RULES = { 'beers_demo.csv': 'beers.yaml' };

export const ICON = {
  check: '<svg width="14" height="14" viewBox="0 0 256 256" fill="none" aria-hidden="true"><path d="M40 136l56 56L216 72" stroke="currentColor" stroke-width="22" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  x: '<svg width="14" height="14" viewBox="0 0 256 256" fill="none" aria-hidden="true"><path d="M64 64l128 128M192 64L64 192" stroke="currentColor" stroke-width="22" stroke-linecap="round"/></svg>',
  warn: '<svg width="18" height="18" viewBox="0 0 256 256" fill="none" aria-hidden="true" style="flex:none;margin-top:1px"><path d="M128 96v40M128 172v2M114 40L24 196a16 16 0 0 0 14 24h180a16 16 0 0 0 14-24L142 40a16 16 0 0 0-28 0Z" stroke="currentColor" stroke-width="16" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  plus: '<svg class="pl" width="18" height="18" viewBox="0 0 256 256" fill="none" aria-hidden="true"><path d="M128 40v176M40 128h176" stroke="currentColor" stroke-width="16" stroke-linecap="round"/></svg>'
};
