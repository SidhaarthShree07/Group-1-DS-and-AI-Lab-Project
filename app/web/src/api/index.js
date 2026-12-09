/* Picks the real job API or the built-in demo. The address comes from /api-url.json next to the page
   ({"api_url": "https://..."}, so a host can change it without rebuilding), else from VITE_API_URL at build time.
   No address -> the built-in demo (stored results). */
import * as real from './client.js';
import * as mock from './mock.js';

async function runtimeUrl() {
  try {
    const r = await fetch('/api-url.json', { cache: 'no-store' });
    if (!r.ok) return '';
    const url = (await r.json()).api_url;
    return typeof url === 'string' && /^https:\/\/[^\s/]+$/.test(url.replace(/\/$/, '')) ? url : '';
  } catch (e) {
    return ''; // no file (or not JSON): use the build setting
  }
}

export const API_URL = ((await runtimeUrl()) || import.meta.env.VITE_API_URL || '').replace(/\/$/, '');
real.setBase(API_URL);

/* "Try the demo" on the access-code screen: this tab replays the stored demo results instead of calling the job
   API, so someone without a code can still watch a whole run, play the waiting game and review the cells. The choice
   lasts until the tab is closed or the visitor leaves the demo. */
const DEMO_KEY = 'contextguard.demo-mode';
const wantsDemo = () => { try { return sessionStorage.getItem(DEMO_KEY) === '1'; } catch (e) { return false; } };
export const CAN_LEAVE_DEMO = !!API_URL;          // a real API exists, so the demo is a choice, not the only mode
export let IS_MOCK = !API_URL || wantsDemo();
export let api = IS_MOCK ? mock : real;
export function useDemo() {
  try { sessionStorage.setItem(DEMO_KEY, '1'); } catch (e) { /* private mode: demo for this page only */ }
  IS_MOCK = true; api = mock; mock.setGuided(true);
}
export function leaveDemo() { try { sessionStorage.removeItem(DEMO_KEY); } catch (e) { /* nothing kept */ } }
if (IS_MOCK && CAN_LEAVE_DEMO) mock.setGuided(true);
export const MAX_UPLOAD_MB = Number(import.meta.env.VITE_MAX_UPLOAD_MB || 20);
export const POLL_MS = Number(import.meta.env.VITE_POLL_MS || 1000);
