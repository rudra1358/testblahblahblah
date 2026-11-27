/** Safe localStorage helpers — storage can be unavailable (private mode, blocked cookies). */
import { useEffect, useState } from 'react';

const PREFIX = 'mlwn:';

export function readStore(key, fallback) {
  try {
    const raw = window.localStorage.getItem(PREFIX + key);
    return raw === null ? fallback : JSON.parse(raw);
  } catch {
    return fallback;
  }
}

export function writeStore(key, value) {
  try {
    window.localStorage.setItem(PREFIX + key, JSON.stringify(value));
  } catch {
    /* ignore quota / privacy errors — the app keeps working in memory */
  }
}

/** useState that is mirrored to localStorage. */
export function usePersistentState(key, initial) {
  const [value, setValue] = useState(() => readStore(key, initial));
  useEffect(() => writeStore(key, value), [key, value]);
  return [value, setValue];
}
