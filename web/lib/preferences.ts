// Small choices about the interface, kept in this browser. public/theme.js reads the theme
// before the first paint.

export type Theme = "system" | "light" | "dark";

export const THEME_KEY = "scrag.theme";

export function readPreference(key: string): string | null {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null; // storage is blocked: the default applies
  }
}

export function writePreference(key: string, value: string | null): void {
  try {
    if (value === null) window.localStorage.removeItem(key);
    else window.localStorage.setItem(key, value);
  } catch {
    /* it lasts until the page is closed */
  }
}
