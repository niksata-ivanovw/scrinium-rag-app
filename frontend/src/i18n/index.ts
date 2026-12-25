import { useSyncExternalStore } from 'react';
import { bg, type Dictionary } from './bg';
import { en } from './en';

export type Language = 'bg' | 'en';

const LANGUAGE_KEY = 'rag_language';
const dictionaries: Record<Language, Dictionary> = { bg, en };
const listeners = new Set<() => void>();

const readLanguage = (): Language => {
  try {
    return localStorage.getItem(LANGUAGE_KEY) === 'en' ? 'en' : 'bg';
  } catch {
    return 'bg';
  }
};

let current: Language = readLanguage();

const applyToDocument = (): void => {
  document.documentElement.lang = current;
  document.querySelector('meta[name="description"]')?.setAttribute('content', dictionaries[current].pageDescription);
};

export const initLanguage = applyToDocument;

/** Saves the choice (per browser); everything using useT() re-renders */
export const setLanguage = (language: Language): void => {
  current = language;
  try {
    localStorage.setItem(LANGUAGE_KEY, language);
  } catch {
    // storage not available: the choice lasts until the page is reloaded
  }
  applyToDocument();
  listeners.forEach((listener) => listener());
};

const subscribe = (listener: () => void) => {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
};

/** The current language's text, for code outside components (messages built in callbacks) */
export const tr = (): Dictionary => dictionaries[current];

/** The current language, for code outside components */
export const getLanguage = (): Language => current;

export const useLanguage = (): Language => useSyncExternalStore(subscribe, () => current);

/** The current language's text, for components */
export const useT = (): Dictionary => dictionaries[useLanguage()];
