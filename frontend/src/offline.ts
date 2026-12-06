import type { SearchMode } from "./types";

/**
 * Offline queue.
 *
 * A serverless function can disappear between the request and the response, and
 * a phone can lose signal. Failed questions and uploads are written to
 * IndexedDB so they are not lost with the tab: the UI retries them when the
 * API comes back and removes each item only after it succeeds.
 *
 * IndexedDB (not localStorage) because an upload holds a Blob; localStorage
 * cannot store one without base64-inflating it past the 5 MB quota.
 */

export type PendingQuestion = {
  id: string;
  kind: "ask" | "search";
  query: string;
  mode: SearchMode;
  topK: number;
  createdAt: number;
};

export type PendingUpload = {
  id: string;
  kind: "upload";
  blob: Blob;
  filename: string;
  title: string;
  chunkSize: number;
  chunkOverlap: number;
  createdAt: number;
};

type QueueItem = PendingQuestion | PendingUpload;

const DB_NAME = "rag-offline";
const STORE = "queue";
const VERSION = 1;

let database: Promise<IDBDatabase | null> | null = null;

function openDatabase(): Promise<IDBDatabase | null> {
  if (typeof indexedDB === "undefined") return Promise.resolve(null);
  if (database) return database;
  database = new Promise((resolve) => {
    try {
      const request = indexedDB.open(DB_NAME, VERSION);
      request.onupgradeneeded = () => {
        const db = request.result;
        if (!db.objectStoreNames.contains(STORE)) {
          db.createObjectStore(STORE, { keyPath: "id" });
        }
      };
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => resolve(null);
      request.onblocked = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
  return database;
}

async function withStore<T>(
  mode: IDBTransactionMode,
  run: (store: IDBObjectStore) => IDBRequest<T>,
): Promise<T | null> {
  const db = await openDatabase();
  if (!db) return null;
  return new Promise((resolve) => {
    try {
      const transaction = db.transaction(STORE, mode);
      const request = run(transaction.objectStore(STORE));
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => resolve(null);
      transaction.onabort = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

function newId(): string {
  const cryptoApi = globalThis.crypto;
  if (cryptoApi?.randomUUID) return cryptoApi.randomUUID();
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

async function items(): Promise<QueueItem[]> {
  const all = await withStore<QueueItem[]>("readonly", (store) => store.getAll());
  if (!Array.isArray(all)) return [];
  return all.sort((a, b) => a.createdAt - b.createdAt);
}

async function put(item: QueueItem): Promise<boolean> {
  const key = await withStore<IDBValidKey>("readwrite", (store) => store.put(item));
  return key !== null;
}

export async function pendingQuestions(): Promise<PendingQuestion[]> {
  return (await items()).filter(
    (item): item is PendingQuestion => item.kind === "ask" || item.kind === "search",
  );
}

export async function pendingUploads(): Promise<PendingUpload[]> {
  return (await items()).filter(
    (item): item is PendingUpload => item.kind === "upload",
  );
}

/** Replace any saved question with the newest one, so retries never stack. */
export async function saveQuestion(
  input: Omit<PendingQuestion, "id" | "createdAt">,
): Promise<PendingQuestion | null> {
  const existing = await pendingQuestions();
  await Promise.all(existing.map((item) => remove(item.id)));
  const item: PendingQuestion = { ...input, id: newId(), createdAt: Date.now() };
  return (await put(item)) ? item : null;
}

export async function saveUpload(
  input: Omit<PendingUpload, "id" | "createdAt" | "kind">,
): Promise<PendingUpload | null> {
  const item: PendingUpload = {
    ...input,
    kind: "upload",
    id: newId(),
    createdAt: Date.now(),
  };
  return (await put(item)) ? item : null;
}

export async function remove(itemId: string): Promise<void> {
  await withStore("readwrite", (store) => store.delete(itemId));
}

export async function clearQueue(): Promise<void> {
  await withStore("readwrite", (store) => store.clear());
}
