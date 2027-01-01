import { useState } from 'react';

// Set VITE_API_URL at build time for deployment; local dev defaults below.
const API = import.meta.env.VITE_API_URL || 'http://localhost:8000';
const MAX_CHARS = 50000;

const SAMPLE = {
  title: 'javascript-notes.md',
  text: `A closure is a function that remembers variables from its outer scope even after the outer function has returned. Closures are useful for private state and function factories. Each call to the outer function creates a fresh scope, so two closures made by two calls do not share their remembered variables.

A Promise represents the eventual completion of an asynchronous operation. A Promise can be pending, fulfilled, or rejected. Promise callbacks are microtasks, so they run before timer callbacks, which are macrotasks, even when the timer was scheduled earlier.

Variables declared with var are function scoped, while let and const are block scoped. A const binding cannot be reassigned, but an object declared with const can still be mutated. Reading a let variable before its declaration throws an error; that period is the temporal dead zone.`,
};
const SAMPLE_QUESTION = 'Why can an inner function still use variables from the function that created it?';

function Highlighted({ text, terms }) {
  if (!terms?.length) return <>{text}</>;
  const pattern = new RegExp(`\\b(${terms.join('|')})\\b`, 'gi');
  const parts = text.split(pattern);
  return <>{parts.map((part, i) =>
    terms.includes(part.toLowerCase()) ? <mark key={i}>{part}</mark> : part)}</>;
}

export default function App() {
  const [title, setTitle] = useState('');
  const [text, setText] = useState('');
  const [question, setQuestion] = useState('');
  const [result, setResult] = useState(null);
  const [status, setStatus] = useState('');
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);

  function loadSample() {
    setTitle(SAMPLE.title); setText(SAMPLE.text);
    setQuestion(SAMPLE_QUESTION); setResult(null); setError('');
    setStatus('Sample document loaded. Now press Ask.');
  }

  async function onUpload(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    setError(''); setLoading(true);
    try {
      const form = new FormData(); form.append('file', file);
      const res = await fetch(`${API}/documents/upload`, { method: 'POST', body: form });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || 'Upload failed.');
      setTitle(data.title); setText(data.text);
      setStatus(`Loaded ${data.title} (${data.text.length} characters). Nothing is stored on the server.`);
    } catch (err) {
      setError(err.message === 'Failed to fetch'
        ? 'Could not reach the server. It may be waking up (free hosting sleeps) - wait a few seconds and try again.'
        : err.message);
    } finally { setLoading(false); e.target.value = ''; }
  }

  async function ask(e) {
    e.preventDefault(); setError(''); setResult(null); setLoading(true);
    try {
      const res = await fetch(`${API}/ask`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question,
          documents: text.trim() ? [{ title: title || 'Untitled', text }] : [],
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(
        typeof data.detail === 'string' ? data.detail : 'The server rejected the request.');
      setResult(data);
    } catch (err) {
      setError(err.message === 'Failed to fetch'
        ? 'Could not reach the server. It may be waking up (free hosting sleeps) - wait a few seconds and try again.'
        : err.message);
    } finally { setLoading(false); }
  }

  const refused = result && result.sources?.length === 0;

  return (
    <main>
      <h1>RAG from Scratch</h1>
      <p>Ask questions over your own document. Answers are picked from the
        document itself (extractive, no LLM), cite the chunks they came
        from, highlight the matched words - and refuse when the evidence
        is weak. Your document is sent with each question and never stored.</p>

      <section>
        <h2>1. Your document</h2>
        <button type="button" onClick={loadSample}>Load sample document</button>{' '}
        <label className="upload">
          Upload .txt / .md
          <input type="file" accept=".txt,.md" onChange={onUpload} hidden />
        </label>
        <input value={title} onChange={(e) => setTitle(e.target.value)}
          placeholder="Document title" />
        <textarea value={text} onChange={(e) => setText(e.target.value)}
          placeholder="Paste document text..." rows={8} maxLength={MAX_CHARS} />
        <p className="muted">{text.length} / {MAX_CHARS} characters</p>
        {status && <p>{status}</p>}
      </section>

      <form onSubmit={ask}>
        <h2>2. Ask a question</h2>
        <input value={question} onChange={(e) => setQuestion(e.target.value)}
          placeholder="What is a closure?" required maxLength={1000} />
        <button type="submit" disabled={loading}>
          {loading ? 'Searching...' : 'Ask'}
        </button>
        {loading && <p className="muted">First request after idle can take up to a minute on free hosting.</p>}
        {error && <p className="error" role="alert">{error}</p>}
      </form>

      {result && (
        <section>
          <h2>{refused ? 'Refused - not enough evidence' : 'Answer'}</h2>
          <p>{result.answer}</p>
          {refused && result.refusal_reason &&
            <p className="muted">Why: {result.refusal_reason}</p>}
          {result.sources?.length > 0 && <>
            <h3>Sources (matched words highlighted)</h3>
            <ul>{result.sources.map((s, i) => (
              <li key={i}>
                <strong>{s.title}</strong> (chunk {s.chunk_index}, score {s.score})
                {s.matched_terms?.length > 0 &&
                  <> - matched: {s.matched_terms.join(', ')}</>}
                <br /><Highlighted text={s.text} terms={s.matched_terms} />
              </li>
            ))}</ul>
          </>}
        </section>
      )}
    </main>
  );
}
