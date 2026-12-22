import { useState } from 'react';

const API = 'http://localhost:8000';

export default function App() {
  const [title, setTitle] = useState('');
  const [text, setText] = useState('');
  const [question, setQuestion] = useState('');
  const [result, setResult] = useState(null);
  const [status, setStatus] = useState('');

  async function addDocument(e) {
    e.preventDefault();
    const res = await fetch(`${API}/documents`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title: title || 'Untitled', text }),
    });
    setStatus(res.ok ? 'Document added and indexed.' : 'Could not add document.');
    if (res.ok) { setTitle(''); setText(''); }
  }

  async function ask(e) {
    e.preventDefault();
    const res = await fetch(`${API}/ask`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question }),
    });
    setResult(await res.json());
  }

  return (
    <main>
      <h1>RAG from Scratch</h1>
      <p>Ask questions over your own documents. Answers cite the chunks they came from — and refuse when the evidence is weak.</p>
      <form onSubmit={addDocument}>
        <h2>Add a document</h2>
        <input value={title} onChange={(e) => setTitle(e.target.value)} placeholder="Document title" />
        <textarea value={text} onChange={(e) => setText(e.target.value)} placeholder="Paste document text…" rows={8} required />
        <button type="submit">Add &amp; index</button>
        {status && <p>{status}</p>}
      </form>
      <form onSubmit={ask}>
        <h2>Ask a question</h2>
        <input value={question} onChange={(e) => setQuestion(e.target.value)} placeholder="What is a closure?" required />
        <button type="submit">Ask</button>
      </form>
      {result && (
        <section>
          <h2>Answer</h2><p>{result.answer}</p>
          {result.sources?.length > 0 && <>
            <h3>Sources</h3>
            <ul>{result.sources.map((s, i) => (
              <li key={i}><strong>{s.title}</strong> (chunk {s.chunk_index}, score {s.score})<br />{s.text}</li>
            ))}</ul>
          </>}
        </section>
      )}
    </main>
  );
}
