import { useState, useRef, useEffect, useCallback } from 'react';
import ReactMarkdown from 'react-markdown';
import {
  Shield, Send, Trash2, BookOpen, X, ChevronRight,
  AlertOctagon, FileText, Hash, Menu, Database
} from 'lucide-react';

// ── Single source card ───────────────────────────────────────
function SourceCard({ source, highlighted }) {
  const pageLabel = source.page_start != null
    ? source.page_start === source.page_end
      ? `Page ${source.page_start}`
      : `Pages ${source.page_start}–${source.page_end}`
    : null;

  return (
    <div className={`source-card ${highlighted ? 'highlighted' : ''}`}>
      <div className="source-card-header">
        <span className="source-card-title">
          {source.header || 'Context Chunk'}
        </span>
        {pageLabel && (
          <span className="source-card-pages">{pageLabel}</span>
        )}
      </div>
      <div className="source-card-content">
        {source.content || 'No content available.'}
      </div>
    </div>
  );
}

// ── Source drawer ────────────────────────────────────────────
function SourceDrawer({ sources, highlightIndex, onClose, isOpen }) {
  return (
    <aside className={`source-drawer ${isOpen ? 'open' : 'collapsed'}`}>
      <div className="drawer-header">
        <span className="drawer-title">
          <FileText size={14} />
          Intelligence Sources
          {sources.length > 0 && (
            <span className="drawer-count">{sources.length}</span>
          )}
        </span>
        <button className="icon-btn" onClick={onClose} aria-label="Close drawer">
          <X size={14} />
        </button>
      </div>
      <div className="drawer-body">
        {sources.length === 0 ? (
          <div className="drawer-empty">
            <BookOpen size={32} />
            <p>Select a response with citations to review the matched document chunks.</p>
          </div>
        ) : (
          sources.map((src, i) => (
            <SourceCard key={i} source={src} highlighted={highlightIndex === i} />
          ))
        )}
      </div>
    </aside>
  );
}

// ── Typing loader ────────────────────────────────────────────
function TypingLoader() {
  return (
    <div className="typing-indicator">
      <div className="typing-dots">
        <span /><span /><span />
      </div>
      <span className="typing-text">Engaging RAG…</span>
    </div>
  );
}

// ── Error message ────────────────────────────────────────────
function ErrorCard({ text }) {
  return (
    <div className="error-card">
      <div className="error-header">
        <AlertOctagon size={12} />
        System Failure Detected
      </div>
      <div className="error-body">{text}</div>
    </div>
  );
}

// ── Individual message ───────────────────────────────────────
function MessageBubble({ msg, onOpenSources }) {
  return (
    <div className={`message-container ${msg.role}`}>
      <span className="message-label">
        {msg.role === 'user' ? 'OPERATOR_QUERY' : 'SYS_RESPONSE'}
      </span>
      <div
        className="message-bubble"
        onClick={msg.sources?.length ? () => onOpenSources(msg.sources, null) : undefined}
      >
        {msg.role === 'user' ? (
          msg.content
        ) : (
          <ReactMarkdown>{msg.content}</ReactMarkdown>
        )}

        {msg.sources?.length > 0 && (
          <div className="citations-footer">
            <span className="citations-label">Sources:</span>
            {msg.sources.map((src, i) => {
              const pageStr = src.page_start != null ? `p.${src.page_start}` : `chunk ${i + 1}`;
              return (
                <span
                  key={i}
                  className="citation-tag"
                  onClick={(e) => { e.stopPropagation(); onOpenSources(msg.sources, i); }}
                >
                  <Hash size={9} />
                  {pageStr}
                </span>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}

// ── Main App ─────────────────────────────────────────────────
export default function App() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [collection, setCollection] = useState('annualreport');
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [drawerSources, setDrawerSources] = useState([]);
  const [drawerHighlight, setDrawerHighlight] = useState(null);
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const timelineRef = useRef(null);
  const textareaRef = useRef(null);

  // Auto-scroll to bottom
  useEffect(() => {
    if (timelineRef.current) {
      timelineRef.current.scrollTop = timelineRef.current.scrollHeight;
    }
  }, [messages, loading]);

  // Auto-resize textarea
  const handleInputChange = (e) => {
    setInput(e.target.value);
    const ta = textareaRef.current;
    if (ta) {
      ta.style.height = 'auto';
      ta.style.height = ta.scrollHeight + 'px';
    }
  };

  const openSources = useCallback((sources, highlightIndex) => {
    setDrawerSources(sources);
    setDrawerHighlight(highlightIndex);
    setDrawerOpen(true);
    setSidebarOpen(false);
  }, []);

  const clearChat = () => {
    if (window.confirm('Clear all operations logs?')) {
      setMessages([]);
      setDrawerOpen(false);
      setDrawerSources([]);
    }
  };

  const sendMessage = async (queryText) => {
    const query = (queryText || input).trim();
    if (!query || loading) return;

    setInput('');
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
    }
    setSidebarOpen(false);

    setMessages(prev => [...prev, { role: 'user', content: query }]);
    setLoading(true);

    try {
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query, collection_name: collection }),
      });

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || `HTTP ${res.status}`);
      }

      const data = await res.json();
      console.log(data);          // Entire response
      console.log(data.answer);   // Just the answer
      console.log(data.sources);  // Sources
      setMessages(prev => [
        ...prev,
        { role: 'assistant', content: data.answer, sources: data.sources || [] },
      ]);
    } catch (err) {
      setMessages(prev => [
        ...prev,
        { role: 'error', content: `Failed to complete RAG transaction: ${err.message}` },
      ]);
    } finally {
      setLoading(false);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  };

  return (
    <div className="app-shell">
      {/* Mobile overlay */}
      <div
        className={`overlay ${sidebarOpen || drawerOpen ? 'active' : ''}`}
        onClick={() => { setSidebarOpen(false); setDrawerOpen(false); }}
      />

      {/* ── Sidebar ── */}
      <aside className={`sidebar ${sidebarOpen ? 'open' : ''}`}>
        <div className="sidebar-header">
          <div className="brand">
            <div className="brand-icon"><Shield size={18} /></div>
            <div>
              <div className="brand-name">Defense Intel</div>
            </div>
          </div>
          <div className="brand-sub">RAG // CLASSIFIED SYSTEM</div>
          <div className="status-bar">
            <div className="status-dot" />
            <span className="status-text">Qdrant Vector DB Online</span>
          </div>
        </div>

        {/* Collection selector */}
        <div className="sidebar-section">
          <div className="section-label"><Database size={10} /> Collection</div>
          <div className="select-wrapper">
            <select
              className="collection-select"
              value={collection}
              onChange={e => setCollection(e.target.value)}
            >
              <option value="chunks">chunks</option>
              <option value="test">test</option>
            </select>
          </div>
        </div>

        {/* Footer stats */}
        <div className="sidebar-footer">
          <div className="footer-stat">
            <span className="footer-stat-label">Messages</span>
            <span className="footer-stat-value">{messages.filter(m => m.role !== 'error').length}</span>
          </div>
          <div className="footer-stat">
            <span className="footer-stat-label">Active Collection</span>
            <span className="footer-stat-value">{collection}</span>
          </div>
        </div>
      </aside>

      {/* ── Main chat ── */}
      <main className="chat-main">
        {/* Top bar */}
        <header className="topbar">
          <div className="topbar-left">
            <button
              className="icon-btn mobile-menu-btn"
              onClick={() => setSidebarOpen(v => !v)}
              aria-label="Toggle sidebar"
            >
              <Menu size={15} />
            </button>
            <span className="topbar-title">Operations Console</span>
            <span className="topbar-badge">{collection.toUpperCase()}</span>
          </div>
          <div className="topbar-right">
            {messages.length > 0 && (
              <button
                className="icon-btn danger"
                onClick={clearChat}
                title="Clear chat"
                aria-label="Clear chat"
              >
                <Trash2 size={14} />
              </button>
            )}
            {drawerSources.length > 0 && (
              <button
                className="icon-btn"
                onClick={() => setDrawerOpen(v => !v)}
                title="Toggle sources panel"
                aria-label="Toggle sources"
              >
                <FileText size={14} />
              </button>
            )}
          </div>
        </header>

        {/* Timeline */}
        <div className="chat-timeline" ref={timelineRef}>
          {messages.length === 0 && !loading ? (
            <div className="chat-empty">
              <div className="empty-icon"><Shield size={28} /></div>
              <h1 className="empty-title">Defense Intelligence RAG</h1>
              <p className="empty-subtitle">
                Query classified documentation using AI-powered retrieval. Select a suggestion or type your question below.
              </p>
            </div>
          ) : (
            messages.map((msg, i) =>
              msg.role === 'error' ? (
                <ErrorCard key={i} text={msg.content} />
              ) : (
                <MessageBubble key={i} msg={msg} onOpenSources={openSources} />
              )
            )
          )}
          {loading && <TypingLoader />}
        </div>

        {/* Input */}
        <div className="input-area">
          <div className="input-wrapper">
            <textarea
              ref={textareaRef}
              className="chat-textarea"
              rows={1}
              placeholder="Initiate intelligence query…"
              value={input}
              onChange={handleInputChange}
              onKeyDown={handleKeyDown}
              disabled={loading}
            />
            <button
              className="send-btn"
              onClick={() => sendMessage()}
              disabled={loading || !input.trim()}
              aria-label="Send message"
            >
              <Send size={15} />
            </button>
          </div>
          <p className="input-hint">
            ENTER to send · SHIFT+ENTER for new line · Collection: {collection}
          </p>
        </div>
      </main>

      {/* ── Source drawer ── */}
      <SourceDrawer
        sources={drawerSources}
        highlightIndex={drawerHighlight}
        onClose={() => setDrawerOpen(false)}
        isOpen={drawerOpen}
      />
    </div>
  );
}
