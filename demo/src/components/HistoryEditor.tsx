'use client';

import { useState } from 'react';
import type { UserAction } from '@/lib/algorithm';

interface Props {
  history: UserAction[];
  onChange: (history: UserAction[]) => void;
  sampleHistories: Record<string, UserAction[]>;
}

const PRESET_KEYS = ['tech', 'sports', 'politics', 'mixed'] as const;

export default function HistoryEditor({ history, onChange, sampleHistories }: Props) {
  const [activePreset, setActivePreset] = useState<string>('tech');
  const [showAddForm, setShowAddForm] = useState(false);
  const [newContent, setNewContent] = useState('');
  const [newAuthor, setNewAuthor] = useState('');

  function loadPreset(key: string) {
    setActivePreset(key);
    onChange(sampleHistories[key] ?? []);
  }

  function updateItem(idx: number, patch: Partial<UserAction>) {
    const next = history.map((item, i) => (i === idx ? { ...item, ...patch } : item));
    onChange(next);
  }

  function removeItem(idx: number) {
    onChange(history.filter((_, i) => i !== idx));
  }

  function addCustomItem() {
    if (!newContent.trim()) return;
    const item: UserAction = {
      postId: `custom-${Date.now()}`,
      authorHandle: newAuthor.trim() || 'anonymous',
      content: newContent.trim(),
      fav: false,
      reply: false,
      retweet: false,
      quote: false,
      dwell: 10,
      videoQualityView: false,
    };
    onChange([...history, item]);
    setNewContent('');
    setNewAuthor('');
    setShowAddForm(false);
  }

  return (
    <div
      style={{
        fontFamily: 'system-ui, sans-serif',
        background: '#000',
        color: '#fff',
        border: '1px solid #222',
      }}
    >
      {/* Header */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          padding: '12px 16px',
          borderBottom: '1px solid #1a1a1a',
        }}
      >
        <span style={{ fontSize: 11, letterSpacing: '0.1em', textTransform: 'uppercase', color: '#888', fontWeight: 300 }}>
          User History
        </span>
        <span
          style={{
            fontSize: 10,
            background: '#f97316',
            color: '#000',
            padding: '2px 8px',
            fontWeight: 500,
            letterSpacing: '0.04em',
          }}
        >
          {history.length} items
        </span>
      </div>

      {/* Preset tabs */}
      <div style={{ display: 'flex', borderBottom: '1px solid #1a1a1a' }}>
        {PRESET_KEYS.map((key) => (
          <button
            key={key}
            onClick={() => loadPreset(key)}
            style={{
              flex: 1,
              padding: '8px 0',
              background: 'none',
              border: 'none',
              borderBottom: activePreset === key ? '2px solid #f97316' : '2px solid transparent',
              color: activePreset === key ? '#f97316' : '#555',
              fontSize: 11,
              letterSpacing: '0.06em',
              textTransform: 'uppercase',
              cursor: 'pointer',
              fontFamily: 'system-ui, sans-serif',
              fontWeight: 300,
              transition: 'color 0.15s',
            }}
          >
            {key}
          </button>
        ))}
      </div>

      {/* History items */}
      <div style={{ maxHeight: 420, overflowY: 'auto', padding: '8px 0' }}>
        {history.length === 0 && (
          <div style={{ padding: '24px 16px', textAlign: 'center', color: '#444', fontSize: 12 }}>
            No items in history. Load a preset or add manually.
          </div>
        )}
        {history.map((item, idx) => (
          <div
            key={`${item.postId}-${idx}`}
            style={{
              margin: '6px 12px',
              padding: '10px 12px',
              background: '#0a0a0a',
              border: '1px solid #1e1e1e',
            }}
          >
            {/* Author + content */}
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 8 }}>
              <div style={{ flex: 1, minWidth: 0 }}>
                <span style={{ color: '#f97316', fontSize: 11, marginRight: 6 }}>@{item.authorHandle}</span>
                <span style={{ color: '#666', fontSize: 10 }}>
                  {item.content.length > 80 ? item.content.slice(0, 78) + '…' : item.content}
                </span>
              </div>
              <button
                onClick={() => removeItem(idx)}
                style={{
                  marginLeft: 8,
                  background: 'none',
                  border: '1px solid #2a2a2a',
                  color: '#555',
                  fontSize: 10,
                  padding: '2px 7px',
                  cursor: 'pointer',
                  fontFamily: 'system-ui, sans-serif',
                  flexShrink: 0,
                  letterSpacing: '0.04em',
                }}
              >
                remove
              </button>
            </div>

            {/* Engagement toggles */}
            <div style={{ display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'wrap' }}>
              {/* Fav */}
              <button
                onClick={() => updateItem(idx, { fav: !item.fav })}
                style={{
                  background: item.fav ? '#f9731620' : 'none',
                  border: `1px solid ${item.fav ? '#f97316' : '#2a2a2a'}`,
                  color: item.fav ? '#f97316' : '#555',
                  fontSize: 11,
                  padding: '3px 8px',
                  cursor: 'pointer',
                  fontFamily: 'system-ui, sans-serif',
                }}
              >
                ❤️ fav
              </button>

              {/* Reply */}
              <button
                onClick={() => updateItem(idx, { reply: !item.reply })}
                style={{
                  background: item.reply ? '#f9731620' : 'none',
                  border: `1px solid ${item.reply ? '#f97316' : '#2a2a2a'}`,
                  color: item.reply ? '#f97316' : '#555',
                  fontSize: 11,
                  padding: '3px 8px',
                  cursor: 'pointer',
                  fontFamily: 'system-ui, sans-serif',
                }}
              >
                💬 reply
              </button>

              {/* Retweet */}
              <button
                onClick={() => updateItem(idx, { retweet: !item.retweet })}
                style={{
                  background: item.retweet ? '#f9731620' : 'none',
                  border: `1px solid ${item.retweet ? '#f97316' : '#2a2a2a'}`,
                  color: item.retweet ? '#f97316' : '#555',
                  fontSize: 11,
                  padding: '3px 8px',
                  cursor: 'pointer',
                  fontFamily: 'system-ui, sans-serif',
                }}
              >
                🔁 retweet
              </button>

              {/* Dwell slider */}
              <div style={{ display: 'flex', alignItems: 'center', gap: 5, marginLeft: 4 }}>
                <span style={{ fontSize: 10, color: '#555' }}>👁 dwell</span>
                <input
                  type="range"
                  min={0}
                  max={30}
                  step={1}
                  value={item.dwell}
                  onChange={(e) => updateItem(idx, { dwell: Number(e.target.value) })}
                  style={{ width: 72, accentColor: '#f97316' }}
                />
                <span style={{ fontSize: 10, color: '#f97316', width: 22 }}>{item.dwell}s</span>
              </div>
            </div>
          </div>
        ))}
      </div>

      {/* Add item */}
      <div style={{ borderTop: '1px solid #1a1a1a', padding: '10px 12px' }}>
        {showAddForm ? (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            <input
              type="text"
              placeholder="Author handle"
              value={newAuthor}
              onChange={(e) => setNewAuthor(e.target.value)}
              style={{
                background: '#0a0a0a',
                border: '1px solid #333',
                color: '#fff',
                padding: '6px 10px',
                fontSize: 12,
                fontFamily: 'system-ui, sans-serif',
                outline: 'none',
              }}
            />
            <textarea
              placeholder="Post content…"
              value={newContent}
              onChange={(e) => setNewContent(e.target.value)}
              rows={2}
              style={{
                background: '#0a0a0a',
                border: '1px solid #333',
                color: '#fff',
                padding: '6px 10px',
                fontSize: 12,
                fontFamily: 'system-ui, sans-serif',
                resize: 'none',
                outline: 'none',
              }}
            />
            <div style={{ display: 'flex', gap: 8 }}>
              <button
                onClick={addCustomItem}
                style={{
                  background: '#f97316',
                  border: 'none',
                  color: '#000',
                  padding: '6px 16px',
                  fontSize: 11,
                  fontWeight: 500,
                  cursor: 'pointer',
                  letterSpacing: '0.06em',
                  fontFamily: 'system-ui, sans-serif',
                }}
              >
                ADD
              </button>
              <button
                onClick={() => setShowAddForm(false)}
                style={{
                  background: 'none',
                  border: '1px solid #333',
                  color: '#666',
                  padding: '6px 16px',
                  fontSize: 11,
                  cursor: 'pointer',
                  fontFamily: 'system-ui, sans-serif',
                }}
              >
                cancel
              </button>
            </div>
          </div>
        ) : (
          <button
            onClick={() => setShowAddForm(true)}
            style={{
              background: 'none',
              border: '1px solid #333',
              color: '#888',
              padding: '7px 14px',
              fontSize: 11,
              cursor: 'pointer',
              letterSpacing: '0.06em',
              textTransform: 'uppercase',
              fontFamily: 'system-ui, sans-serif',
              width: '100%',
            }}
          >
            + Add Item
          </button>
        )}
      </div>
    </div>
  );
}
