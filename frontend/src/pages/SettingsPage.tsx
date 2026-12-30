import React, { useCallback, useEffect, useState } from 'react';
import axios from 'axios';
import { Check, Loader2, LogOut } from 'lucide-react';
import { api } from '../api/client';
import { useAuth } from '../context/useAuth';
import { useRag } from '../context/useRag';
import { ConfirmModal } from '../components/ConfirmModal';
import { ModelPicker } from '../components/ModelPicker';
import { getTheme, setTheme, type Theme } from '../theme';
import { passwordProblem } from './authErrors';
import type { ModelsResponse, UserSettings } from '../types';
import { tr, useT } from '../i18n';
import { LanguageSwitch } from '../components/LanguageSwitch';

const PROMPT_MAX = 4000;

type Draft = Pick<UserSettings, 'top_k' | 'hybrid_enabled' | 'decompose_enabled' | 'follow_up_enabled' | 'rerank_enabled' | 'system_prompt' | 'answer_model'>;

const toDraft = (s: UserSettings): Draft => ({
  top_k: s.top_k,
  hybrid_enabled: s.hybrid_enabled,
  decompose_enabled: s.decompose_enabled,
  follow_up_enabled: s.follow_up_enabled,
  rerank_enabled: s.rerank_enabled,
  system_prompt: s.system_prompt,
  answer_model: s.answer_model,
});

const detailOf = (err: unknown): string | null => {
  if (axios.isAxiosError(err) && typeof err.response?.data?.detail === 'string') return err.response.data.detail;
  return null;
};

const Switch: React.FC<{ checked: boolean; onChange: (value: boolean) => void; disabled?: boolean; label: string }> = ({
  checked,
  onChange,
  disabled,
  label,
}) => (
  <button
    type="button"
    role="switch"
    aria-checked={checked}
    aria-label={label}
    className={`switch ${checked ? 'on' : ''}`}
    onClick={() => onChange(!checked)}
    disabled={disabled}
  >
    <span className="switch-knob" />
  </button>
);

export const SettingsPage: React.FC = () => {
  const t = useT();
  const { user, logout } = useAuth();
  const { sessions, deleteAllChats } = useRag();

  const [saved, setSaved] = useState<UserSettings | null>(null);
  const [draft, setDraft] = useState<Draft | null>(null);
  const [models, setModels] = useState<ModelsResponse | null>(null);
  const [loadFailed, setLoadFailed] = useState(false);
  const [saving, setSaving] = useState(false);
  const [saveNotice, setSaveNotice] = useState<{ ok: boolean; text: string } | null>(null);

  const [theme, setThemeState] = useState<Theme>(getTheme);

  const [confirmChats, setConfirmChats] = useState(false);
  const [deletingChats, setDeletingChats] = useState(false);

  const [currentPassword, setCurrentPassword] = useState('');
  const [newPassword, setNewPassword] = useState('');
  const [repeatPassword, setRepeatPassword] = useState('');
  const [passwordNotice, setPasswordNotice] = useState<{ ok: boolean; text: string } | null>(null);
  const [changingPassword, setChangingPassword] = useState(false);

  const [confirmingAccountDelete, setConfirmingAccountDelete] = useState(false);
  const [deletePassword, setDeletePassword] = useState('');
  const [deleteError, setDeleteError] = useState<string | null>(null);
  const [deletingAccount, setDeletingAccount] = useState(false);

  const loadModels = useCallback(async () => {
    try {
      setModels(await api.getModels());
    } catch (err) {
      console.warn('Failed to load models:', err);
      setModels({ ollama_online: false, default_model: '', models: [] });
    }
  }, []);

  useEffect(() => {
    let active = true;
    api
      .getSettings()
      .then((s) => {
        if (!active) return;
        setSaved(s);
        setDraft(toDraft(s));
      })
      .catch((err) => {
        console.warn('Failed to load settings:', err);
        if (active) setLoadFailed(true);
      });
    // deferred so the state update doesn't happen synchronously inside the effect
    const models = setTimeout(loadModels, 0);
    return () => {
      active = false;
      clearTimeout(models);
    };
  }, [loadModels]);

  const dirty = Boolean(saved && draft && JSON.stringify(toDraft(saved)) !== JSON.stringify(draft));

  const change = (patch: Partial<Draft>) => {
    setDraft((prev) => (prev ? { ...prev, ...patch } : prev));
    setSaveNotice(null);
  };

  const onSave = async () => {
    if (!saved || !draft) return;
    const before = toDraft(saved);
    const changes = Object.fromEntries(
      (Object.keys(draft) as (keyof Draft)[]).filter((k) => draft[k] !== before[k]).map((k) => [k, draft[k]])
    );
    setSaving(true);
    try {
      const updated = await api.updateSettings(changes);
      setSaved(updated);
      setDraft(toDraft(updated));
      setSaveNotice({ ok: true, text: tr().settings.saved });
    } catch (err) {
      const conflict = axios.isAxiosError(err) && err.response?.status === 409;
      setSaveNotice({
        ok: false,
        text: conflict
          ? tr().settings.modelMissing
          : (detailOf(err) ?? tr().settings.saveFailed),
      });
      if (conflict) loadModels();
    } finally {
      setSaving(false);
    }
  };

  const chooseTheme = (value: Theme) => {
    setTheme(value);
    setThemeState(value);
  };

  const confirmDeleteChats = async () => {
    setDeletingChats(true);
    await deleteAllChats();
    setDeletingChats(false);
    setConfirmChats(false);
  };

  const onChangePassword = async (e: React.FormEvent) => {
    e.preventDefault();
    setPasswordNotice(null);
    const problem = passwordProblem(newPassword);
    if (problem) return setPasswordNotice({ ok: false, text: problem });
    if (newPassword !== repeatPassword) return setPasswordNotice({ ok: false, text: tr().auth.mismatch });
    setChangingPassword(true);
    try {
      await api.changePassword(currentPassword, newPassword);
      setCurrentPassword('');
      setNewPassword('');
      setRepeatPassword('');
      setPasswordNotice({ ok: true, text: tr().settings.passwordChanged });
    } catch (err) {
      const wrong = axios.isAxiosError(err) && err.response?.status === 400;
      setPasswordNotice({ ok: false, text: wrong ? tr().settings.wrongCurrent : tr().settings.passwordFailed });
    } finally {
      setChangingPassword(false);
    }
  };

  const onDeleteAccount = async (e: React.FormEvent) => {
    e.preventDefault();
    setDeleteError(null);
    setDeletingAccount(true);
    try {
      await api.deleteAccount(deletePassword);
      logout(); // the route guard sends the user to the login page
    } catch (err) {
      const wrong = axios.isAxiosError(err) && err.response?.status === 400;
      setDeleteError(wrong ? tr().settings.wrongPassword : tr().settings.deleteFailed);
      setDeletingAccount(false);
    }
  };

  const promptLeft = draft ? PROMPT_MAX - draft.system_prompt.length : PROMPT_MAX;
  const promptIsDefault = Boolean(saved && draft && draft.system_prompt.trim() === saved.default_system_prompt);

  return (
    <div className="settings-page">
      <section className="card">
        <div className="card-head">
          <div>
            <h2 className="card-title">{t.settings.searchTitle}</h2>
            <p className="card-desc">{t.settings.searchDesc}</p>
          </div>
        </div>

        {loadFailed && (
          <div className="upload-status-banner error" role="alert">
            <span className="status-content">{t.settings.loadFailed}</span>
          </div>
        )}
        {!draft && !loadFailed && <p className="setting-desc">{t.settings.loading}</p>}

        {saved && draft && (
          <>
            <div className="setting-row">
              <div className="setting-text">
                <div className="setting-name">{t.settings.topK}</div>
                <p className="setting-desc">
                  {t.settings.topKDesc}
                </p>
              </div>
              <div className="setting-control range-control">
                <input
                  type="range"
                  min={1}
                  max={10}
                  value={draft.top_k}
                  onChange={(e) => change({ top_k: Number(e.target.value) })}
                  aria-label={t.settings.topK}
                />
                <span className="range-value">{draft.top_k}</span>
              </div>
            </div>

            <div className="setting-row">
              <div className="setting-text">
                <div className="setting-name">{t.settings.hybrid}</div>
                <p className="setting-desc">
                  {t.settings.hybridDesc}
                </p>
              </div>
              <div className="setting-control">
                <Switch
                  checked={draft.hybrid_enabled}
                  onChange={(value) => change({ hybrid_enabled: value })}
                  label={t.settings.hybrid}
                />
              </div>
            </div>

            <div className="setting-row">
              <div className="setting-text">
                <div className="setting-name">{t.settings.decompose}</div>
                <p className="setting-desc">
                  {t.settings.decomposeDesc}
                </p>
              </div>
              <div className="setting-control">
                <Switch
                  checked={draft.decompose_enabled}
                  onChange={(value) => change({ decompose_enabled: value })}
                  label={t.settings.decompose}
                />
              </div>
            </div>

            <div className="setting-row">
              <div className="setting-text">
                <div className="setting-name">{t.settings.followUp}</div>
                <p className="setting-desc">
                  {t.settings.followUpDesc}
                </p>
              </div>
              <div className="setting-control">
                <Switch
                  checked={draft.follow_up_enabled}
                  onChange={(value) => change({ follow_up_enabled: value })}
                  label={t.settings.followUp}
                />
              </div>
            </div>

            <div className="setting-row">
              <div className="setting-text">
                <div className="setting-name">{t.settings.rerank}</div>
                <p className="setting-desc">
                  {t.settings.rerankDesc}
                  {!saved.rerank_available && t.settings.rerankOff}
                </p>
              </div>
              <div className="setting-control">
                <Switch
                  checked={draft.rerank_enabled && saved.rerank_available}
                  onChange={(value) => change({ rerank_enabled: value })}
                  disabled={!saved.rerank_available}
                  label={t.settings.rerank}
                />
              </div>
            </div>

            <div className="setting-row stacked">
              <div className="setting-text">
                <div className="setting-name">{t.settings.prompt}</div>
                <p className="setting-desc">
                  {t.settings.promptDesc}
                </p>
              </div>
              <textarea
                className="form-input setting-textarea"
                value={draft.system_prompt}
                maxLength={PROMPT_MAX}
                rows={6}
                onChange={(e) => change({ system_prompt: e.target.value })}
                aria-label={t.settings.promptAria}
              />
              <div className="prompt-foot">
                <span className="form-hint">
                  {promptIsDefault ? t.settings.promptDefault : t.settings.promptCustom} {t.settings.charsLeft(promptLeft)}
                </span>
                {!promptIsDefault && (
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    onClick={() => change({ system_prompt: saved.default_system_prompt })}
                  >
                    {t.settings.restoreDefault}
                  </button>
                )}
              </div>
            </div>

            <div className="setting-row stacked">
              <div className="setting-text">
                <div className="setting-name">{t.settings.model}</div>
                <p className="setting-desc">
                  {t.settings.modelDesc}
                </p>
              </div>
              <ModelPicker
                models={models}
                selected={draft.answer_model}
                onSelect={(name) => change({ answer_model: name })}
                onInstalled={async (name) => {
                  await loadModels();
                  change({ answer_model: name });
                }}
              />
            </div>

            <div className="settings-actions">
              <button type="button" className="btn btn-primary" onClick={onSave} disabled={!dirty || saving}>
                {saving ? <Loader2 size={16} className="spin" /> : <Check size={16} />}
                <span>{t.settings.save}</span>
              </button>
              {dirty && !saving && <span className="setting-desc">{t.settings.unsaved}</span>}
              {saveNotice && (
                <span className={`setting-notice ${saveNotice.ok ? 'ok' : 'bad'}`} role="status">
                  {saveNotice.text}
                </span>
              )}
            </div>
          </>
        )}
      </section>

      <section className="card">
        <div className="card-head">
          <div>
            <h2 className="card-title">{t.settings.appearance}</h2>
            <p className="card-desc">{t.settings.appearanceDesc}</p>
          </div>
        </div>
        <div className="setting-row">
          <div className="setting-text">
            <div className="setting-name">{t.settings.theme}</div>
          </div>
          <div className="setting-control chip-row">
            {(['light', 'dark'] as Theme[]).map((value) => (
              <button
                key={value}
                type="button"
                className={`select-chip ${theme === value ? 'active' : ''}`}
                onClick={() => chooseTheme(value)}
                aria-pressed={theme === value}
              >
                {value === 'light' ? t.settings.light : t.settings.dark}
              </button>
            ))}
          </div>
        </div>
        <div className="setting-row">
          <div className="setting-text">
            <div className="setting-name">{t.common.language}</div>
          </div>
          <div className="setting-control">
            <LanguageSwitch />
          </div>
        </div>
      </section>

      <section className="card">
        <div className="card-head">
          <div>
            <h2 className="card-title">{t.settings.chats}</h2>
            <p className="card-desc">{sessions.length === 0 ? t.settings.noChats : t.settings.chatCount(sessions.length)}</p>
          </div>
        </div>
        <div className="setting-row">
          <div className="setting-text">
            <div className="setting-name">{t.settings.deleteAll}</div>
            <p className="setting-desc">{t.settings.deleteAllNote}</p>
          </div>
          <div className="setting-control">
            <button type="button" className="btn btn-danger btn-sm" onClick={() => setConfirmChats(true)} disabled={sessions.length === 0}>
              {t.settings.deleteChats}
            </button>
          </div>
        </div>
      </section>

      <section className="card">
        <div className="card-head">
          <div>
            <h2 className="card-title">{t.settings.account}</h2>
            <p className="card-desc">{user?.email}</p>
          </div>
          <div className="card-actions">
            <button type="button" className="btn btn-outline btn-sm" onClick={logout}>
              <LogOut size={15} />
              <span>{t.common.logout}</span>
            </button>
          </div>
        </div>

        <form className="setting-row stacked" onSubmit={onChangePassword} noValidate>
          <div className="setting-name">{t.settings.changePassword}</div>
          <div className="password-fields">
            <input
              className="form-input"
              type="password"
              autoComplete="current-password"
              placeholder={t.settings.currentPassword}
              aria-label={t.settings.currentPassword}
              value={currentPassword}
              onChange={(e) => setCurrentPassword(e.target.value)}
            />
            <input
              className="form-input"
              type="password"
              autoComplete="new-password"
              placeholder={t.settings.newPassword}
              aria-label={t.settings.newPassword}
              value={newPassword}
              onChange={(e) => setNewPassword(e.target.value)}
            />
            <input
              className="form-input"
              type="password"
              autoComplete="new-password"
              placeholder={t.settings.repeatNewPassword}
              aria-label={t.settings.repeatNewPassword}
              value={repeatPassword}
              onChange={(e) => setRepeatPassword(e.target.value)}
            />
          </div>
          <div className="settings-actions">
            <button
              type="submit"
              className="btn btn-primary"
              disabled={changingPassword || !currentPassword || !newPassword || !repeatPassword}
            >
              {changingPassword && <Loader2 size={16} className="spin" />}
              <span>{t.settings.changeButton}</span>
            </button>
            {passwordNotice && (
              <span className={`setting-notice ${passwordNotice.ok ? 'ok' : 'bad'}`} role="status">
                {passwordNotice.text}
              </span>
            )}
          </div>
        </form>

        <div className="setting-row stacked danger-zone">
          <div className="setting-text">
            <div className="setting-name">{t.settings.deleteAccount}</div>
            <p className="setting-desc">
              {t.settings.deleteAccountDesc}
            </p>
          </div>
          {!confirmingAccountDelete ? (
            <div>
              <button type="button" className="btn btn-danger btn-sm" onClick={() => setConfirmingAccountDelete(true)}>
                {t.settings.deleteAccountButton}
              </button>
            </div>
          ) : (
            <form className="delete-account-form" onSubmit={onDeleteAccount}>
              <input
                className="form-input"
                type="password"
                autoComplete="current-password"
                placeholder={t.settings.confirmPlaceholder}
                aria-label={t.settings.confirmAria}
                value={deletePassword}
                onChange={(e) => setDeletePassword(e.target.value)}
                autoFocus
              />
              <button type="submit" className="btn btn-danger" disabled={!deletePassword || deletingAccount}>
                {deletingAccount && <Loader2 size={16} className="spin" />}
                <span>{t.settings.deleteForever}</span>
              </button>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => {
                  setConfirmingAccountDelete(false);
                  setDeletePassword('');
                  setDeleteError(null);
                }}
                disabled={deletingAccount}
              >
                {t.common.cancel}
              </button>
              {deleteError && <span className="setting-notice bad" role="alert">{deleteError}</span>}
            </form>
          )}
        </div>
      </section>

      <ConfirmModal
        isOpen={confirmChats}
        title={t.settings.deleteAllTitle}
        filename={t.settings.chatsName(sessions.length)}
        message={t.settings.deleteAllMessage}
        callout={t.settings.deleteAllCallout}
        confirmLabel={t.settings.deleteChats}
        isDeleting={deletingChats}
        onConfirm={confirmDeleteChats}
        onCancel={() => setConfirmChats(false)}
      />
    </div>
  );
};
