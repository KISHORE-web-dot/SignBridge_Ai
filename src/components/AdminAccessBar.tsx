import { useState, type FormEvent } from 'react';
import { Lock, ShieldCheck, Unlock } from 'lucide-react';
import { loginAdminApi, logoutAdminApi, setupAdminApi } from '../lib/api';
import type { AuthStatus } from '../types/signbridge';

interface AdminAccessBarProps {
  authStatus: AuthStatus | null;
  onAuthChanged: () => void;
  actionScope: string;
}

export function AdminAccessBar({
  authStatus,
  onAuthChanged,
  actionScope,
}: AdminAccessBarProps) {
  const [passcode, setPasscode] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!authStatus) {
    return null;
  }

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (busy || !passcode.trim()) return;
    setBusy(true);
    setError(null);
    try {
      if (!authStatus.configured) {
        await setupAdminApi(passcode);
      } else {
        await loginAdminApi(passcode);
      }
      setPasscode('');
      onAuthChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Authentication failed');
    } finally {
      setBusy(false);
    }
  };

  const handleLogout = async () => {
    setBusy(true);
    setError(null);
    try {
      await logoutAdminApi();
      onAuthChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to lock session');
    } finally {
      setBusy(false);
    }
  };

  if (authStatus.authenticated) {
    return (
      <div className="glass-surface rounded-sm px-4 py-3 flex flex-wrap items-center justify-between gap-3 border-[#122620]/20">
        <div className="flex items-center gap-2.5 text-xs text-[#122620]">
          <ShieldCheck className="w-4 h-4 text-[#122620] shrink-0" />
          <span>
            <strong>Admin session active</strong> — authorized for {actionScope}.
          </span>
        </div>
        <button
          type="button"
          disabled={busy}
          onClick={() => void handleLogout()}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-[#122620] border border-[#122620]/25 rounded-[2px] hover:bg-[#122620] hover:text-[#EFECE6] transition-colors cursor-pointer disabled:opacity-50"
        >
          <Lock className="w-3.5 h-3.5" />
          Lock Session
        </button>
      </div>
    );
  }

  const isSetup = !authStatus.configured;

  return (
    <div className="glass-surface rounded-sm px-4 py-3.5 border-[#C84322]/30 space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-start gap-2.5 text-xs text-[#122620]">
          <Lock className="w-4 h-4 text-[#C84322] mt-0.5 shrink-0" />
          <div>
            <div className="font-semibold">
              {isSetup ? 'Set Initial Admin Passcode' : 'Admin Access Required'}
            </div>
            <p className="text-[#122620]/78 mt-0.5">
              {isSetup
                ? `Create a local passcode (6+ characters) to unlock ${actionScope}. Stored as a salted scrypt hash.`
                : `Enter your admin passcode to unlock ${actionScope}. Session tokens stay in memory only.`}
            </p>
          </div>
        </div>

        <form onSubmit={handleSubmit} className="flex flex-wrap items-center gap-2">
          <label htmlFor={`admin-pass-${actionScope}`} className="sr-only">
            {isSetup ? 'New admin passcode' : 'Admin passcode'}
          </label>
          <input
            id={`admin-pass-${actionScope}`}
            type="password"
            minLength={isSetup ? 6 : 1}
            required
            value={passcode}
            onChange={(e) => setPasscode(e.target.value)}
            placeholder={isSetup ? 'New passcode (6+ chars)' : 'Enter passcode'}
            className="px-3 py-1.5 text-xs font-mono bg-[#EFECE6] border border-[#122620]/25 rounded-[2px] text-[#122620] focus:outline-none focus:border-[#122620]"
          />
          <button
            type="submit"
            disabled={busy || !passcode.trim()}
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-medium bg-[#122620] text-[#EFECE6] rounded-[2px] hover:bg-[#1B372E] disabled:opacity-50 transition-colors cursor-pointer whitespace-nowrap"
          >
            <Unlock className="w-3.5 h-3.5" />
            {busy ? 'Verifying...' : isSetup ? 'Create & Unlock' : 'Unlock Admin'}
          </button>
        </form>
      </div>

      {error && (
        <div role="alert" className="text-xs text-[#C84322] font-medium">
          {error}
        </div>
      )}
    </div>
  );
}
