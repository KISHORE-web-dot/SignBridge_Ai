import crypto from 'node:crypto';
import fs from 'node:fs/promises';
import path from 'node:path';
import type { NextFunction, Request, Response } from 'express';

interface StoredAdminCredential {
  salt: string;
  hash: string;
  createdAt: string;
}

interface SessionRecord {
  role: 'admin';
  expiresAt: number;
}

const TOKEN_TTL_MS = 12 * 60 * 60 * 1000;
const SESSION_SECRET =
  process.env.SESSION_SECRET && process.env.SESSION_SECRET.length >= 16
    ? process.env.SESSION_SECRET
    : crypto.randomBytes(32).toString('hex');

export class AdminAuthManager {
  private readonly storePath: string;
  private readonly activeTokens = new Map<string, SessionRecord>();
  private setupInProgress = false;

  constructor(rootDir: string) {
    this.storePath = path.join(rootDir, '.signbridge-admin.json');
  }

  private getEnvPasscode(): string | null {
    const raw = process.env.ADMIN_PASSCODE;
    if (typeof raw === 'string' && raw.trim().length > 0) {
      return raw.trim();
    }
    return null;
  }

  private async readStoredCredential(): Promise<StoredAdminCredential | null> {
    try {
      const raw = await fs.readFile(this.storePath, 'utf-8');
      const parsed = JSON.parse(raw) as Partial<StoredAdminCredential>;
      if (typeof parsed.salt === 'string' && typeof parsed.hash === 'string') {
        return parsed as StoredAdminCredential;
      }
      return null;
    } catch {
      return null;
    }
  }

  private async scryptHash(passcode: string, salt: string): Promise<string> {
    return new Promise((resolve, reject) => {
      crypto.scrypt(passcode, salt, 64, (err, derivedKey) => {
        if (err) reject(err);
        else resolve(derivedKey.toString('hex'));
      });
    });
  }

  private safeEqualStrings(a: string, b: string): boolean {
    const ba = Buffer.from(a, 'utf-8');
    const bb = Buffer.from(b, 'utf-8');
    if (ba.length !== bb.length) return false;
    return crypto.timingSafeEqual(ba, bb);
  }

  public async isConfigured(): Promise<{ configured: boolean; envOverride: boolean }> {
    if (this.getEnvPasscode() !== null) {
      return { configured: true, envOverride: true };
    }
    const stored = await this.readStoredCredential();
    return { configured: stored !== null, envOverride: false };
  }

  public async setupInitialAdmin(passcode: string): Promise<string> {
    const trimmed = passcode.trim();
    if (trimmed.length < 6 || trimmed.length > 128) {
      throw new Error('Admin passcode must be between 6 and 128 characters.');
    }
    if (this.getEnvPasscode() !== null) {
      throw new Error('Admin passcode is controlled by ADMIN_PASSCODE environment configuration.');
    }
    if (this.setupInProgress || (await this.readStoredCredential()) !== null) {
      throw new Error('Admin passcode has already been claimed.');
    }

    this.setupInProgress = true;
    try {
      const salt = crypto.randomBytes(16).toString('hex');
      const hash = await this.scryptHash(trimmed, salt);
      const record: StoredAdminCredential = {
        salt,
        hash,
        createdAt: new Date().toISOString(),
      };
      await fs.writeFile(this.storePath, JSON.stringify(record, null, 2), {
        encoding: 'utf-8',
        mode: 0o600,
      });
      return this.issueToken('admin');
    } finally {
      this.setupInProgress = false;
    }
  }

  public async verifyLogin(passcode: string): Promise<string | null> {
    const trimmed = passcode.trim();
    if (!trimmed) return null;

    const envPasscode = this.getEnvPasscode();
    if (envPasscode !== null) {
      if (!this.safeEqualStrings(trimmed, envPasscode)) {
        return null;
      }
      return this.issueToken('admin');
    }

    const stored = await this.readStoredCredential();
    if (!stored) return null;

    const computedHash = await this.scryptHash(trimmed, stored.salt);
    if (!this.safeEqualStrings(computedHash, stored.hash)) {
      return null;
    }
    return this.issueToken('admin');
  }

  private issueToken(role: 'admin'): string {
    const nonce = crypto.randomBytes(24).toString('hex');
    const sig = crypto
      .createHmac('sha256', SESSION_SECRET)
      .update(`${role}:${nonce}`)
      .digest('hex');
    const token = `${nonce}.${sig}`;
    this.activeTokens.set(token, {
      role,
      expiresAt: Date.now() + TOKEN_TTL_MS,
    });
    return token;
  }

  public extractBearerToken(req: Request): string | null {
    const authHeader = req.headers.authorization;
    if (typeof authHeader !== 'string') return null;
    const match = /^Bearer\s+(.+)$/i.exec(authHeader.trim());
    return match ? match[1].trim() : null;
  }

  public verifyToken(token: string | null): SessionRecord | null {
    if (!token) return null;
    const record = this.activeTokens.get(token);
    if (!record) return null;
    if (Date.now() > record.expiresAt) {
      this.activeTokens.delete(token);
      return null;
    }
    return record;
  }

  public revokeToken(token: string | null): void {
    if (token) {
      this.activeTokens.delete(token);
    }
  }

  public requireAdmin = (req: Request, res: Response, next: NextFunction): void => {
    const token = this.extractBearerToken(req);
    const session = this.verifyToken(token);
    if (!session) {
      res.status(401).json({
        success: false,
        error: 'Authentication required. Unlock Admin access to perform this action.',
      });
      return;
    }
    if (session.role !== 'admin') {
      res.status(403).json({
        success: false,
        error: 'Forbidden: administrator permission required.',
      });
      return;
    }
    next();
  };
}

export function createRateLimiter(options: {
  windowMs: number;
  max: number;
  name: string;
}) {
  const hits = new Map<string, { count: number; resetAt: number }>();

  return (req: Request, res: Response, next: NextFunction): void => {
    const forwarded = req.headers['x-forwarded-for'];
    const clientIp =
      (typeof forwarded === 'string' ? forwarded.split(',')[0].trim() : '') ||
      req.ip ||
      req.socket.remoteAddress ||
      'unknown';

    const key = `${options.name}:${clientIp}`;
    const now = Date.now();
    const existing = hits.get(key);

    if (!existing || now > existing.resetAt) {
      hits.set(key, { count: 1, resetAt: now + options.windowMs });
      // Prune stale buckets occasionally to prevent unbounded map growth
      if (hits.size > 2000) {
        for (const [k, v] of hits.entries()) {
          if (now > v.resetAt) hits.delete(k);
        }
      }
      next();
      return;
    }

    existing.count += 1;
    if (existing.count > options.max) {
      const retryAfterSec = Math.max(1, Math.ceil((existing.resetAt - now) / 1000));
      res.setHeader('Retry-After', String(retryAfterSec));
      res.status(429).json({
        success: false,
        error: `Rate limit exceeded for ${options.name}. Retry in ${retryAfterSec}s.`,
      });
      return;
    }

    next();
  };
}
