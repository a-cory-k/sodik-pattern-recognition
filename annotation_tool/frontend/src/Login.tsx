import { useState } from "react";
import { api } from "./api";
import type { AuthInfo, UserRole } from "./types";

interface LoginProps {
  onAuthenticated: (auth: AuthInfo) => void;
  notice?: string;
}

export function Login({ onAuthenticated, notice }: LoginProps) {
  const [mode, setMode] = useState<"login" | "register">("login");
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [role, setRole] = useState<UserRole>("annotator");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      const auth = mode === "login" ? await api.login(username, password) : await api.register(username, password, role);
      api.setAuth(auth);
      onAuthenticated(auth);
    } catch (err) {
      setError(mode === "login" ? "Invalid username or password" : `Registration failed: ${err}`);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="login-screen">
      <form className="login-card" onSubmit={submit}>
        <h1>sodik annotation tool</h1>
        {notice && <p className="login-notice">{notice}</p>}
        <div className="login-tabs">
          <button type="button" className={mode === "login" ? "active" : ""} onClick={() => setMode("login")}>
            Log in
          </button>
          <button type="button" className={mode === "register" ? "active" : ""} onClick={() => setMode("register")}>
            Register
          </button>
        </div>
        <label>
          Username
          <input value={username} onChange={(e) => setUsername(e.target.value)} autoFocus required />
        </label>
        <label>
          Password
          <input type="password" value={password} onChange={(e) => setPassword(e.target.value)} required />
        </label>
        {mode === "register" && (
          <label>
            Role
            <select value={role} onChange={(e) => setRole(e.target.value as UserRole)}>
              <option value="annotator">annotator</option>
              <option value="reviewer">reviewer</option>
            </select>
          </label>
        )}
        {error && <p className="login-error">{error}</p>}
        <button type="submit" disabled={busy}>
          {mode === "login" ? "Log in" : "Create account"}
        </button>
      </form>
    </div>
  );
}
