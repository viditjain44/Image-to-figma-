import { useState } from "react";
import { api } from "../api";

export default function SignIn({ onDone }: { onDone: () => void }) {
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      await api.signIn(password);
      onDone();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setBusy(false);
    }
  };

  return (
    <form className="signin" onSubmit={submit}>
      <h1>Image → Figma</h1>
      <label>Team password
        <input type="password" autoComplete="current-password" autoFocus value={password}
          onChange={(e) => setPassword(e.target.value)} />
      </label>
      {error && <p className="signin-error" role="alert">{error}</p>}
      <button className="primary" disabled={!password || busy}>{busy ? "Signing in…" : "Sign in"}</button>
    </form>
  );
}
