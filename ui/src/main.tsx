import { StrictMode, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { HashRouter, Link, NavLink, Route, Routes, useLocation } from "react-router-dom";
import { api } from "./api";
import { Icon } from "./components";
import ContractPage from "./pages/ContractPage";
import ReviewPage from "./pages/ReviewPage";
import UploadPage from "./pages/UploadPage";
import "./styles.css";

/** Number of open review items, for the toolbar badge. Refreshes on a timer and on change events. */
function useQueueCount(): number | null {
  const [count, setCount] = useState<number | null>(null);
  useEffect(() => {
    let alive = true;
    const load = () =>
      api.reviewQueue().then(
        (items) => alive && setCount(items.length),
        () => alive && setCount(null),
      );
    void load();
    const timer = setInterval(load, 5000);
    window.addEventListener("cra:queue", load);
    return () => {
      alive = false;
      clearInterval(timer);
      window.removeEventListener("cra:queue", load);
    };
  }, []);
  return count;
}

function App() {
  const queue = useQueueCount();
  const { pathname } = useLocation();
  // A contract page belongs to the Contracts section.
  const onContracts = pathname === "/" || pathname.startsWith("/contracts");
  return (
    <div className="app">
      {/* Hash routing owns location.hash, so the skip link moves focus instead of navigating. */}
      <a
        className="skip-link"
        href="#main"
        onClick={(e) => {
          e.preventDefault();
          document.getElementById("main")?.focus();
        }}
      >
        Skip to Content
      </a>
      <header className="toolbar">
        <div className="toolbar-inner">
          <Link to="/" className="brand">
            <span className="brand-mark" aria-hidden="true">
              <Icon name="doc" size={16} />
            </span>
            <span className="brand-name">Contract Review</span>
          </Link>
          <nav className="nav" aria-label="Sections">
            <Link to="/" className={onContracts ? "active" : undefined} aria-current={onContracts ? "page" : undefined}>
              Contracts
            </Link>
            <NavLink to="/review">
              Review
              {queue != null && queue > 0 && (
                <span className="count" aria-label={`${queue} open`}>
                  {queue}
                </span>
              )}
            </NavLink>
          </nav>
          <div className="toolbar-end">
            <span
              className="tag"
              title="A language model reads each contract and code checks every quote. Demo only, not legal advice."
            >
              <Icon name="sparkle" size={13} />
              AI Demo
              <span className="visually-hidden">, not legal advice</span>
            </span>
            <a
              className="btn"
              href={api.exportUrl()}
              download
              aria-label="Export CSV"
              title="Download every result as CSV"
            >
              <Icon name="download" size={14} />
              <span className="hide-sm">Export CSV</span>
            </a>
          </div>
        </div>
      </header>
      <main id="main" tabIndex={-1}>
        <Routes>
          <Route path="/" element={<UploadPage />} />
          <Route path="/contracts/:id" element={<ContractPage />} />
          <Route path="/review" element={<ReviewPage />} />
        </Routes>
      </main>
    </div>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    {/* Hash routes keep UI paths (/#/contracts/1) apart from API paths (/contracts/1). */}
    <HashRouter>
      <App />
    </HashRouter>
  </StrictMode>,
);
