import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { HashRouter, NavLink, Route, Routes } from "react-router-dom";
import { api } from "./api";
import ContractPage from "./pages/ContractPage";
import ReviewPage from "./pages/ReviewPage";
import UploadPage from "./pages/UploadPage";
import "./styles.css";

function App() {
  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">Contract Review Agent</div>
        <nav>
          <NavLink to="/" end>
            Upload
          </NavLink>
          <NavLink to="/review">Review queue</NavLink>
          <a className="button secondary" href={api.exportUrl()} download>
            Export CSV
          </a>
        </nav>
      </header>
      <main>
        <Routes>
          <Route path="/" element={<UploadPage />} />
          <Route path="/contracts/:id" element={<ContractPage />} />
          <Route path="/review" element={<ReviewPage />} />
        </Routes>
      </main>
      <footer className="footer">Demo. Not legal advice.</footer>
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
