// SPDX-License-Identifier: Apache-2.0
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./app/App";
import "./app/styles/tokens.css";

const rootEl = document.getElementById("root");
if (!rootEl) {
  throw new Error("Dashboard mount point #root not found in document.");
}

createRoot(rootEl).render(
  <StrictMode>
    <App />
  </StrictMode>
);
