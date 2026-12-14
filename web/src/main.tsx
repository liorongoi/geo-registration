import "@fontsource-variable/geist";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { Gate } from "./Gate";
import "./styles.css";
import { applyTheme, savedTheme } from "./theme";

applyTheme(savedTheme()); // before the first paint, so the page never flashes

createRoot(document.getElementById("root") as HTMLElement).render(
  <StrictMode>
    <Gate />
  </StrictMode>,
);
