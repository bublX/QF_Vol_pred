import "@mantine/core/styles.css";
import "@mantine/dates/styles.css";
import "@mantine/charts/styles.css";
import "./styles.css";

import { MantineProvider, createTheme } from "@mantine/core";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";

const fontFamily = '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, system-ui, sans-serif';

const theme = createTheme({
  primaryColor: "indigo",
  colors: {
    dark: [
      "#e6ebfa", "#c5cee3", "#a7b3cd", "#7786a6", "#475472",
      "#32405c", "#222c43", "#181f31", "#101522", "#0b101c",
    ],
  },
  defaultRadius: "md",
  fontFamily,
  headings: { fontFamily, fontWeight: "600" },
});

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <MantineProvider theme={theme}>
      <App />
    </MantineProvider>
  </StrictMode>,
);
