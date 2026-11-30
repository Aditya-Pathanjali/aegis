import "@fontsource-variable/inter";
import "@fontsource-variable/space-grotesk";
import "@fontsource-variable/jetbrains-mono";
import "./index.css";

import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { createBrowserRouter, RouterProvider } from "react-router";
import { Shell } from "./components/Shell";
import { HomePage } from "./pages/HomePage";
import { DocumentsPage, FleetPage, NotFoundPage } from "./pages/OtherPages";
import { ResultsPage } from "./pages/ResultsPage";
import { RunPage } from "./pages/RunPage";

const router = createBrowserRouter([
  {
    element: <Shell />,
    children: [
      { path: "/", element: <HomePage /> },
      { path: "/runs/:runId", element: <RunPage /> },
      { path: "/fleet", element: <FleetPage /> },
      { path: "/documents", element: <DocumentsPage /> },
      { path: "/results", element: <ResultsPage /> },
      { path: "*", element: <NotFoundPage /> },
    ],
  },
]);

const root = document.getElementById("root");
if (root) {
  createRoot(root).render(
    <StrictMode>
      <RouterProvider router={router} />
    </StrictMode>,
  );
}
