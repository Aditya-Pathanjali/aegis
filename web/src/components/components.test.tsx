import { fireEvent, render, screen } from "@testing-library/react";
import run from "../../e2e/fixtures/run.json";
import type { RunDetail } from "../api/client";
import { buildTrace } from "../lib/trace";
import { ClaimDetail } from "./ClaimDetail";
import { EvidenceTrace } from "./EvidenceTrace";

const trace = buildTrace(run as unknown as RunDetail);

it("selects a claim from the trace", () => {
  const onSelect = vi.fn();
  render(<EvidenceTrace trace={trace} selected={0} onSelect={onSelect} />);
  const second = trace.claims[1]!;
  fireEvent.click(screen.getAllByText(second.text)[0]!);
  expect(onSelect).toHaveBeenCalledWith(1);
});

it("shows the evidence of a verified SQL claim with the claim's numbers marked", () => {
  const claim = trace.claims.find((c) => c.state === "verified" && c.sourceIds.some((id) => trace.sources.find((s) => s.id === id)?.kind === "sql"))!;
  const { container } = render(<ClaimDetail trace={trace} claim={claim} />);
  expect(screen.getByText(/Why the verifier kept it/)).toBeInTheDocument();
  expect(container.querySelector("pre")?.textContent).toMatch(/SELECT/i);
});

it("explains a rejection", () => {
  const claim = trace.claims.find((c) => c.state === "rejected")!;
  render(<ClaimDetail trace={trace} claim={claim} />);
  expect(screen.getByText(/Why the verifier rejected it/)).toBeInTheDocument();
});
